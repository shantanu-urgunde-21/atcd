from __future__ import annotations

import argparse
import asyncio
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import grpc

_ROOT = Path(__file__).resolve().parents[1]
_GEN_PY = _ROOT / "gen" / "python"
if str(_GEN_PY) not in sys.path:
    sys.path.insert(0, str(_GEN_PY))

from atcd.v1 import control_pb2, control_pb2_grpc
from control.baselines import BASELINE_NAMES, build_baseline
from control.rl.inference import RLPolicyController
from sim.trace import load_scenarios


class _DaemonMetrics:
    def __init__(self) -> None:
        self.decisions = 0
        self.fallbacks = 0
        self.last_conc = 0
        self.last_replicas = 0


def _start_metrics_http(metrics: _DaemonMetrics, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/healthz":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path != "/metrics":
                self.send_response(404)
                self.end_headers()
                return
            body = (
                f"# TYPE atcd_daemon_decisions_total counter\n"
                f"atcd_daemon_decisions_total {metrics.decisions}\n"
                f"# TYPE atcd_daemon_fallbacks_total counter\n"
                f"atcd_daemon_fallbacks_total {metrics.fallbacks}\n"
                f"# TYPE atcd_daemon_concurrency_limit gauge\n"
                f"atcd_daemon_concurrency_limit {metrics.last_conc}\n"
                f"# TYPE atcd_daemon_target_replicas gauge\n"
                f"atcd_daemon_target_replicas {metrics.last_replicas}\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    Thread(target=srv.serve_forever, daemon=True).start()


class TrafficControlServicer(control_pb2_grpc.TrafficControlServiceServicer):
    def __init__(
        self,
        *,
        policy_name: str,
        bundle_path: str,
        scenario_name: str,
        scenarios_yaml: str,
        control_yaml: str,
        metrics: _DaemonMetrics,
    ) -> None:
        self.policy_name = policy_name
        self.bundle_path = bundle_path
        self.scenario_cfg = load_scenarios(scenarios_yaml)[scenario_name]
        self.control_yaml = control_yaml
        self.metrics = metrics

    def _new_controller(self) -> Any:
        if self.policy_name == "rl":
            return RLPolicyController.from_json(self.bundle_path, self.scenario_cfg, self.control_yaml)
        return build_baseline(self.policy_name, self.scenario_cfg, self.control_yaml)

    async def ControlStream(self, request_iterator: Any, context: Any) -> Any:
        del context
        ctrl = self._new_controller()
        stream_epoch = 0
        async for win in request_iterator:
            now_ms = int(time.time() * 1000)
            snap = ctrl.on_telemetry(win, now_ms)
            stream_epoch = max(stream_epoch + 1, int(snap.epoch))
            snap.epoch = stream_epoch
            self.metrics.decisions += 1
            self.metrics.last_conc = int(snap.per_replica_concurrency_limit)
            self.metrics.last_replicas = int(snap.target_replicas)
            if snap.mode == control_pb2.CONTROL_MODE_FALLBACK:
                self.metrics.fallbacks += 1
            yield snap


async def serve(args: argparse.Namespace) -> None:
    metrics = _DaemonMetrics()
    _start_metrics_http(metrics, args.metrics_port)

    server = grpc.aio.server()
    servicer = TrafficControlServicer(
        policy_name=args.policy,
        bundle_path=args.bundle,
        scenario_name=args.scenario,
        scenarios_yaml=args.scenarios_yaml,
        control_yaml=args.control_yaml,
        metrics=metrics,
    )
    control_pb2_grpc.add_TrafficControlServiceServicer_to_server(servicer, server)

    addr = args.grpc_addr
    if addr.startswith("unix://"):
        sock = Path(addr[len("unix://") :])
        if sock.exists():
            sock.unlink()
    server.add_insecure_port(addr)
    await server.start()
    print(f"Python ATCD daemon listening on {addr} (policy={args.policy}) metrics=:{args.metrics_port}", flush=True)
    await server.wait_for_termination()


def main() -> None:
    p = argparse.ArgumentParser(description="ATCD async Python gRPC control daemon.")
    p.add_argument("--grpc-addr", type=str, default="unix:///tmp/atcd.sock")
    p.add_argument("--metrics-port", type=int, default=9092)
    p.add_argument("--policy", choices=("rl", *BASELINE_NAMES), default="rl")
    p.add_argument("--bundle", type=str, default="artifacts/policy_residual_ppo.json")
    p.add_argument("--scenario", type=str, default="flash_burst_4x")
    p.add_argument("--scenarios-yaml", type=str, default=str(_ROOT / "configs" / "scenarios.yaml"))
    p.add_argument("--control-yaml", type=str, default=str(_ROOT / "configs" / "control.yaml"))
    args = p.parse_args()
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
