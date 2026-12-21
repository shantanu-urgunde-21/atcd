#!/usr/bin/env python3
"""Live end-to-end HTTP showdown runner for ATCD.

Supports two modes:
  --mode process       Starts real Go gateway, ProcessOrchestrator HTTP workers,
                       and gRPC control daemons over Unix Domain Sockets in WSL/Linux.
  --mode docker-envoy  Verifies Docker Engine connectivity and runs containerized
                       workers (--cpus=0.5) behind Envoy v1.31 AdaptiveConcurrency vs ATCD
                       (both autoscaling and equal-capacity fixed-4 parity).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request


@dataclass(frozen=True)
class LiveScenario:
    name: str
    duration_s: float
    base_rps: float
    burst_rps: float
    burst_start_s: float
    burst_end_s: float
    slo_ms: float
    timeout_ms: float
    max_retries: int
    retry_base_ms: float = 80.0
    boot_ms: int = 4000
    r_min: int = 2
    r_init: int = 4
    r_max: int = 16
    crit_frac: float = 0.20
    shed_frac: float = 0.30
    fault_at_s: float = 0.0
    fault_factor: float = 1.0
    fault_dur_ms: int = 0


SHOWDOWN_SCENARIOS: list[LiveScenario] = [
    LiveScenario(
        name="flash_burst_live",
        duration_s=24.0,
        base_rps=400.0,
        burst_rps=2200.0,
        burst_start_s=4.0,
        burst_end_s=16.0,
        slo_ms=150.0,
        timeout_ms=500.0,
        max_retries=2,
        r_min=2,
        r_init=4,
        r_max=16,
    ),
    LiveScenario(
        name="minrtt_fixed4_live",
        duration_s=25.0,
        base_rps=1800.0,
        burst_rps=1800.0,
        burst_start_s=0.0,
        burst_end_s=25.0,
        slo_ms=150.0,
        timeout_ms=500.0,
        max_retries=2,
        r_min=4,
        r_init=4,
        r_max=4,
    ),
    LiveScenario(
        name="retry_storm_stall_live",
        duration_s=24.0,
        base_rps=1050.0,
        burst_rps=1050.0,
        burst_start_s=0.0,
        burst_end_s=24.0,
        slo_ms=150.0,
        timeout_ms=450.0,
        max_retries=2,
        r_min=2,
        r_init=4,
        r_max=12,
        fault_at_s=6.0,
        fault_factor=0.15,
        fault_dur_ms=3000,
    ),
    LiveScenario(
        name="priority_flood_fixed4_live",
        duration_s=22.0,
        base_rps=2200.0,
        burst_rps=2200.0,
        burst_start_s=0.0,
        burst_end_s=22.0,
        slo_ms=150.0,
        timeout_ms=450.0,
        max_retries=2,
        r_min=4,
        r_init=4,
        r_max=4,
        crit_frac=0.50,
        shed_frac=0.50,
    ),
]


CONTROLLERS: list[tuple[str, str]] = [
    ("decoupled_gradient2_kpa", "python"),
    ("static_hpa", "python"),
    ("little_law_anchor", "python"),
    ("atcd_native_ppo", "native"),
]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ok(url: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for {url}: {last_err}")


def _wait_uds(sock_path: Path, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if sock_path.exists():
            return
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for UDS socket {sock_path}")


def _scrape_prometheus(url: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    with urllib.request.urlopen(url, timeout=2.0) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                metrics[parts[0]] = float(parts[-1])
            except ValueError:
                pass
    return metrics


def _terminate_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)


def _schedule_fault(metrics_port: int, sc: LiveScenario, stop_evt: threading.Event) -> None:
    if stop_evt.wait(sc.fault_at_s):
        return
    url = (
        f"http://127.0.0.1:{metrics_port}/fault"
        f"?factor={sc.fault_factor:.3f}&dur_ms={sc.fault_dur_ms}"
    )
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            _ = resp.read()
    except Exception:  # noqa: BLE001
        pass


def _loadgen_cmd(loadgen_bin: Path, target: str, sc: LiveScenario, seed: int) -> list[str]:
    return [
        str(loadgen_bin),
        "-target", target,
        "-duration-s", f"{sc.duration_s:.1f}",
        "-base-rps", f"{sc.base_rps:.1f}",
        "-burst-rps", f"{sc.burst_rps:.1f}",
        "-burst-start-s", f"{sc.burst_start_s:.1f}",
        "-burst-end-s", f"{sc.burst_end_s:.1f}",
        "-slo-ms", f"{sc.slo_ms:.1f}",
        "-timeout-ms", f"{sc.timeout_ms:.1f}",
        "-max-retries", str(sc.max_retries),
        "-retry-base-ms", f"{sc.retry_base_ms:.1f}",
        "-crit-frac", f"{sc.crit_frac:.3f}",
        "-shed-frac", f"{sc.shed_frac:.3f}",
        "-seed", str(seed),
    ]


def _run_process_case(
    repo_root: Path,
    controller_name: str,
    kind: str,
    sc: LiveScenario,
    seed: int,
) -> dict[str, object]:
    bin_dir = repo_root / "bin"
    gw_bin = bin_dir / "gateway"
    native_bin = bin_dir / "atcd-native"
    loadgen_bin = bin_dir / "loadgen"
    bundle_path = repo_root / "artifacts" / "policy_residual_ppo.json"

    for p in (gw_bin, native_bin, loadgen_bin):
        if not p.exists():
            raise FileNotFoundError(f"Missing built binary: {p}. Run `make build-go` first.")

    gw_port = _pick_free_port()
    gw_metrics_port = _pick_free_port()
    daemon_metrics_port = _pick_free_port()
    sock_path = Path(f"/tmp/atcd_live_{os.getpid()}_{gw_port}.sock")
    if sock_path.exists():
        sock_path.unlink()

    if kind == "native":
        daemon_cmd = [
            str(native_bin),
            "-grpc-addr", f"unix://{sock_path}",
            "-metrics-addr", f"127.0.0.1:{daemon_metrics_port}",
            "-policy", str(bundle_path),
            "-init-r", str(sc.r_init),
        ]
    else:
        daemon_cmd = [
            sys.executable, "-m", "daemon.server",
            "--grpc-addr", f"unix://{sock_path}",
            "--metrics-port", str(daemon_metrics_port),
            "--policy", controller_name,
        ]

    gw_cmd = [
        str(gw_bin),
        "-listen", f"127.0.0.1:{gw_port}",
        "-metrics-addr", f"127.0.0.1:{gw_metrics_port}",
        "-atcd-addr", f"unix://{sock_path}",
        "-tick-ms", "200",
        "-slo-ms", f"{sc.slo_ms:.1f}",
        "-boot-ms", str(sc.boot_ms),
        "-r-min", str(sc.r_min),
        "-r-init", str(sc.r_init),
        "-r-max", str(sc.r_max),
        "-worker-mode", "usl-synthetic",
        "-worker-base-ms", "20.0",
    ]

    lg_cmd = _loadgen_cmd(loadgen_bin, f"http://127.0.0.1:{gw_port}", sc, seed)

    daemon_proc: subprocess.Popen[str] | None = None
    gw_proc: subprocess.Popen[str] | None = None
    fault_stop = threading.Event()
    fault_thread: threading.Thread | None = None
    try:
        daemon_proc = subprocess.Popen(
            daemon_cmd,
            cwd=str(repo_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_uds(sock_path, timeout_s=10.0)

        gw_proc = subprocess.Popen(
            gw_cmd,
            cwd=str(repo_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_http_ok(f"http://127.0.0.1:{gw_metrics_port}/healthz", timeout_s=10.0)
        # Allow initial gRPC control lease exchange before open-loop bursts begin.
        time.sleep(0.5)

        if sc.fault_at_s > 0 and sc.fault_dur_ms > 0:
            fault_thread = threading.Thread(
                target=_schedule_fault,
                args=(gw_metrics_port, sc, fault_stop),
                daemon=True,
            )
            fault_thread.start()

        lg = subprocess.run(
            lg_cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(lg.stdout)
        metrics = _scrape_prometheus(f"http://127.0.0.1:{gw_metrics_port}/metrics")

        return {
            "scenario": sc.name,
            "controller": controller_name,
            "mode": "process",
            "slo_goodput_rps": summary["slo_goodput_rps"],
            "critical_slo_pct": summary["critical_slo_pct"],
            "p50_ms": summary["p50_ms"],
            "p95_ms": summary["p95_ms"],
            "p99_ms": summary["p99_ms"],
            "p999_ms": summary["p999_ms"],
            "primary_arrivals": summary["primary_arrivals"],
            "total_attempts": summary["total_attempts"],
            "fast_shed": summary["fast_shed"],
            "timeouts": summary["timeouts"],
            "completed_on_slo": summary["completed_on_slo"],
            "completed_late": summary["completed_late"],
            "final_ready_replicas": metrics.get("atcd_gateway_ready_replicas", 0.0),
            "final_conc_limit": metrics.get("atcd_gateway_concurrency_limit", 0.0),
            "fallback_active": metrics.get("atcd_gateway_fallback_active", 0.0),
            "lease_expired_total": metrics.get("atcd_gateway_lease_expired_total", 0.0),
        }
    finally:
        fault_stop.set()
        if fault_thread is not None:
            fault_thread.join(timeout=1.0)
        _terminate_proc(gw_proc)
        _terminate_proc(daemon_proc)
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass


def _check_docker_ready() -> tuple[bool, str]:
    if shutil.which("docker") is None:
        return False, "docker CLI not found in PATH (enable Docker Desktop WSL2 integration)."
    probe = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if probe.returncode != 0:
        msg = (probe.stderr or probe.stdout).strip().splitlines()
        detail = msg[-1] if msg else "docker daemon unreachable"
        return False, f"Docker daemon is not running: {detail}"
    return True, "ok"


def _run_docker_envoy(repo_root: Path, seed: int) -> list[dict[str, object]]:
    ok, reason = _check_docker_ready()
    if not ok:
        print(
            "DOCKER-ENVOY MODE BLOCKED:\n"
            f"  {reason}\n"
            "Start Docker Desktop and enable Settings -> Resources -> WSL Integration,\n"
            "or run `--mode process` for native WSL verification.",
            file=sys.stderr,
        )
        sys.exit(2)

    compose_file = repo_root / "deploy" / "docker-compose.bench.yml"
    loadgen_bin = repo_root / "bin" / "loadgen"
    results: list[dict[str, object]] = []
    try:
        subprocess.run(
            ["docker", "compose", "-f", str(compose_file), "up", "-d", "--build"],
            cwd=str(repo_root),
            check=True,
        )
        _wait_http_ok("http://127.0.0.1:9091/healthz", timeout_s=30.0)
        _wait_http_ok("http://127.0.0.1:9093/healthz", timeout_s=30.0)
        _wait_http_ok("http://127.0.0.1:9901/ready", timeout_s=30.0)

        for idx, sc in enumerate(SHOWDOWN_SCENARIOS):
            # Fault-injection stalls run symmetrically in --mode process (Envoy workers have no /fault mux).
            if sc.fault_at_s > 0:
                continue
            atcd_pair = (
                ("atcd_fixed4_docker", "http://127.0.0.1:8082")
                if sc.r_max == 4
                else ("atcd_autoscale_docker", "http://127.0.0.1:8080")
            )
            for label, target in [
                ("envoy_adaptive_concurrency", "http://127.0.0.1:8085"),
                atcd_pair,
            ]:
                lg = subprocess.run(
                    _loadgen_cmd(loadgen_bin, target, sc, seed + idx),
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                summary = json.loads(lg.stdout)
                results.append(
                    {
                        "scenario": sc.name,
                        "controller": label,
                        "mode": "docker-envoy",
                        "slo_goodput_rps": summary["slo_goodput_rps"],
                        "critical_slo_pct": summary["critical_slo_pct"],
                        "p50_ms": summary["p50_ms"],
                        "p95_ms": summary["p95_ms"],
                        "p99_ms": summary["p99_ms"],
                        "p999_ms": summary["p999_ms"],
                        "primary_arrivals": summary["primary_arrivals"],
                        "total_attempts": summary["total_attempts"],
                        "fast_shed": summary["fast_shed"],
                        "timeouts": summary["timeouts"],
                    }
                )
    finally:
        subprocess.run(
            ["docker", "compose", "-f", str(compose_file), "down", "-v"],
            cwd=str(repo_root),
            check=False,
        )
    return results


def _print_markdown_table(rows: list[dict[str, object]]) -> None:
    print(
        "\n| Scenario | Controller | SLO-Goodput (req/s) | Critical SLO % | "
        "P99 (ms) | Fast Shed | Timeouts | Replicas |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        reps = int(float(r.get("final_ready_replicas", 0)))
        print(
            f"| {r['scenario']} | {r['controller']} | {float(r['slo_goodput_rps']):.1f} | "
            f"{float(r['critical_slo_pct']):.1f}% | {float(r['p99_ms']):.1f} | "
            f"{int(r['fast_shed'])} | {int(r['timeouts'])} | {reps} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live HTTP head-to-head showdowns for ATCD.")
    parser.add_argument("--mode", choices=["process", "docker-envoy"], default="process")
    parser.add_argument("--out-json", type=Path, default=Path("results/live_showdown.json"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    if args.mode == "docker-envoy":
        rows = _run_docker_envoy(repo_root, args.seed)
    else:
        rows = []
        for idx, sc in enumerate(SHOWDOWN_SCENARIOS):
            for ctrl_name, kind in CONTROLLERS:
                row = _run_process_case(repo_root, ctrl_name, kind, sc, seed=args.seed + idx)
                rows.append(row)

    _print_markdown_table(rows)
    out_path = args.out_json if args.out_json.is_absolute() else repo_root / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "seed": args.seed,
                "scenarios": [asdict(s) for s in SHOWDOWN_SCENARIOS],
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved live showdown metrics to {out_path}")


if __name__ == "__main__":
    main()
