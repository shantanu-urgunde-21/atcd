from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from atcd.v1 import control_pb2


@dataclass
class AnchorConfig:
    rho_target: float = 0.75
    c_nom: int = 15
    s_ref_ms: float = 42.4
    lambda_nom_rps: float = 1400.0
    wait_queue_ratio: float = 0.25
    slo_ms: float = 150.0
    fast_tick_ms: int = 200
    slow_tick_ms: int = 2000

    @classmethod
    def from_yaml(cls, path: str | Path, slo_ms: float = 150.0) -> AnchorConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        cad = raw.get("cadence", {})
        anc = raw.get("anchor", {})
        return cls(
            rho_target=float(anc.get("rho_target", 0.75)),
            c_nom=int(anc.get("c_nom", 15)),
            s_ref_ms=float(anc.get("s_ref_ms", 42.4)),
            lambda_nom_rps=float(anc.get("lambda_nom_rps", 1400.0)),
            wait_queue_ratio=float(anc.get("wait_queue_ratio", 0.25)),
            slo_ms=float(slo_ms),
            fast_tick_ms=int(cad.get("fast_tick_ms", 200)),
            slow_tick_ms=int(cad.get("slow_tick_ms", 2000)),
        )


class RunningMeanStd:
    """Welford online observation normalizer matching pure-Go export layout."""

    def __init__(self, shape: tuple[int, ...] = (20,), eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-8)
        self.count = tot_count

    def z_scores(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return (arr - self.mean) / np.sqrt(self.var + 1e-8)

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        z = self.z_scores(x)
        return np.clip(z, -clip, clip).astype(np.float32)

    def max_abs_z(self, x: np.ndarray) -> float:
        if self.count < 2.0:
            return 0.0
        arr = np.asarray(x, dtype=np.float64)
        # Floor variance at 1e-2 (std >= 0.10) so near-constant training features
        # do not trigger false OOD lockouts on tiny normal perturbations.
        z = (arr - self.mean) / np.sqrt(np.maximum(self.var, 1e-2))
        if not np.all(np.isfinite(z)):
            return float("inf")
        return float(np.max(np.abs(z)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "var": self.var.tolist(),
            "count": float(self.count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunningMeanStd:
        mean = np.asarray(data["mean"], dtype=np.float64)
        obj = cls(shape=mean.shape)
        obj.mean = mean
        obj.var = np.asarray(data["var"], dtype=np.float64)
        obj.count = float(data["count"])
        return obj


class StateAggregator:
    """Maintains demand/service-time EWMAs and builds the 20-dim set-invariant MDP state."""

    STATE_DIM = 20

    def __init__(self, cfg: AnchorConfig) -> None:
        self.cfg = cfg
        self.lambda_offered_1s: float = 0.0
        self.lambda_offered_10s: float = 0.0
        self.lambda_admitted_1s: float = 0.0
        self.ewma_service_ms: float = 20.0
        self._initialized: bool = False

    def reset(self) -> None:
        self.lambda_offered_1s = 0.0
        self.lambda_offered_10s = 0.0
        self.lambda_admitted_1s = 0.0
        self.ewma_service_ms = 20.0
        self._initialized = False

    def observe(self, win: control_pb2.TelemetryWindow) -> None:
        dt_s = max(win.window_duration_ms / 1000.0, 1e-3)
        offered_rps = win.arrivals_total / dt_s
        admitted_rps = win.admitted_total / dt_s

        alpha_1s = 1.0 - math.exp(-dt_s / 1.0)
        alpha_10s = 1.0 - math.exp(-dt_s / 10.0)

        if not self._initialized:
            self.lambda_offered_1s = offered_rps
            self.lambda_offered_10s = offered_rps
            self.lambda_admitted_1s = admitted_rps
            if win.ewma_service_ms > 0.0:
                self.ewma_service_ms = win.ewma_service_ms
            self._initialized = True
        else:
            self.lambda_offered_1s += alpha_1s * (offered_rps - self.lambda_offered_1s)
            self.lambda_offered_10s += alpha_10s * (offered_rps - self.lambda_offered_10s)
            self.lambda_admitted_1s += alpha_1s * (admitted_rps - self.lambda_admitted_1s)
            if win.ewma_service_ms > 0.0:
                self.ewma_service_ms = win.ewma_service_ms

    def build_state(
        self,
        win: control_pb2.TelemetryWindow,
        *,
        prev_c: int,
        c_max: int,
        r_max: int,
        cooldown_rem_s: float,
        scale_down_cooldown_s: float,
        staleness_ms: float,
    ) -> np.ndarray:
        lam_nom = max(self.cfg.lambda_nom_rps, 1.0)
        slo = max(self.cfg.slo_ms, 1.0)
        rmax = float(max(r_max, 1))

        arrivals = max(float(win.arrivals_total), 1.0)
        admitted = max(float(win.admitted_total), 1.0)

        state = np.array(
            [
                # 1-4: Demand & Shed
                self.lambda_offered_1s / lam_nom,
                (self.lambda_offered_1s - self.lambda_offered_10s) / lam_nom,
                float(win.fast_shed_total) / arrivals,
                float(win.timeouts_and_errors) / admitted,
                # 5-9: Latency & Queue
                float(win.p50_latency_ms) / slo,
                float(win.p95_latency_ms) / slo,
                float(win.p99_latency_ms) / slo,
                self.ewma_service_ms / slo,
                float(win.mean_queue_wait_ms) / slo,
                # 10-13: Permutation-invariant pod utilization quantiles
                float(win.util_min),
                float(win.util_p50),
                float(win.util_p90),
                float(win.util_max),
                # 14-17: Delayed-actuation pipeline state
                float(win.active_ready_replicas) / rmax,
                float(win.warming_bucket_short) / rmax,
                float(win.warming_bucket_mid) / rmax,
                float(win.warming_bucket_long) / rmax,
                # 18-20: Actuation & lag context
                float(prev_c) / float(max(c_max, 1)),
                float(cooldown_rem_s) / max(scale_down_cooldown_s, 1.0),
                float(staleness_ms) / float(max(self.cfg.slow_tick_ms, 1)),
            ],
            dtype=np.float32,
        )
        return state

    def anchor_proposal(
        self,
        win: control_pb2.TelemetryWindow,
        *,
        r_min: int,
        r_max: int,
        c_min: int,
        c_max: int,
    ) -> tuple[int, int]:
        """Return Little's Law (c_base, r_anchor_total) before RL residual."""
        s_hat_s = max(self.ewma_service_ms, 1.0) / 1000.0
        c_base = self.concurrency_from_alpha(1.0, c_min=c_min, c_max=c_max)

        # Target total cluster replicas needed for offered traffic at rho_target.
        needed_concurrency = self.lambda_offered_1s * s_hat_s
        denom = max(self.cfg.rho_target * float(self.cfg.c_nom), 1.0)
        r_anchor_total = int(math.ceil(needed_concurrency / denom))
        r_anchor_total = max(r_min, min(r_max, r_anchor_total))
        return c_base, r_anchor_total

    def concurrency_from_alpha(self, alpha: float, *, c_min: int, c_max: int) -> int:
        scale = self.cfg.s_ref_ms / max(self.ewma_service_ms, self.cfg.s_ref_ms)
        c_val = int(math.floor(alpha * float(self.cfg.c_nom) * scale))
        return max(c_min, min(c_max, c_val))
