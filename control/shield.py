from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from atcd.v1 import control_pb2


@dataclass
class ShieldConfig:
    c_min: int = 2
    c_max: int = 80
    r_min: int = 2
    r_max: int = 20
    max_scale_up_step: int = 4
    max_scale_down_step: int = 1
    scale_down_cooldown_s: float = 20.0
    max_inference_ms: float = 15.0
    max_staleness_ticks: int = 3
    fast_tick_ms: int = 200
    slow_tick_ms: int = 2000
    lease_ttl_ms: int = 1000
    slo_ms: float = 150.0
    wait_queue_ratio: float = 0.25
    ood_z_warn: float = 3.5
    ood_z_hard: float = 5.5
    db_lock_latency_jump: float = 0.30
    db_lock_hold_ticks: int = 5
    recovery_hysteresis_ticks: int = 10
    collapse_p99_mult: float = 2.0
    collapse_timeout_rate: float = 0.15
    collapse_consec_ticks: int = 3

    @classmethod
    def from_yaml(cls, path: str | Path, slo_ms: float = 150.0) -> ShieldConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        cad = raw.get("cadence", {})
        anc = raw.get("anchor", {})
        sh = raw.get("shield", {})
        return cls(
            c_min=int(sh.get("c_min", 2)),
            c_max=int(sh.get("c_max", 80)),
            r_min=int(sh.get("r_min", 2)),
            r_max=int(sh.get("r_max", 20)),
            max_scale_up_step=int(sh.get("max_scale_up_step", 4)),
            max_scale_down_step=int(sh.get("max_scale_down_step", 1)),
            scale_down_cooldown_s=float(sh.get("scale_down_cooldown_s", 20.0)),
            max_inference_ms=float(sh.get("max_inference_ms", 15.0)),
            max_staleness_ticks=int(sh.get("max_staleness_ticks", 3)),
            fast_tick_ms=int(cad.get("fast_tick_ms", 200)),
            slow_tick_ms=int(cad.get("slow_tick_ms", 2000)),
            lease_ttl_ms=int(cad.get("lease_ttl_ms", 1000)),
            slo_ms=float(slo_ms),
            wait_queue_ratio=float(anc.get("wait_queue_ratio", 0.25)),
            ood_z_warn=float(sh.get("ood_z_warn", 3.5)),
            ood_z_hard=float(sh.get("ood_z_hard", 5.5)),
            db_lock_latency_jump=float(sh.get("db_lock_latency_jump", 0.30)),
            db_lock_hold_ticks=int(sh.get("db_lock_hold_ticks", 5)),
            recovery_hysteresis_ticks=int(sh.get("recovery_hysteresis_ticks", 10)),
            collapse_p99_mult=float(sh.get("collapse_p99_mult", 2.0)),
            collapse_timeout_rate=float(sh.get("collapse_timeout_rate", 0.15)),
            collapse_consec_ticks=int(sh.get("collapse_consec_ticks", 3)),
        )


@dataclass(frozen=True)
class ShieldDecision:
    snapshot: control_pb2.PolicySnapshot
    state_name: str
    ood_trust: float
    db_locked: bool
    cooldown_rem_s: float


class SimplexSafetyShield:
    """Deterministic runtime safety shield enforcing bounds, cooldowns, OOD annealing,
    downstream shared-bottleneck scale lock, and fallback hysteresis recovery.
    """

    NORMAL_RL = "NORMAL_RL"
    SHIELD_CLAMPED = "SHIELD_CLAMPED"
    FALLBACK_BASELINE = "FALLBACK_BASELINE"
    RECOVERY_PROBE = "RECOVERY_PROBE"

    def __init__(self, cfg: ShieldConfig, init_c: int = 15, init_r: int = 4) -> None:
        self.cfg = cfg
        self.state = self.NORMAL_RL
        self.epoch: int = 0
        self.prev_c: int = max(cfg.c_min, min(cfg.c_max, int(init_c)))
        self.prev_r: int = max(cfg.r_min, min(cfg.r_max, int(init_r)))
        self.cooldown_rem_s: float = 0.0
        self._healthy_streak: int = 0
        self._collapse_streak: int = 0
        self._db_lock_ticks: int = 0

        # Previous macro-tick observation for downstream DB bottleneck detection.
        self._prev_macro_ready: int | None = None
        self._prev_macro_goodput_rps: float | None = None
        self._prev_macro_service_ms: float | None = None

    def ood_trust_factor(self, z_max: float) -> float:
        if not math.isfinite(z_max):
            return 0.0
        if z_max <= self.cfg.ood_z_warn:
            return 1.0
        if z_max >= self.cfg.ood_z_hard:
            return 0.0
        span = max(self.cfg.ood_z_hard - self.cfg.ood_z_warn, 1e-6)
        return 1.0 - (z_max - self.cfg.ood_z_warn) / span

    def _update_db_bottleneck_detector(self, win: control_pb2.TelemetryWindow) -> bool:
        dt_s = max(win.window_duration_ms / 1000.0, 1e-3)
        goodput_rps = win.completed_on_slo / dt_s
        ready = int(win.active_ready_replicas)
        svc_ms = float(win.ewma_service_ms)

        if self._prev_macro_ready is not None and self._prev_macro_goodput_rps is not None and self._prev_macro_service_ms is not None:
            scaled_up = ready > self._prev_macro_ready
            no_goodput_gain = goodput_rps <= self._prev_macro_goodput_rps * 1.01
            lat_jump = svc_ms >= self._prev_macro_service_ms * (1.0 + self.cfg.db_lock_latency_jump)
            non_trivial_load = win.admitted_total > 0 and svc_ms > 5.0
            if scaled_up and no_goodput_gain and lat_jump and non_trivial_load:
                self._db_lock_ticks = max(self._db_lock_ticks, self.cfg.db_lock_hold_ticks)

        self._prev_macro_ready = ready
        self._prev_macro_goodput_rps = goodput_rps
        self._prev_macro_service_ms = svc_ms

        if self._db_lock_ticks > 0:
            self._db_lock_ticks -= 1
            return True
        return False

    def step(
        self,
        *,
        now_ms: int,
        win: control_pb2.TelemetryWindow,
        prop_c: float,
        prop_r: float,
        anchor_c: int,
        anchor_r: int,
        lambda_admitted_rps: float,
        ewma_service_ms: float,
        inference_ms: float = 0.0,
        staleness_ms: float = 0.0,
        z_max: float = 0.0,
        step_dt_s: float | None = None,
        enable_db_detector: bool = True,
    ) -> ShieldDecision:
        dt_s = self.cfg.slow_tick_ms / 1000.0 if step_dt_s is None else step_dt_s
        self.cooldown_rem_s = max(0.0, self.cooldown_rem_s - dt_s)
        self.epoch += 1

        max_stale_ms = float(self.cfg.max_staleness_ticks * self.cfg.fast_tick_ms)
        timeout_rate = float(win.timeouts_and_errors) / max(float(win.admitted_total), 1.0)
        finite_prop = math.isfinite(prop_c) and math.isfinite(prop_r)
        bad_inference = (not math.isfinite(inference_ms)) or (inference_ms > self.cfg.max_inference_ms)
        stale_telemetry = (not math.isfinite(staleness_ms)) or (staleness_ms > max_stale_ms)

        if finite_prop and (prop_c < anchor_c or prop_r < anchor_r):
            if win.p99_latency_ms > self.cfg.collapse_p99_mult * self.cfg.slo_ms and timeout_rate > self.cfg.collapse_timeout_rate:
                self._collapse_streak += 1
            else:
                self._collapse_streak = 0
        else:
            self._collapse_streak = 0

        db_locked = self._update_db_bottleneck_detector(win) if enable_db_detector else False
        hard_fault = (
            (not finite_prop)
            or bad_inference
            or stale_telemetry
            or (self._collapse_streak >= self.cfg.collapse_consec_ticks)
        )

        healthy_tick = (
            finite_prop
            and (not bad_inference)
            and (not stale_telemetry)
            and (not db_locked)
            and (win.p99_latency_ms <= self.cfg.slo_ms)
            and (timeout_rate <= self.cfg.collapse_timeout_rate)
        )

        reasons: list[str] = []
        ood_trust = self.ood_trust_factor(z_max)

        # State machine transitions
        if hard_fault:
            self.state = self.FALLBACK_BASELINE
            self._healthy_streak = 0
            if not finite_prop:
                reasons.append("nan_or_inf_action")
            if bad_inference:
                reasons.append("inference_timeout")
            if stale_telemetry:
                reasons.append("stale_telemetry")
            if self._collapse_streak >= self.cfg.collapse_consec_ticks:
                reasons.append("sustained_slo_collapse")
        elif self.state in (self.FALLBACK_BASELINE, self.RECOVERY_PROBE):
            if healthy_tick:
                self._healthy_streak += 1
                if self._healthy_streak >= self.cfg.recovery_hysteresis_ticks:
                    self.state = self.NORMAL_RL
                    self._healthy_streak = 0
                    reasons.append("recovered_to_rl")
                else:
                    self.state = self.RECOVERY_PROBE
                    reasons.append(f"recovery_probe_{self._healthy_streak}/{self.cfg.recovery_hysteresis_ticks}")
            else:
                self.state = self.FALLBACK_BASELINE
                self._healthy_streak = 0
                reasons.append("fallback_relapse" if db_locked else "fallback_unhealthy")
        else:
            # NORMAL_RL or SHIELD_CLAMPED -> evaluate nominal RL envelope
            self.state = self.NORMAL_RL

        # Select candidate (c, r) based on active shield state
        if self.state in (self.FALLBACK_BASELINE, self.RECOVERY_PROBE):
            cand_c = float(anchor_c)
            cand_r = float(anchor_r)
        else:
            if ood_trust < 1.0:
                cand_c = anchor_c + ood_trust * (prop_c - anchor_c)
                cand_r = anchor_r + ood_trust * (prop_r - anchor_r)
                self.state = self.SHIELD_CLAMPED
                reasons.append(f"ood_anneal_{ood_trust:.2f}")
            else:
                cand_c = prop_c
                cand_r = prop_r

        c_out = int(round(cand_c))
        r_out = int(round(cand_r))

        # Apply downstream shared DB bottleneck lock: block scale-out and tighten C_t.
        if db_locked:
            ready_now = max(self.cfg.r_min, int(win.active_ready_replicas))
            if r_out > ready_now:
                r_out = ready_now
            c_cap_db = max(self.cfg.c_min, int(math.floor(0.8 * self.prev_c)))
            if c_out > c_cap_db:
                c_out = c_cap_db
            if self.state == self.NORMAL_RL:
                self.state = self.SHIELD_CLAMPED
            reasons.append("downstream_db_lock")

        # Hard static bounds
        c_clamped = max(self.cfg.c_min, min(self.cfg.c_max, c_out))
        r_clamped = max(self.cfg.r_min, min(self.cfg.r_max, r_out))
        if c_clamped != c_out or r_clamped != r_out:
            if self.state == self.NORMAL_RL:
                self.state = self.SHIELD_CLAMPED
            reasons.append("static_bounds")
        c_out, r_out = c_clamped, r_clamped

        # Minimum survival floor while admitted traffic is active (disabled during DB lock).
        if (not db_locked) and win.arrivals_total > 0 and lambda_admitted_rps > 0.0:
            s_hat_s = max(ewma_service_ms, 1.0) / 1000.0
            r_floor = int(math.ceil((lambda_admitted_rps * s_hat_s) / max(0.95 * self.cfg.c_max, 1.0)))
            r_floor = max(self.cfg.r_min, min(self.cfg.r_max, r_floor))
            if r_out < r_floor:
                r_out = r_floor
                if self.state == self.NORMAL_RL:
                    self.state = self.SHIELD_CLAMPED
                reasons.append("survival_floor")

        # Asymmetric scale-up / scale-down slew limits and cooldown gating.
        delta_r = r_out - self.prev_r
        if delta_r > self.cfg.max_scale_up_step:
            r_out = self.prev_r + self.cfg.max_scale_up_step
            if self.state == self.NORMAL_RL:
                self.state = self.SHIELD_CLAMPED
            reasons.append("scale_up_slew")
        elif delta_r < 0:
            if self.cooldown_rem_s > 0.0:
                r_out = self.prev_r
                if self.state == self.NORMAL_RL:
                    self.state = self.SHIELD_CLAMPED
                reasons.append("cooldown_lock")
            elif -delta_r > self.cfg.max_scale_down_step:
                r_out = self.prev_r - self.cfg.max_scale_down_step
                if self.state == self.NORMAL_RL:
                    self.state = self.SHIELD_CLAMPED
                reasons.append("scale_down_slew")

        if r_out != self.prev_r:
            self.cooldown_rem_s = self.cfg.scale_down_cooldown_s

        self.prev_c = c_out
        self.prev_r = r_out

        if self.state in (self.FALLBACK_BASELINE, self.RECOVERY_PROBE):
            pb_mode = control_pb2.CONTROL_MODE_FALLBACK
        elif self.state == self.SHIELD_CLAMPED:
            pb_mode = control_pb2.CONTROL_MODE_SHIELD_CLAMPED
        else:
            pb_mode = control_pb2.CONTROL_MODE_RL

        q_max = max(0, int(math.ceil(self.cfg.wait_queue_ratio * c_out))) if self.cfg.wait_queue_ratio > 0 else 0

        snap = control_pb2.PolicySnapshot(
            epoch=self.epoch,
            issued_unix_ms=int(now_ms),
            lease_ttl_ms=self.cfg.lease_ttl_ms,
            per_replica_concurrency_limit=c_out,
            target_replicas=r_out,
            max_wait_queue_per_replica=q_max,
            mode=pb_mode,
            reason=",".join(reasons) if reasons else "ok",
        )
        return ShieldDecision(
            snapshot=snap,
            state_name=self.state,
            ood_trust=ood_trust,
            db_locked=db_locked,
            cooldown_rem_s=self.cooldown_rem_s,
        )
