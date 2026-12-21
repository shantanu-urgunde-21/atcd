from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import yaml

from atcd.v1 import control_pb2
from control.shield import ShieldConfig, SimplexSafetyShield
from control.state import AnchorConfig, StateAggregator
from sim.trace import ScenarioConfig, _rate_at_s

BASELINE_NAMES: tuple[str, ...] = (
    "static_fixed_pool",
    "static_uncapped_hpa",
    "static_hpa",
    "decoupled_gradient2_kpa",
    "unmasked_gradient2_kpa",
    "vegas_kpa",
    "codel_kpa",
    "little_law_anchor",
    "qmpc_lookahead",
    "clairvoyant_oracle",
)


def _sample_rtt_ms(win: control_pb2.TelemetryWindow, fallback_ms: float) -> float:
    if win.admitted_total == 0 and win.completed_on_slo == 0 and win.completed_late == 0:
        return fallback_ms
    if win.p95_latency_ms > 0.0:
        return 0.30 * win.p50_latency_ms + 0.70 * win.p95_latency_ms
    if win.ewma_service_ms > 0.0:
        return win.ewma_service_ms
    return fallback_ms


class EnvoyGradient2Limiter:
    """Envoy Adaptive Concurrency GradientController with periodic minRTT probing."""

    def __init__(
        self,
        *,
        c_min: int = 2,
        c_max: int = 80,
        c_init: int = 15,
        probe_interval_s: float = 30.0,
        probe_ticks: int = 3,
        probe_c: int = 3,
    ) -> None:
        self.c_min = c_min
        self.c_max = c_max
        self.c_curr = max(c_min, min(c_max, c_init))
        self.probe_interval_ms = int(round(probe_interval_s * 1000.0))
        self.probe_ticks = probe_ticks
        self.probe_c = max(c_min, probe_c)

        self.min_rtt_ms: float | None = None
        self._next_probe_ms: int = self.probe_interval_ms
        self._probe_rem: int = 0
        self._probe_samples: list[float] = []

    def update(self, win: control_pb2.TelemetryWindow, now_ms: int) -> int:
        sample_rtt = _sample_rtt_ms(win, fallback_ms=self.min_rtt_ms or 20.0)
        if self.min_rtt_ms is None:
            self.min_rtt_ms = max(5.0, min(sample_rtt, win.ewma_service_ms or sample_rtt))

        if self._probe_rem > 0:
            if win.admitted_total > 0 and sample_rtt > 0.0:
                self._probe_samples.append(sample_rtt)
            self._probe_rem -= 1
            if self._probe_rem == 0:
                if self._probe_samples:
                    self.min_rtt_ms = max(5.0, min(self._probe_samples))
                self._probe_samples.clear()
                self._next_probe_ms = now_ms + self.probe_interval_ms
            return self.probe_c

        if now_ms >= self._next_probe_ms:
            self._probe_rem = self.probe_ticks - 1
            self._probe_samples.clear()
            if self._probe_rem == 0:
                self._next_probe_ms = now_ms + self.probe_interval_ms
            return self.probe_c

        if win.admitted_total == 0:
            return self.c_curr

        if sample_rtt < self.min_rtt_ms:
            self.min_rtt_ms = max(5.0, sample_rtt)

        grad = max(0.5, min(2.0, self.min_rtt_ms / max(sample_rtt, 1e-6)))
        c_next = int(math.floor(grad * self.c_curr + math.sqrt(max(self.c_curr, 1))))
        self.c_curr = max(self.c_min, min(self.c_max, c_next))
        return self.c_curr


class NetflixVegasLimiter:
    """TCP-Vegas inspired concurrency window estimating queued requests."""

    def __init__(
        self,
        *,
        c_min: int = 2,
        c_max: int = 80,
        c_init: int = 15,
        slo_ms: float = 150.0,
        alpha: float = 2.0,
        beta: float = 6.0,
    ) -> None:
        self.c_min = c_min
        self.c_max = c_max
        self.c_curr = max(c_min, min(c_max, c_init))
        self.slo_ms = slo_ms
        self.alpha = alpha
        self.beta = beta
        self.min_rtt_ms: float | None = None

    def update(self, win: control_pb2.TelemetryWindow, now_ms: int) -> int:
        del now_ms
        if win.admitted_total == 0:
            return self.c_curr
        sample_rtt = _sample_rtt_ms(win, fallback_ms=20.0)
        base_candidate = win.ewma_service_ms if win.ewma_service_ms > 0 else sample_rtt
        if self.min_rtt_ms is None:
            self.min_rtt_ms = max(5.0, min(sample_rtt, base_candidate))
        else:
            self.min_rtt_ms = max(5.0, min(self.min_rtt_ms, sample_rtt))

        q_est = self.c_curr * max(0.0, 1.0 - self.min_rtt_ms / max(sample_rtt, 1e-6))
        if sample_rtt > self.slo_ms:
            self.c_curr = max(self.c_min, int(math.floor(0.9 * self.c_curr)))
        elif q_est < self.alpha:
            self.c_curr = min(self.c_max, self.c_curr + 1)
        elif q_est > self.beta:
            self.c_curr = max(self.c_min, self.c_curr - 1)
        return self.c_curr


class CoDelDAGORLimiter:
    """Queue-sojourn CoDel/DAGOR style concurrency limiter."""

    def __init__(
        self,
        *,
        c_min: int = 2,
        c_max: int = 80,
        c_init: int = 15,
        target_wait_ms: float = 18.0,
        interval_ticks: int = 3,
    ) -> None:
        self.c_min = c_min
        self.c_max = c_max
        self.c_curr = max(c_min, min(c_max, c_init))
        self.target_wait_ms = target_wait_ms
        self.interval_ticks = max(1, interval_ticks)
        self._window_waits: deque[float] = deque(maxlen=self.interval_ticks)

    def update(self, win: control_pb2.TelemetryWindow, now_ms: int) -> int:
        del now_ms
        if win.admitted_total == 0:
            return self.c_curr
        # Combine explicit wait-queue delay with excess tail inflation above service time.
        tail_excess = max(0.0, win.p95_latency_ms - max(win.ewma_service_ms, 20.0))
        eff_wait = float(win.mean_queue_wait_ms) + 0.25 * tail_excess
        self._window_waits.append(eff_wait)

        if len(self._window_waits) == self.interval_ticks and min(self._window_waits) > self.target_wait_ms:
            self.c_curr = max(self.c_min, int(math.floor(0.85 * self.c_curr)))
        elif eff_wait <= 0.5 * self.target_wait_ms:
            self.c_curr = min(self.c_max, self.c_curr + 1)
        return self.c_curr


class K8sHPAv2Scaler:
    """Kubernetes HPA v2 concurrency/utilization scaler with deadband and 60s stabilization."""

    def __init__(
        self,
        *,
        r_min: int = 2,
        r_max: int = 20,
        r_init: int = 4,
        target_util: float = 0.70,
        tolerance: float = 0.10,
        stab_window_s: float = 60.0,
    ) -> None:
        self.r_min = r_min
        self.r_max = r_max
        self.curr_r = max(r_min, min(r_max, r_init))
        self.target_util = target_util
        self.tolerance = tolerance
        self.stab_window_ms = int(round(stab_window_s * 1000.0))
        self._history: deque[tuple[int, int]] = deque()
        self._last_eval_ms: int = -1

    def observe_and_scale(self, win: control_pb2.TelemetryWindow, now_ms: int, macro_ms: int = 2000) -> int:
        if self._last_eval_ms >= 0 and (now_ms - self._last_eval_ms) < macro_ms:
            return self.curr_r
        self._last_eval_ms = now_ms

        ready = max(1, int(win.active_ready_replicas))
        metric = float(win.util_p50)
        ratio = metric / max(self.target_util, 1e-6)
        if abs(ratio - 1.0) <= self.tolerance:
            raw_des = ready
        else:
            raw_des = int(math.ceil(ready * ratio))
        raw_des = max(self.r_min, min(self.r_max, raw_des))

        self._history.append((now_ms, raw_des))
        cutoff = now_ms - self.stab_window_ms
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        if raw_des > self.curr_r:
            self.curr_r = raw_des
        else:
            self.curr_r = max(self.r_min, min(self.r_max, max(v for _, v in self._history)))
        return self.curr_r


class KnativeKPAScaler:
    """Knative Pod Autoscaler (60s Stable Window / 6s Panic Window + 60s Panic Settle Lock)."""

    def __init__(
        self,
        *,
        r_min: int = 2,
        r_max: int = 20,
        r_init: int = 4,
        c_target: float = 15.0,
        target_util: float = 0.70,
        stable_window_s: float = 60.0,
        panic_window_s: float = 6.0,
        panic_threshold: float = 2.0,
        unmasked: bool = False,
    ) -> None:
        self.r_min = r_min
        self.r_max = r_max
        self.curr_r = max(r_min, min(r_max, r_init))
        self.c_target = c_target
        self.target_util = target_util
        self.stable_ms = int(round(stable_window_s * 1000.0))
        self.panic_ms = int(round(panic_window_s * 1000.0))
        self.panic_threshold = panic_threshold
        self.unmasked = unmasked

        self._samples: deque[tuple[int, float]] = deque()
        self._panic_until_ms: int = -1
        self._last_eval_ms: int = -1

    def observe_and_scale(self, win: control_pb2.TelemetryWindow, now_ms: int, macro_ms: int = 2000) -> int:
        dt_s = max(win.window_duration_ms / 1000.0, 1e-3)
        s_hat_s = max(win.ewma_service_ms, 5.0) / 1000.0
        vol = win.arrivals_total if self.unmasked else win.admitted_total
        conc_sample = (vol / dt_s) * s_hat_s
        self._samples.append((now_ms, conc_sample))

        cutoff = now_ms - self.stable_ms
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

        if self._last_eval_ms >= 0 and (now_ms - self._last_eval_ms) < macro_ms:
            return self.curr_r
        self._last_eval_ms = now_ms

        panic_cutoff = now_ms - self.panic_ms
        panic_vals = [v for ts, v in self._samples if ts >= panic_cutoff]
        stable_vals = [v for _, v in self._samples]
        avg_panic = sum(panic_vals) / max(len(panic_vals), 1)
        avg_stable = sum(stable_vals) / max(len(stable_vals), 1)

        denom = max(self.c_target * self.target_util, 1.0)
        dppc = max(self.r_min, min(self.r_max, int(math.ceil(avg_panic / denom))))
        dsc = max(self.r_min, min(self.r_max, int(math.ceil(avg_stable / denom))))

        ready = max(1, int(win.active_ready_replicas))
        if (dppc / float(ready)) >= self.panic_threshold:
            self._panic_until_ms = now_ms + self.stable_ms

        in_panic = now_ms < self._panic_until_ms
        if in_panic:
            self.curr_r = max(self.curr_r, dppc)
        else:
            self.curr_r = dsc
        self.curr_r = max(self.r_min, min(self.r_max, self.curr_r))
        return self.curr_r


class _LimiterScalerComposite:
    """Combines any fast concurrency limiter with any slow replica autoscaler."""

    def __init__(
        self,
        limiter: Any,
        scaler: Any,
        *,
        wait_queue_ratio: float = 0.25,
        lease_ttl_ms: int = 1000,
        macro_ms: int = 2000,
        reason: str = "baseline",
    ) -> None:
        self.limiter = limiter
        self.scaler = scaler
        self.wait_queue_ratio = wait_queue_ratio
        self.lease_ttl_ms = lease_ttl_ms
        self.macro_ms = macro_ms
        self.reason = reason
        self.epoch = 0

    def on_telemetry(self, window: control_pb2.TelemetryWindow, now_ms: int) -> control_pb2.PolicySnapshot:
        self.epoch += 1
        c_t = int(self.limiter.update(window, now_ms))
        r_t = int(self.scaler.observe_and_scale(window, now_ms, macro_ms=self.macro_ms))
        q_max = max(0, int(math.ceil(self.wait_queue_ratio * c_t))) if self.wait_queue_ratio > 0 else 0
        return control_pb2.PolicySnapshot(
            epoch=self.epoch,
            issued_unix_ms=now_ms,
            lease_ttl_ms=self.lease_ttl_ms,
            per_replica_concurrency_limit=c_t,
            target_replicas=r_t,
            max_wait_queue_per_replica=q_max,
            mode=control_pb2.CONTROL_MODE_BASELINE,
            reason=self.reason,
        )


class _FixedLimiter:
    def __init__(self, c_fixed: int) -> None:
        self.c_fixed = c_fixed

    def update(self, win: control_pb2.TelemetryWindow, now_ms: int) -> int:
        del win, now_ms
        return self.c_fixed


class _FixedScaler:
    def __init__(self, r_const: int) -> None:
        self.r_const = r_const

    def observe_and_scale(self, win: control_pb2.TelemetryWindow, now_ms: int, *, macro_ms: int = 2000) -> int:
        del win, now_ms, macro_ms
        return self.r_const


class LittleLawAnchorController:
    """200 ms Little's Law inner loop + 2.0 s offered-demand anchor guarded by SimplexShield."""

    def __init__(self, scenario_cfg: ScenarioConfig, control_yaml: str | Path) -> None:
        self.scfg = scenario_cfg
        self.acfg = AnchorConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
        self.shcfg = ShieldConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
        self.agg = StateAggregator(self.acfg)
        self.shield = SimplexSafetyShield(self.shcfg, init_c=scenario_cfg.c_nom, init_r=scenario_cfg.r_init)
        self._last_macro_ms: int = -1
        self._curr_alpha: float = 1.0
        self._curr_target_r: int = scenario_cfg.r_init
        self._last_snap: control_pb2.PolicySnapshot | None = None

    def on_telemetry(self, window: control_pb2.TelemetryWindow, now_ms: int) -> control_pb2.PolicySnapshot:
        self.agg.observe(window)
        staleness = max(0.0, float(now_ms - window.window_end_unix_ms))
        c_base, r_anchor = self.agg.anchor_proposal(
            window,
            r_min=self.scfg.r_min,
            r_max=self.scfg.r_max,
            c_min=self.scfg.c_min,
            c_max=self.scfg.c_max,
        )

        if self._last_macro_ms < 0 or (now_ms - self._last_macro_ms) >= self.acfg.slow_tick_ms:
            self._last_macro_ms = now_ms
            dec = self.shield.step(
                now_ms=now_ms,
                win=window,
                prop_c=float(c_base),
                prop_r=float(r_anchor),
                anchor_c=c_base,
                anchor_r=r_anchor,
                lambda_admitted_rps=self.agg.lambda_admitted_1s,
                ewma_service_ms=self.agg.ewma_service_ms,
                staleness_ms=staleness,
                step_dt_s=self.acfg.slow_tick_ms / 1000.0,
            )
            self._curr_target_r = int(dec.snapshot.target_replicas)
            self._last_snap = dec.snapshot
            return dec.snapshot

        # Fast 200 ms inner-loop concurrency adjustment using latest ewma_service_ms.
        c_fast = self.agg.concurrency_from_alpha(
            self._curr_alpha, c_min=self.scfg.c_min, c_max=self.scfg.c_max
        )
        q_max = max(0, int(math.ceil(self.acfg.wait_queue_ratio * c_fast)))
        mode = self._last_snap.mode if self._last_snap is not None else control_pb2.CONTROL_MODE_BASELINE
        self.shield.epoch += 1
        return control_pb2.PolicySnapshot(
            epoch=self.shield.epoch,
            issued_unix_ms=now_ms,
            lease_ttl_ms=self.shcfg.lease_ttl_ms,
            per_replica_concurrency_limit=c_fast,
            target_replicas=self._curr_target_r,
            max_wait_queue_per_replica=q_max,
            mode=mode,
            reason="anchor_fast_inner",
        )


class QMPCLookaheadController:
    """Finite-horizon Queueing MPC optimizing (alpha, delta_R) over H=6 macro steps (12s)."""

    ALPHA_GRID = (0.60, 0.80, 1.00, 1.25)
    DELTA_R_GRID = (-1, 0, 1, 2, 4)

    def __init__(self, scenario_cfg: ScenarioConfig, control_yaml: str | Path) -> None:
        self.scfg = scenario_cfg
        self.acfg = AnchorConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
        self.shcfg = ShieldConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
        raw: dict[str, Any] = yaml.safe_load(Path(control_yaml).read_text(encoding="utf-8"))
        self.rew = raw.get("reward", {})
        self.agg = StateAggregator(self.acfg)
        self.shield = SimplexSafetyShield(self.shcfg, init_c=scenario_cfg.c_nom, init_r=scenario_cfg.r_init)

        self._last_macro_ms: int = -1
        self._curr_alpha: float = 1.0
        self._curr_target_r: int = scenario_cfg.r_init
        self._last_snap: control_pb2.PolicySnapshot | None = None

    def _usl_worker_cap_rps(self, c_per_pod: int, s_hat_s: float) -> float:
        n = max(1, c_per_pod)
        # Scale USL around estimated baseline mu_0 implied by current s_hat_s.
        mu_eff = 1.0 / max(s_hat_s, 1e-3)
        sigma = self.scfg.usl_sigma
        kappa = self.scfg.usl_kappa
        return (n * mu_eff) / (1.0 + sigma * (n - 1) + kappa * n * (n - 1))

    def _score_plan(
        self,
        win: control_pb2.TelemetryWindow,
        alpha: float,
        delta_r: int,
    ) -> float:
        horizon = 6
        dt_s = self.acfg.slow_tick_ms / 1000.0
        lam_nom = max(self.acfg.lambda_nom_rps, 1.0)
        w_good = float(self.rew.get("w_good", 1.0))
        w_viol = float(self.rew.get("w_viol", 2.0))
        w_shed = float(self.rew.get("w_shed", 0.4))
        w_cost = float(self.rew.get("w_cost", 1.2))
        w_boot = float(self.rew.get("w_boot", 0.05))
        w_slew = float(self.rew.get("w_slew", 0.05))

        s_hat_s = max(self.agg.ewma_service_ms, 5.0) / 1000.0
        c_t = self.agg.concurrency_from_alpha(alpha, c_min=self.scfg.c_min, c_max=self.scfg.c_max)
        pod_cap_rps = self._usl_worker_cap_rps(c_t, s_hat_s)

        # Predict arrival trajectory with damped velocity over 12s lookahead.
        lam0 = self.agg.lambda_offered_1s
        vel = self.agg.lambda_offered_1s - self.agg.lambda_offered_10s

        ready = float(win.active_ready_replicas)
        warm_short = float(win.warming_bucket_short)
        warm_mid = float(win.warming_bucket_mid)
        warm_long = float(win.warming_bucket_long)
        boot_steps = max(1, int(round(self.scfg.boot_median_s / dt_s)))

        target_alloc = max(self.scfg.r_min, min(self.scfg.r_max, int(ready + warm_short + warm_mid + warm_long + delta_r)))
        alloc_delta = target_alloc - int(ready + warm_short + warm_mid + warm_long)
        new_boot_arrival_h = boot_steps if alloc_delta > 0 else 999

        if alloc_delta < 0:
            ready = max(float(self.scfg.r_min), ready + alloc_delta)

        total_score = -w_boot * max(0, alloc_delta) - w_slew * abs(alpha - self._curr_alpha)
        gamma = 0.92
        for h in range(1, horizon + 1):
            if h == 1:
                ready = min(float(self.scfg.r_max), ready + warm_short)
            elif h == 3:
                ready = min(float(self.scfg.r_max), ready + warm_mid)
            elif h == 5:
                ready = min(float(self.scfg.r_max), ready + warm_long)
            if h == new_boot_arrival_h and alloc_delta > 0:
                ready = min(float(self.scfg.r_max), ready + alloc_delta)

            lam_h = max(0.0, lam0 + vel * (0.5 ** h))
            cap_h = ready * pod_cap_rps
            served_rps = min(lam_h, cap_h)
            shed_rps = max(0.0, lam_h - cap_h)
            # Penalize latency overload when alpha pushes concurrency beyond USL optimal c_nom.
            overload_ratio = max(0.0, (c_t - self.scfg.c_nom) / float(max(self.scfg.c_nom, 1)))
            viol_rps = served_rps * min(0.5, 0.25 * overload_ratio * overload_ratio)
            good_rps = max(0.0, served_rps - viol_rps)

            step_r = (
                (w_good * good_rps - w_viol * viol_rps - w_shed * shed_rps) / lam_nom
                - w_cost * (target_alloc / float(max(self.scfg.r_max, 1)))
            )
            total_score += (gamma ** (h - 1)) * step_r
        return total_score

    def on_telemetry(self, window: control_pb2.TelemetryWindow, now_ms: int) -> control_pb2.PolicySnapshot:
        self.agg.observe(window)
        staleness = max(0.0, float(now_ms - window.window_end_unix_ms))
        c_base, r_anchor = self.agg.anchor_proposal(
            window,
            r_min=self.scfg.r_min,
            r_max=self.scfg.r_max,
            c_min=self.scfg.c_min,
            c_max=self.scfg.c_max,
        )

        if self._last_macro_ms < 0 or (now_ms - self._last_macro_ms) >= self.acfg.slow_tick_ms:
            self._last_macro_ms = now_ms
            best_score = -1e18
            best_alpha = 1.0
            best_dr = 0
            for alpha in self.ALPHA_GRID:
                for dr in self.DELTA_R_GRID:
                    sc = self._score_plan(window, alpha, dr)
                    if sc > best_score:
                        best_score = sc
                        best_alpha = alpha
                        best_dr = dr

            self._curr_alpha = best_alpha
            c_prop = self.agg.concurrency_from_alpha(
                best_alpha, c_min=self.scfg.c_min, c_max=self.scfg.c_max
            )
            alloc_now = int(
                window.active_ready_replicas
                + window.warming_bucket_short
                + window.warming_bucket_mid
                + window.warming_bucket_long
            )
            r_prop = alloc_now + best_dr
            dec = self.shield.step(
                now_ms=now_ms,
                win=window,
                prop_c=float(c_prop),
                prop_r=float(r_prop),
                anchor_c=c_base,
                anchor_r=r_anchor,
                lambda_admitted_rps=self.agg.lambda_admitted_1s,
                ewma_service_ms=self.agg.ewma_service_ms,
                staleness_ms=staleness,
                step_dt_s=self.acfg.slow_tick_ms / 1000.0,
            )
            self._curr_target_r = int(dec.snapshot.target_replicas)
            self._last_snap = dec.snapshot
            return dec.snapshot

        c_fast = self.agg.concurrency_from_alpha(
            self._curr_alpha, c_min=self.scfg.c_min, c_max=self.scfg.c_max
        )
        q_max = max(0, int(math.ceil(self.acfg.wait_queue_ratio * c_fast)))
        mode = self._last_snap.mode if self._last_snap is not None else control_pb2.CONTROL_MODE_BASELINE
        self.shield.epoch += 1
        return control_pb2.PolicySnapshot(
            epoch=self.shield.epoch,
            issued_unix_ms=now_ms,
            lease_ttl_ms=self.shcfg.lease_ttl_ms,
            per_replica_concurrency_limit=c_fast,
            target_replicas=self._curr_target_r,
            max_wait_queue_per_replica=q_max,
            mode=mode,
            reason="qmpc_fast_inner",
        )


class ClairvoyantOracleController:
    """Non-causal upper bound knowing future arrivals tau_boot seconds ahead."""

    def __init__(self, scenario_cfg: ScenarioConfig, control_yaml: str | Path) -> None:
        self.scfg = scenario_cfg
        self.acfg = AnchorConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
        self.epoch = 0

    def on_telemetry(self, window: control_pb2.TelemetryWindow, now_ms: int) -> control_pb2.PolicySnapshot:
        self.epoch += 1
        t_s = now_ms / 1000.0
        now_rps = _rate_at_s(self.scfg, t_s)
        future_rps = _rate_at_s(self.scfg, min(self.scfg.duration_s, t_s + self.scfg.boot_median_s))
        lookahead_rps = max(now_rps, future_rps)

        # Ideal USL peak per-worker throughput at n* = c_nom
        n_opt = self.scfg.c_nom
        denom = 1.0 + self.scfg.usl_sigma * (n_opt - 1) + self.scfg.usl_kappa * n_opt * (n_opt - 1)
        peak_worker_rps = (n_opt * self.scfg.mu_0) / max(denom, 1e-9)
        r_target = int(math.ceil(lookahead_rps / max(0.85 * peak_worker_rps, 1.0)))
        r_target = max(self.scfg.r_min, min(self.scfg.r_max, r_target))

        q_max = max(0, int(math.ceil(self.acfg.wait_queue_ratio * n_opt)))
        return control_pb2.PolicySnapshot(
            epoch=self.epoch,
            issued_unix_ms=now_ms,
            lease_ttl_ms=1000,
            per_replica_concurrency_limit=n_opt,
            target_replicas=r_target,
            max_wait_queue_per_replica=q_max,
            mode=control_pb2.CONTROL_MODE_BASELINE,
            reason="clairvoyant_oracle",
        )


def build_baseline(name: str, scenario_cfg: ScenarioConfig, control_yaml: str | Path) -> Any:
    """Construct a named baseline controller configured consistently for scenario_cfg."""
    acfg = AnchorConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
    common_scaler_kw = dict(
        r_min=scenario_cfg.r_min,
        r_max=scenario_cfg.r_max,
        r_init=scenario_cfg.r_init,
    )
    common_lim_kw = dict(
        c_min=scenario_cfg.c_min,
        c_max=scenario_cfg.c_max,
        c_init=scenario_cfg.c_nom,
    )

    if name == "static_fixed_pool":
        return _LimiterScalerComposite(
            _FixedLimiter(scenario_cfg.c_nom),
            _FixedScaler(scenario_cfg.r_init),
            wait_queue_ratio=acfg.wait_queue_ratio,
            reason="static_fixed_pool",
        )
    if name == "static_uncapped_hpa":
        return _LimiterScalerComposite(
            _FixedLimiter(scenario_cfg.c_max),
            K8sHPAv2Scaler(**common_scaler_kw),
            wait_queue_ratio=acfg.wait_queue_ratio,
            reason="static_uncapped_hpa",
        )
    if name == "static_hpa":
        return _LimiterScalerComposite(
            _FixedLimiter(scenario_cfg.c_nom),
            K8sHPAv2Scaler(**common_scaler_kw),
            wait_queue_ratio=acfg.wait_queue_ratio,
            reason="static_hpa",
        )
    if name == "decoupled_gradient2_kpa":
        return _LimiterScalerComposite(
            EnvoyGradient2Limiter(**common_lim_kw),
            KnativeKPAScaler(c_target=float(scenario_cfg.c_nom), unmasked=False, **common_scaler_kw),
            wait_queue_ratio=acfg.wait_queue_ratio,
            reason="decoupled_gradient2_kpa",
        )
    if name == "unmasked_gradient2_kpa":
        return _LimiterScalerComposite(
            EnvoyGradient2Limiter(**common_lim_kw),
            KnativeKPAScaler(c_target=float(scenario_cfg.c_nom), unmasked=True, **common_scaler_kw),
            wait_queue_ratio=acfg.wait_queue_ratio,
            reason="unmasked_gradient2_kpa",
        )
    if name == "vegas_kpa":
        return _LimiterScalerComposite(
            NetflixVegasLimiter(slo_ms=scenario_cfg.slo_ms, **common_lim_kw),
            KnativeKPAScaler(c_target=float(scenario_cfg.c_nom), unmasked=False, **common_scaler_kw),
            wait_queue_ratio=acfg.wait_queue_ratio,
            reason="vegas_kpa",
        )
    if name == "codel_kpa":
        return _LimiterScalerComposite(
            CoDelDAGORLimiter(**common_lim_kw),
            KnativeKPAScaler(c_target=float(scenario_cfg.c_nom), unmasked=False, **common_scaler_kw),
            wait_queue_ratio=acfg.wait_queue_ratio,
            reason="codel_kpa",
        )
    if name == "little_law_anchor":
        return LittleLawAnchorController(scenario_cfg, control_yaml)
    if name == "qmpc_lookahead":
        return QMPCLookaheadController(scenario_cfg, control_yaml)
    if name == "clairvoyant_oracle":
        return ClairvoyantOracleController(scenario_cfg, control_yaml)
    raise ValueError(f"Unknown baseline policy: {name}. Valid: {BASELINE_NAMES}")
