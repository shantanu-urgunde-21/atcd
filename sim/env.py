from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from atcd.v1 import control_pb2
from control.shield import ShieldConfig, SimplexSafetyShield
from control.state import AnchorConfig, RunningMeanStd, StateAggregator
from sim.metrics import LogLinearHistogram, summarize_episode
from sim.trace import NS_PER_MS, NS_PER_S, ScenarioConfig, generate_trace, load_scenarios
from sim.engine import SimulatorEngine

DELTA_ALPHA: tuple[float, ...] = (-0.40, -0.25, -0.10, 0.0, 0.10, 0.25, 0.50)
DELTA_R: tuple[int, ...] = (-2, -1, 0, 1, 2, 4)
DIRECT_ALPHA: tuple[float, ...] = (0.40, 0.60, 0.80, 1.00, 1.20, 1.50, 1.80)


class ATCDEnv(gym.Env):
    """Gymnasium environment wrapping SimulatorEngine at 2.0s macro RL steps
    with 200ms Little's Law inner-loop updates and SimplexSafetyShield.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenarios_yaml: str | Path,
        control_yaml: str | Path,
        *,
        scenario_names: tuple[str, ...] = (
            "steady_diurnal",
            "flash_burst_4x",
            "gray_failure_stragglers",
            "transient_stall_retry_storm",
        ),
        mode: str = "residual",
        zero_pipeline_state: bool = False,
        randomize: bool = True,
        train_duration_s: float | None = 60.0,
        enable_shield: bool = True,
        obs_rms: RunningMeanStd | None = None,
        update_obs_rms: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("residual", "direct"):
            raise ValueError(f"Unknown mode '{mode}'; expected 'residual' or 'direct'")
        self.scenarios_map = load_scenarios(scenarios_yaml)
        self.control_yaml = Path(control_yaml)
        self.scenario_names = scenario_names
        self.mode = mode
        self.zero_pipeline_state = zero_pipeline_state
        self.randomize = randomize
        self.train_duration_s = train_duration_s
        self.enable_shield = enable_shield
        self.update_obs_rms = update_obs_rms

        raw_ctrl: dict[str, Any] = yaml.safe_load(self.control_yaml.read_text(encoding="utf-8"))
        self.reward_cfg = raw_ctrl.get("reward", {})

        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(20,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([len(DELTA_ALPHA), len(DELTA_R)])

        self.obs_rms = obs_rms if obs_rms is not None else RunningMeanStd(shape=(20,))
        self._rng = np.random.default_rng(0)
        self._episode_idx = 0

        # Active episode objects
        self.scfg: ScenarioConfig = self.scenarios_map[self.scenario_names[0]]
        self.acfg = AnchorConfig.from_yaml(self.control_yaml, slo_ms=self.scfg.slo_ms)
        self.shcfg = ShieldConfig.from_yaml(self.control_yaml, slo_ms=self.scfg.slo_ms)
        self.agg = StateAggregator(self.acfg)
        self.shield = SimplexSafetyShield(self.shcfg)
        self.engine: SimulatorEngine | None = None
        self._latest_win: control_pb2.TelemetryWindow | None = None
        self._prev_alpha: float = 1.0
        self._prev_totals: tuple[int, int, int] = (0, 0, 0)
        self._prev_r_alloc: int = 4

    def _raw_state_from_win(self, win: control_pb2.TelemetryWindow) -> np.ndarray:
        state = self.agg.build_state(
            win,
            prev_c=self.shield.prev_c,
            c_max=self.scfg.c_max,
            r_max=self.scfg.r_max,
            cooldown_rem_s=self.shield.cooldown_rem_s,
            scale_down_cooldown_s=self.shcfg.scale_down_cooldown_s,
            staleness_ms=self.scfg.obs_lag_ms,
        )
        if self.zero_pipeline_state:
            # Ablation #5: hide warming-pipeline features [14..16]
            state[14:17] = 0.0
        return state

    def _normalize_obs(self, raw_state: np.ndarray) -> np.ndarray:
        if self.update_obs_rms:
            self.obs_rms.update(raw_state)
        return self.obs_rms.normalize(raw_state, clip=5.0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._episode_idx += 1

        scen_name = self.scenario_names[0]
        if options and "scenario" in options:
            scen_name = str(options["scenario"])
        elif self.randomize:
            idx = int(self._rng.integers(0, len(self.scenario_names)))
            scen_name = self.scenario_names[idx]

        base_cfg = self.scenarios_map[scen_name]
        if self.train_duration_s is not None and not (options and options.get("full_duration", False)):
            dur_s = min(float(self.train_duration_s), base_cfg.duration_s)
        else:
            dur_s = base_cfg.duration_s

        if self.randomize:
            boot_med = base_cfg.boot_median_s * float(self._rng.uniform(0.75, 1.25))
            obs_lag = float(self._rng.uniform(50.0, 300.0))
            cfg = replace(base_cfg, duration_s=dur_s, boot_median_s=boot_med, obs_lag_ms=obs_lag)
        else:
            cfg = replace(base_cfg, duration_s=dur_s)

        trace_seed = int(seed) if seed is not None else int(self._rng.integers(0, 2**31 - 1))
        trace = generate_trace(cfg, seed=trace_seed)

        self.scfg = cfg
        self.acfg = AnchorConfig.from_yaml(self.control_yaml, slo_ms=cfg.slo_ms)
        self.shcfg = ShieldConfig.from_yaml(self.control_yaml, slo_ms=cfg.slo_ms)
        self.agg = StateAggregator(self.acfg)
        self.shield = SimplexSafetyShield(self.shcfg, init_c=cfg.c_nom, init_r=cfg.r_init)
        self.engine = SimulatorEngine(cfg, trace, fast_tick_ms=self.acfg.fast_tick_ms)

        self._prev_alpha = 1.0
        self._prev_totals = (0, 0, 0)
        self._prev_r_alloc = cfg.r_init

        # Advance first fast tick (200 ms) so initial telemetry window is populated.
        win = self.engine.step_until(self.engine.fast_tick_ns, controller=None)
        assert win is not None
        self._latest_win = win
        self.agg.observe(win)
        raw_state = self._raw_state_from_win(win)
        obs = self._normalize_obs(raw_state)
        return obs, {"scenario": scen_name, "trace_seed": trace_seed}

    def step(self, action: np.ndarray | tuple[int, int] | list[int]) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.engine is not None and self._latest_win is not None
        a0 = int(action[0])
        a1 = int(action[1])
        win = self._latest_win

        c_base, r_anchor = self.agg.anchor_proposal(
            win,
            r_min=self.scfg.r_min,
            r_max=self.scfg.r_max,
            c_min=self.scfg.c_min,
            c_max=self.scfg.c_max,
        )

        if self.mode == "residual":
            alpha_t = max(0.3, min(2.0, 1.0 + DELTA_ALPHA[a0]))
            prop_r = float(r_anchor + DELTA_R[a1])
        else:
            alpha_t = DIRECT_ALPHA[a0]
            alloc_now = int(
                win.active_ready_replicas
                + win.warming_bucket_short
                + win.warming_bucket_mid
                + win.warming_bucket_long
            )
            prop_r = float(alloc_now + DELTA_R[a1])

        prop_c = float(
            self.agg.concurrency_from_alpha(alpha_t, c_min=self.scfg.c_min, c_max=self.scfg.c_max)
        )

        now_ms = self.engine.now_ns // NS_PER_MS
        if self.enable_shield:
            dec = self.shield.step(
                now_ms=now_ms,
                win=win,
                prop_c=prop_c,
                prop_r=prop_r,
                anchor_c=c_base,
                anchor_r=r_anchor,
                lambda_admitted_rps=self.agg.lambda_admitted_1s,
                ewma_service_ms=self.agg.ewma_service_ms,
                staleness_ms=0.0,
                step_dt_s=self.acfg.slow_tick_ms / 1000.0,
            )
            snap = dec.snapshot
        else:
            c_clamped = max(self.scfg.c_min, min(self.scfg.c_max, int(round(prop_c))))
            r_clamped = max(self.scfg.r_min, min(self.scfg.r_max, int(round(prop_r))))
            q_max = max(0, int(math.ceil(self.acfg.wait_queue_ratio * c_clamped)))
            snap = control_pb2.PolicySnapshot(
                epoch=self.shield.epoch + 1,
                issued_unix_ms=now_ms,
                lease_ttl_ms=self.shcfg.lease_ttl_ms,
                per_replica_concurrency_limit=c_clamped,
                target_replicas=r_clamped,
                max_wait_queue_per_replica=q_max,
                mode=control_pb2.CONTROL_MODE_RL,
                reason="unshielded",
            )
            self.shield.epoch += 1
            self.shield.prev_c = c_clamped
            self.shield.prev_r = r_clamped

        self.engine.apply_policy(snap, self.engine.now_ns)

        # Advance 2.0 s macro step in 200 ms fast-tick increments, updating inner Little's Law C_t.
        slow_ns = self.acfg.slow_tick_ms * NS_PER_MS
        macro_end_ns = min(self.engine.now_ns + slow_ns, self.scfg.duration_ns)
        target_r = int(snap.target_replicas)
        while self.engine.now_ns < macro_end_ns:
            nxt_ns = min(self.engine.now_ns + self.engine.fast_tick_ns, macro_end_ns)
            sub_win = self.engine.step_until(nxt_ns, controller=None)
            if sub_win is not None:
                self._latest_win = sub_win
                self.agg.observe(sub_win)
                c_inner = self.agg.concurrency_from_alpha(
                    alpha_t, c_min=self.scfg.c_min, c_max=self.scfg.c_max
                )
                self.engine.policy_limit = c_inner
                self.engine.policy_wait_queue = max(
                    0, int(math.ceil(self.acfg.wait_queue_ratio * c_inner))
                )
                self.shield.prev_c = c_inner

        # Compute macro-step reward deltas
        g_now = self.engine.completed_on_slo
        v_now = self.engine.completed_late + self.engine.timeouts_and_errors
        s_now = self.engine.fast_shed_total
        g_prev, v_prev, s_prev = self._prev_totals
        d_g = g_now - g_prev
        d_v = v_now - v_prev
        d_s = s_now - s_prev
        self._prev_totals = (g_now, v_now, s_now)

        w_good = float(self.reward_cfg.get("w_good", 1.0))
        w_viol = float(self.reward_cfg.get("w_viol", 2.0))
        w_shed = float(self.reward_cfg.get("w_shed", 0.4))
        w_cost = float(self.reward_cfg.get("w_cost", 1.2))
        w_boot = float(self.reward_cfg.get("w_boot", 0.05))
        w_slew = float(self.reward_cfg.get("w_slew", 0.05))

        denom = max(self.acfg.lambda_nom_rps * (self.acfg.slow_tick_ms / 1000.0), 1.0)
        r_alloc = len(self.engine.ready_ids) + len(self.engine.warming_ids)
        boot_pos = max(0, target_r - self._prev_r_alloc)
        self._prev_r_alloc = target_r

        reward = (
            (w_good * d_g - w_viol * d_v - w_shed * d_s) / denom
            - w_cost * (r_alloc / float(max(self.scfg.r_max, 1)))
            - w_boot * boot_pos
            - w_slew * abs(alpha_t - self._prev_alpha)
        )
        self._prev_alpha = alpha_t

        terminated = self.engine.now_ns >= self.scfg.duration_ns
        raw_state = self._raw_state_from_win(self._latest_win)
        obs = self._normalize_obs(raw_state)

        info: dict[str, Any] = {}
        if terminated:
            self.engine._update_billing(self.scfg.duration_ns)
            info["episode_metrics"] = summarize_episode(
                scenario=self.scfg.name,
                seed=self.engine.trace.seed,
                duration_s=self.scfg.duration_s,
                primary_arrivals=len(self.engine.trace),
                total_attempts=self.engine.total_attempts,
                admitted_attempts=self.engine.admitted_attempts,
                fast_shed_total=self.engine.fast_shed_total,
                completed_on_slo=self.engine.completed_on_slo,
                completed_late=self.engine.completed_late,
                timeouts_and_errors=self.engine.timeouts_and_errors,
                critical_arrivals=self.engine.critical_arrivals,
                critical_on_slo=self.engine.critical_on_slo,
                critical_shed=self.engine.critical_shed,
                latency_hist=self.engine.episode_hist,
                billed_replica_seconds=self.engine.billed_replica_seconds,
                total_replica_delta_abs=self.engine.total_replica_delta_abs,
                macro_ticks=self.engine.macro_ticks,
                shield_clamped_ticks=self.engine.shield_clamped_ticks,
                shield_fallback_ticks=self.engine.shield_fallback_ticks,
            )

        return obs, float(reward), terminated, False, info
