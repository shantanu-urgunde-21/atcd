from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from atcd.v1 import control_pb2
from control.shield import ShieldConfig, SimplexSafetyShield
from control.state import AnchorConfig, RunningMeanStd, StateAggregator
from sim.env import DELTA_ALPHA, DELTA_R, DIRECT_ALPHA
from sim.trace import ScenarioConfig


class NumpyMLPActor:
    """Zero-PyTorch pure-NumPy forward pass for the 20 -> 64 -> 64 -> (7, 6) Tanh MLP."""

    def __init__(self, weights: dict[str, Any]) -> None:
        self.w1 = np.asarray(weights["fc1_weight"], dtype=np.float32)  # (64, 20)
        self.b1 = np.asarray(weights["fc1_bias"], dtype=np.float32)    # (64,)
        self.w2 = np.asarray(weights["fc2_weight"], dtype=np.float32)  # (64, 64)
        self.b2 = np.asarray(weights["fc2_bias"], dtype=np.float32)    # (64,)
        self.wa = np.asarray(weights["head_alpha_weight"], dtype=np.float32)  # (7, 64)
        self.ba = np.asarray(weights["head_alpha_bias"], dtype=np.float32)    # (7,)
        self.wr = np.asarray(weights["head_r_weight"], dtype=np.float32)      # (6, 64)
        self.br = np.asarray(weights["head_r_bias"], dtype=np.float32)        # (6,)

    def logits(self, norm_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(norm_obs, dtype=np.float32)
        h1 = np.tanh(self.w1 @ x + self.b1)
        h2 = np.tanh(self.w2 @ h1 + self.b2)
        logits_a = self.wa @ h2 + self.ba
        logits_r = self.wr @ h2 + self.br
        return logits_a, logits_r

    def act_deterministic(self, norm_obs: np.ndarray) -> tuple[int, int]:
        la, lr = self.logits(norm_obs)
        return int(np.argmax(la)), int(np.argmax(lr))


class RLPolicyController:
    """Controller implementing on_telemetry using exported NumpyMLPActor + SimplexSafetyShield."""

    def __init__(
        self,
        *,
        actor: NumpyMLPActor,
        obs_rms: RunningMeanStd,
        mode: str,
        zero_pipeline_state: bool,
        scenario_cfg: ScenarioConfig,
        control_yaml: str | Path,
        enable_shield: bool = True,
    ) -> None:
        self.actor = actor
        self.obs_rms = obs_rms
        self.mode = mode
        self.zero_pipeline_state = zero_pipeline_state
        self.scfg = scenario_cfg
        self.enable_shield = enable_shield

        self.acfg = AnchorConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
        self.shcfg = ShieldConfig.from_yaml(control_yaml, slo_ms=scenario_cfg.slo_ms)
        self.agg = StateAggregator(self.acfg)
        self.shield = SimplexSafetyShield(self.shcfg, init_c=scenario_cfg.c_nom, init_r=scenario_cfg.r_init)

        self._last_macro_ms: int = -1
        self._curr_alpha: float = 1.0
        self._curr_target_r: int = scenario_cfg.r_init
        self._last_snap: control_pb2.PolicySnapshot | None = None

    @classmethod
    def from_json(
        cls,
        bundle_path: str | Path,
        scenario_cfg: ScenarioConfig,
        control_yaml: str | Path,
        *,
        enable_shield: bool = True,
    ) -> RLPolicyController:
        raw = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
        actor = NumpyMLPActor(raw["weights"])
        obs_rms = RunningMeanStd.from_dict(raw["obs_rms"])
        meta = raw.get("meta", {})
        return cls(
            actor=actor,
            obs_rms=obs_rms,
            mode=str(meta.get("mode", "residual")),
            zero_pipeline_state=bool(meta.get("zero_pipeline_state", False)),
            scenario_cfg=scenario_cfg,
            control_yaml=control_yaml,
            enable_shield=enable_shield,
        )

    def on_telemetry(self, window: control_pb2.TelemetryWindow, now_ms: int) -> control_pb2.PolicySnapshot:
        self.agg.observe(window)
        staleness_ms = max(0.0, float(now_ms - window.window_end_unix_ms))
        c_base, r_anchor = self.agg.anchor_proposal(
            window,
            r_min=self.scfg.r_min,
            r_max=self.scfg.r_max,
            c_min=self.scfg.c_min,
            c_max=self.scfg.c_max,
        )

        if self._last_macro_ms < 0 or (now_ms - self._last_macro_ms) >= self.acfg.slow_tick_ms:
            self._last_macro_ms = now_ms
            raw_state = self.agg.build_state(
                window,
                prev_c=self.shield.prev_c,
                c_max=self.scfg.c_max,
                r_max=self.scfg.r_max,
                cooldown_rem_s=self.shield.cooldown_rem_s,
                scale_down_cooldown_s=self.shcfg.scale_down_cooldown_s,
                staleness_ms=staleness_ms,
            )
            if self.zero_pipeline_state:
                raw_state[14:17] = 0.0

            z_max = self.obs_rms.max_abs_z(raw_state)
            norm_obs = self.obs_rms.normalize(raw_state, clip=5.0)

            t0 = time.perf_counter()
            idx_a, idx_r = self.actor.act_deterministic(norm_obs)
            inf_ms = (time.perf_counter() - t0) * 1000.0

            if self.mode == "residual":
                alpha_t = max(0.3, min(2.0, 1.0 + DELTA_ALPHA[idx_a]))
                prop_r = float(r_anchor + DELTA_R[idx_r])
            else:
                alpha_t = DIRECT_ALPHA[idx_a]
                alloc_now = int(
                    window.active_ready_replicas
                    + window.warming_bucket_short
                    + window.warming_bucket_mid
                    + window.warming_bucket_long
                )
                prop_r = float(alloc_now + DELTA_R[idx_r])

            prop_c = float(
                self.agg.concurrency_from_alpha(alpha_t, c_min=self.scfg.c_min, c_max=self.scfg.c_max)
            )

            if self.enable_shield:
                dec = self.shield.step(
                    now_ms=now_ms,
                    win=window,
                    prop_c=prop_c,
                    prop_r=prop_r,
                    anchor_c=c_base,
                    anchor_r=r_anchor,
                    lambda_admitted_rps=self.agg.lambda_admitted_1s,
                    ewma_service_ms=self.agg.ewma_service_ms,
                    inference_ms=inf_ms,
                    staleness_ms=staleness_ms,
                    z_max=z_max,
                    step_dt_s=self.acfg.slow_tick_ms / 1000.0,
                )
                snap = dec.snapshot
                if dec.state_name in (SimplexSafetyShield.FALLBACK_BASELINE, SimplexSafetyShield.RECOVERY_PROBE):
                    self._curr_alpha = 1.0
                else:
                    self._curr_alpha = 1.0 + dec.ood_trust * (alpha_t - 1.0)
                self._curr_target_r = int(snap.target_replicas)
                self._last_snap = snap
                return snap

            c_clamped = max(self.scfg.c_min, min(self.scfg.c_max, int(round(prop_c))))
            r_clamped = max(self.scfg.r_min, min(self.scfg.r_max, int(round(prop_r))))
            q_max = max(0, int(math.ceil(self.acfg.wait_queue_ratio * c_clamped)))
            self._curr_alpha = alpha_t
            self._curr_target_r = r_clamped
            self.shield.epoch += 1
            snap = control_pb2.PolicySnapshot(
                epoch=self.shield.epoch,
                issued_unix_ms=now_ms,
                lease_ttl_ms=self.shcfg.lease_ttl_ms,
                per_replica_concurrency_limit=c_clamped,
                target_replicas=r_clamped,
                max_wait_queue_per_replica=q_max,
                mode=control_pb2.CONTROL_MODE_RL,
                reason="rl_unshielded",
            )
            self._last_snap = snap
            return snap

        # Fast 200 ms inner-loop update tracking live ewma_service_ms.
        c_fast = self.agg.concurrency_from_alpha(
            self._curr_alpha, c_min=self.scfg.c_min, c_max=self.scfg.c_max
        )
        q_max = max(0, int(math.ceil(self.acfg.wait_queue_ratio * c_fast)))
        mode = self._last_snap.mode if self._last_snap is not None else control_pb2.CONTROL_MODE_RL
        epoch = self._last_snap.epoch if self._last_snap is not None else 0
        return control_pb2.PolicySnapshot(
            epoch=epoch,
            issued_unix_ms=now_ms,
            lease_ttl_ms=self.shcfg.lease_ttl_ms,
            per_replica_concurrency_limit=c_fast,
            target_replicas=self._curr_target_r,
            max_wait_queue_per_replica=q_max,
            mode=mode,
            reason="rl_fast_inner",
        )
