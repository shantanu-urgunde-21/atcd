from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from atcd.v1 import control_pb2
from control.shield import ShieldConfig, SimplexSafetyShield

CONTROL_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "control.yaml"


def _make_win(
    *,
    arrivals: int = 200,
    admitted: int = 180,
    shed: int = 20,
    on_slo: int = 175,
    timeouts: int = 0,
    p99_ms: float = 65.0,
    svc_ms: float = 22.0,
    ready: int = 4,
    dur_ms: int = 200,
) -> control_pb2.TelemetryWindow:
    return control_pb2.TelemetryWindow(
        seq_id=1,
        window_end_unix_ms=1000,
        window_duration_ms=dur_ms,
        arrivals_total=arrivals,
        admitted_total=admitted,
        fast_shed_total=shed,
        completed_on_slo=on_slo,
        completed_late=max(0, admitted - on_slo - timeouts),
        timeouts_and_errors=timeouts,
        p50_latency_ms=svc_ms,
        p95_latency_ms=0.8 * p99_ms,
        p99_latency_ms=p99_ms,
        ewma_service_ms=svc_ms,
        active_ready_replicas=ready,
    )


def test_shield_adversarial_fuzz_zero_invariant_violations() -> None:
    cfg = ShieldConfig.from_yaml(CONTROL_CFG_PATH)
    shield = SimplexSafetyShield(cfg, init_c=15, init_r=4)
    rng = np.random.default_rng(123)

    bad_vals = [float("nan"), float("inf"), float("-inf"), -500.0, 99999.0, 0.0, 20.0]
    prev_r = 4
    for step_idx in range(1000):
        prop_c = float(rng.choice(bad_vals))
        prop_r = float(rng.choice(bad_vals))
        inf_ms = float(rng.choice([0.5, 2.0, 25.0, float("nan")]))
        stale_ms = float(rng.choice([50.0, 200.0, 1200.0]))
        z_max = float(rng.choice([0.5, 4.0, 7.0, float("inf")]))

        dec = shield.step(
            now_ms=step_idx * 2000,
            win=_make_win(ready=prev_r),
            prop_c=prop_c,
            prop_r=prop_r,
            anchor_c=12,
            anchor_r=6,
            lambda_admitted_rps=400.0,
            ewma_service_ms=22.0,
            inference_ms=inf_ms,
            staleness_ms=stale_ms,
            z_max=z_max,
            enable_db_detector=False,
        )
        snap = dec.snapshot
        assert cfg.c_min <= snap.per_replica_concurrency_limit <= cfg.c_max
        assert cfg.r_min <= snap.target_replicas <= cfg.r_max
        delta_r = int(snap.target_replicas) - prev_r
        assert delta_r <= cfg.max_scale_up_step
        assert delta_r >= -cfg.max_scale_down_step
        prev_r = int(snap.target_replicas)


def test_shield_fallback_hysteresis_and_relapse() -> None:
    cfg = ShieldConfig.from_yaml(CONTROL_CFG_PATH)
    shield = SimplexSafetyShield(cfg, init_c=15, init_r=4)

    # Inject inference timeout -> immediate fallback
    d0 = shield.step(
        now_ms=0,
        win=_make_win(),
        prop_c=18.0,
        prop_r=8.0,
        anchor_c=14,
        anchor_r=5,
        lambda_admitted_rps=400.0,
        ewma_service_ms=22.0,
        inference_ms=25.0,
    )
    assert d0.state_name == SimplexSafetyShield.FALLBACK_BASELINE
    assert d0.snapshot.mode == control_pb2.CONTROL_MODE_FALLBACK
    assert d0.snapshot.per_replica_concurrency_limit == 14

    # 9 consecutive healthy ticks remain in RECOVERY_PROBE
    for i in range(1, 10):
        di = shield.step(
            now_ms=i * 2000,
            win=_make_win(p99_ms=70.0),
            prop_c=18.0,
            prop_r=5.0,
            anchor_c=14,
            anchor_r=5,
            lambda_admitted_rps=400.0,
            ewma_service_ms=22.0,
        )
        assert di.state_name == SimplexSafetyShield.RECOVERY_PROBE

    # Relapse on unhealthy tick resets streak back to FALLBACK_BASELINE
    d_relapse = shield.step(
        now_ms=20000,
        win=_make_win(p99_ms=260.0),
        prop_c=18.0,
        prop_r=5.0,
        anchor_c=14,
        anchor_r=5,
        lambda_admitted_rps=400.0,
        ewma_service_ms=22.0,
    )
    assert d_relapse.state_name == SimplexSafetyShield.FALLBACK_BASELINE

    # Full 10 uninterrupted healthy ticks restore NORMAL_RL
    for i in range(1, 10):
        di = shield.step(
            now_ms=20000 + i * 2000,
            win=_make_win(p99_ms=70.0),
            prop_c=18.0,
            prop_r=5.0,
            anchor_c=14,
            anchor_r=5,
            lambda_admitted_rps=400.0,
            ewma_service_ms=22.0,
        )
        assert di.state_name == SimplexSafetyShield.RECOVERY_PROBE

    d_rec = shield.step(
        now_ms=40000,
        win=_make_win(p99_ms=70.0),
        prop_c=18.0,
        prop_r=5.0,
        anchor_c=14,
        anchor_r=5,
        lambda_admitted_rps=400.0,
        ewma_service_ms=22.0,
    )
    assert d_rec.state_name == SimplexSafetyShield.NORMAL_RL
    assert d_rec.snapshot.per_replica_concurrency_limit == 18


def test_shield_ood_annealing_and_downstream_db_lock() -> None:
    cfg = ShieldConfig.from_yaml(CONTROL_CFG_PATH)
    shield = SimplexSafetyShield(cfg, init_c=20, init_r=4)

    # Extreme OOD z_max >= 5.5 snaps proposal cleanly to analytical anchor.
    d_ood = shield.step(
        now_ms=0,
        win=_make_win(ready=4, on_slo=180, svc_ms=20.0),
        prop_c=75.0,
        prop_r=16.0,
        anchor_c=15,
        anchor_r=6,
        lambda_admitted_rps=300.0,
        ewma_service_ms=20.0,
        z_max=6.0,
    )
    assert d_ood.state_name == SimplexSafetyShield.SHIELD_CLAMPED
    assert math.isclose(d_ood.ood_trust, 0.0)
    assert d_ood.snapshot.per_replica_concurrency_limit == 15
    assert d_ood.snapshot.target_replicas == 6

    # Next tick: ready replicas grew (4 -> 6), goodput dropped (180 -> 160), latency jumped (+50%).
    # Downstream DB lock must block scaling beyond 6 and clamp C_t <= floor(0.8 * prev_c).
    d_db = shield.step(
        now_ms=2000,
        win=_make_win(ready=6, on_slo=160, svc_ms=32.0),
        prop_c=20.0,
        prop_r=10.0,
        anchor_c=15,
        anchor_r=10,
        lambda_admitted_rps=300.0,
        ewma_service_ms=32.0,
    )
    assert d_db.db_locked is True
    assert d_db.snapshot.target_replicas <= 6
    assert d_db.snapshot.per_replica_concurrency_limit <= 12
