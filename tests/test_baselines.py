from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from atcd.v1 import control_pb2
from control.baselines import (
    BASELINE_NAMES,
    EnvoyGradient2Limiter,
    build_baseline,
)
from sim.engine import SimulatorEngine
from sim.trace import generate_trace, load_scenarios

SCENARIOS_PATH = Path(__file__).resolve().parents[1] / "configs" / "scenarios.yaml"
CONTROL_PATH = Path(__file__).resolve().parents[1] / "configs" / "control.yaml"


def test_all_baselines_smoke_and_bounds() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    cfg = replace(scenarios["flash_burst_4x"], duration_s=20.0, burst_start_s=4.0, burst_end_s=12.0)
    trace = generate_trace(cfg, seed=7)

    for name in BASELINE_NAMES:
        ctrl = build_baseline(name, cfg, CONTROL_PATH)
        eng = SimulatorEngine(cfg, trace)
        m = eng.run(ctrl)
        assert m.slo_goodput_rps > 100.0, f"{name} produced suspiciously low goodput: {m}"
        assert m.mean_billed_replicas >= cfg.r_min - 1e-6
        assert m.mean_billed_replicas <= cfg.r_max + 1e-6


def test_demand_masking_reproduction_on_flash_burst() -> None:
    """Mandatory Phase 2 gate: verify decoupled Envoy Gradient2 + KPA suffers
    demand masking under flash burst while offered-demand controllers scale out.
    """
    scenarios = load_scenarios(SCENARIOS_PATH)
    cfg = scenarios["flash_burst_4x"]
    trace = generate_trace(cfg, seed=42)

    results = {}
    for pol in ("decoupled_gradient2_kpa", "little_law_anchor", "qmpc_lookahead", "clairvoyant_oracle"):
        ctrl = build_baseline(pol, cfg, CONTROL_PATH)
        eng = SimulatorEngine(cfg, trace)
        results[pol] = eng.run(ctrl)

    decoupled = results["decoupled_gradient2_kpa"]
    anchor = results["little_law_anchor"]
    qmpc = results["qmpc_lookahead"]
    oracle = results["clairvoyant_oracle"]

    # Demand masking keeps decoupled KPA under-provisioned while shedding heavily.
    assert decoupled.mean_billed_replicas < 0.70 * anchor.mean_billed_replicas, (
        f"Expected demand masking under-scaling: decoupled={decoupled.mean_billed_replicas:.2f}, "
        f"anchor={anchor.mean_billed_replicas:.2f}"
    )
    assert decoupled.fast_shed_fraction > 0.35

    # Coordinated controllers beat decoupled Gradient2 + KPA by a wide margin.
    assert anchor.slo_goodput_rps > 1.35 * decoupled.slo_goodput_rps
    assert qmpc.slo_goodput_rps > 1.35 * decoupled.slo_goodput_rps
    assert oracle.slo_goodput_rps >= anchor.slo_goodput_rps


def test_envoy_minrtt_probing_cliffs_triggered() -> None:
    limiter = EnvoyGradient2Limiter(
        c_min=2,
        c_max=80,
        c_init=15,
        probe_interval_s=30.0,
        probe_ticks=3,
        probe_c=3,
    )
    win = control_pb2.TelemetryWindow(
        seq_id=1,
        window_duration_ms=200,
        arrivals_total=300,
        admitted_total=250,
        p50_latency_ms=25.0,
        p95_latency_ms=45.0,
        ewma_service_ms=22.0,
    )
    caps = [limiter.update(win, now_ms=i * 200) for i in range(1, 200)]
    probe_drops = sum(1 for c in caps if c == 3)
    assert probe_drops >= 3, f"Expected cyclic minRTT probe drops to C=3, got {caps}"
