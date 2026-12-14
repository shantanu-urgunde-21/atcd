from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from atcd.v1 import control_pb2
from sim.engine import SimulatorEngine
from sim.trace import load_scenarios, generate_trace

SCENARIOS_PATH = Path(__file__).resolve().parents[1] / "configs" / "scenarios.yaml"


class FixedPolicyController:
    def __init__(self, conc_limit: int, target_replicas: int, wait_queue: int = 0) -> None:
        self.conc_limit = conc_limit
        self.target_replicas = target_replicas
        self.wait_queue = wait_queue
        self.epoch = 0

    def on_telemetry(self, window: control_pb2.TelemetryWindow, now_ms: int) -> control_pb2.PolicySnapshot:
        self.epoch += 1
        return control_pb2.PolicySnapshot(
            epoch=self.epoch,
            issued_unix_ms=now_ms,
            lease_ttl_ms=1000,
            per_replica_concurrency_limit=self.conc_limit,
            target_replicas=self.target_replicas,
            max_wait_queue_per_replica=self.wait_queue,
            mode=control_pb2.CONTROL_MODE_BASELINE,
            reason="fixed",
        )


def test_crn_trace_bit_exact_invariance_across_divergent_policies() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    cfg = replace(
        scenarios["flash_burst_4x"],
        duration_s=20.0,
        base_rps=600.0,
        burst_rps=1200.0,
        burst_start_s=5.0,
        burst_end_s=15.0,
    )

    trace_a = generate_trace(cfg, seed=42)
    trace_b = generate_trace(cfg, seed=42)
    assert trace_a.trace_digest() == trace_b.trace_digest()

    eng_shed = SimulatorEngine(cfg, trace_a, init_concurrency_limit=2, init_wait_queue=0)
    m_shed = eng_shed.run(FixedPolicyController(conc_limit=2, target_replicas=4, wait_queue=0))

    eng_open = SimulatorEngine(cfg, trace_b, init_concurrency_limit=15, init_wait_queue=4)
    m_open = eng_open.run(FixedPolicyController(conc_limit=15, target_replicas=4, wait_queue=4))

    assert m_shed.primary_arrivals == m_open.primary_arrivals
    assert m_shed.admitted_attempts + m_shed.fast_shed_total <= m_shed.total_attempts
    assert m_open.admitted_attempts + m_open.fast_shed_total <= m_open.total_attempts
    assert m_shed.fast_shed_total > m_open.fast_shed_total * 2
    assert trace_a.trace_digest() == trace_b.trace_digest()


def test_gunther_usl_retrograde_throughput_collapse() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    # Single saturated worker: compare C=5, C=15 (USL peak n*=15), and C=60 (thrashing collapse).
    base_cfg = replace(
        scenarios["steady_diurnal"],
        duration_s=15.0,
        arrival_profile="constant",
        base_rps=600.0,
        r_min=1,
        r_init=1,
        r_max=1,
        c_max=80,
        slo_ms=500.0,
        client_timeout_ms=2000.0,
        max_retries=0,
    )
    trace = generate_trace(base_cfg, seed=7)

    results = {}
    for cap in (5, 15, 60):
        eng = SimulatorEngine(base_cfg, trace, init_concurrency_limit=cap, init_wait_queue=0)
        m = eng.run(FixedPolicyController(conc_limit=cap, target_replicas=1, wait_queue=0))
        results[cap] = (m.completed_on_slo + m.completed_late) / base_cfg.duration_s

    assert results[15] > 300.0, f"Expected peak near 353 req/s, got {results[15]:.1f}"
    assert results[15] > results[5], f"Expected n*=15 > C=5, got {results}"
    assert results[60] < 0.60 * results[15], f"Expected >40% USL collapse at C=60, got {results}"


def test_priority_watermarks_and_lifo_codel_sojourn_gate() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    # 4 replicas (~1415 req/s peak) hit by 3000 req/s (~2.1x overload) with mixed priorities.
    cfg = replace(
        scenarios["flash_burst_4x"],
        duration_s=15.0,
        arrival_profile="constant",
        base_rps=3000.0,
        r_min=4,
        r_init=4,
        r_max=4,
    )
    trace = generate_trace(cfg, seed=19)
    eng = SimulatorEngine(cfg, trace, init_concurrency_limit=15, init_wait_queue=4)
    m = eng.run(FixedPolicyController(conc_limit=15, target_replicas=4, wait_queue=4))

    sched_arrivals = int((trace.priority == 2).sum())
    # Sheddable arrivals are admitted far less than CRITICAL arrivals under 2.1x overload.
    crit_share_admitted = 1.0 - (m.critical_shed / max(m.critical_arrivals, 1))
    non_crit_shed = m.fast_shed_total - m.critical_shed
    sheddable_approx_drop_rate = non_crit_shed / max(sched_arrivals + int((trace.priority == 1).sum()), 1)

    assert m.critical_slo_goodput_pct > 85.0, f"Expected >85% critical survival, got {m.critical_slo_goodput_pct:.1f}%"
    assert crit_share_admitted > 0.90
    assert sheddable_approx_drop_rate > 0.45
    assert m.p95_ms <= cfg.slo_ms
    assert m.p99_ms < 220.0  # Exponential(42.4ms) pure service p99 is ~195ms without queue bloat


def test_metastable_retry_storm_and_shedding_recovery() -> None:
    scenarios = load_scenarios(SCENARIOS_PATH)
    cfg = scenarios["transient_stall_retry_storm"]
    trace = generate_trace(cfg, seed=101)

    # Uncapped system (C=80, Q=40) gets trapped in zombie work + retry storm after the 3s stall.
    eng_uncapped = SimulatorEngine(cfg, trace, init_concurrency_limit=80, init_wait_queue=40)
    m_uncapped = eng_uncapped.run(FixedPolicyController(conc_limit=80, target_replicas=4, wait_queue=40))

    # Capped system (C=15, Q=4) fast-sheds excess during stall and recovers cleanly.
    eng_capped = SimulatorEngine(cfg, trace, init_concurrency_limit=15, init_wait_queue=4)
    m_capped = eng_capped.run(FixedPolicyController(conc_limit=15, target_replicas=4, wait_queue=4))

    assert m_uncapped.wasted_compute_fraction > 0.25, f"Uncapped should suffer retry collapse, got {m_uncapped}"
    assert m_uncapped.p99_ms > 450.0
    assert m_capped.slo_goodput_rps > 2.0 * m_uncapped.slo_goodput_rps
    assert m_capped.p99_ms < 210.0
    assert m_capped.wasted_compute_fraction < 0.25 * m_uncapped.wasted_compute_fraction
