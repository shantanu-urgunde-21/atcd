from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class LogLinearHistogram:
    """Fixed-size 2048-bucket latency histogram matching the Go data plane.

    Layout:
      - Buckets [0..99]: linear 10 us steps covering [0, 1 ms).
      - Buckets [100..2047]: base-2 logarithmic octaves with 64 linear sub-bins
        per octave starting at 1 ms, covering up to ~1.4e9 ms (> 30 s clamped).
    """

    NUM_BUCKETS = 2048
    LINEAR_COUNT = 100
    LINEAR_STEP_NS = 10_000          # 10 us
    LOG_BASE_NS = 1_000_000          # 1 ms
    SUB_BITS = 6
    SUB_BINS = 1 << SUB_BITS         # 64 sub-bins per octave

    def __init__(self) -> None:
        self._counts = np.zeros(self.NUM_BUCKETS, dtype=np.int64)
        self._total = 0
        self._sum_ns = 0

    def reset(self) -> None:
        self._counts.fill(0)
        self._total = 0
        self._sum_ns = 0

    @classmethod
    def _bucket_index(cls, lat_ns: int) -> int:
        if lat_ns <= 0:
            return 0
        if lat_ns < cls.LOG_BASE_NS:
            return lat_ns // cls.LINEAR_STEP_NS
        scaled = lat_ns // cls.LOG_BASE_NS
        octave = scaled.bit_length() - 1
        base = cls.LOG_BASE_NS << octave
        sub = ((lat_ns - base) * cls.SUB_BINS) // base
        idx = cls.LINEAR_COUNT + octave * cls.SUB_BINS + sub
        if idx >= cls.NUM_BUCKETS:
            return cls.NUM_BUCKETS - 1
        return idx

    @classmethod
    def _bucket_bounds_ns(cls, idx: int) -> tuple[int, int]:
        if idx < cls.LINEAR_COUNT:
            lo = idx * cls.LINEAR_STEP_NS
            return lo, lo + cls.LINEAR_STEP_NS
        rel = idx - cls.LINEAR_COUNT
        octave = rel // cls.SUB_BINS
        sub = rel % cls.SUB_BINS
        base = cls.LOG_BASE_NS << octave
        step = max(1, base // cls.SUB_BINS)
        lo = base + sub * step
        return lo, lo + step

    def record_ns(self, lat_ns: int) -> None:
        idx = self._bucket_index(lat_ns)
        self._counts[idx] += 1
        self._total += 1
        self._sum_ns += max(0, int(lat_ns))

    @property
    def count(self) -> int:
        return self._total

    def mean_ms(self) -> float:
        if self._total == 0:
            return 0.0
        return (self._sum_ns / self._total) / 1_000_000.0

    def quantile_ms(self, q: float) -> float:
        if self._total == 0:
            return 0.0
        q_clamped = min(1.0, max(0.0, q))
        target = max(1.0, q_clamped * self._total)
        cum = 0
        for idx in range(self.NUM_BUCKETS):
            c = int(self._counts[idx])
            if c == 0:
                continue
            prev = cum
            cum += c
            if cum >= target:
                lo, hi = self._bucket_bounds_ns(idx)
                frac = (target - prev) / c
                est_ns = lo + frac * (hi - lo)
                return est_ns / 1_000_000.0
        lo, hi = self._bucket_bounds_ns(self.NUM_BUCKETS - 1)
        return (0.5 * (lo + hi)) / 1_000_000.0


@dataclass(frozen=True)
class EpisodeMetrics:
    scenario: str
    seed: int
    duration_s: float
    primary_arrivals: int
    total_attempts: int
    admitted_attempts: int
    fast_shed_total: int
    completed_on_slo: int
    completed_late: int
    timeouts_and_errors: int
    critical_arrivals: int
    critical_on_slo: int
    critical_shed: int
    slo_goodput_rps: float
    critical_slo_goodput_pct: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    wasted_compute_fraction: float
    fast_shed_fraction: float
    timeout_fraction: float
    billed_replica_seconds: float
    mean_billed_replicas: float
    goodput_efficiency: float
    flap_index_per_min: float
    shield_clamp_rate: float
    shield_fallback_rate: float


def summarize_episode(
    *,
    scenario: str,
    seed: int,
    duration_s: float,
    primary_arrivals: int,
    total_attempts: int,
    admitted_attempts: int,
    fast_shed_total: int,
    completed_on_slo: int,
    completed_late: int,
    timeouts_and_errors: int,
    critical_arrivals: int,
    critical_on_slo: int,
    critical_shed: int,
    latency_hist: LogLinearHistogram,
    billed_replica_seconds: float,
    total_replica_delta_abs: int,
    macro_ticks: int,
    shield_clamped_ticks: int,
    shield_fallback_ticks: int,
) -> EpisodeMetrics:
    dur = max(duration_s, 1e-9)
    mean_reps = billed_replica_seconds / dur
    slo_goodput = completed_on_slo / dur
    ticks = max(macro_ticks, 1)
    return EpisodeMetrics(
        scenario=scenario,
        seed=seed,
        duration_s=duration_s,
        primary_arrivals=primary_arrivals,
        total_attempts=total_attempts,
        admitted_attempts=admitted_attempts,
        fast_shed_total=fast_shed_total,
        completed_on_slo=completed_on_slo,
        completed_late=completed_late,
        timeouts_and_errors=timeouts_and_errors,
        critical_arrivals=critical_arrivals,
        critical_on_slo=critical_on_slo,
        critical_shed=critical_shed,
        slo_goodput_rps=slo_goodput,
        critical_slo_goodput_pct=100.0 * critical_on_slo / max(critical_arrivals, 1),
        p50_ms=latency_hist.quantile_ms(0.50),
        p95_ms=latency_hist.quantile_ms(0.95),
        p99_ms=latency_hist.quantile_ms(0.99),
        p999_ms=latency_hist.quantile_ms(0.999),
        wasted_compute_fraction=(completed_late + timeouts_and_errors) / max(admitted_attempts, 1),
        fast_shed_fraction=fast_shed_total / max(total_attempts, 1),
        timeout_fraction=timeouts_and_errors / max(admitted_attempts, 1),
        billed_replica_seconds=billed_replica_seconds,
        mean_billed_replicas=mean_reps,
        goodput_efficiency=slo_goodput / max(mean_reps, 1e-9),
        flap_index_per_min=total_replica_delta_abs / (dur / 60.0),
        shield_clamp_rate=shield_clamped_ticks / ticks,
        shield_fallback_rate=shield_fallback_ticks / ticks,
    )
