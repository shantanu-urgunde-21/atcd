from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml

NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000


class Priority(IntEnum):
    CRITICAL = 0
    HIGH = 1
    SHEDDABLE = 2


@dataclass(frozen=True)
class FaultSpec:
    kind: str  # "straggler" | "global_stall" | "db_bottleneck"
    start_s: float
    end_s: float
    fraction: float = 1.0
    speed_factor: float = 1.0
    total_db_mu: float = 0.0

    @property
    def start_ns(self) -> int:
        return int(round(self.start_s * NS_PER_S))

    @property
    def end_ns(self) -> int:
        return int(round(self.end_s * NS_PER_S))


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    duration_s: float = 120.0
    arrival_profile: str = "constant"
    base_rps: float = 700.0
    amplitude_rps: float = 0.0
    period_s: float = 120.0
    burst_rps: float = 700.0
    burst_start_s: float = 15.0
    burst_end_s: float = 60.0
    end_rps: float = 700.0
    service_dist: str = "exponential"
    pareto_alpha: float = 1.7
    lognorm_sigma: float = 0.5
    r_min: int = 2
    r_init: int = 4
    r_max: int = 20
    c_min: int = 2
    c_nom: int = 15
    c_max: int = 80
    mu_0: float = 50.0
    usl_sigma: float = 0.02
    usl_kappa: float = 0.004
    slo_ms: float = 150.0
    client_timeout_ms: float = 500.0
    max_retries: int = 2
    retry_base_ms: float = 100.0
    rogue_retry_prob: float = 0.0
    boot_median_s: float = 8.0
    boot_sigma: float = 0.25
    warmup_ramp_s: float = 3.0
    warmup_init_factor: float = 0.6
    obs_lag_ms: float = 100.0
    priority_mix: tuple[float, float, float] = (0.20, 0.50, 0.30)
    faults: tuple[FaultSpec, ...] = field(default_factory=tuple)

    @property
    def duration_ns(self) -> int:
        return int(round(self.duration_s * NS_PER_S))

    @property
    def slo_ns(self) -> int:
        return int(round(self.slo_ms * NS_PER_MS))

    @property
    def client_timeout_ns(self) -> int:
        return int(round(self.client_timeout_ms * NS_PER_MS))

    @property
    def retry_base_ns(self) -> int:
        return int(round(self.retry_base_ms * NS_PER_MS))

    @property
    def warmup_ramp_ns(self) -> int:
        return int(round(self.warmup_ramp_s * NS_PER_S))

    @property
    def obs_lag_ns(self) -> int:
        return int(round(self.obs_lag_ms * NS_PER_MS))


def load_scenarios(path: str | Path) -> dict[str, ScenarioConfig]:
    """Load default physics and named scenarios from YAML."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    out: dict[str, ScenarioConfig] = {}
    for name, body in raw.get("scenarios", {}).items():
        merged = {**defaults, **body}
        faults = tuple(FaultSpec(**f) for f in merged.pop("faults", ()))
        pmix = tuple(float(x) for x in merged.pop("priority_mix", (0.20, 0.50, 0.30)))
        out[name] = ScenarioConfig(name=name, faults=faults, priority_mix=pmix, **merged)
    return out


@dataclass
class CRNStreams:
    """Five isolated RNG streams so policy divergence never shifts exogenous draws."""

    arrival_rng: np.random.Generator
    service_rng: np.random.Generator
    boot_rng: np.random.Generator
    retry_rng: np.random.Generator
    fault_rng: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> CRNStreams:
        ss = np.random.SeedSequence(seed)
        children = ss.spawn(5)
        return cls(
            arrival_rng=np.random.default_rng(children[0]),
            service_rng=np.random.default_rng(children[1]),
            boot_rng=np.random.default_rng(children[2]),
            retry_rng=np.random.default_rng(children[3]),
            fault_rng=np.random.default_rng(children[4]),
        )


@dataclass(frozen=True)
class ExogenousTrace:
    """Immutable CRN-isolated primary arrivals, job work units, and boot draws."""

    seed: int
    scenario: str
    arrival_ns: np.ndarray      # int64[N]
    work_units: np.ndarray      # float64[N], expected value = 1.0
    priority: np.ndarray        # int8[N], Priority enum values
    boot_durations_ns: np.ndarray  # int64[M]

    def __len__(self) -> int:
        return int(self.arrival_ns.shape[0])

    def trace_digest(self) -> str:
        """Return deterministic SHA-256 hex digest over all exogenous arrays."""
        h = hashlib.sha256()
        h.update(self.arrival_ns.tobytes())
        h.update(self.work_units.tobytes())
        h.update(self.priority.tobytes())
        h.update(self.boot_durations_ns.tobytes())
        return h.hexdigest()


def _rate_at_s(cfg: ScenarioConfig, t_s: float) -> float:
    prof = cfg.arrival_profile
    if prof == "constant":
        return max(0.0, cfg.base_rps)
    if prof == "diurnal":
        return max(0.0, cfg.base_rps + cfg.amplitude_rps * math.sin(2.0 * math.pi * t_s / cfg.period_s))
    if prof == "step_burst":
        if cfg.burst_start_s <= t_s <= cfg.burst_end_s:
            return max(0.0, cfg.burst_rps)
        return max(0.0, cfg.base_rps)
    if prof == "ramp":
        frac = min(1.0, max(0.0, t_s / max(cfg.duration_s, 1e-9)))
        return max(0.0, cfg.base_rps + frac * (cfg.end_rps - cfg.base_rps))
    raise ValueError(f"Unknown arrival_profile: {prof}")


def _max_rate_rps(cfg: ScenarioConfig) -> float:
    prof = cfg.arrival_profile
    if prof == "constant":
        return cfg.base_rps
    if prof == "diurnal":
        return cfg.base_rps + abs(cfg.amplitude_rps)
    if prof == "step_burst":
        return max(cfg.base_rps, cfg.burst_rps)
    if prof == "ramp":
        return max(cfg.base_rps, cfg.end_rps)
    raise ValueError(f"Unknown arrival_profile: {prof}")


def _sample_work_units(cfg: ScenarioConfig, count: int, rng: np.random.Generator) -> np.ndarray:
    dist = cfg.service_dist
    if dist == "exponential":
        return rng.exponential(scale=1.0, size=count)
    if dist == "lognormal":
        s = cfg.lognorm_sigma
        mu = -0.5 * s * s
        return rng.lognormal(mean=mu, sigma=s, size=count)
    if dist == "pareto":
        alpha = cfg.pareto_alpha
        if alpha <= 1.0:
            raise ValueError("pareto_alpha must be > 1.0 for finite mean")
        # Lomax / Type-II Pareto scaled so E[W] = 1.0.
        u = rng.uniform(0.0, 1.0, size=count)
        scale = alpha - 1.0
        return scale * ((1.0 - u) ** (-1.0 / alpha) - 1.0) + 1e-6
    raise ValueError(f"Unknown service_dist: {dist}")


def generate_trace(cfg: ScenarioConfig, seed: int, boot_pool_size: int = 512) -> ExogenousTrace:
    """Pre-generate CRN exogenous arrival trace using Lewis-Shedler thinning."""
    streams = CRNStreams.from_seed(seed)
    lambda_max = max(_max_rate_rps(cfg), 1e-9)

    arrivals_s: list[float] = []
    t_s = 0.0
    dur_s = cfg.duration_s
    # Batch thinning draws in chunks of 4096 for speed in pure Python.
    while t_s < dur_s:
        gaps = streams.arrival_rng.exponential(scale=1.0 / lambda_max, size=4096)
        u_vals = streams.arrival_rng.uniform(0.0, 1.0, size=4096)
        for gap, u in zip(gaps, u_vals):
            t_s += float(gap)
            if t_s >= dur_s:
                break
            if u * lambda_max <= _rate_at_s(cfg, t_s):
                arrivals_s.append(t_s)

    n = len(arrivals_s)
    arrival_ns = np.rint(np.asarray(arrivals_s, dtype=np.float64) * NS_PER_S).astype(np.int64)
    # Enforce monotonic non-decreasing timestamps after nanosecond rounding.
    if n > 1:
        np.maximum.accumulate(arrival_ns, out=arrival_ns)

    work_units = _sample_work_units(cfg, n, streams.service_rng)
    probs = np.asarray(cfg.priority_mix, dtype=np.float64)
    probs = probs / probs.sum()
    priority = streams.service_rng.choice(
        np.array([Priority.CRITICAL, Priority.HIGH, Priority.SHEDDABLE], dtype=np.int8),
        size=n,
        p=probs,
    )

    boot_mu = math.log(max(cfg.boot_median_s, 1e-3))
    boot_s = streams.boot_rng.lognormal(mean=boot_mu, sigma=cfg.boot_sigma, size=boot_pool_size)
    boot_durations_ns = np.maximum(1, np.rint(boot_s * NS_PER_S).astype(np.int64))

    return ExogenousTrace(
        seed=seed,
        scenario=cfg.name,
        arrival_ns=arrival_ns,
        work_units=work_units,
        priority=priority,
        boot_durations_ns=boot_durations_ns,
    )


def _keyed_u64(seed: int, req_id: int, attempt: int, salt: int) -> int:
    payload = struct.pack("<QQII", seed & 0xFFFFFFFFFFFFFFFF, req_id & 0xFFFFFFFFFFFFFFFF, attempt, salt)
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def keyed_retry_backoff_ns(seed: int, req_id: int, attempt: int, base_ns: int) -> int:
    """Stateless full-jitter exponential retry backoff independent of global RNG state."""
    if attempt <= 0 or base_ns <= 0:
        return 0
    cap_ns = base_ns * (1 << (attempt - 1))
    u01 = _keyed_u64(seed, req_id, attempt, salt=1) / float(1 << 64)
    return int(u01 * cap_ns)


def keyed_rogue_retry_u01(seed: int, req_id: int, attempt: int) -> float:
    """Stateless [0, 1) draw for testing rogue client retries on HTTP 503/429."""
    return _keyed_u64(seed, req_id, attempt, salt=2) / float(1 << 64)
