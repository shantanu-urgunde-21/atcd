# ATCD — Adaptive Traffic Controller Daemon

**Coordinates load shedding and autoscaling for L7 proxies.**

For a complete technical walkthrough from first principles (failure modes, queueing physics, Residual PPO, safety shield, Go internals, and live Envoy benchmarks), see [docs/GUIDE.md](docs/GUIDE.md).

Normally, proxy limiters and cluster autoscalers work against each other. When traffic spikes, a proxy limiter (such as Envoy Adaptive Concurrency) drops excess requests to keep response times low—which hides the spike from the autoscaler, so new workers start too late or not at all.

ATCD puts both decisions in one external gRPC control daemon. Request handling stays fast and lock-free in Go, while an asynchronous controller learns to limit per-worker concurrency and scale workers ahead of 5–15 second startup delays, wrapped in hard safety guardrails.

---

## How It Works

- **Fast, Lock-Free Request Path:** The Go gateway reads atomic policy snapshots (`atomic.Pointer`) on every request without ever waiting on Python or ML inference, enforcing per-worker concurrency limits, priority shedding, and bounded wait queues.
- **Coordinated Control Loop:** Every 200 ms, the gateway streams arrival, shed, timeout, latency, and worker warm-up metrics to the daemon. Using total *offered* traffic (admitted + shed) alongside pending boot timers prevents demand masking and double-scaling.
- **Hard Safety Guardrails:** A deterministic safety layer clamps concurrency and replica counts within strict bounds, enforces scale-down cooldowns, detects downstream bottlenecks (such as a saturated database), and falls back automatically to a safe baseline on stale telemetry, slow inference, or invalid outputs.
- **Repeatable Queueing Simulator & Live Testbed:** Validated across identical random traces in a discrete-event queueing simulator (modeling server thrashing, client retry storms, and cold-start delays) before running against a live Go worker pool and Envoy + autoscaler baselines.

---

## Current Repository Layout

```text
proto/atcd/v1/   # Shared TelemetryWindow <-> PolicySnapshot gRPC contract
gen/             # Generated Go and Python protobuf/gRPC stubs
configs/         # Benchmark scenarios, physics defaults, and safety/reward bounds
sim/             # Repeatable queueing simulator, CRN trace generator, and metrics
control/         # 20-feature state builder, deterministic safety shield, and baselines
eval/            # Multi-seed CRN benchmark runner
tests/           # Contract, simulator physics, safety shield, and baseline tests
```

---

## Quick Start (WSL / Linux)

Requires Python 3.11+ and Go 1.24+.

```bash
# Install Python virtualenv ($HOME/.venvs/atcd) and Go protobuf plugins
make setup

# Generate Python and Go gRPC stubs
make proto

# Run Python and Go test suites
make test
```

## Implementation Details

- **Exact Server Contention in $O(\log n)$:** The discrete-event simulator models Gunther's Universal Scalability Law (throughput peaks at optimal concurrency and degrades under heavy thrashing). Instead of rescheduling every active request whenever concurrency changes on a worker, each worker tracks cumulative virtual work progress (`virtual_work`) so only its next departure sits in the global event heap.
- **Zero-Drift Common Random Numbers:** Arrivals, job sizes, startup times, retries, and faults use five isolated RNG streams (`SeedSequence.spawn(5)`) plus stateless `blake2b`-keyed retry backoffs. Dropping 80% vs. 0% of requests in one policy never shifts the random workload seen by another.
- **Priority Watermarks & LIFO-CoDel Wait Queue:** Derives three request priority tiers (`CRITICAL` 100%, `HIGH` 90%, `SHEDDABLE` 70% of the worker concurrency cap) without extra RL outputs, and drains a tiny micro-queue in LIFO order while expiring stale waiters past `0.2 * L_SLO`.
- **Defense-in-Depth Safety Shield:** Combines Z-score out-of-distribution annealing (smoothly blending control back to Little's Law on unseen spikes) with a downstream bottleneck detector that freezes scale-out if adding workers stops raising goodput while service latency climbs.
