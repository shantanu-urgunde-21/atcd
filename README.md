# ATCD — Adaptive Traffic Controller Daemon

[![CI](https://github.com/shantanu-urgunde-21/ATCD---adaptive-traffic-controller-daemon/actions/workflows/ci.yml/badge.svg)](https://github.com/shantanu-urgunde-21/ATCD---adaptive-traffic-controller-daemon/actions/workflows/ci.yml)
![Go 1.26](https://img.shields.io/badge/Go-1.26-00ADD8?logo=go&logoColor=white)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Coordinates load shedding and autoscaling for L7 proxies.**

For a complete technical walkthrough from first principles (failure modes, queueing physics, Residual PPO, safety shield, Go internals, and live Envoy benchmarks), see [docs/GUIDE.md](docs/GUIDE.md). For full raw tables and per-seed breakdowns, see [docs/BENCHMARK_DATA.md](docs/BENCHMARK_DATA.md).

Normally, proxy limiters and cluster autoscalers work against each other. When traffic spikes, a proxy limiter (such as Envoy Adaptive Concurrency) drops excess requests to keep response times low—which hides the spike from the autoscaler, so new workers start too late or not at all (**Demand Masking**).

ATCD puts both decisions in one external gRPC control daemon. Request handling stays fast and lock-free in Go, while an asynchronous controller learns bounded residuals over a Little's Law anchor to limit per-worker concurrency ($C_t$) and scale workers ($R_t$) ahead of 4–12 second startup delays, wrapped in deterministic safety guardrails.

---

## How It Works

- **Fast, Lock-Free Request Path:** The Go gateway reads atomic policy snapshots (`atomic.Pointer`) on every request without ever waiting on Python or ML inference, enforcing per-worker concurrency limits, priority shedding, and bounded wait queues.
- **Coordinated Control Loop:** Every 200 ms, the gateway streams arrival, shed, timeout, latency, and worker warm-up metrics to the daemon. Using total *offered* traffic (admitted + shed) alongside 3 warming-replica buckets prevents demand masking and double-scaling.
- **Hard Safety Guardrails:** A deterministic safety layer clamps concurrency and replica counts within strict bounds, enforces scale-down cooldowns, detects downstream bottlenecks (such as a saturated database), anneals RL trust on out-of-distribution spikes, and falls back automatically to a safe baseline on stale telemetry, slow inference, or daemon crashes (`1000 ms` lease expiry).
- **Repeatable Queueing Simulator & Live Testbed:** Validated across identical random traces in a discrete-event queueing simulator before running against live Go worker pools and containerized Envoy `v1.31` `AdaptiveConcurrency`.

```text
  HTTP Traffic ──▶ [ Go L7 Gateway (cmd/gateway) ] ──▶ [ Process / Docker Workers ]
                     • atomic.Pointer[PolicyState]        (usl-synthetic / cpu-lock)
                     • 3 priority watermarks (CRIT/HIGH/SHED)
                     • P2C + LIFO-CoDel micro-queue
                     • double-buffered TelemetryBank
                                ▲ │
         PolicySnapshot         │ │  TelemetryWindow (200 ms)
         (1000 ms lease TTL)    │ ▼  (offered, shed, lat, util, warming)
                     [ ControlStream (gRPC UDS) ]
                                │ ▲
                   [ cmd/atcd-native (7.5 µs, 0-alloc) ]
                   [   or daemon/server.py (grpc.aio)  ]
                     • Little's Law anchor + Residual PPO
                     • 4-layer Simplex Safety Shield
```

---

## Benchmark Highlights

| Suite / Metric | Baseline | ATCD (`atcd-native` / `residual_ppo`) |
|---|---|---|
| **Simulator (`flash_burst_4x`, 5 CRN seeds)** | `decoupled_gradient2_kpa`: `477.8 req/s` (`34.2%` crit, `2.02` rep)<br>`static_uncapped_hpa`: `439.7 req/s` (`33.2%` crit, `503.9 ms` P99)<br>`static_hpa`: `1255.9 req/s` (`95.1%` crit, `161.8 ms` P99) | **`1695.1 req/s`** (`98.4%` crit, `132.4 ms` P99, `13.22` rep) |
| **Live Process (`flash_burst_live`)** | `decoupled_gradient2_kpa`: `381.5 req/s` (`36.5%` crit, `2` rep)<br>`static_hpa`: `663.9 req/s` (`98.3%` crit, `5` rep) | **`1076.1 req/s`** (`100.0%` crit, `49.6 ms` P99, `8` rep) |
| **Live Process (`retry_storm_stall_live`, 3s stall)** | `decoupled_gradient2_kpa`: `319.7 req/s` (`43.5%` crit)<br>`static_hpa`: `817.1 req/s` (`285.7 ms` P99) | **`877.5 req/s`** (`87.9%` crit, `153.0 ms` P99) |
| **Live Docker (`priority_flood_live` vs Envoy v1.31)** | `envoy_adaptive_concurrency`: `761.3 req/s` (`45.4%` crit, `373.4 ms` P99) | **`1614.8 req/s`** (`100.0%` crit, `40.6 ms` P99, `0` timeouts) |
| **Go Hot-Path Benchmarks** | — | Gate: **`13.80 ns/op`** (`0 allocs`), Histogram: **`19.25 ns/op`** (`0 allocs`), MLP: **`7.48 µs/op`** (`0 allocs`, `5.1e-6` PyTorch parity) |
| **Chaos Recovery (`SIGKILL` daemon mid-burst)** | — | `100.0%` critical survival (`2,712/2,712`), `43.8 ms` P99, `0` timeouts via `1000 ms` lease fallback |

![ATCD Multi-Seed CRN Ablation Goodput](results/plots/ablation_goodput.png)
*Decoupled `decoupled_gradient2_kpa` collapses under Demand Masking across all 4 CRN scenarios; coordinated `residual_ppo` tracks near the `clairvoyant_oracle` ceiling.*

![Efficiency Frontier on flash_burst_4x](results/plots/pareto_flash_burst_4x.png)
*On `flash_burst_4x`, `residual_ppo` delivers higher SLO-goodput at lower mean billed replicas than `little_law_anchor`, `qmpc_lookahead`, and `direct_ppo`.*

---

## Repository Layout

```text
.github/workflows/ # GitHub Actions CI (pytest + go vet + go test -race + build + bench)
proto/atcd/v1/     # Shared TelemetryWindow <-> PolicySnapshot gRPC contract
gen/               # Generated Go and Python protobuf/gRPC stubs
configs/           # Benchmark scenarios, USL physics defaults, and shield/reward bounds
artifacts/         # Tracked policy_residual_ppo.json (~61 KB exported weights + RMS stats)
results/plots/     # Tracked multi-seed CRN ablation and Pareto charts
sim/               # Repeatable O(log n) virtual-work DES, 5-stream CRN traces, Gymnasium env
control/           # 20-dim state builder, Simplex safety shield, 10 baselines, CleanRL Residual-PPO
daemon/            # Async Python grpc.aio TrafficControlService server + Prometheus /metrics
gateway/           # Lock-free Go L7 proxy, pure-Go MLP daemon (atcd-native), workers, loadgen
deploy/            # Envoy v1.31 config, Dockerfiles, Compose bench stack, Prometheus & Grafana
eval/              # Multi-seed CRN runner, plotter, and live process/Docker-Envoy showdown runner
docs/              # Technical guide (GUIDE.md) and full benchmark dataset (BENCHMARK_DATA.md)
tests/             # Contract, simulator physics, safety shield, baseline, and parity tests
```

---

## Quick Start (WSL / Linux)

Requires Python 3.11+ and Go 1.26+.

```bash
# 1. Install Python virtualenv ($HOME/.venvs/atcd) with dev + RL extras and Go protobuf plugins
make setup

# 2. Run Python and Go (-race) test suites and compile Go binaries
make test
make build-go

# 3. Run Go hot-path benchmarks
make bench-go

# 4. Run 5-seed queueing simulator CRN benchmark and regenerate plots
"$HOME/.venvs/atcd/bin/python" -m eval.run_benchmark --seeds 5 --out-json results/ablation_5seeds.json
"$HOME/.venvs/atcd/bin/python" -m eval.plot_results --in-json results/ablation_5seeds.json --out-dir results/plots

# 5. Run 4-scenario live HTTP showdowns (native Go processes over Unix socket)
"$HOME/.venvs/atcd/bin/python" -m eval.run_live_showdown --mode process --out-json results/live_showdown.json

# 6. Run containerized Envoy v1.31 vs ATCD showdowns (requires Docker Desktop + WSL2)
"$HOME/.venvs/atcd/bin/python" -m eval.run_live_showdown --mode docker-envoy --out-json results/live_showdown_docker.json
```

## Implementation Details

- **Exact Server Contention in $O(\log n)$:** The discrete-event simulator models Gunther's Universal Scalability Law (throughput peaks at optimal concurrency $n^*=15$ and degrades under heavy thrashing). Instead of rescheduling every active request whenever concurrency changes on a worker, each worker tracks cumulative virtual work progress (`virtual_work`) so only its next departure sits in the global event heap.
- **Zero-Drift Common Random Numbers:** Arrivals, job sizes, startup times, retries, and faults use five isolated RNG streams (`SeedSequence.spawn(5)`) plus stateless `blake2b`-keyed retry backoffs. Dropping 80% vs. 0% of requests in one policy never shifts the random workload seen by another.
- **Priority Watermarks & LIFO-CoDel Wait Queue:** Derives three request priority tiers (`CRITICAL` 100%, `HIGH` 90%, `SHEDDABLE` 70% of the worker concurrency cap, via `X-ATCD-Priority` or path prefix) without extra RL outputs, and drains a tiny micro-queue in LIFO order while expiring stale waiters past `0.2 * L_SLO`.
- **Defense-in-Depth Safety Shield:** Combines Z-score out-of-distribution annealing (smoothly blending control back to Little's Law on unseen spikes) with a downstream bottleneck detector that freezes scale-out if adding workers stops raising goodput while service latency climbs.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
