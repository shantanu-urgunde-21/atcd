# ATCD: Complete Technical Guide (From First Principles to Live Showdowns)

**Who is this guide for?**  
Anyone new to this repository who wants to understand **what ATCD does**, **why standard proxy limiters and autoscalers break under pressure**, **how ATCD's queueing theory, safety shield, reinforcement learning, and lock-free Go data plane fit together**, and **what the benchmarks prove**.

---

## Quick Mental Model (30-Second Summary)

Modern backend services sit behind two separate control loops:

1. **A Layer-7 proxy concurrency limiter** (like Envoy `AdaptiveConcurrency` or Netflix concurrency limits) that drops excess requests quickly when latency spikes.
2. **A cluster autoscaler** (like Kubernetes HPA or Knative KPA) that adds or removes worker replicas based on CPU utilization or active in-flight concurrency.

Because these two loops do not talk to each other, they **fight**. When a sudden traffic burst arrives, the proxy aggressively drops excess requests to protect latency. Because those requests never reach the backend workers, worker concurrency and CPU look quiet—so the autoscaler thinks everything is fine (or even **scales down**) during a traffic spike.

**ATCD (Adaptive Traffic Controller Daemon)** solves this by putting **both** decisions—how many concurrent requests each worker may accept ($C_t$) and how many total worker replicas the pool should run ($R_t$)—into **one coordinated control daemon**, while keeping the per-request Go HTTP proxy completely **lock-free** and **zero-allocation** on the hot path.

---

## 1. The Problem & Why Standard Systems Fail

### 1.1 Anatomy of an L7 Service Pool

Consider a stateless microservice running behind an L7 reverse proxy:

```text
Incoming Traffic ──▶ [ L7 Gateway / Proxy ] ──▶ [ Worker 1 ]  (C_t max in-flight)
   (offered load        drops excess or          [ Worker 2 ]  (5-15 s cold start
    + retries)           routes healthy          ...           when scaling out)
                                                 [ Worker R_t ]
```

At any instant $t$, every worker has a finite optimal concurrency level. Under Gunther's **Universal Scalability Law (USL)**, adding parallel requests initially increases throughput, hits a peak at $C^*$, and then **drops** (retrograde scaling) due to lock contention, context switching, GC pauses, or connection-pool exhaustion.

At the same time:
- Requests must finish within an **SLO latency budget** ($L_{\text{SLO}} = 150\text{ ms}$ in ATCD's defaults). Work that finishes at $200\text{ ms}$ still burns CPU, misses the SLO, and triggers client retries.
- Adding a new worker replica is **not instantaneous**. Containers take seconds to pull/boot/warm caches (`boot_median_s = 8.0 s` in the simulator, `4.0 s` in live tests).

### 1.2 Four Failure Modes That Break Naive Controllers

1. **Demand Masking ("The Blind Autoscaler")**  
   Suppose $4$ workers can handle $1{,}400\text{ req/s}$, and a flash burst spikes arrivals to $2{,}200\text{ req/s}$. An independent proxy limiter drops requests to hold per-worker in-flight requests around $9\text{–}12$. An autoscaler watching *admitted* backend concurrency sees low concurrency and refuses to scale up—or actively **scales down from $4$ to $2$ replicas**.  
   - In ATCD's live WSL tests (`flash_burst_live`), a decoupled Gradient2 + KPA baseline collapsed to **`2` replicas**, shed `22,219` requests, and achieved only **`381.5 req/s` SLO-goodput** with **`36.5%` Critical SLO survival**.

2. **Thrashing & Retrograde Throughput**  
   If admission control is too loose (or lacks priority awareness), too many concurrent requests enter workers past the USL peak $C^*$. Service time balloons, throughput falls backward, latency exceeds $150\text{ ms}$, and requests time out.

3. **Retry Storms**  
   Clients that time out after $450\text{–}500\text{ ms}$ retry up to $2$ times. Total offered traffic triples right when the cluster is already thrashing, pinning latency in collapse long after the original burst ends.

4. **Cold-Start Double Scaling & Downstream Bottleneck Amplification**  
   - **Double-scaling:** If an autoscaler reacts only to *ready* replicas and ignores replicas currently booting, it keeps requesting new pods every tick while the earlier batch is still warming up, massively overshooting capacity once boots finish (`8–12 s` later) and oscillating downward afterward.
   - **Downstream bottleneck (e.g., saturated DB pool):** If throughput is capped at $1{,}200\text{ req/s}$ by a shared database lock rather than stateless compute, adding app replicas makes DB contention *worse* without increasing goodput.

---

## 2. System Architecture & The Two-Knob Contract

### 2.1 Data Plane vs. Control Plane Separation

ML inference or Python control logic must **never** sit in the critical path of an HTTP request. ATCD strictly separates the fast Data Plane (Go) from the asynchronous Control Plane (Go native MLP daemon or Python gRPC daemon):

```text
                       DATA PLANE (Lock-Free Go Hot Path)
  ┌──────────────┐     ┌───────────────────────────────────────────────┐
  │ Open-Loop    │HTTP │ Go L7 Gateway (cmd/gateway)                   │
  │ Clients      ├────▶│  • Reads atomic.Pointer[PolicyState] (0 lock) │
  │ (cmd/loadgen)│     │  • Derives 3 tiers: CRITICAL / HIGH / SHED    │
  └──────────────┘     │  • P2C picks best-of-2 ready workers          │
                       │  • LIFO-CoDel micro-queue + WorkerGate (CAS)  │
                       │  • Double-buffered TelemetryBank (ping-pong)  │
                       └───────────┬──────────────────────┬────────────┘
                                   │                      │
         TelemetryWindow (200 ms)  │                      ▼
         [offered, shed, lat,      │          ┌───────────────────────┐
          util quantiles, warming] │          │ Orchestrator          │
                                   │          │ • ProcessOrchestrator │
                                   │          │ • DockerOrchestrator  │
                                   ▼          └───────────┬───────────┘
                       CONTROL PLANE (gRPC UDS)           ▼
  ┌────────────────────────────────────────────┐  ┌───────────────────┐
  │ Daemon: cmd/atcd-native (Go, 7.5 us MLP)   │  │ HTTP Workers      │
  │      or daemon/server.py (Python grpc.aio) │  │ (usl-synthetic or │
  │  • 20-dim StateAggregator (offered EWMA)   │  │  cpu-lock-real)   │
  │  • Little's Law Anchor + Residual PPO      │  └───────────────────┘
  │  • 4-Layer Simplex Safety Shield           │
  └───────────────────┬────────────────────────┘
                      │ PolicySnapshot (Lease TTL = 1000 ms)
                      └──▶ [C_t, R_t, Q_max, mode]
```

### 2.2 Why Only Two Coupled Knobs ($C_t, R_t$)?

Earlier designs sometimes try to also learn *which backend* gets each request. ATCD deliberately rejects learned per-request routing and lets the Go proxy keep fast local **Power-of-Two-Choices (`P2C`)**:

- **Local routing needs microsecond visibility** (instant queue depth on worker $i$ vs worker $j$) that an async $200\text{ ms}$ daemon cannot see.
- **ATCD optimizes the two system-wide coupled knobs:**
  1. $C_t \in [2, 80]$ (`per_replica_concurrency_limit`): how many in-flight requests each ready replica may run concurrently.
  2. $R_t \in [2, 20]$ (`target_replicas`): target pool size managed asynchronously by the orchestrator.

### 2.3 The gRPC Contract (`proto/atcd/v1/control.proto`)

Gateway and daemon communicate over bidirectional streaming (`rpc ControlStream(stream TelemetryWindow) returns (stream PolicySnapshot)`):

- **`TelemetryWindow` (gateway $\to$ daemon every $200\text{ ms}$):**
  - **Volume counters:** `arrivals_total` (`admitted + fast_shed`, eliminating Demand Masking), `admitted_total`, `fast_shed_total`, `completed_on_slo`, `completed_late`, `timeouts_and_errors`, `critical_on_slo`, `critical_shed`.
  - **Latency & service time:** `p50_latency_ms`, `p95_latency_ms`, `p99_latency_ms`, `ewma_service_ms`, `mean_queue_wait_ms`.
  - **Permutation-invariant worker utilization (`in_flight_k / C_t`):** `util_min`, `util_p50`, `util_p90`, `util_max`—sorted quantiles avoid ordering dependencies across dynamically scaling pools.
  - **Delayed-actuation pipeline:** `active_ready_replicas` plus **3 warming-time buckets** (`warming_bucket_short`, `warming_bucket_mid`, `warming_bucket_long`), partitioning booting replicas into thirds of $\tau_{\text{boot}}$.
- **`PolicySnapshot` (daemon $\to$ gateway):**
  - `epoch`, `issued_unix_ms`, `lease_ttl_ms` ($1000\text{ ms} = 5\times$ fast ticks), `per_replica_concurrency_limit` ($C_t$), `target_replicas` ($R_t$), `max_wait_queue_per_replica` ($Q_{\max}$), `mode` (`RL`, `SHIELD_CLAMPED`, `FALLBACK`, `BASELINE`, `SHADOW`), and `reason`.

If the daemon crashes (`SIGKILL`), hangs past `15 ms` inference budget, or stops renewing the stream past `lease_ttl_ms = 1000 ms`, the gateway atomically reverts to safe defaults (`MaxConc=15, MaxQueue=4`, holding current safe replicas) with **zero request lockups**.

---

## 3. Physics & The Discrete-Event Simulator (`sim/`)

Before deploying RL policies to real HTTP processes and Docker containers, ATCD validates algorithms inside a deterministic discrete-event simulator calibrated from `configs/scenarios.yaml`.

### 3.1 Server Contention via Gunther's Universal Scalability Law (USL)

When $n$ requests execute concurrently on a single worker, per-worker total throughput $\mu(n)$ follows Gunther's USL:

$$\mu(n) = \frac{n \cdot \mu_0}{1 + \sigma(n - 1) + \kappa n(n - 1)}$$

With ATCD defaults (`configs/scenarios.yaml`):
- $\mu_0 = 50.0\text{ req/s}$ ($20\text{ ms}$ baseline single-request service time)
- $\sigma = 0.02$ (contention / serialization parameter)
- $\kappa = 0.004$ (crosstalk / coherency retrograde parameter)

At these parameters, single-replica capacity peaks at **$n^* = 15$ concurrent requests** ($\mu(15) \approx 353.8\text{ req/s/replica}$) and **degrades to $183.6\text{ req/s}$ at $n = 60$**—creating the real penalty for letting concurrency grow too high.

### 3.2 Exact $O(\log n)$ Event Scheduling via `virtual_work`

A naive queueing simulator scheduling $1{,}000$ concurrent requests struggles when concurrency changes mid-execution, because every arrival or departure alters the remaining service rate of all $n-1$ sibling requests on that worker.

`sim/engine.py` avoids $O(N)$ rescheduling using **cumulative `virtual_work` per worker**:
- Whenever concurrency $n$ changes on a worker at time $t$, we advance only one scalar accumulator `virtual_work += rate(n) * dt / n`.
- Each request stores the target virtual work needed to complete ($w_i = \text{service\_time} \cdot \mu_0$), ordered inside a worker min-heap by remaining virtual work.
- The global DES heap holds **only the next departure event per worker** ($O(\log R)$ updates instead of $O(N)$).

### 3.3 Zero-Drift Common Random Numbers (CRN) (`sim/trace.py`)

In adaptive traffic control, dropping $80\%$ vs $0\%$ of traffic changes how many `rng.exponential()` calls a naive simulator consumes—causing future arrivals and job sizes to drift out of sync across policies.

ATCD guarantees **identical workloads across all controllers** via:
1. Five strictly isolated RNG streams from `numpy.random.SeedSequence.spawn(5)` (arrivals, service demand, replica boot times, fault timing, client retries).
2. Stateless retry backoffs keyed deterministically on `(seed, req_id, attempt)` via `blake2b` hashing.
3. Pre-generated trace streams paired with open-loop scheduling in both Python (`sim/engine.py`) and Go (`gateway/cmd/loadgen`).

### 3.4 Benchmark Scenarios (`configs/scenarios.yaml`)

| Scenario | Profile / Duration | Stress Condition |
|---|---|---|
| `steady_diurnal` | Sine diurnal ($850 \pm 450\text{ req/s}$, $180\text{ s}$) | Baseline capacity tracking & replica efficiency |
| `flash_burst_4x` | Step burst ($700 \to 4{,}000\text{ req/s}$, $120\text{ s}$) | Demand Masking trap & $8\text{ s}$ cold-start ramp |
| `gray_failure_stragglers` | Constant $1{,}000\text{ req/s}$ ($120\text{ s}$) | $30\%$ of workers slowed to $0.25\times$ speed ($20\text{–}55\text{ s}$) |
| `transient_stall_retry_storm` | Constant $1{,}100\text{ req/s}$ ($90\text{ s}$) | Global $3\text{ s}$ stall ($0.08\times$ speed) causing retry storm |
| `cold_start_lag_pareto` | Step burst $700 \to 3{,}600\text{ req/s}$ ($120\text{ s}$) | Heavy-tailed Pareto service ($\alpha=1.7$), $12\text{ s}$ boot, $400\text{ ms}$ lag |
| `adversarial_fault_db_lock` | Ramp $1{,}000 \to 2{,}800\text{ req/s}$ ($120\text{ s}$) | Downstream DB throughput capped at $1{,}200\text{ req/s}$ ($25\text{–}75\text{ s}$) |

---

## 4. Hierarchical Control, Residual RL & Safety Shield (`control/`)

### 4.1 Dual-Cadence Loop & Little's Law Anchor

ATCD separates fast admission tuning from slow container lifecycle changes (`configs/control.yaml`):
- **Slow Macro Tick ($2000\text{ ms}$):** Builds the $20$-dim normalized observation, runs the Residual-PPO actor (or baseline), applies the Simplex Safety Shield, and emits `(alpha_t, R_t)`.
- **Fast Inner Tick ($200\text{ ms}$):** Holds the macro multiplier $\alpha_t$ and updates per-replica limit $C_t$ using Little's Law service-time tracking (`StateAggregator.concurrency_from_alpha`):

$$C_t = \text{clamp}\!\left(\left\lfloor \alpha_t \cdot C_{\text{nom}} \cdot \frac{S_{\text{ref}}}{\max(\hat{S}_{\text{EWMA}}, S_{\text{ref}})} \right\rfloor,\ C_{\min},\ C_{\max}\right)$$

where $C_{\text{nom}} = 15$, $S_{\text{ref}} = 42.4\text{ ms}$ ($\approx 15 / 353.8\text{ req/s}$ at USL peak), $C_{\min} = 2$, $C_{\max} = 80$.

For autoscaling, the **Little's Law Anchor** computes target replicas using *offered* demand EWMA $\hat{\lambda}_{\text{offered},1\text{s}}$ (not admitted traffic!):

$$R_{\text{anchor}} = \text{clamp}\!\left(\left\lceil \frac{\hat{\lambda}_{\text{offered},1\text{s}} \cdot \hat{S}_{\text{EWMA}}}{\rho_{\text{target}} \cdot C_{\text{nom}}} \right\rceil,\ R_{\min},\ R_{\max}\right), \quad \rho_{\text{target}} = 0.75$$

### 4.2 The 20-Dimensional Permutation-Invariant State (`control/state.py`)

Indices `[0..19]` form a compact, pool-size-invariant state vector normalized online via Welford `RunningMeanStd` (variance floored at $10^{-2}$ so low-variance training dimensions do not false-trigger out-of-distribution locks):

| Indices | Group | Exact Features |
|---|---|---|
| `0..3` | Demand & Shed | $\hat{\lambda}_{\text{offered},1\text{s}}/\lambda_{\text{nom}}$, $(\hat{\lambda}_{1\text{s}} - \hat{\lambda}_{10\text{s}})/\lambda_{\text{nom}}$, $\text{fast\_shed}/\text{arrivals}$, $\text{timeouts}/\text{admitted}$ |
| `4..8` | Latency & Queue | $P_{50}/L_{\text{SLO}}$, $P_{95}/L_{\text{SLO}}$, $P_{99}/L_{\text{SLO}}$, $\hat{S}_{\text{EWMA}}/L_{\text{SLO}}$, $\bar{w}_{\text{queue}}/L_{\text{SLO}}$ |
| `9..12` | Worker Utilization Quantiles | `util_min`, `util_p50`, `util_p90`, `util_max` |
| `13..16` | Warming Pipeline | `active_ready / R_max`, `warming_short / R_max`, `warming_mid / R_max`, `warming_long / R_max` |
| `17..19` | Actuation Context | `prev_c / C_max`, `cooldown_rem_s / 20.0`, `staleness_ms / 2000` |

### 4.3 Residual PPO & `61 KB` Zero-Alloc Export (`control/rl/`)

Training pure RL from scratch (`direct_ppo`) wastes samples rediscovering Little's Law and underperforms during slow-start transitions. Instead, ATCD uses **Residual PPO**:
- **Actor Network:** Multi-discrete `20 -> 64 -> 64 -> (7, 6)` MLP with `Tanh` activations (`~6,300` weights), predicting discrete residuals $(\Delta \alpha, \Delta R)$ centered on `(alpha = 1.0, R_anchor)`:
  - $\Delta \alpha \in \{-0.40, -0.25, -0.10, 0.0, +0.10, +0.25, +0.50\}$ (`7` bins)
  - $\Delta R \in \{-2, -1, 0, +1, +2, +4\}$ (`6` bins)
- **Reward (`configs/control.yaml`):** Balances goodput against SLO violations, shedding, replica billing, boot churn, and concurrency jitter (`w_good=1.0`, `w_viol=2.0`, `w_shed=0.4`, `w_cost=1.2`, `w_boot=0.05`, `w_slew=0.05`).
- **Lightweight Export:** `control/rl/export.py` writes weights + `RunningMeanStd` statistics into `artifacts/policy_residual_ppo.json` (`60,966` bytes) plus `1,000` parity vectors in `artifacts/parity_vectors.json`. Go executes this model natively with zero heap allocations (`7,477 ns/op` $\approx 7.5\ \mu\text{s}$).

### 4.4 The 4-Layer Simplex Safety Shield (`control/shield.py` & `gateway/internal/inference/shield.go`)

Every proposed `(C_t, R_t)` passes through a deterministic safety state machine (`NORMAL -> OOD_ANNEALED -> DB_BOTTLENECK_LOCK -> FALLBACK_BASELINE -> RECOVERY_PROBE`):

1. **Hard Bounds & Rate Limits:** Clamps $C_t \in [2, 80]$, $R_t \in [2, 20]$; limits scaling to $+4$ replicas up / $-1$ replica down per macro tick; enforces a $20.0\text{ s}$ cooldown after any scale-up before permitting scale-down (prevents flapping).
2. **Z-Score Out-of-Distribution (OOD) Annealing:** Tracks $z_{\max} = \max_i |z_i|$. Between `ood_z_warn = 3.5` and `ood_z_hard = 5.5`, RL residuals linearly anneal toward `trust = 0.0` (falling smoothly back to Little's Law without discontinuous policy jumps).
3. **Downstream Bottleneck Detector:** If scaling up increases replicas while goodput stops rising and `ewma_service_ms` jumps $\ge 30\%$ (`db_lock_latency_jump = 0.30` for `5` ticks), the shield freezes further scale-out (`DB_BOTTLENECK_LOCK`) until recovery holds for `10` ticks (`recovery_hysteresis_ticks`).
4. **Collapse & Latency Safeguard:** Monitors stale telemetry (`> 3` ticks), slow inference (`> 15 ms`), or collapse (`p99 > 2 * SLO` or timeout rate `> 15%` for `3` ticks) to drop into `FALLBACK_BASELINE` (Little's Law anchor) safely.

### 4.5 Implemented Baselines & Ablations (`control/baselines.py`)

- `decoupled_gradient2_kpa`: Envoy-style Gradient2 concurrency limiter + Knative KPA reactive autoscaler (reproduces Demand Masking).
- `little_law_anchor`: Open-loop Little's Law concurrency + offered-load autoscaling without RL residuals.
- `qmpc_lookahead`: Model Predictive Controller evaluating grid candidates over horizon steps using a USL forward model.
- `clairvoyant_oracle`: Upper-bound oracle with perfect ahead-of-time future arrival knowledge.
- `direct_ppo`: End-to-end RL baseline predicting actions directly without the Little's Law residual anchor.
- `residual_ppo_no_pipeline`: Ablation of Residual PPO with warming-pipeline features `[14..16]` zeroed out.

---

## 5. Lock-Free Go Gateway & Execution Layer (`gateway/`)

`gateway/` implements a real, measurable L7 proxy and testbed in Go 1.26 with zero GC pressure on the request path:

- **Lock-Free Config & Double-Buffered Telemetry (`gateway/cmd/gateway/main.go`):** Every incoming HTTP request loads `*PolicyState` via `atomic.Pointer[PolicyState].Load()`. Per-request counters (`arrivals`, `admitted`, `fastShed`, latency/service histograms) write atomically to the active half of a 2-bank `TelemetryBank` ping-pong buffer swapped every `200 ms`.
- **2048-Bucket Log-Linear Histogram (`gateway/internal/hist/hist.go`):** Lock-free `atomic.Uint64` bucket array covering sub-millisecond through multi-second latencies (`19.25 ns/op`, `0 B/op`, `0 allocs/op`).
- **Cache-Line Padded `WorkerGate` & 3-Tier Watermarks (`gateway/internal/queue/gate.go`):**
  - Uses `[64]byte` cache-line padding per worker counter to prevent false sharing (`13.80 ns/op`, `0 B/op`, `0 allocs/op`).
  - Derives 3 criticality admission thresholds directly from $C_t$ (requiring zero extra RL outputs): **`CRITICAL` = $100\%$, `HIGH` = $90\%$, `SHEDDABLE` = $70\%$** (default `/checkout` = critical, `/api` = high, `/analytics` = sheddable, or explicit `X-ATCD-Priority` header).
  - Backed by a LIFO-CoDel wait micro-queue ($Q_{\max} = \lceil 0.25 C_t \rceil$) that prioritizes freshest waiters and expires stale waiters older than $0.20 \cdot L_{\text{SLO}} = 30\text{ ms}$.
- **Dual Daemon Options:**
  - `gateway/cmd/atcd-native`: Pure-Go gRPC daemon running exported MLP inference (`7,477 ns/op`, `0 allocs/op`, verified max abs diff `5.107e-06` against PyTorch over `1,000` test vectors).
  - `daemon/server.py`: Async Python `grpc.aio` daemon supporting `--policy rl` or any baseline in `BASELINE_NAMES` for live head-to-head comparison over identical UDS sockets.
- **Pluggable Orchestrators (`gateway/internal/orchestrator/`):**
  - `ProcessOrchestrator` (`process.go`): Launches in-process HTTP workers with configurable `--boot-ms` cold-start timers and graceful draining.
  - `DockerOrchestrator` (`docker.go`): Spawns real worker containers enforcing Linux `cgroups v2` (`--cpus=0.5`, `--memory=256m`), `/healthz` readiness polling, warming-bucket tracking, and `/fault` injection.
- **Open-Loop Load Generator (`gateway/cmd/loadgen/main.go`):** Pre-computes non-homogeneous Poisson arrival timestamps (`time.Until(targetTime)`) with exact retry timers so slow responses never slow down arrival pacing (zero Coordinated Omission).

---

## 6. Observed Benchmarks & Experimental Results

### 6.1 Multi-Seed Queueing Simulator Ablations (`results/ablation_5seeds.json`)

![ATCD Ablation Goodput](../results/plots/ablation_goodput.png)

![Flash Burst Pareto Frontier](../results/plots/pareto_flash_burst_4x.png)

Evaluated across `5` independent CRN seeds per scenario & policy:

| Scenario | Policy | SLO-Goodput (req/s) | Critical SLO % | P99 (ms) | Mean Replicas |
|---|---|---:|---:|---:|---:|
| `steady_diurnal` | `decoupled_gradient2_kpa` | 485.52 | 72.46% | 125.26 | 2.01 |
| `steady_diurnal` | `direct_ppo` | 584.41 | 87.92% | 149.24 | 2.24 |
| `steady_diurnal` | `little_law_anchor` | 902.96 | 99.41% | 129.22 | 4.14 |
| `steady_diurnal` | `qmpc_lookahead` | 928.55 | 99.59% | 120.40 | 4.89 |
| `steady_diurnal` | **`residual_ppo`** | **928.70** | **99.60%** | **119.56** | **4.95** |
| `steady_diurnal` | `residual_ppo_no_pipeline` | 944.17 | 99.79% | 103.58 | 7.05 (overscaled) |
| `steady_diurnal` | `clairvoyant_oracle` | 936.24 | 99.58% | 123.30 | 3.88 |
| `flash_burst_4x` | `decoupled_gradient2_kpa` | 477.76 | 34.19% | 119.56 | 2.02 (collapsed) |
| `flash_burst_4x` | `direct_ppo` | 1572.24 | 95.73% | 136.74 | 13.97 |
| `flash_burst_4x` | `little_law_anchor` | 1653.04 | 97.13% | 127.90 | 13.81 |
| `flash_burst_4x` | `qmpc_lookahead` | 1623.47 | 97.15% | 131.47 | 15.10 |
| `flash_burst_4x` | **`residual_ppo`** | **1695.08** | **98.39%** | **132.40** | **13.22** |
| `flash_burst_4x` | `clairvoyant_oracle` | 1898.86 | 99.45% | 130.01 | 7.86 |
| `gray_failure_stragglers` | `decoupled_gradient2_kpa` | 406.79 | 57.57% | 154.39 | 2.03 |
| `gray_failure_stragglers` | `little_law_anchor` | 962.21 | 98.88% | 144.75 | 5.42 |
| `gray_failure_stragglers` | **`residual_ppo`** | **944.02** | **97.75%** | **168.11** | **5.14** |
| `transient_stall_retry_storm` | `decoupled_gradient2_kpa` | 477.40 | 62.27% | 124.98 | 2.08 |
| `transient_stall_retry_storm` | `little_law_anchor` | 1035.88 | 96.12% | 120.75 | 6.20 |
| `transient_stall_retry_storm` | **`residual_ppo`** | **1028.28** | **95.92%** | **122.74** | **5.95** |

**Key takeaway from the ablations:**
1. Decoupled control collapses (`34.19%` critical survival on `flash_burst_4x`).
2. Blinding the warming pipeline (`residual_ppo_no_pipeline`) buys slightly lower latency by over-provisioning **42–50% more idle/booting replicas** (`7.05` vs `4.95` on `steady_diurnal`; `8.96` vs `5.95` on `transient_stall_retry_storm`).
3. Pure end-to-end `direct_ppo` loses `37%` goodput vs `residual_ppo` on `steady_diurnal` (`584.41` vs `928.70 req/s`).

### 6.2 Go Hot-Path Microbenchmarks & Chaos Recovery

- `BenchmarkHistogramRecord-8`: **`19.25 ns/op`**, `0 B/op`, `0 allocs/op`
- `BenchmarkGateAcquireRelease-8`: **`13.80 ns/op`**, `0 B/op`, `0 allocs/op`
- `BenchmarkMLPForward-8` (`20 -> 64 -> 64 -> (7, 6)`): **`7,477 ns/op`** ($\approx 7.5\ \mu\text{s}$), `0 B/op`, `0 allocs/op`
- **PyTorch vs Go Parity (`TestParityAgainstPyTorchVectors`):** `max_abs_diff = 5.107e-06` across `1,000` vectors (`< 1e-5`).
- **`SIGKILL` Daemon Chaos Recovery:** Killing `bin/atcd-native` mid-burst at $t = 9\text{ s}$ cleanly flipped `atcd_gateway_fallback_active = 1` within `1000 ms` lease expiry, holding `11,906` on-SLO completions (`661.4 req/s`), **`100.0%` critical survival (`2,712/2,712`)**, `43.8 ms` P99, and `0` timeouts.

### 6.3 Live End-to-End HTTP Showdowns (Real Go Binaries + gRPC + Open-Loop `loadgen`)

#### Mode A: Process Orchestrator (`eval.run_live_showdown --mode process`, `results/live_showdown.json`)

| Scenario | Controller | SLO-Goodput (req/s) | Critical SLO % | P99 (ms) | Fast Shed | Timeouts | Final Replicas |
|---|---|---:|---:|---:|---:|---:|---:|
| `flash_burst_live` ($400 \to 2{,}200$) | `decoupled_gradient2_kpa` | 381.5 | 36.5% | 42.1 | 22,219 | 0 | 2 |
| `flash_burst_live` ($400 \to 2{,}200$) | `static_hpa` | 663.9 | 98.3% | 51.6 | 15,441 | 0 | 5 |
| `flash_burst_live` ($400 \to 2{,}200$) | `little_law_anchor` | 1019.3 | 99.9% | 49.1 | 6,911 | 0 | 8 |
| `flash_burst_live` ($400 \to 2{,}200$) | **`atcd_native_ppo`** | **1076.1** | **100.0%** | **49.6** | **5,547** | **0** | **8** |
| `minrtt_fixed4_live` ($1{,}800$, fixed `4`) | `decoupled_gradient2_kpa` | 847.3 | 66.0% | 45.4 | 23,677 | 0 | 4 |
| `minrtt_fixed4_live` ($1{,}800$, fixed `4`) | `static_hpa` | 1328.3 | 100.0% | 45.3 | 11,652 | 0 | 4 |
| `minrtt_fixed4_live` ($1{,}800$, fixed `4`) | `little_law_anchor` | 1329.0 | 100.0% | 45.8 | 11,635 | 0 | 4 |
| `minrtt_fixed4_live` ($1{,}800$, fixed `4`) | **`atcd_native_ppo`** | **1344.0** | **100.0%** | **47.2** | **11,260** | **0** | **4** |
| `retry_storm_stall_live` (`3s` `0.15x` stall) | `decoupled_gradient2_kpa` | 319.7 | 43.5% | 151.4 | 17,394 | 0 | 2 |
| `retry_storm_stall_live` (`3s` `0.15x` stall) | `static_hpa` | 817.1 | 88.3% | 285.7 | 5,071 | 0 | 5 |
| `retry_storm_stall_live` (`3s` `0.15x` stall) | `little_law_anchor` | 865.0 | 87.9% | 158.1 | 4,117 | 0 | 3 |
| `retry_storm_stall_live` (`3s` `0.15x` stall) | **`atcd_native_ppo`** | **877.5** | **87.9%** | **153.0** | **3,847** | **0** | **7** |
| `priority_flood_fixed4_live` (`50/50` mix) | `decoupled_gradient2_kpa` | 716.1 | 63.5% | 37.3 | 32,749 | 0 | 4 |
| `priority_flood_fixed4_live` (`50/50` mix) | `static_hpa` | 1319.4 | 99.9% | 44.7 | 19,477 | 0 | 4 |
| `priority_flood_fixed4_live` (`50/50` mix) | `little_law_anchor` | 1319.7 | 99.9% | 44.6 | 19,471 | 0 | 4 |
| `priority_flood_fixed4_live` (`50/50` mix) | **`atcd_native_ppo`** | **1338.9** | **99.9%** | **46.8** | **19,048** | **0** | **4** |

#### Mode B: Real Envoy `v1.31` `AdaptiveConcurrency` vs ATCD in Docker (`--mode docker-envoy`, `results/live_showdown_docker.json`)

Comparison against `envoyproxy/envoy:v1.31-latest` (`LEAST_REQUEST` `choice_count: 2`, `AdaptiveConcurrency` gradient filter at P90, `200 ms` update interval, `15%` jitter, `min_concurrency: 3`) in front of `4` containerized workers (`cpus: 0.5`, `256 MB` RAM):

| Scenario | Controller | SLO-Goodput (req/s) | Critical SLO % | P99 (ms) | Fast Shed | Timeouts |
|---|---|---:|---:|---:|---:|---:|
| `flash_burst_live` ($400 \to 2{,}200$) | `envoy_adaptive_concurrency` | 712.7 | 53.6% | 108.9 | 14,163 | 0 |
| `flash_burst_live` ($400 \to 2{,}200$) | **`atcd_native_ppo_docker`** | **799.2** (+12.1%) | **99.8%** | **57.3** | **12,194** | **0** |
| `priority_flood_live` ($500 \to 2{,}600$) | `envoy_adaptive_concurrency` | 761.3 | 45.4% | 373.4 | 19,215 | 4 |
| `priority_flood_live` ($500 \to 2{,}600$) | **`atcd_native_ppo_docker`** | **1614.8** (+112.1%) | **100.0%** | **40.6** | **814** | **0** |

Envoy lacks both priority-tiered shedding (`53.6%` / `45.4%` critical SLO survival) and coupled capacity scaling (P99 blows past the `150 ms` SLO to `373.4 ms` on `priority_flood_live` with timeouts). ATCD preserves **`99.8–100.0%` critical SLO traffic** while keeping P99 at **`40.6–57.3 ms`**.

### 6.4 Comparison vs. Classic Interview Static Techniques

System design interviews typically suggest static rate limits, fixed worker pools, or default Kubernetes HPA (`5`-seed CRN results from `results/static_comparison_5seeds.json`):

| Scenario | Controller (Interview Pattern) | SLO-Goodput (req/s) | Critical SLO % | P99 (ms) | Wasted Compute | Mean Replicas |
|---|---|---:|---:|---:|---:|---:|
| `steady_diurnal` | `static_uncapped_hpa` (Default K8s HPA, no cap) | 422.2 | 53.9% | 503.8 | 40.1% | 10.36 |
| `steady_diurnal` | `static_fixed_pool` (Fixed `C=15, R=4`) | 923.8 | 99.5% | 126.2 | 0.4% | 4.00 |
| `steady_diurnal` | `static_hpa` (Fixed `C=15` + K8s HPA v2) | 903.0 | 99.4% | 131.0 | 0.5% | 4.07 |
| `steady_diurnal` | **`residual_ppo`** (ATCD) | **928.7** | **99.6%** | **119.6** | **0.3%** | **4.95** |
| `flash_burst_4x` | `static_uncapped_hpa` (Default K8s HPA, no cap) | 439.7 | 33.2% | 503.9 | 43.6% | 14.86 |
| `flash_burst_4x` | `static_fixed_pool` (Fixed `C=15, R=4`) | 952.0 | 95.7% | 166.8 | 1.5% | 4.00 |
| `flash_burst_4x` | `static_hpa` (Fixed `C=15` + K8s HPA v2) | 1255.9 | 95.1% | 161.8 | 1.4% | 10.08 |
| `flash_burst_4x` | **`residual_ppo`** (ATCD) | **1695.1** | **98.4%** | **132.4** | **0.6%** | **13.22** |
| `gray_failure_stragglers` | `static_uncapped_hpa` | 604.3 | 66.7% | 503.7 | 23.4% | 8.54 |
| `gray_failure_stragglers` | `static_hpa` | 947.6 | 98.5% | 165.4 | 1.3% | 4.17 |
| `gray_failure_stragglers` | **`residual_ppo`** | **944.0** | **97.7%** | **168.1** | **1.3%** | **5.14** |
| `transient_stall_retry_storm` | `static_uncapped_hpa` | 723.6 | 71.2% | 503.7 | 22.9% | 10.37 |
| `transient_stall_retry_storm` | `static_hpa` | 1042.2 | 96.6% | 128.9 | 0.6% | 4.89 |
| `transient_stall_retry_storm` | **`residual_ppo`** | **1028.3** | **95.9%** | **122.7** | **0.5%** | **5.95** |

**Why common static interview answers break down:**
- **Uncapped HPA / Queueing (`static_uncapped_hpa`):** Accepts requests into thrashing backends past the USL peak (`n* = 15`). Wasted compute explodes (`22.9%–43.6%`), P99 hits `503.7–503.9 ms` (`3.3x` SLO), and `10–15` replicas deliver half the throughput of `4` properly bounded workers.
- **Static Token Bucket / Fixed Thread Pool (`static_fixed_pool`):** Safe during normal diurnal load, but cannot scale out on surges—dropping `50.1%` of requests on `flash_burst_4x` (`952.0` vs ATCD `1695.1 req/s`). Also breaks whenever downstream DB latency rises because $C_t$ is hardcoded.
- **Static Semaphore + K8s HPA v2 (`static_hpa`):** Prevents USL thrashing, but Kubernetes `60 s` stabilization windows and missing offered-load awareness lag severely on sudden bursts (`1255.9 ± 143.4 req/s`, `161.8 ms` P99 vs ATCD `1695.1 ± 32.8 req/s`, `132.4 ms` P99).
- **Static Over-Provisioning:** Buying $14$–$20$ permanent replicas handles `4x` bursts cleanly without ML, at `~3–4x` idle cloud cost during normal diurnal hours.

---

## 7. Repository Map & Hands-On Quickstart

### Directory Layout

```text
proto/atcd/v1/          # TelemetryWindow <-> PolicySnapshot gRPC contract
gen/                    # Generated Go and Python protobuf/gRPC bindings
configs/                # scenarios.yaml (USL & faults) and control.yaml (shield/reward bounds)
sim/                    # 5-stream CRN traces, O(log n) virtual_work DES, metrics, Gymnasium ATCDEnv
control/                # 20-dim StateAggregator, SimplexSafetyShield, baselines, CleanRL Residual-PPO + export
daemon/                 # Async Python grpc.aio TrafficControlService + Prometheus :9092
gateway/
  cmd/gateway/          # Lock-free Go L7 proxy (:8080, metrics :9091)
  cmd/atcd-native/      # Pure-Go zero-alloc MLP inference daemon (:9092)
  cmd/worker/           # USL-synthetic and CPU/DB-lock workers (:8081)
  cmd/loadgen/          # Open-loop monotonic CRN HTTP load generator
  internal/             # hist (histogram), queue (WorkerGate/LIFO-CoDel), inference (MLP+shield), orchestrator
deploy/                 # envoy.yaml, Dockerfiles, docker-compose.bench.yml, Prometheus & Grafana configs
eval/                   # Simulator ablation runner, plotter, and live process/Docker-Envoy showdown runner
tests/                  # Contract, DES physics, safety shield, baseline Demand Masking, and parity tests
```

### Common Commands (WSL / Ubuntu)

```bash
# 1. Run full Python + Go (-race) test suites
make test

# 2. Build all Go binaries (gateway, atcd-native, worker, loadgen -> bin/)
make build-go

# 3. Run Go hot-path benchmarks
make bench-go

# 4. Run 5-seed queueing simulator ablation suite + plots
"$HOME/.venvs/atcd/bin/python" -m eval.run_benchmark --seeds 5 --out-json results/ablation_5seeds.json
"$HOME/.venvs/atcd/bin/python" -m eval.plot_results --in-json results/ablation_5seeds.json --out-dir results/plots

# 5. Run live HTTP showdowns (native Go processes over Unix socket)
"$HOME/.venvs/atcd/bin/python" -m eval.run_live_showdown --mode process --out-json results/live_showdown.json

# 6. Run live containerized Envoy v1.31 vs ATCD showdown (requires Docker Desktop + WSL2)
"$HOME/.venvs/atcd/bin/python" -m eval.run_live_showdown --mode docker-envoy --out-json results/live_showdown_docker.json
```
