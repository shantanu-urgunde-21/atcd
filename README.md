# ATCD — Adaptive Traffic Controller Daemon

**Safety-shielded RL control plane for coordinated microservice overload protection and proactive autoscaling.**

In cloud-native backends, admission control and autoscaling are typically run as independent feedback loops: proxy concurrency limiters (e.g., Netflix Gradient2 / Envoy Adaptive Concurrency) shed excess traffic in milliseconds, while cluster autoscalers (e.g., Kubernetes HPA) adjust replica counts over tens of seconds. Under flash bursts, cold-start delays, and client retry storms, these decoupled loops interfere destructively—load shedding masks queue buildup from the autoscaler, stalling scale-out while valid traffic is dropped.

**ATCD** is an out-of-process gRPC control daemon that unifies **fast concurrency limiting ($C_t$)** and **lag-aware replica autoscaling ($R_t$)** as a single delayed-actuation sequential decision problem:

- **Hot-Path Isolation:** A Go L7 gateway enforces atomic `(C_t, R_t)` control snapshots (`atomic.Pointer`) in sub-microsecond time without blocking request threads on PyTorch inference.
- **Residual RL + Simplex Safety Shield:** Learns multi-step concurrency and scaling residuals (PPO) over a Little's Law analytical baseline to anticipate container warm-up lag ($\tau_{\text{boot}}$) and prevent metastable retry collapse, guarded by hard capacity bounds, cooldowns, and deterministic fallback.
- **Sim-to-Live Parity:** Shares a single telemetry and actuation contract across a seeded Common Random Numbers (CRN) discrete-event simulator and a live Go worker testbed instrumented with Prometheus and Grafana.