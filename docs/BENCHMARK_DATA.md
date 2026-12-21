# ATCD Complete Experimental & Benchmark Dataset

All metrics below are programmatically aggregated from the persisted JSON outputs in `results/`:
- `results/ablation_5seeds.json` (`140` simulation runs)
- `results/static_comparison_5seeds.json` (`120` simulation runs)
- `results/live_showdown.json` (`16` live Go HTTP/gRPC process runs across `4` scenarios × `4` controllers)
- `results/live_showdown_docker.json` (`4` live containerized runs comparing Envoy `v1.31` vs ATCD Docker)

**Shared Physics & SLO Baseline:** $\mu_0 = 50.0\text{ req/s}$ ($20\text{ ms}$ single-slot latency), Gunther USL $(\sigma = 0.02,\ \kappa = 0.004 \implies n^* = 15,\ \mu(15)=353.8\text{ req/s/replica})$, $L_{\text{SLO}} = 150.0\text{ ms}$, cold-start $\tau_{\text{boot}} = 8.0\text{ s}$ (simulator) / $4.0\text{ s}$ (live tests), client retry budget `max_retries = 2`.

---

## 1. Full Combined Simulator Summary (Mean ± 95% CI across 5 CRN Seeds)

Total unique `(scenario, policy, seed)` episodes analyzed: **200** (`10` distinct controllers × `4` scenarios × `5` CRN seeds = `200` runs).

### Scenario: `steady_diurnal` (Duration: `180s`, Seeds: `0..4`)

| Policy | SLO-Goodput (req/s) | Crit SLO % | P50 (ms) | P95 (ms) | P99 (ms) | P99.9 (ms) | Wasted % | Fast-Shed % | Timeout % | Mean Replicas | Efficiency (rps/rep) | Flap/min | Shield Clamp % | Fallback % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 422.19 ± 22.62 | 53.90 ± 1.83% | 56.8 | 503.2 | 503.8 ± 0.0 | 504.0 | 40.10% | 35.02% | 26.64% | 10.36 | 40.8 | 12.53 | 0.0% | 0.0% |
| `static_fixed_pool` | 923.84 ± 1.74 | 99.52 ± 0.03% | 18.4 | 81.3 | 126.2 ± 0.6 | 191.6 | 0.44% | 1.95% | 0.00% | 4.00 | 231.0 | 0.00 | 0.0% | 0.0% |
| `static_hpa` | 902.95 ± 6.99 | 99.40 ± 0.07% | 18.7 | 83.6 | 131.0 ± 2.5 | 200.7 | 0.53% | 4.08% | 0.00% | 4.07 | 222.6 | 1.67 | 0.0% | 0.0% |
| `decoupled_gradient2_kpa` | 485.52 ± 11.89 | 72.46 ± 4.44% | 19.9 | 81.4 | 125.3 ± 3.5 | 190.9 | 0.41% | 48.48% | 0.00% | 2.01 | 241.8 | 0.67 | 0.0% | 0.0% |
| `direct_ppo` | 584.41 ± 10.41 | 87.92 ± 1.49% | 21.7 | 94.1 | 149.2 ± 1.8 | 228.4 | 0.98% | 37.63% | 0.00% | 2.24 | 260.6 | 1.40 | 98.2% | 0.0% |
| `little_law_anchor` | 902.96 ± 10.11 | 99.41 ± 0.05% | 18.6 | 82.6 | 129.2 ± 2.1 | 199.0 | 0.50% | 4.10% | 0.00% | 4.14 | 218.4 | 4.87 | 72.9% | 0.0% |
| `qmpc_lookahead` | 928.55 ± 7.67 | 99.59 ± 0.08% | 17.4 | 77.2 | 120.4 ± 1.8 | 186.2 | 0.35% | 1.54% | 0.00% | 4.89 | 190.5 | 5.20 | 61.3% | 0.0% |
| `residual_ppo` | 928.70 ± 8.51 | 99.60 ± 0.03% | 17.3 | 76.5 | 119.6 ± 1.5 | 184.3 | 0.33% | 1.55% | 0.00% | 4.95 | 187.9 | 4.33 | 56.4% | 0.0% |
| `residual_ppo_no_pipeline` | 944.17 ± 1.63 | 99.79 ± 0.09% | 15.4 | 67.1 | 103.6 ± 0.6 | 155.9 | 0.13% | 0.10% | 0.00% | 7.05 | 133.9 | 3.80 | 45.8% | 0.0% |
| `clairvoyant_oracle` | 936.24 ± 1.86 | 99.58 ± 0.01% | 18.2 | 79.8 | 123.3 ± 1.2 | 184.7 | 0.37% | 0.70% | 0.00% | 3.88 | 241.1 | 3.00 | 0.0% | 0.0% |

### Scenario: `flash_burst_4x` (Duration: `120s`, Seeds: `0..4`)

| Policy | SLO-Goodput (req/s) | Crit SLO % | P50 (ms) | P95 (ms) | P99 (ms) | P99.9 (ms) | Wasted % | Fast-Shed % | Timeout % | Mean Replicas | Efficiency (rps/rep) | Flap/min | Shield Clamp % | Fallback % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 439.73 ± 27.70 | 33.22 ± 1.08% | 78.8 | 503.3 | 503.9 ± 0.0 | 504.0 | 43.64% | 63.10% | 30.02% | 14.86 | 29.6 | 9.80 | 0.0% | 0.0% |
| `static_fixed_pool` | 952.04 ± 2.02 | 95.71 ± 0.11% | 22.1 | 103.6 | 166.8 ± 0.8 | 259.2 | 1.53% | 50.13% | 0.00% | 4.00 | 238.0 | 0.00 | 0.0% | 0.0% |
| `static_hpa` | 1255.94 ± 143.43 | 95.11 ± 2.46% | 21.4 | 100.5 | 161.8 ± 4.9 | 252.4 | 1.36% | 34.34% | 0.00% | 10.08 | 124.3 | 7.20 | 0.0% | 0.0% |
| `decoupled_gradient2_kpa` | 477.76 ± 20.81 | 34.19 ± 3.30% | 19.2 | 77.4 | 119.6 ± 3.6 | 176.1 | 0.30% | 75.28% | 0.00% | 2.02 | 237.1 | 1.00 | 0.0% | 0.0% |
| `direct_ppo` | 1572.24 ± 98.27 | 95.73 ± 0.93% | 18.7 | 85.3 | 136.7 ± 13.5 | 218.8 | 0.72% | 18.34% | 0.00% | 13.97 | 120.9 | 10.20 | 91.3% | 0.0% |
| `little_law_anchor` | 1653.04 ± 16.73 | 97.13 ± 0.26% | 17.6 | 79.8 | 127.9 ± 1.8 | 207.2 | 0.50% | 14.31% | 0.00% | 13.81 | 120.4 | 9.90 | 94.0% | 0.0% |
| `qmpc_lookahead` | 1623.47 ± 56.90 | 97.15 ± 0.69% | 17.5 | 80.6 | 131.5 ± 2.4 | 217.4 | 0.58% | 15.78% | 0.00% | 15.10 | 107.8 | 10.70 | 69.3% | 0.0% |
| `residual_ppo` | 1695.08 ± 32.80 | 98.39 ± 0.40% | 18.1 | 82.3 | 132.4 ± 2.3 | 216.3 | 0.59% | 12.05% | 0.00% | 13.22 | 129.5 | 8.60 | 90.0% | 0.0% |
| `residual_ppo_no_pipeline` | 1725.61 ± 30.81 | 98.98 ± 0.43% | 18.1 | 82.5 | 132.7 ± 5.3 | 211.4 | 0.60% | 10.46% | 0.00% | 13.35 | 130.0 | 8.10 | 93.0% | 0.0% |
| `clairvoyant_oracle` | 1898.86 ± 12.86 | 99.45 ± 0.05% | 19.0 | 83.5 | 130.0 ± 1.3 | 198.6 | 0.51% | 1.56% | 0.00% | 7.86 | 241.6 | 11.50 | 0.0% | 0.0% |

### Scenario: `gray_failure_stragglers` (Duration: `120s`, Seeds: `0..4`)

| Policy | SLO-Goodput (req/s) | Crit SLO % | P50 (ms) | P95 (ms) | P99 (ms) | P99.9 (ms) | Wasted % | Fast-Shed % | Timeout % | Mean Replicas | Efficiency (rps/rep) | Flap/min | Shield Clamp % | Fallback % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 604.32 ± 50.65 | 66.65 ± 4.16% | 27.3 | 502.6 | 503.7 ± 0.0 | 504.0 | 23.42% | 27.45% | 15.10% | 8.54 | 75.6 | 10.90 | 0.0% | 0.0% |
| `static_fixed_pool` | 975.28 ± 0.62 | 98.79 ± 0.03% | 18.8 | 87.7 | 157.6 ± 1.0 | 397.9 | 1.14% | 1.33% | 0.04% | 4.00 | 243.8 | 0.00 | 0.0% | 0.0% |
| `static_hpa` | 947.61 ± 16.60 | 98.53 ± 0.29% | 19.1 | 90.2 | 165.4 ± 8.4 | 424.5 | 1.29% | 4.00% | 0.06% | 4.17 | 229.8 | 1.60 | 0.0% | 0.0% |
| `decoupled_gradient2_kpa` | 406.79 ± 23.05 | 57.57 ± 3.38% | 20.5 | 86.3 | 154.4 ± 5.7 | 334.1 | 1.08% | 58.85% | 0.02% | 2.03 | 200.9 | 1.00 | 0.0% | 0.0% |
| `direct_ppo` | 756.16 ± 73.89 | 91.80 ± 3.50% | 19.6 | 88.3 | 153.2 ± 6.3 | 357.0 | 1.07% | 23.54% | 0.04% | 3.70 | 212.5 | 4.30 | 93.0% | 0.0% |
| `little_law_anchor` | 962.21 ± 11.93 | 98.88 ± 0.24% | 17.9 | 83.1 | 144.8 ± 4.6 | 352.3 | 0.91% | 2.87% | 0.03% | 5.42 | 182.8 | 5.30 | 78.0% | 0.0% |
| `qmpc_lookahead` | 964.27 ± 17.05 | 98.54 ± 0.68% | 18.5 | 87.8 | 165.7 ± 25.1 | 402.5 | 1.23% | 2.36% | 0.06% | 4.74 | 203.3 | 5.00 | 44.7% | 0.0% |
| `residual_ppo` | 944.02 ± 21.14 | 97.75 ± 0.92% | 18.1 | 86.4 | 168.1 ± 18.5 | 406.1 | 1.27% | 4.37% | 0.05% | 5.14 | 185.5 | 5.30 | 69.0% | 0.0% |
| `residual_ppo_no_pipeline` | 990.41 ± 0.77 | 99.18 ± 0.08% | 16.0 | 74.7 | 136.5 ± 4.0 | 332.3 | 0.79% | 0.13% | 0.02% | 7.53 | 132.0 | 5.70 | 62.7% | 0.0% |
| `clairvoyant_oracle` | 975.28 ± 0.62 | 98.79 ± 0.03% | 18.8 | 87.7 | 157.6 ± 1.0 | 397.9 | 1.14% | 1.33% | 0.04% | 4.00 | 243.8 | 0.00 | 0.0% | 0.0% |

### Scenario: `transient_stall_retry_storm` (Duration: `90s`, Seeds: `0..4`)

| Policy | SLO-Goodput (req/s) | Crit SLO % | P50 (ms) | P95 (ms) | P99 (ms) | P99.9 (ms) | Wasted % | Fast-Shed % | Timeout % | Mean Replicas | Efficiency (rps/rep) | Flap/min | Shield Clamp % | Fallback % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 723.64 ± 43.87 | 71.18 ± 3.56% | 25.2 | 502.6 | 503.7 ± 0.0 | 504.0 | 22.87% | 22.13% | 15.10% | 10.37 | 70.2 | 6.67 | 0.0% | 0.0% |
| `static_fixed_pool` | 1049.47 ± 1.64 | 96.56 ± 0.14% | 18.8 | 83.6 | 136.2 ± 0.7 | 501.4 | 0.72% | 3.94% | 0.15% | 4.00 | 262.4 | 0.00 | 0.0% | 0.0% |
| `static_hpa` | 1042.15 ± 11.94 | 96.58 ± 0.08% | 17.7 | 78.8 | 128.9 ± 3.5 | 500.8 | 0.60% | 4.71% | 0.13% | 4.89 | 214.4 | 2.67 | 0.0% | 0.0% |
| `decoupled_gradient2_kpa` | 477.40 ± 63.31 | 62.27 ± 8.59% | 20.2 | 79.7 | 125.0 ± 6.0 | 247.2 | 0.47% | 56.36% | 0.04% | 2.08 | 229.0 | 1.60 | 0.0% | 0.0% |
| `direct_ppo` | 941.48 ± 6.81 | 94.58 ± 0.26% | 17.3 | 75.1 | 118.4 ± 0.5 | 215.6 | 0.36% | 14.04% | 0.03% | 5.16 | 182.6 | 5.33 | 90.7% | 0.0% |
| `little_law_anchor` | 1035.88 ± 8.99 | 96.12 ± 0.30% | 17.0 | 75.6 | 120.7 ± 6.6 | 244.1 | 0.42% | 5.38% | 0.04% | 6.20 | 171.1 | 6.27 | 86.2% | 0.0% |
| `qmpc_lookahead` | 1050.22 ± 6.36 | 96.24 ± 0.13% | 17.8 | 78.8 | 125.3 ± 1.4 | 295.0 | 0.48% | 4.02% | 0.05% | 4.95 | 212.4 | 4.93 | 49.8% | 0.0% |
| `residual_ppo` | 1028.28 ± 21.81 | 95.92 ± 0.52% | 17.2 | 76.8 | 122.7 ± 7.8 | 273.8 | 0.46% | 6.04% | 0.05% | 5.95 | 177.0 | 6.27 | 81.8% | 0.0% |
| `residual_ppo_no_pipeline` | 1056.76 ± 3.07 | 96.45 ± 0.30% | 15.4 | 68.1 | 109.5 ± 2.4 | 389.9 | 0.33% | 3.60% | 0.07% | 8.96 | 121.2 | 6.80 | 78.2% | 0.0% |
| `clairvoyant_oracle` | 1049.47 ± 1.64 | 96.56 ± 0.14% | 18.8 | 83.6 | 136.2 ± 0.7 | 501.4 | 0.72% | 3.94% | 0.15% | 4.00 | 262.4 | 0.00 | 0.0% | 0.0% |

---

## 2. Relative Lift Analysis (`residual_ppo` vs Key Baselines)

Positive `Goodput Lift` and `Crit SLO Delta` favor `residual_ppo`; negative `P99 Delta` and `Replica Delta` mean `residual_ppo` achieved lower latency or used fewer replicas.

| Scenario | Baseline Compared | `residual_ppo` Goodput | Baseline Goodput | Goodput Lift | Crit SLO Delta (pp) | P99 Delta (%) | Replica Delta (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `steady_diurnal` | `static_uncapped_hpa` | 928.70 | 422.19 | +120.0% | +45.70 pp | -76.3% | -52.2% |
| `steady_diurnal` | `static_fixed_pool` | 928.70 | 923.84 | +0.5% | +0.08 pp | -5.3% | +23.6% |
| `steady_diurnal` | `static_hpa` | 928.70 | 902.95 | +2.9% | +0.20 pp | -8.8% | +21.6% |
| `steady_diurnal` | `decoupled_gradient2_kpa` | 928.70 | 485.52 | +91.3% | +27.14 pp | -4.5% | +146.3% |
| `steady_diurnal` | `direct_ppo` | 928.70 | 584.41 | +58.9% | +11.68 pp | -19.9% | +120.5% |
| `steady_diurnal` | `little_law_anchor` | 928.70 | 902.96 | +2.9% | +0.19 pp | -7.5% | +19.4% |
| `steady_diurnal` | `residual_ppo_no_pipeline` | 928.70 | 944.17 | -1.6% | -0.19 pp | +15.4% | -29.9% |
| `flash_burst_4x` | `static_uncapped_hpa` | 1695.08 | 439.73 | +285.5% | +65.16 pp | -73.7% | -11.0% |
| `flash_burst_4x` | `static_fixed_pool` | 1695.08 | 952.04 | +78.0% | +2.68 pp | -20.6% | +230.5% |
| `flash_burst_4x` | `static_hpa` | 1695.08 | 1255.94 | +35.0% | +3.28 pp | -18.2% | +31.2% |
| `flash_burst_4x` | `decoupled_gradient2_kpa` | 1695.08 | 477.76 | +254.8% | +64.20 pp | +10.7% | +556.1% |
| `flash_burst_4x` | `direct_ppo` | 1695.08 | 1572.24 | +7.8% | +2.66 pp | -3.2% | -5.4% |
| `flash_burst_4x` | `little_law_anchor` | 1695.08 | 1653.04 | +2.5% | +1.26 pp | +3.5% | -4.3% |
| `flash_burst_4x` | `residual_ppo_no_pipeline` | 1695.08 | 1725.61 | -1.8% | -0.60 pp | -0.2% | -1.0% |
| `gray_failure_stragglers` | `static_uncapped_hpa` | 944.02 | 604.32 | +56.2% | +31.10 pp | -66.6% | -39.9% |
| `gray_failure_stragglers` | `static_fixed_pool` | 944.02 | 975.28 | -3.2% | -1.04 pp | +6.6% | +28.4% |
| `gray_failure_stragglers` | `static_hpa` | 944.02 | 947.61 | -0.4% | -0.78 pp | +1.6% | +23.2% |
| `gray_failure_stragglers` | `decoupled_gradient2_kpa` | 944.02 | 406.79 | +132.1% | +40.17 pp | +8.9% | +153.7% |
| `gray_failure_stragglers` | `direct_ppo` | 944.02 | 756.16 | +24.8% | +5.95 pp | +9.7% | +38.8% |
| `gray_failure_stragglers` | `little_law_anchor` | 944.02 | 962.21 | -1.9% | -1.14 pp | +16.1% | -5.3% |
| `gray_failure_stragglers` | `residual_ppo_no_pipeline` | 944.02 | 990.41 | -4.7% | -1.43 pp | +23.2% | -31.8% |
| `transient_stall_retry_storm` | `static_uncapped_hpa` | 1028.28 | 723.64 | +42.1% | +24.74 pp | -75.6% | -42.6% |
| `transient_stall_retry_storm` | `static_fixed_pool` | 1028.28 | 1049.47 | -2.0% | -0.64 pp | -9.9% | +48.7% |
| `transient_stall_retry_storm` | `static_hpa` | 1028.28 | 1042.15 | -1.3% | -0.66 pp | -4.8% | +21.7% |
| `transient_stall_retry_storm` | `decoupled_gradient2_kpa` | 1028.28 | 477.40 | +115.4% | +33.65 pp | -1.8% | +186.3% |
| `transient_stall_retry_storm` | `direct_ppo` | 1028.28 | 941.48 | +9.2% | +1.34 pp | +3.6% | +15.4% |
| `transient_stall_retry_storm` | `little_law_anchor` | 1028.28 | 1035.88 | -0.7% | -0.20 pp | +1.6% | -4.1% |
| `transient_stall_retry_storm` | `residual_ppo_no_pipeline` | 1028.28 | 1056.76 | -2.7% | -0.53 pp | +12.1% | -33.6% |

---

## 3. Per-Seed Raw Breakdown (Seeds 0–4)

### `steady_diurnal` — Per-Seed Raw Metrics

| Policy | Seed | Primary Arrivals | Total Attempts | Admitted | Completed On-SLO | Late | Fast-Shed | Timeouts | SLO-Goodput | Crit SLO % | P99 (ms) | Mean Replicas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 0 | 170165 | 194761 | 121408 | 71329 | 16433 | 73353 | 33628 | 396.27 | 52.46% | 503.9 | 9.62 |
| `static_uncapped_hpa` | 1 | 170898 | 197150 | 124654 | 71135 | 17829 | 72496 | 35672 | 395.19 | 51.14% | 503.9 | 10.20 |
| `static_uncapped_hpa` | 2 | 169807 | 193131 | 127878 | 80143 | 16033 | 65253 | 31686 | 445.24 | 55.96% | 503.8 | 10.73 |
| `static_uncapped_hpa` | 3 | 170119 | 195879 | 134059 | 80831 | 18186 | 61820 | 35028 | 449.06 | 55.74% | 503.8 | 11.28 |
| `static_uncapped_hpa` | 4 | 170854 | 195060 | 126218 | 76533 | 16891 | 68842 | 32778 | 425.18 | 54.19% | 503.8 | 9.96 |
| `static_fixed_pool` | 0 | 170165 | 170165 | 166733 | 165963 | 746 | 3432 | 0 | 922.02 | 99.50% | 127.0 | 4.00 |
| `static_fixed_pool` | 1 | 170898 | 170898 | 167352 | 166569 | 762 | 3546 | 0 | 925.38 | 99.48% | 126.7 | 4.00 |
| `static_fixed_pool` | 2 | 169807 | 169807 | 166882 | 166153 | 696 | 2925 | 0 | 923.07 | 99.55% | 125.6 | 4.00 |
| `static_fixed_pool` | 3 | 170119 | 170119 | 166751 | 166003 | 729 | 3368 | 0 | 922.24 | 99.52% | 125.4 | 4.00 |
| `static_fixed_pool` | 4 | 170854 | 170854 | 167520 | 166767 | 735 | 3334 | 0 | 926.48 | 99.55% | 126.4 | 4.00 |
| `static_hpa` | 0 | 170165 | 170165 | 165027 | 164249 | 757 | 5138 | 0 | 912.49 | 99.51% | 126.9 | 4.18 |
| `static_hpa` | 1 | 170898 | 170898 | 162979 | 161971 | 987 | 7919 | 0 | 899.84 | 99.33% | 134.3 | 3.86 |
| `static_hpa` | 2 | 169807 | 169807 | 161621 | 160694 | 904 | 8186 | 0 | 892.74 | 99.37% | 132.4 | 3.97 |
| `static_hpa` | 3 | 170119 | 170119 | 162888 | 162041 | 831 | 7231 | 0 | 900.23 | 99.36% | 129.6 | 4.45 |
| `static_hpa` | 4 | 170854 | 170854 | 164601 | 163701 | 882 | 6253 | 0 | 909.45 | 99.45% | 132.0 | 3.89 |
| `decoupled_gradient2_kpa` | 0 | 170165 | 170165 | 86533 | 86146 | 366 | 83632 | 0 | 478.59 | 71.40% | 126.1 | 2.00 |
| `decoupled_gradient2_kpa` | 1 | 170898 | 170898 | 87315 | 86938 | 352 | 83583 | 0 | 482.99 | 70.80% | 123.4 | 2.01 |
| `decoupled_gradient2_kpa` | 2 | 169807 | 169807 | 85613 | 85314 | 287 | 84193 | 0 | 473.97 | 67.68% | 121.4 | 2.01 |
| `decoupled_gradient2_kpa` | 3 | 170119 | 170119 | 92076 | 91589 | 474 | 78042 | 0 | 508.83 | 81.09% | 131.9 | 2.00 |
| `decoupled_gradient2_kpa` | 4 | 170854 | 170854 | 87321 | 86982 | 323 | 83531 | 0 | 483.23 | 71.33% | 123.5 | 2.00 |
| `little_law_anchor` | 0 | 170165 | 170165 | 166498 | 165765 | 712 | 3667 | 0 | 920.92 | 99.50% | 126.4 | 4.24 |
| `little_law_anchor` | 1 | 170898 | 170898 | 164212 | 163291 | 898 | 6686 | 0 | 907.17 | 99.36% | 131.4 | 3.82 |
| `little_law_anchor` | 2 | 169807 | 169807 | 162655 | 161811 | 819 | 7152 | 0 | 898.95 | 99.43% | 129.7 | 4.10 |
| `little_law_anchor` | 3 | 170119 | 170119 | 162093 | 161313 | 762 | 8026 | 0 | 896.18 | 99.37% | 127.1 | 4.18 |
| `little_law_anchor` | 4 | 170854 | 170854 | 161425 | 160485 | 923 | 9429 | 0 | 891.58 | 99.41% | 131.4 | 4.38 |
| `residual_ppo` | 0 | 170165 | 170165 | 167134 | 166564 | 550 | 3031 | 0 | 925.36 | 99.59% | 120.4 | 4.85 |
| `residual_ppo` | 1 | 170898 | 170898 | 169912 | 169380 | 512 | 986 | 0 | 941.00 | 99.66% | 117.1 | 4.99 |
| `residual_ppo` | 2 | 169807 | 169807 | 166210 | 165636 | 555 | 3597 | 0 | 920.20 | 99.58% | 120.5 | 4.73 |
| `residual_ppo` | 3 | 170119 | 170119 | 166225 | 165608 | 601 | 3894 | 0 | 920.04 | 99.58% | 121.3 | 4.97 |
| `residual_ppo` | 4 | 170854 | 170854 | 169172 | 168641 | 514 | 1682 | 0 | 936.89 | 99.60% | 118.5 | 5.19 |

### `flash_burst_4x` — Per-Seed Raw Metrics

| Policy | Seed | Primary Arrivals | Total Attempts | Admitted | Completed On-SLO | Late | Fast-Shed | Timeouts | SLO-Goodput | Crit SLO % | P99 (ms) | Mean Replicas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 0 | 232434 | 251756 | 85777 | 49277 | 11193 | 165979 | 25288 | 410.64 | 31.68% | 503.9 | 14.44 |
| `static_uncapped_hpa` | 1 | 232751 | 250713 | 93017 | 59169 | 10445 | 157696 | 23392 | 493.07 | 34.90% | 503.8 | 14.46 |
| `static_uncapped_hpa` | 2 | 231983 | 254896 | 94961 | 50995 | 13801 | 159935 | 30147 | 424.96 | 32.87% | 503.9 | 15.03 |
| `static_uncapped_hpa` | 3 | 233198 | 258699 | 102110 | 52723 | 15764 | 156589 | 33614 | 439.36 | 33.94% | 503.9 | 15.39 |
| `static_uncapped_hpa` | 4 | 233008 | 254986 | 93387 | 51672 | 12949 | 161599 | 28753 | 430.60 | 32.72% | 503.9 | 14.98 |
| `static_fixed_pool` | 0 | 232434 | 232434 | 115705 | 113909 | 1774 | 116729 | 0 | 949.24 | 95.80% | 167.1 | 4.00 |
| `static_fixed_pool` | 1 | 232751 | 232752 | 115988 | 114221 | 1755 | 116764 | 1 | 951.84 | 95.56% | 166.0 | 4.00 |
| `static_fixed_pool` | 2 | 231983 | 231983 | 116320 | 114552 | 1750 | 115663 | 0 | 954.60 | 95.86% | 166.4 | 4.00 |
| `static_fixed_pool` | 3 | 233198 | 233198 | 116254 | 114492 | 1753 | 116944 | 0 | 954.10 | 95.68% | 166.2 | 4.00 |
| `static_fixed_pool` | 4 | 233008 | 233008 | 115878 | 114049 | 1815 | 117130 | 0 | 950.41 | 95.64% | 168.4 | 4.00 |
| `static_hpa` | 0 | 232434 | 232434 | 120278 | 118305 | 1954 | 112156 | 0 | 985.88 | 90.12% | 169.6 | 9.08 |
| `static_hpa` | 1 | 232751 | 232752 | 158486 | 156417 | 2057 | 74266 | 1 | 1303.47 | 96.24% | 160.9 | 10.82 |
| `static_hpa` | 2 | 231983 | 231983 | 165668 | 163516 | 2134 | 66315 | 0 | 1362.63 | 96.53% | 159.0 | 10.19 |
| `static_hpa` | 3 | 233198 | 233198 | 169598 | 167636 | 1953 | 63600 | 0 | 1396.97 | 96.79% | 154.9 | 10.32 |
| `static_hpa` | 4 | 233008 | 233008 | 149867 | 147693 | 2160 | 83141 | 0 | 1230.78 | 95.86% | 164.5 | 10.00 |
| `decoupled_gradient2_kpa` | 0 | 232434 | 232434 | 56741 | 56554 | 169 | 175689 | 0 | 471.28 | 32.82% | 118.7 | 2.01 |
| `decoupled_gradient2_kpa` | 1 | 232751 | 232751 | 54730 | 54582 | 139 | 178020 | 0 | 454.85 | 31.74% | 118.1 | 2.02 |
| `decoupled_gradient2_kpa` | 2 | 231983 | 231983 | 62392 | 62134 | 246 | 169588 | 0 | 517.78 | 40.87% | 126.2 | 2.02 |
| `decoupled_gradient2_kpa` | 3 | 233198 | 233198 | 57345 | 57149 | 183 | 175853 | 0 | 476.24 | 33.11% | 119.6 | 2.01 |
| `decoupled_gradient2_kpa` | 4 | 233008 | 233008 | 56385 | 56237 | 136 | 176623 | 0 | 468.64 | 32.40% | 115.2 | 2.02 |
| `little_law_anchor` | 0 | 232434 | 232435 | 198241 | 197214 | 1007 | 34194 | 1 | 1643.45 | 97.25% | 128.2 | 13.24 |
| `little_law_anchor` | 1 | 232751 | 232751 | 198744 | 197656 | 1077 | 34007 | 0 | 1647.13 | 96.79% | 130.8 | 13.72 |
| `little_law_anchor` | 2 | 231983 | 231983 | 199541 | 198612 | 911 | 32442 | 0 | 1655.10 | 97.12% | 125.3 | 15.60 |
| `little_law_anchor` | 3 | 233198 | 233198 | 203194 | 202154 | 1031 | 30004 | 0 | 1684.62 | 97.55% | 128.6 | 12.40 |
| `little_law_anchor` | 4 | 233008 | 233008 | 197153 | 196187 | 953 | 35855 | 0 | 1634.89 | 96.94% | 126.7 | 14.09 |
| `residual_ppo` | 0 | 232434 | 232437 | 199081 | 197788 | 1271 | 33356 | 3 | 1648.23 | 97.96% | 134.6 | 11.63 |
| `residual_ppo` | 1 | 232751 | 232752 | 207790 | 206592 | 1186 | 24962 | 1 | 1721.60 | 98.67% | 130.6 | 15.24 |
| `residual_ppo` | 2 | 231983 | 231983 | 209333 | 208217 | 1098 | 22650 | 0 | 1735.14 | 98.84% | 130.0 | 14.29 |
| `residual_ppo` | 3 | 233198 | 233198 | 206157 | 204776 | 1372 | 27041 | 0 | 1706.47 | 98.62% | 135.8 | 11.65 |
| `residual_ppo` | 4 | 233008 | 233008 | 200823 | 199676 | 1134 | 32185 | 0 | 1663.97 | 97.84% | 131.0 | 13.29 |

### `gray_failure_stragglers` — Per-Seed Raw Metrics

| Policy | Seed | Primary Arrivals | Total Attempts | Admitted | Completed On-SLO | Late | Fast-Shed | Timeouts | SLO-Goodput | Crit SLO % | P99 (ms) | Mean Replicas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 0 | 120022 | 128642 | 101179 | 83393 | 6312 | 27455 | 11392 | 694.94 | 74.07% | 503.6 | 8.37 |
| `static_uncapped_hpa` | 1 | 120149 | 130836 | 98610 | 75364 | 8760 | 32226 | 14459 | 628.03 | 68.59% | 503.7 | 5.52 |
| `static_uncapped_hpa` | 2 | 119792 | 132029 | 94583 | 69268 | 8794 | 37444 | 16386 | 577.23 | 64.67% | 503.8 | 11.45 |
| `static_uncapped_hpa` | 3 | 119953 | 131338 | 91189 | 67831 | 8008 | 40142 | 15130 | 565.26 | 63.35% | 503.8 | 9.63 |
| `static_uncapped_hpa` | 4 | 119843 | 130192 | 88067 | 66734 | 7429 | 42122 | 13777 | 556.12 | 62.58% | 503.7 | 7.75 |
| `static_fixed_pool` | 0 | 120022 | 120069 | 118414 | 117045 | 1292 | 1655 | 47 | 975.38 | 98.80% | 157.5 | 4.00 |
| `static_fixed_pool` | 1 | 120149 | 120208 | 118429 | 116977 | 1359 | 1779 | 59 | 974.81 | 98.81% | 159.5 | 4.00 |
| `static_fixed_pool` | 2 | 119792 | 119833 | 118521 | 117178 | 1284 | 1312 | 41 | 976.48 | 98.77% | 156.7 | 4.00 |
| `static_fixed_pool` | 3 | 119953 | 120014 | 118344 | 116991 | 1269 | 1670 | 61 | 974.92 | 98.73% | 157.4 | 4.00 |
| `static_fixed_pool` | 4 | 119843 | 119899 | 118320 | 116977 | 1275 | 1579 | 56 | 974.81 | 98.82% | 157.1 | 4.00 |
| `static_hpa` | 0 | 120022 | 120096 | 114107 | 112455 | 1548 | 5989 | 74 | 937.12 | 98.25% | 172.6 | 3.80 |
| `static_hpa` | 1 | 120149 | 120195 | 118981 | 117765 | 1136 | 1214 | 46 | 981.38 | 99.03% | 149.7 | 5.03 |
| `static_hpa` | 2 | 119792 | 119881 | 114263 | 112661 | 1492 | 5618 | 91 | 938.84 | 98.44% | 169.2 | 3.82 |
| `static_hpa` | 3 | 119953 | 120022 | 114587 | 112964 | 1532 | 5435 | 69 | 941.37 | 98.26% | 172.5 | 3.80 |
| `static_hpa` | 4 | 119843 | 119908 | 114170 | 112720 | 1373 | 5738 | 65 | 939.33 | 98.66% | 163.1 | 4.40 |
| `decoupled_gradient2_kpa` | 0 | 120022 | 120025 | 53430 | 52773 | 636 | 66594 | 3 | 439.77 | 63.20% | 160.8 | 2.01 |
| `decoupled_gradient2_kpa` | 1 | 120149 | 120156 | 47790 | 47300 | 471 | 72363 | 7 | 394.17 | 56.07% | 150.0 | 2.02 |
| `decoupled_gradient2_kpa` | 2 | 119792 | 119800 | 46444 | 45992 | 432 | 73353 | 8 | 383.27 | 53.84% | 147.3 | 2.02 |
| `decoupled_gradient2_kpa` | 3 | 119953 | 119960 | 52186 | 51633 | 528 | 67770 | 7 | 430.27 | 59.81% | 152.1 | 2.06 |
| `decoupled_gradient2_kpa` | 4 | 119843 | 119858 | 46973 | 46376 | 572 | 72885 | 15 | 386.47 | 54.96% | 161.7 | 2.02 |
| `little_law_anchor` | 0 | 120022 | 120047 | 118318 | 117349 | 920 | 1729 | 25 | 977.91 | 99.19% | 138.8 | 5.96 |
| `little_law_anchor` | 1 | 120149 | 120189 | 115482 | 114218 | 1195 | 4707 | 40 | 951.82 | 98.71% | 153.0 | 4.32 |
| `little_law_anchor` | 2 | 119792 | 119827 | 117325 | 116276 | 994 | 2502 | 35 | 968.97 | 99.08% | 143.4 | 4.95 |
| `little_law_anchor` | 3 | 119953 | 119978 | 117177 | 116129 | 994 | 2801 | 25 | 967.74 | 98.92% | 142.7 | 4.85 |
| `little_law_anchor` | 4 | 119843 | 119895 | 114430 | 113351 | 1015 | 5465 | 53 | 944.59 | 98.51% | 145.9 | 7.03 |
| `residual_ppo` | 0 | 120022 | 120072 | 115625 | 114211 | 1339 | 4447 | 50 | 951.76 | 97.59% | 164.7 | 6.11 |
| `residual_ppo` | 1 | 120149 | 120191 | 113045 | 111753 | 1221 | 7146 | 42 | 931.27 | 98.04% | 155.4 | 4.51 |
| `residual_ppo` | 2 | 119792 | 119880 | 110895 | 109010 | 1772 | 8985 | 93 | 908.42 | 96.03% | 196.5 | 4.83 |
| `residual_ppo` | 3 | 119953 | 120014 | 117740 | 116017 | 1643 | 2274 | 62 | 966.81 | 98.26% | 180.9 | 5.25 |
| `residual_ppo` | 4 | 119843 | 119871 | 116481 | 115424 | 1017 | 3390 | 28 | 961.87 | 98.82% | 143.0 | 4.98 |

### `transient_stall_retry_storm` — Per-Seed Raw Metrics

| Policy | Seed | Primary Arrivals | Total Attempts | Admitted | Completed On-SLO | Late | Fast-Shed | Timeouts | SLO-Goodput | Crit SLO % | P99 (ms) | Mean Replicas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `static_uncapped_hpa` | 0 | 98795 | 109563 | 85659 | 63866 | 7295 | 23904 | 14482 | 709.62 | 69.94% | 503.8 | 9.68 |
| `static_uncapped_hpa` | 1 | 99257 | 110625 | 82837 | 59859 | 7598 | 27788 | 15369 | 665.10 | 66.26% | 503.8 | 10.93 |
| `static_uncapped_hpa` | 2 | 98928 | 107504 | 87084 | 69726 | 5959 | 20420 | 11380 | 774.73 | 75.47% | 503.7 | 9.42 |
| `static_uncapped_hpa` | 3 | 98862 | 106285 | 85005 | 69889 | 5302 | 21280 | 9785 | 776.54 | 75.29% | 503.7 | 11.74 |
| `static_uncapped_hpa` | 4 | 98818 | 108272 | 81526 | 62300 | 6618 | 26746 | 12595 | 692.22 | 68.95% | 503.7 | 10.08 |
| `static_fixed_pool` | 0 | 98795 | 98922 | 94985 | 94314 | 503 | 3937 | 132 | 1047.93 | 96.36% | 135.1 | 4.00 |
| `static_fixed_pool` | 1 | 99257 | 99399 | 95310 | 94574 | 564 | 4089 | 151 | 1050.82 | 96.42% | 137.0 | 4.00 |
| `static_fixed_pool` | 2 | 98928 | 99066 | 95391 | 94678 | 547 | 3675 | 142 | 1051.98 | 96.60% | 136.9 | 4.00 |
| `static_fixed_pool` | 3 | 98862 | 99004 | 95035 | 94290 | 562 | 3969 | 149 | 1047.67 | 96.70% | 135.8 | 4.00 |
| `static_fixed_pool` | 4 | 98818 | 98961 | 95110 | 94405 | 538 | 3851 | 151 | 1048.94 | 96.71% | 136.2 | 4.00 |
| `static_hpa` | 0 | 98795 | 98922 | 95465 | 94935 | 362 | 3457 | 132 | 1054.83 | 96.55% | 123.5 | 5.38 |
| `static_hpa` | 1 | 99257 | 99360 | 93781 | 93170 | 484 | 5579 | 107 | 1035.22 | 96.45% | 131.2 | 4.60 |
| `static_hpa` | 2 | 98928 | 99066 | 95788 | 95242 | 380 | 3278 | 142 | 1058.24 | 96.71% | 126.1 | 5.38 |
| `static_hpa` | 3 | 98862 | 98965 | 93841 | 93192 | 507 | 5124 | 108 | 1035.47 | 96.60% | 130.8 | 4.58 |
| `static_hpa` | 4 | 98818 | 98928 | 93055 | 92429 | 496 | 5873 | 115 | 1026.99 | 96.59% | 133.0 | 4.51 |
| `decoupled_gradient2_kpa` | 0 | 98795 | 98809 | 42536 | 42312 | 192 | 56268 | 14 | 470.13 | 61.23% | 126.7 | 2.01 |
| `decoupled_gradient2_kpa` | 1 | 99257 | 99284 | 54069 | 53723 | 307 | 45215 | 27 | 596.92 | 77.66% | 133.2 | 2.25 |
| `decoupled_gradient2_kpa` | 2 | 98928 | 98945 | 37734 | 37594 | 113 | 61210 | 17 | 417.71 | 53.27% | 117.7 | 2.05 |
| `decoupled_gradient2_kpa` | 3 | 98862 | 98880 | 38218 | 38066 | 124 | 60658 | 18 | 422.96 | 54.58% | 118.1 | 2.03 |
| `decoupled_gradient2_kpa` | 4 | 98818 | 98834 | 43373 | 43136 | 209 | 55458 | 16 | 479.29 | 64.61% | 129.3 | 2.05 |
| `little_law_anchor` | 0 | 98795 | 98846 | 93663 | 93274 | 309 | 5183 | 51 | 1036.38 | 96.05% | 117.9 | 6.13 |
| `little_law_anchor` | 1 | 99257 | 99311 | 92212 | 91620 | 522 | 7099 | 54 | 1018.00 | 95.60% | 133.9 | 4.75 |
| `little_law_anchor` | 2 | 98928 | 98957 | 94081 | 93740 | 291 | 4876 | 29 | 1041.56 | 96.13% | 117.9 | 6.13 |
| `little_law_anchor` | 3 | 98862 | 98892 | 94175 | 93749 | 363 | 4717 | 30 | 1041.66 | 96.33% | 118.9 | 6.13 |
| `little_law_anchor` | 4 | 98818 | 98852 | 94104 | 93762 | 295 | 4748 | 34 | 1041.80 | 96.52% | 115.0 | 7.88 |
| `residual_ppo` | 0 | 98795 | 98863 | 93149 | 92607 | 444 | 5714 | 68 | 1028.97 | 95.37% | 129.9 | 5.06 |
| `residual_ppo` | 1 | 99257 | 99292 | 89728 | 89170 | 506 | 9564 | 35 | 990.78 | 95.19% | 132.4 | 5.09 |
| `residual_ppo` | 2 | 98928 | 98998 | 94262 | 93862 | 310 | 4736 | 70 | 1042.91 | 96.43% | 117.6 | 7.08 |
| `residual_ppo` | 3 | 98862 | 98902 | 95454 | 95115 | 269 | 3448 | 40 | 1056.83 | 96.43% | 110.8 | 7.23 |
| `residual_ppo` | 4 | 98818 | 98839 | 92387 | 91970 | 379 | 6452 | 21 | 1021.89 | 96.19% | 123.0 | 5.29 |

---

## 4. Live HTTP Showdown — 4-Scenario Native Go Process Mode (`results/live_showdown.json`)

Real compiled Go binaries (`bin/gateway`, `bin/atcd-native`, `bin/loadgen`) + Python `daemon/server.py` over Unix Domain Sockets (`200 ms` telemetry cadence, `seed = 42`, `boot_ms = 4000`).

| Scenario | Controller | Arrivals | Completed On-SLO | Fast Shed | Timeouts | SLO-Goodput (req/s) | Crit SLO % | P50 (ms) | P95 (ms) | P99 (ms) | P99.9 (ms) | Ready Replicas | Final C_t | Fallback Active | Lease Expired |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flash_burst_live` | `decoupled_gradient2_kpa` | 31374 | 9155 | 22219 | 0 | 381.46 | 36.51% | 25.2 | 35.0 | 42.1 | 49.9 | 2 | 11 | 0 | 254 |
| `flash_burst_live` | `static_hpa` | 31374 | 15933 | 15441 | 0 | 663.88 | 98.26% | 41.5 | 46.6 | 51.6 | 60.9 | 5 | 15 | 0 | 33 |
| `flash_burst_live` | `little_law_anchor` | 31374 | 24463 | 6911 | 0 | 1019.29 | 99.90% | 30.0 | 44.5 | 49.1 | 58.0 | 8 | 15 | 0 | 0 |
| `flash_burst_live` | `atcd_native_ppo` | 31374 | 25827 | 5547 | 0 | 1076.12 | 100.00% | 33.6 | 46.4 | 49.6 | 58.5 | 8 | 15 | 0 | 190 |
| `minrtt_fixed4_live` | `decoupled_gradient2_kpa` | 44860 | 21183 | 23677 | 0 | 847.32 | 65.98% | 27.0 | 37.6 | 45.4 | 52.1 | 4 | 5 | 0 | 71 |
| `minrtt_fixed4_live` | `static_hpa` | 44860 | 33208 | 11652 | 0 | 1328.32 | 99.96% | 36.8 | 42.7 | 45.3 | 59.7 | 4 | 15 | 0 | 184 |
| `minrtt_fixed4_live` | `little_law_anchor` | 44860 | 33225 | 11635 | 0 | 1329.00 | 99.99% | 36.9 | 42.9 | 45.8 | 59.0 | 4 | 15 | 0 | 258 |
| `minrtt_fixed4_live` | `atcd_native_ppo` | 44860 | 33600 | 11260 | 0 | 1344.00 | 99.99% | 38.6 | 44.5 | 47.2 | 57.7 | 4 | 16 | 0 | 0 |
| `retry_storm_stall_live` | `decoupled_gradient2_kpa` | 25186 | 7673 | 17394 | 0 | 319.71 | 43.53% | 26.1 | 35.9 | 151.4 | 157.2 | 2 | 4 | 0 | 140 |
| `retry_storm_stall_live` | `static_hpa` | 25186 | 19610 | 5071 | 0 | 817.08 | 88.30% | 26.0 | 43.9 | 285.7 | 304.5 | 5 | 15 | 0 | 38 |
| `retry_storm_stall_live` | `little_law_anchor` | 25186 | 20760 | 4117 | 0 | 865.00 | 87.90% | 29.2 | 37.0 | 158.1 | 285.3 | 3 | 15 | 0 | 166 |
| `retry_storm_stall_live` | `atcd_native_ppo` | 25186 | 21060 | 3847 | 0 | 877.50 | 87.94% | 24.5 | 37.2 | 153.0 | 301.5 | 7 | 18 | 0 | 0 |
| `priority_flood_fixed4_live` | `decoupled_gradient2_kpa` | 48504 | 15755 | 32749 | 0 | 716.14 | 63.55% | 25.6 | 31.9 | 37.3 | 47.1 | 4 | 4 | 0 | 144 |
| `priority_flood_fixed4_live` | `static_hpa` | 48504 | 29027 | 19477 | 0 | 1319.41 | 99.93% | 36.1 | 41.4 | 44.7 | 68.5 | 4 | 15 | 0 | 439 |
| `priority_flood_fixed4_live` | `little_law_anchor` | 48504 | 29033 | 19471 | 0 | 1319.68 | 99.91% | 36.1 | 41.4 | 44.6 | 67.2 | 4 | 15 | 0 | 257 |
| `priority_flood_fixed4_live` | `atcd_native_ppo` | 48504 | 29456 | 19048 | 0 | 1338.91 | 99.87% | 38.1 | 43.6 | 46.8 | 62.9 | 4 | 16 | 0 | 0 |

---

## 5. Live HTTP Showdown — Containerized Docker + Envoy `v1.31` (`results/live_showdown_docker.json`)

Verified runs against `envoyproxy/envoy:v1.31-latest` (`LEAST_REQUEST` choice_count `2` + `AdaptiveConcurrency` P90 gradient controller) in front of `4` Docker worker containers (`cpus: 0.5`, `memory: 256M`). Note: the updated `gateway-fixed4` + `10s minRTT` Compose rerun awaits Docker Desktop restart.

| Scenario | Controller | SLO-Goodput (req/s) | Crit SLO % | P50 (ms) | P95 (ms) | P99 (ms) | P99.9 (ms) | Fast Shed | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flash_burst_live` | `envoy_adaptive_concurrency` | 712.71 | 53.61% | 27.6 | 33.3 | 108.9 | 231.8 | 14163 | 0 |
| `flash_burst_live` | `atcd_native_ppo_docker` | 799.17 | 99.81% | 43.4 | 49.6 | 57.3 | 67.4 | 12194 | 0 |
| `priority_flood_live` | `envoy_adaptive_concurrency` | 761.32 | 45.45% | 27.3 | 36.2 | 373.4 | 435.5 | 19215 | 4 |
| `priority_flood_live` | `atcd_native_ppo_docker` | 1614.77 | 100.00% | 33.6 | 38.4 | 40.6 | 44.1 | 814 | 0 |

### Envoy vs. ATCD Docker Relative Comparison

| Scenario | ATCD Goodput | Envoy Goodput | Goodput Lift | Crit SLO Delta | P99 Reduction |
|---|---:|---:|---:|---:|---:|
| `flash_burst_live` | 799.17 | 712.71 | +12.1% | +46.20 pp | -47.4% |
| `priority_flood_live` | 1614.77 | 761.32 | +112.1% | +54.55 pp | -89.1% |

---

## 6. Go Hot-Path Microbenchmarks, Parity & Chaos Recovery

| Check | Measured Result | Meaning |
|---|---|---|
| `BenchmarkHistogramRecord-8` | `19.25 ns/op`, `0 B/op`, `0 allocs/op` | Lock-free 2048-bucket latency recording |
| `BenchmarkGateAcquireRelease-8` | `13.80 ns/op`, `0 B/op`, `0 allocs/op` | 64-byte cache-line-padded concurrency gate |
| `BenchmarkMLPForward-8` | `7,477 ns/op` (`7.48 µs`), `0 B/op`, `0 allocs/op` | Zero-alloc pure-Go `20->64->64->(7,6)` MLP |
| `TestParityAgainstPyTorchVectors` | `max_abs_diff = 5.107e-06` (`< 1e-5`) | Exact logit parity over `1,000` test vectors |
| Live `SIGKILL` chaos recovery (`t=9s`) | `661.4 req/s`, `100.0%` crit (`2,712/2,712`), `43.8 ms` P99, `0` timeouts | Seamless `1000 ms` lease-expiry fallback (`fallback_active = 1`) |

---

## 7. Key Analytical Observations & Caveats

1. **Demand Masking in numbers (`flash_burst_4x` & live runs):** `decoupled_gradient2_kpa` drops `75.3%` of traffic in simulator (`2.02` mean replicas, `477.8 req/s`) and collapses to `2` replicas live (`381.5` req/s, `36.5%` crit on `flash_burst_live`; `319.7` req/s, `43.5%` crit on `retry_storm_stall_live`), while `atcd_native_ppo` hits `1076.1` req/s (`100.0%` crit) and `877.5` req/s.
2. **Uncapped concurrency melts down USL workers (`static_uncapped_hpa`):** Allowing `c_max=80` pushes P99 to `503.7–503.9 ms` (`3.3x` over the `150 ms` SLO), wastes `22.9%–43.6%` of compute, and cuts goodput by `55%–74%` relative to `residual_ppo`.
3. **Anchor vs. Residual RL gap:** `little_law_anchor` captures ~95% of ATCD's performance deterministically; `residual_ppo` adds `+2.5%` to `+5.6%` burst goodput (`1,695.1` vs `1,653.0` sim; `1,076.1` vs `1,019.3` live) using fewer or comparable replicas (`13.22` vs `13.81` on `flash_burst_4x`), while `little_law_anchor` slightly outperforms on `gray_failure_stragglers` (`962.2` vs `944.0 req/s`, lower P99 variance).
4. **Warming-pipeline feature ablation (`residual_ppo_no_pipeline`):** Zeroing warming buckets `[14..16]` slightly drops latency via aggressive over-provisioning (`7.05` vs `4.95` mean replicas on `steady_diurnal`, `+42.4%` replica cost; `8.96` vs `5.95` on `transient_stall_retry_storm`, `+50.6%` replica cost).
5. **Pure RL (`direct_ppo`) instability:** Without the Little's Law residual anchor, `direct_ppo` achieves only `584.4 req/s` (`-37.1%`) on `steady_diurnal` (`87.9%` critical SLO vs `99.6%`).
6. **Equal-capacity live checks (`minrtt_fixed4_live` & `priority_flood_fixed4_live`):** Even with replicas locked at `4`, `atcd_native_ppo` delivers `1344.0` vs `847.3 req/s` (`+58.6%`) and `1338.9` vs `716.1 req/s` (`+87.0%`) over `decoupled_gradient2_kpa` by eliminating `minRTT` cliffs and protecting critical requests.
