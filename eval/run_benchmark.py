from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_GEN_PY = _ROOT / "gen" / "python"
if str(_GEN_PY) not in sys.path:
    sys.path.insert(0, str(_GEN_PY))

from control.baselines import BASELINE_NAMES, build_baseline
from control.rl.inference import RLPolicyController
from sim.engine import SimulatorEngine
from sim.metrics import EpisodeMetrics
from sim.trace import ScenarioConfig, generate_trace, load_scenarios

DEFAULT_SCENARIOS = Path(__file__).resolve().parents[1] / "configs" / "scenarios.yaml"
DEFAULT_CONTROL = Path(__file__).resolve().parents[1] / "configs" / "control.yaml"


def _run_single(job: tuple[str, str, str | None, int, str, str]) -> dict[str, Any]:
    scenario_name, policy_name, rl_bundle_path, seed, scenarios_path, control_path = job
    scenarios = load_scenarios(scenarios_path)
    cfg: ScenarioConfig = scenarios[scenario_name]
    trace = generate_trace(cfg, seed=seed)
    if rl_bundle_path:
        controller = RLPolicyController.from_json(rl_bundle_path, cfg, control_path)
    else:
        controller = build_baseline(policy_name, cfg, control_path)
    eng = SimulatorEngine(cfg, trace)
    metrics: EpisodeMetrics = eng.run(controller)
    row = asdict(metrics)
    row["policy"] = policy_name
    return row


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    if len(arr) <= 1:
        return m, 0.0
    sd = float(np.std(arr, ddof=1))
    return m, 1.96 * sd / math.sqrt(len(arr))


def format_markdown_table(rows: list[dict[str, Any]], scenarios: list[str], policies: list[str]) -> str:
    lines: list[str] = []
    for scen in scenarios:
        lines.append(f"\n### Scenario: `{scen}`")
        lines.append(
            "| Policy | SLO-Goodput (req/s) | Crit SLO % | p99 (ms) | Wasted % | Fast-Shed % | Mean Replicas | Flap/min |"
        )
        lines.append(
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        for pol in policies:
            sub = [r for r in rows if r["scenario"] == scen and r["policy"] == pol]
            if not sub:
                continue
            gp_m, gp_ci = _mean_ci95([r["slo_goodput_rps"] for r in sub])
            cr_m, cr_ci = _mean_ci95([r["critical_slo_goodput_pct"] for r in sub])
            p99_m, p99_ci = _mean_ci95([r["p99_ms"] for r in sub])
            wst_m, _ = _mean_ci95([100.0 * r["wasted_compute_fraction"] for r in sub])
            shd_m, _ = _mean_ci95([100.0 * r["fast_shed_fraction"] for r in sub])
            rep_m, _ = _mean_ci95([r["mean_billed_replicas"] for r in sub])
            flp_m, _ = _mean_ci95([r["flap_index_per_min"] for r in sub])
            lines.append(
                f"| `{pol}` | {gp_m:.1f} ± {gp_ci:.1f} | {cr_m:.1f} ± {cr_ci:.1f}% | "
                f"{p99_m:.1f} ± {p99_ci:.1f} | {wst_m:.1f}% | {shd_m:.1f}% | {rep_m:.2f} | {flp_m:.1f} |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed CRN baseline benchmarks.")
    parser.add_argument("--scenarios", nargs="+", default=["flash_burst_4x", "transient_stall_retry_storm"])
    parser.add_argument("--policies", nargs="*", default=list(BASELINE_NAMES))
    parser.add_argument(
        "--rl-policies",
        nargs="*",
        default=[],
        help="Optional RL policy specs as name=path/to/policy.json",
    )
    parser.add_argument("--seeds", type=int, default=5, help="Number of CRN seeds (0..seeds-1)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scenarios-yaml", type=str, default=str(DEFAULT_SCENARIOS))
    parser.add_argument("--control-yaml", type=str, default=str(DEFAULT_CONTROL))
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    all_scenarios = load_scenarios(args.scenarios_yaml)
    for sc in args.scenarios:
        if sc not in all_scenarios:
            raise SystemExit(f"Unknown scenario '{sc}'. Available: {list(all_scenarios.keys())}")

    rl_specs: list[tuple[str, str]] = []
    for item in args.rl_policies:
        if "=" not in item:
            raise SystemExit(f"Invalid --rl-policies spec '{item}', expected name=path.json")
        name, path = item.split("=", 1)
        rl_specs.append((name, path))

    policy_entries: list[tuple[str, str | None]] = [(p, None) for p in args.policies] + rl_specs
    ordered_names = [name for name, _ in policy_entries]

    jobs = [
        (sc, name, bundle, seed, args.scenarios_yaml, args.control_yaml)
        for sc in args.scenarios
        for name, bundle in policy_entries
        for seed in range(args.seeds)
    ]

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_run_single, jobs))
    else:
        rows = [_run_single(j) for j in jobs]

    print(format_markdown_table(rows, args.scenarios, ordered_names))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
