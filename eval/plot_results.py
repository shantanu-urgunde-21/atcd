from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    if len(arr) <= 1:
        return m, 0.0
    return m, 1.96 * float(np.std(arr, ddof=1)) / math.sqrt(len(arr))


def plot_ablation_bars(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    n_scen = len(scenarios)
    n_pol = len(policies)

    fig, ax = plt.subplots(figsize=(max(9, 2.8 * n_scen), 5.2))
    x = np.arange(n_scen)
    width = 0.80 / max(n_pol, 1)

    for j, pol in enumerate(policies):
        means, cis = [], []
        for sc in scenarios:
            vals = [r["slo_goodput_rps"] for r in rows if r["scenario"] == sc and r["policy"] == pol]
            m, ci = _mean_ci95(vals) if vals else (0.0, 0.0)
            means.append(m)
            cis.append(ci)
        offset = (j - (n_pol - 1) / 2.0) * width
        ax.bar(x + offset, means, width, yerr=cis, capsize=3, label=pol)

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15, ha="right")
    ax.set_ylabel("SLO-Goodput (req/s)")
    ax.set_title("ATCD Ablation Ladder across CRN Scenarios (Mean +/- 95% CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out_path = out_dir / "ablation_goodput.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_pareto_frontier(rows: list[dict[str, Any]], scenario: str, out_dir: Path) -> Path:
    sub = [r for r in rows if r["scenario"] == scenario]
    policies = list(dict.fromkeys(r["policy"] for r in sub))

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    points: list[tuple[str, float, float, float, float]] = []
    for pol in policies:
        p_rows = [r for r in sub if r["policy"] == pol]
        rep_m, rep_ci = _mean_ci95([r["mean_billed_replicas"] for r in p_rows])
        gp_m, gp_ci = _mean_ci95([r["slo_goodput_rps"] for r in p_rows])
        points.append((pol, rep_m, rep_ci, gp_m, gp_ci))
        ax.errorbar(
            rep_m,
            gp_m,
            xerr=rep_ci,
            yerr=gp_ci,
            fmt="o",
            markersize=7,
            capsize=4,
            label=pol,
        )

    ax.margins(x=0.16, y=0.10)
    sorted_pts = sorted(points, key=lambda p: p[3], reverse=True)
    cluster: list[tuple[str, float, float, float, float]] = []
    isolated: list[tuple[str, float, float, float, float]] = []
    for pt in sorted_pts:
        if any(
            o[0] != pt[0] and abs(pt[1] - o[1]) < 3.0 and abs(pt[3] - o[3]) < 220.0
            for o in sorted_pts
        ):
            cluster.append(pt)
        else:
            isolated.append(pt)

    for pol, rep_m, _, gp_m, _ in isolated:
        ax.annotate(
            pol,
            (rep_m, gp_m),
            textcoords="offset points",
            xytext=(8, 5),
            ha="left",
            fontsize=8,
        )

    if cluster:
        cx_min = min(p[1] for p in cluster)
        cx_max = max(p[1] for p in cluster)
        cy_min = min(p[3] - p[4] for p in cluster)
        cy_max = max(p[3] + p[4] for p in cluster)
        y_span = max(p[3] for p in sorted_pts) - min(p[3] for p in sorted_pts)
        # Put cluster labels cleanly outside the vertical errorbar band.
        above_targets = [
            (cx_min - 0.6, cy_max + 0.04 * y_span, "right"),
            (cx_max + 0.3, cy_max + 0.04 * y_span, "left"),
        ]
        below_targets = [
            (cx_min - 0.6, cy_min - 0.04 * y_span, "right"),
            (cx_max + 0.3, cy_min - 0.04 * y_span, "left"),
            (0.5 * (cx_min + cx_max), cy_min - 0.11 * y_span, "center"),
        ]
        # Top half above, bottom half below, sorted left-to-right per band to avoid crossed leaders.
        mid = len(cluster) // 2
        top_band = sorted(cluster[:mid], key=lambda p: p[1])
        bot_band = sorted(cluster[mid:], key=lambda p: p[1])
        for idx, (pol, rep_m, _, gp_m, _) in enumerate(top_band):
            tx, ty, ha = above_targets[idx % len(above_targets)]
            ty += (idx // len(above_targets)) * 0.06 * y_span
            ax.annotate(
                pol,
                (rep_m, gp_m),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.7},
            )
        bot_order = [0, 2, 1] if len(bot_band) == 3 else list(range(len(bot_band)))
        for pos, (pol, rep_m, _, gp_m, _) in zip(bot_order, bot_band):
            tx, ty, ha = below_targets[pos % len(below_targets)]
            ty -= (pos // len(below_targets)) * 0.06 * y_span
            ax.annotate(
                pol,
                (rep_m, gp_m),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.7},
            )

    ax.set_xlabel("Mean Billed Replicas (Ready + Warming)")
    ax.set_ylabel("SLO-Goodput (req/s)")
    ax.set_title(f"Efficiency Frontier on {scenario} (Top-Left is Better)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = out_dir / f"pareto_{scenario}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate ATCD ablation bar and Pareto charts.")
    p.add_argument("--in-json", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="results/plots")
    p.add_argument("--pareto-scenario", type=str, default="flash_burst_4x")
    args = p.parse_args()

    rows = json.loads(Path(args.in_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = plot_ablation_bars(rows, out_dir)
    p2 = plot_pareto_frontier(rows, args.pareto_scenario, out_dir)
    print(f"Saved plots: {p1}, {p2}")


if __name__ == "__main__":
    main()
