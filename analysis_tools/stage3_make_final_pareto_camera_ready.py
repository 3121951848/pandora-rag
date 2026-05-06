"""
Draw a camera-ready Stage 3 Pareto figure for the paper.

The figure keeps the original diagnostic semantics:
avg retrieval steps on the x-axis and avg F1 on the y-axis for Oracle,
F1-Global-Weitzman, Probe, Probe+E-value, and Probe+CP.

Inputs are compact local summaries already archived in the workspace:
  - paper material/results/stage2_probe_table_*_pdopt_best.csv
  - paper material/results/stage3_evalue_*.json

Outputs:
  - paper/figs/stage3_final_pareto_all_camera_ready.pdf
  - paper/figs/stage3_final_pareto_all_camera_ready.png
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


WORKSPACE = Path(__file__).resolve().parents[2]
RESULTS_DIR = WORKSPACE / "paper material" / "results"
OUT_DIR = WORKSPACE / "paper" / "figs"

DATASETS = ("hotpotqa", "musique", "2wiki")
DATASET_LABELS = {
    "hotpotqa": "HotpotQA",
    "musique": "MuSiQue",
    "2wiki": "2Wiki",
}

METHOD_ORDER = (
    "Oracle",
    "F1-Global-Weitzman",
    "Probe",
    "Probe+E-value",
    "Probe+CP",
)

DISPLAY_LABELS = {
    "Oracle": "Oracle",
    "F1-Global-Weitzman": "F1-GW",
    "Probe": "Probe",
    "Probe+E-value": "+E-value",
    "Probe+CP": "+CP",
}

# Okabe-Ito inspired palette plus a restrained purple for CP.
STYLE = {
    "Oracle": {
        "color": "#D55E00",
        "marker": "*",
        "size": 115,
        "zorder": 6,
    },
    "F1-Global-Weitzman": {
        "color": "#E69F00",
        "marker": "^",
        "size": 54,
        "zorder": 5,
    },
    "Probe": {
        "color": "#0072B2",
        "marker": "o",
        "size": 54,
        "zorder": 5,
    },
    "Probe+E-value": {
        "color": "#009E73",
        "marker": "D",
        "size": 54,
        "zorder": 5,
    },
    "Probe+CP": {
        "color": "#7E57C2",
        "marker": "s",
        "size": 54,
        "zorder": 5,
    },
}

def _load_stage2_table(dataset: str) -> List[Dict[str, str]]:
    path = RESULTS_DIR / f"stage2_probe_table_{dataset}_pdopt_best.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_stage3_json(dataset: str) -> Dict[str, object]:
    path = RESULTS_DIR / f"stage3_evalue_{dataset}.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _pick_stage2_row(rows: Iterable[Dict[str, str]], strategy: str) -> Dict[str, float]:
    for row in rows:
        if row.get("strategy") == strategy:
            return {
                "avg_steps": float(row["avg_steps"]),
                "avg_f1": float(row["avg_f1"]),
            }
    raise KeyError(f"Missing strategy {strategy!r}")


def _load_dataset_points(dataset: str) -> Dict[str, Dict[str, float]]:
    stage2_rows = _load_stage2_table(dataset)
    stage3 = _load_stage3_json(dataset)
    alpha_block = stage3["per_gamma"]["0.5"]["per_alpha"]["0.1"]
    summaries = alpha_block["summaries"]
    return {
        "Oracle": _pick_stage2_row(stage2_rows, "Oracle"),
        "F1-Global-Weitzman": _pick_stage2_row(stage2_rows, "Global-Weitzman"),
        "Probe": {
            "avg_steps": float(summaries["probe"]["avg_steps"]),
            "avg_f1": float(summaries["probe"]["avg_f1"]),
        },
        "Probe+E-value": {
            "avg_steps": float(summaries["probe_evalue"]["avg_steps"]),
            "avg_f1": float(summaries["probe_evalue"]["avg_f1"]),
        },
        "Probe+CP": {
            "avg_steps": float(summaries["probe_conformal_quantile"]["avg_steps"]),
            "avg_f1": float(summaries["probe_conformal_quantile"]["avg_f1"]),
        },
    }


def _pareto_frontier(points: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    pts = [(float(x), float(y)) for x, y in points]
    frontier: List[Tuple[float, float]] = []
    for i, (x_i, y_i) in enumerate(pts):
        dominated = False
        for j, (x_j, y_j) in enumerate(pts):
            if i == j:
                continue
            if (x_j <= x_i and y_j >= y_i) and (x_j < x_i or y_j > y_i):
                dominated = True
                break
        if not dominated:
            frontier.append((x_i, y_i))
    return sorted(frontier, key=lambda item: (item[0], -item[1]))


def _axis_limits(values: Iterable[float], pad_frac: float = 0.08) -> Tuple[float, float]:
    vals = list(values)
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if math.isclose(span, 0.0):
        span = max(abs(hi), 1.0) * 0.1
    pad = span * pad_frac
    return lo - pad, hi + pad


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.72,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _plot(all_points: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    _set_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.30), constrained_layout=False)

    for ax, dataset in zip(axes, DATASETS):
        points = all_points[dataset]
        xs = [points[name]["avg_steps"] for name in METHOD_ORDER]
        ys = [points[name]["avg_f1"] for name in METHOD_ORDER]
        x_min, x_max = _axis_limits(xs, 0.09)
        y_min, y_max = _axis_limits(ys, 0.16)

        ax.set_xlim(max(0.8, x_min), x_max)
        ax.set_ylim(max(0.0, y_min), min(0.86, y_max))
        ax.set_title(DATASET_LABELS[dataset], pad=4.0, fontweight="semibold")
        ax.set_xlabel("Avg. retrieval steps", labelpad=2.2)
        if ax is axes[0]:
            ax.set_ylabel("Avg. F1", labelpad=2.2)
        else:
            ax.set_ylabel("")

        ax.grid(axis="y", color="#E5E7EB", linewidth=0.55)
        ax.grid(axis="x", color="#F1F5F9", linewidth=0.42)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

        # A faint guide makes the nondominated envelope visible without
        # implying temporal or algorithmic progression between methods.
        frontier = _pareto_frontier((points[name]["avg_steps"], points[name]["avg_f1"]) for name in METHOD_ORDER)
        if len(frontier) >= 2:
            ax.plot(
                [p[0] for p in frontier],
                [p[1] for p in frontier],
                color="#334155",
                linewidth=0.8,
                linestyle=(0, (3, 2)),
                alpha=0.72,
                zorder=2,
            )

        for name in METHOD_ORDER:
            point = points[name]
            style = STYLE[name]
            ax.scatter(
                point["avg_steps"],
                point["avg_f1"],
                s=style["size"],
                marker=style["marker"],
                color=style["color"],
                edgecolor="white",
                linewidth=0.58,
                zorder=style["zorder"],
            )
    handles = [
        Line2D(
            [0],
            [0],
            marker=STYLE[name]["marker"],
            color="none",
            markerfacecolor=STYLE[name]["color"],
            markeredgecolor="white",
            markeredgewidth=0.58,
            markersize=5.7 if name != "Oracle" else 7.4,
            label=DISPLAY_LABELS[name],
        )
        for name in METHOD_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.015),
        handletextpad=0.35,
        columnspacing=0.98,
    )

    fig.subplots_adjust(left=0.073, right=0.994, bottom=0.20, top=0.79, wspace=0.29)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "stage3_final_pareto_all_camera_ready.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "stage3_final_pareto_all_camera_ready.png", dpi=360, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    all_points = {dataset: _load_dataset_points(dataset) for dataset in DATASETS}
    _plot(all_points)


if __name__ == "__main__":
    main()
