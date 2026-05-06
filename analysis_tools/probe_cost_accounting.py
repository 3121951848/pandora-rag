#!/usr/bin/env python3
"""
Merge Stage 2 probe avg_steps / F1 rows with interpretable normalized cost components for cost accounting.

Default weights are relative units, not seconds, so the paper can fix one retrieval step as 1 and compare Full vs Lite feature-overhead assumptions:

- Retrieval: w_ret per step, usually 1.0
- Generation: w_gen per step; can be tied to token budgets or estimated from trajectories with --empirical-token-weight
- Features: w_feat_full or w_feat_lite per step; Full profiles NLI/entropy/ROUGE-like operators, while Lite keeps only the cheap subset
- Probe forward pass: w_probe per step; small relative to the backbone but listed separately for probe-overhead accounting

Example::

  python scripts/probe_cost_accounting.py \\
    --root-dir . --results-dir results \\
    --artifact-suffix _pdopt_binary_last_token \\
    --probe-variant full \\
    --out-csv results/probe_cost_accounting_full.csv

  python scripts/probe_cost_accounting.py \\
    --root-dir . --results-dir results \\
    --artifact-suffix _probe_lite \\
    --probe-variant lite \\
    --out-csv results/probe_cost_accounting_lite.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _read_probe_row(csv_path: Path) -> Dict[str, Any]:
    if not csv_path.is_file():
        raise FileNotFoundError(str(csv_path))
    df = pd.read_csv(csv_path)
    if "strategy" not in df.columns:
        raise ValueError(f"{csv_path} is missing the strategy column")
    sub = df[df["strategy"].astype(str).str.strip() == "Probe"]
    if sub.empty:
        raise ValueError(f"{csv_path} has no strategy==Probe row")
    row = sub.iloc[0]
    out: Dict[str, Any] = {
        "avg_steps": float(row["avg_steps"]),
        "avg_f1": float(row["avg_f1"]),
    }
    if "avg_em" in row:
        out["avg_em"] = float(row["avg_em"])
    if "avg_cost" in row:
        out["avg_cost_oracle_metric"] = float(row["avg_cost"])
    return out


def _mean_tokens_per_step(
    trajectories_jsonl: Path,
    *,
    max_lines: int = 10_000,
) -> float:
    """Average token_count over all steps in each trajectory jsonl."""
    if not trajectories_jsonl.is_file():
        return float("nan")
    vals: List[float] = []
    n_lines = 0
    with trajectories_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if n_lines >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            for st in obj.get("steps") or []:
                c = st.get("cost") or {}
                vals.append(float(c.get("token_count", 0) or 0.0))
    return float(np.mean(vals)) if vals else float("nan")


def _mean_retrieval_calls_per_step(
    trajectories_jsonl: Path,
    *,
    max_lines: int = 10_000,
) -> float:
    if not trajectories_jsonl.is_file():
        return float("nan")
    vals: List[float] = []
    n_lines = 0
    with trajectories_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if n_lines >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            for st in obj.get("steps") or []:
                c = st.get("cost") or {}
                vals.append(float(c.get("retrieval_calls", 1) or 1.0))
    return float(np.mean(vals)) if vals else float("nan")


def build_rows_for_datasets(
    *,
    root: Path,
    results_dir: Path,
    datasets: List[str],
    artifact_suffix: str,
    probe_variant: str,
    w_retrieval: float,
    w_generation: float,
    w_feat_full: float,
    w_feat_lite: float,
    w_probe: float,
    split_for_trajectories: str,
    empirical_token_mult: bool,
    empirical_retrieval_mult: bool,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    w_feat = w_feat_lite if probe_variant == "lite" else w_feat_full

    for ds in datasets:
        table = results_dir / f"stage2_probe_table_{ds}{artifact_suffix}.csv"
        pr = _read_probe_row(table)
        avg_steps = float(pr["avg_steps"])

        traj_p = root / "cache" / "trajectories" / ds / split_for_trajectories / "trajectories.jsonl"
        mtok = _mean_tokens_per_step(traj_p) if empirical_token_mult else float("nan")
        mret = _mean_retrieval_calls_per_step(traj_p) if empirical_retrieval_mult else float("nan")

        gen_mult = 1.0
        if empirical_token_mult and np.isfinite(mtok) and mtok > 0:
            # Scale one generation per step by relative token volume; this is a configurable reporting convention for the paper.
            gen_mult = float(mtok)

        ret_mult = 1.0
        if empirical_retrieval_mult and np.isfinite(mret) and mret > 0:
            ret_mult = float(mret)

        c_ret = avg_steps * w_retrieval * ret_mult
        c_gen = avg_steps * w_generation * gen_mult
        c_feat = avg_steps * w_feat
        c_probe = avg_steps * w_probe
        total = c_ret + c_gen + c_feat + c_probe

        rows.append(
            {
                "dataset": ds,
                "probe_variant": probe_variant,
                "artifact_suffix": artifact_suffix or "(default)",
                "avg_steps": avg_steps,
                "avg_f1": float(pr["avg_f1"]),
                "avg_em": float(pr.get("avg_em", float("nan"))),
                "retrieval_component": c_ret,
                "generation_component": c_gen,
                "feature_overhead_component": c_feat,
                "probe_forward_component": c_probe,
                "total_normalized_cost": total,
                "weight_retrieval": w_retrieval,
                "weight_generation": w_generation,
                "weight_feature_per_step": w_feat,
                "weight_probe_forward_per_step": w_probe,
                "empirical_mean_tokens_per_step": mtok,
                "empirical_mean_retrieval_calls_per_step": mret,
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe cost breakdown table from Stage 2 CSV plus configurable weights")
    p.add_argument("--root-dir", type=str, default=".")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument(
        "--artifact-suffix",
        type=str,
        default="",
        help="Match Stage 2 output, e.g. _pdopt_binary_last_token or _probe_lite.",
    )
    p.add_argument(
        "--probe-variant",
        type=str,
        choices=("full", "lite"),
        required=True,
        help="Choose w_feat_full or w_feat_lite as the per-step feature-overhead weight.",
    )
    p.add_argument(
        "--datasets",
        type=str,
        default="hotpotqa,musique,2wiki",
    )
    p.add_argument("--weight-retrieval", type=float, default=1.0)
    p.add_argument("--weight-generation", type=float, default=1.0)
    p.add_argument(
        "--weight-feat-full",
        type=float,
        default=0.08,
        help="Full Probe relative cost coefficient for extra per-step features such as NLI, entropy, and ROUGE.",
    )
    p.add_argument(
        "--weight-feat-lite",
        type=float,
        default=0.02,
        help="Lite Probe relative cost coefficient for cheap shallow features only.",
    )
    p.add_argument(
        "--weight-probe-forward",
        type=float,
        default=0.01,
        help="Relative cost of one probe MLP forward pass per step, relative to a retrieval step.",
    )
    p.add_argument(
        "--split-for-trajectories",
        type=str,
        default="test",
        help="Read cache/trajectories/<ds>/<split>/trajectories.jsonl to estimate token/retrieval means.",
    )
    p.add_argument(
        "--empirical-token-mult",
        action="store_true",
        help="Scale the generation component by mean token_count from trajectories.",
    )
    p.add_argument(
        "--empirical-retrieval-mult",
        action="store_true",
        help="Scale the retrieval component by mean retrieval_calls from trajectories.",
    )
    p.add_argument("--out-csv", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root_dir).resolve()
    res = Path(args.results_dir)
    if not res.is_absolute():
        res = (root / res).resolve()
    ds_list = [x.strip().lower() for x in str(args.datasets).split(",") if x.strip()]
    df = build_rows_for_datasets(
        root=root,
        results_dir=res,
        datasets=ds_list,
        artifact_suffix=str(args.artifact_suffix),
        probe_variant=str(args.probe_variant),
        w_retrieval=float(args.weight_retrieval),
        w_generation=float(args.weight_generation),
        w_feat_full=float(args.weight_feat_full),
        w_feat_lite=float(args.weight_feat_lite),
        w_probe=float(args.weight_probe_forward),
        split_for_trajectories=str(args.split_for_trajectories),
        empirical_token_mult=bool(args.empirical_token_mult),
        empirical_retrieval_mult=bool(args.empirical_retrieval_mult),
    )
    out = Path(args.out_csv)
    if not out.is_absolute():
        out = (root / out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
