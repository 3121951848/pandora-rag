#!/usr/bin/env python3
"""Bucket trajectories by their minimum absolute Bellman-oracle margin.

The main diagnostic quantity is:

  min_path = min_k |m_k|

where m_k is the Bellman margin between continuing and stopping at step k on a
trajectory. A trajectory is therefore assigned according to its most ambiguous
step, not according to the average margin along the path.

Expected oracle-label input is the Stage-1 JSONL file written at:

  cache/oracle/<dataset>/test_oracle_labels.jsonl

Each row should contain an ``id`` and ``step_targets`` mapping. Each target entry
should contain ``margin``. If an outcomes CSV is supplied, it should contain one
row per question with columns for Probe F1 and Global-Weitzman F1. The script
then reports the bucket-level mean F1 gap:

  delta_f1 = mean_f1(Probe) - mean_f1(Global-Weitzman)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_BUCKETS = (
    ("[0,0.01)", 0.0, 0.01),
    ("[0.01,0.05)", 0.01, 0.05),
    ("[0.05,0.1)", 0.05, 0.1),
    ("[0.1,1]", 0.1, float("inf")),
)


def _bucket_name(value: float) -> str:
    for name, lo, hi in DEFAULT_BUCKETS:
        if lo <= value < hi:
            return name
    return "unknown"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _target_items(targets: Any):
    if isinstance(targets, list):
        return enumerate(targets, start=1)
    if isinstance(targets, dict):
        return targets.items()
    return []


def _min_path(row: dict[str, Any]) -> float | None:
    margins: list[float] = []
    for _, target in _target_items(row.get("step_targets") or {}):
        if not isinstance(target, dict):
            continue
        try:
            margins.append(abs(float(target.get("margin", 0.0))))
        except (TypeError, ValueError):
            continue
    if not margins:
        return None
    return min(margins)


def _load_outcomes(
    path: Path | None,
    *,
    id_col: str,
    probe_f1_col: str,
    gw_f1_col: str,
) -> dict[str, tuple[float, float]]:
    if path is None:
        return {}
    out: dict[str, tuple[float, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sample_id = str(row.get(id_col, "")).strip()
            if not sample_id:
                continue
            try:
                probe_f1 = float(row[probe_f1_col])
                gw_f1 = float(row[gw_f1_col])
            except (KeyError, TypeError, ValueError):
                continue
            out[sample_id] = (probe_f1, gw_f1)
    return out


def summarize(
    oracle_labels: Path,
    outcomes: Path | None,
    output: Path,
    *,
    id_col: str,
    probe_f1_col: str,
    gw_f1_col: str,
) -> None:
    rows = _read_jsonl(oracle_labels)
    outcomes_by_id = _load_outcomes(
        outcomes,
        id_col=id_col,
        probe_f1_col=probe_f1_col,
        gw_f1_col=gw_f1_col,
    )
    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for row in rows:
        sample_id = str(row.get("id", "")).strip()
        mp = _min_path(row)
        if not sample_id or mp is None:
            continue
        bucket = _bucket_name(mp)
        s = stats[bucket]
        s["n"] += 1
        s["min_path_sum"] += mp
        outcome = outcomes_by_id.get(sample_id)
        if outcome is None:
            s["missing_outcome"] += 1
            continue
        probe_f1, gw_f1 = outcome
        s["with_outcome"] += 1
        s["probe_f1_sum"] += probe_f1
        s["gw_f1_sum"] += gw_f1
        s["delta_f1_sum"] += probe_f1 - gw_f1

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "bucket",
        "n",
        "share",
        "mean_min_path",
        "with_outcome",
        "mean_probe_f1",
        "mean_global_weitzman_f1",
        "delta_f1_probe_minus_gw",
        "missing_outcome",
    ]
    total = sum(v["n"] for v in stats.values()) or 1.0
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for bucket, _, _ in DEFAULT_BUCKETS:
            s = stats.get(bucket, {})
            n = float(s.get("n", 0.0))
            with_outcome = float(s.get("with_outcome", 0.0))
            writer.writerow(
                {
                    "bucket": bucket,
                    "n": int(n),
                    "share": n / total,
                    "mean_min_path": (s.get("min_path_sum", 0.0) / n) if n else "",
                    "with_outcome": int(with_outcome),
                    "mean_probe_f1": (s.get("probe_f1_sum", 0.0) / with_outcome) if with_outcome else "",
                    "mean_global_weitzman_f1": (s.get("gw_f1_sum", 0.0) / with_outcome) if with_outcome else "",
                    "delta_f1_probe_minus_gw": (s.get("delta_f1_sum", 0.0) / with_outcome) if with_outcome else "",
                    "missing_outcome": int(s.get("missing_outcome", 0.0)),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-labels", required=True, type=Path)
    parser.add_argument("--outcomes", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--probe-f1-col", default="probe_f1")
    parser.add_argument("--gw-f1-col", default="global_weitzman_f1")
    args = parser.parse_args()
    summarize(
        args.oracle_labels,
        args.outcomes,
        args.output,
        id_col=args.id_col,
        probe_f1_col=args.probe_f1_col,
        gw_f1_col=args.gw_f1_col,
    )


if __name__ == "__main__":
    main()
