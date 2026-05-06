from __future__ import annotations

"""
Train a lightweight quality predictor (logistic regression) on Calib to estimate P(F1>=gamma | shallow features).

Supports two feature sets:
  1. Shallow features only (original).
  2. Shallow features plus Probe p_continue (enhanced, zero extra-cost dimension).

Includes calibration diagnostics (Brier score / ECE).
"""

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Data construction
# ---------------------------------------------------------------------------

def build_step_quality_dataset(
    trajectories: List[Dict[str, Any]],
    shallow_by_step: Dict[Tuple[str, int], np.ndarray],
    *,
    gamma: float,
    max_k: int,
    probe_probs: Optional[Dict[Tuple[str, int], float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    One row per step: features are shallow vectors, optionally concatenated with probe p_continue; label is 1[step F1 >= gamma].

    If probe_probs is not None, append one p_continue dimension to the shallow vector; this can improve the quality model.
    """
    xs: List[np.ndarray] = []
    ys: List[float] = []
    for traj in trajectories:
        sid = str(traj.get("id", ""))
        if not sid:
            continue
        steps = sorted(traj.get("steps") or [], key=lambda s: int(s.get("step", 0)))
        for step in steps:
            k = int(step.get("step", 0))
            if k <= 0 or k > max_k:
                continue
            vec = shallow_by_step.get((sid, k))
            if vec is None:
                continue
            base = np.asarray(vec, dtype=np.float32).reshape(-1)
            if probe_probs is not None:
                p_cont = float(probe_probs.get((sid, k), 0.5))
                base = np.append(base, np.float32(p_cont))
            f1 = float(step.get("f1", 0.0) or 0.0)
            xs.append(base)
            ys.append(1.0 if f1 >= float(gamma) else 0.0)
    if not xs:
        raise RuntimeError("Quality model: no valid (shallow features, label) samples on Calib.")
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.float32)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_quality_logreg(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_iter: int,
    random_state: int,
) -> Pipeline:
    """Standardization plus L2 logistic regression with balanced class weights."""
    clf = LogisticRegression(
        max_iter=int(max_iter),
        random_state=int(random_state),
        class_weight="balanced",
        solver="lbfgs",
    )
    pipe: Pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )
    pipe.fit(x, y)
    return pipe


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_success_prob(model: Pipeline, x: np.ndarray) -> np.ndarray:
    """Return positive-class probability P(F1>=gamma)."""
    proba = model.predict_proba(x.astype(np.float64, copy=False))
    if proba.shape[1] < 2:
        return proba[:, 0]
    return proba[:, 1]


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------

def tune_quality_bar_error_based(
    p_hat_stop: np.ndarray,
    error_stop: np.ndarray,
    *,
    target_error: float,
) -> float:
    """
    On Calib, use only (p_hat, error) at the probe natural stopping step.
    Grid-search quality_bar over [0,1] so that the subset with p_hat >= bar
    has empirical error rate <= target_error, then choose the largest feasible bar.
    """
    ph = np.asarray(p_hat_stop, dtype=np.float64).reshape(-1)
    er = np.asarray(error_stop, dtype=np.float64).reshape(-1)
    if ph.size != er.size or ph.size == 0:
        return 0.0
    grid = np.linspace(0.0, 1.0, 101)
    best = 0.0
    for bar in grid:
        mask = ph >= bar - 1e-12
        if not np.any(mask):
            continue
        rate = float(np.mean(er[mask]))
        if rate <= float(target_error) + 1e-9:
            best = float(bar)
    return best


def tune_quality_bar_on_calib(
    p_hat_stop: np.ndarray,
    error_stop: np.ndarray,
    *,
    target_error: float,
    calib_method: Literal["quantile", "error_rate"] = "quantile",
) -> float:
    """
    Calibrate quality_bar on Calib.

    - quantile (default, recommended): bar is the alpha quantile of p_hat, blocking the lowest-quality alpha fraction of stops.
    - error_rate (comparison): maximize bar subject to subset empirical error rate <= alpha.
    """
    ph = np.asarray(p_hat_stop, dtype=np.float64).reshape(-1)
    er = np.asarray(error_stop, dtype=np.float64).reshape(-1)
    if ph.size == 0:
        return 0.0

    method = str(calib_method).strip().lower()
    if method == "quantile":
        q = float(np.clip(float(target_error), 0.0, 1.0))
        return float(np.quantile(ph, q))
    if method == "error_rate":
        return tune_quality_bar_error_based(ph, er, target_error=target_error)
    raise ValueError(f"Unknown calib_method: {calib_method}")


# ---------------------------------------------------------------------------
# Calibration diagnostics
# ---------------------------------------------------------------------------

def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score: lower is better; perfect calibration is 0."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    return float(np.mean((yp - yt) ** 2))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """ECE (expected calibration error): weighted average |accuracy - confidence| over bins."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (yp >= lo) & (yp < hi + 1e-12)
        if not np.any(mask):
            continue
        acc = float(np.mean(yt[mask]))
        conf = float(np.mean(yp[mask]))
        ece += float(np.sum(mask)) / float(len(yt)) * abs(acc - conf)
    return ece


def evaluate_quality_model(
    model: Pipeline,
    x: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """Return a dictionary with Brier score and ECE."""
    probs = predict_success_prob(model, x)
    return {
        "brier_score": brier_score(y, probs),
        "ece": expected_calibration_error(y, probs),
        "n_samples": int(len(y)),
        "positive_rate": float(np.mean(y)),
    }
