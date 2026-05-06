from __future__ import annotations

"""
Stopping-policy simulation: Probe / E-value gating / conformal gating / distribution shift.

Uses ``pretest.utils.weitzman.trajectory_cumulative_cost`` only for cost summaries.
All simulation functions return a unified ``List[Dict]`` row format plus an optional wealth trace.
"""

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

PostCapIntervention = Literal["none", "abstain", "raise_budget", "fixed_k"]

import numpy as np
from sklearn.pipeline import Pipeline

from pretest.utils.weitzman import trajectory_cumulative_cost

from stage3.evalue import (
    BettingStrategy,
    EWealthTracker,
    betting_multiplier_indicator,
    compute_betting_lambda,
    outcome_aware_multiplier,
)
from stage3.quality_model import predict_success_prob


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _sorted_steps(traj: Dict[str, Any]) -> List[Dict[str, Any]]:
    return sorted(traj.get("steps") or [], key=lambda s: int(s.get("step", 0)))


def _empty_outcome(cfg: Any, gamma: float) -> Dict[str, Any]:
    return {
        "f1": 0.0,
        "em": 0,
        "steps_used": 0,
        "avg_cost": 0.0,
        "error": int(0.0 < float(gamma)),
    }


def _finalize_row(
    traj: Dict[str, Any],
    chosen: Dict[str, Any],
    cfg: Any,
    gamma: float,
) -> Dict[str, Any]:
    used = int(chosen.get("step", 0))
    cum_cost = trajectory_cumulative_cost(
        traj,
        used,
        cfg.cost_per_step,
        cfg.max_k,
        cfg.oracle_cost_metric,
    )
    f1 = float(chosen.get("f1", 0.0))
    return {
        "f1": f1,
        "em": int(bool(chosen.get("em", False))),
        "steps_used": used,
        "avg_cost": float(cum_cost),
        "error": int(f1 < float(gamma)),
    }


# ---------------------------------------------------------------------------
# Probe-only baseline (no gating)
# ---------------------------------------------------------------------------

def probe_stop_shallow_and_phat(
    traj: Dict[str, Any],
    continue_probs: Dict[Tuple[str, int], float],
    shallow_by_step: Dict[Tuple[str, int], np.ndarray],
    quality_model: Pipeline,
    *,
    cfg: Any,
    probe_threshold: float,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Probe natural stopping step on dev/calib, used for threshold calibration."""
    sample_id = str(traj.get("id", ""))
    steps = _sorted_steps(traj)
    if not steps:
        z0 = np.zeros((1,), dtype=np.float32)
        return z0, 0.0, {}

    chosen = steps[-1]
    for step in steps:
        k = int(step.get("step", 0))
        if k >= cfg.max_k:
            chosen = step
            break
        p_cont = continue_probs.get((sample_id, k))
        if p_cont is None:
            continue
        if float(p_cont) >= float(probe_threshold):
            continue
        chosen = step
        break

    kf = int(chosen.get("step", 0))
    z = shallow_by_step.get((sample_id, kf))
    if z is None:
        return np.zeros((1,), dtype=np.float32), 0.0, chosen
    phat = float(predict_success_prob(quality_model, np.asarray(z).reshape(1, -1))[0])
    return np.asarray(z, dtype=np.float32), phat, chosen


# ---------------------------------------------------------------------------
# E-value gating - outcome-aware (recommended)
# ---------------------------------------------------------------------------

def _pick_outcome_aware_stop(
    traj: Dict[str, Any],
    sample_id: str,
    steps: List[Dict[str, Any]],
    continue_probs: Dict[Tuple[str, int], float],
    shallow_by_step: Dict[Tuple[str, int], np.ndarray],
    quality_model: Pipeline,
    *,
    cfg: Any,
    probe_threshold: float,
    quality_bar: float,
    tracker: EWealthTracker,
    force_min_step: int = 0,
    ignore_exceeded_cap: bool = False,
) -> Dict[str, Any]:
    """
    Choose a stopping step under the current E-wealth tracker state, consistent with the simulate_evalue_outcome_aware main loop.

    force_min_step:
        >0 forces continuation when the Probe wants to stop at k < force_min_step; used for post-cap retrieval-budget increases.
    ignore_exceeded_cap:
        If True, do not force continuation because of exceeded_cap; only for post-cap raise_budget interventions. Main experiments should keep this False.
    """
    chosen = steps[-1]
    stopped_early = False
    best_step: Optional[Dict[str, Any]] = None
    best_phat = -1.0
    fms = max(0, int(force_min_step))

    for step in steps:
        k = int(step.get("step", 0))
        if k >= cfg.max_k:
            chosen = step
            break

        p_cont = continue_probs.get((sample_id, k))
        if p_cont is None:
            continue
        if float(p_cont) >= float(probe_threshold):
            continue

        z = shallow_by_step.get((sample_id, k))
        if z is None:
            continue
        phat = float(predict_success_prob(quality_model, z.reshape(1, -1))[0])
        if phat > best_phat:
            best_phat = phat
            best_step = step

        cap_gate = tracker.exceeded_cap and not ignore_exceeded_cap
        should_gate = (phat < float(quality_bar)) or cap_gate
        if fms > 0 and k < fms:
            should_gate = True
        if should_gate:
            continue

        chosen = step
        stopped_early = True
        break

    if not stopped_early and best_step is not None:
        chosen = best_step

    return {"chosen": chosen, "stopped_early": stopped_early, "best_step": best_step}


def _pick_fixed_k_step(
    steps: List[Dict[str, Any]],
    *,
    k_fixed: int,
    max_k: int,
) -> Dict[str, Any]:
    """Post-cap conservative policy: stop at fixed k_fixed, bounded by max_k and available trajectory steps."""
    k_eff = max(1, min(int(k_fixed), int(max_k)))
    by_k = {int(s.get("step", 0)): s for s in steps}
    if k_eff in by_k:
        return by_k[k_eff]
    le = [s for s in steps if int(s.get("step", 0)) <= k_eff]
    if le:
        return max(le, key=lambda s: int(s.get("step", 0)))
    return steps[-1]


def simulate_evalue_outcome_aware(
    trajectories: Sequence[Dict[str, Any]],
    continue_probs: Dict[Tuple[str, int], float],
    shallow_by_step: Dict[Tuple[str, int], np.ndarray],
    quality_model: Pipeline,
    *,
    cfg: Any,
    probe_threshold: float,
    gamma: float,
    alpha: float,
    quality_bar: float,
    betting_strategy: BettingStrategy = "predictive",
    betting_lambda: float = 0.5,
    post_cap_intervention: PostCapIntervention = "none",
    intervention_min_steps: int = 0,
    intervention_fixed_k: int = 0,
) -> Tuple[List[Dict[str, Any]], List[float]]:
    """
    Outcome-aware E-value gating:

    1. When the Probe proposes stopping, compute p_hat.
    2. If p_hat < quality_bar, force continuation because predicted quality is below the bar.
    3. If stopping is allowed, observe realized F1 and update wealth with outcome_aware_multiplier.
    4. When wealth approaches 1/alpha, become more conservative before the next stop; higher wealth indicates more accumulated errors.

    Wealth is updated after each sample, whether or not it stops early.

    post_cap_intervention: post-detection intervention triggered before a sample when wealth >= 1/alpha.
    - none: same as the main experiment
    - abstain: abstain on this sample, do not observe its outcome, and do not update E-wealth; operationally this means no answer is emitted.
    - raise_budget: force at least intervention_min_steps retrieval steps before allowing Probe to stop; callers default to cfg.max_k.
    - fixed_k: ignore Probe early stopping and use the answer at fixed step intervention_fixed_k; callers default to cfg.max_k.
    """
    tracker = EWealthTracker(alpha=float(alpha))
    rows: List[Dict[str, Any]] = []
    cap_tol = max(1e-6 * tracker.cap, 1e-9)
    min_k = int(intervention_min_steps) if int(intervention_min_steps) > 0 else int(cfg.max_k)
    fix_k = int(intervention_fixed_k) if int(intervention_fixed_k) > 0 else int(cfg.max_k)

    for traj in trajectories:
        sample_id = str(traj.get("id", ""))
        steps = _sorted_steps(traj)
        if not steps:
            rows.append(_empty_outcome(cfg, gamma))
            tracker.trace.append(tracker.wealth)
            continue

        w_prev = float(tracker.wealth)
        at_cap = w_prev >= tracker.cap - cap_tol
        use_intervention = post_cap_intervention != "none" and at_cap

        if use_intervention and post_cap_intervention == "abstain":
            row = _empty_outcome(cfg, gamma)
            row["abstain"] = True
            row["post_cap_intervention"] = "abstain"
            rows.append(row)
            tracker.trace.append(tracker.wealth)
            continue

        if use_intervention and post_cap_intervention == "fixed_k":
            chosen = _pick_fixed_k_step(steps, k_fixed=fix_k, max_k=int(cfg.max_k))
        elif use_intervention and post_cap_intervention == "raise_budget":
            pick = _pick_outcome_aware_stop(
                traj,
                sample_id,
                steps,
                continue_probs,
                shallow_by_step,
                quality_model,
                cfg=cfg,
                probe_threshold=probe_threshold,
                quality_bar=quality_bar,
                tracker=tracker,
                force_min_step=min(min_k, int(cfg.max_k)),
                ignore_exceeded_cap=True,
            )
            chosen = pick["chosen"]
        else:
            pick = _pick_outcome_aware_stop(
                traj,
                sample_id,
                steps,
                continue_probs,
                shallow_by_step,
                quality_model,
                cfg=cfg,
                probe_threshold=probe_threshold,
                quality_bar=quality_bar,
                tracker=tracker,
                force_min_step=0,
            )
            chosen = pick["chosen"]

        f1 = float(chosen.get("f1", 0.0))
        error = int(f1 < float(gamma))

        z_final = shallow_by_step.get((sample_id, int(chosen.get("step", 0))))
        if z_final is not None:
            phat_final = float(predict_success_prob(quality_model, z_final.reshape(1, -1))[0])
        else:
            phat_final = 0.5

        lam = compute_betting_lambda(
            betting_strategy,
            p_hat=phat_final,
            fixed_lambda=betting_lambda,
        )
        tracker.apply_outcome(error, lam)

        row = _finalize_row(traj, chosen, cfg, gamma)
        if use_intervention and post_cap_intervention in ("raise_budget", "fixed_k"):
            row["post_cap_intervention"] = str(post_cap_intervention)
        rows.append(row)

    return rows, tracker.trace


# ---------------------------------------------------------------------------
# E-value gating - original indicator baseline
# ---------------------------------------------------------------------------

def simulate_evalue_gated_stops(
    trajectories: Sequence[Dict[str, Any]],
    continue_probs: Dict[Tuple[str, int], float],
    shallow_by_step: Dict[Tuple[str, int], np.ndarray],
    quality_model: Pipeline,
    *,
    cfg: Any,
    probe_threshold: float,
    gamma: float,
    alpha: float,
    quality_bar: float,
) -> Tuple[List[Dict[str, Any]], List[float]]:
    """
    Original indicator betting, kept as a comparison:
    When Probe requests stopping, force continuation if E-wealth * multiplier would cross 1/alpha.
    """
    tracker = EWealthTracker(alpha=float(alpha))
    rows: List[Dict[str, Any]] = []

    for traj in trajectories:
        sample_id = str(traj.get("id", ""))
        steps = _sorted_steps(traj)
        if not steps:
            rows.append(_empty_outcome(cfg, gamma))
            tracker.trace.append(tracker.wealth)
            continue

        chosen = steps[-1]
        stopped_early = False

        for step in steps:
            k = int(step.get("step", 0))
            if k >= cfg.max_k:
                chosen = step
                break

            p_cont = continue_probs.get((sample_id, k))
            if p_cont is None:
                continue

            if float(p_cont) >= float(probe_threshold):
                continue

            z = shallow_by_step.get((sample_id, k))
            if z is None:
                continue
            phat = float(predict_success_prob(quality_model, z.reshape(1, -1))[0])
            mult_raw = betting_multiplier_indicator(
                phat, alpha=float(alpha), quality_bar=float(quality_bar)
            )
            next_w = tracker.wealth * mult_raw
            if next_w <= tracker.cap + 1e-12:
                tracker.apply(mult_raw)
                chosen = step
                stopped_early = True
                break

        if not stopped_early:
            z = shallow_by_step.get((sample_id, int(chosen.get("step", 0))))
            if z is not None:
                phat = float(predict_success_prob(quality_model, z.reshape(1, -1))[0])
            else:
                phat = 0.0
            mult_raw = betting_multiplier_indicator(
                phat, alpha=float(alpha), quality_bar=float(quality_bar)
            )
            m = tracker.try_apply_multiplier(mult_raw)
            tracker.apply(m)

        rows.append(_finalize_row(traj, chosen, cfg, gamma))

    return rows, tracker.trace


# ---------------------------------------------------------------------------
# Conformal (split) gating
# ---------------------------------------------------------------------------

def simulate_conformal_phat_gate(
    trajectories: Sequence[Dict[str, Any]],
    continue_probs: Dict[Tuple[str, int], float],
    shallow_by_step: Dict[Tuple[str, int], np.ndarray],
    quality_model: Pipeline,
    *,
    cfg: Any,
    probe_threshold: float,
    gamma: float,
    min_phat: float,
) -> List[Dict[str, Any]]:
    """
    Split-style gating: when Probe wants to stop, additionally require p_hat(F1>=gamma) >= min_phat.
    min_phat is calibrated on Calib at the (1-alpha) quantile. There is no cross-sample wealth.
    """
    rows: List[Dict[str, Any]] = []
    mp = float(min_phat)

    for traj in trajectories:
        sample_id = str(traj.get("id", ""))
        steps = _sorted_steps(traj)
        if not steps:
            rows.append(_empty_outcome(cfg, gamma))
            continue

        chosen = steps[-1]
        for step in steps:
            k = int(step.get("step", 0))
            if k >= cfg.max_k:
                chosen = step
                break
            p_cont = continue_probs.get((sample_id, k))
            if p_cont is None:
                continue
            if float(p_cont) >= float(probe_threshold):
                continue
            z = shallow_by_step.get((sample_id, k))
            if z is None:
                continue
            phat = float(predict_success_prob(quality_model, z.reshape(1, -1))[0])
            if phat >= mp - 1e-12:
                chosen = step
                break

        rows.append(_finalize_row(traj, chosen, cfg, gamma))

    return rows


def conformal_min_phat_threshold(phat_stop: np.ndarray, alpha: float) -> float:
    """Conservative lower quantile of p_hat at probe stopping points on Calib."""
    p = np.sort(np.asarray(phat_stop, dtype=np.float64).reshape(-1))
    n = int(p.size)
    if n == 0:
        return 0.5
    idx = int(math.ceil((1.0 - float(alpha)) * (n + 1))) - 1
    idx = min(max(idx, 0), n - 1)
    return float(p[idx])


# ---------------------------------------------------------------------------
# Distribution-shift sequence construction
# ---------------------------------------------------------------------------

def build_shift_ordering(
    trajectories: List[Dict[str, Any]],
    *,
    shift_type: Literal["none", "sudden", "gradual", "periodic"],
    shift_fraction: float = 0.5,
    shift_sort_key: str = "f1",
    rng_seed: int = 42,
) -> List[int]:
    """
    Construct a sample ordering for shifted test streams.

    - none:    random ordering (baseline)
    - sudden:  first fraction is randomly ordered as the normal segment; the remaining segment contains the hardest samples
    - gradual: sort by shift_sort_key ascending, easy to hard, to simulate gradual degradation
    - periodic: alternate easy/hard batches with period 10
    """
    n = len(trajectories)
    rng = np.random.RandomState(rng_seed)

    if shift_type == "none":
        return list(rng.permutation(n))

    max_f1_per_traj = []
    for i, traj in enumerate(trajectories):
        steps = traj.get("steps") or []
        if not steps:
            max_f1_per_traj.append(0.0)
            continue
        max_f1 = max(float(s.get(shift_sort_key, 0.0) or 0.0) for s in steps)
        max_f1_per_traj.append(max_f1)

    sorted_by_difficulty = np.argsort(max_f1_per_traj)
    easy_half = sorted_by_difficulty[n // 2:]
    hard_half = sorted_by_difficulty[: n // 2]

    if shift_type == "sudden":
        cut = int(n * float(shift_fraction))
        normal_part = list(rng.permutation(n)[:cut])
        shift_part = list(hard_half[: n - cut])
        if len(shift_part) < n - cut:
            shift_part = list(rng.choice(hard_half, size=n - cut, replace=True))
        rng.shuffle(shift_part)
        return normal_part + shift_part

    if shift_type == "gradual":
        return list(reversed(sorted_by_difficulty))

    if shift_type == "periodic":
        period = 10
        order: List[int] = []
        easy_list = list(rng.permutation(easy_half))
        hard_list = list(rng.permutation(hard_half))
        ei, hi = 0, 0
        for batch_idx in range(0, n, period):
            if batch_idx // period % 2 == 0:
                for _ in range(period):
                    if ei < len(easy_list):
                        order.append(int(easy_list[ei]))
                        ei += 1
            else:
                for _ in range(period):
                    if hi < len(hard_list):
                        order.append(int(hard_list[hi]))
                        hi += 1
        while len(order) < n:
            remaining = [i for i in range(n) if i not in set(order)]
            order.extend(remaining)
        return order[:n]

    return list(rng.permutation(n))


# ---------------------------------------------------------------------------
# Error labels and summaries
# ---------------------------------------------------------------------------

def attach_error_labels(rows: Sequence[Dict[str, Any]], gamma: float) -> List[Dict[str, Any]]:
    """Add error = 1[f1 < gamma] for rows that only contain f1."""
    g = float(gamma)
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["error"] = int(float(d.get("f1", 0.0)) < g)
        out.append(d)
    return out


def summarize(rows: Sequence[Dict[str, Any]], strategy: str) -> Dict[str, Any]:
    answered = [r for r in rows if not r.get("abstain")]
    abstain_n = int(len(rows) - len(answered))
    f1s = [float(r.get("f1", 0.0)) for r in answered]
    ems = [int(r.get("em", 0)) for r in answered]
    steps = [int(r.get("steps_used", 0)) for r in answered]
    costs = [float(r.get("avg_cost", 0.0)) for r in answered]
    errs = [int(r.get("error", 0)) for r in answered]
    n = int(len(rows))
    return {
        "strategy": strategy,
        "avg_steps": float(np.mean(steps) if steps else 0.0),
        "avg_cost": float(np.mean(costs) if costs else 0.0),
        "avg_f1": float(np.mean(f1s) if f1s else 0.0),
        "avg_em": float(np.mean(ems) if ems else 0.0),
        "error_rate": float(np.mean(errs) if errs else 0.0),
        "n": n,
        "abstain_count": abstain_n,
        "coverage": float(len(answered) / float(n)) if n > 0 else 0.0,
    }
