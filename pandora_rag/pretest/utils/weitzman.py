"""
Weitzman / Pandora's-box stopping utilities.

1) F1-Global-Weitzman structural reference: estimate each step-k reservation r_k* from the training empirical gain distribution:
    c = E[max(G_k - r*, 0)] = (1/n) Σ max(g_i - r*, 0)
   where G_k = Q(s_k) - Q(s_{k-1}) is the information gain. Used only as a static / Global-Weitzman structural reference.

2) Single-trajectory DP oracle: when the realized per-step Q(s_k)=F1 values are known for the trajectory,
    V_K = Q(s_K)，V_k = max(Q(s_k), V_{k+1} - c_{k+1})，
   stop at the smallest k satisfying Q(s_k) >= V_{k+1} - c_{k+1}.
   Supports per-step costs c_k (fixed, token-normalized, or latency-normalized), aligned with the paper objective
   payoff Q(s_tau) - sum_{j=1}^tau c_j.
   step_targets[k] provides expected continuation value, margin, and binary labels for Stage 2.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

logger = logging.getLogger(__name__)


def _unit_step_cost(step: dict, base_cost_per_step: float, cost_metric: str) -> float:
    """Parse retrieval-generation cost c_k from a per-step trajectory record, consistent with cost_metric."""
    cost = step.get("cost") or {}
    if cost_metric == "token":
        tokens = int(cost.get("token_count", 0) or 0)
        return base_cost_per_step * (tokens / 1000.0 if tokens > 0 else 1.0)
    if cost_metric == "latency":
        ms = float(cost.get("latency_ms", 0) or 0)
        return base_cost_per_step * (ms / 1000.0 if ms > 0 else 1.0)
    if cost_metric == "fixed":
        return float(base_cost_per_step)
    raise ValueError(f"Unknown cost_metric: {cost_metric!r}; expected fixed|token|latency")


def q_and_c_values_for_trajectory(
    steps_raw: List[dict],
    base_cost_per_step: float,
    max_k: int,
    cost_metric: str = "fixed",
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Pad a trajectory to 1..max_k: missing-step Q carries forward the last observed F1, and missing-step cost uses base_cost_per_step.
    Return q_values[k] and c_values[k], where c_k is the cost of moving from k-1 to k.
    """
    q_partial: Dict[int, float] = {}
    c_partial: Dict[int, float] = {}
    for s in sorted(steps_raw, key=lambda x: int(x["step"])):
        k = int(s["step"])
        q_partial[k] = float(s["f1"])
        c_partial[k] = _unit_step_cost(s, base_cost_per_step, cost_metric)

    q_values: Dict[int, float] = {}
    c_values: Dict[int, float] = {}
    prev_q = 0.0
    for k in range(1, max_k + 1):
        if k in q_partial:
            prev_q = q_partial[k]
            c_values[k] = c_partial[k]
        else:
            c_values[k] = float(base_cost_per_step)
        q_values[k] = prev_q
    return q_values, c_values


def trajectory_cumulative_cost(
    traj: dict,
    upto_step: int,
    base_cost_per_step: float,
    max_k: int,
    cost_metric: str = "fixed",
) -> float:
    """Compute cumulative cost through upto_step inclusive from the trajectory cache."""
    steps_raw = traj.get("steps") or []
    if upto_step <= 0:
        return 0.0
    _, c_values = q_and_c_values_for_trajectory(
        steps_raw, base_cost_per_step, max_k, cost_metric
    )
    hi = min(int(upto_step), max_k)
    return float(sum(c_values[j] for j in range(1, hi + 1)))


def compute_reservation_value(
    gains: List[float],
    cost: float,
    bounds: tuple = (-1.0, 1.0),
) -> Optional[float]:
    """
    Given empirical information gains {g_1,...,g_n}, solve the Weitzman reservation r* such that:
        c = (1/n) Σ max(g_i - r*, 0)

    If all gains are <= cost, retrieval at this step is not worthwhile; return None, i.e. always stop.
    """
    gains_arr = np.array(gains, dtype=float)

    def equation(r):
        return np.mean(np.maximum(gains_arr - r, 0.0)) - cost

    # Check boundary conditions.
    val_at_lb = equation(bounds[0])
    val_at_ub = equation(bounds[1])

    if val_at_lb < 0:
        # Even at r=lb, expected gain does not cover cost; this step is not worth it, so r* is large and the policy always stops.
        return float(bounds[1])
    if val_at_ub > 0:
        # If expected gain remains at r=ub, widen the upper bound.
        bounds = (bounds[0], bounds[1] * 2)
        val_at_ub = equation(bounds[1])
        if val_at_ub > 0:
            return float(bounds[0])  # almost never stops

    try:
        r_star = brentq(equation, bounds[0], bounds[1], xtol=1e-6)
        return float(r_star)
    except ValueError as e:
        logger.warning("Reservation solve failed (%s), gain sample mean=%.3f", e, gains_arr.mean())
        return None


def compute_all_reservation_values(
    trajectories: List[dict],
    max_k: int,
    cost: float,
) -> Dict[int, float]:
    """
    Estimate each step-k information-gain distribution from training trajectories and solve all r_k* values.

    Return {step_k: r_k*}, with k starting at 1.
    """
    gains_by_step: Dict[int, List[float]] = {k: [] for k in range(1, max_k + 1)}

    for traj in trajectories:
        steps = traj["steps"]
        prev_f1 = 0.0
        for step_data in steps:
            k = step_data["step"]
            curr_f1 = step_data["f1"]
            gain = curr_f1 - prev_f1
            gains_by_step[k].append(gain)
            prev_f1 = curr_f1

    reservation_values: Dict[int, float] = {}
    for k in range(1, max_k + 1):
        gains = gains_by_step[k]
        if not gains:
            reservation_values[k] = 0.0
            continue
        r_star = compute_reservation_value(gains, cost)
        reservation_values[k] = r_star if r_star is not None else 0.0
        logger.info(
            "Step %d: n=%d, mean_gain=%.4f, r*=%.4f",
            k, len(gains), float(np.mean(gains)), reservation_values[k],
        )

    return reservation_values


def _proxy_scalar(step_data: dict, quality_key: str) -> float:
    """Read a deployable proxy-quality scalar from a per-step trajectory dictionary, defaulting to 0."""
    return float(step_data.get(quality_key, 0.0) or 0.0)


def compute_all_reservation_values_from_proxy(
    trajectories: List[dict],
    max_k: int,
    cost: float,
    quality_key: str = "self_consistency",
    *,
    brentq_bounds: Tuple[float, float] = (-1.0, 1.0),
) -> Dict[int, float]:
    """
    Deployable-GW: estimate r_k* on the training set from stepwise gains in a proxy quality such as self_consistency,
    using the same form as the F1 version of `compute_all_reservation_values`, replacing Q(s_k)=f1 with a deployable signal.

    Gain: G_k = proxy(s_k) - proxy(s_{k-1}); the previous proxy for step 1 is treated as 0.
    """
    gains_by_step: Dict[int, List[float]] = {k: [] for k in range(1, max_k + 1)}

    for traj in trajectories:
        steps = sorted(traj.get("steps") or [], key=lambda x: int(x["step"]))
        prev_proxy = 0.0
        for step_data in steps:
            k = int(step_data["step"])
            if k < 1 or k > max_k:
                continue
            curr = _proxy_scalar(step_data, quality_key)
            gain = curr - prev_proxy
            gains_by_step[k].append(gain)
            prev_proxy = curr

    reservation_values: Dict[int, float] = {}
    for k in range(1, max_k + 1):
        gains = gains_by_step[k]
        if not gains:
            reservation_values[k] = 0.0
            continue
        r_star = compute_reservation_value(gains, cost, bounds=brentq_bounds)
        reservation_values[k] = r_star if r_star is not None else 0.0
        logger.info(
            "Deployable-GW [%s] step %d: n=%d, mean_gain=%.4f, r*=%.4f",
            quality_key,
            k,
            len(gains),
            float(np.mean(gains)),
            reservation_values[k],
        )

    return reservation_values


def deployable_weitzman_stopping_simulation(
    trajectories: List[dict],
    reservation_values: Dict[int, float],
    max_k: int,
    quality_key: str = "self_consistency",
) -> List[dict]:
    """
    Deployable-GW stopping simulation: compare proxy quality with r_{k+1}* estimated on train to decide whether to stop;
    reported f1 / em are still the realized answer metrics at that step, for fair comparison with Probe; the stopping rule does not peek at ground truth.
    """
    results: List[dict] = []
    for traj in trajectories:
        steps = sorted(traj.get("steps") or [], key=lambda x: int(x["step"]))
        final_f1, final_em, steps_used = 0.0, False, 0

        for step_data in steps:
            k = int(step_data["step"])
            if k < 1 or k > max_k:
                continue
            curr_proxy = _proxy_scalar(step_data, quality_key)
            curr_f1 = float(step_data.get("f1", 0.0) or 0.0)
            curr_em = bool(step_data.get("em", False))
            steps_used = k

            next_r = reservation_values.get(k + 1, -999.0) if k < max_k else -999.0
            if curr_proxy >= next_r or k == max_k:
                final_f1, final_em = curr_f1, curr_em
                break

        results.append({"f1": final_f1, "em": final_em, "steps_used": steps_used})
    return results


def oracle_stopping_simulation(
    trajectories: List[dict],
    reservation_values: Dict[int, float],
    max_k: int,
) -> List[dict]:
    """
    Simulate the oracle stopping policy on test trajectories using realized F1 and realized r*.

    Stopping rule: after executing retrieval step k, stop if Q(s_k) >= r_{k+1}*.
    Force stop at the last step k=max_k.

    Return per-trajectory evaluation results: {f1, em, steps_used}.
    """
    results = []
    for traj in trajectories:
        steps = traj["steps"]
        final_f1, final_em, steps_used = 0.0, False, 0

        for step_data in steps:
            k = step_data["step"]
            curr_f1 = step_data["f1"]
            curr_em = step_data["em"]
            steps_used = k

            # Stop? Compare current quality with the next-step reservation.
            next_r = reservation_values.get(k + 1, -999.0) if k < max_k else -999.0
            if curr_f1 >= next_r or k == max_k:
                final_f1, final_em = curr_f1, curr_em
                break

        results.append({"f1": final_f1, "em": final_em, "steps_used": steps_used})
    return results


def compute_trajectory_oracle(
    trajectories: List[dict],
    base_cost_per_step: float,
    max_k: int,
    cost_metric: str = "fixed",
) -> List[dict]:
    """
    Use backward induction (DP) per trajectory to compute the instance-level oracle stop step and stepwise training labels.

    V_max_k = Q(s_max_k)；V_k = max(Q(s_k), V_{k+1} - c_{k+1})。
    Stop at the smallest k in {1,...,max_k-1} such that Q(s_k) >= V_{k+1} - c_{k+1}; otherwise stop at max_k.

    Return per trajectory:
        id, steps_used, f1, em, step_targets
    where step_targets[k] for k=1..max_k-1 is a dictionary containing:
        absolute_v_next, cost_next, expected_continue_val（=V_{k+1}-c_{k+1}）,
        margin (= expected_continue_val - Q_k; >0 means Continue),
        action_label (1=Continue, 0=Stop, for binary supervision).
    """
    if cost_metric not in ("fixed", "token", "latency"):
        raise ValueError("cost_metric must be fixed, token, or latency")

    oracle_results: List[dict] = []

    for traj in trajectories:
        steps_raw = traj.get("steps") or []
        if not steps_raw:
            oracle_results.append(
                {
                    "id": traj.get("id", ""),
                    "steps_used": 0,
                    "f1": 0.0,
                    "em": False,
                    "step_targets": {},
                }
            )
            continue

        steps = sorted(steps_raw, key=lambda x: int(x["step"]))
        q_values, c_values = q_and_c_values_for_trajectory(
            steps, base_cost_per_step, max_k, cost_metric
        )

        v_values: Dict[int, float] = {}
        v_values[max_k] = q_values[max_k]
        for k in range(max_k - 1, 0, -1):
            continue_val = v_values[k + 1] - c_values[k + 1]
            v_values[k] = max(q_values[k], continue_val)

        stop_step = max_k
        for k in range(1, max_k):
            continue_val = v_values[k + 1] - c_values[k + 1]
            if q_values[k] >= continue_val:
                stop_step = k
                break

        by_step = {int(s["step"]): s for s in steps}
        if stop_step in by_step:
            target_step_info = by_step[stop_step]
        else:
            target_step_info = max(
                (s for s in steps if int(s["step"]) <= stop_step),
                key=lambda s: int(s["step"]),
                default=steps[-1],
            )

        step_targets: Dict[int, dict] = {}
        for k in range(1, max_k):
            continue_val = v_values[k + 1] - c_values[k + 1]
            margin = continue_val - q_values[k]
            step_targets[k] = {
                "absolute_v_next": float(v_values[k + 1]),
                "cost_next": float(c_values[k + 1]),
                "expected_continue_val": float(continue_val),
                "margin": float(margin),
                "action_label": 1 if margin > 0 else 0,
            }

        oracle_results.append(
            {
                "id": traj.get("id", ""),
                "steps_used": int(stop_step),
                "f1": float(target_step_info["f1"]),
                "em": bool(target_step_info["em"]),
                "step_targets": step_targets,
            }
        )

    return oracle_results
