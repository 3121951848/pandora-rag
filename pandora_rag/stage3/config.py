from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Tuple


@dataclass
class Stage3Config:
    """Stage 3 run config (paths and hyperparameters); fields aligned with Stage 2 are delegated to ``Stage2Config``."""

    root_dir: Path = Path(".")
    max_k: int = 5
    cost_per_step: float = 0.05
    oracle_cost_metric: str = "fixed"
    hidden_state_key: str = "last_token"
    artifact_suffix: str = ""

    # Treat F1 below this threshold as an erroneous stop, matching gamma in the README / plan.
    gamma: float = 0.5
    # Multiple-gamma sweep; gamma is ignored when run_stage3 --gammas overrides this field.
    gammas: Tuple[float, ...] = (0.5,)
    # Target nominal level; the E-wealth cap is 1/alpha.
    alphas: Tuple[float, ...] = (0.1, 0.2)

    # ---- Betting strategy ----
    betting_strategy: Literal["fixed", "predictive"] = "predictive"
    betting_lambda: float = 0.5
    # outcome_aware=True uses the outcome-aware E-process (recommended).
    # outcome_aware=False keeps the original indicator betting as a comparison baseline.
    outcome_aware: bool = True

    # ---- Quality Model ----
    # Whether to add Probe p_continue to quality-model features.
    quality_use_probe_prob: bool = True
    # quality_bar calibration method: quantile (recommended) or error_rate (original comparison).
    calib_method: Literal["quantile", "error_rate"] = "quantile"
    quality_max_iter: int = 300
    quality_random_state: int = 42

    # ---- Distribution-shift experiments ----
    shift_type: Literal["none", "sudden", "gradual", "periodic"] = "none"
    # Shift start as a fraction of total samples; sudden switches here, gradual increases difficulty from here.
    shift_fraction: float = 0.5
    # Shift sorting key: ascending order is interpreted as hard-to-easy or reversed.
    shift_sort_key: str = "f1"

    # ---- Cross-sample order for the test-set E-process. ----
    shuffle_test_seed: int = 42

    # ---- Output ----
    results_dir: Path = Path("results")

    # ---- Post-detection interventions (P2): switch strategy for the current sample when wealth >= 1/alpha; the main E-value remains a monitor. ----
    # An empty tuple disables extra simulations; defaults run three modes for paper/appendix comparisons.
    post_cap_interventions: Tuple[str, ...] = ("abstain", "raise_budget", "fixed_k")
    # raise_budget: require at least this step before stopping; 0 uses max_k.
    intervention_min_steps: int = 0
    # fixed_k: conservative fixed stop step; 0 uses max_k.
    intervention_fixed_k: int = 0

    @property
    def artifacts_probe_dir(self) -> Path:
        return self.root_dir / "artifacts" / "probe"
