from __future__ import annotations

"""
E-wealth updates and betting multiplier implementations.

Supports two betting strategies:
  1. **Indicator** (original): multiply by 1/(1-alpha) when p_hat >= bar, otherwise by 1; nondecreasing and outcome-free.
  2. **Outcome-aware** (recommended): update after observing the realized error indicator e_n, forming a valid supermartingale:
     M_n = 1 - λ_n + λ_n * e_n / α
     where lambda_n is the betting fraction. Larger lambda is more aggressive.

Contains no PyTorch or trajectory IO; Stage 2 changes should not require edits here.
"""

import math
from dataclasses import dataclass, field
from typing import List, Literal, Sequence


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------

def wealth_cap(alpha: float) -> float:
    """Ville-style boundary: track whether E_n exceeds 1/alpha."""
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be in (0,1), got {alpha}")
    return 1.0 / a


# ---------------------------------------------------------------------------
# Indicator betting (original; kept as a comparison baseline)
# ---------------------------------------------------------------------------

def betting_multiplier_indicator(
    quality_prob: float,
    *,
    alpha: float,
    quality_bar: float,
) -> float:
    """
    Original indicator strategy: multiply by 1/(1-alpha) when p_hat >= bar; otherwise make no bet (multiply by 1).
    Does not observe outcomes and wealth is nondecreasing. Kept as a comparison baseline.
    """
    if quality_prob >= float(quality_bar):
        return 1.0 / (1.0 - float(alpha))
    return 1.0


# ---------------------------------------------------------------------------
# Outcome-aware betting (recommended)
# ---------------------------------------------------------------------------

BettingStrategy = Literal["fixed", "predictive"]


def compute_betting_lambda(
    strategy: BettingStrategy,
    *,
    p_hat: float = 0.5,
    fixed_lambda: float = 0.5,
    eps: float = 0.01,
) -> float:
    """
    Compute betting fraction lambda_n in (0, 1).

    - fixed:       lambda = fixed_lambda (constant)
    - predictive:  lambda = clip(1 - p_hat, eps, 1-eps); lower predicted quality yields a larger bet
    """
    if strategy == "fixed":
        return max(eps, min(1.0 - eps, float(fixed_lambda)))
    if strategy == "predictive":
        return max(eps, min(1.0 - eps, 1.0 - float(p_hat)))
    raise ValueError(f"Unknown betting strategy: {strategy}")


def outcome_aware_multiplier(
    lambda_n: float,
    error: int,
    alpha: float,
) -> float:
    """
    Outcome-aware betting multiplier:

        M_n = 1 - λ_n + λ_n * e_n / α

    Properties:
    - If e_n=0 (correct stop), M = 1 - lambda < 1, so wealth decreases.
    - If e_n=1 (erroneous stop), M = 1 - lambda + lambda/alpha > 1, so wealth increases.
    - E_H0[M] = 1 when the true error rate equals alpha, giving a martingale.
    - E_H0[M] < 1 when the true error rate is below alpha, giving a supermartingale.
    """
    lam = float(lambda_n)
    e = int(error)
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be in (0,1), got {a}")
    if not (0.0 < lam < 1.0):
        raise ValueError(f"lambda must be in (0,1), got {lam}")
    return 1.0 - lam + lam * float(e) / a


# ---------------------------------------------------------------------------
# E-Wealth Tracker
# ---------------------------------------------------------------------------

@dataclass
class EWealthTracker:
    """Cross-sample cumulative E-wealth product process."""

    alpha: float
    wealth: float = 1.0
    trace: List[float] = field(default_factory=list)

    def __post_init__(self):
        if not self.trace:
            self.trace = [self.wealth]

    @property
    def cap(self) -> float:
        return wealth_cap(self.alpha)

    @property
    def exceeded_cap(self) -> bool:
        return self.wealth >= self.cap - 1e-12

    def try_apply_multiplier(self, mult: float) -> float:
        """
        If wealth * mult exceeds 1/alpha, return a clipped multiplier; otherwise return the original multiplier.
        """
        m = float(mult)
        if m <= 0.0 or math.isnan(m) or math.isinf(m):
            raise ValueError(f"Invalid betting multiplier: {m}")
        next_w = self.wealth * m
        cap = self.cap
        if next_w <= cap + 1e-12:
            return m
        return cap / self.wealth * (1.0 - 1e-9)

    def apply(self, mult: float) -> None:
        """Apply a multiplier and append to the trace."""
        m = self.try_apply_multiplier(mult)
        self.wealth *= m
        self.trace.append(self.wealth)

    def apply_outcome(
        self,
        error: int,
        lambda_n: float,
    ) -> float:
        """
        Outcome-aware update: after observing e_n, compute and apply M_n. Return the multiplier actually used.
        """
        mult = outcome_aware_multiplier(lambda_n, error, self.alpha)
        self.apply(mult)
        return mult

    def would_exceed_cap_with_indicator(self, quality_bar: float, p_hat: float) -> bool:
        """Whether the original indicator strategy would exceed the cap, for backward-compatible gating checks."""
        mult = betting_multiplier_indicator(p_hat, alpha=self.alpha, quality_bar=quality_bar)
        return self.wealth * mult > self.cap + 1e-12


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def cumulative_error_rate_curve(errors: Sequence[int]) -> List[float]:
    """errors[i] in {0,1} indicates whether sample i is erroneous; return prefix-average error rates."""
    out: List[float] = []
    s = 0
    for i, e in enumerate(errors, start=1):
        s += int(e)
        out.append(float(s) / float(i))
    return out
