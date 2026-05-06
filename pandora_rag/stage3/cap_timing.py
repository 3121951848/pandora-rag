"""
Timing statistics for E-wealth reaching the cap, used for post-shift detection delay and JSON reports.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def evalue_cap_timing(
    wealth_trace: List[float],
    *,
    cap: float,
    n_samples: int,
    shift_type: str,
    shift_fraction: float,
) -> Dict[str, Any]:
    """
    wealth_trace[k]: E-wealth after processing the first k samples in the current test order; k=0 is the initial value 1.

    sudden: the first ``cut=int(n*shift_fraction)`` samples are the normal segment, followed by the hard segment, matching ``build_shift_ordering``.
    gradual / periodic: use ``cut`` as the stream midpoint for reporting the first cap hit in the second half.
    """
    cap_tol = max(1e-6 * cap, 1e-9)

    def at_cap(w: float) -> bool:
        return w >= cap - cap_tol

    first_global: Optional[int] = None
    for i, w in enumerate(wealth_trace):
        if at_cap(w):
            first_global = int(i)
            break

    cut: Optional[int] = None
    first_after_shift: Optional[int] = None
    samples_after_shift: Optional[int] = None
    if shift_type != "none":
        cut = int(float(n_samples) * float(shift_fraction))
        # After the first second-half sample is processed, the wealth index is cut+1.
        for i in range(cut + 1, len(wealth_trace)):
            if at_cap(wealth_trace[i]):
                first_after_shift = int(i)
                samples_after_shift = int(i - cut)
                break

    return {
        "shift_stream_cut_processed": cut,
        "first_trace_index_reaching_cap": first_global,
        "samples_processed_at_first_cap": first_global,
        "post_shift_first_trace_index_reaching_cap": first_after_shift,
        "samples_after_shift_to_first_cap": samples_after_shift,
        "ever_reaches_cap": bool(first_global is not None),
    }
