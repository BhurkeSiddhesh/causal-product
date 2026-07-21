"""Small statistical helpers with no hard scipy dependency."""

from __future__ import annotations

import math

import numpy as np


def norm_cdf(x: float) -> float:
    """Standard normal CDF via the error function (no scipy needed)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_sf(x: float) -> float:
    """Standard normal survival function 1 - CDF."""
    return 1.0 - norm_cdf(x)


def standardized_mean_diff(treated: np.ndarray, control: np.ndarray) -> float:
    """Standardized mean difference (SMD) for a single covariate.

    SMD = (mean_treated - mean_control) / sqrt((var_treated + var_control) / 2)

    The pooled-SD denominator is the standard convention (Austin, 2011).
    Returns 0.0 when both groups are constant.
    """
    treated = np.asarray(treated, dtype=float)
    control = np.asarray(control, dtype=float)
    if treated.size == 0 or control.size == 0:
        return float("nan")
    mt, mc = treated.mean(), control.mean()
    vt, vc = treated.var(ddof=1), control.var(ddof=1)
    pooled = math.sqrt((vt + vc) / 2.0)
    if pooled == 0:
        return 0.0
    return float((mt - mc) / pooled)
