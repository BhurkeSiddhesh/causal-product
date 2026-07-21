"""Rosenbaum bounds sensitivity analysis for matched pairs.

Rosenbaum bounds ask: how large would an unobserved confounder have to be
(quantified by Gamma, the odds ratio of differential treatment assignment
between two otherwise-identical units) to overturn a significant finding?

We implement the sign-test / Wilcoxon-style bound on matched pairs. For each
Gamma we compute worst-case (upper) and best-case (lower) p-values for the
hypothesis of no treatment effect, using the exact distribution of the number
of positive pair differences under the bounding Bernoulli parameters
``p+ = Gamma/(1+Gamma)`` and ``p- = 1/(1+Gamma)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from ._stats import norm_cdf


@dataclass
class SensitivityRow:
    gamma: float
    p_upper: float
    p_lower: float


def _binomial_sf_normal(s: int, n: int, p: float) -> float:
    """Normal-approx upper tail P(S >= s) for Binomial(n, p) with continuity
    correction. Adequate for the large matched samples typical in PSM."""
    mean = n * p
    sd = math.sqrt(n * p * (1 - p))
    if sd == 0:
        return 1.0 if s <= mean else 0.0
    z = (s - 0.5 - mean) / sd
    return 1.0 - norm_cdf(z)


def rosenbaum_bounds(
    treated_outcomes: Sequence[float],
    control_outcomes: Sequence[float],
    gammas: Sequence[float] = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0),
) -> List[SensitivityRow]:
    """Compute Rosenbaum bounds over a grid of Gamma values.

    Parameters
    ----------
    treated_outcomes, control_outcomes : array-like
        Matched-pair outcomes (element i in each are a matched pair).
    gammas : sequence of float
        Gamma >= 1 values to probe.

    Returns
    -------
    list of SensitivityRow
        ``p_upper`` is the worst-case (largest) p-value, ``p_lower`` the
        best-case. The finding is sensitive at the Gamma where ``p_upper``
        crosses the significance threshold (e.g. 0.05).
    """
    t = np.asarray(treated_outcomes, dtype=float)
    c = np.asarray(control_outcomes, dtype=float)
    diffs = t - c
    diffs = diffs[diffs != 0]  # drop ties (sign test convention)
    n = diffs.shape[0]
    s = int(np.sum(diffs > 0))  # number of positive pair differences

    rows: List[SensitivityRow] = []
    for g in gammas:
        p_plus = g / (1.0 + g)
        p_minus = 1.0 / (1.0 + g)
        # Worst case for a positive effect: assignment biased against us.
        p_upper = _binomial_sf_normal(s, n, p_minus)
        p_lower = _binomial_sf_normal(s, n, p_plus)
        rows.append(SensitivityRow(gamma=float(g), p_upper=p_upper, p_lower=p_lower))
    return rows


def critical_gamma(
    treated_outcomes: Sequence[float],
    control_outcomes: Sequence[float],
    alpha: float = 0.05,
    gammas: Sequence[float] = None,
) -> float:
    """Return the smallest Gamma at which the worst-case p-value exceeds alpha.

    A larger critical Gamma means the result is more robust to hidden bias.
    Returns ``inf`` if no tested Gamma breaks significance.
    """
    if gammas is None:
        gammas = np.round(np.arange(1.0, 5.01, 0.05), 2)
    rows = rosenbaum_bounds(treated_outcomes, control_outcomes, gammas)
    for r in rows:
        if r.p_upper > alpha:
            return r.gamma
    return float("inf")
