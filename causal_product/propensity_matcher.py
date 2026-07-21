"""Propensity score matching estimator.

Fits e(X) = P(T=1 | X) with logistic regression, performs greedy 1:1
nearest-neighbour matching on the propensity score with a caliper, estimates
the ATE (average treatment effect on the treated, ATT, for the matched sample)
and provides bootstrap confidence intervals plus covariate-balance diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ._logit import make_logit
from ._stats import standardized_mean_diff


@dataclass
class MatchResult:
    """Container for the outcome of a matching + estimation run."""

    ate: float
    naive_diff: float
    ci_low: float
    ci_high: float
    n_treated: int
    n_matched: int
    caliper: float
    matched_treated_idx: np.ndarray = field(repr=False)
    matched_control_idx: np.ndarray = field(repr=False)

    def as_dict(self) -> Dict[str, float]:
        return {
            "ate": self.ate,
            "naive_diff": self.naive_diff,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_treated": self.n_treated,
            "n_matched": self.n_matched,
            "caliper": self.caliper,
        }


class PropensityMatcher:
    """Greedy 1:1 nearest-neighbour propensity score matcher.

    Parameters
    ----------
    caliper : float, optional
        Maximum allowed distance on the propensity score for a match. If
        ``None`` it defaults to ``0.2 * std(logit(e(X)))`` which is the widely
        used Austin (2011) rule of thumb.
    n_bootstrap : int
        Number of bootstrap resamples for the ATE confidence interval.
    random_state : int
        Seed for reproducible bootstrap resampling.
    """

    def __init__(
        self,
        caliper: Optional[float] = None,
        n_bootstrap: int = 500,
        random_state: int = 0,
        C: float = 1.0,
    ):
        self.caliper = caliper
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self.C = C

        self.model_ = None
        self.propensity_ = None
        self.covariates_: List[str] = []
        self.treatment_col_: Optional[str] = None
        self.outcome_col_: Optional[str] = None
        self.result_: Optional[MatchResult] = None
        self._df: Optional[pd.DataFrame] = None
        self._used_caliper: Optional[float] = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def fit(
        self,
        df: pd.DataFrame,
        treatment: str,
        outcome: str,
        covariates: Sequence[str],
    ) -> "PropensityMatcher":
        """Fit the propensity model, match, and estimate the ATE."""
        self._df = df.reset_index(drop=True).copy()
        self.treatment_col_ = treatment
        self.outcome_col_ = outcome
        self.covariates_ = list(covariates)

        X = self._df[self.covariates_].to_numpy(dtype=float)
        T = self._df[treatment].to_numpy(dtype=float)

        self.model_ = make_logit(C=self.C).fit(X, T)
        self.propensity_ = self.model_.predict_proba(X)[:, 1]
        # Guard against exactly 0/1 propensities for the logit transform.
        eps = 1e-6
        ps = np.clip(self.propensity_, eps, 1 - eps)

        # Determine caliper on the logit scale (standard practice), applied to
        # the raw propensity distance via the same threshold.
        logit_ps = np.log(ps / (1 - ps))
        if self.caliper is None:
            self._used_caliper = 0.2 * float(np.std(logit_ps))
        else:
            self._used_caliper = float(self.caliper)

        matched_t, matched_c = self._greedy_match(logit_ps, T)

        y = self._df[outcome].to_numpy(dtype=float)
        naive = float(y[T == 1].mean() - y[T == 0].mean())

        if len(matched_t) == 0:
            ate = float("nan")
        else:
            ate = float(np.mean(y[matched_t] - y[matched_c]))

        ci_low, ci_high = self._bootstrap_ci(matched_t, matched_c, y)

        self.result_ = MatchResult(
            ate=ate,
            naive_diff=naive,
            ci_low=ci_low,
            ci_high=ci_high,
            n_treated=int((T == 1).sum()),
            n_matched=len(matched_t),
            caliper=self._used_caliper,
            matched_treated_idx=np.asarray(matched_t),
            matched_control_idx=np.asarray(matched_c),
        )
        return self

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------
    def _greedy_match(self, logit_ps: np.ndarray, T: np.ndarray):
        """Greedy 1:1 nearest-neighbour matching without replacement.

        For each treated unit (processed in order of propensity score) find the
        closest not-yet-used control within the caliper.
        """
        treated_idx = np.where(T == 1)[0]
        control_idx = np.where(T == 0)[0]

        # Sort treated units so the highest-propensity (hardest to match) go
        # first -- a common heuristic that improves overall balance.
        order = np.argsort(-logit_ps[treated_idx])
        treated_idx = treated_idx[order]

        control_ps = logit_ps[control_idx]
        # Sort controls by propensity for fast nearest search.
        c_sort = np.argsort(control_ps)
        control_idx_sorted = control_idx[c_sort]
        control_ps_sorted = control_ps[c_sort]
        used = np.zeros(control_idx_sorted.shape[0], dtype=bool)

        matched_t: List[int] = []
        matched_c: List[int] = []

        for ti in treated_idx:
            target = logit_ps[ti]
            pos = np.searchsorted(control_ps_sorted, target)
            best_j = -1
            best_dist = np.inf
            # Expand outward from the insertion point to find nearest unused.
            lo = pos - 1
            hi = pos
            n = control_ps_sorted.shape[0]
            # Look at a local window that grows until we pass the caliper on
            # both sides or run out of candidates.
            while lo >= 0 or hi < n:
                progressed = False
                if hi < n:
                    d = abs(control_ps_sorted[hi] - target)
                    if d < best_dist and not used[hi]:
                        best_dist = d
                        best_j = hi
                    if d <= best_dist or best_j == -1:
                        progressed = True
                    hi += 1
                if lo >= 0:
                    d = abs(control_ps_sorted[lo] - target)
                    if d < best_dist and not used[lo]:
                        best_dist = d
                        best_j = lo
                    lo -= 1
                    progressed = True
                # Stop once the closest unexplored candidate on both sides is
                # farther than the best found and beyond caliper.
                left_gap = abs(control_ps_sorted[lo] - target) if lo >= 0 else np.inf
                right_gap = abs(control_ps_sorted[hi] - target) if hi < n else np.inf
                if best_j != -1 and min(left_gap, right_gap) > best_dist:
                    break
                if not progressed:
                    break

            if best_j != -1 and best_dist <= self._used_caliper:
                used[best_j] = True
                matched_t.append(int(ti))
                matched_c.append(int(control_idx_sorted[best_j]))

        return np.array(matched_t, dtype=int), np.array(matched_c, dtype=int)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _bootstrap_ci(self, matched_t, matched_c, y, alpha: float = 0.05):
        if len(matched_t) == 0:
            return float("nan"), float("nan")
        rng = np.random.default_rng(self.random_state)
        diffs = y[matched_t] - y[matched_c]
        n = diffs.shape[0]
        boot = np.empty(self.n_bootstrap)
        for b in range(self.n_bootstrap):
            sample = rng.integers(0, n, size=n)
            boot[b] = diffs[sample].mean()
        lo = float(np.percentile(boot, 100 * alpha / 2))
        hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
        return lo, hi

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def smd_report(self) -> pd.DataFrame:
        """Return standardized mean differences before and after matching.

        Balance target: all covariates should have |SMD| < 0.1 after matching.
        """
        self._check_fitted()
        df = self._df
        T = df[self.treatment_col_].to_numpy()
        rows = []
        mt = self.result_.matched_treated_idx
        mc = self.result_.matched_control_idx
        for cov in self.covariates_:
            col = df[cov].to_numpy(dtype=float)
            before = standardized_mean_diff(col[T == 1], col[T == 0])
            if len(mt):
                after = standardized_mean_diff(col[mt], col[mc])
            else:
                after = float("nan")
            rows.append(
                {
                    "covariate": cov,
                    "smd_before": before,
                    "smd_after": after,
                    "balanced_after": abs(after) < 0.1,
                }
            )
        return pd.DataFrame(rows)

    def balance_ok(self, threshold: float = 0.1) -> bool:
        rep = self.smd_report()
        return bool((rep["smd_after"].abs() < threshold).all())

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------
    def plot_balance(self, path: str = "love_plot.png"):
        """Save a Love plot of |SMD| before vs after matching."""
        from .visualise import love_plot

        return love_plot(self.smd_report(), path=path)

    # ------------------------------------------------------------------
    def _check_fitted(self):
        if self.result_ is None:
            raise RuntimeError("PropensityMatcher.fit() must be called first.")

    @property
    def ate(self) -> float:
        self._check_fitted()
        return self.result_.ate

    @property
    def naive_diff(self) -> float:
        self._check_fitted()
        return self.result_.naive_diff
