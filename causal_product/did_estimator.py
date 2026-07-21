"""Difference-in-Differences (DiD) estimator with a parallel-trends check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class DiDResult:
    att: float
    treated_pre: float
    treated_post: float
    control_pre: float
    control_post: float
    treated_delta: float
    control_delta: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "att": self.att,
            "treated_pre": self.treated_pre,
            "treated_post": self.treated_post,
            "control_pre": self.control_pre,
            "control_post": self.control_post,
            "treated_delta": self.treated_delta,
            "control_delta": self.control_delta,
        }


class DifferenceInDifferences:
    """Canonical 2x2 Difference-in-Differences estimator.

    ATT = (Y_treated_post - Y_treated_pre) - (Y_control_post - Y_control_pre)

    The estimator also runs a parallel-trends diagnostic when multiple
    pre-treatment periods are supplied.
    """

    def __init__(self):
        self.result_: Optional[DiDResult] = None
        self._pretrend = None

    def fit(
        self,
        df: pd.DataFrame,
        outcome: str,
        treatment: str,
        post: str,
    ) -> "DifferenceInDifferences":
        """Estimate the DiD ATT.

        Parameters
        ----------
        df : DataFrame
            Long-format panel/pooled cross-section.
        outcome : str
            Outcome column.
        treatment : str
            Binary group indicator (1 = treated group, 0 = control group).
        post : str
            Binary period indicator (1 = post-treatment, 0 = pre-treatment).
        """
        g = df.groupby([treatment, post])[outcome].mean()

        def cell(t, p):
            try:
                return float(g.loc[(t, p)])
            except KeyError:
                return float("nan")

        tp0, tp1 = cell(1, 0), cell(1, 1)
        cp0, cp1 = cell(0, 0), cell(0, 1)
        treated_delta = tp1 - tp0
        control_delta = cp1 - cp0
        att = treated_delta - control_delta

        self.result_ = DiDResult(
            att=att,
            treated_pre=tp0,
            treated_post=tp1,
            control_pre=cp0,
            control_post=cp1,
            treated_delta=treated_delta,
            control_delta=control_delta,
        )
        return self

    def parallel_trends_check(
        self,
        df: pd.DataFrame,
        outcome: str,
        treatment: str,
        time: str,
        intervention_time,
    ) -> Dict[str, float]:
        """Assess parallel pre-trends using only pre-intervention periods.

        Fits separate linear time trends for the treated and control groups on
        pre-intervention data and compares slopes. A small ``slope_diff``
        (relative to the outcome scale) supports the parallel-trends
        assumption.
        """
        pre = df[df[time] < intervention_time]
        out = {}
        slopes = {}
        for grp in (0, 1):
            sub = pre[pre[treatment] == grp]
            if sub[time].nunique() < 2:
                slopes[grp] = float("nan")
                continue
            x = sub[time].to_numpy(dtype=float)
            y = sub[outcome].to_numpy(dtype=float)
            # OLS slope.
            slope = np.polyfit(x, y, 1)[0]
            slopes[grp] = float(slope)
        slope_diff = slopes.get(1, float("nan")) - slopes.get(0, float("nan"))
        out["treated_slope"] = slopes.get(1, float("nan"))
        out["control_slope"] = slopes.get(0, float("nan"))
        out["slope_diff"] = slope_diff
        # Heuristic: parallel if the slope gap is small vs outcome variation.
        scale = float(pre[outcome].std()) or 1.0
        out["parallel_trends_ok"] = bool(abs(slope_diff) < 0.1 * scale)
        self._pretrend = out
        return out

    @property
    def att(self) -> float:
        if self.result_ is None:
            raise RuntimeError("fit() must be called first.")
        return self.result_.att
