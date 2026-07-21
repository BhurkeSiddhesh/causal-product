"""Auto-narrator: turn a causal analysis into a plain-English, CFO-readable
summary straight from code."""

from __future__ import annotations

from typing import Optional, Sequence

from .propensity_matcher import PropensityMatcher
from .sensitivity import critical_gamma, rosenbaum_bounds


class CausalReport:
    """Produce a plain-English narrative for a fitted PropensityMatcher.

    Example
    -------
    >>> report = CausalReport(matcher, outcome_label="30-day retention",
    ...                       treatment_label="the loyalty program")
    >>> print(report.render())
    """

    def __init__(
        self,
        matcher: PropensityMatcher,
        outcome_label: str = "the outcome",
        treatment_label: str = "the treatment",
        as_percentage: bool = True,
    ):
        self.matcher = matcher
        self.outcome_label = outcome_label
        self.treatment_label = treatment_label
        self.as_percentage = as_percentage

    # ------------------------------------------------------------------
    def _fmt(self, x: float) -> str:
        if self.as_percentage:
            return f"{x * 100:+.1f} percentage points"
        return f"{x:+.3f}"

    def _fmt_abs(self, x: float) -> str:
        if self.as_percentage:
            return f"{abs(x) * 100:.1f} percentage points"
        return f"{abs(x):.3f}"

    # ------------------------------------------------------------------
    def render(self, alpha: float = 0.05) -> str:
        m = self.matcher
        res = m.result_
        if res is None:
            raise RuntimeError("Matcher must be fitted before reporting.")

        smd = m.smd_report()
        n_bad_before = int((smd["smd_before"].abs() >= 0.1).sum())
        n_bad_after = int((smd["smd_after"].abs() >= 0.1).sum())
        balanced = n_bad_after == 0

        lines = []
        lines.append("=" * 68)
        lines.append("CAUSAL IMPACT SUMMARY")
        lines.append("=" * 68)
        lines.append("")

        # Headline: naive vs causal.
        naive = res.naive_diff
        ate = res.ate
        lines.append(
            f"Naive comparison: units exposed to {self.treatment_label} show "
            f"{self._fmt(naive)}"
        )
        lines.append(f"  higher {self.outcome_label} than those not exposed.")
        lines.append("")
        lines.append(
            "But the two groups were NOT comparable to begin with -- "
            f"{n_bad_before} of {len(smd)} background"
        )
        lines.append(
            "  characteristics differed materially (|SMD| >= 0.1). Simply "
            "comparing averages"
        )
        lines.append("  therefore confuses selection with causation.")
        lines.append("")

        # Balance narrative.
        if balanced:
            lines.append(
                "After propensity-score matching, all covariates are balanced "
                "(|SMD| < 0.1),"
            )
            lines.append(
                f"  so matched treated and control players are comparable "
                f"({res.n_matched} matched pairs)."
            )
        else:
            lines.append(
                f"After matching, {n_bad_after} covariate(s) remain imbalanced "
                "(|SMD| >= 0.1); interpret"
            )
            lines.append("  the adjusted estimate with some caution.")
        lines.append("")

        # Adjusted effect.
        lines.append(
            f"ADJUSTED CAUSAL EFFECT (ATT): {self._fmt(ate)} in {self.outcome_label}"
        )
        lines.append(
            f"  95% bootstrap CI: [{self._fmt(res.ci_low)}, {self._fmt(res.ci_high)}]"
        )
        significant = not (res.ci_low <= 0 <= res.ci_high)
        lines.append(
            "  This effect is statistically "
            + ("significant" if significant else "NOT significant")
            + f" at the {int((1-alpha)*100)}% level."
        )
        lines.append("")

        # The punchline: how much was selection bias.
        if abs(naive) > 1e-9:
            shrink = (naive - ate) / naive * 100 if naive != 0 else 0
            lines.append(
                f"Bottom line: roughly {self._fmt_abs(naive - ate)} of the raw "
                f"{self._fmt_abs(naive)} gap"
            )
            lines.append(
                f"  ({shrink:.0f}%) was selection bias, not a real effect of "
                f"{self.treatment_label}."
            )
            lines.append("")

        # Sensitivity.
        try:
            y = m._df[m.outcome_col_].to_numpy(dtype=float)
            t_out = y[res.matched_treated_idx]
            c_out = y[res.matched_control_idx]
            gstar = critical_gamma(t_out, c_out, alpha=alpha)
            if gstar == float("inf"):
                lines.append(
                    "Robustness (Rosenbaum bounds): the finding survives every "
                    "hidden-bias level tested"
                )
                lines.append("  -- it is highly robust to unobserved confounding.")
            else:
                lines.append(
                    f"Robustness (Rosenbaum bounds): the result stays significant "
                    f"until Gamma = {gstar:.2f}."
                )
                if gstar >= 2:
                    verdict = ("An unobserved confounder would need to more than "
                               "double the odds of exposure to explain it away -- "
                               "robust.")
                elif gstar >= 1.5:
                    verdict = ("A moderately strong hidden confounder could "
                               "overturn it -- moderately robust.")
                else:
                    verdict = ("Even a weak hidden confounder could overturn it -- "
                               "treat as fragile.")
                lines.append("  " + verdict)
        except Exception:
            pass
        lines.append("")
        lines.append("=" * 68)
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover
        return self.render()
