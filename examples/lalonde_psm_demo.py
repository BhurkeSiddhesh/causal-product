"""End-to-end demo on REAL data: the LaLonde / Dehejia-Wahba job-training study.

Unlike ``gaming_psm_demo.py`` (a synthetic dataset with a known effect baked
in), this demo uses real people from the National Supported Work
Demonstration. Because NSW participants were randomly assigned to training,
we have a genuine experimental benchmark to check the matched estimate
against -- no simulation required.

Run:
    python3 examples/lalonde_psm_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from causal_product import CausalReport, PropensityMatcher  # noqa: E402
from data.lalonde import (  # noqa: E402
    covariate_columns,
    experimental_benchmark,
    load_lalonde,
    restrict_common_support,
)


def main() -> None:
    benchmark = experimental_benchmark()
    covariates = covariate_columns()

    full = load_lalonde(comparison="psid")
    naive_full = (
        full.loc[full.treat == 1, "re78"].mean()
        - full.loc[full.treat == 0, "re78"].mean()
    )
    print(f"NSW treated workers      : {int(full.treat.sum())}")
    print(f"PSID comparison pool     : {int((full.treat == 0).sum())}")
    print(f"\nReal experimental RCT benchmark (re78) : {benchmark:+,.0f}")
    print(f"Naive treated - PSID diff (full pool)  : {naive_full:+,.0f}  <-- wrong sign\n")

    # The PSID pool includes many workers who look nothing like any NSW
    # enrollee (older, steadily employed) -- no treated unit has a comparable
    # propensity score for them. Restricting to the region of common support
    # before matching is the standard fix for this well-known failure mode.
    trimmed = restrict_common_support(full, covariates)
    print(
        f"Common-support restriction: dropped {len(full) - len(trimmed)} of "
        f"{len(full)} units with no comparable match.\n"
    )

    matcher = PropensityMatcher(caliper=0.2, n_bootstrap=500, random_state=42)
    matcher.fit(trimmed, treatment="treat", outcome="re78", covariates=covariates)

    print("Covariate balance (standardized mean differences)")
    print("-" * 60)
    smd = matcher.smd_report()
    print(smd.to_string(index=False, formatters={
        "smd_before": "{:+.3f}".format,
        "smd_after": "{:+.3f}".format,
    }))
    print()
    print(f"Max |SMD| before matching: {smd.smd_before.abs().max():.3f}")
    print(f"Max |SMD| after  matching: {smd.smd_after.abs().max():.3f}")
    print(f"All covariates balanced (|SMD|<0.1): {matcher.balance_ok()}")
    print()

    report = CausalReport(
        matcher,
        outcome_label="1978 earnings (USD)",
        treatment_label="the NSW job-training program",
        as_percentage=False,
    )
    print(report.render())

    print(
        f"\nReal experimental RCT benchmark (ground truth) : {benchmark:+,.0f}\n"
        f"Naive observational estimate (full PSID pool)   : {naive_full:+,.0f}\n"
        f"Matched causal estimate (ATT)                   : {matcher.ate:+,.0f}"
    )

    try:
        out = matcher.plot_balance(path="lalonde_love_plot.png")
        print(f"\nLove plot saved to: {os.path.abspath(out)}")
    except RuntimeError as exc:
        print(f"\n[plot skipped] {exc}")


if __name__ == "__main__":
    main()
