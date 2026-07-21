"""End-to-end demo: naive 23% collapses to a causal ~8% after matching.

Run:
    python3 examples/gaming_psm_demo.py

Generates the synthetic gaming dataset, fits propensity-score matching,
prints the balance table and a plain-English causal report, and (if
matplotlib is available) saves a Love plot.
"""

from __future__ import annotations

import os
import sys

# Make the project importable when run from a fresh checkout without install.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from causal_product import CausalReport, PropensityMatcher  # noqa: E402
from data.generate_gaming_dataset import (  # noqa: E402
    TRUE_EFFECT,
    covariate_columns,
    encode_covariates,
    generate_gaming_dataset,
)


def main() -> None:
    print("Generating synthetic gaming dataset (50k players)...\n")
    df = generate_gaming_dataset()
    encoded = encode_covariates(df)
    covariates = covariate_columns(encoded)

    # A tight caliper (0.05 on the logit-propensity scale) enforces strict
    # comparability -- every covariate lands below the 0.1 SMD threshold.
    matcher = PropensityMatcher(caliper=0.05, n_bootstrap=500, random_state=42)
    matcher.fit(
        encoded,
        treatment="joined_loyalty",
        outcome="retained",
        covariates=covariates,
    )

    print("Covariate balance (standardized mean differences)")
    print("-" * 60)
    smd = matcher.smd_report()
    with_pct = smd.copy()
    print(with_pct.to_string(index=False,
                             formatters={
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
        outcome_label="30-day retention",
        treatment_label="the loyalty program",
    )
    print(report.render())

    print(
        f"\nGround truth baked into the simulation : {TRUE_EFFECT:+.1%}\n"
        f"Naive (biased) estimate                : {matcher.naive_diff:+.1%}\n"
        f"Matched causal estimate (ATT)          : {matcher.ate:+.1%}"
    )

    try:
        out = matcher.plot_balance(path="love_plot.png")
        print(f"\nLove plot saved to: {os.path.abspath(out)}")
    except RuntimeError as exc:
        print(f"\n[plot skipped] {exc}")


if __name__ == "__main__":
    main()
