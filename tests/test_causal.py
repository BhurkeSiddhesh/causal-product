"""Hermetic tests for causal_product.

All tests use a fixed seed so they are fully reproducible and require no
network access. Runnable via ``python3 -m pytest tests/`` or directly with
``python3 tests/test_causal.py``.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from causal_product import (  # noqa: E402
    CausalReport,
    DifferenceInDifferences,
    PropensityMatcher,
    critical_gamma,
    rosenbaum_bounds,
)
from data.generate_gaming_dataset import (  # noqa: E402
    TRUE_EFFECT,
    covariate_columns,
    encode_covariates,
    generate_gaming_dataset,
)

TOL_NAIVE_TARGET = 0.23


def _fit_matcher(caliper=0.05, n_bootstrap=200):
    df = encode_covariates(generate_gaming_dataset(n=20000, seed=7))
    cov = covariate_columns(df)
    m = PropensityMatcher(caliper=caliper, n_bootstrap=n_bootstrap, random_state=1)
    m.fit(df, treatment="joined_loyalty", outcome="retained", covariates=cov)
    return m


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def test_dataset_has_expected_selection_bias():
    df = generate_gaming_dataset(n=50000, seed=20240721)
    naive = (
        df.loc[df.joined_loyalty == 1, "retained"].mean()
        - df.loc[df.joined_loyalty == 0, "retained"].mean()
    )
    # Naive gap should be materially larger than the true 8% effect (~23%).
    assert naive > 0.18, f"expected inflated naive gap, got {naive:.3f}"
    assert naive < 0.30, f"naive gap unexpectedly large: {naive:.3f}"
    assert abs(naive - TOL_NAIVE_TARGET) < 0.05


def test_dataset_reproducible():
    a = generate_gaming_dataset(n=5000, seed=123)
    b = generate_gaming_dataset(n=5000, seed=123)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# Matching + balance
# ---------------------------------------------------------------------------
def test_smd_improves_after_matching():
    m = _fit_matcher()
    rep = m.smd_report()
    # Aggregate imbalance shrinks sharply (mean |SMD| across covariates).
    assert rep["smd_after"].abs().mean() < rep["smd_before"].abs().mean()
    # Overall max imbalance drops dramatically.
    assert rep["smd_after"].abs().max() < 0.5 * rep["smd_before"].abs().max()
    # Strong confounders start badly imbalanced, and every strongly-imbalanced
    # covariate (|SMD| > 0.1 before) improves after matching.
    assert rep["smd_before"].abs().max() > 0.5
    strong = rep[rep["smd_before"].abs() > 0.1]
    assert (strong["smd_after"].abs() < strong["smd_before"].abs()).all()


def test_balance_target_met_after_matching():
    m = _fit_matcher()
    rep = m.smd_report()
    # Target: all covariates below 0.1 SMD after a tight-caliper match.
    assert rep["smd_after"].abs().max() < 0.1
    assert m.balance_ok()


def test_matched_ate_closer_to_truth_than_naive():
    m = _fit_matcher()
    naive_err = abs(m.naive_diff - TRUE_EFFECT)
    matched_err = abs(m.ate - TRUE_EFFECT)
    assert matched_err < naive_err, (
        f"matched err {matched_err:.3f} not better than naive {naive_err:.3f}"
    )
    # And it should land in a reasonable band around the true 8%.
    assert abs(m.ate - TRUE_EFFECT) < 0.04, f"matched ATE = {m.ate:.3f}"


def test_bootstrap_ci_brackets_estimate():
    m = _fit_matcher()
    assert m.result_.ci_low <= m.ate <= m.result_.ci_high


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def test_report_renders_plain_english():
    m = _fit_matcher(n_bootstrap=50)
    text = CausalReport(m, outcome_label="retention",
                        treatment_label="loyalty").render()
    assert "CAUSAL IMPACT SUMMARY" in text
    assert "ADJUSTED CAUSAL EFFECT" in text
    assert "selection bias" in text
    assert len(text) > 200


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------
def test_rosenbaum_bounds_monotone():
    rng = np.random.default_rng(0)
    # Clear positive effect -> should be robust to moderate hidden bias.
    t = rng.binomial(1, 0.7, 400).astype(float)
    c = rng.binomial(1, 0.4, 400).astype(float)
    rows = rosenbaum_bounds(t, c, gammas=[1.0, 1.5, 2.0, 3.0])
    # Worst-case p-value grows monotonically with Gamma.
    uppers = [r.p_upper for r in rows]
    assert all(uppers[i] <= uppers[i + 1] + 1e-9 for i in range(len(uppers) - 1))
    assert critical_gamma(t, c) > 1.0


# ---------------------------------------------------------------------------
# Difference-in-Differences
# ---------------------------------------------------------------------------
def test_did_recovers_known_effect():
    rng = np.random.default_rng(3)
    n = 2000
    rows = []
    true_att = 5.0
    for g in (0, 1):
        for p in (0, 1):
            base = 10 + 3 * g + 2 * p  # group + time main effects
            effect = true_att if (g == 1 and p == 1) else 0.0
            y = rng.normal(base + effect, 1.0, n)
            for yi in y:
                rows.append({"grp": g, "post": p, "y": yi})
    df = pd.DataFrame(rows)
    did = DifferenceInDifferences().fit(df, outcome="y", treatment="grp", post="post")
    assert abs(did.att - true_att) < 0.5


def test_parallel_trends_check():
    rng = np.random.default_rng(4)
    rows = []
    for t in range(-4, 1):  # pre-period times
        for g in (0, 1):
            # Same slope in both groups -> parallel trends should pass.
            y = rng.normal(10 + 0.5 * t + 2 * g, 0.3, 200)
            for yi in y:
                rows.append({"time": t, "grp": g, "y": yi})
    df = pd.DataFrame(rows)
    did = DifferenceInDifferences()
    out = did.parallel_trends_check(df, "y", "grp", "time", intervention_time=1)
    assert out["parallel_trends_ok"]


if __name__ == "__main__":
    import traceback

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    sys.exit(1 if failed else 0)
