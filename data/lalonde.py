"""The LaLonde / Dehejia-Wahba job-training dataset -- real data, real RCT.

Scenario
--------
The National Supported Work (NSW) Demonstration (1970s) randomly assigned a
subset of disadvantaged workers to a job-training program and measured 1978
earnings (``re78``). Because assignment was *randomized*, the simple
treated-minus-control difference among NSW participants is an unbiased causal
estimate -- a real experimental benchmark, not a simulated one.

LaLonde (1986) then asked: what if you didn't have the randomized control
group, and instead compared the NSW treated workers to an *observational*
comparison pool drawn from a national survey (PSID)? The naive difference
blows up -- comparison-pool workers are older, more established, and earn far
more for reasons that have nothing to do with the training program -- and
LaLonde showed contemporary econometric estimators couldn't fix it. Dehejia &
Wahba (1999, 2002) revisited this exact setup to show that propensity-score
matching, applied carefully, recovers something close to the true
experimental benchmark.

This module bundles that dataset (small, public-domain, hosted by NBER) so
the same naive-vs-matched story from the README's gaming example can be told
with **real** people and a **real** randomized-control benchmark instead of a
known-by-construction simulated one.

Source
------
https://users.nber.org/~rdehejia/data/ (Dehejia & Wahba's mirror of LaLonde's
original data). Columns: treat, age, education, black, hispanic, married,
nodegree, re74, re75, re78 (re74/re75/re78 are earnings in 1974/1975/1978
dollars; nodegree is 1 if the person has no high-school degree).

References
----------
LaLonde, R. (1986). "Evaluating the Econometric Evaluations of Training
Programs with Experimental Data." American Economic Review.
Dehejia, R. and Wahba, S. (1999, 2002). "Causal Effects in Nonexperimental
Studies: Reevaluating the Evaluation of Training Programs." JASA.

Run this file directly to print a summary, including the real experimental
benchmark and the naive observational gap.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from causal_product._logit import make_logit

DATA_DIR = Path(__file__).parent / "lalonde"

COLUMNS = [
    "treat", "age", "education", "black", "hispanic", "married", "nodegree",
    "re74", "re75", "re78",
]

# The 8 pre-treatment covariates used for propensity matching (Dehejia-Wahba).
COVARIATES = [
    "age", "education", "black", "hispanic", "married", "nodegree",
    "re74", "re75",
]


def _read(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.txt"
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def load_nsw_treated() -> pd.DataFrame:
    """The 185 NSW workers randomly assigned to the training program."""
    return _read("nswre74_treated")


def load_nsw_experimental_control() -> pd.DataFrame:
    """The 260 NSW workers randomly assigned to *no* training (the RCT arm)."""
    return _read("nswre74_control")


def load_psid_controls() -> pd.DataFrame:
    """2,490 non-experimental comparison workers drawn from the PSID survey.

    This is the observational comparison pool LaLonde used to show that
    naive (and even regression-adjusted) estimates go badly wrong -- these
    workers are systematically older and more established than NSW enrollees.
    """
    return _read("psid_controls")


def load_lalonde(comparison: str = "psid") -> pd.DataFrame:
    """NSW treated workers plus a comparison group.

    Parameters
    ----------
    comparison : {"psid", "experimental"}
        ``"psid"`` pairs the treated group with the non-experimental PSID
        pool (the biased, real-world scenario the matcher must correct for).
        ``"experimental"`` pairs it with the true randomized control arm,
        i.e. the ground-truth benchmark -- see :func:`experimental_benchmark`.
    """
    treated = load_nsw_treated()
    if comparison == "psid":
        control = load_psid_controls()
    elif comparison == "experimental":
        control = load_nsw_experimental_control()
    else:
        raise ValueError(f"unknown comparison group: {comparison!r}")
    return pd.concat([treated, control], ignore_index=True)


def covariate_columns() -> list:
    return list(COVARIATES)


def experimental_benchmark() -> float:
    """The real randomized-control ATT on re78 -- ground truth, not simulated."""
    treated = load_nsw_treated()
    control = load_nsw_experimental_control()
    return float(treated["re78"].mean() - control["re78"].mean())


def restrict_common_support(
    df: pd.DataFrame, covariates=COVARIATES, treatment: str = "treat"
) -> pd.DataFrame:
    """Drop units whose propensity score falls outside the treated group's range.

    The PSID pool contains many workers (older, steadily employed) who look
    nothing like any NSW enrollee -- no treated unit has a comparable
    propensity score. Matching against them anyway is a well-known failure
    mode for this dataset (see Smith & Todd, 2005). Restricting to the region
    of common support before matching is the standard fix.
    """
    X = df[list(covariates)].to_numpy(dtype=float)
    T = df[treatment].to_numpy(dtype=float)
    ps = make_logit().fit(X, T).predict_proba(X)[:, 1]
    lo, hi = ps[T == 1].min(), ps[T == 1].max()
    keep = (ps >= lo) & (ps <= hi)
    return df.loc[keep].reset_index(drop=True)


if __name__ == "__main__":
    benchmark = experimental_benchmark()
    df = load_lalonde(comparison="psid")
    naive = (
        df.loc[df.treat == 1, "re78"].mean() - df.loc[df.treat == 0, "re78"].mean()
    )
    print(f"NSW treated workers          : {load_nsw_treated().shape[0]:,}")
    print(f"PSID comparison pool         : {load_psid_controls().shape[0]:,}")
    print()
    print(f"REAL experimental RCT benchmark (re78) : {benchmark:+,.0f}")
    print(f"Naive treated - PSID observational diff : {naive:+,.0f}  <-- wrong sign!")
