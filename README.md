# causal-product

**A/B tests are the gold standard. Most product decisions don't get one.**
`causal-product` is a compact causal-inference toolkit for the messy,
observational reality of product analytics — with a worked example that shows
exactly why you can't trust a naive average.

---

## The 23% that was really 8%

A game studio ships a **loyalty program** and asks the obvious question:
*does it improve 30-day retention?*

Pull the numbers and the answer looks fantastic:

> Loyalty members retain **+23.3 percentage points** better than non-members.

Ship it, promote it, expand the budget — right? **No.** The players who *opt
into* a loyalty program are already the studio's most engaged whales: high
playtime, high spend, frequent sessions. Those same traits drive retention on
their own. The 23% mixes the program's effect together with *who signed up*.

`causal-product` fits a propensity model, matches each loyalty member to a
statistically-identical non-member, and re-measures:

```
Naive treated-minus-control  : +23.3%   <- selection bias
Matched causal effect (ATT)  :  +8.x%   <- the real lift
Ground truth (simulated)     :  +8.0%
```

**Roughly 15 of those 23 points were selection bias, not causation.** That is
the difference between a program worth scaling and one that mostly relabels
players who were going to stay anyway. This dataset is fully simulated with a
*known* +8% effect baked in, so you can see the method recover the truth.

---

## Real data: the $1,794 that a naive comparison turned into -$15,205

Simulated ground truth is convincing, but it's still ground truth you chose.
So `causal-product` also ships the classic **LaLonde / Dehejia-Wahba
job-training dataset** — real people from the National Supported Work
Demonstration, a 1970s randomized experiment. Because assignment to training
was *actually randomized*, the treated-minus-control difference among NSW
participants is a genuine experimental benchmark: **+$1,794** in 1978
earnings. Real, not simulated.

LaLonde (1986) then asked what happens if you don't have that randomized
control group, and instead compare NSW's treated workers to an observational
pool of workers drawn from a national survey (PSID) — the situation most
product and policy analysts are actually in:

```
Naive treated-minus-control  (PSID pool) : -$15,205   <- wrong sign entirely
Matched causal effect (ATT, after PSM)   : +$1,830
Real experimental RCT benchmark          : +$1,794    <- ground truth, not simulated
```

The naive comparison is not just biased, it's biased enough to flip the sign
of a program that experimentally *raised* earnings — PSID's comparison
workers are older and more established for reasons that have nothing to do
with the training program. After restricting to the region of common support
and propensity-score matching, the estimate lands within **$36 (2%)** of the
real experimental result. Run it yourself:

```bash
python3 examples/lalonde_psm_demo.py
```

No network access needed — the raw data is bundled in `data/lalonde/`
(sourced from [NBER](https://users.nber.org/~rdehejia/data/)).

---

## Install

```bash
pip install -e .          # core: numpy + pandas
pip install -e ".[full]"  # add scikit-learn, scipy, matplotlib (plots)
```

Runs on Python 3.10+. `scikit-learn`, `scipy`, and `matplotlib` are optional:
the propensity model falls back to a built-in numpy IRLS logistic regression,
the normal CDF uses `math.erf`, and only Love plots need matplotlib.

## Quickstart

```bash
python3 examples/gaming_psm_demo.py     # the full 23% -> 8% story (synthetic)
python3 examples/lalonde_psm_demo.py    # the real -$15,205 -> +$1,830 story
python3 -m pytest tests/ -q             # hermetic, seeded tests, no network needed
```

## API in 30 seconds

```python
from causal_product import PropensityMatcher, CausalReport
from data.generate_gaming_dataset import (
    generate_gaming_dataset, encode_covariates, covariate_columns,
)

df = encode_covariates(generate_gaming_dataset())
covariates = covariate_columns(df)

matcher = PropensityMatcher(caliper=0.05, n_bootstrap=500).fit(
    df, treatment="joined_loyalty", outcome="retained", covariates=covariates,
)

print(matcher.ate)             # ~0.08  (matched ATT)
print(matcher.naive_diff)      # ~0.23  (biased comparison)
print(matcher.smd_report())    # covariate balance before/after
matcher.plot_balance("love.png")

# CFO-readable narrative straight from code:
print(CausalReport(matcher,
                   outcome_label="30-day retention",
                   treatment_label="the loyalty program").render())
```

### Difference-in-Differences

```python
from causal_product import DifferenceInDifferences

did = DifferenceInDifferences().fit(
    panel, outcome="revenue", treatment="in_test_market", post="after_launch",
)
print(did.att)
did.parallel_trends_check(panel, "revenue", "in_test_market", "week",
                          intervention_time=launch_week)
```

### Sensitivity (Rosenbaum bounds)

```python
from causal_product import rosenbaum_bounds, critical_gamma

rosenbaum_bounds(treated_outcomes, control_outcomes)   # p-values across Gamma
critical_gamma(treated_outcomes, control_outcomes)     # how much hidden bias
                                                       # it takes to overturn
```

---

## What's inside

| Module | What it does |
| --- | --- |
| `PropensityMatcher` | Logistic propensity model `e(X)=P(T=1|X)`, greedy 1:1 nearest-neighbour matching with a caliper, ATT + bootstrap CI, `smd_report()`, `plot_balance()` Love plot. |
| `DifferenceInDifferences` | Canonical 2×2 DiD estimator plus a parallel-trends diagnostic. |
| `sensitivity` | Rosenbaum bounds — how strong would an unobserved confounder have to be to explain the result away. |
| `CausalReport` | Auto-narrator turning the analysis into a plain-English, CFO-readable summary. |
| `data/generate_gaming_dataset.py` | Seeded 50k-player synthetic dataset with a known +8% effect and a ~23% naive gap. |
| `data/lalonde.py` | Real NSW/PSID job-training data (Dehejia-Wahba) with a genuine experimental benchmark, plus common-support trimming. |

## Covariate balance is the whole game

Matching only earns trust if it actually makes the groups comparable. The
target is **|SMD| < 0.1** on every covariate after matching. `smd_report()`
reports the standardized mean difference before and after; `plot_balance()`
draws the Love plot. In the gaming example the strongest confounders start
above **1.1 SMD** and land under **0.05** after a tight-caliper match.

## Method notes

- **ATT, not ATE.** 1:1 matching without replacement estimates the effect on
  the treated. Bootstrap CIs resample matched pairs (500 rounds by default).
- **Caliper.** Distance is measured on the logit of the propensity score. The
  default is the Austin (2011) `0.2 × SD` rule; a tighter caliper trades sample
  size for stricter balance (the demo uses `0.05`).
- **No free lunch.** Matching only adjusts for *observed* confounders — hence
  the Rosenbaum-bounds sensitivity analysis for the unobserved ones.
- **Common support.** If the comparison pool contains units with no
  comparable treated counterpart (e.g. LaLonde's PSID pool, full of workers
  who look nothing like any NSW enrollee), matching against them anyway is a
  well-known failure mode. `data/lalonde.py`'s `restrict_common_support()`
  trims to the propensity-score range the treated group actually occupies.

## License

MIT © Siddhesh Bhurke
