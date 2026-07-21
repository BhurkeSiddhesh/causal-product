"""causal_product -- a compact causal-inference toolkit.

Public API
----------
- :class:`PropensityMatcher` -- propensity score matching + ATE with CI.
- :class:`DifferenceInDifferences` -- 2x2 DiD with parallel-trends check.
- :class:`CausalReport` -- plain-English auto-narrator.
- :func:`rosenbaum_bounds`, :func:`critical_gamma` -- sensitivity analysis.
"""

from .did_estimator import DifferenceInDifferences, DiDResult
from .propensity_matcher import MatchResult, PropensityMatcher
from .report import CausalReport
from .sensitivity import critical_gamma, rosenbaum_bounds

__version__ = "0.1.0"

__all__ = [
    "PropensityMatcher",
    "MatchResult",
    "DifferenceInDifferences",
    "DiDResult",
    "CausalReport",
    "rosenbaum_bounds",
    "critical_gamma",
]
