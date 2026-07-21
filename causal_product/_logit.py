"""Minimal, dependency-light logistic regression.

Uses scikit-learn's ``LogisticRegression`` when available; otherwise falls back
to a self-contained Newton/IRLS (iteratively reweighted least squares)
implementation built on top of numpy only. This keeps the toolkit runnable in
constrained/offline environments where scikit-learn may not be installed while
still preferring the battle-tested implementation when present.
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised implicitly by import environment
    from sklearn.linear_model import LogisticRegression as _SkLogit

    _HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False


class _NumpyLogit:
    """L2-regularised logistic regression fit via IRLS (numpy only)."""

    def __init__(self, C: float = 1.0, max_iter: int = 100, tol: float = 1e-6):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.coef_ = None
        self.intercept_ = 0.0
        self._mean = None
        self._std = None

    @staticmethod
    def _sigmoid(z):
        # Numerically stable sigmoid.
        out = np.empty_like(z, dtype=float)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        # Standardise for conditioning; store to transform at predict time.
        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0)
        self._std[self._std == 0] = 1.0
        Xs = (X - self._mean) / self._std

        n, p = Xs.shape
        Xb = np.hstack([np.ones((n, 1)), Xs])  # add intercept column
        beta = np.zeros(p + 1)

        # L2 penalty strength. Don't penalise the intercept.
        lam = 1.0 / max(self.C, 1e-12)
        pen = np.full(p + 1, lam)
        pen[0] = 0.0

        for _ in range(self.max_iter):
            eta = Xb @ beta
            mu = self._sigmoid(eta)
            w = np.clip(mu * (1.0 - mu), 1e-8, None)
            grad = Xb.T @ (mu - y) + pen * beta
            H = (Xb * w[:, None]).T @ Xb + np.diag(pen)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            beta_new = beta - step
            if np.max(np.abs(beta_new - beta)) < self.tol:
                beta = beta_new
                break
            beta = beta_new

        self.intercept_ = np.array([beta[0]])
        self.coef_ = beta[1:].reshape(1, -1)
        self._beta = beta
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        Xs = (X - self._mean) / self._std
        n = Xs.shape[0]
        Xb = np.hstack([np.ones((n, 1)), Xs])
        p1 = self._sigmoid(Xb @ self._beta)
        return np.column_stack([1.0 - p1, p1])


def make_logit(C: float = 1.0, max_iter: int = 1000):
    """Return a fitted-capable logistic regression estimator.

    Prefers scikit-learn; falls back to the numpy IRLS implementation.
    """
    if _HAVE_SKLEARN:
        return _SkLogit(C=C, max_iter=max_iter)
    return _NumpyLogit(C=C, max_iter=min(max_iter, 100))


HAVE_SKLEARN = _HAVE_SKLEARN
