"""Seeded synthetic gaming dataset with a known causal effect.

Scenario
--------
A game studio launches a *loyalty program* (the treatment, ``joined_loyalty``)
and wants to know its effect on 30-day retention (the outcome, ``retained``).

The catch is textbook selection bias: the players who opt into the loyalty
program are already the most engaged (high playtime, high spend, frequent
sessions), and those same traits independently drive retention. So a naive
before/after or treated/untreated comparison massively overstates the program.

Ground truth baked into the simulation
--------------------------------------
* TRUE causal lift of the loyalty program: **+8 percentage points** retention.
* NAIVE treated-minus-control difference: **~+23 percentage points**, because
  loyalty members are self-selected high-value players.

Run this file directly to print a summary of the generated dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_EFFECT = 0.08  # +8 percentage points, the ground-truth ATE
N_PLAYERS = 50_000
SEED = 20240721


def generate_gaming_dataset(
    n: int = N_PLAYERS,
    seed: int = SEED,
    true_effect: float = TRUE_EFFECT,
) -> pd.DataFrame:
    """Generate a reproducible synthetic gaming dataset.

    Returns a DataFrame with covariates, the treatment ``joined_loyalty``, and
    the binary outcome ``retained``. The ATE of ``joined_loyalty`` on
    ``retained`` equals (approximately) ``true_effect``.
    """
    rng = np.random.default_rng(seed)

    # --- Latent engagement drives everything (the confounding backbone) -----
    engagement = rng.normal(0, 1, n)

    # --- Observed covariates, correlated with latent engagement ------------
    # Continuous, then bucketed into quartiles like a real product dataset.
    playtime_raw = 20 * engagement + rng.normal(40, 15, n)
    playtime_raw = np.clip(playtime_raw, 0, None)
    spending_raw = np.clip(15 * engagement + rng.normal(20, 12, n), 0, None)
    session_frequency = np.clip(2.0 * engagement + rng.normal(5, 2, n), 0, None)
    account_age = np.clip(rng.normal(180, 90, n) + 10 * engagement, 1, None)

    playtime_quartile = _to_quartile(playtime_raw)
    spending_quartile = _to_quartile(spending_raw)

    device_type = rng.choice(
        ["mobile", "console", "pc"], size=n, p=[0.55, 0.20, 0.25]
    )
    genre_preference = rng.choice(
        ["rpg", "shooter", "strategy", "casual"],
        size=n,
        p=[0.30, 0.25, 0.20, 0.25],
    )
    # PC/strategy players skew slightly more engaged (adds observed structure).
    device_bump = np.where(device_type == "pc", 0.3, 0.0)
    genre_bump = np.where(genre_preference == "strategy", 0.25, 0.0)

    # --- Treatment assignment: self-selection by engaged players -----------
    # Propensity increases with engagement, playtime, spend, sessions.
    logit_t = (
        -0.4
        + 0.60 * engagement
        + 0.45 * _z(playtime_quartile)
        + 0.45 * _z(spending_quartile)
        + 0.35 * _z(session_frequency)
        + 0.40 * device_bump
        + 0.35 * genre_bump
    )
    p_treat = _sigmoid(logit_t)
    joined_loyalty = (rng.random(n) < p_treat).astype(int)

    # --- Outcome: retention driven by the SAME confounders + true effect ---
    base_index = (
        -0.10
        + 0.30 * engagement
        + 0.12 * _z(playtime_quartile)
        + 0.12 * _z(spending_quartile)
        + 0.09 * _z(session_frequency)
        + 0.10 * _z(account_age)
        + 0.20 * device_bump
        + 0.15 * genre_bump
    )
    # Convert to a baseline retention probability (untreated potential outcome).
    p_control = np.clip(_sigmoid(base_index), 0.01, 0.99)
    # Treated potential outcome = baseline + true additive effect.
    p_treated_po = np.clip(p_control + true_effect, 0.01, 0.99)

    p_realized = np.where(joined_loyalty == 1, p_treated_po, p_control)
    retained = (rng.random(n) < p_realized).astype(int)

    df = pd.DataFrame(
        {
            "player_id": np.arange(n),
            "playtime_quartile": playtime_quartile,
            "spending_quartile": spending_quartile,
            "session_frequency": np.round(session_frequency, 2),
            "account_age_days": np.round(account_age, 0).astype(int),
            "device_type": device_type,
            "genre_preference": genre_preference,
            "joined_loyalty": joined_loyalty,
            "retained": retained,
        }
    )
    return df


def encode_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals so the frame is ready for matching."""
    return pd.get_dummies(
        df,
        columns=["device_type", "genre_preference"],
        drop_first=True,
    )


def covariate_columns(encoded: pd.DataFrame) -> list:
    """The covariate columns to condition on (excludes id/treatment/outcome)."""
    exclude = {"player_id", "joined_loyalty", "retained"}
    return [c for c in encoded.columns if c not in exclude]


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _z(x):
    x = np.asarray(x, dtype=float)
    s = x.std()
    return (x - x.mean()) / (s if s else 1.0)


def _to_quartile(x):
    ranks = pd.qcut(x, 4, labels=[1, 2, 3, 4], duplicates="drop")
    return np.asarray(ranks, dtype=int)


if __name__ == "__main__":
    df = generate_gaming_dataset()
    naive = (
        df.loc[df.joined_loyalty == 1, "retained"].mean()
        - df.loc[df.joined_loyalty == 0, "retained"].mean()
    )
    print(f"Generated {len(df):,} simulated players.")
    print(df.head())
    print()
    print(f"Loyalty adoption rate : {df.joined_loyalty.mean():.1%}")
    print(f"Overall retention     : {df.retained.mean():.1%}")
    print(f"TRUE causal effect     : {TRUE_EFFECT:+.1%}")
    print(f"NAIVE treated-control  : {naive:+.1%}  <-- inflated by selection bias")
