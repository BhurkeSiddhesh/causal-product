"""Plotting helpers. Matplotlib is optional and imported lazily."""

from __future__ import annotations

import pandas as pd


def _require_mpl():
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless, no GUI
        import matplotlib.pyplot as plt

        return plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "matplotlib is required for plotting but is not installed. "
            "Install it with `pip install matplotlib`."
        ) from exc


def love_plot(smd_report: pd.DataFrame, path: str = "love_plot.png"):
    """Render a Love plot of |SMD| before vs after matching and save to file.

    Returns the output path.
    """
    plt = _require_mpl()

    df = smd_report.copy()
    df = df.reindex(df["smd_before"].abs().sort_values().index)
    y = range(len(df))

    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(df) + 1)))
    ax.scatter(df["smd_before"].abs(), y, label="Before matching",
               color="#c44e52", zorder=3)
    ax.scatter(df["smd_after"].abs(), y, label="After matching",
               color="#4c72b0", zorder=3)
    for yi, (b, a) in enumerate(zip(df["smd_before"].abs(), df["smd_after"].abs())):
        ax.plot([b, a], [yi, yi], color="#999999", lw=1, zorder=1)

    ax.axvline(0.1, color="#333333", ls="--", lw=1, label="0.10 balance threshold")
    ax.set_yticks(list(y))
    ax.set_yticklabels(df["covariate"])
    ax.set_xlabel("|Standardized Mean Difference|")
    ax.set_title("Covariate Balance (Love Plot)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
