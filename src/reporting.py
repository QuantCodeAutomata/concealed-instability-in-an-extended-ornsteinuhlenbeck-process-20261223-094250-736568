"""Saving of result tables and figures, and comparison with the paper's values."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import numpy as np
import pandas as pd

from src import ou_process

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
STABLE_COLOR = "tab:blue"
CRITICAL_COLOR = "tab:gray"
UNSTABLE_COLOR = "tab:red"


def regime_color(c: float) -> str:
    """Colour convention of the paper: blue stable, grey critical, red unstable."""
    if ou_process.is_critical(c):
        return CRITICAL_COLOR
    return STABLE_COLOR if c > 0 else UNSTABLE_COLOR


def numeric_verdict(paper: float, value: float) -> str:
    """'reproduced' within 10% of the paper's value with the same sign,
    'not reproduced' for a sign change or more than 50% difference,
    'partially reproduced' otherwise.
    """
    if paper == 0:
        raise ValueError("a relative verdict needs a non-zero paper value")
    relative = abs(value - paper) / abs(paper)
    if not np.isfinite(value) or np.sign(value) != np.sign(paper) or relative > 0.5:
        return "not reproduced"
    return "reproduced" if relative <= 0.10 else "partially reproduced"


def numeric_row(metric: str, paper: float, value: float, source: str) -> dict:
    """Comparison row for a number stated or plotted in the paper."""
    return {
        "metric": metric,
        "paper": paper,
        "replication": value,
        "relative_difference": abs(value - paper) / abs(paper),
        "verdict": numeric_verdict(paper, value),
        "source": source,
    }


def claim_row(metric: str, holds: bool, source: str, detail: str = "") -> dict:
    """Comparison row for a qualitative or structural statement of the paper;
    ``detail`` carries the number behind the check.
    """
    return {
        "metric": metric,
        "paper": "holds",
        "replication": ("holds" if holds else "fails") + (f" ({detail})" if detail else ""),
        "relative_difference": np.nan,
        "verdict": "reproduced" if holds else "not reproduced",
        "source": source,
    }


def save_table(rows: list[dict] | pd.DataFrame, name: str, results_dir: Path) -> pd.DataFrame:
    """Write an aggregate table (one row per parameter setting or metric) as CSV."""
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f"refusing to write an empty table: {name}")
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / f"{name}.csv", index=False, float_format="%.8g")
    return table


def save_figure(fig: plt.Figure, name: str, results_dir: Path) -> None:
    """Write a static PNG figure and close it."""
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(results_dir / f"{name}.png", dpi=150)
    plt.close(fig)
