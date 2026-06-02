"""Plotting helpers for the cleaned rainfall data.

A single function, :func:`plot_rainfall`, draws a per-region line plot of
rainfall over time and saves it to disk.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import matplotlib

# Use a non-interactive backend so the function works in headless environments
# (CI, servers, tests) without requiring a display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (intentional import after backend set)
import pandas as pd  # noqa: E402

from rainfall_cleaner.io import PathLike  # noqa: E402

logger = logging.getLogger(__name__)


def plot_rainfall(
    df: pd.DataFrame,
    path: PathLike,
    *,
    figsize: Tuple[float, float] = (7.0, 4.0),
    dpi: int = 160,
    title: str = "Rainfall Over Time (cleaned)",
) -> Path:
    """Draw a per-region rainfall line plot and save it as a PNG.

    The plot uses a line + marker per region, with date on the x-axis and
    rainfall (mm) on the y-axis.

    Args:
        df: Cleaned DataFrame containing ``Date``, ``Region`` and
            ``Rainfall(mm)`` columns.
        path: Destination PNG path. Parent directories are created if missing.
        figsize: Matplotlib figure size in inches (width, height).
        dpi: Resolution of the saved PNG.
        title: Title shown on the plot.

    Returns:
        The absolute :class:`pathlib.Path` of the written PNG file.

    Raises:
        KeyError: If any of the required columns are missing from ``df``.
    """
    required = {"Date", "Region", "Rainfall(mm)"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"DataFrame is missing required columns: {sorted(missing)}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=figsize)
    try:
        for region, sub in df.groupby("Region"):
            plt.plot(sub["Date"], sub["Rainfall(mm)"], marker="o", label=region)
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("Rainfall (mm)")
        plt.legend()
        plt.tight_layout()
        logger.info("Saving rainfall plot to %s", path)
        plt.savefig(path, dpi=dpi)
    finally:
        plt.close(fig)

    return path.resolve()
