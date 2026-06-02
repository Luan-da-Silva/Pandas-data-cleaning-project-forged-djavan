"""rainfall_cleaner — production-ready cleaning pipeline for messy rainfall CSV data.

The package extracts a Jupyter notebook's inline cleaning logic into a typed,
tested, and documented Python package. The single public entry point is
:func:`clean_rainfall`, which runs the full ``load -> clean -> save`` pipeline
end-to-end. Lower-level building blocks (text cleaning, date parsing, numeric
normalization, deduplication, I/O, plotting) are also importable from the
submodules :mod:`rainfall_cleaner.cleaning`, :mod:`rainfall_cleaner.io`, and
:mod:`rainfall_cleaner.plotting`.
"""
from __future__ import annotations

from rainfall_cleaner.cleaning import (
    clean_rainfall,
    clean_text_columns,
    deduplicate,
    normalize_numeric,
    parse_dates,
)
from rainfall_cleaner.io import load_raw, save_cleaned, save_summary
from rainfall_cleaner.plotting import plot_rainfall

__all__ = [
    "clean_rainfall",
    "clean_text_columns",
    "deduplicate",
    "load_raw",
    "normalize_numeric",
    "parse_dates",
    "plot_rainfall",
    "save_cleaned",
    "save_summary",
]

__version__ = "0.1.0"
