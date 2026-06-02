"""Core data-cleaning building blocks and the end-to-end pipeline.

This module mirrors the seven-step notebook workflow but factored into small,
independently testable functions:

* :func:`clean_text_columns` — strip whitespace, title-case the ``Region`` column.
* :func:`parse_dates` — coerce a date column with ``errors="coerce"`` and drop ``NaT``.
* :func:`normalize_numeric` — convert comma decimals, strip spaces, impute median.
* :func:`deduplicate` — drop duplicate rows on a key and tidy the schema.
* :func:`clean_rainfall` — the full pipeline that chains the above with I/O.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import pandas as pd

from rainfall_cleaner.io import PathLike, load_raw, save_cleaned, save_summary

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 3 — text columns
# ---------------------------------------------------------------------------
def clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from string columns and title-case ``Region``.

    All ``object``-dtype columns are cast to ``str`` and have leading/trailing
    whitespace removed. If a ``Region`` column is present, its values are also
    title-cased (e.g. ``"north" -> "North"``).

    Args:
        df: Input DataFrame. Not modified in place.

    Returns:
        A copy of ``df`` with text columns cleaned.
    """
    out = df.copy()
    obj_cols = out.select_dtypes(include="object").columns
    for col in obj_cols:
        out[col] = out[col].astype(str).str.strip()
    if "Region" in out.columns:
        out["Region"] = out["Region"].str.title()
    return out


# ---------------------------------------------------------------------------
# Step 4 — dates
# ---------------------------------------------------------------------------
def parse_dates(
    df: pd.DataFrame,
    col: str = "Date",
    parsed_col: str = "Date_parsed",
) -> pd.DataFrame:
    """Parse a date column and drop rows where parsing failed.

    A new column ``parsed_col`` is added containing the result of
    :func:`pandas.to_datetime` with ``errors="coerce"``. Rows where the parsed
    value is ``NaT`` (empty strings, unparseable formats, junk values) are
    dropped.

    Args:
        df: Input DataFrame. Not modified in place.
        col: Name of the raw string date column to parse.
        parsed_col: Name of the new datetime column to add.

    Returns:
        A copy of ``df`` with ``parsed_col`` added and rows containing
        invalid dates removed.

    Raises:
        KeyError: If ``col`` is not present in ``df``.
    """
    if col not in df.columns:
        raise KeyError(f"Column {col!r} not found in DataFrame")
    out = df.copy()
    out[parsed_col] = pd.to_datetime(out[col], errors="coerce")
    before = len(out)
    out = out[out[parsed_col].notna()].copy()
    after = len(out)
    logger.info("parse_dates: dropped %d rows with invalid dates", before - after)
    return out


# ---------------------------------------------------------------------------
# Step 5 — numerics
# ---------------------------------------------------------------------------
def normalize_numeric(
    df: pd.DataFrame,
    col: str = "Rainfall(mm)",
    output_col: Optional[str] = None,
) -> pd.DataFrame:
    """Normalize a numeric column with messy string values.

    The steps are:

    1. Cast the column to ``str``.
    2. Replace comma decimal separators with dots.
    3. Remove all spaces.
    4. Coerce to numeric with :func:`pandas.to_numeric` (``errors="coerce"``).
    5. Fill any resulting ``NaN`` values with the median of the column.

    Args:
        df: Input DataFrame. Not modified in place.
        col: Name of the string column to normalize.
        output_col: Name for the resulting numeric column. Defaults to
            ``f"{col}_norm"`` (e.g. ``"Rainfall(mm)" -> "Rainfall(mm)_norm"``
            unless ``col`` is ``"Rainfall(mm)"`` in which case the default is
            ``"Rainfall_norm"`` to match the legacy notebook pipeline).

    Returns:
        A copy of ``df`` with the new numeric column added.

    Raises:
        KeyError: If ``col`` is not present in ``df``.
    """
    if col not in df.columns:
        raise KeyError(f"Column {col!r} not found in DataFrame")
    if output_col is None:
        # Preserve the legacy intermediate name used by the original notebook
        # so that deduplicate() can rename it back to ``Rainfall(mm)``.
        output_col = "Rainfall_norm" if col == "Rainfall(mm)" else f"{col}_norm"

    out = df.copy()
    series = (
        out[col]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .str.replace(" ", "", regex=False)
    )
    series = pd.to_numeric(series, errors="coerce")
    median_val = series.median(skipna=True)
    series = series.fillna(median_val)
    out[output_col] = series
    logger.debug(
        "normalize_numeric: col=%s output_col=%s median=%s", col, output_col, median_val
    )
    return out


# ---------------------------------------------------------------------------
# Step 6 — deduplicate and tidy
# ---------------------------------------------------------------------------
DEFAULT_RENAME_MAP = {"Date_parsed": "Date", "Rainfall_norm": "Rainfall(mm)"}
DEFAULT_KEEP_COLS = ("Date_parsed", "Region", "Rainfall_norm")


def deduplicate(
    df: pd.DataFrame,
    subset: Sequence[str] = ("Date_parsed", "Region"),
    keep_cols: Optional[Iterable[str]] = None,
    rename_map: Optional[dict] = None,
    sort_by: Optional[Sequence[str]] = ("Date", "Region"),
) -> pd.DataFrame:
    """Drop duplicate rows and produce the final tidy schema.

    By default this drops duplicates on ``["Date_parsed", "Region"]``, keeps
    only the columns ``["Date_parsed", "Region", "Rainfall_norm"]``, renames
    them to ``["Date", "Region", "Rainfall(mm)"]``, sorts by ``Date`` then
    ``Region``, and resets the index. Each behavior can be overridden via the
    optional keyword arguments.

    Args:
        df: Input DataFrame. Not modified in place.
        subset: Column names whose combination uniquely identifies a row.
        keep_cols: Iterable of columns to keep after deduplication. Defaults
            to the legacy notebook trio. Pass ``None`` to keep all columns.
        rename_map: Mapping of old -> new column names applied after the
            ``keep_cols`` projection. Defaults to renaming ``Date_parsed`` ->
            ``Date`` and ``Rainfall_norm`` -> ``Rainfall(mm)``.
        sort_by: Columns to sort the output by. Pass ``None`` to skip sorting.

    Returns:
        A new DataFrame with duplicates removed and the tidy schema applied.
    """
    out = df.drop_duplicates(subset=list(subset)).copy()

    cols_to_keep = list(keep_cols) if keep_cols is not None else list(DEFAULT_KEEP_COLS)
    present = [c for c in cols_to_keep if c in out.columns]
    if present:
        out = out.loc[:, present]

    mapping = rename_map if rename_map is not None else DEFAULT_RENAME_MAP
    if mapping:
        out = out.rename(columns=mapping)

    if sort_by is not None:
        sort_cols = [c for c in sort_by if c in out.columns]
        if sort_cols:
            out = out.sort_values(sort_cols).reset_index(drop=True)
        else:
            out = out.reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)

    logger.debug("deduplicate: output columns=%s rows=%d", list(out.columns), len(out))
    return out


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------
def clean_rainfall(
    input_path: PathLike,
    output_dir: PathLike,
    *,
    date_col: str = "Date",
    rainfall_col: str = "Rainfall(mm)",
    make_plot: bool = True,
) -> pd.DataFrame:
    """Run the full ``load -> clean -> save`` rainfall pipeline.

    Reads the raw CSV from ``input_path``, applies the cleaning steps in
    order, writes ``cleaned_rainfall.csv`` and ``summary.txt`` into
    ``output_dir``, and (optionally) saves a ``quick_plot.png`` rainfall plot.

    Args:
        input_path: Path to the raw messy CSV.
        output_dir: Directory in which to place output files. Created if missing.
        date_col: Name of the raw date column in the input CSV.
        rainfall_col: Name of the raw rainfall column in the input CSV.
        make_plot: When ``True`` (default), also generate a PNG line plot of
            rainfall over time grouped by region.

    Returns:
        The cleaned :class:`pandas.DataFrame`.
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Pipeline start: input=%s output=%s", input_path, output_dir)

    df = load_raw(input_path)
    df = clean_text_columns(df)
    df = parse_dates(df, col=date_col)
    df = normalize_numeric(df, col=rainfall_col)
    df = deduplicate(df, subset=("Date_parsed", "Region"))

    save_cleaned(df, output_dir / "cleaned_rainfall.csv")
    save_summary(df, output_dir / "summary.txt")

    if make_plot:
        # Imported lazily so the cleaning pipeline can be used in headless,
        # matplotlib-free environments when make_plot=False.
        from rainfall_cleaner.plotting import plot_rainfall

        plot_rainfall(df, output_dir / "quick_plot.png")

    logger.info("Pipeline done: %d rows, columns=%s", len(df), list(df.columns))
    return df
