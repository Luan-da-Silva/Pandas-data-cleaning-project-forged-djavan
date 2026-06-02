"""I/O helpers for the rainfall-cleaner pipeline.

Provides loaders for the raw messy CSV and writers for the cleaned CSV and
descriptive summary text file. All paths are :class:`pathlib.Path` instances
and may be relative or absolute — no path is hardcoded.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import pandas as pd

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def load_raw(path: PathLike) -> pd.DataFrame:
    """Load a raw rainfall CSV from disk.

    The file is read with default :func:`pandas.read_csv` settings — no
    type coercion or cleaning is performed here. Use the functions in
    :mod:`rainfall_cleaner.cleaning` to clean the resulting DataFrame.

    Args:
        path: Path to the CSV file. May be a string or :class:`pathlib.Path`.

    Returns:
        The raw :class:`pandas.DataFrame` exactly as parsed by pandas.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    logger.info("Loading raw CSV from %s", path)
    df = pd.read_csv(path)
    logger.debug("Loaded shape=%s columns=%s", df.shape, list(df.columns))
    return df


def save_cleaned(df: pd.DataFrame, path: PathLike) -> Path:
    """Write the cleaned DataFrame to a CSV file.

    The parent directory is created automatically if it does not already
    exist. The DataFrame index is omitted from the output.

    Args:
        df: The cleaned :class:`pandas.DataFrame` to write.
        path: Destination path for the CSV file.

    Returns:
        The absolute :class:`pathlib.Path` of the written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing cleaned CSV to %s", path)
    df.to_csv(path, index=False)
    return path.resolve()


def save_summary(df: pd.DataFrame, path: PathLike) -> Path:
    """Write a textual summary (``df.describe(include="all")``) to disk.

    The parent directory is created automatically if it does not exist.
    The file is written as UTF-8 text.

    Args:
        df: The DataFrame to summarize.
        path: Destination path for the summary text file.

    Returns:
        The absolute :class:`pathlib.Path` of the written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary_txt = df.describe(include="all").to_string()
    logger.info("Writing summary text to %s", path)
    path.write_text(summary_txt, encoding="utf-8")
    return path.resolve()
