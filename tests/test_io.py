"""Unit tests for :mod:`rainfall_cleaner.io`."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from rainfall_cleaner.io import load_raw, save_cleaned, save_summary


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "Rainfall(mm)": [12.5, 7.0],
            "Region": ["North", "South"],
        }
    )


class TestLoadRaw:
    def test_loads_csv_into_dataframe(self, tmp_path: Path, sample_df: pd.DataFrame) -> None:
        path = tmp_path / "raw.csv"
        sample_df.to_csv(path, index=False)
        out = load_raw(path)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == ["Date", "Rainfall(mm)", "Region"]
        assert len(out) == 2

    def test_accepts_string_path(self, tmp_path: Path, sample_df: pd.DataFrame) -> None:
        path = tmp_path / "raw.csv"
        sample_df.to_csv(path, index=False)
        out = load_raw(str(path))
        assert len(out) == 2

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_raw(tmp_path / "does_not_exist.csv")


class TestSaveCleaned:
    def test_writes_csv_without_index(self, tmp_path: Path, sample_df: pd.DataFrame) -> None:
        path = tmp_path / "cleaned.csv"
        save_cleaned(sample_df, path)
        assert path.is_file()
        roundtrip = pd.read_csv(path)
        pd.testing.assert_frame_equal(
            roundtrip.reset_index(drop=True), sample_df.reset_index(drop=True)
        )

    def test_creates_parent_directory(self, tmp_path: Path, sample_df: pd.DataFrame) -> None:
        path = tmp_path / "nested" / "deep" / "cleaned.csv"
        save_cleaned(sample_df, path)
        assert path.is_file()

    def test_returns_absolute_path(self, tmp_path: Path, sample_df: pd.DataFrame) -> None:
        path = tmp_path / "cleaned.csv"
        result = save_cleaned(sample_df, path)
        assert result.is_absolute()
        assert result == path.resolve()


class TestSaveSummary:
    def test_writes_describe_text(self, tmp_path: Path, sample_df: pd.DataFrame) -> None:
        path = tmp_path / "summary.txt"
        save_summary(sample_df, path)
        assert path.is_file()
        content = path.read_text(encoding="utf-8")
        # describe(include="all") output includes "count" and column names
        assert "count" in content
        assert "Rainfall(mm)" in content

    def test_creates_parent_directory(self, tmp_path: Path, sample_df: pd.DataFrame) -> None:
        path = tmp_path / "nested" / "summary.txt"
        save_summary(sample_df, path)
        assert path.is_file()
