"""Unit tests for :mod:`rainfall_cleaner.cleaning`."""
from __future__ import annotations

import pandas as pd
import pytest

from rainfall_cleaner.cleaning import (
    clean_rainfall,
    clean_text_columns,
    deduplicate,
    normalize_numeric,
    parse_dates,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def messy_rows() -> list[dict]:
    """The same seven messy rows used by the source notebook."""
    return [
        {"Date": "2024-01-01", "Rainfall(mm)": " 12.5 ", "Region": "North", "Note": "ok"},
        {"Date": "01/02/2024", "Rainfall(mm)": "NaN", "Region": "south", "Note": "error"},
        {"Date": "2024/01/03", "Rainfall(mm)": "15.0", "Region": "EAST", "Note": "ok"},
        {"Date": "", "Rainfall(mm)": "", "Region": "West", "Note": "missing"},
        {"Date": "2024-01-05", "Rainfall(mm)": "20,3", "Region": "north", "Note": "ok"},
        {"Date": "junk_row", "Rainfall(mm)": "junk_value", "Region": "??", "Note": "not needed"},
        {"Date": "2024-01-05", "Rainfall(mm)": "20,3", "Region": "north", "Note": "ok"},
    ]


@pytest.fixture
def messy_df(messy_rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(messy_rows)


# ---------------------------------------------------------------------------
# clean_text_columns
# ---------------------------------------------------------------------------
class TestCleanTextColumns:
    def test_strips_whitespace_on_all_object_columns(self) -> None:
        df = pd.DataFrame({"Region": [" North ", "south"], "Note": [" ok", "err "]})
        out = clean_text_columns(df)
        assert out["Region"].tolist() == ["North", "South"]
        assert out["Note"].tolist() == ["ok", "err"]

    def test_title_cases_region(self) -> None:
        df = pd.DataFrame({"Region": ["north", "SOUTH", "eAsT", "West"]})
        out = clean_text_columns(df)
        assert out["Region"].tolist() == ["North", "South", "East", "West"]

    def test_returns_copy_not_mutates_input(self, messy_df: pd.DataFrame) -> None:
        before = messy_df.copy()
        _ = clean_text_columns(messy_df)
        pd.testing.assert_frame_equal(messy_df, before)

    def test_no_region_column_still_strips_other_text(self) -> None:
        df = pd.DataFrame({"Note": [" hi ", " there"]})
        out = clean_text_columns(df)
        assert out["Note"].tolist() == ["hi", "there"]


# ---------------------------------------------------------------------------
# parse_dates
# ---------------------------------------------------------------------------
class TestParseDates:
    def test_invalid_dates_become_nat_and_are_dropped(self) -> None:
        df = pd.DataFrame({"Date": ["2024-01-01", "", "junk_row", "2024-01-05"]})
        out = parse_dates(df, col="Date")
        assert "Date_parsed" in out.columns
        assert len(out) == 2
        assert out["Date_parsed"].notna().all()

    def test_adds_parsed_column_with_datetime_dtype(self) -> None:
        df = pd.DataFrame({"Date": ["2024-01-01", "2024-01-02"]})
        out = parse_dates(df, col="Date")
        assert pd.api.types.is_datetime64_any_dtype(out["Date_parsed"])

    def test_does_not_mutate_input(self) -> None:
        df = pd.DataFrame({"Date": ["2024-01-01", "junk"]})
        before = df.copy()
        _ = parse_dates(df, col="Date")
        pd.testing.assert_frame_equal(df, before)

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame({"NotDate": ["2024-01-01"]})
        with pytest.raises(KeyError):
            parse_dates(df, col="Date")

    def test_custom_parsed_col_name(self) -> None:
        df = pd.DataFrame({"d": ["2024-01-01", "junk"]})
        out = parse_dates(df, col="d", parsed_col="d_dt")
        assert "d_dt" in out.columns
        assert len(out) == 1


# ---------------------------------------------------------------------------
# normalize_numeric
# ---------------------------------------------------------------------------
class TestNormalizeNumeric:
    def test_comma_to_dot_conversion(self) -> None:
        df = pd.DataFrame({"Rainfall(mm)": ["20,3", "15,5", "12.5"]})
        out = normalize_numeric(df, col="Rainfall(mm)")
        assert out["Rainfall_norm"].tolist() == [20.3, 15.5, 12.5]

    def test_strips_whitespace(self) -> None:
        df = pd.DataFrame({"Rainfall(mm)": [" 12.5 ", "  20,3 "]})
        out = normalize_numeric(df, col="Rainfall(mm)")
        assert out["Rainfall_norm"].tolist() == [12.5, 20.3]

    def test_nan_imputed_with_median(self) -> None:
        df = pd.DataFrame({"Rainfall(mm)": ["10", "20", "30", "junk", ""]})
        out = normalize_numeric(df, col="Rainfall(mm)")
        # median of [10, 20, 30] is 20.0
        assert out["Rainfall_norm"].iloc[3] == 20.0
        assert out["Rainfall_norm"].iloc[4] == 20.0
        assert out["Rainfall_norm"].notna().all()

    def test_default_output_col_for_rainfall(self) -> None:
        df = pd.DataFrame({"Rainfall(mm)": ["10"]})
        out = normalize_numeric(df, col="Rainfall(mm)")
        assert "Rainfall_norm" in out.columns

    def test_default_output_col_for_other_column(self) -> None:
        df = pd.DataFrame({"x": ["1,5"]})
        out = normalize_numeric(df, col="x")
        assert "x_norm" in out.columns

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame({"other": ["1"]})
        with pytest.raises(KeyError):
            normalize_numeric(df, col="Rainfall(mm)")

    def test_does_not_mutate_input(self) -> None:
        df = pd.DataFrame({"Rainfall(mm)": ["10,5"]})
        before = df.copy()
        _ = normalize_numeric(df, col="Rainfall(mm)")
        pd.testing.assert_frame_equal(df, before)


# ---------------------------------------------------------------------------
# deduplicate
# ---------------------------------------------------------------------------
class TestDeduplicate:
    def test_removes_duplicate_rows(self) -> None:
        df = pd.DataFrame(
            {
                "Date_parsed": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
                "Region": ["North", "North", "South"],
                "Rainfall_norm": [10.0, 10.0, 12.0],
            }
        )
        out = deduplicate(df, subset=("Date_parsed", "Region"))
        assert len(out) == 2
        assert list(out.columns) == ["Date", "Region", "Rainfall(mm)"]

    def test_renames_intermediate_columns_back(self) -> None:
        df = pd.DataFrame(
            {
                "Date_parsed": pd.to_datetime(["2024-01-01"]),
                "Region": ["North"],
                "Rainfall_norm": [12.5],
            }
        )
        out = deduplicate(df)
        assert set(out.columns) == {"Date", "Region", "Rainfall(mm)"}

    def test_sorts_by_date_then_region(self) -> None:
        df = pd.DataFrame(
            {
                "Date_parsed": pd.to_datetime(
                    ["2024-01-05", "2024-01-01", "2024-01-03"]
                ),
                "Region": ["South", "North", "East"],
                "Rainfall_norm": [1.0, 2.0, 3.0],
            }
        )
        out = deduplicate(df)
        assert out["Date"].tolist() == pd.to_datetime(
            ["2024-01-01", "2024-01-03", "2024-01-05"]
        ).tolist()

    def test_resets_index(self) -> None:
        df = pd.DataFrame(
            {
                "Date_parsed": pd.to_datetime(["2024-01-05", "2024-01-01"]),
                "Region": ["North", "South"],
                "Rainfall_norm": [1.0, 2.0],
            },
            index=[10, 20],
        )
        out = deduplicate(df)
        assert out.index.tolist() == [0, 1]


# ---------------------------------------------------------------------------
# clean_rainfall (integration)
# ---------------------------------------------------------------------------
class TestCleanRainfall:
    def test_end_to_end_pipeline(self, tmp_path, messy_df: pd.DataFrame) -> None:
        input_csv = tmp_path / "messy.csv"
        messy_df.to_csv(input_csv, index=False)
        out_dir = tmp_path / "out"

        result = clean_rainfall(input_csv, out_dir)

        # Cleaned schema
        assert list(result.columns) == ["Date", "Region", "Rainfall(mm)"]
        # No NaT and no NaN
        assert result["Date"].notna().all()
        assert result["Rainfall(mm)"].notna().all()
        # Duplicates removed: (2024-01-05, North) appears once.
        keys = list(zip(result["Date"].astype(str), result["Region"]))
        assert len(keys) == len(set(keys))
        # Region values are title-cased.
        for r in result["Region"]:
            assert r == r.title()
        # Output files exist
        assert (out_dir / "cleaned_rainfall.csv").is_file()
        assert (out_dir / "summary.txt").is_file()
        assert (out_dir / "quick_plot.png").is_file()

    def test_pipeline_make_plot_false_skips_png(
        self, tmp_path, messy_df: pd.DataFrame
    ) -> None:
        input_csv = tmp_path / "messy.csv"
        messy_df.to_csv(input_csv, index=False)
        out_dir = tmp_path / "out"
        clean_rainfall(input_csv, out_dir, make_plot=False)
        assert not (out_dir / "quick_plot.png").exists()
        assert (out_dir / "cleaned_rainfall.csv").is_file()

    def test_pipeline_creates_output_dir(self, tmp_path, messy_df: pd.DataFrame) -> None:
        input_csv = tmp_path / "messy.csv"
        messy_df.to_csv(input_csv, index=False)
        out_dir = tmp_path / "nested" / "out"
        assert not out_dir.exists()
        clean_rainfall(input_csv, out_dir, make_plot=False)
        assert out_dir.is_dir()
