# rainfall-cleaner

A production-ready Python package for cleaning messy rainfall CSV data. It is
the packaged refactor of a single-notebook data-science exercise into a typed,
tested, and documented module suitable for use in pipelines, services, and
notebooks alike.

## Features

- **Typed, testable building blocks** — strip text, parse dates safely, normalize
  numeric strings (comma decimals, junk values), deduplicate, and tidy in
  independent functions.
- **One-call pipeline** — `clean_rainfall(input_path, output_dir)` runs the
  full load → clean → save flow and returns the cleaned DataFrame.
- **Headless plotting** — the matplotlib `Agg` backend is used so plots can be
  generated in CI, servers, and tests without a display.
- **No hardcoded paths** — every path is a `pathlib.Path` argument; everything
  is relative to the caller.
- **Logging instead of `print`** — operational messages go through the standard
  library `logging` module.

## Installation

The package targets Python 3.9+ and uses standard `pyproject.toml` packaging.

```bash
# from a clone of the repository
python -m venv .venv
source .venv/bin/activate
pip install -e .

# include test dependencies
pip install -e ".[dev]"
```

## Quickstart

```python
from pathlib import Path
from rainfall_cleaner import clean_rainfall

cleaned = clean_rainfall(
    input_path=Path("data/messy_rainfall.csv"),
    output_dir=Path("results"),
)
print(cleaned.head())
```

Running this writes three files into `output_dir`:

| File | Contents |
|------|----------|
| `cleaned_rainfall.csv` | Tidy `Date`, `Region`, `Rainfall(mm)` rows. |
| `summary.txt` | `df.describe(include="all")` output. |
| `quick_plot.png` | Per-region rainfall line plot (pass `make_plot=False` to skip). |

## API reference

All names below are re-exported from the top-level `rainfall_cleaner` package.

### `cleaning`

- `clean_text_columns(df) -> DataFrame` — strip whitespace from all object
  columns and title-case the `Region` column when present.
- `parse_dates(df, col="Date", parsed_col="Date_parsed") -> DataFrame` — add a
  parsed datetime column with `pd.to_datetime(errors="coerce")` and drop rows
  where the parse failed.
- `normalize_numeric(df, col="Rainfall(mm)", output_col=None) -> DataFrame` —
  replace commas with dots, strip spaces, coerce to float, and fill `NaN`
  values with the column median.
- `deduplicate(df, subset=("Date_parsed", "Region"), ...) -> DataFrame` — drop
  duplicate rows, keep the tidy columns, rename intermediates back, and sort.
- `clean_rainfall(input_path, output_dir, *, date_col="Date", rainfall_col="Rainfall(mm)", make_plot=True) -> DataFrame`
  — the end-to-end pipeline.

### `io`

- `load_raw(path) -> DataFrame` — read a raw CSV without any coercion.
- `save_cleaned(df, path) -> Path` — write the cleaned DataFrame as CSV
  (without the index). Creates parent directories as needed.
- `save_summary(df, path) -> Path` — write a descriptive summary text file.

### `plotting`

- `plot_rainfall(df, path, *, figsize=(7, 4), dpi=160, title=...) -> Path` —
  draw a per-region rainfall line plot and save it as a PNG.

## Running the tests

```bash
.venv/bin/python -m pytest tests/ -v
```

## License

MIT. See [`LICENSE`](LICENSE).
