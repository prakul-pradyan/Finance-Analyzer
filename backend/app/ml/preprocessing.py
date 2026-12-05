"""
Cleaning, parsing and feature engineering.

Conventions (same as v1): positive amount = expense, negative amount = income.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "amount"}
TEMPORAL_FEATURES = ["abs_amount", "weekday", "month", "is_weekend", "day_of_month"]


@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    dropped_bad_amount: int = 0
    dropped_bad_date: int = 0
    dropped_duplicates: int = 0
    dropped_zero: int = 0
    warnings: list[str] = field(default_factory=list)


def parse_amount(value) -> float | None:
    """Accept '1,200.50', '$12', '(45.00)' (accounting negative), '-3' or plain numbers."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace("$", "").replace(",", "").replace(" ", "")
    try:
        num = float(s)
    except ValueError:
        return None
    return -num if negative else num


def _clean_category(value) -> str | None:
    """Blank cells, NaN and whitespace all mean 'no category'. str(NaN) must never become a label."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    return s or None


# Column names that common bank exports use for each field, most specific first.
COLUMN_ALIASES: dict[str, list[str]] = {
    "date": ["date", "transaction date", "trans date", "posted date", "posting date", "value date",
             "booking date", "completed date", "time"],
    "amount": ["amount", "transaction amount", "amount (usd)", "amount usd", "amt", "value", "debit amount"],
    "description": ["description", "memo", "details", "payee", "merchant", "narrative", "transaction description",
                    "particulars", "name"],
    "category": ["category", "transaction category", "type", "class"],
}


def map_columns(columns: list[str], overrides: dict[str, str] | None = None) -> dict[str, str]:
    """
    Map canonical field names (date, amount, description, category) to the file's own
    column names. `overrides` maps canonical -> file column and wins over the aliases.
    Raises ValueError if a required field cannot be found.
    """
    lookup = {c.lower().strip(): c for c in columns}
    mapping: dict[str, str] = {}
    for field_name, aliases in COLUMN_ALIASES.items():
        if overrides and overrides.get(field_name):
            wanted = overrides[field_name].lower().strip()
            if wanted not in lookup:
                raise ValueError(f"The mapping names column '{overrides[field_name]}' for {field_name}, but the file has no such column.")
            mapping[field_name] = lookup[wanted]
            continue
        for alias in aliases:
            if alias in lookup:
                mapping[field_name] = lookup[alias]
                break
    missing = REQUIRED_COLUMNS - set(mapping)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {sorted(missing)}. Name the columns date and amount, "
            "or choose them in the column mapping."
        )
    return mapping


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename mapped columns to the canonical names used by the pipeline."""
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()
    source_for = {src.lower().strip(): canon for canon, src in mapping.items()}
    # Drop any column that already carries a canonical name but is not the chosen source,
    # so the rename cannot create duplicate column names.
    keep_sources = {src.lower().strip() for src in mapping.values()}
    drop = [c for c in df.columns if c in COLUMN_ALIASES and c not in keep_sources]
    df = df.drop(columns=drop)
    return df.rename(columns={c: source_for[c] for c in df.columns if c in source_for})


def validate_columns(columns: list[str]) -> None:
    missing = REQUIRED_COLUMNS - set(columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")


def clean_data(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()
    validate_columns(list(df.columns))

    # Amount: coerce to a number, count what could not be read.
    df["amount"] = df["amount"].map(parse_amount)
    bad_amount = df["amount"].isna()
    report.dropped_bad_amount = int(bad_amount.sum())
    df = df[~bad_amount]

    before = len(df)
    df = df.drop_duplicates()
    report.dropped_duplicates = before - len(df)

    if "description" in df.columns:
        df["description"] = df["description"].fillna("").astype(str).str.strip()
    else:
        df["description"] = ""
    if "category" in df.columns:
        df["category"] = df["category"].map(_clean_category)
    else:
        df["category"] = None

    zero = df["amount"] == 0
    report.dropped_zero = int(zero.sum())
    df = df[~zero]
    return df.reset_index(drop=True)


def parse_dates(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    parsed = pd.to_datetime(df["date"], format="mixed", dayfirst=False, errors="coerce")
    bad = parsed.isna()
    report.dropped_bad_date = int(bad.sum())
    df = df.assign(date=parsed)[~bad]
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["weekday"] = df["date"].dt.weekday
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)
    df["day_of_month"] = df["date"].dt.day
    df["quarter"] = df["date"].dt.quarter
    df["abs_amount"] = df["amount"].abs()
    return df


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    report = CleaningReport(rows_in=len(df))
    df = clean_data(df, report)
    df = parse_dates(df, report)
    df = engineer_features(df)
    report.rows_out = len(df)
    if report.dropped_bad_amount:
        report.warnings.append(f"{report.dropped_bad_amount} rows had an unreadable amount and were skipped.")
    if report.dropped_bad_date:
        report.warnings.append(f"{report.dropped_bad_date} rows had an unreadable date and were skipped.")
    return df, report


def temporal_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([df[c].to_numpy(dtype=float) for c in TEMPORAL_FEATURES])


def daily_expense_series(df: pd.DataFrame) -> pd.Series:
    """Total expense per calendar day, with zero-spend days filled in."""
    expenses = df[df["amount"] > 0]
    if expenses.empty:
        return pd.Series(dtype=float)
    daily = expenses.groupby(expenses["date"].dt.normalize())["amount"].sum()
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full, fill_value=0.0).astype(float)
