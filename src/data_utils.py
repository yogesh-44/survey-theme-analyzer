"""CSV validation, stratified sampling, and pandas-only analytics."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import IO, Any

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "response_id",
    "respondent_group",
    "question",
    "answer",
    "satisfaction",
)


class DataValidationError(ValueError):
    """Raised when an uploaded or sample CSV fails schema or content checks."""


def load_and_validate_csv(source: Path | str | BytesIO | IO[bytes]) -> pd.DataFrame:
    """Load a CSV file and validate required columns, row count, and field types."""
    try:
        if isinstance(source, (Path, str)):
            df = pd.read_csv(source, dtype={"response_id": str})
        else:
            raw = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
            if not raw or (isinstance(raw, bytes) and not raw.strip()):
                raise DataValidationError("The uploaded CSV file is empty.")
            text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else str(raw)
            if not text.strip():
                raise DataValidationError("The uploaded CSV file is empty.")
            df = pd.read_csv(StringIO(text), dtype={"response_id": str})
    except DataValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The CSV file has no headers or rows.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Could not parse CSV format: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError("File encoding is not valid UTF-8.") from exc
    except Exception as exc:
        raise DataValidationError(f"Failed to read CSV file: {exc}") from exc

    # Normalize accidental whitespace around header names
    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + ". Expected columns: "
            + ", ".join(REQUIRED_COLUMNS)
        )

    if df.empty:
        raise DataValidationError("The CSV file contains headers but 0 survey rows.")

    cleaned = df.copy()
    for text_col in ("response_id", "respondent_group", "question", "answer"):
        cleaned[text_col] = cleaned[text_col].fillna("").astype(str).str.strip()

    if (cleaned["response_id"] == "").any():
        raise DataValidationError("One or more rows are missing a 'response_id' value.")
    if cleaned["response_id"].duplicated().any():
        dups = cleaned.loc[cleaned["response_id"].duplicated(), "response_id"].tolist()[:5]
        raise DataValidationError(
            f"Duplicate response_id values detected (e.g. {', '.join(dups)}). "
            "Each response_id must be unique."
        )
    if (cleaned["respondent_group"] == "").any():
        raise DataValidationError("One or more rows are missing 'respondent_group'.")
    if (cleaned["answer"] == "").any():
        blank_count = int((cleaned["answer"] == "").sum())
        raise DataValidationError(
            f"{blank_count} row(s) have an empty 'answer'. Remove or fill blank answers before analyzing."
        )

    sat_numeric = pd.to_numeric(cleaned["satisfaction"], errors="coerce")
    if sat_numeric.isna().any():
        raise DataValidationError(
            "Column 'satisfaction' must contain numeric scores between 1 and 5."
        )
    if ((sat_numeric < 1) | (sat_numeric > 5)).any():
        raise DataValidationError(
            "Column 'satisfaction' contains values outside the valid 1–5 range."
        )

    cleaned["satisfaction"] = sat_numeric.round(2)
    return cleaned


def compute_overall_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level survey KPIs strictly with pandas."""
    total_responses = int(len(df))
    avg_satisfaction = round(float(df["satisfaction"].mean()), 2) if total_responses else 0.0
    median_satisfaction = round(float(df["satisfaction"].median()), 2) if total_responses else 0.0
    positive_pct = (
        round(float((df["satisfaction"] >= 4).mean() * 100), 1) if total_responses else 0.0
    )
    group_count = int(df["respondent_group"].nunique())
    return {
        "total_responses": total_responses,
        "avg_satisfaction": avg_satisfaction,
        "median_satisfaction": median_satisfaction,
        "positive_pct": positive_pct,
        "group_count": group_count,
    }


def compute_group_satisfaction(df: pd.DataFrame) -> pd.DataFrame:
    """Compute response counts and satisfaction averages per respondent group using pandas."""
    grouped = (
        df.groupby("respondent_group", dropna=False)
        .agg(
            response_count=("response_id", "count"),
            avg_satisfaction=("satisfaction", "mean"),
            min_satisfaction=("satisfaction", "min"),
            max_satisfaction=("satisfaction", "max"),
            positive_share_pct=("satisfaction", lambda s: (s >= 4).mean() * 100),
        )
        .reset_index()
        .sort_values(by="response_count", ascending=False)
    )
    grouped["avg_satisfaction"] = grouped["avg_satisfaction"].round(2)
    grouped["positive_share_pct"] = grouped["positive_share_pct"].round(1)
    return grouped


def build_stratified_sample(
    df: pd.DataFrame,
    sample_size: int = 36,
    seed: int = 42,
) -> pd.DataFrame:
    """Select a balanced sample across respondent groups using only question and answer columns."""
    target = min(sample_size, len(df))
    if target <= 0:
        return df[["question", "answer"]].iloc[0:0]

    groups = df["respondent_group"].unique().tolist()
    per_group = max(1, target // max(1, len(groups)))

    parts: list[pd.DataFrame] = []
    for grp in groups:
        grp_df = df[df["respondent_group"] == grp]
        take = min(per_group, len(grp_df))
        parts.append(grp_df.sample(n=take, random_state=seed))

    sampled = pd.concat(parts, ignore_index=False)
    if len(sampled) < target:
        remaining = df.drop(index=sampled.index)
        needed = min(target - len(sampled), len(remaining))
        if needed > 0:
            sampled = pd.concat(
                [sampled, remaining.sample(n=needed, random_state=seed)],
                ignore_index=False,
            )

    return sampled.head(target)[["question", "answer"]].reset_index(drop=True)


def verify_assignment_completeness(
    df: pd.DataFrame,
    approved_themes: list[str],
    theme_col: str = "assigned_theme",
) -> dict[str, Any]:
    """Verify Critical AI Rule: every uploaded row has exactly one valid theme or 'Other'."""
    total_rows = int(len(df))
    if theme_col not in df.columns:
        return {
            "is_valid": False,
            "total_rows": total_rows,
            "assigned_rows": 0,
            "invalid_themes": [],
            "other_count": 0,
        }

    allowed = set(approved_themes) | {"Other"}
    series = df[theme_col].fillna("").astype(str).str.strip()
    non_empty = series != ""
    in_allowed = series.isin(allowed)
    invalid_values = sorted(series[~in_allowed & non_empty].unique().tolist())

    assigned_rows = int((non_empty & in_allowed).sum())
    other_count = int((series == "Other").sum())
    is_valid = (assigned_rows == total_rows) and (total_rows > 0) and (len(invalid_values) == 0)

    return {
        "is_valid": is_valid,
        "total_rows": total_rows,
        "assigned_rows": assigned_rows,
        "invalid_themes": invalid_values,
        "other_count": other_count,
    }


def compute_theme_summary(df: pd.DataFrame, theme_col: str = "assigned_theme") -> pd.DataFrame:
    """Compute theme counts, share %, and avg satisfaction strictly via pandas."""
    total = len(df)
    summary = (
        df.groupby(theme_col, dropna=False)
        .agg(
            response_count=("response_id", "count"),
            avg_satisfaction=("satisfaction", "mean"),
            positive_share_pct=("satisfaction", lambda s: (s >= 4).mean() * 100),
        )
        .reset_index()
        .rename(columns={theme_col: "theme"})
        .sort_values(by=["response_count", "avg_satisfaction"], ascending=[False, False])
    )
    summary["share_pct"] = ((summary["response_count"] / total) * 100).round(1) if total else 0.0
    summary["avg_satisfaction"] = summary["avg_satisfaction"].round(2)
    summary["positive_share_pct"] = summary["positive_share_pct"].round(1)
    return summary[["theme", "response_count", "share_pct", "avg_satisfaction", "positive_share_pct"]]


def compute_theme_by_group(df: pd.DataFrame, theme_col: str = "assigned_theme") -> pd.DataFrame:
    """Compute theme frequency and avg satisfaction broken down by respondent group using pandas."""
    grouped = (
        df.groupby([theme_col, "respondent_group"], dropna=False)
        .agg(
            response_count=("response_id", "count"),
            avg_satisfaction=("satisfaction", "mean"),
        )
        .reset_index()
        .rename(columns={theme_col: "theme"})
    )
    grouped["avg_satisfaction"] = grouped["avg_satisfaction"].round(2)
    return grouped


def collect_candidate_quotes(
    df: pd.DataFrame,
    max_per_theme: int = 5,
    theme_col: str = "assigned_theme",
    answer_col: str = "redacted_answer",
) -> dict[str, list[str]]:
    """Select representative candidate answers per theme without sending the full dataset."""
    col = answer_col if answer_col in df.columns else "answer"
    quotes_by_theme: dict[str, list[str]] = {}

    for theme, sub_df in df.groupby(theme_col, sort=False):
        # Prefer informative multi-word answers (length >= 25 chars) when available
        informative = sub_df[sub_df[col].str.len() >= 25]
        pool = informative if not informative.empty else sub_df
        # Sample evenly across satisfaction range (highest & lowest) for balanced quotes
        ordered = pool.sort_values(by=["satisfaction", "response_id"], ascending=[True, True])
        if len(ordered) <= max_per_theme:
            chosen = ordered[col].tolist()
        else:
            indices = [int(i * (len(ordered) - 1) / (max_per_theme - 1)) for i in range(max_per_theme)]
            chosen = ordered.iloc[indices][col].tolist()
        quotes_by_theme[str(theme)] = chosen

    return quotes_by_theme


def filter_responses(
    df: pd.DataFrame,
    groups: list[str] | None = None,
    themes: list[str] | None = None,
    satisfaction_range: tuple[float, float] = (1.0, 5.0),
    search_query: str = "",
) -> pd.DataFrame:
    """Filter the theme-tagged DataFrame using pandas boolean indexing."""
    filtered = df.copy()
    if groups:
        filtered = filtered[filtered["respondent_group"].isin(groups)]
    if themes and "assigned_theme" in filtered.columns:
        filtered = filtered[filtered["assigned_theme"].isin(themes)]

    low, high = satisfaction_range
    filtered = filtered[(filtered["satisfaction"] >= low) & (filtered["satisfaction"] <= high)]

    if search_query.strip():
        q = search_query.strip()
        mask = (
            filtered["answer"].str.contains(q, case=False, na=False)
            | filtered["question"].str.contains(q, case=False, na=False)
            | filtered["response_id"].str.contains(q, case=False, na=False)
        )
        filtered = filtered[mask]

    return filtered
