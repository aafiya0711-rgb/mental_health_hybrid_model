"""Data ingestion, validation, and unified cleaning for supervised & unsupervised pipelines."""

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    NUMERIC_COLS,
    RAW_DATA_PATH,
    REQUIRED_COLUMNS,
    STRESS_MAP,
    TARGET_COL,
    TOP_N_COUNTRIES,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset and validate required columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    logger.info("Loaded raw dataset from %s with shape %s", path, df.shape)
    return df


def clean_dataset(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Apply consistent cleaning shared across supervised and unsupervised pipelines.

    - Deduplicates rows (training only)
    - Coerces numeric columns safely
    - Fixes impossible negative Physical_Activity_Hours by clipping to 0
    - Ensures Stress_Level_Ordinal exists for clustering/analysis
    - Drops rows with missing target during training
    """
    cleaned = df.copy()

    if is_training:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        removed = before - len(cleaned)
        if removed > 0:
            logger.info("Removed %d duplicate rows", removed)

    numeric_to_coerce = list(NUMERIC_COLS)
    if TARGET_COL in cleaned.columns:
        numeric_to_coerce.append(TARGET_COL)

    for col in numeric_to_coerce:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "Physical_Activity_Hours" in cleaned.columns:
        neg_count = int((cleaned["Physical_Activity_Hours"] < 0).sum())
        if neg_count > 0:
            logger.info("Clipping %d negative Physical_Activity_Hours values to 0", neg_count)
        cleaned["Physical_Activity_Hours"] = cleaned["Physical_Activity_Hours"].clip(lower=0.0)

    # Median impute any stray NaNs in numeric feature columns during training
    for col in NUMERIC_COLS:
        if col in cleaned.columns and cleaned[col].isna().any():
            median_val = float(cleaned[col].median())
            cleaned[col] = cleaned[col].fillna(median_val)

    if "Stress_Level" in cleaned.columns:
        cleaned["Stress_Level_Ordinal"] = cleaned["Stress_Level"].map(STRESS_MAP)
        if cleaned["Stress_Level_Ordinal"].isna().any():
            logger.warning("Unknown Stress_Level values encountered; defaulting to Medium (1)")
            cleaned["Stress_Level_Ordinal"] = cleaned["Stress_Level_Ordinal"].fillna(1).astype(int)
        else:
            cleaned["Stress_Level_Ordinal"] = cleaned["Stress_Level_Ordinal"].astype(int)

    if is_training and TARGET_COL in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    return cleaned


def get_top_countries(series: pd.Series, top_n: int = TOP_N_COUNTRIES) -> List[str]:
    """Return top-N country names, always including 'Other' as the fallback category."""
    top = series.astype(str).value_counts().index[:top_n].tolist()
    if "Other" not in top:
        top.append("Other")
    return sorted([c for c in top if c != "Other"]) + ["Other"]


def group_countries(series: pd.Series, top_countries: Sequence[str]) -> pd.Series:
    """Map countries outside `top_countries` to 'Other'."""
    allowed = set(top_countries)
    return series.astype(str).apply(lambda c: c if c in allowed else "Other")


def extract_category_options(df: pd.DataFrame, top_countries: Sequence[str]) -> dict:
    """Extract sorted unique values for UI dropdowns so the app never hardcodes stale options."""
    return {
        "Gender": sorted(df["Gender"].dropna().astype(str).unique().tolist()),
        "Country": list(top_countries),
        "Academic_Level": sorted(df["Academic_Level"].dropna().astype(str).unique().tolist()),
        "Most_Used_Platform": sorted(df["Most_Used_Platform"].dropna().astype(str).unique().tolist()),
        "Purpose_Of_Use": sorted(df["Purpose_Of_Use"].dropna().astype(str).unique().tolist()),
        "Stress_Level": list(STRESS_MAP.keys()),
    }


def load_and_prepare_data(path: Path = RAW_DATA_PATH) -> Tuple[pd.DataFrame, List[str]]:
    """Convenience helper returning a cleaned dataset and the top-country list."""
    raw = load_raw_data(path)
    cleaned = clean_dataset(raw, is_training=True)
    top_countries = get_top_countries(cleaned["Country"])
    return cleaned, top_countries
