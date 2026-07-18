"""
preprocessing.py — Data Loading, Cleaning, and Feature Engineering
====================================================================

Provides a complete data-preprocessing pipeline for the AQI Prediction
project: CSV ingestion, exploratory statistics, missing-value imputation,
outlier capping, feature engineering, encoding, scaling, and feature
selection.

Typical usage::

    from src.preprocessing import prepare_pipeline
    df_ready = prepare_pipeline("data/raw/city_day.csv")
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)

# ── Column Definitions ──────────────────────────────────────────────────────

POLLUTANT_COLS: List[str] = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene",
]

METEO_COLS: List[str] = ["Temperature", "Humidity", "Wind_Speed"]

TARGET_COL: str = "AQI"
BUCKET_COL: str = "AQI_Bucket"

REQUIRED_COLUMNS: List[str] = (
    ["City", "Date"] + POLLUTANT_COLS + METEO_COLS + [TARGET_COL, BUCKET_COL]
)

SEASON_MAP: Dict[int, str] = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}


# ── Data Loading ─────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """Load a CSV file, parse the *Date* column, and validate that all
    expected columns are present.

    Args:
        path: Filesystem path (absolute or relative) to the CSV file.

    Returns:
        A ``pd.DataFrame`` with *Date* parsed as ``datetime64``.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If required columns are missing from the file.
    """
    file_path = Path(path)
    if not file_path.exists():
        logger.error("File not found: %s", file_path)
        raise FileNotFoundError(f"Data file not found: {file_path}")

    try:
        df = pd.read_csv(file_path, parse_dates=["Date"])
        logger.info(
            "Loaded dataset from %s — shape: %s", file_path, df.shape
        )
    except Exception as exc:
        logger.error("Failed to read CSV at %s: %s", file_path, exc)
        raise

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        logger.error("Missing columns: %s", missing)
        raise ValueError(f"Missing required columns: {missing}")

    return df


# ── Exploratory Statistics ───────────────────────────────────────────────────

def explore_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a dictionary of exploratory statistics for quick inspection.

    Args:
        df: Input DataFrame (raw or partially processed).

    Returns:
        A dict containing:
            - **shape**: ``(rows, cols)``
            - **dtypes**: Column-dtype mapping.
            - **missing_pct**: Percentage of missing values per column.
            - **duplicates_count**: Number of fully duplicated rows.
            - **statistics**: Descriptive statistics (``DataFrame.describe``).
    """
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    duplicates_count = int(df.duplicated().sum())

    info: Dict[str, Any] = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_pct": missing_pct.to_dict(),
        "duplicates_count": duplicates_count,
        "statistics": df.describe(include="all").to_dict(),
    }

    logger.info(
        "Exploration complete — %d rows, %d cols, %d duplicates, "
        "%.1f%% avg missing",
        df.shape[0],
        df.shape[1],
        duplicates_count,
        missing_pct.mean(),
    )
    return info


# ── Cleaning ─────────────────────────────────────────────────────────────────

def _cap_outliers_iqr(
    series: pd.Series, factor: float = 1.5
) -> pd.Series:
    """Cap values outside *factor* × IQR to the fence boundaries."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return series.clip(lower=lower, upper=upper)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, remove duplicates, and treat outliers.

    Processing steps:
        1. Drop fully duplicated rows.
        2. Fill missing numeric values with column medians.
        3. Fill missing categorical values with column modes.
        4. Cap numeric outliers using 1.5 × IQR fencing.

    Args:
        df: Raw or semi-processed DataFrame.

    Returns:
        A cleaned copy of the DataFrame.
    """
    df = df.copy()
    initial_rows = len(df)

    # 1. Remove duplicates
    df.drop_duplicates(inplace=True)
    dropped = initial_rows - len(df)
    if dropped:
        logger.info("Dropped %d duplicate rows.", dropped)

    # 2. Impute missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.debug("Filled NaN in '%s' with median=%.4f", col, median_val)

    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            logger.debug("Filled NaN in '%s' with mode='%s'", col, mode_val)

    # 3. Outlier capping (numeric only, skip target)
    outlier_cols = [
        c for c in numeric_cols if c not in (TARGET_COL,)
    ]
    for col in outlier_cols:
        df[col] = _cap_outliers_iqr(df[col], factor=1.5)

    logger.info(
        "Cleaning complete — %d rows remaining, 0 missing values.",
        len(df),
    )
    return df


# ── Encoding ─────────────────────────────────────────────────────────────────

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode ``AQI_Bucket`` and drop *City* / *Date* columns.

    Args:
        df: DataFrame that still contains *AQI_Bucket* (and optionally
            *City* / *Date*).

    Returns:
        A copy with *AQI_Bucket* replaced by integer labels and *City*
        / *Date* removed.
    """
    df = df.copy()

    if BUCKET_COL in df.columns:
        le = LabelEncoder()
        df[BUCKET_COL] = le.fit_transform(df[BUCKET_COL].astype(str))
        logger.info(
            "Encoded '%s' — classes: %s",
            BUCKET_COL,
            list(le.classes_),
        )

    for col in ("City", "Date"):
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            logger.debug("Dropped column '%s'.", col)

    return df


# ── Feature Engineering ──────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal and ratio features from the raw DataFrame.

    New features:
        - **Month**, **Season**, **Day_of_Week** (from *Date*).
        - **PM2.5_PM10_Ratio** (PM2.5 / PM10).
        - **NO2_NOx_Ratio** (NO2 / NOx).

    The original *Date* column is dropped after extraction.

    Args:
        df: DataFrame that still contains a *Date* column.

    Returns:
        A copy with new engineered features and without *Date*.
    """
    df = df.copy()

    # Temporal features
    if "Date" in df.columns:
        dt = pd.to_datetime(df["Date"], errors="coerce")
        df["Month"] = dt.dt.month
        df["Season"] = dt.dt.month.map(SEASON_MAP)
        df["Day_of_Week"] = dt.dt.dayofweek  # 0=Monday … 6=Sunday

        # Encode Season as integer for modelling
        season_order = {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3}
        df["Season"] = df["Season"].map(season_order).astype(int)

        df.drop(columns=["Date"], inplace=True)
        logger.info("Extracted Month, Season, Day_of_Week from Date.")

    # Ratio features (guard against division-by-zero)
    if "PM2.5" in df.columns and "PM10" in df.columns:
        df["PM2.5_PM10_Ratio"] = np.where(
            df["PM10"] != 0, df["PM2.5"] / df["PM10"], 0.0
        )
        logger.debug("Created PM2.5_PM10_Ratio feature.")

    if "NO2" in df.columns and "NOx" in df.columns:
        df["NO2_NOx_Ratio"] = np.where(
            df["NOx"] != 0, df["NO2"] / df["NOx"], 0.0
        )
        logger.debug("Created NO2_NOx_Ratio feature.")

    return df


# ── Scaling ──────────────────────────────────────────────────────────────────

def scale_features(
    X_train: Union[pd.DataFrame, np.ndarray],
    X_test: Union[pd.DataFrame, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit a ``StandardScaler`` on the training set and transform both
    training and test sets.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.

    Returns:
        A tuple ``(X_train_scaled, X_test_scaled, scaler)``.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    logger.info(
        "Scaled features — train shape: %s, test shape: %s",
        X_train_scaled.shape,
        X_test_scaled.shape,
    )
    return X_train_scaled, X_test_scaled, scaler


def scale_features_transform(
    scaler: StandardScaler,
    X: Union[pd.DataFrame, np.ndarray],
) -> np.ndarray:
    """Transform new data using an already-fitted scaler.

    Args:
        scaler: A fitted ``StandardScaler`` instance.
        X: Feature matrix to transform.

    Returns:
        Scaled feature matrix as a NumPy array.
    """
    try:
        X_scaled: np.ndarray = scaler.transform(X)
        logger.debug("Transformed data with fitted scaler — shape: %s", X_scaled.shape)
        return X_scaled
    except Exception as exc:
        logger.error("Scaling transform failed: %s", exc)
        raise


# ── Feature Selection ────────────────────────────────────────────────────────

def select_features(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    k: int = 15,
) -> Tuple[np.ndarray, SelectKBest]:
    """Select the top-*k* features using mutual information regression.

    Args:
        X: Feature matrix.
        y: Target vector.
        k: Number of top features to select (default ``15``).

    Returns:
        A tuple ``(X_selected, selector)`` where *selector* is the fitted
        ``SelectKBest`` instance.
    """
    k = min(k, X.shape[1])
    selector = SelectKBest(score_func=mutual_info_regression, k=k)
    X_selected = selector.fit_transform(X, y)
    logger.info("Selected top %d features out of %d.", k, X.shape[1])
    return X_selected, selector


# ── Utility Helpers ──────────────────────────────────────────────────────────

def get_feature_columns() -> List[str]:
    """Return the list of expected feature column names after engineering.

    Returns:
        Ordered list of feature column names (pollutants + meteorological
        + engineered).
    """
    base = POLLUTANT_COLS + METEO_COLS
    engineered = [
        "Month", "Season", "Day_of_Week",
        "PM2.5_PM10_Ratio", "NO2_NOx_Ratio",
    ]
    return base + engineered


def save_processed(df: pd.DataFrame, path: str) -> None:
    """Persist a DataFrame to a CSV file.

    Args:
        df: DataFrame to save.
        path: Destination file path.

    Raises:
        IOError: If the file cannot be written.
    """
    try:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info("Saved processed data to %s (%d rows).", out, len(df))
    except Exception as exc:
        logger.error("Failed to save processed data: %s", exc)
        raise


# ── End-to-End Pipeline ─────────────────────────────────────────────────────

def prepare_pipeline(raw_path: str) -> pd.DataFrame:
    """Run the full preprocessing pipeline from raw CSV to model-ready
    DataFrame.

    Pipeline steps:
        1. ``load_data`` — ingest CSV.
        2. ``clean_data`` — impute, de-duplicate, cap outliers.
        3. ``engineer_features`` — temporal + ratio features.
        4. ``encode_features`` — label-encode categoricals, drop IDs.

    Args:
        raw_path: Path to the raw CSV file.

    Returns:
        A fully preprocessed DataFrame ready for train/test splitting.
    """
    logger.info("=" * 60)
    logger.info("Starting preprocessing pipeline …")
    logger.info("=" * 60)

    df = load_data(raw_path)
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)

    logger.info(
        "Pipeline complete — final shape: %s, columns: %s",
        df.shape,
        list(df.columns),
    )
    return df
