"""
Train and persist the AQI prediction model used by the Streamlit dashboard.

This script intentionally trains on the 15 features exposed in app/app.py so
single and batch predictions can use the saved artifacts directly.

Usage:
    python scripts/train_model.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "air_quality.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "air_quality_model_ready.csv"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"

FEATURE_NAMES = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
    "Temperature",
    "Humidity",
    "Wind_Speed",
]
TARGET = "AQI"

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def ensure_raw_data() -> None:
    """Generate the synthetic raw dataset if it does not already exist."""
    if RAW_DATA_PATH.exists():
        logger.info("Using existing raw dataset: %s", RAW_DATA_PATH)
        return

    sys.path.insert(0, str(PROJECT_ROOT / "data"))
    from generate_dataset import main as generate_dataset

    logger.info("Raw dataset not found. Generating it now...")
    generate_dataset()


def load_model_ready_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load, clean, and return feature matrix and target vector."""
    df = pd.read_csv(RAW_DATA_PATH)

    required = set(FEATURE_NAMES + [TARGET])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Raw dataset is missing required columns: {missing}")

    df = df[FEATURE_NAMES + [TARGET]].copy()
    df = df.dropna(subset=[TARGET])

    for col in FEATURE_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df = df.drop_duplicates().reset_index(drop=True)

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info("Saved model-ready data: %s (%s rows)", PROCESSED_DATA_PATH, f"{len(df):,}")

    return df[FEATURE_NAMES], df[TARGET]


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Return standard regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main() -> None:
    ensure_raw_data()
    X, y = load_model_ready_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=160, random_state=42, n_jobs=-1, max_depth=24
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=160, random_state=42, n_jobs=-1, max_depth=24
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }

    results: dict[str, dict[str, float | str]] = {}
    best_name = ""
    best_model = None
    best_r2 = -float("inf")

    for name, model in models.items():
        logger.info("Training %s...", name)
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        metrics = regression_metrics(y_test, preds)
        results[name] = metrics
        logger.info("%s metrics: %s", name, metrics)

        if metrics["r2"] > best_r2:
            best_r2 = metrics["r2"]
            best_name = name
            best_model = model

    if best_model is None:
        raise RuntimeError("No model was trained successfully.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(FEATURE_NAMES, MODELS_DIR / "feature_names.pkl")

    report = {
        "best_model": best_name,
        "features": FEATURE_NAMES,
        "test_rows": int(len(y_test)),
        "models": results,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Best model: %s (R2=%s)", best_name, best_r2)
    logger.info("Saved model artifacts in %s", MODELS_DIR)
    logger.info("Saved metrics report: %s", METRICS_PATH)


if __name__ == "__main__":
    main()
