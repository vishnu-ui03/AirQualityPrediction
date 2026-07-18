"""
prediction.py — AQI Prediction, Classification, and Advisory Utilities
========================================================================

Provides inference functions for single-sample and batch AQI prediction,
AQI-to-bucket classification, colour coding, and health-advisory text.

Typical usage::

    from src.prediction import predict_aqi, classify_aqi, get_aqi_color
    aqi_value = predict_aqi(model, scaler, feature_names, sensor_dict)
    bucket    = classify_aqi(aqi_value)
    colour    = get_aqi_color(bucket)
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)

# ── AQI Classification Thresholds ───────────────────────────────────────────

AQI_BUCKETS: List[Dict[str, Any]] = [
    {"label": "Good",          "lower": 0,   "upper": 50},
    {"label": "Satisfactory",  "lower": 51,  "upper": 100},
    {"label": "Moderate",      "lower": 101, "upper": 200},
    {"label": "Poor",          "lower": 201, "upper": 300},
    {"label": "Very Poor",     "lower": 301, "upper": 400},
    {"label": "Severe",        "lower": 401, "upper": float("inf")},
]

AQI_COLORS: Dict[str, str] = {
    "Good":         "#009966",
    "Satisfactory": "#58bc5e",
    "Moderate":     "#ffde33",
    "Poor":         "#ff9933",
    "Very Poor":    "#cc0033",
    "Severe":       "#7e0023",
}

AQI_DESCRIPTIONS: Dict[str, str] = {
    "Good": (
        "Air quality is satisfactory, and air pollution poses little or "
        "no risk. Enjoy outdoor activities as usual."
    ),
    "Satisfactory": (
        "Air quality is acceptable. However, there may be a risk for "
        "some people who are unusually sensitive to air pollution."
    ),
    "Moderate": (
        "Members of sensitive groups may experience health effects. "
        "The general public is less likely to be affected. Limit "
        "prolonged outdoor exertion."
    ),
    "Poor": (
        "Health alert: The risk of health effects is increased for "
        "everyone. People with heart or lung disease, older adults, "
        "and children should reduce prolonged or heavy exertion."
    ),
    "Very Poor": (
        "Health warning of emergency conditions. Everyone may "
        "experience more serious health effects. Avoid all outdoor "
        "physical activities."
    ),
    "Severe": (
        "Hazardous. Health alert: everyone may experience serious "
        "health effects. Everyone should avoid all outdoor exertion "
        "and stay indoors with air filtration if possible."
    ),
}


# ── Model Loading ────────────────────────────────────────────────────────────

def load_model(path: str) -> Any:
    """Load a model persisted with ``joblib``.

    Args:
        path: Path to the serialized model file.

    Returns:
        The deserialized model object.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        logger.error("Model file not found: %s", file_path)
        raise FileNotFoundError(f"Model file not found: {file_path}")

    try:
        model = joblib.load(file_path)
        logger.info("Loaded model from %s", file_path)
        return model
    except Exception as exc:
        logger.error("Failed to load model from %s: %s", file_path, exc)
        raise


# ── Single Prediction ────────────────────────────────────────────────────────

def predict_aqi(
    model: Any,
    scaler: Any,
    feature_names: List[str],
    input_dict: Dict[str, float],
) -> float:
    """Predict AQI for a single observation given as a dict of features.

    The function constructs a one-row DataFrame from *input_dict*, scales
    it using *scaler*, and returns the model's predicted AQI value.

    Args:
        model: A fitted regression model.
        scaler: A fitted ``StandardScaler`` (or compatible transformer).
        feature_names: Ordered list of expected feature column names.
        input_dict: Mapping of feature name → numeric value.  Missing
            keys are filled with ``0.0``.

    Returns:
        Predicted AQI as a Python float.

    Raises:
        ValueError: If *input_dict* is empty.
    """
    if not input_dict:
        raise ValueError("input_dict must contain at least one feature value.")

    # Build single-row DataFrame aligned to expected feature order
    row = {feat: input_dict.get(feat, 0.0) for feat in feature_names}
    df = pd.DataFrame([row], columns=feature_names)

    try:
        X_scaled = scaler.transform(df)
        prediction = float(model.predict(X_scaled)[0])
        logger.info("Predicted AQI = %.2f", prediction)
        return prediction
    except Exception as exc:
        logger.error("Prediction failed: %s", exc)
        raise


# ── Classification ───────────────────────────────────────────────────────────

def classify_aqi(value: float) -> str:
    """Map a numeric AQI value to its categorical bucket.

    Bucket ranges:
        - Good: 0 – 50
        - Satisfactory: 51 – 100
        - Moderate: 101 – 200
        - Poor: 201 – 300
        - Very Poor: 301 – 400
        - Severe: 401+

    Args:
        value: Numeric AQI value (may be a model prediction).

    Returns:
        Category label as a string.
    """
    value = max(0.0, float(value))  # clamp negatives to 0

    for bucket in AQI_BUCKETS:
        if bucket["lower"] <= value <= bucket["upper"]:
            logger.debug("AQI %.2f → %s", value, bucket["label"])
            return bucket["label"]

    # Fallback (should not reach here)
    return "Severe"


# ── Colour Coding ────────────────────────────────────────────────────────────

def get_aqi_color(category: str) -> str:
    """Return the hex colour associated with an AQI category.

    Args:
        category: One of *Good*, *Satisfactory*, *Moderate*, *Poor*,
            *Very Poor*, *Severe*.

    Returns:
        Hex colour string (e.g. ``"#009966"``).  Falls back to grey
        (``"#999999"``) for unknown categories.
    """
    color = AQI_COLORS.get(category, "#999999")
    if category not in AQI_COLORS:
        logger.warning("Unknown AQI category '%s'; returning default grey.", category)
    return color


# ── Batch Prediction ─────────────────────────────────────────────────────────

def batch_predict(
    model: Any,
    scaler: Any,
    feature_names: List[str],
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Predict AQI for every row in a DataFrame and append results.

    Two new columns are added:
        - **AQI_Predicted**: Numeric AQI prediction.
        - **AQI_Category**: Categorical bucket derived from the prediction.

    Args:
        model: A fitted regression model.
        scaler: A fitted scaler/transformer.
        feature_names: Ordered list of expected feature column names.
        df: DataFrame containing all required features.

    Returns:
        A copy of *df* with prediction columns appended.
    """
    df = df.copy()

    # Align columns to expected order; fill missing with 0
    missing_feats = set(feature_names) - set(df.columns)
    if missing_feats:
        logger.warning(
            "Missing features filled with 0: %s", missing_feats
        )
        for feat in missing_feats:
            df[feat] = 0.0

    X = df[feature_names]

    try:
        X_scaled = scaler.transform(X)
        predictions = model.predict(X_scaled)
        df["AQI_Predicted"] = predictions
        df["AQI_Category"] = [classify_aqi(v) for v in predictions]
        logger.info(
            "Batch prediction complete — %d rows predicted.", len(df)
        )
    except Exception as exc:
        logger.error("Batch prediction failed: %s", exc)
        raise

    return df


# ── Health Advisory Text ─────────────────────────────────────────────────────

def get_aqi_description(category: str) -> str:
    """Return a health-advisory description for the given AQI category.

    Args:
        category: One of *Good*, *Satisfactory*, *Moderate*, *Poor*,
            *Very Poor*, *Severe*.

    Returns:
        Human-readable advisory string.  Returns a generic message for
        unknown categories.
    """
    description = AQI_DESCRIPTIONS.get(
        category,
        "AQI category not recognised. Please check the value and try again.",
    )
    if category not in AQI_DESCRIPTIONS:
        logger.warning("Unknown AQI category '%s'.", category)
    return description
