"""
training.py — Model Training, Cross-Validation, and Hyperparameter Tuning
===========================================================================

Provides utilities to define, train, evaluate via cross-validation, and
tune regression models for AQI prediction.  Supports persistence via
``joblib``.

Typical usage::

    from src.training import get_models, train_all_models, save_model
    models = get_models()
    results = train_all_models(models, X_train, y_train)
    save_model(results["RandomForest"]["model"], "models/rf_model.pkl")
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

# Conditional import for XGBoost
try:
    from xgboost import XGBRegressor

    _HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    _HAS_XGBOOST = False

logger = logging.getLogger(__name__)

# ── Hyperparameter Grids ────────────────────────────────────────────────────

PARAM_GRIDS: Dict[str, Dict[str, list]] = {
    "RandomForest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    },
    "GradientBoosting": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7, 10],
        "min_samples_split": [2, 5, 10],
        "subsample": [0.8, 0.9, 1.0],
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7, 10],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.1, 1.0],
        "reg_lambda": [1.0, 1.5, 2.0],
    },
    "ExtraTrees": {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "DecisionTree": {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "KNeighbors": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan", "minkowski"],
    },
    "SVR": {
        "C": [0.1, 1.0, 10.0, 100.0],
        "epsilon": [0.01, 0.1, 0.5],
        "kernel": ["rbf", "linear", "poly"],
        "gamma": ["scale", "auto"],
    },
}


# ── Model Definitions ───────────────────────────────────────────────────────

def get_models() -> Dict[str, Any]:
    """Return a dictionary of pre-configured regression models.

    Models included:
        - LinearRegression
        - DecisionTreeRegressor
        - RandomForestRegressor (n_estimators=100)
        - GradientBoostingRegressor (n_estimators=100)
        - XGBRegressor (n_estimators=100, verbosity=0) — if xgboost installed
        - ExtraTreesRegressor (n_estimators=100)
        - SVR (kernel='rbf')
        - KNeighborsRegressor (n_neighbors=5)

    Returns:
        Ordered dict mapping model name → unfitted estimator instance.
    """
    models: Dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100, random_state=42
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "SVR": SVR(kernel="rbf"),
        "KNeighbors": KNeighborsRegressor(n_neighbors=5),
    }

    if _HAS_XGBOOST:
        models["XGBoost"] = XGBRegressor(
            n_estimators=100, verbosity=0, random_state=42, n_jobs=-1
        )
    else:
        logger.warning(
            "xgboost is not installed — XGBRegressor will not be available."
        )

    logger.info("Initialised %d models: %s", len(models), list(models.keys()))
    return models


# ── Training ─────────────────────────────────────────────────────────────────

def train_model(
    model: Any,
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
) -> Any:
    """Fit a single model on training data.

    Args:
        model: A scikit-learn-compatible estimator (unfitted or refitted).
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        The fitted model instance.
    """
    try:
        model.fit(X_train, y_train)
        logger.info("Trained %s successfully.", type(model).__name__)
    except Exception as exc:
        logger.error("Training failed for %s: %s", type(model).__name__, exc)
        raise
    return model


def train_all_models(
    models_dict: Dict[str, Any],
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Train every model in *models_dict* and record wall-clock time.

    Args:
        models_dict: Mapping of model name → unfitted estimator.
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        A dict of ``{ model_name: {"model": fitted_model,
        "training_time_sec": float} }``.
    """
    results: Dict[str, Dict[str, Any]] = {}

    for name, model in models_dict.items():
        logger.info("Training %s …", name)
        start = time.perf_counter()
        try:
            fitted = train_model(model, X_train, y_train)
            elapsed = time.perf_counter() - start
            results[name] = {
                "model": fitted,
                "training_time_sec": round(elapsed, 4),
            }
            logger.info(
                "%s trained in %.4f s.", name, elapsed
            )
        except Exception as exc:
            logger.error("Skipping %s due to error: %s", name, exc)

    logger.info(
        "Finished training %d / %d models.",
        len(results),
        len(models_dict),
    )
    return results


# ── Cross-Validation ─────────────────────────────────────────────────────────

def cross_validate_model(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    cv: int = 5,
) -> Dict[str, Any]:
    """Perform k-fold cross-validation and return R² statistics.

    Args:
        model: A scikit-learn-compatible estimator.
        X: Feature matrix.
        y: Target vector.
        cv: Number of cross-validation folds (default ``5``).

    Returns:
        Dict with keys ``scores`` (array), ``mean_r2``, ``std_r2``.
    """
    try:
        scores = cross_val_score(model, X, y, cv=cv, scoring="r2", n_jobs=-1)
        result = {
            "scores": scores,
            "mean_r2": round(float(np.mean(scores)), 4),
            "std_r2": round(float(np.std(scores)), 4),
        }
        logger.info(
            "CV (%d-fold) for %s — mean R²=%.4f ± %.4f",
            cv,
            type(model).__name__,
            result["mean_r2"],
            result["std_r2"],
        )
        return result
    except Exception as exc:
        logger.error(
            "Cross-validation failed for %s: %s",
            type(model).__name__,
            exc,
        )
        raise


# ── Hyperparameter Tuning ───────────────────────────────────────────────────

def tune_hyperparameters(
    model_name: str,
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray],
    search_type: str = "grid",
    cv: int = 3,
    n_iter: int = 50,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run hyperparameter search for a named model.

    Predefined parameter grids are available for *RandomForest*,
    *GradientBoosting*, *XGBoost*, *ExtraTrees*, *DecisionTree*,
    *KNeighbors*, and *SVR*.

    Args:
        model_name: Key into ``get_models()`` / ``PARAM_GRIDS``.
        X_train: Training feature matrix.
        y_train: Training target vector.
        search_type: ``"grid"`` for ``GridSearchCV`` or ``"random"``
            for ``RandomizedSearchCV`` (default ``"grid"``).
        cv: Number of cross-validation folds (default ``3``).
        n_iter: Number of iterations for randomised search
            (default ``50``; ignored when *search_type* is ``"grid"``).
        random_state: Random seed for reproducibility (default ``42``).

    Returns:
        Dict with ``best_model``, ``best_params``, ``best_score``,
        and ``cv_results`` keys.

    Raises:
        ValueError: If *model_name* has no predefined parameter grid.
    """
    if model_name not in PARAM_GRIDS:
        raise ValueError(
            f"No parameter grid defined for '{model_name}'. "
            f"Available: {list(PARAM_GRIDS.keys())}"
        )

    models = get_models()
    if model_name not in models:
        raise ValueError(
            f"Model '{model_name}' not found. Available: {list(models.keys())}"
        )

    base_model = models[model_name]
    param_grid = PARAM_GRIDS[model_name]

    logger.info(
        "Tuning %s with %s search (cv=%d) …",
        model_name,
        search_type,
        cv,
    )

    if search_type == "random":
        searcher = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            random_state=random_state,
            verbose=0,
        )
    else:
        searcher = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            verbose=0,
        )

    try:
        start = time.perf_counter()
        searcher.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        result = {
            "best_model": searcher.best_estimator_,
            "best_params": searcher.best_params_,
            "best_score": round(float(searcher.best_score_), 4),
            "cv_results": pd.DataFrame(searcher.cv_results_),
            "search_time_sec": round(elapsed, 2),
        }
        logger.info(
            "Best %s — R²=%.4f, params=%s (%.1f s)",
            model_name,
            result["best_score"],
            result["best_params"],
            elapsed,
        )
        return result
    except Exception as exc:
        logger.error("Hyperparameter tuning failed for %s: %s", model_name, exc)
        raise


# ── Persistence ──────────────────────────────────────────────────────────────

def save_model(model: Any, path: str) -> None:
    """Serialize a fitted model to disk using ``joblib``.

    Args:
        model: A fitted model (or pipeline) to persist.
        path: Destination file path (e.g. ``"models/best_rf.pkl"``).

    Raises:
        IOError: If the file cannot be written.
    """
    try:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out)
        logger.info("Model saved to %s", out)
    except Exception as exc:
        logger.error("Failed to save model to %s: %s", path, exc)
        raise


def load_model(path: str) -> Any:
    """Deserialize a model from disk.

    Args:
        path: Path to a ``joblib``-serialized model file.

    Returns:
        The deserialized model object.

    Raises:
        FileNotFoundError: If *path* does not exist.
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
