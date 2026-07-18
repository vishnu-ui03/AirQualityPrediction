"""
evaluation.py — Model Evaluation, Comparison, and Visualization
=================================================================

Provides metrics computation (MAE, MSE, RMSE, R², Adjusted R²), multi-model
comparison, and a suite of publication-ready matplotlib/seaborn plots for
regression diagnostics.

Typical usage::

    from src.evaluation import compare_models, generate_all_reports
    comparison = compare_models(trained_models, X_test, y_test)
    generate_all_reports(best_model, X_test, y_test, feature_names, "reports/")
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve

warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger(__name__)

# Default seaborn style
sns.set_style("whitegrid")


# ── Metrics ──────────────────────────────────────────────────────────────────

def evaluate_model(
    model: Any,
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
) -> Dict[str, float]:
    """Compute standard regression metrics for a fitted model.

    Args:
        model: A fitted scikit-learn-compatible estimator.
        X_test: Test feature matrix.
        y_test: True target values.

    Returns:
        Dict with ``MAE``, ``MSE``, ``RMSE``, ``R2``, and
        ``Adjusted_R2``.
    """
    try:
        y_pred = model.predict(X_test)
    except Exception as exc:
        logger.error("Prediction failed during evaluation: %s", exc)
        raise

    n = len(y_test)
    p = X_test.shape[1] if hasattr(X_test, "shape") else 1
    r2 = r2_score(y_test, y_pred)

    # Adjusted R² = 1 - (1-R²)(n-1)/(n-p-1)
    adjusted_r2 = 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1)

    metrics: Dict[str, float] = {
        "MAE": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "MSE": round(float(mean_squared_error(y_test, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "R2": round(float(r2), 4),
        "Adjusted_R2": round(float(adjusted_r2), 4),
    }

    logger.info(
        "%s — MAE=%.4f, RMSE=%.4f, R²=%.4f, Adj-R²=%.4f",
        type(model).__name__,
        metrics["MAE"],
        metrics["RMSE"],
        metrics["R2"],
        metrics["Adjusted_R2"],
    )
    return metrics


# ── Model Comparison ─────────────────────────────────────────────────────────

def compare_models(
    models_dict: Dict[str, Any],
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
) -> pd.DataFrame:
    """Evaluate every model and return a comparative DataFrame.

    Accepts either a flat ``{name: model}`` dict **or** a nested dict
    produced by ``train_all_models`` (``{name: {"model": …, …}}``).

    Args:
        models_dict: Mapping of model name → fitted estimator (or nested
            dict containing a ``"model"`` key).
        X_test: Test feature matrix.
        y_test: True target values.

    Returns:
        A ``pd.DataFrame`` with one row per model, sorted by *R2*
        descending.
    """
    rows: List[Dict[str, Any]] = []

    for name, entry in models_dict.items():
        model = entry["model"] if isinstance(entry, dict) and "model" in entry else entry
        try:
            metrics = evaluate_model(model, X_test, y_test)
            metrics["Model"] = name
            rows.append(metrics)
        except Exception as exc:
            logger.error("Evaluation failed for %s: %s", name, exc)

    comparison_df = pd.DataFrame(rows)
    if not comparison_df.empty:
        comparison_df.sort_values("R2", ascending=False, inplace=True)
        comparison_df.reset_index(drop=True, inplace=True)
        # Re-order columns for readability
        cols = ["Model", "MAE", "MSE", "RMSE", "R2", "Adjusted_R2"]
        comparison_df = comparison_df[[c for c in cols if c in comparison_df.columns]]

    logger.info("Model comparison:\n%s", comparison_df.to_string(index=False))
    return comparison_df


# ── Plotting Helpers ─────────────────────────────────────────────────────────

def _save_or_show(fig: plt.Figure, save_path: Optional[str]) -> None:
    """Save figure to *save_path* (creating parents) or display it."""
    if save_path:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        logger.info("Figure saved to %s", out)
    plt.tight_layout()
    plt.close(fig)


# ── Actual vs Predicted ─────────────────────────────────────────────────────

def plot_actual_vs_predicted(
    y_test: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    title: str = "Actual vs Predicted AQI",
    save_path: Optional[str] = None,
) -> None:
    """Scatter plot of true vs predicted values with a 45-degree reference
    line.

    Args:
        y_test: True target values.
        y_pred: Predicted target values.
        title: Plot title.
        save_path: If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidths=0.3, s=30)

    # Diagonal reference line
    lims = [
        min(np.min(y_test), np.min(y_pred)),
        max(np.max(y_test), np.max(y_pred)),
    ]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal (y = x)")

    ax.set_xlabel("Actual AQI", fontsize=12)
    ax.set_ylabel("Predicted AQI", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")

    _save_or_show(fig, save_path)
    logger.info("Plotted actual vs predicted: '%s'", title)


# ── Residuals ────────────────────────────────────────────────────────────────

def plot_residuals(
    y_test: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    title: str = "Residual Analysis",
    save_path: Optional[str] = None,
) -> None:
    """Two-panel figure: residual histogram and residual-vs-predicted scatter.

    Args:
        y_test: True target values.
        y_pred: Predicted target values.
        title: Overall figure title.
        save_path: If provided, save the figure to this path.
    """
    residuals = np.asarray(y_test) - np.asarray(y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1 — Distribution
    sns.histplot(residuals, kde=True, ax=axes[0], color="steelblue")
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Residual", fontsize=11)
    axes[0].set_ylabel("Frequency", fontsize=11)
    axes[0].set_title("Residual Distribution", fontsize=12)

    # Panel 2 — Residual vs Predicted
    axes[1].scatter(
        y_pred, residuals, alpha=0.5, edgecolors="k", linewidths=0.3, s=30
    )
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Predicted AQI", fontsize=11)
    axes[1].set_ylabel("Residual", fontsize=11)
    axes[1].set_title("Residuals vs Predicted", fontsize=12)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    _save_or_show(fig, save_path)
    logger.info("Plotted residuals: '%s'", title)


# ── Learning Curve ───────────────────────────────────────────────────────────

def plot_learning_curve(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    title: str = "Learning Curve",
    save_path: Optional[str] = None,
    cv: int = 5,
) -> None:
    """Plot training and validation learning curves for a model.

    Args:
        model: A scikit-learn-compatible estimator.
        X: Feature matrix.
        y: Target vector.
        title: Plot title.
        save_path: If provided, save the figure to this path.
        cv: Number of cross-validation folds (default ``5``).
    """
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        random_state=42,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
        color="blue",
    )
    ax.fill_between(
        train_sizes,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.15,
        color="orange",
    )
    ax.plot(train_sizes, train_mean, "o-", color="blue", label="Training R²")
    ax.plot(train_sizes, val_mean, "o-", color="orange", label="Validation R²")

    ax.set_xlabel("Training Set Size", fontsize=12)
    ax.set_ylabel("R² Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)

    _save_or_show(fig, save_path)
    logger.info("Plotted learning curve: '%s'", title)


# ── Feature Importance ───────────────────────────────────────────────────────

def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    top_n: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """Horizontal bar chart of the *top_n* most important features.

    Works with any model exposing ``feature_importances_`` or ``coef_``.

    Args:
        model: A fitted estimator with importance attributes.
        feature_names: List of feature names matching the model input.
        top_n: Number of top features to display (default ``20``).
        save_path: If provided, save the figure to this path.

    Raises:
        AttributeError: If the model has neither ``feature_importances_``
            nor ``coef_``.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        logger.warning(
            "%s does not expose feature importances.", type(model).__name__
        )
        raise AttributeError(
            f"{type(model).__name__} has no feature_importances_ or coef_."
        )

    # Build sorted DataFrame
    imp_df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    )
    imp_df.sort_values("Importance", ascending=True, inplace=True)
    imp_df = imp_df.tail(top_n)

    fig, ax = plt.subplots(figsize=(9, max(6, top_n * 0.35)))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="teal")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(
        f"Top {top_n} Feature Importances — {type(model).__name__}",
        fontsize=13,
        fontweight="bold",
    )

    _save_or_show(fig, save_path)
    logger.info("Plotted feature importance (top %d).", top_n)


# ── Model Comparison Chart ──────────────────────────────────────────────────

def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """Bar chart comparing R² scores of all evaluated models.

    Args:
        comparison_df: Output of ``compare_models`` with *Model* and
            *R2* columns.
        save_path: If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    palette = sns.color_palette("viridis", n_colors=len(comparison_df))
    bars = ax.bar(
        comparison_df["Model"],
        comparison_df["R2"],
        color=palette,
        edgecolor="black",
        linewidth=0.5,
    )

    # Annotate bars
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.005,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("R² Score", fontsize=12)
    ax.set_title("Model Comparison — R² Score", fontsize=14, fontweight="bold")
    ax.set_ylim(0, min(max(comparison_df["R2"]) + 0.1, 1.05))
    plt.xticks(rotation=30, ha="right")

    _save_or_show(fig, save_path)
    logger.info("Plotted model comparison chart.")


# ── Full Report Generator ───────────────────────────────────────────────────

def generate_all_reports(
    best_model: Any,
    X_test: Union[pd.DataFrame, np.ndarray],
    y_test: Union[pd.Series, np.ndarray],
    feature_names: List[str],
    reports_dir: str,
) -> None:
    """Generate all diagnostic plots and save them under *reports_dir*.

    Outputs are saved in ``<reports_dir>/figures/``:
        - ``actual_vs_predicted.png``
        - ``residuals.png``
        - ``learning_curve.png``
        - ``feature_importance.png``

    Args:
        best_model: The best fitted model to diagnose.
        X_test: Test feature matrix.
        y_test: True target values.
        feature_names: List of feature names.
        reports_dir: Root directory for reports (e.g. ``"reports/"``).
    """
    figures_dir = Path(reports_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating reports in %s …", figures_dir)

    y_pred = best_model.predict(X_test)

    # 1. Actual vs Predicted
    plot_actual_vs_predicted(
        y_test,
        y_pred,
        title=f"Actual vs Predicted — {type(best_model).__name__}",
        save_path=str(figures_dir / "actual_vs_predicted.png"),
    )

    # 2. Residuals
    plot_residuals(
        y_test,
        y_pred,
        title=f"Residual Analysis — {type(best_model).__name__}",
        save_path=str(figures_dir / "residuals.png"),
    )

    # 3. Learning Curve
    try:
        plot_learning_curve(
            best_model,
            X_test,
            y_test,
            title=f"Learning Curve — {type(best_model).__name__}",
            save_path=str(figures_dir / "learning_curve.png"),
        )
    except Exception as exc:
        logger.warning("Could not plot learning curve: %s", exc)

    # 4. Feature Importance
    try:
        plot_feature_importance(
            best_model,
            feature_names,
            top_n=min(20, len(feature_names)),
            save_path=str(figures_dir / "feature_importance.png"),
        )
    except (AttributeError, Exception) as exc:
        logger.warning("Could not plot feature importance: %s", exc)

    logger.info("All reports saved to %s", figures_dir)
