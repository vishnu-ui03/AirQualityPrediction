"""
AQI Prediction Project - Source Package
========================================

This package provides modules for end-to-end Air Quality Index (AQI)
prediction from environmental sensor data. It includes data preprocessing,
model training, evaluation, and prediction utilities.

Modules:
    - preprocessing: Data loading, cleaning, feature engineering, and scaling.
    - training: Model definitions, training, cross-validation, and hyperparameter tuning.
    - evaluation: Model evaluation metrics, comparison, and visualization.
    - prediction: AQI prediction, classification, and health advisory utilities.
"""

from src.preprocessing import (
    load_data,
    explore_data,
    clean_data,
    encode_features,
    engineer_features,
    scale_features,
    scale_features_transform,
    select_features,
    get_feature_columns,
    save_processed,
    prepare_pipeline,
)

from src.training import (
    get_models,
    train_model,
    train_all_models,
    cross_validate_model,
    tune_hyperparameters,
    save_model,
    load_model,
)

from src.evaluation import (
    evaluate_model,
    compare_models,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_learning_curve,
    plot_feature_importance,
    plot_model_comparison,
    generate_all_reports,
)

from src.prediction import (
    predict_aqi,
    classify_aqi,
    get_aqi_color,
    batch_predict,
    get_aqi_description,
)

__version__ = "1.0.0"
__author__ = "AQI Prediction Team"
