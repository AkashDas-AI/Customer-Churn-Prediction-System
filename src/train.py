"""
Training module for Customer Churn Prediction System.

Responsibilities:
- Train ML models using config-driven approach
- Handle class imbalance
- Integrate preprocessing pipeline
- Perform train-test split

Supports:
- Logistic Regression
- Random Forest
- (Optional) XGBoost

Designed for production ML workflows.
"""

from __future__ import annotations

import logging
from typing import Tuple, Dict, Any

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

from src.pipeline import build_pipeline
from src.preprocess import get_feature_columns, split_target
from src.utils import load_config

logger = logging.getLogger(__name__)


# =========================================================
# MODEL FACTORY
# =========================================================
def _get_model(config: Dict[str, Any]):
    """
    Select model based on config.

    Args:
        config (Dict[str, Any]): Config dictionary

    Returns:
        sklearn estimator
    """
    model_type = config["model"]["type"]

    logger.info(f"Selecting model: {model_type}")

    if model_type == "logistic_regression":
        params = config["model"]["logistic_regression"]
        return LogisticRegression(**params)

    elif model_type == "random_forest":
        params = config["model"]["random_forest"]
        return RandomForestClassifier(**params)

    elif model_type == "xgboost":
        if not XGB_AVAILABLE:
            raise ImportError("XGBoost not installed. Please install it.")

        params = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.1,
            "scale_pos_weight": 3,
            "random_state": config["project"]["random_state"],
            "n_jobs": -1
        }
        return XGBClassifier(**params)

    else:
        raise ValueError(f"Unsupported model type: {model_type}")


# =========================================================
# TRAIN MODEL
# =========================================================
def train_model(
    df: pd.DataFrame
) -> Tuple[Any, pd.DataFrame, pd.Series]:
    """
    Train churn prediction model.

    Args:
        df (pd.DataFrame): Feature-engineered dataset

    Returns:
        Tuple:
            model_pipeline (Pipeline): Trained pipeline
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
    """
    logger.info("Starting model training")

    config = load_config()

    # Split features & target
    X, y = split_target(df)

    # Feature types
    num_cols, cat_cols = get_feature_columns(df)

    # Train-test split
    test_size = config["evaluation"]["test_size"]
    random_state = config["project"]["random_state"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Get model
    model = _get_model(config)

    # Build pipeline
    pipeline = build_pipeline(model, num_cols, cat_cols)

    # Train
    logger.info("Fitting model pipeline")
    pipeline.fit(X_train, y_train)

    logger.info("Model training completed")

    return pipeline, X_test, y_test


# =========================================================
# TRAIN + RETURN TRAIN DATA (OPTIONAL)
# =========================================================
def train_with_train_data(
    df: pd.DataFrame
) -> Tuple[Any, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Train model and return both train and test sets.

    Useful for debugging and advanced evaluation.

    Args:
        df (pd.DataFrame): Input dataset

    Returns:
        Tuple:
            pipeline
            X_train, X_test
            y_train, y_test
    """
    logger.info("Training model with full data return")

    config = load_config()

    X, y = split_target(df)
    num_cols, cat_cols = get_feature_columns(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["evaluation"]["test_size"],
        random_state=config["project"]["random_state"],
        stratify=y
    )

    model = _get_model(config)
    pipeline = build_pipeline(model, num_cols, cat_cols)

    pipeline.fit(X_train, y_train)

    return pipeline, X_train, X_test, y_train, y_test
