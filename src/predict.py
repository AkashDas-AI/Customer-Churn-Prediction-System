"""
Prediction module for Customer Churn Prediction System.

Responsibilities:
- Load trained model
- Perform inference on new/unseen data
- Generate churn probabilities
- Validate input consistency

Designed for:
- Batch predictions
- Real-time inference (API / dashboard)
"""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd
import numpy as np
import joblib

from src.utils import validate_not_empty

logger = logging.getLogger(__name__)


# =========================================================
# LOAD MODEL
# =========================================================
def load_model(model_path: str):
    """
    Load trained model pipeline from disk.

    Args:
        model_path (str): Path to saved model

    Returns:
        Pipeline: Trained sklearn pipeline

    Raises:
        FileNotFoundError: If model file not found
    """
    logger.info(f"Loading model from {model_path}")

    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    logger.info("Model loaded successfully")

    return model


# =========================================================
# PREDICT PROBABILITIES
# =========================================================
def predict_proba(
    model,
    X: pd.DataFrame
) -> np.ndarray:
    """
    Generate churn probabilities.

    Args:
        model: Trained pipeline
        X (pd.DataFrame): Input features

    Returns:
        np.ndarray: Churn probabilities
    """
    logger.info("Generating prediction probabilities")

    validate_not_empty(X)

    if not hasattr(model, "predict_proba"):
        raise AttributeError("Model does not support probability prediction")

    probs = model.predict_proba(X)[:, 1]

    return probs


# =========================================================
# PREDICT CLASS LABELS
# =========================================================
def predict_labels(
    model,
    X: pd.DataFrame,
    threshold: float = 0.5
) -> np.ndarray:
    """
    Predict churn labels based on threshold.

    Args:
        model: Trained pipeline
        X (pd.DataFrame): Input features
        threshold (float): Decision threshold

    Returns:
        np.ndarray: Binary predictions (0/1)
    """
    logger.info(f"Predicting labels with threshold={threshold}")

    probs = predict_proba(model, X)

    labels = (probs >= threshold).astype(int)

    return labels


# =========================================================
# FULL PREDICTION PIPELINE
# =========================================================
def run_prediction(
    model,
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Run full prediction pipeline.

    Adds:
    - churn_prob
    - churn_prediction

    Args:
        model: Trained pipeline
        df (pd.DataFrame): Input dataset (features only)

    Returns:
        pd.DataFrame: Data with predictions
    """
    logger.info("Running full prediction pipeline")

    validate_not_empty(df)

    df = df.copy()

    # Generate probabilities
    df["churn_prob"] = predict_proba(model, df)

    # Generate predictions
    df["churn_prediction"] = (df["churn_prob"] >= 0.5).astype(int)

    logger.info("Prediction pipeline completed")

    return df


# =========================================================
# BATCH PREDICTION (SAVE OUTPUT)
# =========================================================
def predict_and_save(
    model,
    df: pd.DataFrame,
    output_path: str
) -> pd.DataFrame:
    """
    Run prediction and save results.

    Args:
        model: Trained pipeline
        df (pd.DataFrame): Input dataset
        output_path (str): Output file path

    Returns:
        pd.DataFrame: Predictions DataFrame
    """
    logger.info(f"Running batch prediction → {output_path}")

    df_pred = run_prediction(model, df)

    # Ensure directory exists
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df_pred.to_csv(output_path, index=False)

    logger.info("Predictions saved successfully")

    return df_pred


# =========================================================
# VALIDATE INPUT FEATURES
# =========================================================
def validate_features(
    model,
    X: pd.DataFrame
) -> None:
    """
    Validate input feature compatibility with model.

    Args:
        model: Trained pipeline
        X (pd.DataFrame): Input features

    Raises:
        ValueError: If mismatch detected
    """
    logger.info("Validating input features")

    expected_features = model.feature_names_in_

    missing = set(expected_features) - set(X.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    logger.info("Feature validation passed")
