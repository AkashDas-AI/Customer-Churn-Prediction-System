"""
Model Persistence module for Customer Churn Prediction System.

Responsibilities:
- Save trained model pipeline
- Load model safely
- Save model metadata (metrics, config)

Designed for:
- Reusability
- Deployment
- Version tracking
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

import joblib

from src.utils import ensure_directory, save_json, load_json

logger = logging.getLogger(__name__)


# =========================================================
# SAVE MODEL
# =========================================================
def save_model(model: Any, model_path: str) -> None:
    """
    Save trained model pipeline to disk.

    Args:
        model (Any): Trained model/pipeline
        model_path (str): File path to save model
    """
    logger.info(f"Saving model to {model_path}")

    ensure_directory(os.path.dirname(model_path))

    try:
        joblib.dump(model, model_path)
        logger.info("Model saved successfully")
    except Exception as e:
        logger.error("Failed to save model")
        raise e


# =========================================================
# LOAD MODEL
# =========================================================
def load_saved_model(model_path: str) -> Any:
    """
    Load saved model from disk.

    Args:
        model_path (str): Path to saved model

    Returns:
        Any: Loaded model

    Raises:
        FileNotFoundError: If model not found
    """
    logger.info(f"Loading model from {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    try:
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.error("Failed to load model")
        raise e


# =========================================================
# SAVE METRICS
# =========================================================
def save_metrics(metrics: Dict[str, float], metrics_path: str) -> None:
    """
    Save evaluation metrics to JSON.

    Args:
        metrics (Dict[str, float]): Model performance metrics
        metrics_path (str): File path
    """
    logger.info(f"Saving metrics to {metrics_path}")

    try:
        save_json(metrics, metrics_path)
        logger.info("Metrics saved successfully")
    except Exception as e:
        logger.error("Failed to save metrics")
        raise e


# =========================================================
# LOAD METRICS
# =========================================================
def load_metrics(metrics_path: str) -> Dict[str, float]:
    """
    Load saved metrics from JSON.

    Args:
        metrics_path (str): Path to metrics file

    Returns:
        Dict[str, float]: Metrics dictionary
    """
    logger.info(f"Loading metrics from {metrics_path}")

    try:
        metrics = load_json(metrics_path)
        logger.info("Metrics loaded successfully")
        return metrics
    except Exception as e:
        logger.error("Failed to load metrics")
        raise e


# =========================================================
# SAVE MODEL METADATA (OPTIONAL BUT STRONG)
# =========================================================
def save_model_metadata(metadata: Dict[str, Any], output_path: str) -> None:
    """
    Save model metadata (config, features, version).

    Args:
        metadata (Dict[str, Any]): Metadata dictionary
        output_path (str): File path
    """
    logger.info(f"Saving model metadata to {output_path}")

    try:
        save_json(metadata, output_path)
        logger.info("Metadata saved successfully")
    except Exception as e:
        logger.error("Failed to save metadata")
        raise e
