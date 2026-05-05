"""
Evaluation module for Customer Churn Prediction System.

Responsibilities:
- Compute classification metrics
- Generate confusion matrix
- Plot ROC curve
- Save evaluation results

Designed for:
- Model validation
- Business reporting
- GitHub showcase
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

from src.utils import save_json, ensure_directory

logger = logging.getLogger(__name__)


# =========================================================
# METRICS COMPUTATION
# =========================================================
def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Compute classification metrics.

    Args:
        y_true (pd.Series): True labels
        y_pred (np.ndarray): Predicted labels
        y_prob (np.ndarray): Predicted probabilities

    Returns:
        Dict[str, float]: Metrics dictionary
    """
    logger.info("Computing evaluation metrics")

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }

    return metrics


# =========================================================
# CONFUSION MATRIX
# =========================================================
def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_path: str
) -> None:
    """
    Generate and save confusion matrix plot.

    Args:
        y_true (pd.Series): True labels
        y_pred (np.ndarray): Predicted labels
        output_path (str): Save path
    """
    logger.info("Generating confusion matrix")

    ensure_directory(os.path.dirname(output_path))

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()

    plt.title("Confusion Matrix")
    plt.savefig(output_path)
    plt.close()

    logger.info(f"Confusion matrix saved at {output_path}")


# =========================================================
# ROC CURVE
# =========================================================
def plot_roc_curve(
    y_true: pd.Series,
    y_prob: np.ndarray,
    output_path: str
) -> None:
    """
    Generate and save ROC curve.

    Args:
        y_true (pd.Series): True labels
        y_prob (np.ndarray): Predicted probabilities
        output_path (str): Save path
    """
    logger.info("Generating ROC curve")

    ensure_directory(os.path.dirname(output_path))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.savefig(output_path)
    plt.close()

    logger.info(f"ROC curve saved at {output_path}")


# =========================================================
# FULL EVALUATION PIPELINE
# =========================================================
def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str = "outputs"
) -> Dict[str, Any]:
    """
    Evaluate model and generate outputs.

    Args:
        model: Trained pipeline
        X_test (pd.DataFrame): Test features
        y_test (pd.Series): Test labels
        output_dir (str): Output directory

    Returns:
        Dict[str, Any]: Metrics
    """
    logger.info("Starting model evaluation")

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = compute_metrics(y_test, y_pred, y_prob)

    # Save metrics
    metrics_path = os.path.join(output_dir, "reports", "metrics.json")
    save_json(metrics, metrics_path)

    # Plots
    plot_confusion_matrix(
        y_test,
        y_pred,
        os.path.join(output_dir, "plots", "confusion_matrix.png")
    )

    plot_roc_curve(
        y_test,
        y_prob,
        os.path.join(output_dir, "plots", "roc_curve.png")
    )

    logger.info("Evaluation completed")

    return metrics


# =========================================================
# FEATURE IMPORTANCE (OPTIONAL BUT POWERFUL)
# =========================================================
def plot_feature_importance(
    model,
    feature_names: list[str],
    output_path: str
) -> None:
    """
    Plot feature importance (for tree-based models).

    Args:
        model: Trained pipeline
        feature_names (list[str]): Feature names
        output_path (str): Save path
    """
    logger.info("Generating feature importance plot")

    ensure_directory(os.path.dirname(output_path))

    # Extract model from pipeline
    clf = model.named_steps["model"]

    if not hasattr(clf, "feature_importances_"):
        logger.warning("Model does not support feature importance")
        return

    importances = clf.feature_importances_

    indices = np.argsort(importances)[::-1][:15]

    plt.figure(figsize=(10, 6))
    plt.title("Top Feature Importances")
    plt.bar(range(len(indices)), importances[indices])
    plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()

    plt.savefig(output_path)
    plt.close()

    logger.info(f"Feature importance saved at {output_path}")
