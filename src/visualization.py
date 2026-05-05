"""
Visualization module for Customer Churn Prediction System.

Responsibilities:
- Generate EDA plots
- Visualize model performance
- Create business insight visuals

Designed for:
- Analysis
- Reporting
- GitHub showcase
"""

from __future__ import annotations

import logging
import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import ensure_directory, validate_not_empty

logger = logging.getLogger(__name__)

# Set global style
sns.set(style="whitegrid")


# =========================================================
# CHURN DISTRIBUTION
# =========================================================
def plot_churn_distribution(df: pd.DataFrame, output_path: str) -> None:
    """
    Plot churn class distribution.

    Args:
        df (pd.DataFrame): Dataset with 'Churn'
        output_path (str): Save path
    """
    logger.info("Plotting churn distribution")

    validate_not_empty(df)

    ensure_directory(os.path.dirname(output_path))

    plt.figure()
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Distribution")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.ylabel("Count")

    plt.savefig(output_path)
    plt.close()


# =========================================================
# NUMERICAL FEATURE DISTRIBUTION
# =========================================================
def plot_numerical_distributions(
    df: pd.DataFrame,
    columns: List[str],
    output_dir: str
) -> None:
    """
    Plot distributions for numerical features.

    Args:
        df (pd.DataFrame): Dataset
        columns (List[str]): Numerical columns
        output_dir (str): Output directory
    """
    logger.info("Plotting numerical distributions")

    validate_not_empty(df)
    ensure_directory(output_dir)

    for col in columns:
        plt.figure()
        sns.histplot(df[col], kde=True)
        plt.title(f"Distribution: {col}")

        path = os.path.join(output_dir, f"{col}_distribution.png")
        plt.savefig(path)
        plt.close()


# =========================================================
# CORRELATION HEATMAP
# =========================================================
def plot_correlation_heatmap(df: pd.DataFrame, output_path: str) -> None:
    """
    Plot correlation heatmap for numerical features.

    Args:
        df (pd.DataFrame): Dataset
        output_path (str): Save path
    """
    logger.info("Plotting correlation heatmap")

    validate_not_empty(df)

    ensure_directory(os.path.dirname(output_path))

    numeric_df = df.select_dtypes(include=["number"])

    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm")

    plt.title("Correlation Heatmap")
    plt.savefig(output_path)
    plt.close()


# =========================================================
# FEATURE VS CHURN
# =========================================================
def plot_feature_vs_churn(
    df: pd.DataFrame,
    feature: str,
    output_path: str
) -> None:
    """
    Plot feature distribution against churn.

    Args:
        df (pd.DataFrame): Dataset
        feature (str): Feature name
        output_path (str): Save path
    """
    logger.info(f"Plotting {feature} vs Churn")

    validate_not_empty(df)

    ensure_directory(os.path.dirname(output_path))

    plt.figure()
    sns.boxplot(x="Churn", y=feature, data=df)

    plt.title(f"{feature} vs Churn")
    plt.savefig(output_path)
    plt.close()


# =========================================================
# SEGMENT DISTRIBUTION
# =========================================================
def plot_segment_distribution(df: pd.DataFrame, output_path: str) -> None:
    """
    Plot customer segmentation distribution.

    Args:
        df (pd.DataFrame): Dataset with 'risk_segment'
        output_path (str): Save path
    """
    logger.info("Plotting segment distribution")

    validate_not_empty(df)

    if "risk_segment" not in df.columns:
        raise ValueError("Column 'risk_segment' not found")

    ensure_directory(os.path.dirname(output_path))

    plt.figure()
    sns.countplot(x="risk_segment", data=df, order=["High Risk", "Medium Risk", "Low Risk"])

    plt.title("Customer Risk Segmentation")
    plt.xticks(rotation=20)

    plt.savefig(output_path)
    plt.close()


# =========================================================
# CHURN PROBABILITY DISTRIBUTION
# =========================================================
def plot_churn_probability(df: pd.DataFrame, output_path: str) -> None:
    """
    Plot distribution of churn probabilities.

    Args:
        df (pd.DataFrame): Dataset with 'churn_prob'
        output_path (str): Save path
    """
    logger.info("Plotting churn probability distribution")

    validate_not_empty(df)

    if "churn_prob" not in df.columns:
        raise ValueError("Column 'churn_prob' not found")

    ensure_directory(os.path.dirname(output_path))

    plt.figure()
    sns.histplot(df["churn_prob"], kde=True)

    plt.title("Churn Probability Distribution")
    plt.xlabel("Churn Probability")

    plt.savefig(output_path)
    plt.close()
