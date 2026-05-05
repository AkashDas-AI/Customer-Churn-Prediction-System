"""
Data Loader Module for Customer Churn Prediction System.

Responsibilities:
- Load dataset (CSV)
- Generate synthetic dataset (if needed)
- Validate schema and size
- Handle large datasets efficiently

Designed for production-scale datasets (80k–100k+ rows).
"""

from __future__ import annotations

import logging
import os
from typing import Tuple

import numpy as np
import pandas as pd

from src.utils import validate_dataframe, validate_not_empty


logger = logging.getLogger(__name__)


# =========================================================
# REQUIRED SCHEMA (STANDARDIZED)
# =========================================================
REQUIRED_COLUMNS = [
    "customer_id",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "SupportTickets",
    "TechSupport",
    "OnlineSecurity",
    "Churn"
]


# =========================================================
# LOAD DATA
# =========================================================
def load_data(file_path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file with validation.

    Args:
        file_path (str): Path to dataset

    Returns:
        pd.DataFrame: Loaded dataset

    Raises:
        FileNotFoundError: If file not found
        ValueError: If validation fails
    """
    logger.info(f"Loading data from {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        logger.error("Error reading CSV file")
        raise e

    validate_not_empty(df)
    validate_dataframe(df, REQUIRED_COLUMNS)

    logger.info(f"Dataset loaded successfully with shape: {df.shape}")

    return df


# =========================================================
# SYNTHETIC DATA GENERATION (IMPORTANT)
# =========================================================
def generate_synthetic_data(n_samples: int = 100_000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic churn dataset.

    Args:
        n_samples (int): Number of samples (default: 100,000)
        random_state (int): Random seed

    Returns:
        pd.DataFrame: Synthetic dataset
    """
    logger.info(f"Generating synthetic dataset with {n_samples} samples")

    np.random.seed(random_state)

    df = pd.DataFrame()

    # Customer ID
    df["customer_id"] = np.arange(1, n_samples + 1)

    # Tenure (months)
    df["tenure"] = np.random.randint(1, 72, size=n_samples)

    # Monthly charges
    df["MonthlyCharges"] = np.random.uniform(20, 120, size=n_samples).round(2)

    # Total charges
    df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2)

    # Contract type
    df["Contract"] = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.6, 0.25, 0.15]
    )

    # Payment method
    df["PaymentMethod"] = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples
    )

    # Internet service
    df["InternetService"] = np.random.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_samples,
        p=[0.4, 0.5, 0.1]
    )

    # Support tickets
    df["SupportTickets"] = np.random.poisson(lam=2, size=n_samples)

    # Binary features
    df["TechSupport"] = np.random.choice(["Yes", "No"], size=n_samples)
    df["OnlineSecurity"] = np.random.choice(["Yes", "No"], size=n_samples)

    # =========================================================
    # CHURN LOGIC (REALISTIC SIMULATION)
    # =========================================================
    churn_prob = (
        (df["Contract"] == "Month-to-month").astype(int) * 0.4 +
        (df["MonthlyCharges"] > 80).astype(int) * 0.2 +
        (df["SupportTickets"] > 3).astype(int) * 0.2 +
        (df["tenure"] < 12).astype(int) * 0.2
    )

    churn_prob = np.clip(churn_prob, 0, 1)

    df["Churn"] = np.random.binomial(1, churn_prob)

    logger.info("Synthetic dataset generated successfully")

    return df


# =========================================================
# SAVE DATA
# =========================================================
def save_data(df: pd.DataFrame, output_path: str) -> None:
    """
    Save DataFrame to CSV.

    Args:
        df (pd.DataFrame): Data to save
        output_path (str): File path
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df.to_csv(output_path, index=False)
    logger.info(f"Dataset saved to {output_path}")


# =========================================================
# TRAIN-TEST SPLIT (UTILITY)
# =========================================================
def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split dataset into features and target.

    Args:
        df (pd.DataFrame): Input dataset

    Returns:
        Tuple[pd.DataFrame, pd.Series]: X, y
    """
    if "Churn" not in df.columns:
        raise ValueError("Target column 'Churn' not found")

    X = df.drop(columns=["Churn", "customer_id"])
    y = df["Churn"]

    return X, y
