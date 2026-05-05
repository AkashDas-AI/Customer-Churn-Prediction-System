"""
Preprocessing module for Customer Churn Prediction System.

Responsibilities:
- Data cleaning
- Handling missing values
- Encoding categorical variables (safe for ML pipeline)
- Data validation and leakage prevention

Designed for production ML pipelines.
"""

from __future__ import annotations

import logging
from typing import Tuple, List

import pandas as pd
import numpy as np

from src.utils import validate_not_empty, validate_dataframe

logger = logging.getLogger(__name__)


# =========================================================
# REQUIRED COLUMNS (SCHEMA CONSISTENCY)
# =========================================================
REQUIRED_COLUMNS: List[str] = [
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
# MAIN PREPROCESS FUNCTION
# =========================================================
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform full preprocessing pipeline.

    Args:
        df (pd.DataFrame): Raw dataset

    Returns:
        pd.DataFrame: Cleaned dataset ready for feature engineering

    Raises:
        ValueError: If validation fails
    """
    logger.info("Starting preprocessing pipeline")

    validate_not_empty(df)
    validate_dataframe(df, REQUIRED_COLUMNS)

    df = df.copy()

    df = _clean_types(df)
    df = _handle_missing_values(df)
    df = _remove_duplicates(df)

    logger.info("Preprocessing completed successfully")

    return df


# =========================================================
# TYPE CLEANING
# =========================================================
def _clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure correct data types.

    Args:
        df (pd.DataFrame): Input DataFrame

    Returns:
        pd.DataFrame: Type-corrected DataFrame
    """
    logger.info("Cleaning data types")

    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SupportTickets"] = pd.to_numeric(df["SupportTickets"], errors="coerce")

    return df


# =========================================================
# MISSING VALUE HANDLING
# =========================================================
def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values using business logic.

    Args:
        df (pd.DataFrame): Input DataFrame

    Returns:
        pd.DataFrame: Cleaned DataFrame
    """
    logger.info("Handling missing values")

    # Numeric columns → median (robust to outliers)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SupportTickets"]
    for col in num_cols:
        if df[col].isna().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"Filled missing values in {col} with median: {median_val}")

    # Categorical columns → mode
    cat_cols = ["Contract", "PaymentMethod", "InternetService",
                "TechSupport", "OnlineSecurity"]

    for col in cat_cols:
        if df[col].isna().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info(f"Filled missing values in {col} with mode: {mode_val}")

    return df


# =========================================================
# DUPLICATE HANDLING
# =========================================================
def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows based on customer_id.

    Args:
        df (pd.DataFrame): Input DataFrame

    Returns:
        pd.DataFrame: Deduplicated DataFrame
    """
    logger.info("Checking for duplicates")

    initial_shape = df.shape

    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    if df.shape != initial_shape:
        logger.warning(f"Removed duplicates: {initial_shape[0] - df.shape[0]} rows")

    return df


# =========================================================
# ENCODING PREP (NO LEAKAGE)
# =========================================================
def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Separate numerical and categorical columns.

    NOTE:
    This is used by pipeline.py to avoid leakage.

    Args:
        df (pd.DataFrame): Input DataFrame

    Returns:
        Tuple[List[str], List[str]]: numerical_cols, categorical_cols
    """
    logger.info("Extracting feature column types")

    numerical_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SupportTickets"
    ]

    categorical_cols = [
        "Contract",
        "PaymentMethod",
        "InternetService",
        "TechSupport",
        "OnlineSecurity"
    ]

    return numerical_cols, categorical_cols


# =========================================================
# TARGET SEPARATION
# =========================================================
def split_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split features and target safely.

    Args:
        df (pd.DataFrame): Input DataFrame

    Returns:
        Tuple[pd.DataFrame, pd.Series]: X, y
    """
    if "Churn" not in df.columns:
        raise ValueError("Target column 'Churn' not found")

    X = df.drop(columns=["Churn", "customer_id"])
    y = df["Churn"]

    return X, y
