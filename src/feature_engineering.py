"""
Feature Engineering module for Customer Churn Prediction System.

Responsibilities:
- Create business-driven features
- Transform raw data into high-signal predictors
- Maintain consistency between training and inference

Focus:
- Engagement
- Usage behavior
- Customer risk indicators
"""

from __future__ import annotations

import logging
from typing import List

import pandas as pd
import numpy as np

from src.utils import validate_not_empty

logger = logging.getLogger(__name__)


# =========================================================
# MAIN FEATURE ENGINEERING FUNCTION
# =========================================================
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features from raw/preprocessed data.

    Args:
        df (pd.DataFrame): Cleaned dataset

    Returns:
        pd.DataFrame: Dataset with additional features
    """
    logger.info("Starting feature engineering")

    validate_not_empty(df)

    df = df.copy()

    df = _engagement_features(df)
    df = _financial_features(df)
    df = _support_features(df)
    df = _behavioral_flags(df)

    logger.info("Feature engineering completed")

    return df


# =========================================================
# ENGAGEMENT FEATURES
# =========================================================
def _engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engagement-based features.

    Business Logic:
    - Lower engagement → higher churn risk

    Features:
    - tenure_ratio
    - avg_monthly_value
    """
    logger.info("Creating engagement features")

    # Normalize tenure
    df["tenure_ratio"] = df["tenure"] / (df["tenure"].max() + 1)

    # Avg value per month
    df["avg_monthly_value"] = df["TotalCharges"] / (df["tenure"] + 1)

    return df


# =========================================================
# FINANCIAL FEATURES
# =========================================================
def _financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create financial behavior features.

    Business Logic:
    - High cost sensitivity → churn risk

    Features:
    - charge_to_tenure_ratio
    - high_value_customer flag
    """
    logger.info("Creating financial features")

    df["charge_to_tenure_ratio"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # High-value customers (top 25%)
    threshold = df["MonthlyCharges"].quantile(0.75)
    df["is_high_value"] = (df["MonthlyCharges"] >= threshold).astype(int)

    return df


# =========================================================
# SUPPORT FEATURES
# =========================================================
def _support_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create support-related features.

    Business Logic:
    - More complaints → higher churn probability

    Features:
    - support_intensity
    - high_support_flag
    """
    logger.info("Creating support features")

    df["support_intensity"] = df["SupportTickets"]

    df["high_support_flag"] = (df["SupportTickets"] > 3).astype(int)

    return df


# =========================================================
# BEHAVIORAL FLAGS
# =========================================================
def _behavioral_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create behavioral indicators.

    Business Logic:
    - Certain patterns strongly indicate churn

    Features:
    - month_to_month_flag
    - no_security_flag
    - no_tech_support_flag
    """
    logger.info("Creating behavioral flags")

    df["month_to_month_flag"] = (df["Contract"] == "Month-to-month").astype(int)

    df["no_security_flag"] = (df["OnlineSecurity"] == "No").astype(int)

    df["no_tech_support_flag"] = (df["TechSupport"] == "No").astype(int)

    return df


# =========================================================
# FEATURE LIST (FOR MODEL CONSISTENCY)
# =========================================================
def get_feature_list() -> List[str]:
    """
    Return list of engineered features.

    Useful for:
    - Model tracking
    - Debugging
    - Explainability

    Returns:
        List[str]: Feature names
    """
    return [
        "tenure_ratio",
        "avg_monthly_value",
        "charge_to_tenure_ratio",
        "is_high_value",
        "support_intensity",
        "high_support_flag",
        "month_to_month_flag",
        "no_security_flag",
        "no_tech_support_flag"
    ]
