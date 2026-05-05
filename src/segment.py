"""
Customer Segmentation module for Customer Churn Prediction System.

Responsibilities:
- Convert churn probabilities into actionable business segments
- Define risk categories (High / Medium / Low)
- Attach recommended retention actions

Designed for:
- Business teams (marketing, CRM, retention)
- Decision-making systems
"""

from __future__ import annotations

import logging
from typing import Dict

import pandas as pd
import numpy as np

from src.utils import validate_not_empty, load_config

logger = logging.getLogger(__name__)


# =========================================================
# SEGMENT CUSTOMERS
# =========================================================
def segment_customers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Segment customers into risk categories based on churn probability.

    Args:
        df (pd.DataFrame): DataFrame with 'churn_prob'

    Returns:
        pd.DataFrame: DataFrame with 'risk_segment'
    """
    logger.info("Starting customer segmentation")

    validate_not_empty(df)

    if "churn_prob" not in df.columns:
        raise ValueError("Column 'churn_prob' not found in DataFrame")

    config = load_config()
    high_thr = config["segmentation"]["high_risk_threshold"]
    med_thr = config["segmentation"]["medium_risk_threshold"]

    df = df.copy()

    conditions = [
        df["churn_prob"] >= high_thr,
        df["churn_prob"] >= med_thr
    ]

    choices = ["High Risk", "Medium Risk"]

    df["risk_segment"] = np.select(
        conditions,
        choices,
        default="Low Risk"
    )

    logger.info("Customer segmentation completed")

    return df


# =========================================================
# ASSIGN BUSINESS ACTIONS
# =========================================================
def assign_retention_actions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign business actions based on customer segment.

    Args:
        df (pd.DataFrame): DataFrame with 'risk_segment'

    Returns:
        pd.DataFrame: DataFrame with 'recommended_action'
    """
    logger.info("Assigning retention actions")

    validate_not_empty(df)

    if "risk_segment" not in df.columns:
        raise ValueError("Column 'risk_segment' not found")

    df = df.copy()

    action_map: Dict[str, str] = {
        "High Risk": "Offer discount + priority support",
        "Medium Risk": "Send engagement email + feature education",
        "Low Risk": "Maintain relationship (loyalty program)"
    }

    df["recommended_action"] = df["risk_segment"].map(action_map)

    logger.info("Retention actions assigned")

    return df


# =========================================================
# BUSINESS SUMMARY
# =========================================================
def generate_business_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary for business insights.

    Args:
        df (pd.DataFrame): DataFrame with segmentation

    Returns:
        pd.DataFrame: Summary table
    """
    logger.info("Generating business summary")

    validate_not_empty(df)

    if "risk_segment" not in df.columns:
        raise ValueError("Column 'risk_segment' missing")

    summary = df["risk_segment"].value_counts().reset_index()
    summary.columns = ["Segment", "Customer_Count"]

    total = summary["Customer_Count"].sum()
    summary["Percentage"] = (summary["Customer_Count"] / total * 100).round(2)

    logger.info("Business summary generated")

    return summary


# =========================================================
# FULL SEGMENTATION PIPELINE
# =========================================================
def run_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full segmentation pipeline:
    - Assign risk segments
    - Assign actions

    Args:
        df (pd.DataFrame): Data with churn probabilities

    Returns:
        pd.DataFrame: Fully enriched dataset
    """
    logger.info("Running full segmentation pipeline")

    df = segment_customers(df)
    df = assign_retention_actions(df)

    logger.info("Segmentation pipeline completed")

    return df
