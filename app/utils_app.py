"""
Utility functions for Streamlit Dashboard (Customer Churn Prediction System).

Responsibilities:
- Load trained model
- Prepare input data
- Run prediction pipeline
- Apply segmentation logic
- Optimize performance using caching

Designed for:
- Streamlit dashboard integration
- Real-time predictions
"""

from __future__ import annotations

import os
import logging
from typing import Dict, Any

import pandas as pd
import joblib
import streamlit as st

from src.feature_engineering import create_features
from src.segment import run_segmentation

logger = logging.getLogger(__name__)


# =========================================================
# LOAD MODEL (CACHED)
# =========================================================
@st.cache_resource
def load_model(model_path: str):
    """
    Load trained model pipeline (cached for performance).

    Args:
        model_path (str): Path to saved model

    Returns:
        Trained pipeline
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    model = joblib.load(model_path)
    return model


# =========================================================
# CREATE INPUT DATAFRAME
# =========================================================
def create_input_df(input_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert user input into DataFrame format.

    Args:
        input_data (Dict[str, Any]): User input

    Returns:
        pd.DataFrame: Single-row DataFrame
    """
    df = pd.DataFrame([input_data])
    return df


# =========================================================
# PREPARE FEATURES FOR MODEL
# =========================================================
def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering to input data.

    Args:
        df (pd.DataFrame): Raw input

    Returns:
        pd.DataFrame: Feature-engineered data
    """
    df = create_features(df)
    return df


# =========================================================
# RUN PREDICTION
# =========================================================
def predict_churn(model, df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate churn probability and prediction.

    Args:
        model: Trained pipeline
        df (pd.DataFrame): Input data

    Returns:
        pd.DataFrame: Data with predictions
    """
    df = df.copy()

    # Drop non-model columns if present
    drop_cols = ["Churn", "customer_id"]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    # Predict
    probs = model.predict_proba(df)[:, 1]
    preds = (probs >= 0.5).astype(int)

    df["churn_prob"] = probs
    df["churn_prediction"] = preds

    return df


# =========================================================
# APPLY SEGMENTATION
# =========================================================
def apply_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply business segmentation to predictions.

    Args:
        df (pd.DataFrame): Data with churn_prob

    Returns:
        pd.DataFrame: Segmented data
    """
    df = run_segmentation(df)
    return df


# =========================================================
# FULL PIPELINE FOR STREAMLIT
# =========================================================
def run_inference_pipeline(model, input_data: Dict[str, Any]) -> pd.DataFrame:
    """
    End-to-end pipeline for Streamlit app.

    Args:
        model: Trained pipeline
        input_data (Dict[str, Any]): User input

    Returns:
        pd.DataFrame: Final output with predictions + segments
    """
    # Step 1: Create DF
    df = create_input_df(input_data)

    # Step 2: Feature Engineering
    df = prepare_features(df)

    # Step 3: Prediction
    df = predict_churn(model, df)

    # Step 4: Segmentation
    df = apply_segmentation(df)

    return df


# =========================================================
# FORMAT OUTPUT FOR UI
# =========================================================
def format_output(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Format prediction results for UI display.

    Args:
        df (pd.DataFrame): Prediction output

    Returns:
        Dict[str, Any]: Clean display data
    """
    row = df.iloc[0]

    return {
        "churn_probability": round(row["churn_prob"] * 100, 2),
        "prediction": "Churn" if row["churn_prediction"] == 1 else "No Churn",
        "risk_segment": row["risk_segment"],
        "recommended_action": row["recommended_action"]
    }
