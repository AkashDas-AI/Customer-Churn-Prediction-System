"""
Pipeline module for Customer Churn Prediction System.

Responsibilities:
- Build preprocessing + model pipeline
- Ensure no data leakage
- Maintain training & inference consistency

Core Concept:
ALL transformations must happen inside the pipeline.
"""

from __future__ import annotations

import logging
from typing import List, Tuple, Any

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator

logger = logging.getLogger(__name__)


# =========================================================
# BUILD PREPROCESSOR
# =========================================================
def build_preprocessor(
    numerical_cols: List[str],
    categorical_cols: List[str]
) -> ColumnTransformer:
    """
    Build preprocessing transformer.

    Args:
        numerical_cols (List[str]): Numerical feature names
        categorical_cols (List[str]): Categorical feature names

    Returns:
        ColumnTransformer: Preprocessing pipeline
    """
    logger.info("Building preprocessing transformer")

    # Numerical pipeline
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline
    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_cols),
            ("cat", cat_pipeline, categorical_cols)
        ]
    )

    return preprocessor


# =========================================================
# BUILD FULL PIPELINE
# =========================================================
def build_pipeline(
    model: BaseEstimator,
    numerical_cols: List[str],
    categorical_cols: List[str]
) -> Pipeline:
    """
    Build full ML pipeline (preprocessing + model).

    Args:
        model (BaseEstimator): ML model (LogReg, RF, etc.)
        numerical_cols (List[str]): Numerical features
        categorical_cols (List[str]): Categorical features

    Returns:
        Pipeline: Complete ML pipeline
    """
    logger.info("Building full ML pipeline")

    preprocessor = build_preprocessor(numerical_cols, categorical_cols)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


# =========================================================
# GET FEATURE NAMES AFTER TRANSFORMATION
# =========================================================
def get_feature_names(
    preprocessor: ColumnTransformer
) -> List[str]:
    """
    Extract feature names after transformation.

    Useful for:
    - Feature importance
    - Model explainability

    Args:
        preprocessor (ColumnTransformer): Fitted preprocessor

    Returns:
        List[str]: Transformed feature names
    """
    logger.info("Extracting feature names from pipeline")

    feature_names: List[str] = []

    for name, transformer, columns in preprocessor.transformers_:
        if name == "num":
            feature_names.extend(columns)

        elif name == "cat":
            encoder = transformer.named_steps["encoder"]
            encoded_names = encoder.get_feature_names_out(columns)
            feature_names.extend(encoded_names.tolist())

    return feature_names


# =========================================================
# VALIDATE PIPELINE
# =========================================================
def validate_pipeline(pipeline: Pipeline) -> None:
    """
    Validate pipeline structure.

    Args:
        pipeline (Pipeline): ML pipeline

    Raises:
        ValueError: If pipeline is invalid
    """
    logger.info("Validating pipeline")

    if not isinstance(pipeline, Pipeline):
        raise ValueError("Provided object is not a valid sklearn Pipeline")

    required_steps = {"preprocessor", "model"}
    actual_steps = set(dict(pipeline.named_steps).keys())

    if not required_steps.issubset(actual_steps):
        raise ValueError(
            f"Pipeline must contain steps: {required_steps}, found: {actual_steps}"
        )

    logger.info("Pipeline validation successful")
