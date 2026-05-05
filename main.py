"""
Main entry point for Customer Churn Prediction System.

Responsibilities:
- Run full end-to-end pipeline
- Orchestrate all modules
- Save outputs (model, metrics, predictions, reports, plots)

Execution:
    python main.py
"""

from __future__ import annotations

import logging

from src.utils import load_config, setup_logging
from src.data_loader import load_data, generate_synthetic_data, save_data
from src.preprocess import preprocess
from src.feature_engineering import create_features
from src.train import train_model
from src.evaluate import evaluate_model, plot_feature_importance
from src.predict import run_prediction
from src.segment import run_segmentation, generate_business_summary
from src.save_model import save_model, save_metrics
from src.visualization import plot_churn_distribution
from src.pipeline import get_feature_names


# =========================================================
# MAIN PIPELINE
# =========================================================
def main() -> None:
    """
    Execute full churn prediction pipeline.
    """
    # =========================
    # LOAD CONFIG
    # =========================
    config = load_config()

    # =========================
    # SETUP LOGGING
    # =========================
    setup_logging(
        config["logging"]["log_file"],
        config["logging"]["log_level"]
    )

    logger = logging.getLogger(__name__)
    logger.info("🚀 Starting Customer Churn Pipeline")

    # =========================
    # LOAD / GENERATE DATA
    # =========================
    try:
        df = load_data(config["paths"]["raw_data"])
    except FileNotFoundError:
        logger.warning("Dataset not found. Generating synthetic dataset...")
        df = generate_synthetic_data(n_samples=100_000)
        save_data(df, config["paths"]["raw_data"])

    # =========================
    # PREPROCESSING
    # =========================
    df = preprocess(df)

    # Save cleaned dataset (NEW)
    df.to_csv(config["paths"]["processed_data"], index=False)
    logger.info(f"Cleaned data saved at: {config['paths']['processed_data']}")

    # =========================
    # EDA PLOT (NEW)
    # =========================
    plot_churn_distribution(
        df,
        "outputs/plots/churn_distribution.png"
    )

    # =========================
    # FEATURE ENGINEERING
    # =========================
    df = create_features(df)

    # Save feature-engineered dataset (NEW)
    df.to_csv(config["paths"]["features_data"], index=False)
    logger.info(f"Feature dataset saved at: {config['paths']['features_data']}")

    # =========================
    # TRAIN MODEL
    # =========================
    model, X_test, y_test = train_model(df)

    # =========================
    # EVALUATE MODEL
    # =========================
    metrics = evaluate_model(model, X_test, y_test)

    # Save metrics separately
    save_metrics(metrics, config["paths"]["metrics_path"])

    # =========================
    # FEATURE IMPORTANCE (NEW)
    # =========================
    preprocessor = model.named_steps["preprocessor"]
    feature_names = get_feature_names(preprocessor)

    plot_feature_importance(
        model,
        feature_names,
        "outputs/plots/feature_importance.png"
    )

    # =========================
    # SAVE MODEL
    # =========================
    save_model(model, config["paths"]["model_path"])

    # =========================
    # PREDICTION (FULL DATA)
    # =========================
    df_pred_input = df.drop(columns=["Churn", "customer_id"])

    df_pred = run_prediction(model, df_pred_input)

    # =========================
    # SEGMENTATION (BUSINESS LAYER)
    # =========================
    df_segmented = run_segmentation(df_pred)

    # =========================
    # SAVE OUTPUTS (UPDATED)
    # =========================

    # Full predictions
    df_segmented.to_csv(
        config["paths"]["predictions_output"],
        index=False
    )

    # Save risk segments only
    df_segmented[
        ["churn_prob", "risk_segment", "recommended_action"]
    ].to_csv(
        "outputs/reports/risk_segments.csv",
        index=False
    )

    # Save business summary
    summary_df = generate_business_summary(df_segmented)
    summary_df.to_csv(
        "outputs/reports/business_summary.csv",
        index=False
    )

    logger.info("✅ Pipeline completed successfully")
    logger.info(f"📊 Metrics: {metrics}")
    logger.info(f"📁 Predictions saved at: {config['paths']['predictions_output']}")


# =========================================================
# ENTRY POINT
# =========================================================
if __name__ == "__main__":
    main()
