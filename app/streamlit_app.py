"""
Streamlit Dashboard - Customer Churn Prediction System

Power BI-style dashboard with:
- KPI cards
- Interactive filters
- Real-time prediction
- Customer segmentation insights

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import altair as alt  # NEW: for proper histogram visualization

from app.utils_app import (
    load_model,
    run_inference_pipeline,
    format_output
)

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="Customer Churn Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "models/churn_model.pkl"
DATA_PATH = "outputs/reports/churn_predictions.csv"


# =========================================================
# LOAD DATA
# =========================================================
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model = load_model(MODEL_PATH)
df = load_data()


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Controls")

segment_filter = st.sidebar.multiselect(
    "Filter by Risk Segment",
    options=df["risk_segment"].unique(),
    default=df["risk_segment"].unique()
)

df_filtered = df[df["risk_segment"].isin(segment_filter)]


# =========================================================
# HEADER
# =========================================================
st.title("📊 Customer Churn Intelligence Dashboard")
st.markdown("Real-time churn prediction and customer risk segmentation")

# =========================================================
# KPI SECTION
# =========================================================
col1, col2, col3, col4 = st.columns(4)

total_customers = len(df_filtered)
high_risk = (df_filtered["risk_segment"] == "High Risk").sum()
churn_rate = df_filtered["churn_prediction"].mean() * 100
avg_prob = df_filtered["churn_prob"].mean() * 100

col1.metric("Total Customers", total_customers)
col2.metric("High Risk Customers", high_risk)
col3.metric("Churn Rate (%)", f"{churn_rate:.2f}")
col4.metric("Avg Churn Probability (%)", f"{avg_prob:.2f}")


# =========================================================
# MAIN CHARTS
# =========================================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customer Segmentation")
    seg_counts = df_filtered["risk_segment"].value_counts()
    st.bar_chart(seg_counts)

with col2:
    st.subheader("Churn Probability Distribution")

    # FIXED: Proper histogram instead of dense line plot
    hist = alt.Chart(df_filtered).mark_bar(opacity=0.85).encode(
        alt.X(
            "churn_prob:Q",
            bin=alt.Bin(maxbins=40),
            title="Churn Probability"
        ),
        alt.Y(
            "count()",
            title="Number of Customers"
        ),
        tooltip=["count()"]
    ).properties(
        height=300
    )

    st.altair_chart(hist, use_container_width=True)


# =========================================================
# TABLE VIEW
# =========================================================
st.subheader("Customer Predictions")
st.dataframe(df_filtered.head(100), use_container_width=True)


# =========================================================
# REAL-TIME PREDICTION PANEL
# =========================================================
st.markdown("---")
st.header("🔮 Predict Customer Churn")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.slider("Tenure (months)", 1, 72, 12)
    monthly = st.slider("Monthly Charges", 20, 120, 70)

with col2:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col3:
    support = st.slider("Support Tickets", 0, 10, 2)
    tech = st.selectbox("Tech Support", ["Yes", "No"])
    security = st.selectbox("Online Security", ["Yes", "No"])


if st.button("Predict"):
    input_data = {
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": tenure * monthly,
        "Contract": contract,
        "PaymentMethod": "Electronic check",
        "InternetService": internet,
        "SupportTickets": support,
        "TechSupport": tech,
        "OnlineSecurity": security
    }

    result_df = run_inference_pipeline(model, input_data)
    result = format_output(result_df)

    st.success("Prediction Complete")

    col1, col2, col3 = st.columns(3)

    col1.metric("Churn Probability", f"{result['churn_probability']}%")
    col2.metric("Prediction", result["prediction"])
    col3.metric("Risk Segment", result["risk_segment"])

    st.info(f"Recommended Action: {result['recommended_action']}")
