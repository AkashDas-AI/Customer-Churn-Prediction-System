# Customer Churn Prediction System

## 📌 Project Overview

This project implements a complete **machine learning and analytics pipeline** to predict **customer churn behavior** and transform predictions into **actionable business decisions**.

The objective is to build an end-to-end system that helps businesses:

* Identify customers at risk of leaving
* Understand key drivers of churn
* Take targeted retention actions
* Improve customer lifetime value (LTV)

The system simulates real-world workflows used in:

* Telecom companies
* SaaS platforms
* Subscription businesses
* Fintech applications

---

### 🔄 System Workflow

The project follows an **industry-grade pipeline architecture**:

→ Raw Customer Data
→ Data Cleaning & Preprocessing
→ Feature Engineering (behavior + engagement)
→ Machine Learning Model (Churn Prediction)
→ Evaluation & Insights
→ Customer Segmentation
→ Business Actions
→ Dashboard Visualization

This mirrors real-world churn systems used in production environments .

---

## 📊 Results & Outputs

This section summarizes the key outputs generated from the pipeline.
All results are stored inside the `outputs/` directory for reproducibility.

---

### 🔹 Exploratory Data Analysis (EDA)

Saved plots:

* `outputs/plots/churn_distribution.png`

This plot highlights:

* Distribution of churn vs non-churn customers
* Class imbalance in the dataset
* Baseline understanding before modeling

---

### 🔹 Model Evaluation

Saved plots:

* `outputs/plots/confusion_matrix.png`
* `outputs/plots/roc_curve.png`

Saved metrics:

* `models/metrics.json`

Key observations:

* High Recall (~87%) → Most churners are correctly identified
* ROC-AUC (~0.78) → Strong model ranking capability
* Balanced F1-score → Good trade-off between precision & recall

Metrics reported:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

---

### 🔹 Feature Importance & Interpretation

Saved plot:

* `outputs/plots/feature_importance.png`

Insights:

* Contract type strongly influences churn (monthly contracts churn more)
* Higher monthly charges increase churn probability
* Customers with low tenure are more likely to churn
* Support-related features indicate dissatisfaction

These insights reflect real-world churn drivers such as:

→ Engagement
→ Pricing sensitivity
→ Customer experience

---

### 🔹 Churn Probability Distribution

This visualization (dashboard-based) shows:

* Spread of predicted churn probabilities
* Confidence levels of the model
* Natural grouping of customers into risk bands

This is used to understand **how risky the customer base is overall**.

---

### 🔹 Customer Segmentation & Business Insights

Saved files:

* `outputs/reports/churn_predictions.csv`
* `outputs/reports/risk_segments.csv`
* `outputs/reports/business_summary.csv`

The system segments customers into:

* High Risk
* Medium Risk
* Low Risk

---

### 💼 Business Actions (Key Insight Layer)

Each segment is mapped to real-world actions:

* **High Risk**
  → Offer discounts
  → Provide priority support
  → Trigger retention campaigns

* **Medium Risk**
  → Send engagement emails
  → Promote product features
  → Encourage usage

* **Low Risk**
  → Loyalty programs
  → Upselling opportunities

👉 This transforms the project from a **prediction model → decision system**

---

### 🔹 Dashboard (Streamlit)

## 📊 Dashboard Preview

![Dashboard](images/dashboard_main.png)

The project includes a **Power BI-style interactive dashboard** with:

* KPI cards (Total customers, churn rate, etc.)
* Risk segmentation visualization
* Churn probability distribution
* Filter controls (risk segments)
* Real-time churn prediction panel

This simulates a **real business intelligence dashboard used by analysts and stakeholders**.

---

## 🛠 Tools & Technologies

* Python
* pandas, NumPy
* scikit-learn (ML models)
* Matplotlib, Seaborn, Altair (visualization)
* Streamlit (dashboard)
* Joblib (model persistence)
* YAML (configuration management)

---

## ▶️ How to Run

1. Clone or download the project

2. Install dependencies:

   ```
   pip install -r requirements.txt
   ```

3. Run the full pipeline:

   ```
   python main.py
   ```

4. Launch the dashboard:

   ```
   streamlit run app/streamlit_app.py
   ```

---

## 📂 Project Structure

```
Customer-Churn-Prediction-System/
│
├── app/
│   ├── streamlit_app.py
│   └── utils_app.py
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   │   └── churn_raw.csv
│   │
│   ├── processed/
│   │   ├── churn_clean.csv
│   │   └── churn_features.csv
│   │
│   └── README.md
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── segment.py
│   ├── visualization.py
│   ├── save_model.py
│   └── utils.py
│
├── models/
│   ├── churn_model.pkl
│   └── metrics.json
│
├── outputs/
│   ├── plots/
│   │   ├── churn_distribution.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   └── feature_importance.png
│   │
│   ├── reports/
│   │   ├── churn_predictions.csv
│   │   ├── risk_segments.csv
│   │   └── business_summary.csv
│   │
│   └── churn_pipeline.log
│
├── images/
│   └── dashboard_main.png
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## 📌 Key Highlights

* End-to-end ML pipeline (data → model → business actions)
* Feature engineering based on real customer behavior
* Focus on **recall (business-critical metric)**
* Conversion of predictions into actionable insights
* Clean modular architecture (`src/`)
* Reproducible outputs (plots + reports)
* Interactive dashboard (Streamlit)

---

## 📌 Author

Akash Das
