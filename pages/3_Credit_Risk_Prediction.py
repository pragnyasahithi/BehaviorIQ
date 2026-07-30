import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model" / "saved_models"
df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")

model = joblib.load(MODEL_DIR / "xgboost_model.pkl")
from model.inference import predict_customer
from model.prediction import recommendation

st.markdown("""
<style>

/* Metric cards */
[data-testid="stMetric"] {
    padding: 0.5rem 0.25rem;
}

/* Metric labels */
[data-testid="stMetricLabel"] p {
    font-size: 14px !important;
    font-weight: 500 !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    font-size: 22px !important;
    font-weight: 600 !important;
    line-height: 1.2 !important;

    /* Prevent text truncation */
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
}

/* Metric delta (if used later) */
[data-testid="stMetricDelta"] {
    font-size: 13px !important;
}

</style>
""", unsafe_allow_html=True)

st.title("Credit Risk Prediction")
st.markdown("""
Select a customer to analyse their financial behaviour, predict credit default risk,
and understand the AI model's decision through explainable machine learning.
""")
customer_id = st.selectbox("Select Customer",sorted(df["customer_id"].unique()))
customer = df[df["customer_id"] == customer_id]

st.subheader("👤 Customer Information")
col1,col2,col3,col4 = st.columns(4)
col1.metric("Customer ID",customer.iloc[0]["customer_id"])
col2.metric("Employment",customer.iloc[0]["employment_type"])
col3.metric("Gender",customer.iloc[0]["gender"])
col4.metric("Age Group",customer.iloc[0]["age_group"])

result = predict_customer(customer)

st.subheader("📊 Credit Intelligence Summary")
col1,col2,col3 = st.columns(3)
col1.metric("Behaviour Score",f"{customer.iloc[0]['behavior_score']*100:.1f}/100")
cluster_names = {
    0: "Stable Savers",
    1: "Variable Earners",
    2: "High-Risk Spenders"
        }
segment = cluster_names[customer.iloc[0]["cluster"]]
col2.metric("Customer Segment",segment)
probability = result["default_probability"]
if probability < 0.20:
    risk = "Low"
elif probability < 0.50:
    risk = "Medium"
else:
    risk = "High"
col3.metric("Risk Level",risk)

col1,col2,col3,col4 = st.columns(4)
col1.metric("Avg Income", f"₹{customer.iloc[0]['avg_monthly_income']:,.0f}")
col2.metric("Avg Expenses", f"₹{customer.iloc[0]['avg_monthly_expenses']:,.0f}")
col3.metric("Savings Ratio",f"{customer.iloc[0]['savings_ratio']:.2f}")
col4.metric("Expense Ratio",f"{customer.iloc[0]['expense_ratio']:.2f}")

st.subheader("Prediction Results")
col1,col2,col3,col4 = st.columns(4)
predicted_status = ("No Default"
    if result["prediction"] == 0
    else "Default")
col1.metric("Predicted Status",predicted_status)
decision = recommendation(result["default_probability"])
col2.metric("Lending Decision",decision)
col3.metric("Default Probability",f"{result["default_probability"]*100:.2f}%")
col4.metric("Confidence",f"{result['confidence']:.2f}%")

st.subheader("SHAP Explainability")
st.info(result["summary"])
st.dataframe(result["explanation"])

st.markdown("### Credit Insights")
contributions = result["contributions"]
col1, col2 = st.columns(2)
with col1:
    st.markdown("## ✅ Top Strengths")
    for strength in contributions["strengths"]:
        st.success(strength)
with col2:
    st.markdown("## ⚠️ Key Risk Factors")
    for risk in contributions["risks"]:
        st.warning(risk)

st.subheader("💡 Personalised Recommendations")
for rec in result["recommendations"]:
    st.success(rec)
