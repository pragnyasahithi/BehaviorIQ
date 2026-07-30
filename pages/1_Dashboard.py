import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")

st.markdown("""
#### Behaviour-Based Credit Intelligence System
Analyses customer financial behaviour to identify spending patterns,
segment customers based on financial habits, predict credit default risk using machine learning, 
and provide transparent AI explanations for every prediction.
""")

st.subheader("Project Highlights")
st.markdown("""
- Behaviour-based credit risk assessment
- Customer segmentation using KMeans clustering
- Credit default prediction using XGBoost
- SHAP-powered explainability
- Transparent credit recommendations
""")

st.subheader("Tech Stack")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
**Machine Learning**
- XGBoost
- KMeans
- PCA
- SHAP
""")
with col2:
    st.markdown("""
**Python Libraries**
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
""")
with col3:
    st.markdown("""
**Framework**
- Streamlit

**Model Persistence**
- Joblib
""")

st.write("")
st.write("") 

col1, col2, col3, col4 = st.columns(4)
col1.metric(label = "Total Customers", value=len(df))
col2.metric(label="Total Transactions",value=len(df))
avg_score = df["behavior_score"].mean()
col3.metric(label="Avg Behaviour Score",value=f"{avg_score:.2f}")
default_rate = df["loan_default"].mean() * 100
col4.metric(label="Default Rate",value=f"{default_rate:.1f}%")

col1, col2 = st.columns(2)
with col1: 
    st.subheader("Behaviour Score Distribution")
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(df["behavior_score"],bins=20,edgecolor="black")
    ax.set_title("Distribution of Behaviour Scores")
    ax.set_xlabel("Behaviour Score")
    ax.set_ylabel("Number of Customers")
    st.pyplot(fig)
    st.info("The behaviour score summarises a customer's financial habits."
            "Higher scores indicate stronger savings behaviour and more stable spending patterns.")
    

with col2:
    cluster_names = {
    0: "Stable Savers",
    1: "Variable Earners",
    2: "High-Risk Spenders"
        }
    df["segment"] = df["cluster"].map(cluster_names)
    st.subheader("Customer Segment Distribution")
    segment_counts = df["segment"].value_counts()
    fig, ax = plt.subplots(figsize=(6,4.3))
    ax.bar(segment_counts.index,segment_counts.values)
    ax.set_xlabel("Customer Segment")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Distribution by Behavioural Segment")
    fig.tight_layout()
    st.pyplot(fig)
    st.info("Customers are grouped into behavioural segments using KMeans clustering "
            "based on income, spending habits, savings behaviour, and financial stability.") 

st.write("") 

st.subheader("System Workflow")
st.markdown("""
```text
Synthetic Transaction Data
        ↓
Feature Engineering
        ↓
Behaviour Score Calculation
        ↓
Customer Segmentation (KMeans)
        ↓
Credit Risk Prediction (XGBoost)
        ↓
SHAP Explainability
        ↓
Recommendations
""")

st.subheader("📋 Dataset Preview")
st.info("""
    This project uses a synthetically generated financial transaction dataset created to simulate real-world 
    customer banking behaviour. 
    The dataset contains 1,000 customers with 12 months of transaction history, including income patterns, 
    spending behaviour, savings habits, demographic attributes, and simulated credit default outcomes.
    """)
preview_cols = [
    "customer_id",
    "avg_monthly_income",
    "behavior_score",
    "segment",
    "loan_default"]
st.dataframe(df[preview_cols].head(10),use_container_width=True, hide_index=True)
