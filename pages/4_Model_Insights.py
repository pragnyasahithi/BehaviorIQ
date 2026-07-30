import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import sys
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model" / "saved_models"
df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")

model = joblib.load(MODEL_DIR / "xgboost_model.pkl")

from model.prediction import (
    preprocess_for_classification,
    evaluate_model,)
from model.explainability import cal_fairness_metrics

X_train, X_test, y_train, y_test, training_columns = preprocess_for_classification(df)
metrics = evaluate_model(model, X_test, y_test)

st.title("📊 Model Insights")
st.markdown("""
Evaluate the performance, interpretability, and fairness of the XGBoost credit risk prediction model.
""")

st.subheader("Model Performance")
col1,col2,col3,col4,col5 = st.columns(5)
col1.metric("Accuracy",f"{metrics['accuracy']*100:.2f}%")
col2.metric("Precision",f"{metrics['precision']*100:.2f}%")
col3.metric("Recall",f"{metrics['recall']*100:.2f}%")
col4.metric("F1 Score",f"{metrics['f1_score']*100:.2f}%")
col5.metric("ROC-AUC",f"{metrics['roc_auc']*100:.2f}%")


st.subheader("📋 Classification Report")
report_df = pd.DataFrame(metrics["classification_report"]).transpose()
st.dataframe(report_df.style.format("{:.3f}"),use_container_width=True)
st.info(
    "This report measures the predictive performance of the credit risk model using key evaluation "
    "metrics such as Precision, Recall, F1-Score, and Support. These metrics help determine how "
    "effectively the model distinguishes between low-risk and high-risk customers."
)

st.subheader("Confusion Matrix")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    fig, ax = plt.subplots(figsize=(4,4))
    ConfusionMatrixDisplay(confusion_matrix=metrics["confusion_matrix"]).plot(ax=ax)
    st.pyplot(fig)
st.info(
    "The Confusion Matrix provides a detailed breakdown of prediction outcomes by comparing "
    "actual and predicted classes. It highlights correct approvals, default detections, "
    "false approvals, and false rejections, helping assess the model's strengths and potential risks "
)

y_pred = model.predict(X_test)
customer_info = df.loc[X_test.index, ["gender", "employment_type", "age_group"]]
fairness = cal_fairness_metrics(
    y_true=y_test,
    y_pred=y_pred,
    customer_info=customer_info,
    protected_attribute="gender")
st.subheader("Fairness Metrics")
st.dataframe(fairness,use_container_width=True)

st.success(
"""
The XGBoost model demonstrates strong predictive performance with balanced precision,
recall, and ROC-AUC scores. Feature importance and SHAP explanations improve
interpretability, while fairness metrics help assess model behaviour across
different demographic groups.
"""
)