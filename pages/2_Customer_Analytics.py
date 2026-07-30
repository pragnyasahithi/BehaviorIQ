import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model" / "saved_models"
df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")

scaler = joblib.load(MODEL_DIR / "segmentation_scaler.pkl")
pca = joblib.load(MODEL_DIR / "pca.pkl")
kmeans = joblib.load(MODEL_DIR / "kmeans_model.pkl")
segmentation_features = joblib.load(MODEL_DIR / "segmentation_features.pkl")


st.set_page_config(page_title="📈 Customer Analytics")

st.title("📈 Customer Analytics")
st.markdown("""
Explore customer financial behaviour, identify behavioural segments,and understand spending
patterns discovered through KMeans clustering. 
""")

col1,col2,col3 = st.columns(3)
col1.metric("Customers",len(df))
col2.metric("Average Income",f"₹{df['avg_monthly_income'].mean():,.0f}")
col3.metric("Average Expenses",f"₹{df['avg_monthly_expenses'].mean():,.0f}")

st.write("")

st.subheader("PCA Cluster Visualization")
scaled = scaler.transform(df[segmentation_features])
pca_data = pca.transform(scaled)
clusters = kmeans.predict(scaled)
pca_df = pd.DataFrame({"PC1": pca_data[:, 0],"PC2": pca_data[:, 1],"segment": df["segment"]})
segment_colors = {
    "Stable Savers": "green",
    "Variable Earners": "orange",
    "High-Risk Spenders": "red"
}
col1, col2, col3 = st.columns([1, 4, 1])
with col2:
    fig, ax = plt.subplots(figsize=(11,8))
    for segment in pca_df["segment"].unique():
        cluster_data = pca_df[pca_df["segment"] == segment]
        scatter = ax.scatter(cluster_data["PC1"],cluster_data["PC2"],color=segment_colors[segment],label=segment,alpha=0.7)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Customer Segments (PCA)")
    ax.legend(title="Customer Segment",fontsize=10,title_fontsize=11,loc="upper left",bbox_to_anchor=(1.02, 0.5))
    st.pyplot(fig)

st.info(
    "The PCA plot reduces multiple financial features into two dimensions to visualise customer segments. "
    "Each point represents a customer, and customers with similar financial behaviour are grouped together.")


st.subheader("Segment Statisctics")
segment_summary = (
    df.groupby("segment")
    .agg({
        "customer_id": "count",
        "behavior_score": "mean",
        "savings_ratio": "mean",
        "expense_ratio": "mean",
    })
    .rename(columns={
        "customer_id": "Customers",
        "behavior_score": "Behaviour Score",
        "savings_ratio": "Savings Ratio",
        "expense_ratio": "Expense Ratio",

    })
)
segment_summary = segment_summary.round(2)
st.dataframe(segment_summary,use_container_width=True)
st.info(
    "This table summarises the key financial characteristics of each customer segment, "
    "including customer population, expenses ratio, savings behaviour, and overall "
    "behaviour score. It provides a high-level view of how financial profiles differ across segments."
)

segment_profile = (df.groupby("segment")[["behavior_score", "savings_ratio", "expense_ratio"]].mean())
st.subheader("Segment Profile Comparison")
st.bar_chart(segment_profile)
st.info(
    "Segment Profile Comparison visualises the average behavioural characteristics of each "
    "customer segment. By comparing metrics such as behaviour score, savings ratio, and "
    "expense ratio, it becomes easier to understand the financial habits, spending behaviour, "
    "and relative risk levels associated with each group."
)
