# BEHAVIORAL SEGMENTATION (KMEANS)

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")

def preprocess_for_segmentation(features_df):
    numeric_cols = ["avg_monthly_income","income_volatility","avg_monthly_expenses","expense_volatility",
                    "savings_ratio","expense_ratio","recency","frequency","monetary","behavior_score"]
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(features_df[numeric_cols])
    joblib.dump(scaler,"model/saved_models/segmentation_scaler.pkl")
    joblib.dump(numeric_cols,"model/saved_models/segmentation_features.pkl")
    return scaled_data, scaler, numeric_cols

def train_segmentation_model(scaled_data, num_clusters=3):
    scaled_data
    kmeans = KMeans(n_clusters=num_clusters,random_state=42,n_init=10)
    clusters = kmeans.fit_predict(scaled_data)
    silhouette = silhouette_score(scaled_data,clusters)
    joblib.dump(kmeans,"model/saved_models/kmeans_model.pkl")
    return kmeans, clusters, silhouette

def apply_pca(scaled_data, n_components=3):
    pca = PCA(n_components=n_components, random_state=42)
    pca_result = pca.fit_transform(scaled_data)
    joblib.dump(pca,"model/saved_models/pca.pkl")
    return pca, pca_result

def assigning_segment_lables(features_df, clusters):
    df = features_df.copy()
    df["cluster"] = clusters
    cluster_means = df.groupby("cluster")[["behavior_score","savings_ratio","expense_ratio","income_volatility",
                                           "expense_volatility","avg_monthly_income","avg_monthly_expenses"]].mean()

    # Stable Savers
    stable_score = (
        cluster_means["behavior_score"] * 0.40
        + cluster_means["savings_ratio"] * 0.30
        - cluster_means["expense_ratio"] * 0.20
        - cluster_means["expense_volatility"] * 0.10
    )
    stable_cluster = stable_score.idxmax()

    # High Risk Spenders
    risk_score = (
        (1 - cluster_means["behavior_score"]) * 0.40
        + cluster_means["expense_ratio"] * 0.35
        + cluster_means["expense_volatility"] * 0.15
        + (1 - cluster_means["savings_ratio"]) * 0.10
    )
    risk_score = risk_score.drop(index=stable_cluster)
    risk_cluster = risk_score.idxmax()

    # Variable Earners
    remaining = [
        c for c in cluster_means.index
        if c not in [stable_cluster, risk_cluster]]
    variable_cluster = (cluster_means.loc[ remaining,"income_volatility"].idxmax())

    labels_map = {
        stable_cluster: "Stable Savers",
        variable_cluster: "Variable Earners",
        risk_cluster: "High-Risk Spenders"
    }

    df["segment"] = df["cluster"].map(labels_map)
    return df