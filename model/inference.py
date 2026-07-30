import joblib
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model" / "saved_models"
df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")

from utils.behavioral_scoring import calculate_behavior_score
from model.explainability import (
    create_explainer,
    calculate_shap_values,
    gen_customer_explanation,
    gen_nlp_summary,
    cal_fairness_metrics,
    summarize_contributions,
    calculate_confidence_score,
    generate_recommendations
)

def load_models():
    models = {
        "kmeans": joblib.load(MODEL_DIR / "kmeans_model.pkl"),
        "scaler": joblib.load(MODEL_DIR / "segmentation_scaler.pkl"),
        "pca": joblib.load(MODEL_DIR / "pca.pkl"),
        "xgboost": joblib.load(MODEL_DIR / "xgboost_model.pkl"),
        "training_columns": joblib.load(MODEL_DIR / "training_columns.pkl")
    }
    return models

def preprocess_segmentation(customer_df, models):
    customer_df = calculate_behavior_score(customer_df)
    numeric_cols = joblib.load("model/saved_models/segmentation_features.pkl")
    scaled_data = models["scaler"].transform(customer_df[numeric_cols])
    return customer_df, scaled_data

def preprocess_customer_for_prediction(customer_df, segment,models):
    df = customer_df.copy()
    df["segment"] = segment
    cat_cols = ["employment_type", "gender", "age_group", "segment"]
    df = pd.get_dummies(df,columns=cat_cols,drop_first=True)
    df = df.reindex(columns=models["training_columns"],fill_value=0)
    return df

def predict_segment(models, scaled_data):
    segment = models["kmeans"].predict(scaled_data)[0]
    return segment

def predict_credit_risk(models, customer_data):
    prediction = models["xgboost"].predict(customer_data)[0]
    probability = models["xgboost"].predict_proba(customer_data)[0][1]
    return prediction, probability

def predict_customer(customer_df):
    models = load_models()
    customer_df, scaled_data = preprocess_segmentation(customer_df, models)
    segment = predict_segment(models, scaled_data)
    customer_processed = preprocess_customer_for_prediction(customer_df,segment,models)
    prediction, probability = predict_credit_risk(models,customer_processed)
    explainer = create_explainer(models["xgboost"])
    shap_values = calculate_shap_values(explainer,customer_processed)
    explanation = gen_customer_explanation(shap_values,customer_index=0)
    loan_approved = prediction == 0
    summary = gen_nlp_summary(loan_approved)
    contributions = summarize_contributions(explanation)
    confidence_result = calculate_confidence_score(models["xgboost"],customer_processed,customer_index=0)
    recommendations = generate_recommendations(explanation)

    return {
        "segment": segment,
        "prediction": prediction,
        "default_probability": probability,
        "confidence": confidence_result["confidence"],
        "confidence_details": confidence_result,
        "summary": summary,
        "contributions": contributions,
        "explanation": explanation,
        "recommendations": recommendations
    }

'''
if __name__ == "__main__":
    customer = pd.DataFrame({
    "avg_monthly_income": [50000],
    "income_volatility": [0.15],
    "avg_monthly_expenses": [30000],
    "expense_volatility": [0.10],
    "savings_ratio": [0.40],
    "expense_ratio": [0.60],
    "recency": [30],
    "frequency": [12],
    "monetary": [150000],
    "employment_type": ["Salaried"],
    "gender": ["Male"],
    "age_group": ["26-35"]
})

result = predict_customer(customer)
print(result)

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")
    customer = df.iloc[[0]].copy()
    customer = customer.drop(
        columns=["loan_default", "propensity_to_default"],
        errors="ignore")
    result = predict_customer(customer)
    print(result)

'''