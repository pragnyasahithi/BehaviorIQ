# SHAP EXPLAINABILITY

import pandas as pd
import numpy as np
import shap

def create_explainer(model):
    explainer = shap.TreeExplainer(model)
    return explainer

def calculate_shap_values(explainer,X_test): 
    shap_values = explainer(X_test)
    return shap_values

def gen_customer_explanation(shap_values, customer_index): # explain customer prediction using shap values and return df
    customer = shap_values[customer_index]
    explanation = pd.DataFrame({
        "feature": customer.feature_names,
        "feature_value": customer.data,
        "shap_value": customer.values
    })
    explanation["impact"] = np.where(explanation["shap_value"] > 0,"Higher Default Risk","Lower Default Risk")
    explanation["abs_shap"] = explanation["shap_value"].abs()
    explanation = explanation.sort_values("abs_shap",ascending=False)
    return explanation

def gen_nlp_summary(loan_approved): 
    if loan_approved:
        return ("The customer shows a favourable financial profile. ")
    else:
        return ("The customer presents an elevated credit risk. ")

def cal_fairness_metrics(y_true, y_pred, customer_info, protected_attribute="gender"):
    df = customer_info.copy()
    df["y_true"] = y_true.values
    df["y_pred"] = y_pred
    df["approved"] = (df["y_pred"] == 0).astype(int)
    # Grouping
    metrics = df.groupby(protected_attribute).agg(
        total_count=("y_true", "count"),
        approval_rate=("approved", "mean"),
        actual_default_rate=("y_true", "mean")).reset_index()
    return metrics

def calculate_confidence_score(model, X_test, customer_index):
    probabilities = model.predict_proba(X_test)[customer_index]
    no_default_prob = probabilities[0]
    default_prob = probabilities[1]

    if no_default_prob >= default_prob:
        prediction = "Approved"
        confidence = no_default_prob
    else:
        prediction = "Review / Reject"
        confidence = default_prob
    return {
        "prediction": prediction,
        "confidence": round(confidence * 100, 2),
        "probabilities": {
            "No Default": round(no_default_prob * 100, 2),
            "Default": round(default_prob * 100, 2)
        }
    }

def summarize_contributions(explanation_df):
    explanation = explanation_df.copy()
    ignore = ("age_group_", "gender_", "employment_type_", "segment_")
    explanation = explanation[~explanation["feature"].str.startswith(ignore)]

    risk_text = {
        "behavior_score": "Low overall financial behaviour score",
        "savings_ratio": "Low savings ratio",
        "expense_ratio": "High expense ratio",
        "income_volatility": "Unstable income",
        "expense_volatility": "Inconsistent spending",
        "recency": "Long gaps between transactions",
        "frequency": "Low transaction frequency",
        "monetary": "Low transaction volume",
        "entertainment_ratio": "High entertainment spending",
        "food_ratio": "High food spending",
        "groceries_ratio": "High grocery spending",
        "healthcare_ratio": "High healthcare spending",
        "rent_ratio": "High housing expenses",
        "transportation_ratio": "High transportation expenses"
    }

    strength_text = {
        "behavior_score": "Strong overall financial behaviour",
        "savings_ratio": "High savings ratio",
        "expense_ratio": "Controlled spending",
        "income_volatility": "Stable income",
        "expense_volatility": "Consistent spending",
        "recency": "Recent financial activity",
        "frequency": "Regular transaction history",
        "monetary": "Healthy transaction volume",
        "entertainment_ratio": "Controlled entertainment spending",
        "food_ratio": "Balanced food spending",
        "groceries_ratio": "Balanced grocery spending",
        "healthcare_ratio": "Responsible healthcare spending",
        "rent_ratio": "Affordable housing expenses",
        "transportation_ratio": "Efficient transportation spending"
    }
    risk = (explanation[explanation["shap_value"] > 0].head(3)["feature"].tolist())
    protective = (explanation[explanation["shap_value"] < 0].head(3)["feature"].tolist())
    strengths = [
        strength_text.get(feature, feature.replace("_", " ").title())
        for feature in protective]
    risks = [
        risk_text.get(feature, feature.replace("_", " ").title())
        for feature in risk]
    return {
        "strengths": strengths,
        "risks": risks
    }

def generate_recommendations(explanation_df, top_n=3):
    RECOMMENDATION_MAP = {
        "avg_monthly_income":
            "Increase stable monthly income through consistent employment or additional income sources.",

        "income_volatility":
            "Maintain a more stable income to improve financial reliability.",

        "avg_monthly_expenses":
            "Reduce unnecessary monthly expenses to improve financial health.",

        "expense_volatility":
            "Keep monthly spending more consistent and avoid large fluctuations.",

        "savings_ratio":
            "Increase the proportion of income saved each month.",

        "expense_ratio":
            "Reduce the percentage of income spent on expenses.",

        "recency":
            "Maintain regular financial activity and avoid long periods of inactivity.",

        "frequency":
            "Continue making regular and consistent financial transactions.",

        "monetary":
            "Maintain healthy transaction values and consistent cash flow.",

        "entertainment_ratio":
            "Reduce discretionary spending on entertainment.",

        "food_ratio":
            "Monitor food expenses and avoid unnecessary spending.",

        "groceries_ratio":
            "Plan grocery purchases to optimise monthly spending.",

        "healthcare_ratio":
            "Manage healthcare expenses through budgeting where possible.",

        "rent_ratio":
            "Reduce housing costs where feasible to improve disposable income.",

        "transportation_ratio":
            "Optimise transportation expenses through cost-effective alternatives.",

    }
    IGNORE_FEATURES = {
        "gender",
        "age_group",
        "employment_type",
        "cutomer_id"
    }
    recommendations = []
    risk_features = explanation_df[explanation_df["shap_value"] > 0]
    for feature in risk_features["feature"].head(top_n):
        if feature in IGNORE_FEATURES:
            continue
        if feature in RECOMMENDATION_MAP:
            recommendations.append(RECOMMENDATION_MAP[feature])
    if not recommendations:
        recommendations.append("No significant behavioural risk factors were identified.")
        
    return recommendations
