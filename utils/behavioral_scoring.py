import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

df = pd.read_csv(DATA_DIR / "customer_features.csv")

def calculate_behavior_score(features_df):
    df = features_df.copy()
    # scaling
    behavior_cols = ["savings_ratio","expense_ratio","income_volatility","expense_volatility","frequency","recency","monetary"]
    scaler = MinMaxScaler()
    score_df = df.copy()

    score_df[behavior_cols] = scaler.fit_transform(score_df[behavior_cols])

    weights = {
    "savings_ratio": 0.35,
    "expense_ratio": 0.25,
    "income_volatility": 0.10,
    "expense_volatility": 0.10,
    "frequency": 0.10,
    "monetary": 0.10,
    "recency": 0.05
    }

    positive_features = ["savings_ratio","frequency","monetary"]
    negative_features = [ "expense_ratio","income_volatility","expense_volatility","recency"]
    score = 0
    for feature in positive_features:
        score += weights[feature] * score_df[feature]
    for feature in negative_features:
        score -= weights[feature] * score_df[feature]
    df["behavior_score"] = score

    scaler = MinMaxScaler()
    df["behavior_score"] = scaler.fit_transform(df[["behavior_score"]])
    return df

def calculate_propensity(features_df):
    df = features_df.copy()
    # df["propensity_to_default"] = 1 - df["behavior_score"] linear inversion uniformly distributes data

    # converting scores to probabilities
    # logistic (sigmoid) transformatiom
    midpoint = 0.5
    steepness = 8  # of the curve
    sigmoid = 1 / (1 + np.exp(steepness * (df["behavior_score"] - midpoint)))
    df["propensity_to_default"] = 0.05 + 0.35 * sigmoid # scaling 
    
    return df

def generate_default_label(features_df):
    df = features_df.copy()
    np.random.seed(42)
    df["loan_default"] = np.random.binomial(n=1,p=df["propensity_to_default"]) # n: no. of trials; p:probability of success
    return df

if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "customer_features.csv")
    df = calculate_behavior_score(df)
    df = calculate_propensity(df)
    df = generate_default_label(df)
    df.to_csv(DATA_DIR / "behavioral_credit_dataset.csv",index=False)
    print(df.head())
    print(df["loan_default"].value_counts())
    print(df["loan_default"].value_counts(normalize=True))

    #print(df["behavior_score"].describe())
    #print(df["propensity_to_default"].describe())

    