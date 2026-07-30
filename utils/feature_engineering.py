import pandas as pd
import numpy as np

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

df = pd.read_csv(DATA_DIR / "preprocessed_data.csv")

df["transaction_date"] = pd.to_datetime(df["transaction_date"])

def engineer_features(df_transactions):

    df_transactions["month"] = (df_transactions["transaction_date"].dt.month)

    income_df = df_transactions[df_transactions["transaction_category"] == "Income"]
    expense_df = df_transactions[df_transactions["transaction_category"] != "Income"]

    # monthly income
    monthly_income = income_df.groupby(["customer_id","month"])["transaction_amount"].sum().reset_index()
    monthly_income.rename(columns={"transaction_amount": "monthly_income"}, inplace=True)

    # monthly expenses
    monthly_expenses = expense_df.groupby(["customer_id","month"])["transaction_amount"].sum().reset_index()    
    monthly_expenses.rename(columns={"transaction_amount": "monthly_expenses"}, inplace=True)

    # income statistics
    income_stats = monthly_income.groupby("customer_id")["monthly_income"].agg(["mean", "std"]).reset_index()
    income_stats.rename(columns={"mean": "avg_monthly_income", "std": "income_std"}, inplace=True)
    income_stats["income_volatility"] = income_stats["income_std"] / income_stats["avg_monthly_income"]
    income_stats.drop(columns=["income_std"], inplace=True)

    # expense statistics
    expense_stats = monthly_expenses.groupby("customer_id")["monthly_expenses"].agg(["mean","std"]).reset_index()
    expense_stats.rename(columns={"mean": "avg_monthly_expenses", "std": "expense_std"}, inplace=True)
    expense_stats["expense_volatility"] = expense_stats["expense_std"] / expense_stats["avg_monthly_expenses"]
    expense_stats.drop(columns=["expense_std"], inplace=True)

    # merging
    features = income_stats.merge(expense_stats, on="customer_id", how="left")
    features.fillna(0,inplace=True)


    # savings ratio
    features["savings_ratio"] = (features["avg_monthly_income"] - features["avg_monthly_expenses"]) / features["avg_monthly_income"]
    features["savings_ratio"] = features["savings_ratio"].clip(lower=-1, upper=1)

    # expense ratio
    features["expense_ratio"] = features["avg_monthly_expenses"] / features["avg_monthly_income"]

    # rfm features
    max_date = df_transactions["transaction_date"].max()

    rfm = expense_df.groupby("customer_id").agg({
        "transaction_date": lambda x: (max_date - x.max()).days,
        "transaction_id": "count",
        "transaction_amount": "sum"
    }).reset_index()
    rfm.columns = ['customer_id', 'recency', 'frequency', 'monetary']

    # merging features
    features = features.merge(rfm, on="customer_id", how="left")
    features.fillna(0, inplace=True)

    # spending category ratio
    category_spending = (
    expense_df
    .groupby(
        ["customer_id", "transaction_category"])["transaction_amount"]
        .sum().unstack(fill_value=0))
    total_expenses = category_spending.sum(axis=1)
    category_ratios = category_spending.div(total_expenses, axis=0).fillna(0).reset_index()
    # renaming columns
    category_ratios.columns = ['customer_id'] + [f"{col.lower()}_ratio" for col in category_ratios.columns[1:]]
    features = features.merge(category_ratios, on="customer_id", how="left").fillna(0)

    # metadata
    metadata = (
    df_transactions[
        [
            "customer_id",
            "employment_type",
            "gender",
            "age_group"
        ]
    ]
    .drop_duplicates())

    features = features.merge(metadata, on="customer_id", how="left")
    return features

if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "preprocessed_data.csv")
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    features = engineer_features(df)
    features.to_csv(DATA_DIR / "customer_features.csv",index=False)
    print(features.head())
    print(features.shape)
    