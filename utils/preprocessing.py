import pandas as pd
import numpy as np

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

df = pd.read_csv(DATA_DIR / "synthetic_data.csv")

df.head()
df.info()
df.shape
df.isnull().sum()


def preprocess_transactions(df_transactions):
    # missing value
    df_transactions["transaction_amount"] = (df_transactions["transaction_amount"].fillna(0))

    # convert transaction_date to datetime
    df_transactions['transaction_date'] = pd.to_datetime(df_transactions['transaction_date'])

    # sorting
    df_transactions = df_transactions.sort_values(by=["customer_id","transaction_date"])

    # cleaning
    df_transactions = df_transactions[df_transactions["transaction_amount"] > 0]

    # standardizing
    df_transactions["transaction_category"] = (df_transactions["transaction_category"].str.strip().str.title())

    # validation
    assert df_transactions["customer_id"].notnull().all()
    assert (df_transactions["transaction_amount"] >= 0).all()

    # splitting income and expense transactions
    income_df = df_transactions[df_transactions["transaction_category"] == "Income"]
    expense_df = df_transactions[df_transactions["transaction_category"] != "Income"]


    return df_transactions

if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "synthetic_data.csv")
    df_transactions = preprocess_transactions(df)
    df_transactions.to_csv(DATA_DIR / "preprocessed_data.csv", index=False)
    print(df_transactions.head())
    print(df_transactions.shape)

