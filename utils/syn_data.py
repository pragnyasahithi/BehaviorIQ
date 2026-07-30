import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

def gen_synthetic_data(num_customers=1000, months=12):
    np.random.seed(42)
    random.seed(42)

    customer_list = []

    #Customer Generation
    
    employment_types = ['Gig'] * int(num_customers * 0.5) + ['Salaried'] * int(num_customers * 0.3) + ['Self-employed'] * int(num_customers * 0.2)
    np.random.shuffle(employment_types)
    genders = ["Male", "Female"]
    age_groups = ["18-25", "26-40", "41-60", "60+"]

    # Transaction Generation

    income_category = "Income"
    expense_categories = ["Rent", "Food", "Groceries", "Entertainment", 
                          "Healthcare", "Transportation"]
    transactions_list = []
    transaction_counter= 1

    for i in range(num_customers):
        customer_id = f"CUST_{i:04d}"
        emp_type = employment_types[i]
        gender = np.random.choice(genders, p=[0.5, 0.5])
        age_group = np.random.choice(age_groups, p=[0.25, 0.45, 0.25, 0.05])

        if emp_type == "Salaried":
        
                    monthly_income_mean = np.random.uniform(40000, 100000)
                    income_volatility = np.random.uniform(0.01, 0.05)
                    monthly_transaction_count = np.random.randint(15, 25)
        
        elif emp_type == "Gig":
        
                    monthly_income_mean = np.random.uniform(20000, 60000)
                    income_volatility = np.random.uniform(0.2, 0.5)
                    monthly_transaction_count = np.random.randint(20, 35)
        
        else: # self employed
        
                    monthly_income_mean = np.random.uniform(30000, 120000)
                    income_volatility = np.random.uniform(0.1, 0.4)
                    monthly_transaction_count = np.random.randint(10, 25)
                    

        customer_list.append({
            "customer_id": customer_id,
            "employment_type": emp_type,
            "gender": gender,
            "age_group": age_group,
        })

        for month in range(1, months + 1):
            current_month_income = max(5000,
                                       np.random.normal(
                                           monthly_income_mean, monthly_income_mean * income_volatility))
            month_start = datetime(2026, month, 1)

            income_transaction_count = 1 if emp_type == "Salaried" else np.random.randint(2, 6)
            income_amount = np.random.dirichlet(np.ones(income_transaction_count)) * current_month_income

            for amount in income_amount: 
                if emp_type == "Salaried":
                    income_date = month_start + timedelta(days=np.random.randint(0, 5))
                else:
                    income_date = month_start + timedelta(days=np.random.randint(0, 28))

                transactions_list.append({
                    "transaction_id": f"TXN{transaction_counter:06d}",
                    "customer_id": customer_id,
                    "transaction_date": income_date,
                    "transaction_amount": round(amount, 2),
                    "transaction_category": income_category,
                    "month": month
            })
                transaction_counter += 1


            risk_profile = np.random.choice(["stable", "variable", "risky"],p=[0.35, 0.30, 0.35])
            if risk_profile == "stable":
                expense_ratio = np.random.uniform(0.40, 0.55)
            elif risk_profile == "variable":
                expense_ratio = np.random.uniform(0.55, 0.70)
            else:
                expense_ratio = np.random.uniform(0.75, 0.95)

            total_monthly_expenses = current_month_income * expense_ratio
            expense_transaction_count = max(1, monthly_transaction_count - income_transaction_count)
            expense_amounts = np.random.dirichlet(np.ones(expense_transaction_count)) * total_monthly_expenses

            for amount in expense_amounts:
                expense_date = month_start + timedelta(days=np.random.randint(0, 28))
                category = np.random.choice(expense_categories)
                transactions_list.append({
                    "transaction_id": f"TXN{transaction_counter:06d}",
                    "customer_id": customer_id,
                    "transaction_date": expense_date,
                    "transaction_amount": round(amount, 2),
                    "transaction_category": category,
                    "month": month
                })
                transaction_counter += 1

    customers_df = pd.DataFrame(customer_list)
    transactions_df = pd.DataFrame(transactions_list)
    transactions_df = transactions_df.sort_values(["customer_id", "transaction_date"]).reset_index(drop=True)
    customers_df = pd.DataFrame(customer_list)
    df_final = transactions_df.merge(customers_df, on="customer_id", how="left")
    return df_final



if __name__ == "__main__":
    df_final = gen_synthetic_data()
    df_final.to_csv(DATA_DIR / "synthetic_data.csv", index=False)
    print(df_final.head())

