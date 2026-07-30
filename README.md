# BehaviorIQ
## Behavioral Credit Intelligence System

### Understanding Financial Behavior Through Machine Learning and Explainable AI

## Overview

Traditional credit assessment systems primarily focus on historical borrowing activity, repayment records, and credit scores. While these metrics are useful, they often fail to capture an individual's actual financial behavior and money management patterns.

The Behavioral Credit Intelligence System is an end-to-end Machine Learning project that analyzes financial transaction data to uncover spending habits, savings behavior, income stability, and behavioral risk indicators.

By combining customer segmentation, behavioral scoring, risk prediction, and explainable AI, the system transforms raw transaction data into actionable financial intelligence.

---

## Problem Statement

Many individuals may be financially responsible despite having limited or no credit history.

Examples include:

- Students and first-time borrowers
- Freelancers and gig workers
- Self-employed individuals
- Customers with thin credit files

Traditional credit scoring systems often struggle to evaluate such individuals effectively.

This project explores how behavioral financial patterns can be analyzed using Machine Learning to provide additional insights into financial responsibility and risk.

---

## Objectives

- Analyze customer financial behavior using transaction data
- Build meaningful behavioral financial profiles
- Segment customers based on spending and saving patterns
- Generate a custom behavioral score
- Predict default propensity using Machine Learning
- Explain model decisions using SHAP Explainability
- Visualize insights through an interactive Streamlit dashboard

---

## Features

### Financial Behavior Analytics

Extracts and analyzes key behavioral indicators from transaction history:

- Average Monthly Income
- Average Monthly Expenses
- Income Volatility
- Expense Volatility
- Savings Ratio
- Expense Ratio
- Transaction Frequency
- Monetary Value
- Recency

### Behavioral Scoring Engine

Generates a Behavioral Score based on:

- Savings habits
- Spending discipline
- Income consistency
- Expense management
- Financial activity patterns

### Customer Segmentation

Uses K-Means Clustering to identify behavioral customer groups:

- Stable Savers
- Variable Earners
- High-Risk Spenders

### Risk Prediction

Uses XGBoost to estimate customer default propensity based on engineered behavioral features.

### Explainable AI

Uses SHAP (SHapley Additive Explanations) to:

- Explain individual predictions
- Identify influential features
- Improve model transparency

### Interactive Dashboard

Built using Streamlit to provide:

- Customer behavior analysis
- Segment statistics
- Behavioral score visualization
- Default risk prediction
- SHAP explainability insights

---

## Machine Learning Workflow

```text
Synthetic Transaction Data Generation
                ↓
Data Preprocessing
                ↓
Feature Engineering
                ↓
Behavioral Score Calculation
                ↓
K-Means Customer Segmentation
                ↓
XGBoost Risk Prediction
                ↓
SHAP Explainability
                ↓
Streamlit Dashboard
```

---

## Technology Stack

### Programming Language

- Python

### Machine Learning

- Scikit-Learn
- KMeans
- XGBoost
- PCA

### Explainable AI

- SHAP

### Data Analysis

- Pandas
- NumPy

### Visualization

- Matplotlib

### Application Framework

- Streamlit

---



---

## Project Structure

## Project Structure

```text
behavioral-credit-intelligence/
│
├── data/
│   ├── synthetic_data.csv
│   ├── customer_features.csv
│   └── behavioral_credit_dataset.csv
│
├── models/
│   ├── saved_models/
│   │   ├── kmeans_model.pkl
│   │   ├── pca.pkl
│   │   ├── segmentation_features.pkl
│   │   ├── segmentation_scaler.pkl
│   │   ├── training_columns.pkl
│   │   └── xgboost_model.pkl
│   │
│   ├── __init__.py
│   ├── segmentation.py
│   ├── prediction.py
│   ├── inference.py
│   └── explainability.py
│
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Customer_Analytics.py
│   ├── 3_Credit_Risk_Prediction.py
│   └── 4_Model_Insights.py
│
├── utils/
│   ├── syn_data.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   └── behavioral_scoring.py
│
├── application.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Future Enhancements

- Real-world banking transaction integration
- Alternative credit assessment models
- Time-series behavioral forecasting
- Personalized financial recommendations
- Financial wellness scoring
- API deployment for fintech applications

---

## Key Takeaway

This project does not aim to replace traditional credit scores. Instead, it demonstrates how financial behavior analytics, customer segmentation, Machine Learning, and Explainable AI can be combined to generate deeper insights into customer financial profiles.

---

Machine Learning | Financial Analytics | Customer Segmentation | Explainable AI | Behavioral Intelligence