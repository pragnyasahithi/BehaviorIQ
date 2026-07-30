import pandas as pd
from pathlib import Path
import joblib

'''
from utils.preprocessing import preprocess_transactions
from utils.feature_engineering import engineer_features
from utils.behavioral_scoring import (calculate_behavior_score,calculate_propensity,
                                      generate_default_label)
'''

from model.segmentation import (preprocess_for_segmentation,train_segmentation_model,
                                apply_pca,assigning_segment_lables)
from model.prediction import (preprocess_for_classification,train_model,
                              evaluate_model,feature_importance,recommendation)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model" / "saved_models"
df = pd.read_csv(DATA_DIR / "behavioral_credit_dataset.csv")


scaled_data, scaler, numeric_cols = preprocess_for_segmentation(df)
kmeans, clusters, silhouette = train_segmentation_model(scaled_data)
pca, pca_result = apply_pca(scaled_data)
df = assigning_segment_lables(df,clusters)
df.to_csv(DATA_DIR / "behavioral_credit_dataset.csv", index=False)
#print(f"Silhouette Score: {silhouette:.3f}")

X_train, X_test, y_train, y_test, training_columns = preprocess_for_classification(df)
joblib.dump(training_columns,MODEL_DIR / "training_columns.pkl")
model = train_model(X_train, y_train)
metrics = evaluate_model(model, X_test, y_test)
importance = feature_importance(model, training_columns)
segmented_df = assigning_segment_lables(
    df,
    clusters
)


print("\nTraining completed successfully.")
print("All models have been saved in model/saved_models/")

print(
    segmented_df.groupby("segment")[[
        "avg_monthly_income",
        "avg_monthly_expenses",
        "behavior_score",
        "savings_ratio",
        "expense_ratio",
        "income_volatility"
    ]].mean()
)