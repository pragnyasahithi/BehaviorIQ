# CREDIT RISK PREDICTION (XGBOOST)

import joblib
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
                             roc_auc_score,confusion_matrix,classification_report)

def preprocess_for_classification(features_df):
    df = features_df.copy()
    df.drop(columns=["customer_id"], inplace=True)
    if "cluster" in df.columns:
        df.drop(columns=["cluster"], inplace=True)
    
    # One-hot encode 
    cat_cols = ["employment_type", "gender", "age_group"]
    if "segment" in df.columns:
        cat_cols.append("segment")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Split
    X = df.drop(columns=["loan_default"])
    y = df["loan_default"]

    training_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train,y_train)
    return X_train, X_test, y_train, y_test, training_columns


def train_model(X_train,y_train):
    model = xgb.XGBClassifier(n_estimators=100,learning_rate=0.1,max_depth=4,subsample=0.8,
                              colsample_bytree=0.8,random_state=42,eval_metric="logloss")
    model.fit(X_train,y_train)
    joblib.dump(model,"model/saved_models/xgboost_model.pkl")
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test,y_pred)
    precision = precision_score(y_test,y_pred)
    recall = recall_score(y_test,y_pred)
    f1 = f1_score(y_test,y_pred)
    roc_auc = roc_auc_score(y_test,y_prob)
    cm = confusion_matrix(y_test,y_pred)
    report = classification_report(y_test,y_pred,output_dict=True)

    metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc,
    "confusion_matrix": cm,
    "classification_report": report
    }
    return metrics

def feature_importance(model, feature_names):
    importance = model.feature_importances_
    importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        })
    importance_df = importance_df.sort_values(by="importance",ascending=False)
    importance_df.reset_index(drop=True,inplace=True)
    return importance_df

def recommendation(default_probability):
    if default_probability < 0.20:
        return "Approve"
    elif default_probability < 0.50:
        return "Review"
    else:
        return "Reject"