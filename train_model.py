"""
train_model.py
UPI Fraud Detection System - Model Training
Trains Logistic Regression, Random Forest, and Gradient Boosting models,
evaluates them, and saves the best performing model.
"""

import pandas as pd
import numpy as np
import pickle
import json
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  UPI FRAUD DETECTION SYSTEM - Model Training")
print("=" * 60)

# ── 1. Load Data ─────────────────────────────────────────────
df = pd.read_csv("dataset.csv")
print(f"\n[1] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")
print(f"    Fraud: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.1f}%)")

# ── 2. Preprocessing ─────────────────────────────────────────
print("\n[2] Preprocessing...")

# Drop ID/IP columns (not useful for ML)
drop_cols = ["Transaction_ID", "Merchant_ID", "Customer_ID", "Device_ID", "IP_Address"]
df.drop(columns=drop_cols, inplace=True)

# Parse date features
df["Date"] = pd.to_datetime(df["Date"])
df["Hour"]    = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.hour
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["Month"]     = df["Date"].dt.month
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
df["IsNightTime"] = ((df["Hour"] >= 22) | (df["Hour"] <= 5)).astype(int)
df.drop(columns=["Date", "Time"], inplace=True)

# Encode categoricals
cat_cols = ["Transaction_Type", "Payment_Gateway", "Transaction_City",
            "Transaction_State", "Device_OS", "Transaction_Status",
            "Merchant_Category", "Transaction_Channel"]

le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# Save label encoders
with open("label_encoders.pkl", "wb") as f:
    pickle.dump(le_dict, f)

# Amount features
df["Log_Amount"] = np.log1p(df["Transaction_Amount"])
df["High_Amount"] = (df["Transaction_Amount"] > df["Transaction_Amount"].quantile(0.95)).astype(int)
df["Low_Amount"]  = (df["Transaction_Amount"] < df["Transaction_Amount"].quantile(0.05)).astype(int)

# ── 3. Feature Engineering ───────────────────────────────────
print("[3] Feature engineering...")

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

feature_names = list(X.columns)
with open("feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)
print(f"    Features: {len(feature_names)}")

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)
print(f"    Train: {len(X_train)} | Test: {len(X_test)}")

# ── 4. Model Training ────────────────────────────────────────
print("\n[4] Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
    "Random Forest":        RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
}

results = {}
best_model_name = None
best_f1 = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_proba)
    cm   = confusion_matrix(y_test, y_pred).tolist()

    results[name] = {
        "accuracy":  round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall":    round(rec * 100, 2),
        "f1_score":  round(f1 * 100, 2),
        "roc_auc":   round(auc * 100, 2),
        "confusion_matrix": cm
    }

    print(f"\n  ▶ {name}")
    print(f"    Accuracy : {acc*100:.2f}%")
    print(f"    Precision: {prec*100:.2f}%")
    print(f"    Recall   : {rec*100:.2f}%")
    print(f"    F1-Score : {f1*100:.2f}%")
    print(f"    ROC-AUC  : {auc*100:.2f}%")

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model = model

# ── 5. Save best model ───────────────────────────────────────
print(f"\n[5] Best model: {best_model_name} (F1: {best_f1*100:.2f}%)")
with open("fraud_detection_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

# Save all results + feature importances
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    fi = dict(sorted(zip(feature_names, importances.tolist()),
                     key=lambda x: x[1], reverse=True)[:10])
else:
    fi = {}

summary = {
    "best_model": best_model_name,
    "results": results,
    "feature_importances": fi,
    "feature_names": feature_names,
    "dataset_info": {
        "total": int(len(df)),
        "fraud": int(df["is_fraud"].sum()),
        "legit": int((df["is_fraud"] == 0).sum()),
        "fraud_pct": round(df["is_fraud"].mean() * 100, 1)
    }
}

with open("model_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n[✓] Files saved:")
print("    fraud_detection_model.pkl")
print("    feature_names.pkl")
print("    label_encoders.pkl")
print("    scaler.pkl")
print("    model_summary.json")
print("\n" + "=" * 60)
print("  Training complete!")
print("=" * 60)
