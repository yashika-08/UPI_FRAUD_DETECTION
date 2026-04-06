"""
app.py
UPI Fraud Detection System - Flask Web Application
"""

from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import pickle
import json
import io
import os
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── Load artifacts ────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE, "fraud_detection_model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE, "feature_names.pkl"), "rb") as f:
    feature_names = pickle.load(f)

with open(os.path.join(BASE, "label_encoders.pkl"), "rb") as f:
    le_dict = pickle.load(f)

with open(os.path.join(BASE, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

with open(os.path.join(BASE, "model_summary.json"), "r") as f:
    model_summary = json.load(f)

CAT_COLS = ["Transaction_Type", "Payment_Gateway", "Transaction_City",
            "Transaction_State", "Device_OS", "Transaction_Status",
            "Merchant_Category", "Transaction_Channel"]

def preprocess_row(row: dict) -> np.ndarray:
    """Preprocess a single transaction dict into model-ready features."""
    # Time features
    try:
        hour = int(str(row.get("Time", "12:00:00")).split(":")[0])
    except:
        hour = 12
    try:
        dt = datetime.strptime(str(row.get("Date", "2024-01-01")), "%Y-%m-%d")
        dow   = dt.weekday()
        month = dt.month
    except:
        dow, month = 0, 1

    is_weekend   = int(dow >= 5)
    is_night     = int(hour >= 22 or hour <= 5)

    amount = float(row.get("Transaction_Amount", 0))
    log_amount  = np.log1p(amount)
    high_amount = int(amount > 50000)
    low_amount  = int(amount < 50)

    base = {
        "Transaction_Amount":           amount,
        "Transaction_Frequency":        int(row.get("Transaction_Frequency", 1)),
        "Transaction_Amount_Deviation": float(row.get("Transaction_Amount_Deviation", 0)),
        "Days_Since_Last_Transaction":  int(row.get("Days_Since_Last_Transaction", 30)),
        "Hour":       hour,
        "DayOfWeek":  dow,
        "Month":      month,
        "IsWeekend":  is_weekend,
        "IsNightTime": is_night,
        "Log_Amount":  log_amount,
        "High_Amount": high_amount,
        "Low_Amount":  low_amount,
    }

    for col in CAT_COLS:
        val = str(row.get(col, "Unknown"))
        le  = le_dict.get(col)
        if le:
            known = list(le.classes_)
            base[col] = le.transform([val])[0] if val in known else 0
        else:
            base[col] = 0

    feat_vec = np.array([base.get(f, 0) for f in feature_names]).reshape(1, -1)
    return scaler.transform(feat_vec)

# ── Routes ────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html",
                           model_summary=model_summary,
                           le_dict={k: list(v.classes_) for k, v in le_dict.items()})

@app.route("/api/predict", methods=["POST"])
def predict():
    """Single transaction prediction."""
    data = request.get_json(force=True)
    try:
        feat = preprocess_row(data)
        pred  = int(model.predict(feat)[0])
        proba = float(model.predict_proba(feat)[0][1])

        risk_level = "LOW" if proba < 0.3 else ("MEDIUM" if proba < 0.6 else "HIGH")
        return jsonify({
            "prediction": pred,
            "is_fraud": bool(pred),
            "fraud_probability": round(proba * 100, 2),
            "risk_level": risk_level,
            "label": "🚨 FRAUDULENT" if pred else "✅ LEGITIMATE"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/batch", methods=["POST"])
def batch_predict():
    """Batch CSV upload prediction."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({"error": f"Cannot read CSV: {e}"}), 400

    results = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        try:
            feat  = preprocess_row(row_dict)
            pred  = int(model.predict(feat)[0])
            proba = float(model.predict_proba(feat)[0][1])
            risk  = "LOW" if proba < 0.3 else ("MEDIUM" if proba < 0.6 else "HIGH")
        except:
            pred, proba, risk = 0, 0.0, "UNKNOWN"

        row_dict["is_fraud_predicted"] = pred
        row_dict["fraud_probability"]  = round(proba * 100, 2)
        row_dict["risk_level"]         = risk
        results.append(row_dict)

    result_df = pd.DataFrame(results)
    total     = len(result_df)
    fraud_cnt = int(result_df["is_fraud_predicted"].sum())

    preview = result_df[["Transaction_ID","Transaction_Amount","Transaction_Type",
                          "is_fraud_predicted","fraud_probability","risk_level"]
                        ].head(20).to_dict(orient="records") if "Transaction_ID" in result_df.columns else \
              result_df[["Transaction_Amount","Transaction_Type",
                          "is_fraud_predicted","fraud_probability","risk_level"]
                        ].head(20).to_dict(orient="records")

    # Store for download
    app.config["_last_batch"] = result_df.to_csv(index=False)

    return jsonify({
        "total": total,
        "fraud_count": fraud_cnt,
        "legit_count": total - fraud_cnt,
        "fraud_rate": round(fraud_cnt / total * 100, 1),
        "preview": preview
    })

@app.route("/api/download_results")
def download_results():
    csv_data = app.config.get("_last_batch", "")
    if not csv_data:
        return jsonify({"error": "No batch results available"}), 404
    buf = io.BytesIO(csv_data.encode())
    buf.seek(0)
    return send_file(buf, mimetype="text/csv",
                     as_attachment=True,
                     download_name="fraud_detection_results.csv")

@app.route("/api/model_info")
def model_info():
    return jsonify(model_summary)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
