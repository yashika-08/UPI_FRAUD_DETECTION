# 💳 UPI Fraud Detection System Using Machine Learning

A machine learning–based fraud detection system designed to identify suspicious UPI transactions in real-time.  
This project combines data preprocessing, feature engineering, model training, and a Flask-based web interface to enhance digital payment security.

---

## 📌 Project Overview

With the rapid growth of digital payments, fraud detection has become critical.  
This system builds a predictive model to classify UPI transactions as:
- **0 → Legitimate**
- **1 → Fraudulent**

The model analyzes transaction metadata, behavioral patterns, and device/network information to detect anomalies.

---

## 📊 Dataset Information

- **Total Transactions:** 647  
- **Total Features:** 20  
- **Target Variable:** `is_fraud`

### 🔹 Transaction Metadata
- `Transaction_ID`, `Merchant_ID`, `Customer_ID`, `Device_ID`, `Date`, `Time`

### 🔹 Transaction Details
- `Transaction_Type`, `Payment_Gateway`, `Transaction_City`, `Transaction_State`, `Transaction_Amount`

### 🔹 Network & Device Information
- `IP_Address`, `Device_OS`, `Transaction_Status`

### 🔹 Behavioral Features
- `Transaction_Frequency`, `Merchant_Category`, `Transaction_Channel`
- `Transaction_Amount_Deviation`, `Days_Since_Last_Transaction`

---

## ⚙️ Project Workflow

### 1️⃣ Data Preprocessing
- Handled missing values and outliers  
- Encoded categorical variables  
- Normalized numerical features  

### 2️⃣ Feature Engineering
- Generated transaction frequency indicators  
- Created time-based behavioral patterns (hour, day of week, weekend, night-time flags)
- Analyzed device and geographical inconsistencies  
- Log-transformed transaction amounts  
- High/Low amount flags based on percentile thresholds

### 3️⃣ Model Training
Trained and evaluated multiple machine learning models:
- Logistic Regression  
- Random Forest  
- Gradient Boosting

### 4️⃣ Model Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score, ROC-AUC  

---

## 🏆 Model Performance

**Best Performing Model: Random Forest**

| Metric     | Score  |
|------------|--------|
| Accuracy   | 96.15% |
| Precision  | 90.91% |
| Recall     | 86.96% |
| F1-Score   | 88.89% |
| ROC-AUC    | 99.63% |

---

## 🌐 Web Application

A Flask-based web interface allows users to:
- Analyze a **single transaction** with a real-time fraud probability score  
- **Upload CSV files** for batch prediction  
- View **risk levels** (LOW / MEDIUM / HIGH)  
- **Download** processed batch results  
- Explore **model metrics** and feature importances  

---

## 🛠️ Tech Stack

- **Programming Language:** Python  
- **Libraries:** Pandas, NumPy, Scikit-learn  
- **Web Framework:** Flask  
- **Frontend:** HTML, CSS, JavaScript  
- **Model Serialization:** Pickle  

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/yashika-08/UPI-FRAUD-DETECTION-SYSTEM.git
cd UPI-FRAUD-DETECTION-SYSTEM
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Generate Dataset
```bash
python generate_dataset.py
```

### 4️⃣ Train the Model
```bash
python train_model.py
```

### 5️⃣ Run the Flask App
```bash
python app.py
```

### 6️⃣ Open in Browser
```
http://127.0.0.1:5000/
```

---

## 📂 Project Structure

```
UPI-FRAUD-DETECTION-SYSTEM/
│
├── app.py                      # Flask web application
├── train_model.py              # Model training script
├── generate_dataset.py         # Synthetic dataset generator
├── fraud_detection_model.pkl   # Saved best model
├── feature_names.pkl           # Feature list
├── label_encoders.pkl          # Categorical encoders
├── scaler.pkl                  # StandardScaler
├── model_summary.json          # All model metrics
├── dataset.csv                 # Training dataset
├── requirements.txt
├── templates/
│   └── index.html              # Frontend UI
├── static/
└── README.md
```

---

## 🔮 Future Improvements
- Deploy on cloud (AWS / Render / Railway)  
- Integrate real-time transaction streaming  
- Add anomaly detection models  
- Improve dataset size for better generalization  

---

## 📜 License
This project is for educational and research purposes.
