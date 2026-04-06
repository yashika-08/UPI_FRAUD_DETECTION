import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

N = 647

transaction_ids = [f"TXN{str(i).zfill(6)}" for i in range(1, N+1)]
merchant_ids   = [f"MER{str(random.randint(1,80)).zfill(4)}" for _ in range(N)]
customer_ids   = [f"CUST{str(random.randint(1,200)).zfill(5)}" for _ in range(N)]
device_ids     = [f"DEV{str(random.randint(1,300)).zfill(5)}" for _ in range(N)]

base_date = datetime(2023, 1, 1)
dates = [(base_date + timedelta(days=random.randint(0,364))).strftime("%Y-%m-%d") for _ in range(N)]
times = [f"{random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}" for _ in range(N)]

transaction_types  = np.random.choice(["P2P","P2M","Bill Payment","Recharge","Online Shopping"], N, p=[0.35,0.30,0.15,0.10,0.10])
payment_gateways   = np.random.choice(["PhonePe","GPay","Paytm","BHIM","Amazon Pay"], N)
cities             = np.random.choice(["Mumbai","Delhi","Bangalore","Hyderabad","Chennai","Kolkata","Pune","Ahmedabad","Jaipur","Lucknow"], N)
states             = np.random.choice(["Maharashtra","Delhi","Karnataka","Telangana","Tamil Nadu","West Bengal","Rajasthan","UP","Gujarat","Punjab"], N)

# Amounts: fraud tends to be extreme
amounts_legit = np.random.lognormal(mean=6.5, sigma=1.2, size=N)
amounts_fraud = np.random.choice(
    np.concatenate([np.random.uniform(50000, 200000, 100), np.random.uniform(1, 50, 100)]),
    N
)

ip_addresses  = [f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}" for _ in range(N)]
device_os     = np.random.choice(["Android","iOS","Windows","Other"], N, p=[0.55,0.30,0.10,0.05])
statuses      = np.random.choice(["Success","Failed","Pending"], N, p=[0.85,0.10,0.05])

tx_freq       = np.random.randint(1, 50, N)
merch_cat     = np.random.choice(["Food","Electronics","Clothing","Travel","Healthcare","Entertainment","Utilities"], N)
tx_channel    = np.random.choice(["Mobile App","Web","UPI","POS","SMS"], N, p=[0.50,0.20,0.20,0.05,0.05])
tx_amt_dev    = np.random.uniform(-3.0, 3.0, N)  # std deviations from mean
days_since    = np.random.randint(0, 365, N)

# Build fraud labels with realistic rules
is_fraud = np.zeros(N, dtype=int)
for i in range(N):
    score = 0
    amt = amounts_legit[i]
    if amt > 50000: score += 3
    if amt < 50:    score += 2
    if abs(tx_amt_dev[i]) > 2.5: score += 2
    if tx_freq[i] > 40: score += 2
    if days_since[i] < 2: score += 1
    if statuses[i] == "Failed": score += 1
    if random.random() < 0.02: score += 5  # random fraud
    is_fraud[i] = 1 if score >= 5 else 0

# Balance: ensure ~15-20% fraud
fraud_indices   = np.where(is_fraud == 1)[0]
legit_indices   = np.where(is_fraud == 0)[0]
target_fraud    = int(N * 0.18)
if len(fraud_indices) < target_fraud:
    extra = np.random.choice(legit_indices, target_fraud - len(fraud_indices), replace=False)
    is_fraud[extra] = 1
elif len(fraud_indices) > target_fraud:
    remove = np.random.choice(fraud_indices, len(fraud_indices) - target_fraud, replace=False)
    is_fraud[remove] = 0

# Final amounts: use fraud amounts for fraud rows
final_amounts = amounts_legit.copy()
fraud_mask = is_fraud == 1
final_amounts[fraud_mask] = amounts_fraud[np.where(fraud_mask)[0] % len(amounts_fraud)]

df = pd.DataFrame({
    "Transaction_ID": transaction_ids,
    "Merchant_ID": merchant_ids,
    "Customer_ID": customer_ids,
    "Device_ID": device_ids,
    "Date": dates,
    "Time": times,
    "Transaction_Type": transaction_types,
    "Payment_Gateway": payment_gateways,
    "Transaction_City": cities,
    "Transaction_State": states,
    "Transaction_Amount": np.round(final_amounts, 2),
    "IP_Address": ip_addresses,
    "Device_OS": device_os,
    "Transaction_Status": statuses,
    "Transaction_Frequency": tx_freq,
    "Merchant_Category": merch_cat,
    "Transaction_Channel": tx_channel,
    "Transaction_Amount_Deviation": np.round(tx_amt_dev, 4),
    "Days_Since_Last_Transaction": days_since,
    "is_fraud": is_fraud
})

df.to_csv("dataset.csv", index=False)
print(f"Dataset saved: {len(df)} rows, {df['is_fraud'].sum()} fraud ({df['is_fraud'].mean()*100:.1f}%)")
