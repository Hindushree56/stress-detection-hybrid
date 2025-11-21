import joblib
import numpy as np

# Load model + scaler
model = joblib.load("stress_web_app/stress_model.pkl")
scaler = joblib.load("stress_web_app/scaler.pkl")

# Input values
eda = float(input("Enter EDA value: "))
resp = float(input("Enter Resp value: "))

# Prepare input
data = np.array([[eda, resp]])
scaled = scaler.transform(data)

# Predict
pred = model.predict(scaled)[0]

if pred == 1:
    print("\n🛑 Stressed")
else:
    print("\n🟢 Not Stressed")
