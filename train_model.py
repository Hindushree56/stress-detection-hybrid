# train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import os

# ------------------------------
# 1. Load Binary Dataset
# ------------------------------
DATASET_PATH = "datasets/WESAD_binary.csv"

print("\n📘 Loading dataset...")
df = pd.read_csv(DATASET_PATH)
print("Columns:", list(df.columns))
print("Unique Labels:", df["label"].unique())

# ------------------------------
# 2. Select Features (EDA + Resp)
# ------------------------------
FEATURES = ['EDA', 'Resp']   # You can add 'Temp' here if you want
X = df[FEATURES]
y = df['label']              # 0 = Not stressed, 1 = Stressed

# ------------------------------
# 3. Train / Test Split
# ------------------------------
print("\n📊 Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ------------------------------
# 4. Standard Scaling
# ------------------------------
print("🚀 Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# 5. Train Model
# ------------------------------
print("🌳 Training Decision Tree Classifier...")

model = DecisionTreeClassifier(
    max_depth=8,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# ------------------------------
# 6. Evaluate
# ------------------------------
print("\n📈 Evaluating model...")
y_pred = model.predict(X_test_scaled)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

# ------------------------------
# 7. Save Model + Scaler
# ------------------------------
os.makedirs("stress_web_app", exist_ok=True)

joblib.dump(model, "stress_web_app/stress_model.pkl")
joblib.dump(scaler, "stress_web_app/scaler.pkl")

print("\n✅ Model & scaler saved successfully!")
print("\n📁 Saved files:")
print(" - stress_web_app/stress_model.pkl")
print(" - stress_web_app/scaler.pkl")
