import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import xgboost as xgb
import joblib
import os

print("🚀 Starting Fraud Model Training...")

# Load dataset
data_path = '../../data/raw/creditcard.csv'
if not os.path.exists(data_path):
    print(f"❌ ERROR: Dataset missing!")
    print(f"📥 Download: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    print(f"📂 Place in: {data_path}")
    exit(1)

df = pd.read_csv(data_path)
print(f"✅ Dataset loaded: {df.shape[0]:,} rows")
print(f"💳 Fraud ratio: {df['Class'].mean():.4f} ({df['Class'].sum():,} frauds)")

# Features
df["amount_log"] = np.log(df["Amount"] + 1)
df["hour"] = (df["Time"] % (24 * 3600)) // 3600

feature_names = ["amount_log", "hour"]
X = df[feature_names]
y = df["Class"]


# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Imbalance fix
scale_pos_weight = (y_train==0).sum() / (y_train==1).sum()
print(f"⚖️  Scale weight: {scale_pos_weight:.0f}")

# Train XGBoost
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42
)
model.fit(X_train, y_train)

# Test
y_pred = model.predict(X_test)
print("\n📊 Model Performance:")
print(classification_report(y_test, y_pred))

# Save
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/fraud_model.pkl')
joblib.dump(feature_names, '../models/features.pkl')
print("\n✅ MODEL SAVED: fraud_model.pkl")
print("🎉 Ready for API!")