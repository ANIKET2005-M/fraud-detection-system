from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import time
from typing import List, Dict, Any
import os
from pathlib import Path
import csv


app = FastAPI(title="Real-Time Fraud Detection API", version="1.0.0")

# Load trained model and feature list
BASE_DIR = Path(__file__).resolve().parent.parent  # backend/
MODEL_DIR = BASE_DIR.parent / "models"             # project_root/models

model = joblib.load(MODEL_DIR / "fraud_model.pkl")
features = joblib.load(MODEL_DIR / "features.pkl")


class Transaction(BaseModel):
    transaction_id: str
    card_id: str
    amount: float
    time: float
    merchant_id: str

class FraudResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: str
    risk_score: int
    latency_ms: float

@app.post("/v1/predict", response_model=FraudResponse)
async def predict(transaction: Transaction):
    start = time.time()

    # Build minimal feature vector (amount_log + hour, others as 0)
    x = np.zeros(len(features))
    x[0] = np.log(transaction.amount + 1)             # amount_log
    x[1] = (transaction.time % 86400) // 3600        # hour

    proba = model.predict_proba(x.reshape(1, -1))[0, 1]

    if proba >= 0.90:
        decision = "BLOCK"
    elif proba >= 0.60:
        decision = "REVIEW"
    elif proba >= 0.30:
        decision = "CHALLENGE"
    else:
        decision = "ALLOW"

    latency_ms = (time.time() - start) * 1000

    
    from datetime import datetime
    import csv

    from datetime import datetime
    import csv

    LOG_PATH = MODEL_DIR.parent / "logs" / "predictions.csv"
    LOG_PATH.parent.mkdir(exist_ok=True)

    new_file = not LOG_PATH.exists()

    with LOG_PATH.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(
                ["ts_utc", "transaction_id", "card_id",
                "amount", "time", "probability", "decision"]
        )
        writer.writerow([
            datetime.utcnow().isoformat(),
            transaction.transaction_id,
            transaction.card_id,
            transaction.amount,
            transaction.time,
            float(proba),
            decision,
    ])




    return FraudResponse(
        transaction_id=transaction.transaction_id,
        fraud_probability=float(proba),
        decision=decision,
        risk_score=int(proba * 100),
        latency_ms=latency_ms,
    )

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": True, "features": len(features)}
