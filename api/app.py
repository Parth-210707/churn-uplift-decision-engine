import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.churn.explain import explain_customer

app = FastAPI(title="Churn & Uplift Decision Engine API", version="1.0.0")

CHURN_ARTIFACTS = Path("models/churn_artifacts.joblib")
UPLIFT_ARTIFACTS = Path("models/uplift_artifacts.joblib")


class CustomerPayload(BaseModel):
    features: dict


class UpliftPayload(BaseModel):
    features: list[float]  # 12 Criteo features f0..f11
    offer_cost: float = 0.50
    value_per_visit: float = 40.0


@app.get("/health")
def health():
    return {
        "status": "ok",
        "churn_model_ready": CHURN_ARTIFACTS.exists(),
        "uplift_model_ready": UPLIFT_ARTIFACTS.exists(),
    }


@app.post("/predict-churn")
def predict_churn(payload: CustomerPayload):
    if not CHURN_ARTIFACTS.exists():
        raise HTTPException(status_code=503, detail="Churn model not trained yet.")
    start = time.perf_counter()
    df = pd.DataFrame([payload.features])
    result = explain_customer(df, artifacts_path=str(CHURN_ARTIFACTS), top_k=3)
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result


@app.post("/recommend-retention")
def recommend_retention(payload: UpliftPayload):
    if not UPLIFT_ARTIFACTS.exists():
        raise HTTPException(status_code=503, detail="Uplift model not trained yet.")
    if len(payload.features) != 12:
        raise HTTPException(status_code=400, detail="Expected exactly 12 float features (f0..f11).")

    start = time.perf_counter()
    art = joblib.load(UPLIFT_ARTIFACTS)
    X = np.array([payload.features], dtype=float)
    p = art["propensity"]
    uplift = float(p * art["tau0"].predict(X)[0] + (1.0 - p) * art["tau1"].predict(X)[0])
    expected_profit = uplift * payload.value_per_visit - payload.offer_cost

    return {
        "predicted_uplift": round(uplift, 5),
        "expected_net_profit": round(expected_profit, 2),
        "action": "TARGET" if expected_profit > 0 else "SKIP",
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }