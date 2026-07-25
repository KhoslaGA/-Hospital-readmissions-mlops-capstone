"""
app.py — Stage 4.1: FastAPI inference service for the Hospital Readmission model.

GET  /health   -> service + model status
POST /predict  -> readmission probability + thresholded decision for one encounter

Every prediction is appended to artifacts/predictions.log (governance).
Run:  uvicorn app:app --reload
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
THRESHOLD = 0.5

app = FastAPI(title="Hospital Readmission Predictor", version="1.0")

# --- prediction logging (governance) -----------------------------------------
logger = logging.getLogger("predictions")
logger.setLevel(logging.INFO)
_handler = logging.FileHandler(ARTIFACTS / "predictions.log")
_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_handler)

# --- lazy-loaded model state --------------------------------------------------
_state = {"model": None, "columns": None}


def _get_model():
    """Load the trained pipeline + expected input columns once, on first use."""
    if _state["model"] is None:
        model_path = ARTIFACTS / "best_model.pkl"
        cols_path = ARTIFACTS / "input_columns.json"
        if not model_path.exists() or not cols_path.exists():
            raise HTTPException(status_code=503, detail="Model artefacts not found — train first.")
        _state["model"] = joblib.load(model_path)
        _state["columns"] = json.loads(cols_path.read_text())
    return _state["model"], _state["columns"]


class PredictRequest(BaseModel):
    features: dict = Field(..., description="Raw encounter features (column -> value)")


@app.get("/health")
def health():
    """Liveness + model availability."""
    model_ready = (ARTIFACTS / "best_model.pkl").exists()
    return {"status": "ok", "model_loaded": _state["model"] is not None or model_ready}


@app.post("/predict")
def predict(req: PredictRequest):
    """Score one encounter. Missing columns become NaN (the pipeline imputes);
    unknown categories are ignored by the OneHotEncoder. JSON has no NaN, so
    clients send null or simply omit fields."""
    if not req.features:
        raise HTTPException(status_code=422, detail="features must be a non-empty dict")

    model, columns = _get_model()
    row = pd.DataFrame([req.features]).reindex(columns=columns)  # align; missing -> NaN
    try:
        prob = float(model.predict_proba(row)[0, 1])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")

    response = {
        "readmission_probability": round(prob, 4),
        "readmitted_30d": int(prob >= THRESHOLD),
        "threshold": THRESHOLD,
    }
    logger.info(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": req.features, **response,
    }))
    return response
