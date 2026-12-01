"""
app.py — FastAPI inference service for the Hospital Readmission model.

GET  /health   -> service, model and calibration status
POST /predict  -> calibrated readmission probability + intervention flag for one encounter

v2 serving: the trained pipeline produces a raw risk score; the isotonic map in
artifacts/calibration_map.json (written by `python -m src.calibrate`) turns it
into a calibrated probability, and the alert threshold is the cost-based one
stored in the same file. The map records a fingerprint of the model file it was
fitted on. If the model has been retrained since (fingerprint mismatch) or the
map is missing, the service falls back to the v1 behaviour (raw score, 0.5
threshold) and says so in every response, rather than silently applying a
calibration that belongs to a different model.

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

from src.calibrate import CALIBRATION_MAP_FILE, apply_calibration_map, file_sha256

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS / "best_model.pkl"
FALLBACK_THRESHOLD = 0.5   # v1 behaviour, used only when no valid calibration map exists

app = FastAPI(title="Hospital Readmission Predictor", version="2.0")

# --- prediction logging (governance) -----------------------------------------
logger = logging.getLogger("predictions")
logger.setLevel(logging.INFO)
_handler = logging.FileHandler(ARTIFACTS / "predictions.log")
_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_handler)

# --- lazy-loaded model state --------------------------------------------------
_state = {"model": None, "columns": None, "cmap": None, "calibration_status": None}


def _load_calibration():
    """Return (map or None, status string). Only a map fitted on THIS model file is used."""
    path = ARTIFACTS / CALIBRATION_MAP_FILE
    if not path.exists():
        return None, "missing: run `python -m src.calibrate`"
    cmap = json.loads(path.read_text())
    if cmap.get("model_sha256") != file_sha256(MODEL_PATH):
        return None, "stale: map was fitted on a different model file; re-run `python -m src.calibrate`"
    return cmap, "ok"


def _get_model():
    """Load the trained pipeline, input columns and calibration map once, on first use."""
    if _state["model"] is None:
        cols_path = ARTIFACTS / "input_columns.json"
        if not MODEL_PATH.exists() or not cols_path.exists():
            raise HTTPException(status_code=503, detail="Model artefacts not found — train first.")
        _state["model"] = joblib.load(MODEL_PATH)
        _state["columns"] = json.loads(cols_path.read_text())
        _state["cmap"], _state["calibration_status"] = _load_calibration()
    return _state["model"], _state["columns"], _state["cmap"]


def score_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Score already-aligned rows. Returns raw score, served probability, threshold and flag."""
    model, _, cmap = _get_model()
    raw = model.predict_proba(rows)[:, 1]
    if cmap is not None:
        prob, threshold = apply_calibration_map(raw, cmap), float(cmap["cost_threshold"])
    else:
        prob, threshold = raw, FALLBACK_THRESHOLD
    return pd.DataFrame({
        "raw_score": raw,
        "readmission_probability": prob,
        "threshold": threshold,
        "flag_for_intervention": (prob >= threshold).astype(int),
    })


class PredictRequest(BaseModel):
    features: dict = Field(..., description="Raw encounter features (column -> value)")


@app.get("/health")
def health():
    """Liveness, model availability and whether calibrated probabilities are being served."""
    if not MODEL_PATH.exists():
        return {"status": "ok", "model_loaded": False, "calibrated": False,
                "calibration_status": "no model"}
    _get_model()
    return {"status": "ok", "model_loaded": True,
            "calibrated": _state["cmap"] is not None,
            "calibration_status": _state["calibration_status"]}


@app.post("/predict")
def predict(req: PredictRequest):
    """Score one encounter. Missing columns become NaN (the pipeline imputes);
    unknown categories are ignored by the OneHotEncoder. JSON has no NaN, so
    clients send null or simply omit fields."""
    if not req.features:
        raise HTTPException(status_code=422, detail="features must be a non-empty dict")

    _, columns, cmap = _get_model()
    row = pd.DataFrame([req.features]).reindex(columns=columns)  # align; missing -> NaN
    try:
        s = score_frame(row).iloc[0]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")

    response = {
        "readmission_probability": round(float(s["readmission_probability"]), 4),
        "raw_score": round(float(s["raw_score"]), 4),
        "calibrated": cmap is not None,
        "flag_for_intervention": int(s["flag_for_intervention"]),
        "threshold": round(float(s["threshold"]), 4),
    }
    logger.info(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": req.features, **response,
    }))
    return response
