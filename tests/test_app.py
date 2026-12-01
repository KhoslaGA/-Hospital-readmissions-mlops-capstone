"""tests/test_app.py — CI smoke tests for the inference API."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app as app_module
from src import calibrate as cal

ART = Path(__file__).resolve().parents[1] / "artifacts"
client = TestClient(app_module.app)


def _reference_rows():
    cols = json.loads((ART / "input_columns.json").read_text())
    return pd.read_csv(ART / "reference_sample.csv")[cols]


def _sample_features():
    """A realistic JSON payload: NaN -> None (clients send null/omit, never NaN)."""
    row = _reference_rows().iloc[0].to_dict()
    return {k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in row.items()}


def _reset_state():
    for k in app_module._state:
        app_module._state[k] = None


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_returns_probability():
    r = client.post("/predict", json={"features": _sample_features()})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["readmission_probability"] <= 1.0
    assert body["flag_for_intervention"] in (0, 1)


def test_predict_empty_payload_rejected():
    r = client.post("/predict", json={"features": {}})
    assert r.status_code == 422


def test_api_serves_the_calibrated_probability_and_cost_threshold():
    """The committed map matches the committed model, so the API must serve calibrated output."""
    _reset_state()
    assert client.get("/health").json()["calibrated"] is True
    cmap = json.loads((ART / cal.CALIBRATION_MAP_FILE).read_text())

    body = client.post("/predict", json={"features": _sample_features()}).json()
    assert body["calibrated"] is True
    assert body["threshold"] == round(cmap["cost_threshold"], 4)
    expected = cal.apply_calibration_map([body["raw_score"]], cmap)[0]
    assert abs(body["readmission_probability"] - expected) < 1e-3   # response values are rounded

    # On a batch: same numbers as the offline calibrator, and the scale is fixed
    # (raw scores average ~0.4 because of class weighting; calibrated ones do not).
    rows = _reference_rows()
    served = app_module.score_frame(rows)
    pipeline = joblib.load(ART / "best_model.pkl")
    offline = cal.apply_calibration_map(pipeline.predict_proba(rows)[:, 1], cmap)
    assert np.array_equal(served["readmission_probability"].to_numpy(), offline)
    assert served["readmission_probability"].mean() < served["raw_score"].mean() - 0.1
    assert (served["flag_for_intervention"]
            == (served["readmission_probability"] >= cmap["cost_threshold"])).all()


def test_stale_calibration_map_falls_back_to_raw_score(monkeypatch):
    """After a retrain the map belongs to the old model: the API must not apply it."""
    _reset_state()
    monkeypatch.setattr(app_module, "file_sha256", lambda path: "different-model")
    health = client.get("/health").json()
    assert health["calibrated"] is False and health["calibration_status"].startswith("stale")
    body = client.post("/predict", json={"features": _sample_features()}).json()
    assert body["calibrated"] is False
    assert body["threshold"] == app_module.FALLBACK_THRESHOLD
    assert body["readmission_probability"] == body["raw_score"]
    _reset_state()
