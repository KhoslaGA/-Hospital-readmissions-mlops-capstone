"""
monitoring.py — Stage 4.4: data + prediction drift monitoring.
Compares a production 'current' batch against the saved training reference.

Run:  python -m src.monitoring
"""
import json

import joblib
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

import config as cfg

N_PSI_BINS = 10


def compute_psi(reference_scores, current_scores, n_bins=N_PSI_BINS):
    """Population Stability Index between two score distributions.

    Bins are decile edges of the REFERENCE distribution (the fixed baseline);
    PSI = sum((cur% - ref%) * ln(cur% / ref%)). Rule of thumb: <0.1 stable,
    0.1-0.2 moderate shift, >0.2 significant shift.
    """
    ref = np.asarray(reference_scores, dtype=float)
    cur = np.asarray(current_scores, dtype=float)
    edges = np.quantile(ref, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)

    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_pct = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-6  # avoid log(0) / division by zero in empty bins
    ref_pct, cur_pct = np.clip(ref_pct, eps, None), np.clip(cur_pct, eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def run_monitoring(current_path=None):
    """Feature drift (Evidently) + prediction drift (PSI) -> drift_summary.json.

    current_path: optional path to the batch to score; defaults to the standard
    artifacts/current_batch.csv so `python -m src.monitoring` behaves as specified.
    Each monitoring cycle overwrites drift_summary.json — the retraining workflow
    always acts on the latest cycle.
    """
    reference = pd.read_csv(cfg.ARTIFACT_DIR / "reference_sample.csv")
    current_path = current_path or (cfg.ARTIFACT_DIR / "current_batch.csv")
    current = pd.read_csv(current_path)[reference.columns]

    # --- feature drift: Evidently DataDriftPreset (reference vs current) ---
    report = Report([DataDriftPreset()])
    run = report.run(reference_data=reference, current_data=current)
    run.save_html(str(cfg.ARTIFACT_DIR / "drift_report.html"))

    result = json.loads(run.json())
    drifted = next(m for m in result["metrics"]
                   if m["config"]["type"].endswith("DriftedColumnsCount"))
    n_drifted = int(drifted["value"]["count"])
    share_drifted = float(drifted["value"]["share"])
    n_columns = round(n_drifted / share_drifted) if share_drifted else len(reference.columns)
    dataset_drift = share_drifted >= float(drifted["config"].get("drift_share", 0.5))

    # --- prediction drift: PSI on model output scores ---
    model = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
    ref_scores = model.predict_proba(reference)[:, 1]
    cur_scores = model.predict_proba(current)[:, 1]
    prediction_psi = compute_psi(ref_scores, cur_scores)

    summary = {
        "n_reference": len(reference),
        "n_current": len(current),
        "n_columns": n_columns,
        "n_drifted_features": n_drifted,
        "share_drifted": round(share_drifted, 4),
        "dataset_drift": bool(dataset_drift),
        "prediction_psi": round(prediction_psi, 4),
        "reference_score_mean": round(float(ref_scores.mean()), 4),
        "current_score_mean": round(float(cur_scores.mean()), 4),
    }
    (cfg.ARTIFACT_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_monitoring()
