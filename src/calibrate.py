"""
calibrate.py — Capstone v2: turn the risk *ranking* into a calibrated probability,
then pick the alert threshold from business cost instead of using 0.5.

Why: the production model is trained with class weighting (scale_pos_weight), so
its scores are pushed up — the average score is far above the real ~9%
readmission rate. That is fine for ranking patients, but wrong for any decision
that needs "how likely is this, really?" (costing an intervention programme,
pricing risk, capacity planning).

What this does:
  1) Fits isotonic regression on the VALIDATION split's scores (the model never
     trained on it), mapping raw score -> observed readmission rate.
  2) Reports calibration on the untouched TEST split: Brier score, log loss,
     expected calibration error (ECE) and a decile reliability table.
  3) Chooses the alert threshold from an explicit cost model (see COSTS below).
     With calibrated probabilities the optimal rule is simply:
         flag a patient when  p  >  intervention_cost / (effectiveness * readmission_cost)
     It also tunes the threshold empirically on validation, as a cross-check.
  4) Saves the calibrated pipeline + a JSON summary to artifacts/.
  5) Exports the isotonic step as a small JSON lookup table
     (artifacts/calibration_map.json) that the API serves from. The table records
     a SHA-256 fingerprint of the model file it was fitted on, so the API can
     refuse a stale table after the model is retrained.

The cost figures are ILLUSTRATIVE ASSUMPTIONS, not facts about any hospital.
Change them in COSTS (or pass your own) — the method is the point.

Run:  python -m src.calibrate
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import config as cfg
from src import data_prep as dp

# Illustrative cost model (assumptions — edit to match a real programme).
COSTS = {
    "readmission_cost": 15000.0,   # cost of one 30-day readmission
    "intervention_cost": 500.0,    # cost of one post-discharge intervention (e.g. follow-up call + visit)
    "effectiveness": 0.25,         # share of readmissions the intervention prevents
}


CALIBRATION_MAP_FILE = "calibration_map.json"


def interpolate(raw_scores, x_knots, y_knots):
    """Isotonic step as float64 linear interpolation, clipped at the end knots."""
    p = np.interp(np.asarray(raw_scores, dtype=np.float64),
                  np.asarray(x_knots, dtype=np.float64), np.asarray(y_knots, dtype=np.float64))
    return np.clip(p, 0.0, 1.0)


class CalibratedModel:
    """The trained pipeline plus an isotonic mapping on its output score.

    Keeps the same predict_proba interface, so it can be served or monitored
    exactly like the original pipeline.
    """

    def __init__(self, pipeline, isotonic):
        self.pipeline = pipeline
        self.isotonic = isotonic

    def raw_score(self, X):
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, X):
        # Same arithmetic as the served path (apply_calibration_map): float64 linear
        # interpolation through the isotonic knots. sklearn's own predict() works in the
        # input's float32 and can differ in the 8th decimal, enough to flip a patient who
        # sits exactly on the threshold, so evaluation and serving share one function.
        p = interpolate(self.raw_score(X), self.isotonic.X_thresholds_, self.isotonic.y_thresholds_)
        return np.column_stack([1.0 - p, p])


def fit_isotonic(raw_scores, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw_scores, y)
    return iso


def expected_calibration_error(y, p, n_bins=10):
    """ECE with equal-count (quantile) bins: weighted mean |observed - predicted|."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return float((g["n"] * (g["obs"] - g["pred"]).abs()).sum() / g["n"].sum())


def reliability_table(y, p, n_bins=10):
    """Decile table: mean predicted vs observed readmission rate per score decile."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False) + 1
    t = df.groupby("decile").agg(n=("y", "size"), mean_predicted=("p", "mean"),
                                 observed_rate=("y", "mean"))
    return t.round(4)


def calibration_metrics(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "mean_predicted": round(float(p.mean()), 4),
        "observed_rate": round(float(np.mean(y)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
    }


def cost_threshold(costs=COSTS):
    """Decision-theory threshold for a CALIBRATED probability p.

    Flagging a patient costs `intervention_cost` for sure and saves
    `effectiveness * readmission_cost` only if they would have been readmitted.
    Flag when the expected saving beats the cost:  p * eff * C_readmit > C_int.
    """
    return costs["intervention_cost"] / (costs["effectiveness"] * costs["readmission_cost"])


def net_savings(y, p, threshold, costs=COSTS):
    """Net saving vs doing nothing, for flagging everyone with p >= threshold."""
    y = np.asarray(y)
    flag = np.asarray(p) >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    saved = tp * costs["effectiveness"] * costs["readmission_cost"]
    spent = (tp + fp) * costs["intervention_cost"]
    return {
        "threshold": round(float(threshold), 5),
        "flagged": int(flag.sum()),
        "flagged_share": round(float(flag.mean()), 4),
        "true_positives": tp,
        "recall": round(tp / max(int((y == 1).sum()), 1), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "net_saving": round(float(saved - spent), 2),
        "net_saving_per_1000_patients": round(float((saved - spent) / len(y) * 1000), 2),
    }


def tune_threshold(y, p, costs=COSTS, grid=None):
    """Empirical cross-check: the threshold that maximises net saving on (y, p)."""
    if grid is None:
        grid = np.unique(np.round(np.asarray(p), 4))
    best = max(grid, key=lambda t: net_savings(y, p, t, costs)["net_saving"])
    return float(best)


def file_sha256(path):
    """Fingerprint of a file's bytes (used to tie a calibration map to one model file)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_calibration_map(iso, path, model_path=None, costs=COSTS):
    """Write the fitted isotonic step as a plain JSON lookup table.

    Isotonic regression is a piecewise-linear function through (x_thresholds,
    y_thresholds), clipped at both ends, so the table plus `interpolate` gives
    exactly what CalibratedModel.predict_proba gives. JSON instead of a pickle: readable, diff-able, small, and
    loading it never executes code.
    """
    cmap = {
        "method": "isotonic",
        "fit_on": "validation split",
        "x_thresholds": [float(v) for v in iso.X_thresholds_],
        "y_thresholds": [float(v) for v in iso.y_thresholds_],
        "costs_assumed": dict(costs),
        "cost_threshold": cost_threshold(costs),
        "model_sha256": file_sha256(model_path) if model_path else None,
    }
    Path(path).write_text(json.dumps(cmap, indent=1))
    return cmap


def apply_calibration_map(raw_scores, cmap):
    """Raw model score(s) -> calibrated probability, using an exported map."""
    return interpolate(raw_scores, cmap["x_thresholds"], cmap["y_thresholds"])


def run_calibration(costs=COSTS):
    pipeline = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
    frame = dp.get_model_frame()
    _, X_val, X_test, _, y_val, y_test = dp.get_splits(frame)

    raw_val = pipeline.predict_proba(X_val)[:, 1]
    raw_test = pipeline.predict_proba(X_test)[:, 1]

    iso = fit_isotonic(raw_val, y_val)          # fit on validation only
    model = CalibratedModel(pipeline, iso)
    cal_val = model.predict_proba(X_val)[:, 1]
    cal_test = model.predict_proba(X_test)[:, 1]

    t_cost = cost_threshold(costs)
    t_tuned = tune_threshold(y_val, cal_val, costs)   # tuned on validation, scored on test
    # Control: tune a threshold on the RAW score too. If it matches the calibrated policy,
    # the saving comes from choosing the threshold well, not from calibration itself.
    t_raw_tuned = tune_threshold(y_val, raw_val, costs)

    summary = {
        "costs_assumed": costs,
        "calibration_test": {
            "raw": calibration_metrics(y_test, raw_test),
            "isotonic": calibration_metrics(y_test, cal_test),
        },
        "thresholds": {
            "cost_formula": round(t_cost, 5),
            "tuned_on_validation": round(t_tuned, 5),
            "raw_score_tuned_on_validation": round(t_raw_tuned, 5),
        },
        "policies_test": {
            "raw_score_at_0.5 (v1 default)": net_savings(y_test, raw_test, 0.5, costs),
            "calibrated_at_cost_threshold": net_savings(y_test, cal_test, t_cost, costs),
            "calibrated_at_tuned_threshold": net_savings(y_test, cal_test, t_tuned, costs),
            "raw_score_at_tuned_threshold (control)": net_savings(y_test, raw_test, t_raw_tuned, costs),
            "flag_everyone": net_savings(y_test, cal_test, 0.0, costs),
        },
        "reliability_test": {
            "raw": reliability_table(y_test, raw_test).reset_index().to_dict("records"),
            "isotonic": reliability_table(y_test, cal_test).reset_index().to_dict("records"),
        },
    }

    joblib.dump(model, cfg.ARTIFACT_DIR / "calibrated_model.pkl")
    cmap = export_calibration_map(iso, cfg.ARTIFACT_DIR / CALIBRATION_MAP_FILE,
                                  model_path=cfg.ARTIFACT_DIR / "best_model.pkl", costs=costs)
    # The served path (JSON map) must give exactly the probabilities evaluated above.
    served_test = apply_calibration_map(raw_test, cmap)
    summary["served_map_max_abs_diff_test"] = float(np.max(np.abs(served_test - cal_test)))
    (cfg.ARTIFACT_DIR / "calibration_summary.json").write_text(json.dumps(summary, indent=2))

    print("Calibration on TEST (raw vs isotonic):")
    print(pd.DataFrame(summary["calibration_test"]).to_string())
    print("\nThresholds:", summary["thresholds"])
    print("\nServed map vs in-memory calibrator, max |diff| on TEST:",
          summary["served_map_max_abs_diff_test"])
    print("\nPolicies on TEST:")
    print(pd.DataFrame(summary["policies_test"]).T.to_string())
    return summary


if __name__ == "__main__":
    # Import through the package so the pickled class is src.calibrate.CalibratedModel,
    # not __main__.CalibratedModel (which nothing else could load).
    from src.calibrate import run_calibration as _run
    _run()
