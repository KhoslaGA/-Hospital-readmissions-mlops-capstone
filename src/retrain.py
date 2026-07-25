"""
retrain.py — Stage 4.5: multi-signal retraining trigger + workflow.

Run:  python -m src.retrain
"""
import json
from datetime import datetime, timezone

import config as cfg

PSI_THRESHOLD = 0.20            # representative example for instruction
DRIFT_SHARE_THRESHOLD = 0.30    # representative example for instruction


def decide(summary):
    """Multi-signal trigger: return human-readable reasons for every signal that
    fires. An empty list means no retraining is needed.

    Signals (any one is sufficient — deliberately NOT PSI alone):
      1) prediction PSI > PSI_THRESHOLD          (model output distribution shifted)
      2) drifted-feature share > DRIFT_SHARE_THRESHOLD (broad input drift)
      3) Evidently dataset_drift is True         (dataset-level drift flag)
    """
    reasons = []
    psi = summary.get("prediction_psi", 0.0)
    share = summary.get("share_drifted", 0.0)
    if psi > PSI_THRESHOLD:
        reasons.append(f"prediction PSI {psi:.3f} > {PSI_THRESHOLD} (significant prediction drift)")
    if share > DRIFT_SHARE_THRESHOLD:
        reasons.append(f"drifted-feature share {share:.3f} > {DRIFT_SHARE_THRESHOLD}")
    if summary.get("dataset_drift", False):
        reasons.append("Evidently dataset-level drift flag is True")
    return reasons


def run_retraining_workflow():
    """Read drift_summary.json; if any trigger fires, retrain (re-runs the training
    pipeline, which logs, registers and promotes a new model version) and write a
    governance decision record either way.

    In production the retrain would use freshly LABELLED data; here it re-runs the
    pipeline to demonstrate the automated workflow + versioning.
    """
    summary = json.loads((cfg.ARTIFACT_DIR / "drift_summary.json").read_text())
    reasons = decide(summary)

    decision = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "drift_summary": summary,
        "thresholds": {"prediction_psi": PSI_THRESHOLD,
                       "drift_share": DRIFT_SHARE_THRESHOLD,
                       "dataset_drift": True},
        "triggers_fired": reasons,
        "retrained": bool(reasons),
    }

    if reasons:
        print("RETRAINING TRIGGERED:", *reasons, sep="\n  - ")
        from src.train import train_and_log   # registers + promotes a new version
        best_name, test_metrics = train_and_log()
        decision["new_model"] = best_name
        decision["new_test_metrics"] = test_metrics
    else:
        print("No retraining needed — all signals below thresholds.")

    (cfg.ARTIFACT_DIR / "retraining_decision.json").write_text(json.dumps(decision, indent=2))
    return decision


if __name__ == "__main__":
    run_retraining_workflow()
