"""
train.py — Stage 3: train a baseline + advanced model, track with MLflow,
register and promote the best. Imported by Model_Development_and_Tracking.ipynb.

Run:  python -m src.train
"""
import json

import joblib
import mlflow
import numpy as np
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as cfg
from src import data_prep as dp
from src.evaluate import compute_metrics

REFERENCE_SAMPLE_N = 5000


def _build_models(preprocessor, scale_pos_weight):
    """Two FULL pipelines: preprocessing + classifier (leakage-safe by design)."""
    baseline = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=cfg.RANDOM_STATE)),
    ])
    advanced = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", XGBClassifier(scale_pos_weight=scale_pos_weight, **cfg.XGB_PARAMS)),
    ])
    return {"logistic_regression_baseline": baseline, "xgboost_advanced": advanced}


def train_and_log():
    """Train both models, log to MLflow, register + promote the best by val ROC-AUC."""
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)

    # --- data (split FIRST; preprocessing is fit on train only, inside the pipeline)
    frame = dp.get_model_frame()
    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits(frame)
    numeric, categorical = dp.get_feature_lists(frame)
    preprocessor = dp.build_preprocessor(numeric, categorical)

    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    models = _build_models(preprocessor, scale_pos_weight)

    run_info = {}
    for name, pipe in models.items():
        with mlflow.start_run(run_name=name) as run:
            pipe.fit(X_train, y_train)
            val_prob = pipe.predict_proba(X_val)[:, 1]
            metrics = compute_metrics(y_val, val_prob)

            clf = pipe.named_steps["clf"]
            params = {"model_type": type(clf).__name__,
                      "scale_pos_weight": round(scale_pos_weight, 3)}
            params.update({k: v for k, v in clf.get_params().items()
                           if isinstance(v, (int, float, str, bool)) and v is not None})
            mlflow.log_params(params)
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
            mlflow.sklearn.log_model(pipe, name="model")

            run_info[name] = {"run_id": run.info.run_id, "pipeline": pipe,
                              "val_metrics": metrics}
            print(f"[{name}] val: {metrics}")

    # --- select best by validation ROC-AUC
    best_name = max(run_info, key=lambda n: run_info[n]["val_metrics"]["roc_auc"])
    best = run_info[best_name]
    test_prob = best["pipeline"].predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob)
    print(f"[BEST={best_name}] test: {test_metrics}")

    # --- register + promote to the 'production' alias
    client = MlflowClient()
    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", cfg.REGISTERED_MODEL)
    client.set_registered_model_alias(cfg.REGISTERED_MODEL, "production", mv.version)
    print(f"registered {cfg.REGISTERED_MODEL} v{mv.version} -> alias 'production'")

    # --- artefacts for serving + monitoring
    joblib.dump(best["pipeline"], cfg.ARTIFACT_DIR / "best_model.pkl")
    (cfg.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(
        {"best_model": best_name, "registered_version": mv.version,
         "validation": best["val_metrics"], "test": test_metrics,
         "all_validation": {n: r["val_metrics"] for n, r in run_info.items()}},
        indent=2))
    X_train.sample(min(REFERENCE_SAMPLE_N, len(X_train)),
                   random_state=cfg.RANDOM_STATE).to_csv(
        cfg.ARTIFACT_DIR / "reference_sample.csv", index=False)
    (cfg.ARTIFACT_DIR / "input_columns.json").write_text(
        json.dumps(list(X_train.columns), indent=2))

    return best_name, test_metrics


if __name__ == "__main__":
    train_and_log()
