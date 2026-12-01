# Hospital Readmission Risk — End-to-End MLOps Pipeline

[![ci](https://github.com/KhoslaGA/-Hospital-readmissions-mlops-capstone/actions/workflows/ci.yml/badge.svg)](https://github.com/KhoslaGA/-Hospital-readmissions-mlops-capstone/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KhoslaGA/-Hospital-readmissions-mlops-capstone/blob/capstone-v3-serve-calibrated/colab_quickstart.ipynb)
[![Open v2 in Colab](https://img.shields.io/badge/Colab-v2%20calibration-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/KhoslaGA/-Hospital-readmissions-mlops-capstone/blob/capstone-v3-serve-calibrated/calibration_and_threshold.ipynb)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)

Predicts whether a diabetic patient will be readmitted to hospital within 30 days, and runs the
full production loop around the model: **validate → train → track → register → serve → monitor →
retrain → govern**.

The problem has the same shape as insurance claims and underwriting risk scoring. It is a rare
event (about 9% positive), the features are administrative and coded, and the model has to stay
trustworthy after deployment. That calls for leakage-safe preparation, honest metrics, drift
monitoring and an audit trail, not just a good validation score.

---

## Architecture

```mermaid
flowchart LR
    A[Raw encounters<br/>101,766 rows] --> B[data_prep.py<br/>dedupe · label validity · features]
    B --> C[train.py<br/>LogReg baseline vs XGBoost]
    C --> D[(MLflow<br/>tracking + registry)]
    D -->|'production' alias| E[FastAPI service<br/>Docker · /health · /predict]
    E --> F[predictions.log<br/>audit trail]
    G[New batch] --> H[monitoring.py<br/>Evidently drift + prediction PSI]
    H --> I{retrain.py<br/>multi-signal trigger}
    I -->|fired| C
    I --> J[retraining_decision.json<br/>governance record]
```

CI (GitHub Actions) runs the test suite, builds the Docker image, starts the container and calls
the live `/health` and `/predict` endpoints on every push.

---

## Results

Held-out test set, 20% of patients, stratified, never seen during training or model selection:

| Model | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| **XGBoost (selected)** | **0.638** | **0.169** | 0.449 | 0.149 |

Model selection on the validation set:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression (baseline) | 0.654 | 0.171 |
| XGBoost | 0.657 | 0.177 |

PR-AUC of 0.169 is about 1.9× the ~9% base rate. With this much imbalance PR-AUC is the honest
headline, because ROC-AUC flatters a model that ranks the many negatives well but still struggles
on the rare positives.

---

## v2: calibrated probabilities and a cost-based alert threshold

v1 ranked patients but its scores were not probabilities, and it flagged everyone above an arbitrary
0.5. v2 (`src/calibrate.py`, `calibration_and_threshold.ipynb`) fits **isotonic regression** on the
validation split's scores, then picks the alert threshold from an explicit cost model. Everything
below is measured on the untouched test split (13,995 patients, 8.97% readmitted).

| Test split | Raw score (v1) | Isotonic-calibrated (v2) |
|---|---|---|
| Mean predicted vs observed rate (0.0897) | 0.4021 | **0.0897** |
| Brier score (lower is better) | 0.1912 | **0.0794** |
| Log loss | 0.5658 | **0.2940** |
| Expected calibration error (10 deciles) | 0.3124 | **0.0087** |
| ROC-AUC | 0.6383 | 0.6381 |

Calibration fixes what the score *means*, not how well it ranks: ROC-AUC is essentially unchanged.

**Threshold from cost.** Flagging a patient for a post-discharge intervention costs the intervention
for certain, and saves `effectiveness × readmission cost` only if they would have been readmitted.
With a calibrated probability *p*, flag when `p > intervention_cost / (effectiveness × readmission_cost)`.
The costs are **illustrative assumptions**, not hospital data: readmission $15,000, intervention
$500, intervention prevents 25% of readmissions, giving a threshold of 0.133.

| Policy (scored on test) | Threshold | Flagged | Recall | Precision | Net saving per 1,000 patients |
|---|---|---|---|---|---|
| v1: raw score ≥ 0.5 | 0.50 | 27.1% | 0.449 | 0.149 | $15,452 |
| **v2: calibrated ≥ cost formula** | 0.133 | 17.6% | 0.334 | 0.170 | **$24,419** |
| Calibrated, threshold tuned on validation | 0.133 | 17.6% | 0.334 | 0.170 | $24,419 |
| Control: raw score, threshold tuned on validation | 0.553 | 17.6% | 0.335 | 0.171 | $24,651 |
| Flag everyone | 0 | 100% | 1.000 | 0.090 | −$163,719 |

What this does and does not show:

- The gain over v1 comes from **choosing the threshold from cost**. The control row shows that a
  threshold tuned directly on the raw score lands in the same place. Calibration's contribution is
  that the threshold can be written down from the economics with no tuning, re-derived instantly
  when a cost changes, and that the score can be read as a real probability (for budgeting a
  programme, or pricing).
- The answer depends heavily on the assumptions. Across intervention costs of $250–$1,000 and
  effectiveness of 15–40%, the formula threshold ranges from 0.04 to 0.44 and the share of patients
  flagged from 0.1% to 94% (sensitivity table in the notebook).

### Serving the calibrated probability (v3)

The API now serves the calibrated probability and flags patients at the cost-based threshold.
`python -m src.calibrate` exports the isotonic step as a small JSON lookup table,
`artifacts/calibration_map.json` (the knots of the fitted curve plus the cost threshold), and
`app.py` applies it to the pipeline's raw score:

```json
POST /predict  ->  {"readmission_probability": 0.0288, "raw_score": 0.1065, "calibrated": true,
                    "flag_for_intervention": 0, "threshold": 0.1333}
```

- **One function for evaluation and serving.** Both the offline evaluation and the API compute the
  calibrated probability with the same float64 interpolation, and `src.calibrate` checks it: the
  served map differs from the evaluated calibrator by 0.0 on all 13,995 test patients. (sklearn's
  own `predict` works in float32 and differed by up to 4e-8, enough to flip one patient sitting on
  the threshold, so the shared function replaced it. That is why the v2 figures above moved
  slightly: ECE 0.0093 → 0.0087, ROC-AUC 0.6376 → 0.6381, and one more patient flagged.)
- **A stale map is refused, not applied.** The map stores a SHA-256 fingerprint of the model file
  it was fitted on. After a retrain the fingerprint no longer matches, so the API falls back to the
  v1 behaviour (raw score, 0.5 threshold), reports `"calibrated": false` and says why on `/health`,
  until `src.calibrate` is re-run. The one-click notebook re-fits the map after retraining.
- **JSON, not a pickle.** The table is readable, diff-able in a pull request, and loading it runs
  no code.
- **Breaking change:** `readmitted_30d` is renamed `flag_for_intervention`, because at a 0.133
  threshold it means "worth intervening", not "will be readmitted".
- CI now fails unless the running container returns `"calibrated": true` at the map's threshold.

---

## Monitoring and automated retraining

Two monthly post-deployment batches of 5,000 encounters were **simulated** and compared against
the training reference. Month 1 has a moderate shift; month 2 a stronger one: stays 3–6 days
longer, 1.6× the medications, patients 20 years older and more circulatory diagnoses.

| Signal | Threshold | Month 1 | Month 2 |
|---|---|---|---|
| Prediction PSI (model output shift) | > 0.20 | 0.169 | **0.270 — fired** |
| Share of drifted features (Evidently) | > 0.30 | 0.154 (6 of 39) | 0.205 (8 of 39) |
| Dataset-level drift flag | True | False | False |
| **Decision** | | No retrain (recorded) | **Retrain → new registry version** |

Month 1 stayed under every threshold, and the "no retrain" decision was still written to the
governance record. In month 2 the prediction-drift signal fired while feature-level drift did not.
Model outputs can shift significantly even when no single input looks alarming, which is why the
trigger combines three signals instead of relying on one. The workflow retrained, registered a new
model version, re-pointed the `production` alias, and wrote a timestamped decision record
(`artifacts/retraining_decision.json`) saying which trigger fired and why.

---

## Key design decisions

- **One encounter per patient.** Patients appear many times in the raw data. Keeping only their
  first encounter stops the same person landing in both train and test.
- **Excluded expired and hospice discharges.** Those patients cannot be readmitted, so keeping them
  would fill the negative class with labels that mean something different.
- **Preprocessing lives inside the sklearn `Pipeline`.** It is fit on the training split only, and
  the exact same object is what the API serves, so there is no train/serve skew.
- **Class weighting instead of resampling.** `scale_pos_weight` for XGBoost and
  `class_weight="balanced"` for the baseline handle the imbalance without synthetic rows.
- **Clinically grouped features.** ~700 raw ICD-9 codes are grouped into ~10 categories
  (Strack et al., 2014), and the engineered features include prior-service utilisation and the
  count of medication changes at discharge.
- **Every prediction is logged** with a timestamp, inputs and output. That is the audit trail a
  regulated setting needs.

---

## Limitations and next steps

- **Modest discrimination (test ROC-AUC 0.64).** The features are administrative codes, not
  clinical notes or lab trends, and 30-day readmission is hard to predict from this data.
- **Re-calibration after a retrain is a separate step.** The retraining workflow replaces the model
  but does not re-fit the calibration map; until `src.calibrate` runs, the API serves the raw score
  (and says so). Re-fitting inside `retrain.py` is the next increment.
- **The cost figures are assumptions.** A real deployment needs the hospital's own costs and the
  intervention's measured effect; the threshold moves a lot when they change.
- **Calibration re-uses the validation split**, which also chose between the two models. With only
  two candidates the leakage is small, but a separate calibration split would be cleaner.
- **Calibration can drift.** If the readmission rate shifts, re-fit the isotonic step on recent
  labelled data before retraining the whole model.
- **The drift is simulated, and retraining re-uses the same labelled data.** In production,
  retraining would wait for fresh outcome labels, which arrive at least 30 days late.
- **Validation-to-test drop (0.657 → 0.638).** Cross-validation would give a tighter estimate.

---

## Run it

**In Colab (no setup):** click the *Open in Colab* badge above. The notebook clones this repo,
installs dependencies, and runs training, two months of monitoring, retraining, re-calibration, the tests and a live API call.
A few minutes on a free CPU runtime.

**Locally:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # macOS also: brew install libomp

python -m src.train                        # train, log to MLflow, register 'production'
python -m src.generate_current_batch       # simulate a drifted batch
python -m src.monitoring                   # Evidently drift report + prediction PSI
python -m src.retrain                      # trigger check -> retrain + decision record
python -m src.calibrate                    # v2: calibration + cost threshold; writes the map the API serves
pytest tests/ -q

uvicorn app:app --reload                   # API on http://127.0.0.1:8000
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**With Docker:**

```bash
docker build -t readmission-api .
docker run -p 8000:8000 readmission-api
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"features":{"time_in_hospital":9,"num_medications":30,"number_inpatient":3,"age":75,"insulin":"Up","diag_1":"Circulatory"}}'
```

---

## Repository layout

```
├── src/
│   ├── data_prep.py              cleaning, label validity, feature engineering, splits
│   ├── train.py                  baseline + XGBoost, MLflow tracking, registry promotion
│   ├── evaluate.py               imbalance-aware metrics
│   ├── generate_current_batch.py simulated post-deployment batch with drift
│   ├── monitoring.py             Evidently feature drift + prediction PSI
│   ├── retrain.py                multi-signal trigger + governance record
│   └── calibrate.py              v2: isotonic calibration, cost threshold, served calibration map
├── app.py                        FastAPI service: calibrated probability, intervention flag, prediction log
├── tests/                        API + calibration tests, run in CI
├── Data_Preparation.ipynb        executed EDA + preparation walkthrough
├── Model_Development_and_Tracking.ipynb
├── Operations_Monitoring_and_Evidence.ipynb
├── colab_quickstart.ipynb        one-click run of the whole pipeline
├── calibration_and_threshold.ipynb  v2: calibration, cost threshold, sensitivity
├── artifacts/                    served model, reference sample, drift + retrain records
├── Dockerfile
└── .github/workflows/ci.yml      test → build → run container → hit live endpoints
```

---

## Data

[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008),
UCI Machine Learning Repository (CC BY 4.0). Strack, B. et al. (2014), *Impact of HbA1c
Measurement on Hospital Readmission Rates*, BioMed Research International.

---

*Built as the MLOps capstone of my Machine Learning & AI program (IIIT-Bangalore), then documented
and extended for this portfolio. I'm a licensed insurance broker moving into ML engineering; this
is the same toolkit I apply to insurance risk problems.*
