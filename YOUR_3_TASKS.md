# Your 3 tasks before submission (~45–60 min total)

The full repo in this zip is ALREADY TRAINED AND EXECUTED — mlflow.db, mlruns/, and
artifacts/ (including best_model.pkl) are included, so you do NOT need to re-run anything.

## Setup (once)
    cd <unzipped folder>
    python -m venv .venv && .venv\Scripts\activate        (Windows)   or   source .venv/bin/activate (Mac)
    pip install -r requirements.txt

## Task 1 — Docker screenshot (~15 min)
    docker build -t readmission-api .
    docker run -p 8000:8000 readmission-api
    # in a second terminal:
    curl http://localhost:8000/health
📸 Screenshot the build completing + the curl {"status":"ok","model_loaded":true} response.

## Task 2 — GitHub Actions green check (~20 min)
    git init && git add -A && git commit -m "Hospital Readmission MLOps capstone"
    # create a new PRIVATE repo on github.com, then:
    git remote add origin https://github.com/<you>/readmission-mlops.git
    git branch -M main && git push -u origin main
    # IMPORTANT: artifacts/ MUST be pushed (tests + Docker build in CI need it) — it is not gitignored, so `git add -A` covers it.
    # Wait ~5–8 min: Actions tab -> the 'ci' workflow -> green check.
📸 Screenshot the green workflow run showing all steps passed.

## Task 3 — MLflow UI screenshot (~5 min)
    mlflow ui --backend-store-uri sqlite:///mlflow.db
    # open http://localhost:5000
📸 One screenshot of the 'hospital_readmission' experiment (runs list) and one of
   Models -> readmission_classifier showing v1, v2 and the 'production' alias on v2.

## Then finish the report
Open Hospital_Readmission_MLOps_Report.docx, replace the three red
[ INSERT ... SCREENSHOT HERE ] placeholders with your screenshots
(Insert > Pictures), export as PDF, and submit these files individually:
Report PDF, the 3 notebooks, app.py, data_prep.py, train.py, evaluate.py,
retrain.py, monitoring.py.

(Optional but recommended: also paste the Docker/CI/MLflow screenshots into the three
📸 placeholder cells in Operations_Monitoring_and_Evidence.ipynb — Edit > Insert Image.)
