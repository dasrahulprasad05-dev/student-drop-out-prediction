# Student Dropout Risk Estimator

A full-stack educational demo that estimates dropout probability from academic progress and engagement data. It contains a FastAPI backend, a small browser frontend, a trained model, a model training script, and a notebook.

## Dataset review

The supplied `student_dropout_risk_2026.csv` has 100,000 rows and 34 columns, with no missing or duplicate records. Its target is `dropout` (`0` = No, `1` = Yes); the observed positive rate is 32.0%. The data also has a `stress_level` field, but this project predicts the explicit `dropout` target. The CSV is excluded from this public repository because it contains a person identifier and demographic fields; the model artifact is included, so the app runs without the CSV.

The model uses eight academic progress and engagement fields: semester 1 and 2 GPA, course units passed and failed, attendance rate, assignments submitted rate, missed deadlines, and library visits per month. It excludes `person_id`, demographic characteristics, and sensitive attributes from model inputs.

The CSV was supplied for this project, but no data-collection or provenance documentation was included. Evaluation scores describe this dataset and the stated random split; they do not establish performance at a real school or for future students.

## Run in VS Code (Windows PowerShell)

Open this folder in VS Code. In **Terminal → New Terminal**, run these commands one at a time:

```powershell
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install --upgrade pip
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --reload
```

Keep the terminal running, then open <http://127.0.0.1:8000/app/> to use the frontend or <http://127.0.0.1:8000/docs> to try the API. Stop the server with Ctrl+C. CORS allows local development origins by default; set `ALLOWED_ORIGINS` to a comma-separated list of trusted origins for a deployment.

The trained model is included, so you can use the app without retraining.

## Retrain

```powershell
backend\.venv\Scripts\python.exe backend\train_model.py --data data\student_dropout_risk_2026.csv
```

The CSV is not in this repository. Put an authorized local copy at `data/student_dropout_risk_2026.csv` or pass its path to `--data` before retraining.

Training compares Logistic Regression, Random Forest, and Histogram Gradient Boosting with stratified five-fold cross-validation. It selects by mean CV ROC-AUC, calibrates the chosen model using training folds, and evaluates once on a stratified 20% held-out set. Reported metrics come from the 80% training split; the deployed model is refit on all 100,000 rows. Preprocessing and fitting for the reported test metrics do not use the held-out rows.

## Tests

```powershell
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
backend\.venv\Scripts\python.exe -m pytest -q backend
```

## Measured evaluation

On this run, Logistic Regression was selected. On the stratified 20% held-out set (20,000 rows), it measured **81.57% accuracy**, **75.19% precision**, **63.32% recall**, **68.75% F1**, **87.80% ROC-AUC**, and a **0.1280 Brier score**. The confusion matrix (actual rows, predicted columns; No, Yes) was `[[12262, 1337], [2348, 4053]]`. These are dataset-specific results, not proof of performance at a real school. `backend/model_info.json` contains the full record.

The frontend's lower/moderate/higher labels are simple display bands over model probability, not validated student-risk categories. This is an educational demo, not a diagnostic or a tool for making decisions about individual students.

## Resume description

**Student Dropout Risk Estimator | Python, pandas, scikit-learn, FastAPI, HTML/CSS/JavaScript** — Built a full-stack educational ML demo to estimate student dropout probability from academic progress and engagement indicators. Compared classifiers using stratified cross-validation, calibrated probability estimates, evaluated on a 20,000-row held-out set, and served predictions through a validated API and responsive web form. On the supplied dataset, the model achieved 87.80% ROC-AUC and 68.75% F1.
