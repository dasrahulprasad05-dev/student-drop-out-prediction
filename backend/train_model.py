"""Train and evaluate the student dropout risk model.

From the project directory:
    python backend/train_model.py --data data/student_dropout_risk_2026.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FIELD_BOUNDS, INPUT_FIELDS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "student_dropout_risk_2026.csv"
MODEL_PATH = Path(__file__).resolve().parent / "dropout_model.joblib"
INFO_PATH = Path(__file__).resolve().parent / "model_info.json"
TARGET = "dropout"
RANDOM_STATE = 42


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path)
    required = set(INPUT_FIELDS) | {TARGET}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    X = data.loc[:, INPUT_FIELDS].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data[TARGET], errors="coerce")
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Selected model fields and dropout target must not contain missing/non-numeric values.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Model input fields must contain finite numbers.")
    for field, (minimum, maximum) in FIELD_BOUNDS.items():
        if not X[field].between(minimum, maximum).all():
            raise ValueError(f"{field} values must be between {minimum} and {maximum}.")
    if not set(y.unique()).issubset({0, 1}) or y.nunique() != 2:
        raise ValueError("The dropout target must contain both 0 (No) and 1 (Yes).")
    return X, y.astype(int)


def candidates() -> dict[str, object]:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver="liblinear", max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=14,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=160,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            learning_rate=0.08,
            random_state=RANDOM_STATE,
        ),
    }


def train(data_path: Path, model_path: Path = MODEL_PATH) -> dict:
    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_candidates = candidates()
    cv_auc: dict[str, float] = {}
    for name, estimator in model_candidates.items():
        scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        cv_auc[name] = float(scores.mean())
        print(f"{name}: mean CV ROC-AUC = {cv_auc[name]:.4f}")

    best_name = max(cv_auc, key=cv_auc.get)
    # Calibrate scores using training folds only so that the API probability is
    # less dependent on the raw probability scale of the selected estimator.
    calibrated = CalibratedClassifierCV(
        estimator=model_candidates[best_name], method="sigmoid", cv=cv, n_jobs=-1
    )
    calibrated.fit(X_train, y_train)
    probabilities = calibrated.predict_proba(X_test)[:, list(calibrated.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "cv_roc_auc": cv_auc[best_name],
    }
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()

    # Refit the chosen calibrated classifier on all records for deployment.
    deployed = CalibratedClassifierCV(
        estimator=model_candidates[best_name],
        method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    deployed.fit(X, y)
    package = {
        "model": deployed,
        "model_name": best_name,
        "sklearn_version": sklearn.__version__,
        "input_fields": list(INPUT_FIELDS),
        "decision_threshold": 0.5,
        "test_metrics": metrics,
        "confusion_matrix": matrix,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(package, model_path)

    info = {
        "best_model": best_name,
        "scikit_learn_version": sklearn.__version__,
        "input_fields": list(INPUT_FIELDS),
        "test_scores": metrics,
        "confusion_matrix": matrix,
        "test_rows": int(len(y_test)),
        "dataset_rows": int(len(y)),
        "reported_metrics_train_rows": int(len(y_train)),
        "deployment_training_rows": int(len(y)),
        "reported_metrics_train_rows": int(len(y_train)),
        "deployment_training_rows": int(len(y)),
        "dropout_prevalence": float(y.mean()),
        "threshold": 0.5,
        "target_definition": "dropout=1 means Yes; dropout=0 means No",
    }
    INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"\nSelected: {best_name}")
    print(f"Held-out rows: {len(y_test)} (stratified 20% split)")
    print("Held-out metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    print("Confusion matrix (true rows, predicted columns; No, Yes):")
    print(matrix)
    print(classification_report(y_test, predictions, target_names=["No dropout", "Dropout"], zero_division=0))
    print(f"Saved model: {model_path}")
    return package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the student dropout CSV")
    parser.add_argument("--output", type=Path, default=MODEL_PATH, help="Path for dropout_model.joblib")
    args = parser.parse_args()
    train(args.data, args.output)
