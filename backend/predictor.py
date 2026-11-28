"""Load the saved dropout classifier and calculate a probability estimate."""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from features import INPUT_FIELDS, select_inputs

MODEL_PATH = Path(__file__).parent / "dropout_model.joblib"
if not MODEL_PATH.exists():
    raise RuntimeError("dropout_model.joblib is missing from the backend folder.")

package = joblib.load(MODEL_PATH)
if not isinstance(package, dict) or not {"model", "model_name", "input_fields"}.issubset(package):
    raise RuntimeError("Saved model has an unexpected format; retrain with train_model.py.")
if package["input_fields"] != list(INPUT_FIELDS):
    raise RuntimeError("Saved model inputs do not match backend/features.py.")

model = package["model"]
if not hasattr(model, "predict_proba"):
    raise RuntimeError("Saved dropout model cannot return probabilities.")

saved_version = package.get("sklearn_version")
if saved_version and saved_version != sklearn.__version__:
    warnings.warn(
        f"Model uses scikit-learn {saved_version}; runtime has {sklearn.__version__}. "
        "Install backend/requirements.txt to match the model version.",
        RuntimeWarning,
        stacklevel=2,
    )


def predict_dropout(student: dict) -> float:
    values = select_inputs(student)
    frame = pd.DataFrame([values], columns=INPUT_FIELDS)
    numeric = frame.to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Student inputs must be finite numbers.")
    classes = list(model.classes_)
    if 1 not in classes:
        raise RuntimeError("The model does not contain the dropout=1 class.")
    return float(model.predict_proba(frame)[0][classes.index(1)])
