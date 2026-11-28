"""FastAPI backend for the student dropout risk estimation demo."""

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from features import INPUT_FIELDS
from predictor import package, predict_dropout

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).parent
INFO_PATH = BASE_DIR / "model_info.json"
model_info = json.loads(INFO_PATH.read_text(encoding="utf-8")) if INFO_PATH.exists() else {}

app = FastAPI(
    title="Student Dropout Risk Estimator",
    description="An educational demo estimating dropout probability from academic progress and engagement inputs.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Student(BaseModel):
    gpa_semester_1: float = Field(ge=0, le=4, allow_inf_nan=False)
    gpa_semester_2: float = Field(ge=0, le=4, allow_inf_nan=False)
    units_passed: int = Field(ge=0, le=24)
    units_failed: int = Field(ge=0, le=17)
    attendance_rate: float = Field(ge=0, le=100, allow_inf_nan=False)
    assignments_submitted_rate: float = Field(ge=0, le=100, allow_inf_nan=False)
    missed_deadlines: int = Field(ge=0, le=20)
    library_visits_per_month: int = Field(ge=0, le=30)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gpa_semester_1": 2.6,
                "gpa_semester_2": 2.0,
                "units_passed": 10,
                "units_failed": 3,
                "attendance_rate": 72,
                "assignments_submitted_rate": 68,
                "missed_deadlines": 4,
                "library_visits_per_month": 2,
            }
        }
    }


class Prediction(BaseModel):
    dropout_probability: float = Field(ge=0, le=1)
    risk_band: str
    predicted_dropout: bool
    message: str
    note: str


THRESHOLD = float(package.get("decision_threshold", 0.5))


def get_risk_band(probability: float) -> str:
    if probability < 0.30:
        return "Lower estimate"
    if probability < 0.60:
        return "Moderate estimate"
    return "Higher estimate"


@app.get("/")
def home():
    return {
        "status": "ok",
        "message": "Student Dropout Risk API is running. Open /app/ or /docs.",
        "model": package["model_name"],
        "input_count": len(INPUT_FIELDS),
    }


@app.get("/model-info")
def get_model_info():
    return model_info


@app.post("/predict", response_model=Prediction)
def predict(student: Student):
    try:
        probability = predict_dropout(student.model_dump())
    except Exception as error:
        logger.exception("Dropout prediction failed")
        raise HTTPException(status_code=500, detail="Prediction could not be calculated.") from error

    band = get_risk_band(probability)
    return Prediction(
        dropout_probability=round(probability, 4),
        risk_band=band,
        predicted_dropout=probability >= THRESHOLD,
        message=f"The model estimates a {probability:.1%} dropout probability from these inputs.",
        note="For learning purposes only. This estimate is not a diagnosis or a basis for decisions about a student.",
    )


FRONTEND_DIR = BASE_DIR.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
