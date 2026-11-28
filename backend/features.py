"""Model inputs shared by training, inference, and the web form."""

INPUT_FIELDS = (
    "gpa_semester_1",
    "gpa_semester_2",
    "units_passed",
    "units_failed",
    "attendance_rate",
    "assignments_submitted_rate",
    "missed_deadlines",
    "library_visits_per_month",
)

FIELD_LABELS = {
    "gpa_semester_1": "Semester 1 GPA (0–4)",
    "gpa_semester_2": "Semester 2 GPA (0–4)",
    "units_passed": "Course units passed",
    "units_failed": "Course units failed",
    "attendance_rate": "Attendance rate (%)",
    "assignments_submitted_rate": "Assignments submitted (%)",
    "missed_deadlines": "Missed deadlines",
    "library_visits_per_month": "Library visits per month",
}

FIELD_BOUNDS = {
    "gpa_semester_1": (0, 4),
    "gpa_semester_2": (0, 4),
    "units_passed": (0, 24),
    "units_failed": (0, 17),
    "attendance_rate": (0, 100),
    "assignments_submitted_rate": (0, 100),
    "missed_deadlines": (0, 20),
    "library_visits_per_month": (0, 30),
}


def select_inputs(row: dict) -> dict:
    return {field: row[field] for field in INPUT_FIELDS}
