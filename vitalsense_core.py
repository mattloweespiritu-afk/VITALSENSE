"""VitalSense core logic shared by the GUI (app.py) and test_cases.py.

No Streamlit code here, so it can be imported without opening the GUI.
Both files call these SAME functions, so the tests check exactly what the GUI does.
"""

import joblib
import numpy as np
import pandas as pd

MODEL_FILE = "vitalsense_model.joblib"

LIMITS = {
    "heartrate": (20, 250, "Heart rate", "/min"),
    "resprate": (4, 60, "Respiratory rate", "/min"),
    "spo2": (50, 100, "SpO2", "%"),
    "temp": (30, 43, "Temperature", "C"),
    "sysbp": (50, 250, "Systolic BP", "mmHg"),
    "diasbp": (30, 150, "Diastolic BP", "mmHg"),
    "bmi": (12, 70, "BMI", "kg/m2"),
}
MIN_AGE = 18
MAX_AGE = 120

HISTORY = {
    "Diabetes mellitus": "diabetes_mellitus",
    "Cirrhosis": "cirrhosis",
    "Hepatic failure": "hepatic_failure",
    "Immunosuppression": "immunosuppression",
    "Leukemia": "leukemia",
    "Lymphoma": "lymphoma",
    "Solid tumor with metastasis": "solid_tumor_with_metastasis",
    "AIDS": "aids",
}


def load_bundle(path=MODEL_FILE):
    """Return (pipeline, threshold, feature_columns, death_index)."""
    bundle = joblib.load(path)
    pipeline = bundle["pipeline"]
    death_index = list(pipeline.classes_).index(1)
    return pipeline, float(bundle["threshold"]), list(bundle["feature_columns"]), death_index


def to_nan(value):
    """A blank number box returns None; the model needs NaN for the imputer."""
    return np.nan if value is None else float(value)


def high_low(highest, lowest):
    """If only one reading was entered, use it for both highest and lowest."""
    if highest is None and lowest is not None:
        highest = lowest
    if lowest is None and highest is not None:
        lowest = highest
    return highest, lowest


def validate(inputs):
    """Return a list of error messages; empty list = inputs are acceptable."""
    errors = []
    age = inputs["age"]
    if age is None:
        errors.append("Age is required.")
    elif age < MIN_AGE:
        errors.append(f"VitalSense is for adults only: age must be {MIN_AGE} or older (entered {age:g}).")
    elif age > MAX_AGE:
        errors.append(f"Age {age:g} is not possible (maximum {MAX_AGE}). Please check the entry.")

    for key, (low, high, name, unit) in LIMITS.items():
        for which in ("highest", "lowest"):
            value = inputs.get(f"{key}_{which}")
            if value is not None and not (low <= value <= high):
                label = name if key in ("spo2", "bmi") else f"{which.capitalize()} {name.lower()}"
                errors.append(
                    f"{label} {value:g} {unit} is outside the possible range "
                    f"{low}-{high} {unit}. Please check the entry."
                )

    for key, (_, _, name, _) in LIMITS.items():
        hi, lo = inputs.get(f"{key}_highest"), inputs.get(f"{key}_lowest")
        if hi is not None and lo is not None and hi < lo:
            errors.append(f"{name}: highest ({hi:g}) is lower than lowest ({lo:g}).")
    return errors


def build_row(inputs, feature_columns):
    """One-row DataFrame in EXACTLY the saved feature column order."""
    gender_code = {"Male": 1, "Female": 0}.get(inputs["gender"], np.nan)
    values = {
        "age": to_nan(inputs["age"]),
        "gender": gender_code,
        "bmi": to_nan(inputs.get("bmi_highest")),
        "elective_surgery": 1 if inputs["elective_surgery"] else 0,
        "ventilated_apache": 1 if inputs["ventilated"] else 0,
        "d1_spo2_min": to_nan(inputs.get("spo2_lowest")),
        "gcs_eyes_apache": to_nan(inputs["gcs_eye"]),
        "gcs_verbal_apache": to_nan(inputs["gcs_verbal"]),
        "gcs_motor_apache": to_nan(inputs["gcs_motor"]),
    }
    for vital in ("heartrate", "resprate", "temp", "sysbp", "diasbp"):
        highest, lowest = high_low(inputs.get(f"{vital}_highest"), inputs.get(f"{vital}_lowest"))
        values[f"d1_{vital}_max"] = to_nan(highest)
        values[f"d1_{vital}_min"] = to_nan(lowest)
    for column in HISTORY.values():
        values[column] = 1 if inputs["history"][column] else 0

    missing = [c for c in feature_columns if c not in values]
    extra = [c for c in values if c not in feature_columns]
    if missing or extra:
        raise ValueError(f"Input row does not match the model. Missing: {missing}. Extra: {extra}.")
    return pd.DataFrame([[values[c] for c in feature_columns]], columns=feature_columns, dtype=float)


def risk_band(risk, threshold):
    """High if risk >= threshold, Moderate if >= half of it, else Low."""
    if risk >= threshold:
        return "High"
    if risk >= threshold / 2:
        return "Moderate"
    return "Low"
