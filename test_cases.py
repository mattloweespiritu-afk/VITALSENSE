"""Run three example patients through the SAME code the GUI uses.

Each patient is written as the same `inputs` dictionary the Streamlit form builds,
then goes through validate() -> build_row() -> predict_proba() -> risk_band(),
and the flags come from clinical_rules.abnormal_flags(), exactly as in app.py.

The model is NOT changed here; this only reports what it predicts.

Run with:  py -3.13 test_cases.py
"""

import pandas as pd

import clinical_rules as rules
from vitalsense_core import HISTORY, build_row, load_bundle, risk_band, validate


def make_inputs(**form):
    """Start from an empty form (everything blank / unticked), then fill in values."""
    inputs = {
        "age": None, "gender": "Not recorded", "bmi_highest": None,
        "elective_surgery": False, "ventilated": False,
        "spo2_lowest": None, "gcs_eye": None, "gcs_verbal": None, "gcs_motor": None,
        "history": {column: False for column in HISTORY.values()},
    }
    for vital in ("heartrate", "resprate", "temp", "sysbp", "diasbp"):
        inputs[f"{vital}_highest"] = None
        inputs[f"{vital}_lowest"] = None
    history = form.pop("history", [])
    inputs.update(form)
    for column in history:
        inputs["history"][column] = True
    return inputs


stable = make_inputs(
    age=77, gender="Female",
    temp_highest=36.7, heartrate_highest=98, resprate_highest=20, spo2_lowest=97,
    sysbp_highest=140, diasbp_highest=80,
    gcs_eye=4, gcs_verbal=5, gcs_motor=6,
    ventilated=False, elective_surgery=False,
)

unstable = make_inputs(
    age=68, gender="Male",
    heartrate_highest=135, heartrate_lowest=110,
    resprate_highest=30, resprate_lowest=24,
    spo2_lowest=86,
    temp_highest=39.4,
    sysbp_highest=110, sysbp_lowest=85,
    diasbp_lowest=50,
    gcs_eye=2, gcs_verbal=3, gcs_motor=4,
    ventilated=True,
    history=["immunosuppression"],
)

after = dict(unstable)
after.update(
    heartrate_highest=95, heartrate_lowest=88,
    resprate_highest=20, resprate_lowest=18,
    spo2_lowest=95,
    temp_highest=37.6, temp_lowest=None,
    sysbp_highest=120, sysbp_lowest=110,
    gcs_eye=4, gcs_verbal=5, gcs_motor=6,
    ventilated=False,
)

CASES = [
    ("1. Stable patient (Mrs. Damerae)", stable, "Low"),
    ("2. Unstable patient", unstable, "High"),
    ("3. Unstable patient after interventions", after, "lower than patient 2"),
]


def run_patient(inputs, pipeline, threshold, feature_columns, death_index):
    """Same steps as the 'Assess Patient' button in app.py."""
    errors = validate(inputs)
    if errors:
        return {"errors": errors}
    row = build_row(inputs, feature_columns)
    risk = float(pipeline.predict_proba(row)[0, death_index])
    patient = {c: (None if pd.isna(v) else v) for c, v in row.iloc[0].items()}
    return {
        "errors": [],
        "row": row,
        "risk": risk,
        "band": risk_band(risk, threshold),
        "flags": rules.abnormal_flags(patient),
    }


def main():
    pipeline, threshold, feature_columns, death_index = load_bundle()
    print(f"Saved alarm threshold: {threshold:.1%}  "
          f"(High >= {threshold:.1%}, Moderate >= {threshold / 2:.1%}, otherwise Low)\n")

    results = {}
    for title, inputs, expected in CASES:
        print("=" * 72)
        print(title)
        print("=" * 72)
        result = run_patient(inputs, pipeline, threshold, feature_columns, death_index)
        results[title] = result
        if result["errors"]:
            print("  INPUT ERRORS (not assessed):")
            for message in result["errors"]:
                print(f"    - {message}")
            print()
            continue

        print(f"  Risk:      {result['risk']:.1%}")
        print(f"  Risk band: {result['band']}")
        print(f"  Expected:  {expected}")
        print("  Flags:")
        if not result["flags"]:
            print("    No abnormal findings.")
        for group, items in result["flags"].items():
            print(f"    {group}:")
            for item in items:
                print(f"      - {item}")
        print()

    r1, r2, r3 = (results[title] for title, _, _ in CASES)
    print("=" * 72)
    print("CHECKS")
    print("=" * 72)
    checks = [
        ("Patient 1 band is Low", r1.get("band") == "Low", r1.get("band")),
        ("Patient 2 band is High", r2.get("band") == "High", r2.get("band")),
        ("Patient 3 risk is lower than patient 2",
         "risk" in r2 and "risk" in r3 and r3["risk"] < r2["risk"],
         f"{r3.get('risk', float('nan')):.1%} vs {r2.get('risk', float('nan')):.1%}"),
    ]
    for name, ok, got in checks:
        print(f"  {'PASS    ' if ok else 'MISMATCH'} {name}  (got: {got})")


if __name__ == "__main__":
    main()
