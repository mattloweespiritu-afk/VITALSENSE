"""Rule-based explanation of a patient's vital signs for VitalSense.

These rules are SEPARATE from the machine-learning model. They do not change
the risk prediction; they only explain the bedside findings in plain words
(ADPIE: Diagnosis = abnormal flags, Planning = suggested nursing priorities).

Inputs use the same column names as the model (e.g. "d1_heartrate_max"), so the
GUI can pass one dictionary to both the model and these rules.

Adult ranges only. Decision support for the nurse, not a diagnosis.

Run with:  python clinical_rules.py   (prints a test for two example patients)
"""

import pandas as pd

NORMAL = "normal"
WARNING = "warning"
URGENT = "urgent"

VENTILATOR_NOTE = (
    "Patient is on a ventilator; respiratory rate is machine-controlled, "
    "interpret with caution."
)

RESPIRATORY = "Respiratory"
CARDIOVASCULAR = "Cardiovascular"
NEUROLOGICAL = "Neurological"
TEMPERATURE = "Temperature / infection"
GROUP_ORDER = [RESPIRATORY, CARDIOVASCULAR, NEUROLOGICAL, TEMPERATURE]

VITALS = {
    "temp": {
        "name": "Temperature", "unit": "C", "group": TEMPERATURE,
        "normal": (36.1, 38.0), "urgent_low": 35.0, "urgent_high": 39.1,
        "range_text": "36.1-38.0 C",
    },
    "heartrate": {
        "name": "Heart rate", "unit": "/min", "group": CARDIOVASCULAR,
        "normal": (60, 100), "urgent_low": 40, "urgent_high": 131,
        "range_text": "60-100 /min",
    },
    "resprate": {
        "name": "Respiratory rate", "unit": "/min", "group": RESPIRATORY,
        "normal": (12, 20), "urgent_low": 8, "urgent_high": 25,
        "range_text": "12-20 /min",
    },
    "spo2": {
        "name": "SpO2", "unit": "%", "group": RESPIRATORY,
        "normal": (95, 100), "urgent_low": 91, "urgent_high": None,
        "range_text": "95-100 %",
    },
    "sysbp": {
        "name": "Systolic BP", "unit": "mmHg", "group": CARDIOVASCULAR,
        "normal": (100, 139), "urgent_low": 90, "urgent_high": 180,
        "range_text": "100-139 mmHg",
    },
    "diasbp": {
        "name": "Diastolic BP", "unit": "mmHg", "group": CARDIOVASCULAR,
        "normal": (60, 89), "urgent_low": 40, "urgent_low_strict": True,
        "urgent_high": 120, "range_text": "60-89 mmHg",
    },
}

COLUMNS = {
    "temp": [("d1_temp_min", "lowest"), ("d1_temp_max", "highest")],
    "heartrate": [("d1_heartrate_min", "lowest"), ("d1_heartrate_max", "highest")],
    "resprate": [("d1_resprate_min", "lowest"), ("d1_resprate_max", "highest")],
    "spo2": [("d1_spo2_min", "lowest")],
    "sysbp": [("d1_sysbp_min", "lowest"), ("d1_sysbp_max", "highest")],
    "diasbp": [("d1_diasbp_min", "lowest"), ("d1_diasbp_max", "highest")],
}

GCS_COLUMNS = ["gcs_eyes_apache", "gcs_verbal_apache", "gcs_motor_apache"]

CONCERN = {
    RESPIRATORY: "respiratory concern",
    CARDIOVASCULAR: "cardiovascular concern",
    NEUROLOGICAL: "neurological concern",
    TEMPERATURE: "temperature / possible infection concern",
}


def _missing(value):
    """True for None, NaN, or an empty string from a form."""
    if value is None or value == "":
        return True
    try:
        return pd.isna(value)
    except TypeError:
        return False


def _fmt(value):
    """Show 37.0 as 37 and 37.45 as 37.5 so the table stays readable."""
    value = float(value)
    return f"{value:.0f}" if value == int(value) else f"{value:.1f}"


def classify_vital(vital, value):
    """Return normal / warning / urgent for one vital-sign value."""
    rule = VITALS[vital]
    low, high = rule["normal"]
    if low <= value <= high:
        return NORMAL
    urgent_low = rule["urgent_low"]
    if urgent_low is not None:
        if rule.get("urgent_low_strict"):
            if value < urgent_low:
                return URGENT
        elif value <= urgent_low:
            return URGENT
    if rule["urgent_high"] is not None and value >= rule["urgent_high"]:
        return URGENT
    return WARNING


def on_ventilator(patient):
    """True only when ventilated_apache is recorded as 1."""
    value = patient.get("ventilated_apache")
    return not _missing(value) and float(value) == 1


def gcs_total(patient):
    """Sum eyes + verbal + motor, or None if any part is missing."""
    parts = [patient.get(col) for col in GCS_COLUMNS]
    if any(_missing(p) for p in parts):
        return None
    return int(sum(float(p) for p in parts))


def classify_gcs(total):
    """GCS 15 normal, 13-14 warning, 12 or less urgent."""
    if total >= 15:
        return NORMAL
    if total >= 13:
        return WARNING
    return URGENT


def _interpretation(level, value, normal_range):
    """Plain-language text for the Interpretation column."""
    low, high = normal_range
    side = "high" if value > high else "low"
    return {
        NORMAL: "Normal",
        WARNING: f"Warning - {side}",
        URGENT: f"URGENT - {side}",
    }[level]


def assess(patient):
    """Check every vital in the patient dict.

    Returns a list of findings; each is a dict with the label, value, normal
    range, level, interpretation text, and body-system group.
    """
    findings = []
    ventilated = on_ventilator(patient)
    for vital, cols in COLUMNS.items():
        rule = VITALS[vital]
        entries = [(col, which, patient.get(col)) for col, which in cols]
        if (
            len(entries) == 2
            and not any(_missing(value) for _, _, value in entries)
            and float(entries[0][2]) == float(entries[1][2])
        ):
            entries = [(entries[0][0], None, entries[0][2])]
        for col, which, value in entries:
            label = f"{rule['name']} ({which})" if which and len(cols) > 1 else rule["name"]
            if _missing(value):
                findings.append({
                    "label": label, "value": None, "unit": rule["unit"],
                    "range_text": rule["range_text"], "level": None,
                    "interpretation": "Not recorded", "group": rule["group"],
                    "short": rule["name"], "vital": vital,
                })
                continue
            value = float(value)
            level = classify_vital(vital, value)
            interpretation = _interpretation(level, value, rule["normal"])
            if vital == "resprate" and ventilated:
                interpretation = f"{interpretation}. {VENTILATOR_NOTE}"
            findings.append({
                "label": label, "value": value, "unit": rule["unit"],
                "range_text": rule["range_text"], "level": level,
                "interpretation": interpretation,
                "group": rule["group"], "short": rule["name"], "vital": vital,
            })

    total = gcs_total(patient)
    if total is None:
        findings.append({
            "label": "GCS total", "value": None, "unit": "", "range_text": "15",
            "level": None, "interpretation": "Not recorded (needs eyes, verbal and motor)",
            "group": NEUROLOGICAL, "short": "GCS",
        })
    else:
        level = classify_gcs(total)
        text = {NORMAL: "Normal", WARNING: "Warning - reduced", URGENT: "URGENT - reduced"}[level]
        findings.append({
            "label": "GCS total", "value": float(total), "unit": "", "range_text": "15",
            "level": level, "interpretation": text, "group": NEUROLOGICAL, "short": "GCS",
        })
    return findings


def vital_signs_table(patient):
    """Table with Finding, Normal Range, Interpretation (one row per value)."""
    rows = []
    for f in assess(patient):
        if f["value"] is None:
            finding = f"{f['label']}: not recorded"
        else:
            unit = f" {f['unit']}" if f["unit"] else ""
            finding = f"{f['label']}: {_fmt(f['value'])}{unit}"
        rows.append({
            "Finding": finding,
            "Normal Range": f["range_text"],
            "Interpretation": f["interpretation"],
        })
    return pd.DataFrame(rows, columns=["Finding", "Normal Range", "Interpretation"])


def abnormal_flags(patient):
    """Dict of group -> list of flag strings. Only groups with flags appear.

    Example flag: "SpO2 88%: respiratory concern (URGENT)".
    """
    flags = {}
    ventilated = on_ventilator(patient)
    for f in assess(patient):
        if f["level"] in (None, NORMAL):
            continue
        unit = f["unit"] if f["unit"] == "%" else (f" {f['unit']}" if f["unit"] else "")
        severity = {WARNING: "warning", URGENT: "URGENT"}[f["level"]]
        text = f"{f['label']} {_fmt(f['value'])}{unit}: {CONCERN[f['group']]} ({severity})"
        if f["short"] == VITALS["resprate"]["name"] and ventilated:
            text = f"{text}. {VENTILATOR_NOTE}"
        flags.setdefault(f["group"], []).append(text)
    return {g: flags[g] for g in GROUP_ORDER if g in flags}


PRIORITY_DISCLAIMER = (
    "SUGGESTIONS ONLY - the nurse decides, using clinical judgment, "
    "physician orders, and facility protocol."
)

PRIORITIES = {
    RESPIRATORY: [
        "Monitor SpO2 continuously and count respiratory rate",
        "Position in semi-Fowler's or high-Fowler's to ease breathing",
        "Assess breath sounds and work of breathing",
        "Give oxygen as ordered",
    ],
    CARDIOVASCULAR: [
        "Recheck heart rate and blood pressure frequently; consider cardiac monitoring",
    ],
    NEUROLOGICAL: [
        "Repeat GCS and pupil checks frequently",
        "Protect the airway; elevate head of bed 30 degrees if not contraindicated",
        "Fall and seizure precautions",
        "Check blood glucose as ordered",
    ],
    TEMPERATURE: [
        "Recheck temperature and look for signs of infection or sepsis",
    ],
}

FEVER_PRIORITY = "Fever: cooling measures and antipyretics as ordered; cultures as ordered"
LOW_TEMP_PRIORITY = "Low temperature: warming measures (blankets, warm fluids as ordered)"

HIGH_BP_PRIORITIES = [
    "High BP: recheck BP at rest with the correct cuff size",
    "High BP: assess for headache, chest pain, visual changes or confusion",
    "High BP: report to the physician; give antihypertensives only as ordered",
]
LOW_BP_PRIORITIES = [
    "Low BP: assess perfusion (skin colour and warmth, capillary refill, urine output, level of consciousness)",
    "Low BP: check IV access",
    "Low BP: give IV fluids only as ordered",
    "Low BP: position flat (legs raised if tolerated and not contraindicated)",
]
MIXED_BP_PRIORITY = (
    "Both high and low BP readings recorded: recheck BP and ask the physician "
    "before giving any BP-related treatment"
)
FAST_HR_PRIORITIES = [
    "Fast heart rate: assess for chest pain, palpitations, dizziness and shortness of breath",
    "Fast heart rate: look for common causes such as pain, fever, low blood volume or anxiety",
    "Fast heart rate: cardiac monitoring / 12-lead ECG as ordered",
]
SLOW_HR_PRIORITIES = [
    "Slow heart rate: assess for dizziness, fainting, low BP and reduced consciousness",
    "Slow heart rate: review heart-slowing medications (e.g. beta-blockers, digoxin) with the physician",
    "Slow heart rate: cardiac monitoring / 12-lead ECG as ordered; give medications only as ordered",
]


def _directions(findings, vitals):
    """Return (any_high, any_low) for the abnormal findings of the given vitals."""
    values = [(f["vital"], f["value"]) for f in findings if f.get("vital") in vitals]
    high = any(v > VITALS[name]["normal"][1] for name, v in values)
    low = any(v < VITALS[name]["normal"][0] for name, v in values)
    return high, low


def cardiovascular_priorities(findings):
    """Direction-specific lines for the cardiovascular group (BP and heart rate)."""
    items = []
    high_bp, low_bp = _directions(findings, ("sysbp", "diasbp"))
    if high_bp and low_bp:
        items.append(MIXED_BP_PRIORITY)
    elif high_bp:
        items.extend(HIGH_BP_PRIORITIES)
    elif low_bp:
        items.extend(LOW_BP_PRIORITIES)
    fast_hr, slow_hr = _directions(findings, ("heartrate",))
    if fast_hr:
        items.extend(FAST_HR_PRIORITIES)
    if slow_hr:
        items.extend(SLOW_HR_PRIORITIES)
    return items


def nursing_priorities(patient):
    """Dict of group -> suggested priorities, only for groups with flags.

    Escalation depends on the worst level in the group: URGENT asks for
    immediate notification, anything else asks for a report and recheck.
    """
    findings = [f for f in assess(patient) if f["level"] not in (None, NORMAL)]
    result = {}
    for group in GROUP_ORDER:
        levels = [f["level"] for f in findings if f["group"] == group]
        if not levels:
            continue
        if URGENT in levels:
            notify = "Notify the physician / rapid response team immediately per protocol"
        else:
            notify = "Report findings to the physician and recheck within the hour"
        items = list(PRIORITIES[group])
        if group == TEMPERATURE:
            low, high = VITALS["temp"]["normal"]
            temps = [f["value"] for f in findings if f["group"] == TEMPERATURE]
            if any(t > high for t in temps):
                items.append(FEVER_PRIORITY)
            if any(t < low for t in temps):
                items.append(LOW_TEMP_PRIORITY)
        if group == CARDIOVASCULAR:
            items.extend(cardiovascular_priorities(findings))
        result[group] = items + [notify]
    return result


def _print_patient(title, patient):
    print("=" * 78)
    print(title)
    print("=" * 78)
    print("(1) VITAL SIGNS")
    print(vital_signs_table(patient).to_string(index=False))

    print()
    print("(2) FLAGS")
    flags = abnormal_flags(patient)
    if not flags:
        print("  No abnormal findings.")
    for group, items in flags.items():
        print(f"  {group}:")
        for item in items:
            print(f"    - {item}")

    print()
    print("(3) SUGGESTED NURSING PRIORITIES")
    priorities = nursing_priorities(patient)
    if not priorities:
        print("  None - continue routine monitoring.")
    else:
        print(f"  {PRIORITY_DISCLAIMER}")
    for group, items in priorities.items():
        print(f"  {group}:")
        for item in items:
            print(f"    - {item}")
    print()


if __name__ == "__main__":
    normal_patient = {
        "d1_temp_min": 36.6, "d1_temp_max": 37.2,
        "d1_heartrate_min": 68, "d1_heartrate_max": 88,
        "d1_resprate_min": 14, "d1_resprate_max": 18,
        "d1_spo2_min": 97,
        "d1_sysbp_min": 112, "d1_sysbp_max": 132,
        "d1_diasbp_min": 68, "d1_diasbp_max": 84,
        "gcs_eyes_apache": 4, "gcs_verbal_apache": 5, "gcs_motor_apache": 6,
    }
    abnormal_patient = {
        "d1_temp_min": 37.0, "d1_temp_max": 39.4,
        "d1_heartrate_min": 95, "d1_heartrate_max": 134,
        "d1_resprate_min": 18, "d1_resprate_max": 28,
        "d1_spo2_min": 88,
        "d1_sysbp_min": 86, "d1_sysbp_max": 118,
        "d1_diasbp_min": 48, "d1_diasbp_max": 76,
        "gcs_eyes_apache": 3, "gcs_verbal_apache": 4, "gcs_motor_apache": 6,
    }
    _print_patient("TEST 1: NORMAL PATIENT", normal_patient)
    _print_patient("TEST 2: ABNORMAL PATIENT", abnormal_patient)

    ventilated_patient = dict(abnormal_patient, ventilated_apache=1)
    print("=" * 78)
    print("TEST 3: ABNORMAL PATIENT ON A VENTILATOR (table + flags)")
    print("=" * 78)
    with pd.option_context("display.max_colwidth", None, "display.width", 250):
        print(vital_signs_table(ventilated_patient).to_string(index=False))
    print()
    print("Flags:")
    for group, items in abnormal_flags(ventilated_patient).items():
        print(f"  {group}:")
        for item in items:
            print(f"    - {item}")
    print()

    cold = dict(normal_patient, d1_temp_min=34.8)
    print("Temperature priorities for a cold patient (lowest temp 34.8 C):")
    for item in nursing_priorities(cold)[TEMPERATURE]:
        print(f"    - {item}")
    print()

    print("=" * 78)
    print("BOUNDARY CHECKS (value -> level)")
    print("=" * 78)
    cases = [
        ("temp", 36.1, NORMAL), ("temp", 38.0, NORMAL), ("temp", 38.05, WARNING),
        ("temp", 39.0, WARNING), ("temp", 39.1, URGENT), ("temp", 36.0, WARNING),
        ("temp", 35.1, WARNING), ("temp", 35.0, URGENT),
        ("heartrate", 100, NORMAL), ("heartrate", 101, WARNING), ("heartrate", 130, WARNING),
        ("heartrate", 131, URGENT), ("heartrate", 59, WARNING), ("heartrate", 41, WARNING),
        ("heartrate", 40, URGENT),
        ("resprate", 20, NORMAL), ("resprate", 21, WARNING), ("resprate", 24, WARNING),
        ("resprate", 25, URGENT), ("resprate", 11, WARNING), ("resprate", 9, WARNING),
        ("resprate", 8, URGENT),
        ("spo2", 95, NORMAL), ("spo2", 94, WARNING), ("spo2", 92, WARNING), ("spo2", 91, URGENT),
        ("sysbp", 139, NORMAL), ("sysbp", 140, WARNING), ("sysbp", 179, WARNING),
        ("sysbp", 180, URGENT), ("sysbp", 100, NORMAL), ("sysbp", 99, WARNING),
        ("sysbp", 91, WARNING), ("sysbp", 90, URGENT),
        ("diasbp", 89, NORMAL), ("diasbp", 90, WARNING), ("diasbp", 119, WARNING),
        ("diasbp", 120, URGENT), ("diasbp", 59, WARNING), ("diasbp", 40, WARNING),
        ("diasbp", 39.5, URGENT), ("diasbp", 39, URGENT),
    ]
    failures = 0
    for vital, value, expected in cases:
        got = classify_vital(vital, value)
        ok = got == expected
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {vital:<10} {value:>6} -> {got:<8} (expected {expected})")
    for total, expected in [(15, NORMAL), (14, WARNING), (13, WARNING), (12, URGENT), (3, URGENT)]:
        got = classify_gcs(total)
        ok = got == expected
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {'gcs':<10} {total:>6} -> {got:<8} (expected {expected})")

    print()
    print("=" * 78)
    print("SINGLE-READING CHECKS (lowest == highest -> one row, one flag)")
    print("=" * 78)
    single = dict(normal_patient, d1_sysbp_min=140, d1_sysbp_max=140)
    table = vital_signs_table(single)
    sys_rows = [r for r in table["Finding"] if r.startswith("Systolic BP")]
    sys_flags = abnormal_flags(single).get(CARDIOVASCULAR, [])
    two = dict(normal_patient, d1_sysbp_min=120, d1_sysbp_max=140)
    two_rows = [r for r in vital_signs_table(two)["Finding"] if r.startswith("Systolic BP")]
    single_cases = [
        ("equal readings give one table row", sys_rows == ["Systolic BP: 140 mmHg"], sys_rows),
        ("equal readings give one flag", len(sys_flags) == 1, sys_flags),
        ("different readings still give two rows", len(two_rows) == 2, two_rows),
    ]
    for name, ok, got in single_cases:
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {got}")

    print()
    print("=" * 78)
    print("CARDIOVASCULAR DIRECTION CHECKS")
    print("=" * 78)

    def cardio(**changes):
        return nursing_priorities(dict(normal_patient, **changes)).get(CARDIOVASCULAR, [])

    def mentions(items, word):
        return any(word.lower() in item.lower() for item in items)

    high_bp = cardio(d1_sysbp_min=170, d1_sysbp_max=170)
    low_bp = cardio(d1_sysbp_min=85, d1_sysbp_max=85)
    mixed_bp = cardio(d1_sysbp_min=85, d1_sysbp_max=170)
    fast_hr = cardio(d1_heartrate_min=120, d1_heartrate_max=120)
    slow_hr = cardio(d1_heartrate_min=50, d1_heartrate_max=50)
    direction_cases = [
        ("high BP gets antihypertensive advice", mentions(high_bp, "antihypertensive")),
        ("high BP NEVER gets fluids", not mentions(high_bp, "fluid")),
        ("low BP gets fluids-as-ordered", mentions(low_bp, "IV fluids only as ordered")),
        ("low BP gets 'position flat'", mentions(low_bp, "position flat")),
        ("low BP gets no antihypertensives", not mentions(low_bp, "antihypertensive")),
        ("mixed high+low BP gets NO fluids", not mentions(mixed_bp, "fluid")),
        ("mixed high+low BP gets NO antihypertensives", not mentions(mixed_bp, "antihypertensive")),
        ("mixed high+low BP asks the physician", mentions(mixed_bp, "ask the physician")),
        ("fast HR gets fast-HR advice only", mentions(fast_hr, "Fast heart rate") and not mentions(fast_hr, "Slow heart rate")),
        ("fast HR alone gets no BP advice", not mentions(fast_hr, "BP:")),
        ("slow HR gets slow-HR advice only", mentions(slow_hr, "Slow heart rate") and not mentions(slow_hr, "Fast heart rate")),
    ]
    for name, ok in direction_cases:
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")

    print("\n  High BP patient (systolic 170) gets:")
    for item in high_bp:
        print(f"    - {item}")
    print("  Low BP patient (systolic 85) gets:")
    for item in low_bp:
        print(f"    - {item}")
    print(f"\n{failures} failure(s)")
