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
    # Blood pressure: the LOW side uses "normal"[0] and "urgent_low" (unchanged).
    # The HIGH side uses the American Heart Association categories below, so
    # "normal"[1] is just the top of the AHA Normal category.
    "sysbp": {
        "name": "Systolic BP", "unit": "mmHg", "group": CARDIOVASCULAR,
        "normal": (100, 119), "urgent_low": 90, "urgent_high": None,
        "range_text": "100-119 mmHg",
    },
    "diasbp": {
        "name": "Diastolic BP", "unit": "mmHg", "group": CARDIOVASCULAR,
        "normal": (60, 79), "urgent_low": 40, "urgent_low_strict": True,
        "urgent_high": None, "range_text": "60-79 mmHg",
    },
}

BP_VITALS = ("sysbp", "diasbp")

# American Heart Association blood pressure categories, lowest to highest.
# (name, level). Elevated stays NORMAL level: it is shown as a note, not a flag.
BP_CATEGORIES = [
    ("Normal", NORMAL),
    ("Elevated", NORMAL),
    ("High BP Stage 1", WARNING),
    ("High BP Stage 2", WARNING),
    ("Hypertensive crisis", URGENT),
]
NORMAL_BP, ELEVATED_BP, STAGE_1, STAGE_2, CRISIS = range(len(BP_CATEGORIES))
CRISIS_ADVICE = "consult the physician immediately"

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


def bp_reading_category(vital, value):
    """AHA category number (NORMAL_BP ... CRISIS) for ONE systolic or diastolic value.

    Systolic:  <120 Normal, 120-129 Elevated, 130-139 Stage 1, 140-180 Stage 2, >180 crisis
    Diastolic: <80 Normal,  80-89 Stage 1,  90-120 Stage 2,  >120 crisis
    (Elevated only exists for systolic: AHA Elevated needs diastolic < 80.)
    """
    if vital == "sysbp":
        if value > 180:
            return CRISIS
        if value >= 140:
            return STAGE_2
        if value >= 130:
            return STAGE_1
        if value >= 120:
            return ELEVATED_BP
        return NORMAL_BP
    if value > 120:
        return CRISIS
    if value >= 90:
        return STAGE_2
    if value >= 80:
        return STAGE_1
    return NORMAL_BP


def bp_label(category):
    """'High BP Stage 1 (warning)', 'Elevated (note)', 'Hypertensive crisis (URGENT)'."""
    name, level = BP_CATEGORIES[category]
    if category == NORMAL_BP:
        return name
    if category == ELEVATED_BP:
        return f"{name} (note)"
    return f"{name} ({'URGENT' if level == URGENT else 'warning'})"


def classify_vital(vital, value):
    """Return normal / warning / urgent for one vital-sign value."""
    rule = VITALS[vital]
    low, high = rule["normal"]
    if vital in BP_VITALS and value >= low:
        # High side of BP: AHA category decides the level.
        return BP_CATEGORIES[bp_reading_category(vital, value)][1]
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
            bp_category = None
            if vital in BP_VITALS and value >= rule["normal"][0]:
                bp_category = bp_reading_category(vital, value)
                interpretation = bp_label(bp_category)
            if vital == "resprate" and ventilated:
                interpretation = f"{interpretation}. {VENTILATOR_NOTE}"
            findings.append({
                "label": label, "value": value, "unit": rule["unit"],
                "range_text": rule["range_text"], "level": level,
                "interpretation": interpretation,
                "group": rule["group"], "short": rule["name"], "vital": vital,
                "bp_category": bp_category,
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


def _highest(patient, vital):
    """Highest recorded value of a vital (from its lowest/highest columns), or None."""
    values = [float(patient.get(col)) for col, _ in COLUMNS[vital]
              if not _missing(patient.get(col))]
    return max(values) if values else None


def bp_overall(patient):
    """The patient's AHA blood pressure category from the highest readings.

    Systolic and diastolic are categorised separately; when they differ,
    the HIGHER category is used. Returns None if no BP was recorded.
    """
    systolic, diastolic = _highest(patient, "sysbp"), _highest(patient, "diasbp")
    if systolic is None and diastolic is None:
        return None
    sys_cat = bp_reading_category("sysbp", systolic) if systolic is not None else NORMAL_BP
    dia_cat = bp_reading_category("diasbp", diastolic) if diastolic is not None else NORMAL_BP
    category = max(sys_cat, dia_cat)
    reading = (f"{_fmt(systolic) if systolic is not None else '?'}/"
               f"{_fmt(diastolic) if diastolic is not None else '?'} mmHg")
    return {
        "category": category,
        "name": BP_CATEGORIES[category][0],
        "level": BP_CATEGORIES[category][1],
        "label": bp_label(category),
        "reading": reading,
        "sys_category": sys_cat if systolic is not None else None,
        "dia_category": dia_cat if diastolic is not None else None,
    }


def bp_notes(patient):
    """Notes that are NOT flags. Today: AHA 'Elevated' blood pressure."""
    bp = bp_overall(patient)
    if bp is None or bp["category"] != ELEVATED_BP:
        return []
    return [f"Blood pressure {bp['reading']}: Elevated (note, not a flag). "
            "Recheck BP and keep monitoring."]


def vital_signs_table(patient):
    """Table with Finding, Normal Range, Interpretation (one row per value).

    After the BP readings, one extra row shows the overall AHA BP category.
    """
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
    bp = bp_overall(patient)
    if bp is not None:
        text = bp["label"]
        if bp["sys_category"] is not None and bp["dia_category"] is not None \
                and bp["sys_category"] != bp["dia_category"]:
            text += (f" - systolic is {BP_CATEGORIES[bp['sys_category']][0]}, diastolic is "
                     f"{BP_CATEGORIES[bp['dia_category']][0]}; the higher category is used")
        low_bp = any(f.get("vital") in BP_VITALS and f["level"] not in (None, NORMAL)
                     and f.get("bp_category") is None for f in assess(patient))
        if bp["category"] == NORMAL_BP and low_bp:
            text = "Not high (AHA Normal); low BP is checked in the rows above"
        bp_row = {
            "Finding": f"BP category (AHA, highest readings): {bp['reading']}",
            "Normal Range": "<120 / <80 mmHg",
            "Interpretation": text,
        }
        last_bp = max(i for i, r in enumerate(rows) if r["Finding"].startswith("Diastolic BP"))
        rows.insert(last_bp + 1, bp_row)
    return pd.DataFrame(rows, columns=["Finding", "Normal Range", "Interpretation"])


def abnormal_flags(patient):
    """Dict of group -> list of flag strings. Only groups with flags appear.

    Example flag: "SpO2 88%: respiratory concern (URGENT)".

    High blood pressure gives ONE flag for the overall AHA category (the higher of
    systolic and diastolic), e.g. "Blood pressure 140/80 mmHg: High BP Stage 2,
    cardiovascular concern (warning)". Low BP readings keep their own flags.
    """
    flags = {}
    ventilated = on_ventilator(patient)
    for f in assess(patient):
        if f["level"] in (None, NORMAL):
            continue
        if f.get("bp_category") is not None:
            continue  # high BP reading: covered by the single AHA flag below
        unit = f["unit"] if f["unit"] == "%" else (f" {f['unit']}" if f["unit"] else "")
        severity = {WARNING: "warning", URGENT: "URGENT"}[f["level"]]
        text = f"{f['label']} {_fmt(f['value'])}{unit}: {CONCERN[f['group']]} ({severity})"
        if f["short"] == VITALS["resprate"]["name"] and ventilated:
            text = f"{text}. {VENTILATOR_NOTE}"
        flags.setdefault(f["group"], []).append(text)
    bp = bp_overall(patient)
    if bp is not None and bp["level"] != NORMAL:
        severity = "URGENT" if bp["level"] == URGENT else "warning"
        text = (f"Blood pressure {bp['reading']}: {bp['name']}, "
                f"{CONCERN[CARDIOVASCULAR]} ({severity})")
        if bp["category"] == CRISIS:
            text = f"{text} - {CRISIS_ADVICE}"
        flags.setdefault(CARDIOVASCULAR, []).append(text)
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


WATCH_FOR_DISCLAIMER = (
    "Possible complications linked to the abnormal findings, from simple clinical "
    "rules - not predicted by the AI model. The nurse and physician decide."
)

RESPIRATORY_FAILURE = "Respiratory failure (not enough oxygen / breathing getting worse)"
SHOCK = "Shock (poor blood flow to the organs)"
HIGH_BP_RISK = "Stroke or heart strain (from high blood pressure)"
HYPERTENSIVE_EMERGENCY = "Stroke or hypertensive emergency (blood pressure in crisis range)"
HEART_RHYTHM = "Dangerous heart rhythm, which can lead to cardiac arrest"
BRAIN = "Worsening brain function (for example stroke or brain injury)"
SEPSIS = "Sepsis (infection spreading through the body)"
LOW_TEMP_RISK = "Sepsis or hypothermia (body temperature too low)"
HEART_ATTACK = "Heart attack (chest pain needs urgent checking)"
STROKE_RISK = "Stroke (signs on one side or slurred speech - act fast)"

# How to help PREVENT each complication (nursing actions; medicines and
# treatments only as ordered). Shown under "Watch for and prevent".
PREVENTION = {
    RESPIRATORY_FAILURE: [
        "Monitor SpO2 and breathing continuously",
        "Give oxygen and position upright (semi-/high-Fowler's) as ordered",
        "Encourage deep breathing and coughing; suction if needed",
        "Escalate early if SpO2 keeps falling or breathing gets harder",
    ],
    SHOCK: [
        "Check BP, pulse, urine output and level of consciousness often",
        "Keep IV access ready; give fluids only as ordered",
        "Escalate early if BP keeps dropping or the skin turns cool and clammy",
    ],
    HIGH_BP_RISK: [
        "Recheck BP at rest; give antihypertensives only as ordered",
        "Watch for headache, vision changes, one-sided weakness or confusion",
        "Reduce pain, anxiety and straining",
    ],
    HYPERTENSIVE_EMERGENCY: [
        "Notify the physician immediately",
        "Recheck BP frequently and check for stroke signs (FAST)",
        "Give BP medicines only as ordered; do not lower BP too fast on your own",
    ],
    HEART_RHYTHM: [
        "Cardiac monitoring / ECG as ordered",
        "Treat causes such as pain, fever or low fluids as ordered",
        "Know where the emergency cart is; escalate if the rhythm or pulse changes",
    ],
    BRAIN: [
        "Repeat GCS and pupil checks frequently",
        "Protect the airway; head of bed at 30 degrees if not contraindicated",
        "Fall and seizure precautions; check blood glucose as ordered",
    ],
    SEPSIS: [
        "Watch temperature, HR, RR and BP closely for early sepsis signs",
        "Get cultures and give antibiotics promptly as ordered",
        "Hand hygiene and infection control; fluids only as ordered",
    ],
    LOW_TEMP_RISK: [
        "Warm the patient (blankets, warm fluids as ordered)",
        "Recheck temperature and look for signs of infection",
    ],
    HEART_ATTACK: [
        "12-lead ECG and oxygen as ordered; keep the patient at rest",
        "Notify the physician immediately",
    ],
    STROKE_RISK: [
        "Check FAST (face, arm, speech) and note the time symptoms started",
        "Nothing by mouth until a swallow check; activate the stroke protocol",
    ],
}


def prevention_for(complication):
    """Nursing actions that help prevent one complication (empty list if unknown)."""
    return list(PREVENTION.get(complication, []))


def complications_to_watch(patient):
    """List of possible complications to watch for and prevent, based on the flags.

    These are rule-based reminders tied to each abnormal finding. The ML model
    only predicts the overall deterioration risk; it does not predict these.
    """
    findings = [f for f in assess(patient) if f["level"] not in (None, NORMAL)]
    groups = {f["group"] for f in findings}
    items = []
    if RESPIRATORY in groups:
        items.append(RESPIRATORY_FAILURE)
    high_bp, low_bp = _directions(findings, ("sysbp", "diasbp"))
    if low_bp:
        items.append(SHOCK)
    bp = bp_overall(patient)
    if bp is not None and bp["level"] != NORMAL:
        items.append(HYPERTENSIVE_EMERGENCY if bp["category"] == CRISIS else HIGH_BP_RISK)
    fast_hr, slow_hr = _directions(findings, ("heartrate",))
    if fast_hr or slow_hr:
        items.append(HEART_RHYTHM)
    if NEUROLOGICAL in groups:
        items.append(BRAIN)
    low_t, high_t = VITALS["temp"]["normal"]
    temps = [f["value"] for f in findings if f["group"] == TEMPERATURE]
    if any(t > high_t for t in temps):
        items.append(SEPSIS)
    if any(t < low_t for t in temps):
        items.append(LOW_TEMP_RISK)
    return list(dict.fromkeys(items))


# ======================================================================
# Bedside nursing assessment that is NOT in the dataset (so NOT used by the AI):
# what the patient says, symptoms, pain, skin, capillary refill, family history.
# These only add rule-based flags, nursing diagnoses and reminders.
# ======================================================================
COMFORT = "Comfort / pain"
NURSING_GROUP_ORDER = GROUP_ORDER + [COMFORT]

FEELS_OPTIONS = ["Not asked", "Says they feel fine", "Says they feel unwell"]
FEELS_FINE = "Says they feel fine"
SYMPTOM_OPTIONS = [
    "Chest pain", "Shortness of breath", "Dizziness or fainting", "Headache",
    "Confusion", "Weakness or numbness on one side", "Slurred speech",
    "Nausea or vomiting", "Chills",
]
SKIN_OPTIONS = ["Not assessed", "Normal (warm, dry, pink)", "Pale",
                "Cool and clammy", "Bluish (cyanosis)", "Hot and flushed"]
CAP_REFILL_OPTIONS = ["Not assessed", "2 seconds or less", "More than 2 seconds"]
FAMILY_HISTORY_OPTIONS = ["Hypertension", "Heart disease", "Stroke", "Diabetes", "Cancer"]

DIAGNOSIS_DISCLAIMER = (
    "SUGGESTED nursing diagnoses (NANDA-I style labels) matched to the findings by "
    "simple rules. Confirm them with the full assessment before writing the NCP."
)
FAMILY_HISTORY_NOTE = (
    "Family history raises LONG-TERM risk. It is recorded for the nursing care plan "
    "but is not used by the AI, which predicts deterioration during this stay."
)

# (symptom) -> (group, level, flag text)
SYMPTOM_RULES = {
    "Chest pain": (CARDIOVASCULAR, URGENT, "Patient reports chest pain: cardiovascular concern (URGENT)"),
    "Shortness of breath": (RESPIRATORY, WARNING, "Patient reports shortness of breath: respiratory concern (warning)"),
    "Dizziness or fainting": (CARDIOVASCULAR, WARNING, "Patient reports dizziness or fainting: cardiovascular concern (warning)"),
    "Headache": (NEUROLOGICAL, WARNING, "Patient reports headache: neurological concern (warning)"),
    "Confusion": (NEUROLOGICAL, WARNING, "Patient is confused: neurological concern (warning)"),
    "Weakness or numbness on one side": (NEUROLOGICAL, URGENT, "Weakness or numbness on one side: possible stroke (URGENT)"),
    "Slurred speech": (NEUROLOGICAL, URGENT, "Slurred speech: possible stroke (URGENT)"),
    "Chills": (TEMPERATURE, WARNING, "Patient reports chills: possible infection (warning)"),
}
STROKE_SIGNS = {"Weakness or numbness on one side", "Slurred speech"}

NURSING_PRIORITIES = {
    "stroke": "Possible stroke: check FAST (face, arm, speech, time), note the time symptoms started, activate the stroke protocol",
    "chest_pain": "Chest pain: assess pain (onset, location, radiation), 12-lead ECG and oxygen as ordered, notify the physician immediately",
    "cyanosis": "Cyanosis: check airway and SpO2 now, give oxygen as ordered, call for help",
    "perfusion": "Poor perfusion (pale / cool and clammy skin or slow capillary refill): recheck BP and pulse, assess urine output and level of consciousness",
    "pain": "Pain: reassess pain score, give analgesics as ordered, use comfort measures (positioning, rest), reassess after 30-60 minutes",
    "nausea": "Nausea or vomiting: position on side if drowsy (aspiration risk), antiemetics as ordered, monitor intake and output",
}


def _pain_level(score):
    if score is None:
        return None
    if score >= 7:
        return URGENT
    if score >= 4:
        return WARNING
    return NORMAL


def nursing_findings(nursing):
    """Rule-based flags from the extra nursing assessment.

    Returns (flags dict group -> list of (level, text)), set of keys for priorities.
    """
    nursing = nursing or {}
    flags, keys = {}, set()

    def add(group, level, text, key=None):
        flags.setdefault(group, []).append((level, text))
        if key:
            keys.add(key)

    symptoms = set(nursing.get("symptoms") or [])
    for symptom in SYMPTOM_OPTIONS:
        if symptom in symptoms and symptom in SYMPTOM_RULES:
            group, level, text = SYMPTOM_RULES[symptom]
            key = "stroke" if symptom in STROKE_SIGNS else ("chest_pain" if symptom == "Chest pain" else None)
            add(group, level, text, key)
    if "Nausea or vomiting" in symptoms:
        keys.add("nausea")

    skin = nursing.get("skin")
    if skin == "Bluish (cyanosis)":
        add(RESPIRATORY, URGENT, "Bluish skin (cyanosis): respiratory concern (URGENT)", "cyanosis")
    elif skin in ("Pale", "Cool and clammy"):
        add(CARDIOVASCULAR, WARNING, f"Skin {skin.lower()}: possible poor perfusion (warning)", "perfusion")
    elif skin == "Hot and flushed":
        add(TEMPERATURE, WARNING, "Skin hot and flushed: possible fever or infection (warning)")
    if nursing.get("cap_refill") == "More than 2 seconds":
        add(CARDIOVASCULAR, WARNING, "Capillary refill more than 2 seconds: poor perfusion (warning)", "perfusion")

    pain = nursing.get("pain")
    level = _pain_level(pain)
    if level in (WARNING, URGENT):
        word = "severe" if level == URGENT else "moderate"
        add(COMFORT, level, f"Pain score {pain:g}/10: {word} pain ({'URGENT' if level == URGENT else 'warning'})", "pain")
    return flags, keys


def nursing_diagnoses(patient, nursing=None):
    """Suggested nursing diagnosis labels (NANDA-I style), each with its 'related to' cues."""
    findings = [f for f in assess(patient) if f["level"] not in (None, NORMAL)]
    nursing = nursing or {}
    symptoms = set(nursing.get("symptoms") or [])
    skin = nursing.get("skin")
    out = []

    def add(label, cues):
        out.append({"label": label, "cues": cues})

    spo2_low = [f for f in findings if f.get("vital") == "spo2"]
    if spo2_low or skin == "Bluish (cyanosis)":
        cues = [f"SpO2 {_fmt(f['value'])}%" for f in spo2_low]
        if skin == "Bluish (cyanosis)":
            cues.append("cyanosis")
        add("Impaired Gas Exchange", cues)
    rr = [f for f in findings if f.get("vital") == "resprate"]
    if rr or "Shortness of breath" in symptoms:
        cues = [f"RR {_fmt(f['value'])}/min" for f in rr]
        if "Shortness of breath" in symptoms:
            cues.append("reports shortness of breath")
        add("Ineffective Breathing Pattern", cues)

    hr = [f for f in findings if f.get("vital") == "heartrate"]
    _, low_bp = _directions(findings, ("sysbp", "diasbp"))
    if hr or low_bp:
        cues = [f"HR {_fmt(f['value'])}/min" for f in hr]
        cues += [f"{f['short']} {_fmt(f['value'])} mmHg" for f in findings
                 if f.get("vital") in ("sysbp", "diasbp") and f.get("bp_category") is None]
        add("Decreased Cardiac Output", cues)
    perfusion = []
    if skin in ("Pale", "Cool and clammy"):
        perfusion.append(f"skin {skin.lower()}")
    if nursing.get("cap_refill") == "More than 2 seconds":
        perfusion.append("capillary refill > 2 s")
    if perfusion:
        add("Ineffective Peripheral Tissue Perfusion", perfusion)
    if low_bp or perfusion:
        add("Risk for Shock", ["low blood pressure" if low_bp else "signs of poor perfusion"])

    bp = bp_overall(patient)
    gcs = [f for f in findings if f["short"] == "GCS"]
    stroke = sorted(symptoms & STROKE_SIGNS)
    cerebral = []
    if bp is not None and bp["level"] != NORMAL:
        cerebral.append(f"BP {bp['reading']} ({bp['name']})")
    cerebral += [f"GCS {_fmt(f['value'])}/15" for f in gcs]
    cerebral += [s.lower() for s in stroke]
    if cerebral:
        add("Risk for Ineffective Cerebral Tissue Perfusion", cerebral)
    if gcs or "Confusion" in symptoms:
        add("Acute Confusion", ([f"GCS {_fmt(f['value'])}/15" for f in gcs]
                                + (["patient is confused"] if "Confusion" in symptoms else [])))

    low_t, high_t = VITALS["temp"]["normal"]
    temps = [f["value"] for f in findings if f["group"] == TEMPERATURE]
    if any(t > high_t for t in temps):
        add("Hyperthermia", [f"temperature {_fmt(max(temps))} C"])
    if any(t < low_t for t in temps):
        add("Hypothermia", [f"temperature {_fmt(min(temps))} C"])

    pain = nursing.get("pain")
    if _pain_level(pain) in (WARNING, URGENT) or "Chest pain" in symptoms:
        cues = [f"pain score {pain:g}/10"] if _pain_level(pain) in (WARNING, URGENT) else []
        if "Chest pain" in symptoms:
            cues.append("chest pain")
        add("Acute Pain", cues)
    if "Nausea or vomiting" in symptoms:
        add("Nausea", ["reports nausea or vomiting"])
    return out


def full_assessment(patient, nursing=None, band=None):
    """Vital-sign rules + extra nursing assessment, combined for the screen.

    Returns flags (group -> list of text), priorities, watch-for list, nursing
    diagnoses, notes, and a 'feels fine but findings disagree' alert (or None).
    """
    nursing = nursing or {}
    flags = {g: list(v) for g, v in abnormal_flags(patient).items()}
    priorities = {g: list(v) for g, v in nursing_priorities(patient).items()}
    watch = complications_to_watch(patient)
    extra, keys = nursing_findings(nursing)

    for group, items in extra.items():
        flags.setdefault(group, []).extend(text for _, text in items)
        if group not in priorities:
            urgent = any(level == URGENT for level, _ in items)
            base = [] if group == COMFORT else list(PRIORITIES.get(group, []))
            priorities[group] = base + [
                "Notify the physician / rapid response team immediately per protocol" if urgent
                else "Report findings to the physician and recheck within the hour"
            ]
    group_of_key = {"stroke": NEUROLOGICAL, "chest_pain": CARDIOVASCULAR, "cyanosis": RESPIRATORY,
                    "perfusion": CARDIOVASCULAR, "pain": COMFORT, "nausea": COMFORT}
    for key in ("stroke", "chest_pain", "cyanosis", "perfusion", "pain", "nausea"):
        if key in keys:
            group = group_of_key[key]
            items = priorities.setdefault(group, [])
            items.insert(max(len(items) - 1, 0) if items else 0, NURSING_PRIORITIES[key])

    symptoms = set(nursing.get("symptoms") or [])
    if "cyanosis" in keys and RESPIRATORY_FAILURE not in watch:
        watch.append(RESPIRATORY_FAILURE)
    if "perfusion" in keys and SHOCK not in watch:
        watch.append(SHOCK)
    if "Chest pain" in symptoms:
        watch.append(HEART_ATTACK)
    if symptoms & STROKE_SIGNS:
        watch.append(STROKE_RISK)
    watch = list(dict.fromkeys(watch))

    notes = list(bp_notes(patient))
    family = nursing.get("family_history") or []
    if family:
        notes.append(f"Family history: {', '.join(family)}. {FAMILY_HISTORY_NOTE}")

    alert = None
    flag_count = sum(len(v) for v in flags.values())
    if nursing.get("feels") == FEELS_FINE and (flag_count or band in ("Moderate", "High")):
        reasons = []
        if band in ("Moderate", "High"):
            reasons.append(f"{band.lower()} deterioration risk")
        if flag_count:
            reasons.append(f"{flag_count} abnormal finding{'s' if flag_count != 1 else ''}")
        alert = ("The patient says they feel fine, but the findings show "
                 f"{' and '.join(reasons)}. Do not rely on how the patient feels: "
                 "recheck the vital signs and keep monitoring closely.")

    ordered_flags = {g: flags[g] for g in NURSING_GROUP_ORDER if g in flags}
    ordered_priorities = {g: priorities[g] for g in NURSING_GROUP_ORDER if g in priorities}
    return {
        "flags": ordered_flags, "priorities": ordered_priorities, "watch": watch,
        "diagnoses": nursing_diagnoses(patient, nursing), "notes": notes, "alert": alert,
    }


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
    for note in bp_notes(patient):
        print(f"  Note: {note}")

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
        "d1_sysbp_min": 108, "d1_sysbp_max": 118,  # AHA Normal: <120 / <80
        "d1_diasbp_min": 68, "d1_diasbp_max": 76,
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
        # BP high side = AHA (Elevated is a note, so its level stays normal)
        ("sysbp", 119, NORMAL), ("sysbp", 120, NORMAL), ("sysbp", 129, NORMAL),
        ("sysbp", 130, WARNING), ("sysbp", 139, WARNING), ("sysbp", 140, WARNING),
        ("sysbp", 180, WARNING), ("sysbp", 181, URGENT),
        ("diasbp", 79, NORMAL), ("diasbp", 80, WARNING), ("diasbp", 89, WARNING),
        ("diasbp", 90, WARNING), ("diasbp", 120, WARNING), ("diasbp", 121, URGENT),
        # BP low side = unchanged rules
        ("sysbp", 100, NORMAL), ("sysbp", 99, WARNING), ("sysbp", 91, WARNING),
        ("sysbp", 90, URGENT),
        ("diasbp", 60, NORMAL), ("diasbp", 59, WARNING), ("diasbp", 40, WARNING),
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
    print("AHA BLOOD PRESSURE CATEGORY CHECKS (systolic/diastolic -> category)")
    print("=" * 78)

    def bp_patient(systolic, diastolic):
        return dict(normal_patient, d1_sysbp_min=systolic, d1_sysbp_max=systolic,
                    d1_diasbp_min=diastolic, d1_diasbp_max=diastolic)

    aha_cases = [
        (118, 76, "Normal"),
        (125, 76, "Elevated"),
        (125, 85, "High BP Stage 1"),      # diastolic is higher -> Stage 1
        (135, 70, "High BP Stage 1"),
        (145, 70, "High BP Stage 2"),
        (125, 95, "High BP Stage 2"),      # diastolic is higher -> Stage 2
        (140, 80, "High BP Stage 2"),      # systolic is higher -> Stage 2
        (180, 120, "High BP Stage 2"),     # crisis needs MORE than 180 / 120
        (181, 80, "Hypertensive crisis"),
        (150, 121, "Hypertensive crisis"),
    ]
    for systolic, diastolic, expected in aha_cases:
        got = bp_overall(bp_patient(systolic, diastolic))["name"]
        ok = got == expected
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {systolic}/{diastolic} -> {got} (expected {expected})")

    def cardio_flags(systolic, diastolic):
        return abnormal_flags(bp_patient(systolic, diastolic)).get(CARDIOVASCULAR, [])

    elevated = bp_patient(125, 76)
    stage_1, crisis = cardio_flags(135, 70), cardio_flags(190, 100)
    flag_cases = [
        ("Elevated gives NO flag", CARDIOVASCULAR not in abnormal_flags(elevated)),
        ("Elevated gives a note", len(bp_notes(elevated)) == 1),
        ("Elevated gets no BP priorities", CARDIOVASCULAR not in nursing_priorities(elevated)),
        ("Stage 1 gives one warning flag naming the category",
         len(stage_1) == 1 and "High BP Stage 1" in stage_1[0] and "(warning)" in stage_1[0]),
        ("crisis flag is URGENT and says consult the physician immediately",
         len(crisis) == 1 and "(URGENT)" in crisis[0] and CRISIS_ADVICE in crisis[0]),
        ("Normal BP gives no note", bp_notes(normal_patient) == []),
    ]
    for name, ok in flag_cases:
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    print(f"  Stage 1 flag: {stage_1[0]}")
    print(f"  Crisis flag : {crisis[0]}")
    print(f"  Elevated note: {bp_notes(elevated)[0]}")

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
