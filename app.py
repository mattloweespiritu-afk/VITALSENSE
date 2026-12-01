"""VitalSense - mobile-first web app for patient deterioration risk at the bedside.

Pages (top navigation, one column, works on a phone):
  Home          what VitalSense is, start an assessment, demo patients
  Assess        6-step wizard: Patient > Vital signs > Neuro (GCS) > Nursing check > History > Review
  Results       one-line status, risk %, vital tiles, findings, nursing diagnoses, prevention, plan
  Compare       Evaluation: saved baseline vs newest assessment
  How it works  system architecture (AI model + clinical rules) and ADPIE
  About         dataset, model metrics, limitations

Adults only (18+). Decision-support tool, not a diagnosis.

The prediction is the same four steps as test_cases.py: validate() -> build_row() ->
predict_proba() -> risk_band(), and the alarm is always `risk >= saved threshold`.

Run with:  py -3.13 -m streamlit run app.py
"""


import html
import json
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import clinical_rules as rules
import test_cases
from vitalsense_core import (
    HISTORY, LIMITS, MIN_AGE, build_row, load_bundle, risk_band, validate,
)

STATS_FILE = "train_stats.json"  # written by preprocess.py: the training death rate
VITAL_KEYS = ("heartrate", "resprate", "temp", "sysbp", "diasbp")

GCS_EYE = {
    None: "Not assessed",
    4: "4 - Opens spontaneously",
    3: "3 - Opens to voice",
    2: "2 - Opens to pain",
    1: "1 - No eye opening",
}
GCS_VERBAL = {
    None: "Not assessed",
    5: "5 - Oriented",
    4: "4 - Confused",
    3: "3 - Inappropriate words",
    2: "2 - Incomprehensible sounds",
    1: "1 - No verbal response",
}
GCS_MOTOR = {
    None: "Not assessed",
    6: "6 - Obeys commands",
    5: "5 - Localizes pain",
    4: "4 - Withdraws from pain",
    3: "3 - Abnormal flexion",
    2: "2 - Extension",
    1: "1 - No motor response",
}

# Colours: (text colour, light background) for each band / status.
BAND_STYLE = {
    "High": ("#b42318", "#fef3f2"),
    "Moderate": ("#8a6100", "#fff8db"),
    "Low": ("#067647", "#ecfdf3"),
}
STATUS_STYLE = {
    rules.NORMAL: ("Normal", "#067647", "#ecfdf3", "#abefc6"),
    rules.WARNING: ("Warning", "#8a6100", "#fff8db", "#fedf89"),
    rules.URGENT: ("URGENT", "#b42318", "#fef3f2", "#fecdca"),
    None: ("Not recorded", "#667085", "#f2f4f7", "#e4e7ec"),
}
NOTE_STYLE = ("Note", "#155e75", "#ecfeff", "#a5f3fc")  # AHA "Elevated" BP: a note, not a flag
SEVERITY_RANK = {None: 0, rules.NORMAL: 1, rules.WARNING: 2, rules.URGENT: 3}

STEPS = ["Assessment", "Diagnosis", "Planning", "Evaluation"]

# The six small tiles: (short name, long name, vitals from clinical_rules, unit).
TILES = [
    ("HR", "Heart rate", ("heartrate",), "/min"),
    ("RR", "Respiratory rate", ("resprate",), "/min"),
    ("SpO2", "Lowest SpO2", ("spo2",), "%"),
    ("Temp", "Temperature", ("temp",), "C"),
    ("BP", "Systolic / diastolic", ("sysbp", "diasbp"), "mmHg"),
    ("GCS", "Glasgow Coma Scale", None, "/ 15"),
]

# The nursing story behind VitalSense: "she said she was okay, no dizziness,
# but her BP was 160/100". Demo values only, not a real patient.
FEELS_FINE_DEMO = test_cases.make_inputs(
    age=62, gender="Female",
    temp_highest=36.8, heartrate_highest=88, resprate_highest=18, spo2_lowest=97,
    sysbp_highest=160, diasbp_highest=100,
    gcs_eye=4, gcs_verbal=5, gcs_motor=6,
)
FEELS_FINE_DEMO["nursing"] = {
    "feels": rules.FEELS_FINE, "symptoms": [], "pain": None,
    "skin": "Normal (warm, dry, pink)", "cap_refill": "2 seconds or less",
    "family_history": ["Hypertension", "Stroke"], "complaint": "Says she is okay, no dizziness.",
}
# A healthy adult with every reading in the normal range (shows the "Stable" result).
NORMAL_DEMO = test_cases.make_inputs(
    age=35, gender="Female", bmi_highest=22.7, weight_kg=58, height_cm=160,
    heartrate_highest=88, heartrate_lowest=72, resprate_highest=18, resprate_lowest=14,
    temp_highest=37.2, temp_lowest=36.6, sysbp_highest=118, sysbp_lowest=108,
    diasbp_highest=76, diasbp_lowest=66, spo2_lowest=98,
    gcs_eye=4, gcs_verbal=5, gcs_motor=6,
)
NORMAL_DEMO["nursing"] = {
    "feels": rules.FEELS_FINE, "symptoms": [], "pain": 0,
    "skin": "Normal (warm, dry, pink)", "cap_refill": "2 seconds or less",
    "family_history": [], "complaint": "",
}
EMPTY_NURSING = {
    "feels": "Not asked", "symptoms": [], "pain": None, "skin": "Not assessed",
    "cap_refill": "Not assessed", "family_history": [], "complaint": "",
}

GAUGE_MAX = 20  # the gauge runs from 0% to 20%; the big number always shows the true value

# Design tokens: teal theme from .streamlit/config.toml, one typeface (Atkinson
# Hyperlegible Next, made for legibility), a 4/8 px spacing scale, and a type
# scale of 0.8125 / 0.875 / 1 / 1.25 / 2.44 rem plus 3.8 rem for the risk number.
# If the font cannot load (no internet), the browser falls back to Segoe UI / sans-serif.
FONT_FAMILY = "'Atkinson Hyperlegible Next', 'Segoe UI', system-ui, sans-serif"
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:wght@400;600;700;800&display=swap');
:root {
    --vs-teal: #0f766e; --vs-teal-deep: #134e4a; --vs-teal-wash: #f0fdfa;
    --vs-ink: #1f2933; --vs-muted: #52606d; --vs-rule: #dbe3e6; --vs-surface: #ffffff;
    --vs-s1: 4px; --vs-s2: 8px; --vs-s3: 12px; --vs-s4: 16px; --vs-s5: 24px; --vs-s6: 32px;
    --vs-font: 'Atkinson Hyperlegible Next', 'Segoe UI', system-ui, sans-serif;
}
html, body, .stApp, .stMarkdown, [data-testid="stWidgetLabel"], input, textarea, button,
[data-baseweb="select"], [data-testid="stCaptionContainer"] { font-family: var(--vs-font); }
.block-container { padding-top: var(--vs-s5); }

/* ---- header: a plain teal band; the product name is the only large type */
.vs-header {
    background: var(--vs-teal-deep); color: #ffffff; border-radius: 12px;
    padding: var(--vs-s5) var(--vs-s5); margin-bottom: var(--vs-s4);
    display: flex; align-items: flex-end; justify-content: space-between;
    flex-wrap: wrap; gap: var(--vs-s3);
}
.vs-title { font-size: 2.441rem; font-weight: 800; letter-spacing: -0.015em; line-height: 1; }
.vs-subtitle { font-size: 1rem; color: #ccfbf1; margin-top: var(--vs-s2); }
.vs-badge {
    border: 1px solid #5eead4; color: #ccfbf1; border-radius: 6px;
    padding: var(--vs-s1) var(--vs-s3); font-size: 0.875rem; font-weight: 600;
}

/* ---- ADPIE steps: a real sequence, so numbered */
.vs-steps { display: flex; gap: var(--vs-s2); margin-bottom: var(--vs-s5); flex-wrap: wrap; }
.vs-step {
    flex: 1 1 150px; display: flex; align-items: center; gap: var(--vs-s3);
    border-bottom: 3px solid var(--vs-rule); padding: var(--vs-s2) var(--vs-s1);
    color: var(--vs-muted); font-weight: 700; font-size: 1rem;
}
.vs-step .num {
    width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-size: 0.875rem; background: #e6eeee; color: var(--vs-muted);
    flex-shrink: 0;
}
.vs-step .sub { font-size: 0.8125rem; font-weight: 400; display: block; }
.vs-step.done { color: var(--vs-teal); border-bottom-color: #5eead4; }
.vs-step.done .num { background: #ccfbf1; color: var(--vs-teal); }
.vs-step.current { color: var(--vs-teal-deep); border-bottom-color: var(--vs-teal); }
.vs-step.current .num { background: var(--vs-teal); color: #ffffff; }

/* ---- cards: input cards are flat; the results card is the one with a teal edge */
[class*="st-key-card_"] {
    background: var(--vs-surface); border: 1px solid var(--vs-rule); border-radius: 10px;
    padding: var(--vs-s4) var(--vs-s5) var(--vs-s5) var(--vs-s5);
}
.st-key-card_results {
    border-top: 4px solid var(--vs-teal); border-radius: 12px;
    box-shadow: 0 6px 24px rgba(19, 78, 74, 0.08);
}
[class*="st-key-card_"] .stMarkdown h5 {
    font-size: 1.25rem !important; font-weight: 700 !important; color: var(--vs-teal-deep);
    padding: 0 0 var(--vs-s1) 0 !important; letter-spacing: -0.005em;
}
.vs-section {
    color: var(--vs-ink); font-size: 1rem; font-weight: 700;
    border-left: 3px solid var(--vs-teal); padding-left: var(--vs-s2);
    margin: var(--vs-s5) 0 var(--vs-s1) 0;
}

/* ---- the one bold element: the risk readout */
.vs-legend {
    display: flex; justify-content: center; gap: var(--vs-s4); flex-wrap: wrap;
    font-size: 0.8125rem; color: var(--vs-muted); margin: 0 0 var(--vs-s3) 0;
}
.vs-legend span { display: inline-flex; align-items: center; gap: var(--vs-s1); }
.vs-legend i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.risk-box {
    border-radius: 10px; border-left: 6px solid; padding: var(--vs-s4) var(--vs-s5);
    display: flex; align-items: baseline; gap: var(--vs-s5); flex-wrap: wrap;
}
.risk-value {
    font-size: 3.815rem; font-weight: 800; line-height: 1; letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
}
.risk-word { font-size: 1.25rem; font-weight: 800; }
.risk-for { font-weight: 700; color: var(--vs-ink); font-size: 1rem; margin: var(--vs-s3) 0 var(--vs-s2) 0; }
.vs-watch { background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 10px; padding: 10px 14px; color: #134e4a; font-size: 0.9375rem; }
.vs-watch ul { margin: 0; padding-left: 1.1rem; }
.vs-prevent { padding: 6px 0; border-bottom: 1px solid #ccfbf1; }
.vs-prevent:last-child { border-bottom: none; }
.vs-prevent-by { font-size: 0.8125rem; font-weight: 700; color: #0f766e; margin-top: 2px; }
.vs-alert { background: #fef3f2; border: 1px solid #fecdca; border-left: 6px solid #b42318; border-radius: 10px; padding: 10px 14px; color: #7a271a; font-size: 0.9375rem; margin: var(--vs-s3) 0; }
.risk-label { color: #344054; font-size: 0.875rem; line-height: 1.45; max-width: 34ch; }

/* ---- vital tiles: two rows of three, like a bedside monitor */
.vs-tiles {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--vs-s2); margin: var(--vs-s2) 0 var(--vs-s4) 0;
}
@media (max-width: 640px) { .vs-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.vs-tile {
    border-radius: 8px; padding: var(--vs-s3); border: 1px solid; border-left-width: 4px;
    min-width: 0;
}
.vs-tile .t-name { font-size: 0.8125rem; font-weight: 700; color: var(--vs-muted); }
.vs-tile .t-value {
    font-size: 1.375rem; font-weight: 800; color: var(--vs-ink); line-height: 1.2;
    font-variant-numeric: tabular-nums; margin: var(--vs-s1) 0; overflow-wrap: anywhere;
}
.vs-tile .t-unit { font-size: 0.8125rem; font-weight: 400; color: var(--vs-muted); }
.vs-tile .t-status { font-size: 0.875rem; font-weight: 800; }
.vs-tile .t-note { font-size: 0.8125rem; color: var(--vs-muted); }

/* ---- flags and notes */
.vs-group { font-weight: 700; color: var(--vs-ink); font-size: 0.9375rem; margin: var(--vs-s3) 0 var(--vs-s2) 0; }
.vs-flag {
    display: flex; gap: var(--vs-s2); align-items: flex-start; border-radius: 8px;
    padding: var(--vs-s2) var(--vs-s3); margin-bottom: var(--vs-s2); border: 1px solid;
    font-size: 0.9375rem; line-height: 1.45;
}
.vs-pill {
    border-radius: 4px; padding: 1px var(--vs-s2); font-size: 0.8125rem; font-weight: 800;
    color: #ffffff; white-space: nowrap; margin-top: 1px;
}
.vs-info {
    background: var(--vs-teal-wash); border: 1px solid #99f6e4; color: var(--vs-teal-deep);
    border-radius: 8px; padding: var(--vs-s4) var(--vs-s5); font-size: 1rem;
}
</style>
"""


# ---------------------------------------------------------------- helpers
def fmt_number(value):
    """135.0 -> '135', 39.4 -> '39.4'."""
    return f"{float(value):g}"


def card_title(icon, text):
    st.markdown(f"##### :primary[:material/{icon}:] {text}")


def section_label(text):
    st.markdown(f'<div class="vs-section">{html.escape(text)}</div>', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return load_bundle()


@st.cache_data
def load_train_death_rate():
    with open(STATS_FILE, encoding="utf-8") as handle:
        return float(json.load(handle)["train_death_rate"])


def number(label, key, low, high, step=1.0, fmt="%.0f", show_help=True):
    """Optional number box: starts blank (None) so blanks reach the imputer."""
    return st.number_input(
        label, min_value=None, max_value=None, step=step,
        format=fmt, key=key, placeholder="blank",
        help=f"Possible range {low}-{high}. Leave blank if not measured." if show_help else None,
    )


# ---------------------------------------------------------------- demo patients
def form_state(inputs):
    """Turn an `inputs` dict (as in test_cases.py) into the form's widget values."""
    def num(value):
        return None if value is None else float(value)

    state = {
        "age": num(inputs["age"]),
        "gender": inputs["gender"],
        "bmi": num(inputs["bmi_highest"]),
        "weight": num(inputs.get("weight_kg")),
        "height": num(inputs.get("height_cm")),
        "elective": bool(inputs["elective_surgery"]),
        "ventilated": bool(inputs["ventilated"]),
        "spo2_lo": num(inputs["spo2_lowest"]),
        "gcs_eye": inputs["gcs_eye"],
        "gcs_verbal": inputs["gcs_verbal"],
        "gcs_motor": inputs["gcs_motor"],
    }
    for vital in VITAL_KEYS:
        state[f"{vital}_hi"] = num(inputs[f"{vital}_highest"])
        state[f"{vital}_lo"] = num(inputs[f"{vital}_lowest"])
    for column in HISTORY.values():
        state[f"hx_{column}"] = bool(inputs["history"][column])
    nursing = {**EMPTY_NURSING, **inputs.get("nursing", {})}
    state.update({
        "nx_feels": nursing["feels"], "nx_symptoms": list(nursing["symptoms"]),
        "nx_pain": num(nursing["pain"]), "nx_skin": nursing["skin"],
        "nx_cap": nursing["cap_refill"], "nx_family": list(nursing["family_history"]),
        "nx_complaint": nursing["complaint"],
    })
    return state


# ---------------------------------------------------------------- Evaluation state
# st.session_state holds two results:
#   "current"  - the latest assessment (replaced by every Assess Patient click)
#   "baseline" - a saved copy of an earlier "current" (only Clear baseline removes it)
# Each has a unique "id", so we can tell a NEW assessment from the saved one.

def fill_form(inputs):
    """Demo-patient button callback: put values in the form.

    The old "current" result is removed (it belonged to the old form values),
    but "baseline" is NEVER touched here, so you can: load unstable -> assess ->
    save baseline -> load after interventions -> assess -> see the comparison.
    """
    st.session_state.update(form_state(inputs))
    st.session_state.pop("current", None)
    st.session_state["errors"] = []


def save_baseline():
    """'Save as baseline' callback. Runs BEFORE the page is redrawn, so the
    Evaluation section shows the saved baseline on the same click."""
    current = st.session_state.get("current")
    if current is not None:
        st.session_state["baseline"] = {
            key: current[key] for key in ("id", "risk", "band", "time", "inputs")
        }


def clear_baseline():
    """'Clear baseline' callback: the only place the baseline is removed."""
    st.session_state.pop("baseline", None)


# ---------------------------------------------------------------- results pieces
def step_indicator(current):
    """Four ADPIE boxes; steps before `current` are ticked, `current` is highlighted."""
    subs = ["Enter bedside data", "Risk + flags", "Nursing priorities", "Re-assess and compare"]
    boxes = []
    for i, (name, sub) in enumerate(zip(STEPS, subs)):
        state = "done" if i < current else ("current" if i == current else "")
        mark = "&#10003;" if i < current else str(i + 1)
        boxes.append(
            f'<div class="vs-step {state}"><div class="num">{mark}</div>'
            f'<div>{name}<span class="sub">{sub}</span></div></div>'
        )
    return '<div class="vs-steps">' + "".join(boxes) + "</div>"


def risk_gauge(risk, threshold):
    """Semicircle gauge with Low / Moderate / High zones at threshold/2 and threshold.

    Only four ticks (0, the two cut-offs, the end) so no two labels sit close
    together, and the zone names are drawn below the chart (gauge_legend), not on it.
    """
    moderate_cut, high_cut = threshold / 2 * 100, threshold * 100
    shown = min(risk * 100, GAUGE_MAX)
    ink = BAND_STYLE[risk_band(risk, threshold)][0]
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=shown,
        gauge={
            "shape": "angular",
            "axis": {
                "range": [0, GAUGE_MAX],
                "tickvals": [0, moderate_cut, high_cut, GAUGE_MAX],
                "ticktext": ["0%", f"{moderate_cut:g}%", f"{high_cut:g}%", f"{GAUGE_MAX}%+"],
                "tickfont": {"size": 13, "color": "#475467", "family": FONT_FAMILY},
                "ticklen": 6,
            },
            "bar": {"color": ink, "thickness": 0.28},
            "bgcolor": "#ffffff",
            "borderwidth": 0,
            "steps": [
                {"range": [0, moderate_cut], "color": "#d1fadf"},
                {"range": [moderate_cut, high_cut], "color": "#fef0c7"},
                {"range": [high_cut, GAUGE_MAX], "color": "#fee4e2"},
            ],
            "threshold": {"line": {"color": "#1f2933", "width": 4}, "thickness": 0.9, "value": shown},
        },
    ))
    fig.update_layout(height=200, margin={"l": 44, "r": 44, "t": 24, "b": 8},
                      paper_bgcolor="rgba(0,0,0,0)", font={"family": FONT_FAMILY})
    return fig


def gauge_legend(threshold):
    """Zone names under the gauge, as page text so they can never overlap the ticks."""
    zones = [("Low", f"below {threshold / 2:.1%}", "#d1fadf", "#067647"),
             ("Moderate", f"{threshold / 2:.1%} to {threshold:.1%}", "#fef0c7", "#8a6100"),
             ("High", f"{threshold:.1%} or more", "#fee4e2", "#b42318")]
    items = "".join(
        f'<span><i style="background:{fill};border:1px solid {ink};"></i>'
        f'<b style="color:{ink};">{name}</b> {html.escape(text)}</span>'
        for name, text, fill, ink in zones
    )
    return f'<div class="vs-legend">{items}</div>'


def vital_tiles(patient):
    """One tile per vital: worst status of its readings, coloured and written in words."""
    findings = rules.assess(patient)
    ventilated = rules.on_ventilator(patient)
    bp = rules.bp_overall(patient)
    tiles = []
    for short, name, vitals, unit in TILES:
        if vitals is None:
            group = [f for f in findings if f["short"] == "GCS"]
        else:
            group = [f for f in findings if f.get("vital") in vitals]
        level = max((f["level"] for f in group), key=SEVERITY_RANK.get, default=None)

        def value_text(vital_findings):
            values = sorted({f["value"] for f in vital_findings if f["value"] is not None})
            return "&ndash;".join(fmt_number(v) for v in values) or "&ndash;"

        if vitals is None:
            value = value_text(group)
        elif len(vitals) == 2:
            parts = [value_text([f for f in group if f["vital"] == v]) for v in vitals]
            value = " / ".join(parts)
        else:
            value = value_text(group)
        if all(f["value"] is None for f in group):
            value, unit_text = "&ndash;", ""
        else:
            unit_text = unit
        word, ink, background, border = STATUS_STYLE[level]
        note = "on ventilator" if short == "RR" and ventilated else name
        if short == "BP" and bp is not None:
            low_bp = any(f["level"] not in (None, rules.NORMAL) and f.get("bp_category") is None
                         for f in group)
            if bp["category"] == rules.ELEVATED_BP and level == rules.NORMAL:
                word, ink, background, border = NOTE_STYLE
                word = "Elevated"
                note = "AHA Elevated (note)"
            elif bp["category"] > rules.NORMAL_BP:
                note = f"AHA {bp['name']}"
            else:
                note = "Low BP reading" if low_bp else "AHA Normal"
        tiles.append(
            f'<div class="vs-tile" style="background:{background};border-color:{border};'
            f'border-left-color:{ink};">'
            f'<div class="t-name">{short}</div>'
            f'<div class="t-value">{value} <span class="t-unit">{unit_text}</span></div>'
            f'<div class="t-status" style="color:{ink};">{word}</div>'
            f'<div class="t-note">{note}</div></div>'
        )
    return '<div class="vs-tiles">' + "".join(tiles) + "</div>"


def flag_badges(flags):
    """Flags grouped by problem area: red badge for URGENT, amber for warning."""
    parts = []
    for group, items in flags.items():
        parts.append(f'<div class="vs-group">{html.escape(group)}</div>')
        for item in items:
            level = rules.URGENT if "(URGENT)" in item else rules.WARNING
            word, ink, background, border = STATUS_STYLE[level]
            parts.append(
                f'<div class="vs-flag" style="background:{background};border-color:{border};">'
                f'<span class="vs-pill" style="background:{ink};">{word}</span>'
                f'<span>{html.escape(item)}</span></div>'
            )
    return "".join(parts)


def note_badges(notes):
    """Notes that are not flags (AHA 'Elevated' blood pressure)."""
    word, ink, background, border = NOTE_STYLE
    return "".join(
        f'<div class="vs-flag" style="background:{background};border-color:{border};">'
        f'<span class="vs-pill" style="background:{ink};">{word}</span>'
        f'<span>{html.escape(note)}</span></div>'
        for note in notes
    )


def evaluation_chart(baseline, current, threshold):
    """Bars for the baseline (and the new assessment, if given), with the band
    cut-offs as dashed lines.

    current=None draws ONE bar (just after saving the baseline); otherwise two bars.
    The cut-off labels sit in the right margin, OUTSIDE the bars, and "High" is
    drawn just above its line while "Moderate" is drawn just below its line, so
    the two labels cannot overlap even when the lines are close together.
    """
    shown = [("Baseline", baseline)] + ([("Now", current)] if current is not None else [])
    labels = [f"{name}<br>{item['time']}" for name, item in shown]
    risks = [item["risk"] * 100 for _, item in shown]
    colours = [BAND_STYLE[item["band"]][0] for _, item in shown]
    top = max(risks + [threshold * 100]) * 1.3
    # A very low risk (e.g. 0.2%) would be a hairline on this scale, so the bar is
    # drawn at least 4% of the chart height. The label always shows the true value.
    drawn = [max(r, top * 0.04) for r in risks]
    fig = go.Figure(go.Bar(
        x=labels, y=drawn, marker_color=colours, width=0.45,
        text=[f"{r:.1f}%" if r >= 1 else f"{r:.2f}%" for r in risks],
        textposition="outside", cliponaxis=False,
        textfont={"size": 15, "color": "#1f2933", "family": FONT_FAMILY},
    ))
    for cut, text, colour, anchor in [(threshold * 100, "High", "#b42318", "bottom"),
                                      (threshold / 2 * 100, "Moderate", "#8a6100", "top")]:
        fig.add_hline(y=cut, line_dash="dash", line_color=colour, line_width=1.5)
        fig.add_annotation(x=1, xref="paper", xanchor="left", xshift=6,
                           y=cut, yref="y", yanchor=anchor, showarrow=False,
                           text=f"<b>{text}</b> {cut:g}%",
                           font={"size": 12, "color": colour, "family": FONT_FAMILY})
    fig.update_layout(
        height=280, margin={"l": 10, "r": 110, "t": 16, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_FAMILY, "color": "#344054"},
        yaxis={"title": "Predicted risk (%)", "range": [0, top], "gridcolor": "#eef2f4"},
        showlegend=False,
    )
    return fig


def evaluation_state(baseline, current):
    """Which Evaluation view to show.

    "none"     no baseline saved yet
    "saved"    the baseline IS the current assessment (just saved): one bar + note
    "compare"  a NEW assessment since the baseline (different id): two bars + verdict
    """
    if baseline is None:
        return "none"
    if current is None or baseline["id"] == current["id"]:
        return "saved"
    return "compare"


# Evaluation message boxes: teal theme (not Streamlit's blue st.info).
EVAL_STYLE = {
    "teal": ("#134e4a", "#f0fdfa", "#99f6e4"),
    "Improved": ("#067647", "#ecfdf3", "#abefc6"),
    "Worsened": ("#b42318", "#fef3f2", "#fecdca"),
    "Unchanged": ("#134e4a", "#f0fdfa", "#99f6e4"),
}


def eval_note(style, html_text):
    ink, background, border = EVAL_STYLE[style]
    st.markdown(
        f'<div class="vs-flag" style="background:{background};border-color:{border};'
        f'color:{ink};"><span>{html_text}</span></div>',
        unsafe_allow_html=True,
    )


def summary_text(result, threshold, baseline):
    """Plain-text report of inputs, risk, band, flags and priorities for download."""
    inputs = result["inputs"]

    def show(value, unit=""):
        return "not recorded" if value is None else f"{fmt_number(value)}{unit}"

    lines = [
        "VITALSENSE - ASSESSMENT SUMMARY",
        f"Assessed: {result['stamp']}",
        "Adults 18+. Decision-support tool only - not a diagnosis.",
        "",
        "ASSESSMENT (values as entered)",
        f"  Age: {show(inputs['age'], ' years')}",
        f"  Gender: {inputs['gender']}",
        f"  BMI: {show(inputs['bmi_highest'], ' kg/m2')}"
        + (f" (weight {fmt_number(inputs['weight_kg'])} kg, height {fmt_number(inputs['height_cm'])} cm)"
           if inputs.get("weight_kg") is not None and inputs.get("height_cm") is not None else ""),
        f"  Elective surgery admission: {'Yes' if inputs['elective_surgery'] else 'No'}",
        f"  On ventilator: {'Yes' if inputs['ventilated'] else 'No'}",
    ]
    for key in VITAL_KEYS:
        _, _, name, unit = LIMITS[key]
        lines.append(f"  {name} ({unit}): highest {show(inputs[f'{key}_highest'])}, "
                     f"lowest {show(inputs[f'{key}_lowest'])}")
    lines.append(f"  Lowest SpO2: {show(inputs['spo2_lowest'], ' %')}")
    gcs = [inputs["gcs_eye"], inputs["gcs_verbal"], inputs["gcs_motor"]]
    total = f"{sum(gcs)} / 15" if all(p is not None for p in gcs) else "incomplete"
    lines += [
        f"  GCS eye: {GCS_EYE[gcs[0]]}",
        f"  GCS verbal: {GCS_VERBAL[gcs[1]]}",
        f"  GCS motor: {GCS_MOTOR[gcs[2]]}",
        f"  GCS total: {total}",
    ]
    ticked = [label for label, column in HISTORY.items() if inputs["history"][column]]
    lines.append(f"  Medical history: {', '.join(ticked) if ticked else 'none ticked'}")
    nx = inputs.get("nursing", {})
    if nx:
        lines += [
            "  Nursing assessment (not used by the AI):",
            f"    Patient says: {nx.get('feels', 'Not asked')}"
            + (f' - "{nx["complaint"]}"' if nx.get("complaint") else ""),
            f"    Symptoms: {', '.join(nx.get('symptoms') or []) or 'none'}",
            f"    Pain score: {show(nx.get('pain'), '/10')}",
            f"    Skin: {nx.get('skin', 'Not assessed')}; capillary refill: {nx.get('cap_refill', 'Not assessed')}",
            f"    Family history: {', '.join(nx.get('family_history') or []) or 'none'}",
        ]

    lines += [
        "",
        "DIAGNOSIS",
        f"  Risk of critical deterioration during this hospital stay: {result['risk']:.2%}",
        f"  Risk band: {result['band']}  (High >= {threshold:.1%}, "
        f"Moderate >= {threshold / 2:.1%}, otherwise Low)",
        f"  At or above alarm threshold: {'YES' if result['at_risk'] else 'No'}",
        "  Abnormal findings:",
    ]
    if not result["flags"]:
        lines.append("    No abnormal findings.")
    for group, items in result["flags"].items():
        lines.append(f"    {group}:")
        lines += [f"      - {item}" for item in items]
    for note in result.get("notes", []):
        lines.append(f"    Note: {note}")

    if result.get("alert"):
        lines += ["", f"ALERT: {result['alert']}"]
    lines += ["", "SUGGESTED NURSING DIAGNOSES"]
    for d in result.get("diagnoses", []):
        lines.append(f"  - {d['label']}" + (f" related to {', '.join(d['cues'])}" if d["cues"] else ""))
    if result.get("diagnoses"):
        lines.append(f"  {rules.DIAGNOSIS_DISCLAIMER}")
    else:
        lines.append("  None suggested by the findings.")

    lines += ["", "WATCH FOR AND PREVENT"]
    watch = result.get("watch", [])
    for item in watch:
        lines.append(f"  - {item}")
        lines += [f"      prevent by: {x}" for x in rules.prevention_for(item)]
    if not watch:
        lines.append("  No specific complication flagged.")
    if watch:
        lines.append(f"  {rules.WATCH_FOR_DISCLAIMER}")

    lines += ["", "PLANNING - SUGGESTED NURSING PRIORITIES"]
    if not result["priorities"]:
        lines.append("  None - continue routine monitoring.")
    else:
        lines.append(f"  {rules.PRIORITY_DISCLAIMER}")
    for group, items in result["priorities"].items():
        lines.append(f"  {group}:")
        lines += [f"    - {item}" for item in items]

    if evaluation_state(baseline, result) == "compare":
        change = result["risk"] - baseline["risk"]
        lines += [
            "",
            "EVALUATION",
            f"  Baseline ({baseline['time']}): {baseline['risk']:.2%} ({baseline['band']})",
            f"  Now ({result['time']}): {result['risk']:.2%} ({result['band']})",
            f"  Change: {change * 100:+.1f} percentage points",
        ]
    lines += ["", "Decision-support tool only. Not a substitute for clinical judgment."]
    return "\n".join(lines)


def evaluation_verdict(change):
    """Improved / Worsened / Unchanged (less than 0.1 percentage point = Unchanged)."""
    if abs(change) < 0.001:
        return "Unchanged"
    return "Improved" if change < 0 else "Worsened"


# ================================================================ mobile-first layout
# Extra styles for the phone-friendly, multi-page version. Same teal tokens as above.
MOBILE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0&display=block');
.block-container { max-width: 760px; padding: 4rem 1rem 4rem 1rem; }
.stButton button, .stDownloadButton button, .stLinkButton a { min-height: 48px; font-weight: 700; }

/* compact brand bar shown on every page except Home */
.vs-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    border-bottom: 1px solid var(--vs-rule); padding: 4px 0 10px 0; margin-bottom: 12px;
}
.vs-bar .brand { font-weight: 800; font-size: 1.25rem; color: var(--vs-teal-deep); }
.vs-bar .brand span { color: var(--vs-teal); }
.vs-bar .tag { font-size: 0.8125rem; color: var(--vs-muted); }

/* Home hero */
.vs-hero {
    background: var(--vs-teal-deep); color: #ffffff; border-radius: 16px;
    padding: 28px 22px; margin-bottom: 16px;
}
.vs-hero .kicker { font-size: 0.8125rem; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; color: #99f6e4; }
.vs-hero h1 { font-size: 2.6rem; font-weight: 800; line-height: 1.05; margin: 6px 0 10px 0;
    padding: 0; color: #ffffff; letter-spacing: -0.02em; }
.vs-hero p { font-size: 1.0625rem; color: #ccfbf1; margin: 0; line-height: 1.5; }
.vs-hero .quote { margin-top: 16px; padding-top: 14px; border-top: 1px solid #2c7a72;
    font-size: 0.9375rem; color: #e6fffa; font-style: italic; }

/* numbered flow (Home "3 steps", How it works) */
.vs-flow { display: flex; flex-direction: column; gap: 0; margin: 4px 0 8px 0; }
.vs-flow .item { display: flex; gap: 14px; align-items: flex-start; }
.vs-flow .rail { display: flex; flex-direction: column; align-items: center; }
.vs-flow .dot { width: 34px; height: 34px; border-radius: 50%; background: var(--vs-teal);
    color: #fff; font-weight: 800; display: flex; align-items: center; justify-content: center;
    flex-shrink: 0; }
.vs-flow .line { width: 2px; flex: 1; min-height: 18px; background: #99f6e4; }
.vs-flow .item:last-child .line { display: none; }
.vs-flow .body { padding-bottom: 16px; }
.vs-flow .body b { font-size: 1.0625rem; color: var(--vs-ink); }
.vs-flow .body div { color: var(--vs-muted); font-size: 0.9375rem; line-height: 1.45; }

/* architecture diagram (How it works) */
.vs-arch { display: flex; flex-direction: column; align-items: stretch; gap: 0; }
.vs-node { border: 1px solid var(--vs-rule); border-radius: 12px; background: #fff;
    padding: 12px 14px; }
.vs-node .t { font-weight: 800; color: var(--vs-teal-deep); font-size: 1rem; }
.vs-node .d { color: var(--vs-muted); font-size: 0.875rem; line-height: 1.45; margin-top: 2px; }
.vs-node.input { border-left: 5px solid #475467; }
.vs-node.out { border-left: 5px solid var(--vs-teal); background: var(--vs-teal-wash); }
.vs-node.nurse { background: var(--vs-teal-deep); border-color: var(--vs-teal-deep); }
.vs-node.nurse .t, .vs-node.nurse .d { color: #ffffff; }
.vs-arrow { text-align: center; color: var(--vs-teal); font-size: 1.25rem; line-height: 1;
    padding: 4px 0; }
.vs-lanes { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
@media (max-width: 560px) { .vs-lanes { grid-template-columns: 1fr; } }
.vs-lane { border-radius: 14px; padding: 10px; }
.vs-lane.ai { background: #f0fdfa; border: 1px dashed #5eead4; }
.vs-lane.rules { background: #fffaeb; border: 1px dashed #fedf89; }
.vs-lane .lh { font-size: 0.8125rem; font-weight: 800; letter-spacing: 0.05em;
    text-transform: uppercase; margin: 2px 2px 8px 2px; }
.vs-lane.ai .lh { color: var(--vs-teal); }
.vs-lane.rules .lh { color: #8a6100; }
.vs-lane .vs-node { margin-bottom: 6px; }
.vs-lane .vs-arrow { padding: 0 0 6px 0; font-size: 1rem; }

/* wizard: step chips + progress */
.vs-wiz { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 4px; margin: 2px 0 6px 0;
    scrollbar-width: none; }
.vs-chip { flex-shrink: 0; font-size: 0.8125rem; font-weight: 700; border-radius: 999px;
    padding: 4px 10px; border: 1px solid var(--vs-rule); color: var(--vs-muted); background: #fff; }
.vs-chip.done { color: var(--vs-teal); border-color: #99f6e4; background: #f0fdfa; }
.vs-chip.now { color: #fff; background: var(--vs-teal); border-color: var(--vs-teal); }
.vs-steptitle { font-size: 1.5rem; font-weight: 800; color: var(--vs-teal-deep);
    margin: 6px 0 0 0; line-height: 1.2; }
.vs-stephelp { color: var(--vs-muted); font-size: 0.9375rem; margin: 2px 0 8px 0; }
.vs-vital { font-weight: 700; color: var(--vs-ink); font-size: 0.9375rem; margin: 14px 0 0 0; }
.vs-normal { color: var(--vs-teal); font-size: 0.8125rem; font-weight: 600; margin: 0 0 -6px 0; line-height: 1.4; }
.vs-lives { display: flex; flex-wrap: wrap; gap: 6px; margin: -4px 0 4px 0; }
.vs-live { border: 1px solid; border-radius: 999px; padding: 2px 10px; font-size: 0.8125rem; color: var(--vs-ink); }
.vs-aha { width: 100%; border-collapse: separate; border-spacing: 0 4px; font-size: 0.8125rem; }
.vs-aha th { text-align: left; font-weight: 700; color: var(--vs-ink); padding: 2px 6px; line-height: 1.2; }
.vs-aha td { padding: 8px 6px; font-weight: 700; line-height: 1.25; }
.vs-aha td:first-child { border-radius: 8px 0 0 8px; } .vs-aha td:last-child { border-radius: 0 8px 8px 0; }
.vs-aha .aha-name { width: 38%; } .vs-aha .aha-join { font-weight: 400; font-style: italic; width: 12%; }
.vs-aha small { font-weight: 400; }
.vs-aha.has-now tr:not(.now) td { opacity: 0.35; }
.vs-aha tr.now td { font-size: 0.875rem; padding: 11px 6px; }
.aha-you { display: inline-block; margin-left: 6px; background: #ffffff; color: var(--vs-ink);
    border-radius: 999px; padding: 0 8px; font-size: 0.75rem; }
.aha-src { color: var(--vs-muted); font-size: 0.75rem; margin-top: 4px; line-height: 1.4; }
.vs-gcs { font-size: 1.25rem; font-weight: 800; color: var(--vs-teal-deep); }

/* two inputs side by side even on a phone (Streamlit normally stacks columns) */
[class*="st-key-pair_"] [data-testid="stHorizontalBlock"],
.st-key-navrow [data-testid="stHorizontalBlock"],
.st-key-actions [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 10px; }
[class*="st-key-pair_"] [data-testid="stColumn"],
.st-key-navrow [data-testid="stColumn"],
.st-key-actions [data-testid="stColumn"] {
    min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }

/* review rows */
.vs-review { border: 1px solid var(--vs-rule); border-radius: 12px; background: #fff;
    padding: 10px 14px; margin-bottom: 2px; }
.vs-review .rt { font-weight: 800; color: var(--vs-teal-deep); font-size: 1rem; }
.vs-review .rv { color: var(--vs-ink); font-size: 0.9375rem; line-height: 1.5; }
.vs-review .rv i { color: #98a2b3; font-style: normal; }

/* results: the one-line verdict */
.vs-verdict { border-radius: 14px; padding: 16px 18px; margin: 4px 0 12px 0; color: #fff; }
.vs-verdict .vt { font-size: 1.5rem; font-weight: 800; line-height: 1.15; }
.vs-verdict .vd { font-size: 0.9375rem; margin-top: 4px; line-height: 1.45; opacity: 0.95; }
.vs-meta { color: var(--vs-muted); font-size: 0.875rem; margin-bottom: 6px; }
.risk-box { padding: 14px 16px; gap: 14px; }
@media (max-width: 560px) { .risk-value { font-size: 3rem; } }

/* metric cards (About) */
.vs-metrics { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin: 6px 0 10px 0; }
.vs-metric { border: 1px solid var(--vs-rule); border-radius: 12px; background: #fff; padding: 12px; }
.vs-metric .mv { font-size: 1.6rem; font-weight: 800; color: var(--vs-teal-deep); line-height: 1.1; }
.vs-metric .ml { font-size: 0.875rem; font-weight: 700; color: var(--vs-ink); margin-top: 2px; }
.vs-metric .md { font-size: 0.8125rem; color: var(--vs-muted); }
[class*="st-key-vsjs_"] { position: absolute !important; height: 0 !important; width: 1px; overflow: hidden; margin: 0 !important; }
.vs-foot { color: var(--vs-muted); font-size: 0.8125rem; text-align: center; margin-top: 24px; }
/* welcome tour */
.vs-tour { text-align: center; background: #fff; border: 1px solid var(--vs-rule);
    border-radius: 20px; padding: 28px 20px 20px 20px; margin: 8px 0 14px 0; }
.vs-tour .tv-icon { width: 76px; height: 76px; border-radius: 22px; margin: 0 auto 12px auto;
    background: var(--vs-teal-deep); display: flex; align-items: center; justify-content: center; }
.vs-tour .tv-icon span { color: #99f6e4; font-size: 42px; }
.vs-tour .tv-step { font-size: 0.8125rem; font-weight: 700; color: var(--vs-teal);
    letter-spacing: 0.05em; text-transform: uppercase; }
.vs-tour h2 { font-size: 1.75rem; font-weight: 800; color: var(--vs-teal-deep); margin: 4px 0 8px 0;
    padding: 0; line-height: 1.15; }
.vs-tour p { color: var(--vs-muted); font-size: 1rem; line-height: 1.55; max-width: 44ch;
    margin: 0 auto; }
.tv-visual { margin: 18px 0 6px 0; min-height: 72px; display: flex; align-items: center;
    justify-content: center; }
.tv-big { font-size: 2.6rem; font-weight: 800; color: #b42318; background: #fef3f2;
    border-left: 6px solid #b42318; border-radius: 12px; padding: 8px 18px; text-align: left; }
.tv-big span { display: block; font-size: 1rem; }
.tv-chips { display: flex; flex-wrap: wrap; gap: 6px; justify-content: center; }
.tv-chips span { background: #f0fdfa; border: 1px solid #99f6e4; color: var(--vs-teal-deep);
    border-radius: 999px; padding: 4px 10px; font-size: 0.875rem; font-weight: 700; }
.tv-status { display: flex; flex-direction: column; gap: 6px; width: 100%; max-width: 260px; }
.tv-status span { color: #fff; border-radius: 10px; padding: 8px 12px; font-weight: 800; text-align: left; }
.tv-check { font-weight: 800; color: var(--vs-teal-deep); font-size: 1.0625rem; }
.tv-dots { display: flex; gap: 6px; justify-content: center; margin-top: 14px; }
.tv-dots i { width: 8px; height: 8px; border-radius: 50%; background: #d0d5dd; }
.tv-dots i.on { width: 22px; border-radius: 4px; background: var(--vs-teal); }
.st-key-tourrow_skip [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; align-items: center; }
.st-key-tourrow_skip [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; }
.st-key-tourrow_skip [data-testid="stColumn"]:last-child { flex: 0 0 auto !important; }

/* landing sections */
.vs-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px;
    margin-top: 18px; padding-top: 14px; border-top: 1px solid #2c7a72; }
.vs-stats b { display: block; font-size: 1.375rem; font-weight: 800; color: #ffffff; }
.vs-stats span { font-size: 0.8125rem; color: #99f6e4; }
.vs-story { border-left: 4px solid var(--vs-teal); background: #fff; border-radius: 0 12px 12px 0;
    padding: 14px 16px; margin: 16px 0 4px 0; }
.vs-story .q { font-size: 1.0625rem; font-style: italic; color: var(--vs-ink); line-height: 1.5; }
.vs-story .who { font-size: 0.8125rem; color: var(--vs-muted); margin-top: 6px; }
.vs-features, .vs-who { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
@media (max-width: 640px) { .vs-features, .vs-who { grid-template-columns: 1fr; } }
.vs-feature, .vs-who > div { background: #fff; border: 1px solid var(--vs-rule); border-radius: 14px;
    padding: 14px; }
.vs-feature span, .vs-who span { color: var(--vs-teal); font-size: 28px; display: block; margin-bottom: 4px; }
.vs-feature b, .vs-who b { color: var(--vs-teal-deep); font-size: 1rem; }
.vs-feature div, .vs-who > div > div { color: var(--vs-muted); font-size: 0.875rem; line-height: 1.45; margin-top: 2px; }

/* ---- polish: logo, vital cards, sticky Back/Next */
.vs-logo { width: 26px; height: 26px; vertical-align: -6px; margin-right: 8px; }
.vs-logo-big .vs-logo { width: 40px; height: 40px; vertical-align: -6px; margin-right: 12px; }
.vs-logo-big rect { fill: #14b8a6; }
[class*="st-key-vcard_"] { background: #ffffff; border: 1px solid var(--vs-rule);
    border-left: 6px solid #d0d5dd; border-radius: 14px; padding: 12px 14px 14px 14px;
    margin-bottom: 4px; transition: background 0.2s, border-color 0.2s; }
[class*="st-key-vcard_"][class*="_normal"] { border-left-color: #12b76a; background: #f6fef9; }
[class*="st-key-vcard_"][class*="_warning"] { border-left-color: #f79009; background: #fffcf5; }
[class*="st-key-vcard_"][class*="_urgent"] { border-left-color: #d92d20; background: #fffbfa; }
.vs-vhead { display: flex; gap: 10px; align-items: flex-start; margin-bottom: 2px; }
.vs-vicon { width: 36px; height: 36px; border-radius: 10px; background: var(--vs-teal-wash);
    color: var(--vs-teal); display: flex !important; align-items: center; justify-content: center;
    font-size: 22px !important; flex-shrink: 0; }
[class*="st-key-vcard_"][class*="_normal"] .vs-vicon { background: #dcfae6; color: #067647; }
[class*="st-key-vcard_"][class*="_warning"] .vs-vicon { background: #fef0c7; color: #b54708; }
[class*="st-key-vcard_"][class*="_urgent"] .vs-vicon { background: #fee4e2; color: #b42318; }
.vs-vhead .vs-vital { margin: 0; }
.vs-vhead .vs-normal { margin: 0; }
.st-key-navrow { position: fixed !important; bottom: 0; left: 50%; transform: translateX(-50%);
    width: min(728px, calc(100% - 2rem)) !important; z-index: 999990;
    background: rgba(246, 248, 250, 0.97); backdrop-filter: blur(6px);
    padding: 10px 0 14px 0; border-top: 1px solid var(--vs-rule); }
.block-container:has(.st-key-navrow) { padding-bottom: 7rem; }
.material-symbols-rounded { font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal;
    line-height: 1; letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr;
    -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga'; }
</style>

"""

WIZARD = [
    ("Patient", "Who is the patient?"),
    ("Vital signs", "Highest and lowest readings in the past 24 hours. Leave blank if not measured."),
    ("Neuro (GCS)", "Glasgow Coma Scale: eye, verbal and motor response."),
    ("Nursing check", "What the patient says and what you see. Used by the rules, not the AI."),
    ("History", "Medical history (used by the AI) and family history (used by the rules)."),
    ("Review", "Check the entries, then assess."),
]
VITAL_ROWS = [
    ("heartrate", "Heart rate", "/min", 1.0, "%.0f"),
    ("resprate", "Respiratory rate", "/min", 1.0, "%.0f"),
    ("temp", "Temperature", "C", 0.1, "%.1f"),
    ("sysbp", "Systolic BP", "mmHg", 1.0, "%.0f"),
    ("diasbp", "Diastolic BP", "mmHg", 1.0, "%.0f"),
]
DEMOS = [
    ("Healthy adult, 35 F (all normal)", "favorite", NORMAL_DEMO),
    ("Mrs. Damerae, 77 F (stable)", "person", test_cases.stable),
    ("Unstable patient, 68 M", "warning", test_cases.unstable),
    ("Same patient after interventions", "healing", test_cases.after),
    ("'I feel fine' patient, 62 F", "sentiment_satisfied", FEELS_FINE_DEMO),
]
VERDICT_STYLE = {
    "act": ("#b42318", "Act now"),
    "watch": ("#8a6100", "Needs attention"),
    "stable": ("#067647", "Stable"),
}


def scroll_to_top(marker):
    """Phones keep the scroll position between reruns; jump back to the top whenever
    `marker` changes (a new wizard step, a new page), so each screen starts at its title."""
    with st.container(key="vsjs_scroll"):
        st.iframe(
        f"<script>/* {html.escape(str(marker))} */"
        "const d = window.parent.document;"
        "for (const sel of ['[data-testid=stMain]', '[data-testid=stAppViewContainer]', 'section.main']) {"
        "  const el = d.querySelector(sel); if (el) el.scrollTo({top: 0});"
        "}"
        "window.parent.scrollTo(0, 0);</script>",
        height=1,
    )


# The VitalSense mark: a teal rounded square with a white heartbeat line.
LOGO_SVG = (
    '<svg class="vs-logo" viewBox="0 0 32 32" aria-hidden="true">'
    '<rect width="32" height="32" rx="9" fill="#0f766e"/>'
    '<polyline points="5,17 11,17 13.5,11 17,23 20,14 22,17 27,17" fill="none" '
    'stroke="#ffffff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


def brand_bar(tag):
    st.markdown(
        f'<div class="vs-bar"><div class="brand">{LOGO_SVG}Vital<span>Sense</span></div>'
        f'<div class="tag">{html.escape(tag)}</div></div>',
        unsafe_allow_html=True,
    )


def page_footer():
    st.markdown('<div class="vs-foot">Adults 18+. Decision-support tool only, not a diagnosis. '
                "Clinical judgment and physician orders come first.</div>",
                unsafe_allow_html=True)


def flow_html(items):
    """Vertical numbered flow: [(title, text), ...]."""
    rows = "".join(
        f'<div class="item"><div class="rail"><div class="dot">{i}</div><div class="line"></div></div>'
        f'<div class="body"><b>{html.escape(t)}</b><div>{html.escape(d)}</div></div></div>'
        for i, (t, d) in enumerate(items, 1)
    )
    return f'<div class="vs-flow">{rows}</div>'


# ---------------------------------------------------------------- form state across pages
# Each wizard step draws only its own widgets. Streamlit forgets the value of a widget
# that is not drawn, so at the top of every run we write every form value back into
# session_state; that keeps them while the nurse moves between steps and pages.
BLANK_FORM = form_state(test_cases.make_inputs())
FORM_KEYS = list(BLANK_FORM)


def keep_form_values():
    if "form_ready" not in st.session_state:
        st.session_state.update(BLANK_FORM)
        st.session_state["form_ready"] = True
        st.session_state["step"] = 0
    else:
        for key in FORM_KEYS:
            st.session_state[key] = st.session_state[key]


def inputs_from_state():
    """The inverse of form_state(): the `inputs` dict that validate()/build_row() expect."""
    s = st.session_state
    inputs = {
        "age": s["age"], "gender": s["gender"], "bmi_highest": s["bmi"],
        "weight_kg": s["weight"], "height_cm": s["height"],
        "elective_surgery": bool(s["elective"]), "ventilated": bool(s["ventilated"]),
        "spo2_lowest": s["spo2_lo"],
        "gcs_eye": s["gcs_eye"], "gcs_verbal": s["gcs_verbal"], "gcs_motor": s["gcs_motor"],
        "history": {column: bool(s[f"hx_{column}"]) for column in HISTORY.values()},
    }
    for vital in VITAL_KEYS:
        inputs[f"{vital}_highest"] = s[f"{vital}_hi"]
        inputs[f"{vital}_lowest"] = s[f"{vital}_lo"]
    inputs["nursing"] = {
        "feels": s["nx_feels"], "complaint": s["nx_complaint"] or "",
        "symptoms": list(s["nx_symptoms"]), "pain": s["nx_pain"], "skin": s["nx_skin"],
        "cap_refill": s["nx_cap"], "family_history": list(s["nx_family"]),
    }
    return inputs


def go_step(step):
    st.session_state["step"] = step
    st.session_state["step_error"] = None
    st.session_state["errors"] = []


def next_step():
    """Next button: step 1 needs a valid adult age before moving on."""
    step = st.session_state["step"]
    age = st.session_state["age"]
    if step == 0 and (age is None or age < MIN_AGE):
        st.session_state["step_error"] = (
            "Age is required." if age is None
            else f"VitalSense is for adults only: age must be {MIN_AGE} or older."
        )
        return
    go_step(min(step + 1, len(WIZARD) - 1))


def load_demo(inputs):
    """Demo button: fill the whole form and jump to the Review step."""
    fill_form(inputs)
    go_step(len(WIZARD) - 1)


def new_patient():
    """Blank form, back to step 1. A new patient also gets a new baseline."""
    fill_form(test_cases.make_inputs())
    st.session_state.pop("baseline", None)
    go_step(0)


# ---------------------------------------------------------------- the prediction
def run_assessment():
    """Same logic as test_cases.py: validate -> build_row -> predict_proba -> risk_band.
    Returns the list of errors (empty = success, result saved as "current")."""
    inputs = inputs_from_state()
    errors = validate(inputs)
    pain = inputs["nursing"]["pain"]
    if pain is not None and not 0 <= pain <= 10:
        errors.append(f"Pain score must be between 0 and 10 (entered {pain:g}).")
    if errors:
        st.session_state["errors"] = errors
        return errors
    st.session_state["errors"] = []
    row = build_row(inputs, feature_columns)
    risk = float(pipeline.predict_proba(row)[0, death_index])
    patient = {c: (None if pd.isna(v) else v) for c, v in row.iloc[0].items()}
    now = datetime.now()
    band = risk_band(risk, threshold)
    combined = rules.full_assessment(patient, inputs["nursing"], band)
    st.session_state["assessment_count"] = st.session_state.get("assessment_count", 0) + 1
    st.session_state["current"] = {
        "id": st.session_state["assessment_count"],
        "risk": risk,
        "band": band,
        "at_risk": risk >= threshold,
        "patient": patient,
        "inputs": inputs,
        "table": rules.vital_signs_table(patient),
        "flags": combined["flags"],
        "notes": combined["notes"],
        "priorities": combined["priorities"],
        "watch": combined["watch"],
        "diagnoses": combined["diagnoses"],
        "alert": combined["alert"],
        "time": now.strftime("%H:%M:%S"),
        "stamp": now.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return []


CHECKS = [("heartrate", "heart rate"), ("resprate", "respiratory rate"), ("temp", "temperature"),
          ("sysbp", "systolic BP"), ("diasbp", "diastolic BP"), ("spo2", "SpO2")]
MIN_CHECKS = 4  # fewer measured checks than this: the risk rests mostly on filled-in values


def missing_checks(inputs):
    """Which of the 7 bedside checks (6 vitals + complete GCS) have no reading."""
    missing = []
    for key, name in CHECKS:
        values = [inputs.get(f"{key}_highest"), inputs.get(f"{key}_lowest")]
        if all(v is None for v in values):
            missing.append(name)
    if any(inputs[k] is None for k in ("gcs_eye", "gcs_verbal", "gcs_motor")):
        missing.append("GCS")
    return missing


def completeness_note(inputs):
    """Amber note listing blank checks; None when everything was measured."""
    missing = missing_checks(inputs)
    if not missing:
        return None
    done = len(CHECKS) + 1 - len(missing)
    return (f"{done} of {len(CHECKS) + 1} bedside checks entered. Not measured: "
            f"{', '.join(missing)}. Blank readings are filled with typical values from the "
            "training data, so the risk is less reliable. Measure them if you can.")


def verdict_for(result):
    """One-line status at the top of Results: (style, title, reason)."""
    if len(CHECKS) + 1 - len(missing_checks(result["inputs"])) < MIN_CHECKS:
        return ("watch", "Not enough data",
                "Too few vital signs were entered for a reliable risk. Enter more readings "
                "and assess again.")
    items = [item for group in result["flags"].values() for item in group]
    urgent = sum("(URGENT)" in item for item in items)
    warnings = len(items) - urgent
    band = result["band"]
    if band == "High" or urgent:
        bits = []
        if band == "High":
            bits.append("high risk of deterioration")
        if urgent:
            bits.append(f"{urgent} urgent finding{'s' if urgent != 1 else ''}")
        return ("act", "Act now",
                f"{' and '.join(bits).capitalize()}. Reassess now and escalate per protocol.")
    if band == "Moderate" or warnings or result.get("alert"):
        bits = []
        if band == "Moderate":
            bits.append("moderate risk")
        if warnings:
            bits.append(f"{warnings} warning finding{'s' if warnings != 1 else ''}")
        if result.get("alert"):
            bits.append("patient says they feel fine but the readings disagree")
        return ("watch", "Needs attention",
                f"{'; '.join(bits).capitalize()}. Monitor closely and recheck soon.")
    return ("stable", "Stable", "Low risk and no abnormal findings. Continue routine monitoring.")


def patient_line(inputs):
    parts = []
    if inputs["age"] is not None:
        parts.append(f"{inputs['age']:g} y")
    if inputs["gender"] in ("Male", "Female"):
        parts.append(inputs["gender"])
    if inputs["ventilated"]:
        parts.append("on ventilator")
    return " · ".join(parts) or "Patient"


def show_value(value, unit=""):
    return "<i>blank</i>" if value is None else f"{fmt_number(value)}{unit}"


# ================================================================ pages
TOUR_COOKIE = "vs_tour_done"
TOUR = [
    ("monitor_heart", "Welcome to VitalSense",
     "A bedside early warning tool for nurses. It turns your routine assessment into the "
     "patient's risk of critical deterioration, before the patient looks sick.",
     '<div class="tv-big">43.0%<span>High risk</span></div>'),
    ("stethoscope", "Assess in 6 quick steps",
     "One small screen at a time, made for your phone. Blank boxes are fine: "
     "VitalSense fills missing readings safely.",
     '<div class="tv-chips"><span>1 Patient</span><span>2 Vital signs</span><span>3 Neuro</span>'
     "<span>4 Nursing check</span><span>5 History</span><span>6 Review</span></div>"),
    ("analytics", "Read the result in one line",
     "A status at the top tells you what to do, then the risk %, abnormal findings, "
     "what to watch for and how to prevent it.",
     '<div class="tv-status"><span style="background:#b42318;">Act now</span>'
     '<span style="background:#8a6100;">Needs attention</span>'
     '<span style="background:#067647;">Stable</span></div>'),
    ("verified_user", "You decide",
     "VitalSense supports your judgment; it never replaces it. Adults 18+ only. "
     "Physician orders and your facility's protocol always come first.",
     '<div class="tv-check">&#10003; Assess &nbsp; &#10003; Decide &nbsp; &#10003; Re-check</div>'),
]
FEATURES = [
    ("insights", "Predicts the risk",
     "An AI model trained on 91,543 adult ICU stays gives a probability of critical "
     "deterioration, not just a yes or no."),
    ("record_voice_over", "Catches what patients don't say",
     '"I feel fine" with a BP of 160/100? VitalSense raises an alert when the patient\'s '
     "words and the vital signs disagree."),
    ("shield", "Tells you what to prevent",
     "Each warning names the complication to watch for, such as stroke, shock or sepsis, "
     "and suggested nursing actions."),
]


def tour_seen():
    """True when this browser finished or skipped the tour before (a cookie), or
    this session already did."""
    if st.session_state.get("tour_done"):
        return True
    if st.session_state.get("tour_replay"):
        return False
    try:
        return st.context.cookies.get(TOUR_COOKIE) == "1"
    except Exception:  # noqa: BLE001 - no cookies in tests or old browsers
        return False


def finish_tour():
    st.session_state["tour_done"] = True
    st.session_state["tour_replay"] = False
    st.session_state["tour_card"] = 0


def tour_move(delta):
    st.session_state["tour_card"] = st.session_state.get("tour_card", 0) + delta


def replay_tour():
    st.session_state["tour_done"] = False
    st.session_state["tour_replay"] = True
    st.session_state["tour_card"] = 0


def remember_tour():
    """Write the cookie so the tour is not shown again in this browser (1 year)."""
    with st.container(key="vsjs_cookie"):
        st.iframe(
        "<script>window.parent.document.cookie = "
        f"'{TOUR_COOKIE}=1; max-age=31536000; path=/; SameSite=Lax';</script>",
        height=1,
    )


def show_tour():
    card = st.session_state.get("tour_card", 0)
    icon, title, text, visual = TOUR[card]
    scroll_to_top(f"tour-{card}")
    dots = "".join(f'<i class="{"on" if i == card else ""}"></i>' for i in range(len(TOUR)))
    with st.container(key="tourrow_skip"):
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown('<div class="vs-bar" style="border:none;margin:0;"><div class="brand">'
                        f"{LOGO_SVG}Vital<span>Sense</span></div></div>", unsafe_allow_html=True)
        with c2:
            st.button("Skip", type="tertiary", on_click=finish_tour, key="tour_skip")
    st.markdown(
        f'<div class="vs-tour"><div class="tv-icon"><span class="material-symbols-rounded">'
        f"{icon}</span></div>"
        f'<div class="tv-step">{card + 1} of {len(TOUR)}</div>'
        f"<h2>{html.escape(title)}</h2><p>{html.escape(text)}</p>"
        f'<div class="tv-visual">{visual}</div>'
        f'<div class="tv-dots">{dots}</div></div>',
        unsafe_allow_html=True,
    )
    last = card == len(TOUR) - 1
    with st.container(key="navrow"):
        c1, c2 = st.columns(2)
        with c1:
            st.button("Back", icon=":material/arrow_back:", width="stretch", disabled=card == 0,
                      on_click=tour_move, args=(-1,), key="tour_back")
        with c2:
            if last:
                st.button("Get started", icon=":material/arrow_forward:", type="primary",
                          width="stretch", on_click=finish_tour, key="tour_start")
            else:
                st.button("Next", icon=":material/arrow_forward:", type="primary",
                          width="stretch", on_click=tour_move, args=(1,), key="tour_next")


def page_home():
    if not tour_seen():
        show_tour()
        return
    remember_tour()

    # ---- hero
    st.markdown(
        '<div class="vs-hero"><div class="kicker">Bedside early warning for nurses</div>'
        f'<h1><span class="vs-logo-big">{LOGO_SVG}</span>VitalSense</h1>'
        "<p>Spot patient deterioration before it happens. Enter the bedside assessment on your "
        "phone and see the risk, what to watch for, and how to prevent it.</p>"
        '<div class="vs-stats"><div><b>91,543</b><span>ICU stays learned</span></div>'
        "<div><b>0.865</b><span>ROC-AUC</span></div>"
        "<div><b>83%</b><span>deaths caught</span></div></div></div>",
        unsafe_allow_html=True,
    )
    if st.button("Start new assessment", type="primary", icon=":material/stethoscope:",
                 width="stretch"):
        new_patient()
        st.switch_page(PAGE_ASSESS)

    result = st.session_state.get("current")
    if result is not None:
        style, title, _ = verdict_for(result)
        with st.container(border=True):
            st.markdown(f"**Last assessment** · {html.escape(patient_line(result['inputs']))} · "
                        f"{result['time']}")
            st.markdown(f"{title}: **{result['risk']:.1%}** ({result['band']} risk)")
            if st.button("Open results", icon=":material/arrow_forward:", width="stretch"):
                st.switch_page(PAGE_RESULTS)

    # ---- the story
    st.markdown(
        '<div class="vs-story"><div class="q">&ldquo;She said she was okay, no dizziness. '
        "Her BP was 160/100. Later she had a stroke.&rdquo;</div>"
        '<div class="who">A staff nurse, describing the case that inspired VitalSense</div></div>',
        unsafe_allow_html=True,
    )

    # ---- features
    section_label("What VitalSense does")
    st.markdown('<div class="vs-features">' + "".join(
        f'<div class="vs-feature"><span class="material-symbols-rounded">{icon}</span>'
        f"<b>{html.escape(t)}</b><div>{html.escape(d)}</div></div>"
        for icon, t, d in FEATURES) + "</div>", unsafe_allow_html=True)

    # ---- how it works
    section_label("How a bedside check works")
    st.markdown(flow_html([
        ("Assess", "Enter vital signs, GCS, history and your nursing check. About 2 minutes."),
        ("See the risk", "The AI gives a probability of deterioration; the rules flag abnormal findings."),
        ("Act and prevent", "See what to watch for, how to prevent it, and suggested nursing priorities."),
        ("Re-check", "Save a baseline, reassess after interventions, and compare."),
    ]), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("See the architecture", icon=":material/account_tree:", width="stretch"):
            st.switch_page(PAGE_HOW)
    with c2:
        if st.button("About the AI", icon=":material/model_training:", width="stretch"):
            st.switch_page(PAGE_ABOUT)

    # ---- who it's for
    section_label("Who it is for")
    st.markdown(
        '<div class="vs-who"><div><span class="material-symbols-rounded">medical_services</span>'
        "<b>Ward and ICU nurses</b><div>Quick checks at the bedside, on a phone.</div></div>"
        '<div><span class="material-symbols-rounded">school</span><b>Nursing students</b>'
        "<div>Practice ADPIE with real-world ranges and care plans.</div></div>"
        '<div><span class="material-symbols-rounded">person</span><b>Adult patients (18+)</b>'
        "<div>The training data has no children.</div></div></div>",
        unsafe_allow_html=True,
    )

    # ---- demos
    section_label("Try a demo patient")
    st.caption("Fills the form with sample values and opens the Review step.")
    for i, (label, icon, inputs) in enumerate(DEMOS):
        if st.button(label, icon=f":material/{icon}:", width="stretch", key=f"home_demo_{i}"):
            load_demo(inputs)
            st.switch_page(PAGE_ASSESS)

    st.button("Replay the welcome tour", type="tertiary", icon=":material/replay:",
              on_click=replay_tour)
    st.markdown('<div class="vs-foot">VitalSense · BSIT final project, St. Anthony\'s College, '
                "Antique · Predicting Probabilities</div>", unsafe_allow_html=True)
    page_footer()


def step_has_data(i):
    """True when wizard step i has at least one entry (so its chip can show a tick)."""
    s = st.session_state
    if i == 0:
        return s["age"] is not None
    if i == 1:
        return any(s[f"{v}_{w}"] is not None for v in VITAL_KEYS for w in ("hi", "lo")) \
            or s["spo2_lo"] is not None
    if i == 2:
        return any(s[k] is not None for k in ("gcs_eye", "gcs_verbal", "gcs_motor"))
    if i == 3:
        return (s["nx_feels"] != "Not asked" or bool(s["nx_symptoms"]) or s["nx_pain"] is not None
                or s["nx_skin"] != "Not assessed" or s["nx_cap"] != "Not assessed"
                or bool(s["nx_complaint"]))
    return True  # History: "none ticked" is a valid answer


def wizard_header(step):
    chips = []
    for i, (name, _) in enumerate(WIZARD):
        if i == step:
            chips.append(f'<span class="vs-chip now">{i + 1}. {html.escape(name)}</span>')
        elif i < step and step_has_data(i):
            chips.append(f'<span class="vs-chip done">&#10003; {html.escape(name)}</span>')
        else:
            chips.append(f'<span class="vs-chip">{i + 1}. {html.escape(name)}</span>')
    chips = "".join(chips)
    st.markdown(f'<div class="vs-wiz">{chips}</div>', unsafe_allow_html=True)
    st.progress((step + 1) / len(WIZARD), text=f"Step {step + 1} of {len(WIZARD)}")
    name, help_text = WIZARD[step]
    st.markdown(f'<div class="vs-steptitle">{html.escape(name)}</div>'
                f'<div class="vs-stephelp">{html.escape(help_text)}</div>',
                unsafe_allow_html=True)


WEIGHT_RANGE = (20, 300)   # kg, possible adult values
HEIGHT_RANGE = (100, 250)  # cm


def bmi_from(weight, height):
    """BMI = weight (kg) / height (m) squared, rounded to 0.1. None if either is blank
    or impossible."""
    if weight is None or height is None:
        return None
    if not (WEIGHT_RANGE[0] <= weight <= WEIGHT_RANGE[1]
            and HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]):
        return None
    return round(weight / (height / 100) ** 2, 1)


def update_bmi():
    """Weight/height callback: the model's BMI input is always calculated, never typed."""
    st.session_state["bmi"] = bmi_from(st.session_state["weight"], st.session_state["height"])


def bmi_category(bmi):
    """WHO adult BMI categories."""
    if bmi < 18.5:
        return "Underweight", rules.WARNING
    if bmi < 25:
        return "Normal", rules.NORMAL
    if bmi < 30:
        return "Overweight", rules.WARNING
    return "Obese", rules.WARNING


def bmi_line():
    weight, height, bmi = (st.session_state[k] for k in ("weight", "height", "bmi"))
    bad = [f"{name} {fmt_number(v)} is not possible ({lo}-{hi})"
           for name, v, (lo, hi) in (("Weight", weight, WEIGHT_RANGE), ("Height", height, HEIGHT_RANGE))
           if v is not None and not lo <= v <= hi]
    if bad:
        word, ink, background, border = STATUS_STYLE[rules.URGENT]
        text = f"<b style='color:{ink};'>Check entry</b> " + "; ".join(bad)
    elif bmi is None:
        st.caption("BMI is calculated from weight and height. Leave both blank if not measured.")
        return
    else:
        name, level = bmi_category(bmi)
        word, ink, background, border = STATUS_STYLE[level]
        source = "" if weight is not None else " (from the demo patient)"
        text = f"BMI <b>{fmt_number(bmi)}</b> kg/m2{source} · <b style='color:{ink};'>{name}</b>"
    st.markdown(f'<div class="vs-lives"><span class="vs-live" style="background:{background};'
                f'border-color:{border};">{text}</span></div>', unsafe_allow_html=True)
    st.caption("Normal BMI is 18.5-24.9. Calculated as weight (kg) / height (m) squared.")


def step_patient():
    st.number_input("Age (years) *", min_value=None, max_value=None, step=1.0, format="%.0f",
                    key="age", placeholder="required", help="Required. Adults only: 18 or older.")
    st.radio("Gender", ["Not recorded", "Male", "Female"], key="gender", horizontal=True)
    st.markdown('<div class="vs-vital">Body size</div>', unsafe_allow_html=True)
    with st.container(key="pair_body"):
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("Weight (kg)", min_value=None, max_value=None, step=0.5,
                            format="%.1f", key="weight", placeholder="blank", on_change=update_bmi)
        with c2:
            st.number_input("Height (cm)", min_value=None, max_value=None, step=1.0,
                            format="%.0f", key="height", placeholder="blank", on_change=update_bmi)
    bmi_line()
    st.toggle("Admitted for elective surgery", key="elective")
    st.toggle("On ventilator", key="ventilated")
    st.caption("On a ventilator the machine sets the breathing rate, so the respiratory rate "
               "is read with caution.")


NORMAL_TEXT = {
    "heartrate": "Normal 60-100",
    "resprate": "Normal 12-20",
    "temp": "Normal 36.1-38.0",
    "sysbp": "Normal 100-119 · high readings: see the AHA chart below",
    "diasbp": "Normal 60-79 · high readings: see the AHA chart below",
    "spo2": "Normal 95-100",
}


def reading_badge(vital, which, value):
    """Live badge for one typed reading: Normal / Warning / URGENT, or the AHA
    category for a high blood pressure. Same rules as the Results screen."""
    level = rules.classify_vital(vital, value)
    word, ink, background, border = STATUS_STYLE[level]
    detail = ""
    if vital in rules.BP_VITALS and value >= rules.VITALS[vital]["normal"][0]:
        category = rules.bp_reading_category(vital, value)
        if category == rules.ELEVATED_BP:
            word, ink, background, border = NOTE_STYLE
            word = "Elevated"
        elif category > rules.NORMAL_BP:
            detail = f" · AHA {rules.BP_CATEGORIES[category][0]}"
    elif vital in rules.BP_VITALS and level != rules.NORMAL:
        detail = " · low"
    return (f'<span class="vs-live" style="background:{background};border-color:{border};">'
            f'<b style="color:{ink};">{word}</b> {which} {fmt_number(value)}{detail}</span>')


def live_status(vital, keys):
    """Badges under a vital for every value typed so far (nothing if blank)."""
    parts = []
    for key, which in keys:
        value = st.session_state.get(key)
        if value is None:
            continue
        low, high = LIMITS[vital][:2]
        if low <= value <= high:
            parts.append(reading_badge(vital, which, value))
        else:
            word, ink, background, border = STATUS_STYLE[rules.URGENT]
            parts.append(
                f'<span class="vs-live" style="background:{background};border-color:{border};">'
                f'<b style="color:{ink};">Check entry</b> {which} {fmt_number(value)} is not '
                f"possible ({low}-{high})</span>")
    if parts:
        st.markdown('<div class="vs-lives">' + "".join(parts) + "</div>", unsafe_allow_html=True)


# The American Heart Association blood pressure chart, rebuilt as a table.
# (category, systolic, joiner, diastolic, background, text colour)
AHA_ROWS = [
    ("Normal", "less than 120", "and", "less than 80", "#7cb342", "#ffffff"),
    ("Elevated", "120-129", "and", "less than 80", "#fdd835", "#1f2933"),
    ("High BP Stage 1", "130-139", "or", "80-89", "#fb8c00", "#ffffff"),
    ("High BP Stage 2", "140 or higher", "or", "90 or higher", "#e64a19", "#ffffff"),
    ("Hypertensive crisis<br><small>consult the physician immediately</small>",
     "higher than 180", "and/or", "higher than 120", "#8e1b1b", "#ffffff"),
]


def aha_chart(category=None):
    """AHA BP categories table; the row for `category` is marked 'This patient'."""
    rows = []
    for i, (name, systolic, joiner, diastolic, bg, ink) in enumerate(AHA_ROWS):
        mark = ' class="now"' if i == category else ""
        tag = '<span class="aha-you">This patient</span>' if i == category else ""
        rows.append(
            f'<tr{mark} style="background:{bg};color:{ink};"><td class="aha-name">{name}{tag}</td>'
            f"<td>{systolic}</td><td class=\"aha-join\">{joiner}</td><td>{diastolic}</td></tr>"
        )
    return (
        f'<table class="vs-aha{" has-now" if category is not None else ""}"><thead><tr><th>Blood pressure category</th><th>Systolic<br>'
        '<small>upper number</small></th><th></th><th>Diastolic<br><small>lower number</small>'
        "</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        '<div class="aha-src">Source: American Heart Association. The category is based on the '
        "higher of the two numbers when systolic and diastolic fall into different categories.</div>"
    )


def bp_summary():
    """'BP 160/100: AHA High BP Stage 2' once both highest readings are typed.
    The overall AHA category is the higher of the systolic and diastolic ones."""
    sys_hi, dia_hi = st.session_state.get("sysbp_hi"), st.session_state.get("diasbp_hi")
    if sys_hi is None or dia_hi is None:
        with st.expander("AHA blood pressure chart", icon=":material/table_chart:"):
            st.markdown(aha_chart(), unsafe_allow_html=True)
        return
    category = max(rules.bp_reading_category("sysbp", sys_hi),
                   rules.bp_reading_category("diasbp", dia_hi))
    name, level = rules.BP_CATEGORIES[category]
    word, ink, background, border = (NOTE_STYLE if category == rules.ELEVATED_BP
                                     else STATUS_STYLE[level])
    extra = f" - {rules.CRISIS_ADVICE}" if category == rules.CRISIS else ""
    st.markdown(
        f'<div class="vs-flag" style="background:{background};border-color:{border};">'
        f'<span class="vs-pill" style="background:{ink};">AHA</span>'
        f"<span>Blood pressure <b>{fmt_number(sys_hi)}/{fmt_number(dia_hi)}</b>: "
        f"<b>{name}</b>{extra}</span></div>",
        unsafe_allow_html=True,
    )
    with st.expander("AHA blood pressure chart", icon=":material/table_chart:", expanded=True):
        st.markdown(aha_chart(category), unsafe_allow_html=True)


VITAL_ICONS = {
    "heartrate": "favorite", "resprate": "pulmonology", "temp": "thermometer",
    "sysbp": "blood_pressure", "diasbp": "blood_pressure", "spo2": "spo2",
}


def vital_level(vital, keys):
    """Worst status of the readings typed so far: None (nothing typed), normal,
    warning or urgent. An impossible number counts as urgent (it needs fixing)."""
    worst = None
    for key in keys:
        value = st.session_state.get(key)
        if value is None:
            continue
        low, high = LIMITS[vital][:2]
        level = rules.classify_vital(vital, value) if low <= value <= high else rules.URGENT
        if SEVERITY_RANK[level] > SEVERITY_RANK[worst]:
            worst = level
    return worst


def vital_card_open(vital, label, unit, keys):
    """A card per vital. Its key carries the status, so CSS colours the card
    green / amber / red as soon as a number is typed."""
    level = vital_level(vital, keys) or "empty"
    box = st.container(key=f"vcard_{vital}_{level}")
    with box:
        st.markdown(
            f'<div class="vs-vhead"><span class="material-symbols-rounded vs-vicon">'
            f'{VITAL_ICONS[vital]}</span><div><div class="vs-vital">{label} ({unit})</div>'
            f'<div class="vs-normal">{html.escape(NORMAL_TEXT[vital])}</div></div></div>',
            unsafe_allow_html=True)
    return box


def step_vitals():
    for key, label, unit, step, fmt in VITAL_ROWS:
        low, high = LIMITS[key][:2]
        keys = [f"{key}_hi", f"{key}_lo"]
        with vital_card_open(key, label, unit, keys):
            with st.container(key=f"pair_{key}"):
                c1, c2 = st.columns(2)
                with c1:
                    number("Highest", f"{key}_hi", low, high, step, fmt, show_help=False)
                with c2:
                    number("Lowest", f"{key}_lo", low, high, step, fmt, show_help=False)
            live_status(key, [(f"{key}_hi", "highest"), (f"{key}_lo", "lowest")])
        if key == "diasbp":
            bp_summary()
    with vital_card_open("spo2", "Oxygen saturation", "%", ["spo2_lo"]):
        number("Lowest SpO2", "spo2_lo", *LIMITS["spo2"][:2], show_help=False)
        live_status("spo2", [("spo2_lo", "lowest")])
    st.caption("If only one reading is entered, it is used as both highest and lowest. "
               "Ranges follow the same rules as the Results screen (adult, AHA for blood pressure).")


def step_neuro():
    st.selectbox("Eye opening (1-4)", list(GCS_EYE), format_func=GCS_EYE.get, key="gcs_eye")
    st.selectbox("Verbal response (1-5)", list(GCS_VERBAL), format_func=GCS_VERBAL.get,
                 key="gcs_verbal")
    st.selectbox("Motor response (1-6)", list(GCS_MOTOR), format_func=GCS_MOTOR.get,
                 key="gcs_motor")
    parts = [st.session_state[k] for k in ("gcs_eye", "gcs_verbal", "gcs_motor")]
    if all(p is not None for p in parts):
        st.markdown(f'<div class="vs-gcs">GCS total: {sum(parts)} / 15</div>',
                    unsafe_allow_html=True)
    else:
        st.caption("GCS total: incomplete (select all three parts).")


def step_nursing():
    st.radio("How does the patient say they feel?", rules.FEELS_OPTIONS, key="nx_feels")
    st.text_input("Patient's own words (optional)", key="nx_complaint",
                  placeholder='e.g. "I\'m okay, just tired"')
    st.multiselect("Symptoms the patient reports or you observe", rules.SYMPTOM_OPTIONS,
                   key="nx_symptoms", placeholder="None")
    st.number_input("Pain score (0-10)", min_value=None, max_value=None, step=1.0, format="%.0f",
                    key="nx_pain", placeholder="blank",
                    help="0 = no pain, 10 = worst pain. Leave blank if not assessed.")
    st.selectbox("Skin colour / temperature", rules.SKIN_OPTIONS, key="nx_skin")
    st.selectbox("Capillary refill", rules.CAP_REFILL_OPTIONS, key="nx_cap")


def step_history():
    st.markdown("**Medical history**")
    columns = list(HISTORY.items())
    with st.container(key="pair_history"):
        c1, c2 = st.columns(2)
        for i, (label, column) in enumerate(columns):
            with (c1 if i % 2 == 0 else c2):
                st.checkbox(label, key=f"hx_{column}")
    st.multiselect("Family history (parents / siblings)", rules.FAMILY_HISTORY_OPTIONS,
                   key="nx_family", placeholder="None")


def review_card(title, step, lines):
    with st.container(key=f"review_{step}"):
        st.markdown(
            f'<div class="vs-review"><div class="rt">{html.escape(title)}</div>'
            f'<div class="rv">{"<br>".join(lines)}</div></div>',
            unsafe_allow_html=True,
        )
        st.button(f"Edit {title[0].lower() + title[1:]}", key=f"edit_{step}", icon=":material/edit:",
                  on_click=go_step, args=(step,), type="tertiary")


def step_review():
    inputs = inputs_from_state()
    note = completeness_note(inputs)
    if note:
        st.warning(note, icon=":material/info:")
    review_card("Patient", 0, [
        f"Age {show_value(inputs['age'])} · {html.escape(inputs['gender'])} · "
        f"BMI {show_value(inputs['bmi_highest'])}"
        + (f" ({fmt_number(st.session_state['weight'])} kg, {fmt_number(st.session_state['height'])} cm)"
           if st.session_state["weight"] is not None and st.session_state["height"] is not None else ""),
        f"Elective surgery: {'Yes' if inputs['elective_surgery'] else 'No'} · "
        f"Ventilator: {'Yes' if inputs['ventilated'] else 'No'}",
    ])
    vital_lines = []
    for key, label, unit, _, _ in VITAL_ROWS:
        hi, lo = inputs[f"{key}_highest"], inputs[f"{key}_lowest"]
        if hi is None and lo is None:
            vital_lines.append(f"{label}: <i>blank</i>")
        elif hi is None or lo is None or hi == lo:
            vital_lines.append(f"{label}: {fmt_number(hi if hi is not None else lo)} {unit}")
        else:
            vital_lines.append(f"{label}: {fmt_number(lo)}–{fmt_number(hi)} {unit}")
    vital_lines.append(f"Lowest SpO2: {show_value(inputs['spo2_lowest'], ' %')}")
    review_card("Vital signs", 1, vital_lines)
    gcs = [inputs["gcs_eye"], inputs["gcs_verbal"], inputs["gcs_motor"]]
    total = f"{sum(gcs)} / 15" if all(p is not None for p in gcs) else "<i>incomplete</i>"
    review_card("Neuro (GCS)", 2, [
        f"E{gcs[0] or '-'} V{gcs[1] or '-'} M{gcs[2] or '-'} · total {total}"])
    nx = inputs["nursing"]
    review_card("Nursing check", 3, [
        f"Says: {html.escape(nx['feels'])}"
        + (f' – "{html.escape(nx["complaint"])}"' if nx["complaint"] else ""),
        f"Symptoms: {html.escape(', '.join(nx['symptoms'])) or 'none'}",
        f"Pain: {show_value(nx['pain'], '/10')} · Skin: {html.escape(nx['skin'])} · "
        f"Cap refill: {html.escape(nx['cap_refill'])}",
    ])
    ticked = [label for label, column in HISTORY.items() if inputs["history"][column]]
    review_card("History", 4, [
        f"Medical: {html.escape(', '.join(ticked)) or 'none ticked'}",
        f"Family: {html.escape(', '.join(nx['family_history'])) or 'none'}",
    ])


def page_assess():
    brand_bar("New assessment")
    step = st.session_state["step"]
    scroll_to_top(f"assess-{step}")
    # The invisible characters make it a new expander on each step, so it starts closed.
    with st.expander("Load a demo patient" + "\u200b" * step, icon=":material/science:"):
        for i, (label, icon, inputs) in enumerate(DEMOS):
            st.button(label, icon=f":material/{icon}:", width="stretch", key=f"assess_demo_{i}",
                      on_click=load_demo, args=(inputs,))
        st.button("Clear form (new patient)", icon=":material/restart_alt:", width="stretch",
                  on_click=new_patient)

    wizard_header(step)
    with st.container(key="card_step" if step != 1 else "plain_step"):
        [step_patient, step_vitals, step_neuro, step_nursing, step_history, step_review][step]()

    if st.session_state.get("step_error"):
        st.error(st.session_state["step_error"])
    for message in st.session_state.get("errors", []) if step == len(WIZARD) - 1 else []:
        st.error(message)

    last = len(WIZARD) - 1
    with st.container(key="navrow"):
        c1, c2 = st.columns(2)
        with c1:
            st.button("Back", icon=":material/arrow_back:", width="stretch",
                      disabled=step == 0, on_click=go_step, args=(max(step - 1, 0),))
        with c2:
            if step < last:
                st.button("Next", icon=":material/arrow_forward:", type="primary",
                          width="stretch", on_click=next_step)
            elif st.button("Assess patient", icon=":material/stethoscope:", type="primary",
                           width="stretch", key="assess"):
                if not run_assessment():
                    st.switch_page(PAGE_RESULTS)
                st.rerun()
    if step < last:
        st.button("Skip to review", type="tertiary", icon=":material/fact_check:",
                  on_click=go_step, args=(last,))
    page_footer()


def page_results():
    brand_bar("Results")
    result = st.session_state.get("current")
    scroll_to_top(f"results-{result['id'] if result else 0}")
    if result is None:
        st.markdown('<div class="vs-info">No assessment yet. Start an assessment or load a demo '
                    "patient first.</div>", unsafe_allow_html=True)
        if st.button("Start new assessment", type="primary", icon=":material/stethoscope:",
                     width="stretch"):
            new_patient()
            st.switch_page(PAGE_ASSESS)
        return

    risk, band = result["risk"], result["band"]
    ink, background = BAND_STYLE[band]
    style, title, reason = verdict_for(result)
    colour = VERDICT_STYLE[style][0]
    st.markdown(f'<div class="vs-meta">{html.escape(patient_line(result["inputs"]))} · '
                f'assessed {result["time"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="vs-verdict" style="background:{colour};">'
                f'<div class="vt">{html.escape(title)}</div>'
                f'<div class="vd">{html.escape(reason)}</div></div>', unsafe_allow_html=True)
    if result.get("alert"):
        st.markdown('<div class="vs-alert"><b>Patient feels fine, but the data disagrees.</b> '
                    f'{html.escape(result["alert"])}</div>', unsafe_allow_html=True)
    note = completeness_note(result["inputs"])
    if note:
        st.warning(note, icon=":material/info:")

    with st.container(key="card_results"):
        st.markdown('<div class="risk-for" style="margin-top:0;">Risk of critical deterioration '
                    "during this hospital stay</div>", unsafe_allow_html=True)
        alarm = "At or above the alarm threshold" if result["at_risk"] else "Below the alarm threshold"
        count = round(risk * 100)
        st.markdown(
            f'<div class="risk-box" style="background:{background};border-left-color:{ink};">'
            f'<div class="risk-value" style="color:{ink};">{risk:.1%}</div>'
            f'<div><div class="risk-word" style="color:{ink};">{band} risk</div>'
            f'<div class="risk-label">Out of 100 patients with similar findings, about '
            f"<b>{count if count >= 1 else 'fewer than 1'}</b> died in the hospital. "
            f"<b>{alarm} ({threshold:.0%}).</b></div></div></div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(risk_gauge(risk, threshold), width="stretch",
                        config={"displayModeBar": False, "staticPlot": True})
        st.markdown(gauge_legend(threshold), unsafe_allow_html=True)
        if risk * 100 > GAUGE_MAX:
            st.caption(f"The gauge stops at {GAUGE_MAX}%; the number above is the true value.")
        st.caption(f"{risk / train_rate:.1f}x the average risk of {train_rate:.1%} "
                   f"(death rate among the {MIN_AGE}+ training patients).")

    section_label("Vital signs")
    st.markdown(vital_tiles(result["patient"]), unsafe_allow_html=True)

    n_flags = sum(len(v) for v in result["flags"].values())
    tabs = st.tabs([f"Findings ({n_flags})", f"Nursing dx ({len(result['diagnoses'])})",
                    f"Prevent ({len(result['watch'])})", "Plan"])
    with tabs[0]:
        if result["notes"]:
            st.markdown(note_badges(result["notes"]), unsafe_allow_html=True)
        if not result["flags"]:
            st.markdown('<div class="vs-flag" style="background:#ecfdf3;border-color:#abefc6;">'
                        '<span class="vs-pill" style="background:#067647;">Normal</span>'
                        "<span>No abnormal findings.</span></div>", unsafe_allow_html=True)
        else:
            st.markdown(flag_badges(result["flags"]), unsafe_allow_html=True)
        with st.expander("Full vital signs table"):
            st.dataframe(result["table"], hide_index=True, width="stretch")
    with tabs[1]:
        if result["diagnoses"]:
            st.markdown('<div class="vs-watch"><ul>' + "".join(
                f"<li><b>{html.escape(d['label'])}</b>"
                + (f" related to {html.escape(', '.join(d['cues']))}" if d["cues"] else "")
                + "</li>" for d in result["diagnoses"]) + "</ul></div>", unsafe_allow_html=True)
            st.caption(rules.DIAGNOSIS_DISCLAIMER)
        else:
            st.markdown('<div class="vs-watch">No nursing diagnosis suggested by the findings.</div>',
                        unsafe_allow_html=True)
    with tabs[2]:
        if result["watch"]:
            blocks = []
            for item in result["watch"]:
                steps = rules.prevention_for(item)
                block = f'<div class="vs-prevent"><b>{html.escape(item)}</b>'
                if steps:
                    block += ('<div class="vs-prevent-by">Prevent by:</div><ul>'
                              + "".join(f"<li>{html.escape(x)}</li>" for x in steps) + "</ul>")
                blocks.append(block + "</div>")
            st.markdown('<div class="vs-watch">' + "".join(blocks) + "</div>",
                        unsafe_allow_html=True)
            st.caption(rules.WATCH_FOR_DISCLAIMER)
        else:
            st.markdown('<div class="vs-watch">No specific complication flagged by the vital '
                        "signs. Continue routine monitoring.</div>", unsafe_allow_html=True)
    with tabs[3]:
        if not result["priorities"]:
            st.write("None - continue routine monitoring.")
        else:
            st.caption(rules.PRIORITY_DISCLAIMER)
        for group, items in result["priorities"].items():
            with st.container(border=True):
                st.markdown(f"**{group}**")
                st.markdown("\n".join(f"- {item}" for item in items))

    section_label("Next")
    baseline = st.session_state.get("baseline")
    if baseline is not None and baseline["id"] == result["id"]:
        st.success("Saved as baseline. After interventions, tap Re-assess and update the vitals.",
                   icon=":material/bookmark:")
        st.plotly_chart(evaluation_chart(baseline, None, threshold), width="stretch",
                        config={"displayModeBar": False, "staticPlot": True},
                        key="baseline_chart")
    elif baseline is not None:
        st.caption(f"Baseline saved at {baseline['time']}: {baseline['risk']:.1%} "
                   f"({baseline['band']}). Tap Compare with baseline to see both bars.")
    with st.container(key="actions"):
        c1, c2 = st.columns(2)
        with c1:
            st.button("Save baseline", icon=":material/bookmark:", width="stretch",
                      on_click=save_baseline, key="save_baseline")
        with c2:
            if st.button("Re-assess", icon=":material/replay:", width="stretch", key="reassess"):
                go_step(1)
                st.switch_page(PAGE_ASSESS)
    if baseline is not None and baseline["id"] != result["id"]:
        if st.button("Compare with baseline", type="primary", icon=":material/compare_arrows:",
                     width="stretch"):
            st.switch_page(PAGE_COMPARE)
    st.download_button(
        "Download summary",
        data=summary_text(result, threshold, baseline),
        file_name=f"vitalsense_assessment_{result['stamp'].replace(':', '').replace(' ', '_')}.txt",
        mime="text/plain", icon=":material/download:", width="stretch",
    )
    if st.button("New patient", icon=":material/person_add:", width="stretch", type="tertiary"):
        new_patient()
        st.session_state.pop("current", None)
        st.switch_page(PAGE_ASSESS)
    page_footer()


def page_compare():
    brand_bar("Evaluation")
    scroll_to_top("compare")
    st.markdown('<div class="vs-steptitle">Did the interventions work?</div>'
                '<div class="vs-stephelp">Evaluation compares the saved baseline with the newest '
                "assessment of the same patient.</div>", unsafe_allow_html=True)
    baseline = st.session_state.get("baseline")
    result = st.session_state.get("current")
    view = evaluation_state(baseline, result)
    if view == "none":
        st.markdown(flow_html([
            ("Assess the patient", "Open Results after an assessment."),
            ("Save baseline", "Tap Save baseline on the Results screen."),
            ("Intervene, then re-assess", "Tap Re-assess, update the vitals and assess again."),
            ("Compare here", "The two risks appear side by side with Improved / Worsened."),
        ]), unsafe_allow_html=True)
        st.caption("Demo: load the unstable patient, assess, save baseline, then load "
                   "'Same patient after interventions' and assess.")
        if st.button("Go to results", icon=":material/arrow_forward:", width="stretch",
                     type="primary"):
            st.switch_page(PAGE_RESULTS if result is not None else PAGE_ASSESS)
        page_footer()
        return
    with st.container(key="evaluation"):
        if view == "compare":
            change = result["risk"] - baseline["risk"]
            verdict = evaluation_verdict(change)
            direction = "down" if change < 0 else "up"
            words = ("no meaningful change" if verdict == "Unchanged"
                     else f"risk went {direction} by {abs(change) * 100:.1f} percentage points")
            if baseline["inputs"] == result["inputs"]:
                words += " (same inputs as the baseline: change the vitals to compare)"
            eval_note(verdict, f"<b>{verdict}:</b> {words}. Baseline {baseline['risk']:.1%} "
                               f"({baseline['band']}) &rarr; now {result['risk']:.1%} ({result['band']}).")
            st.plotly_chart(evaluation_chart(baseline, result, threshold), width="stretch",
                            config={"displayModeBar": False, "staticPlot": True},
                            key="evaluation_chart")
        else:
            eval_note("teal", "Baseline saved. Re-assess after interventions to compare.")
            st.plotly_chart(evaluation_chart(baseline, None, threshold), width="stretch",
                            config={"displayModeBar": False, "staticPlot": True},
                            key="evaluation_chart")
    with st.container(key="actions"):
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Re-assess", icon=":material/replay:", width="stretch", key="cmp_reassess"):
                go_step(1)
                st.switch_page(PAGE_ASSESS)
        with c2:
            st.button("Clear baseline", icon=":material/close:", width="stretch",
                      on_click=clear_baseline)
    page_footer()


def page_how():
    brand_bar("How it works")
    st.markdown('<div class="vs-steptitle">From bedside to decision</div>'
                '<div class="vs-stephelp">VitalSense follows the nursing process (ADPIE). '
                "Two engines work side by side: an AI model and clinical rules.</div>",
                unsafe_allow_html=True)

    section_label("System architecture")
    st.markdown(
        '<div class="vs-arch">'
        '<div class="vs-node input"><div class="t">1. Bedside assessment (phone)</div>'
        '<div class="d">Profile, vital signs, GCS, medical history, and the nursing check '
        "(symptoms, pain, skin, capillary refill, family history).</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-lanes">'
        '<div class="vs-lane ai"><div class="lh">AI model</div>'
        '<div class="vs-node"><div class="t">27 inputs</div><div class="d">Vitals, GCS, '
        "profile and history in a fixed column order.</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node"><div class="t">Fill blanks</div><div class="d">Missing readings '
        "get the training median (SimpleImputer).</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node"><div class="t">Random Forest, calibrated</div><div class="d">'
        "Trained on 91,543 adult ICU stays (WiDS 2020).</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node out"><div class="t">Probability + band</div><div class="d">'
        f"Low / Moderate / High. Alarm at {threshold:.0%}.</div></div></div>"
        '<div class="vs-lane rules"><div class="lh">Clinical rules</div>'
        '<div class="vs-node"><div class="t">Normal ranges</div><div class="d">NEWS2-style '
        "vital ranges, AHA blood pressure, GCS.</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node"><div class="t">Nursing check</div><div class="d">Symptoms, '
        "pain, skin, refill, family history.</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node"><div class="t">"Feels fine" check</div><div class="d">Warns when '
        "the patient says okay but readings are abnormal.</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node out"><div class="t">Flags + care plan</div><div class="d">'
        "Findings, nursing diagnoses, watch for and prevent, priorities.</div></div></div>"
        "</div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node out"><div class="t">2. Results screen</div><div class="d">'
        "One-line status, risk %, vital tiles, findings, diagnoses, prevention, plan.</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node nurse"><div class="t">3. The nurse decides and acts</div>'
        '<div class="d">VitalSense never acts on its own. Physician orders and protocol come '
        "first.</div></div>"
        '<div class="vs-arrow">&#8595;</div>'
        '<div class="vs-node"><div class="t">4. Re-assess and compare</div><div class="d">'
        "Baseline vs now: Improved, Unchanged or Worsened. Then back to step 1.</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    section_label("ADPIE in the app")
    st.markdown(flow_html([
        ("Assessment", "The 6-step wizard: patient, vitals, neuro, nursing check, history, review."),
        ("Diagnosis", "Risk %, band, abnormal findings and suggested nursing diagnoses."),
        ("Planning", "What to watch for, how to prevent it, and nursing priorities."),
        ("Implementation", "Done by the nurse at the bedside, as ordered."),
        ("Evaluation", "Save a baseline, re-assess, and compare the two risks."),
    ]), unsafe_allow_html=True)
    if st.button("Start new assessment", type="primary", icon=":material/stethoscope:",
                 width="stretch", key="how_start"):
        new_patient()
        st.switch_page(PAGE_ASSESS)
    if st.button("Replay the welcome tour", type="tertiary", icon=":material/replay:",
                 key="how_tour"):
        replay_tour()
        st.switch_page(PAGE_HOME)
    page_footer()


def page_about():
    brand_bar("About the AI")
    st.markdown('<div class="vs-steptitle">How good is the model?</div>'
                '<div class="vs-stephelp">Tested on 18,309 patients the model never saw during '
                "training.</div>", unsafe_allow_html=True)
    metrics = [
        ("0.865", "ROC-AUC", "How well it ranks sicker patients higher"),
        ("83%", "Recall", "1,314 of 1,582 deaths flagged as High"),
        (f"{threshold:.0%}", "Alarm threshold", "Tuned for at least 80% recall"),
        ("0.060", "Brier score", "Calibration error (lower is better)"),
    ]
    st.markdown('<div class="vs-metrics">' + "".join(
        f'<div class="vs-metric"><div class="mv">{v}</div><div class="ml">{l}</div>'
        f'<div class="md">{d}</div></div>' for v, l, d in metrics) + "</div>",
        unsafe_allow_html=True)
    st.caption("Precision is 22%: most High alarms are patients who survive. For an early "
               "warning tool, missing a deteriorating patient is worse than an extra check.")

    section_label("Data and model")
    st.markdown(
        "- **Dataset:** WiDS Datathon 2020, 91,713 ICU stays; 91,543 adults after removing "
        "patients under 18.\n"
        "- **Target:** `hospital_death` (8.6% of patients).\n"
        "- **Inputs:** 27 bedside features. APACHE scores were excluded so the model "
        "only sees what a nurse can measure.\n"
        "- **Model:** Random Forest (beat Logistic Regression in 5-fold cross-validation, "
        "0.869 vs 0.854), with isotonic calibration so the percentage means what it says.\n"
        "- **Output:** `predict_proba`, never `.predict()`; the alarm is risk ≥ threshold."
    )
    section_label("Limitations")
    st.markdown(
        "- Mostly US ICU data, not Filipino patients: a proof of concept.\n"
        "- Adults only. The data has no children (youngest is 16).\n"
        "- The nursing check is used by the rules, not the AI; the dataset has no such fields.\n"
        "- It predicts overall deterioration, not a specific disease.\n"
        "- Decision support only. It does not replace clinical judgment."
    )
    page_footer()


# ================================================================ app shell
st.set_page_config(page_title="VitalSense", page_icon=":material/monitor_heart:",
                   layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS + MOBILE_CSS, unsafe_allow_html=True)

try:
    pipeline, threshold, feature_columns, death_index = load_model()
    train_rate = load_train_death_rate()
except FileNotFoundError as exc:
    st.error(f"Could not load a required file: {exc.filename}. Run the training pipeline first.")
    st.stop()

keep_form_values()

PAGE_HOME = st.Page(page_home, title="Home", icon=":material/home:", url_path="home", default=True)
PAGE_ASSESS = st.Page(page_assess, title="Assess", icon=":material/stethoscope:", url_path="assess")
PAGE_RESULTS = st.Page(page_results, title="Results", icon=":material/analytics:", url_path="results")
PAGE_COMPARE = st.Page(page_compare, title="Compare", icon=":material/compare_arrows:",
                       url_path="compare")
PAGE_HOW = st.Page(page_how, title="How it works", icon=":material/account_tree:", url_path="how")
PAGE_ABOUT = st.Page(page_about, title="About", icon=":material/info:", url_path="about")

st.navigation([PAGE_HOME, PAGE_ASSESS, PAGE_RESULTS, PAGE_COMPARE, PAGE_HOW, PAGE_ABOUT],
              position="top").run()
