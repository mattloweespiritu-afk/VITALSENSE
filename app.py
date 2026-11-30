"""VitalSense - Streamlit GUI for patient deterioration risk assessment.

ADPIE:
  Assessment = the form on the left
  Diagnosis  = risk gauge + risk band + vital-sign tiles + abnormal flags
  Planning   = suggested nursing priorities (clinical_rules.py)
  Evaluation = baseline vs re-assessment comparison

Adults only (18+). Decision-support tool, not a diagnosis.

This file is only the screen. The prediction itself is the same four steps as
test_cases.py: validate() -> build_row() -> predict_proba() -> risk_band(),
and the alarm is always `risk >= saved threshold` (never .predict()).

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


def number(label, key, low, high, step=1.0, fmt="%.0f"):
    """Optional number box: starts blank (None) so blanks reach the imputer."""
    return st.number_input(
        label, min_value=None, max_value=None, value=None, step=step,
        format=fmt, key=key, placeholder="blank",
        help=f"Possible range {low}-{high}. Leave blank if not measured.",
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
    fig = go.Figure(go.Bar(
        x=labels, y=risks, marker_color=colours, width=0.45,
        text=[f"{r:.1f}%" for r in risks], textposition="outside", cliponaxis=False,
        textfont={"size": 15, "color": "#1f2933", "family": FONT_FAMILY},
    ))
    for cut, text, colour, anchor in [(threshold * 100, "High", "#b42318", "bottom"),
                                      (threshold / 2 * 100, "Moderate", "#8a6100", "top")]:
        fig.add_hline(y=cut, line_dash="dash", line_color=colour, line_width=1.5)
        fig.add_annotation(x=1, xref="paper", xanchor="left", xshift=6,
                           y=cut, yref="y", yanchor=anchor, showarrow=False,
                           text=f"<b>{text}</b> {cut:g}%",
                           font={"size": 12, "color": colour, "family": FONT_FAMILY})
    top = max(risks + [threshold * 100]) * 1.3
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
        f'color:{ink};">{html_text}</div>',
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
        f"  BMI: {show(inputs['bmi_highest'], ' kg/m2')}",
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


# ================================================================ page
st.set_page_config(page_title="VitalSense", page_icon=":material/monitor_heart:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="vs-header"><div>'
    '<div class="vs-title">VitalSense</div>'
    '<div class="vs-subtitle">Deterioration risk from the bedside nursing assessment</div></div>'
    '<div class="vs-badge">Adults 18+, decision support only</div></div>',
    unsafe_allow_html=True,
)
steps_slot = st.empty()  # filled at the end, once we know which step we are on

try:
    pipeline, threshold, feature_columns, death_index = load_model()
    train_rate = load_train_death_rate()
except FileNotFoundError as exc:
    st.error(f"Could not load a required file: {exc.filename}. Run the training pipeline first.")
    st.stop()

with st.sidebar:
    st.markdown("### :primary[:material/science:] Demo patients")
    st.caption("Same values as test_cases.py.")
    st.button("Load Mrs. Damerae", icon=":material/person:", width="stretch",
              on_click=fill_form, args=(test_cases.stable,))
    st.button("Load unstable patient", icon=":material/warning:", width="stretch",
              on_click=fill_form, args=(test_cases.unstable,))
    st.button("Load after interventions", icon=":material/healing:", width="stretch",
              on_click=fill_form, args=(test_cases.after,))
    st.button("Load 'I feel fine' patient", icon=":material/sentiment_satisfied:", width="stretch",
              on_click=fill_form, args=(FEELS_FINE_DEMO,),
              help="The nursing story behind VitalSense: says she is okay, but BP is 160/100.")
    st.divider()
    st.button("Clear form", icon=":material/restart_alt:", width="stretch",
              on_click=fill_form, args=(test_cases.make_inputs(),))
    st.divider()
    st.markdown("**Risk bands**")
    st.markdown(
        f":green[**Low**] below {threshold / 2:.1%}  \n"
        f":orange[**Moderate**] {threshold / 2:.1%} to below {threshold:.1%}  \n"
        f":red[**High**] {threshold:.1%} or more (alarm threshold)"
    )
    st.caption("Tip for Evaluation: load the unstable patient, assess, save as baseline, "
               "then load 'after interventions' and assess again.")

left, right = st.columns([1, 1.15], gap="large")

with left:
    inputs = {}

    with st.container(key="card_profile"):
        card_title("person", "Patient profile")
        c1, c2 = st.columns(2)
        with c1:
            inputs["age"] = st.number_input(
                "Age (years) *", min_value=None, max_value=None, value=None, step=1.0,
                format="%.0f", key="age", placeholder="required",
                help="Required. Adults only: 18 or older.",
            )
            inputs["gender"] = st.selectbox("Gender", ["Not recorded", "Male", "Female"], key="gender")
        with c2:
            inputs["bmi_highest"] = number("BMI (kg/m2)", "bmi", *LIMITS["bmi"][:2], step=0.1, fmt="%.1f")
            inputs["elective_surgery"] = st.checkbox("Elective surgery admission", key="elective")
            inputs["ventilated"] = st.checkbox("On ventilator", key="ventilated")

    with st.container(key="card_vitals"):
        card_title("monitor_heart", "Vital signs - past 24 hours")
        st.caption("Enter highest and lowest. If only one reading is entered, it is used for both.")
        vitals = [
            ("heartrate", "Heart rate (/min)", 1.0, "%.0f"),
            ("resprate", "Respiratory rate (/min)", 1.0, "%.0f"),
            ("temp", "Temperature (C)", 0.1, "%.1f"),
            ("sysbp", "Systolic BP (mmHg)", 1.0, "%.0f"),
            ("diasbp", "Diastolic BP (mmHg)", 1.0, "%.0f"),
        ]
        for key, label, step, fmt in vitals:
            low, high = LIMITS[key][:2]
            c1, c2 = st.columns(2)
            with c1:
                inputs[f"{key}_highest"] = number(f"Highest {label}", f"{key}_hi", low, high, step, fmt)
            with c2:
                inputs[f"{key}_lowest"] = number(f"Lowest {label}", f"{key}_lo", low, high, step, fmt)
        inputs["spo2_lowest"] = number("Lowest SpO2 (%)", "spo2_lo", *LIMITS["spo2"][:2])

    with st.container(key="card_gcs"):
        card_title("psychology", "Neurological - Glasgow Coma Scale")
        # One select per row (full width) so long options like
        # "4 - Opens spontaneously" are never cut off.
        inputs["gcs_eye"] = st.selectbox(
            "Eye opening (1-4)", list(GCS_EYE), format_func=GCS_EYE.get, key="gcs_eye"
        )
        inputs["gcs_verbal"] = st.selectbox(
            "Verbal response (1-5)", list(GCS_VERBAL), format_func=GCS_VERBAL.get, key="gcs_verbal"
        )
        inputs["gcs_motor"] = st.selectbox(
            "Motor response (1-6)", list(GCS_MOTOR), format_func=GCS_MOTOR.get, key="gcs_motor"
        )
        gcs_parts = [inputs["gcs_eye"], inputs["gcs_verbal"], inputs["gcs_motor"]]
        if all(p is not None for p in gcs_parts):
            st.markdown(f"GCS total: **{sum(gcs_parts)} / 15**")
        else:
            st.markdown("GCS total: **incomplete** (select all three parts)")

    with st.container(key="card_history"):
        card_title("history", "Medical history")
        inputs["history"] = {}
        c1, c2 = st.columns(2)
        for i, (label, column) in enumerate(HISTORY.items()):
            with (c1 if i % 2 == 0 else c2):
                inputs["history"][column] = st.checkbox(label, key=f"hx_{column}")

    with st.container(key="card_nursing"):
        card_title("clinical_notes", "Nursing assessment")
        st.caption("Subjective data, physical assessment and family history. "
                   "Used for flags, nursing diagnoses and the care plan, NOT by the AI model "
                   "(the training data does not include them).")
        nursing = {}
        nursing["feels"] = st.radio("How does the patient say they feel?", rules.FEELS_OPTIONS,
                                    key="nx_feels", horizontal=True)
        nursing["complaint"] = st.text_input("Patient's own words (optional)", key="nx_complaint",
                                             placeholder='e.g. "I\'m okay, just tired"')
        nursing["symptoms"] = st.multiselect("Symptoms the patient reports or you observe",
                                             rules.SYMPTOM_OPTIONS, key="nx_symptoms",
                                             placeholder="None")
        c1, c2 = st.columns(2)
        with c1:
            nursing["pain"] = st.number_input(
                "Pain score (0-10)", min_value=None, max_value=None, value=None, step=1.0,
                format="%.0f", key="nx_pain", placeholder="blank",
                help="0 = no pain, 10 = worst pain. Leave blank if not assessed.")
            nursing["skin"] = st.selectbox("Skin colour / temperature", rules.SKIN_OPTIONS, key="nx_skin")
        with c2:
            nursing["cap_refill"] = st.selectbox("Capillary refill", rules.CAP_REFILL_OPTIONS, key="nx_cap")
            nursing["family_history"] = st.multiselect(
                "Family history (parents / siblings)", rules.FAMILY_HISTORY_OPTIONS,
                key="nx_family", placeholder="None")
        inputs["nursing"] = nursing

    assess_clicked = st.button("Assess Patient", type="primary", icon=":material/stethoscope:",
                               width="stretch")

# ---------------- the prediction (unchanged logic, same as test_cases.py)
if assess_clicked:
    errors = validate(inputs)
    pain = inputs["nursing"]["pain"]
    if pain is not None and not 0 <= pain <= 10:
        errors.append(f"Pain score must be between 0 and 10 (entered {pain:g}).")
    if errors:
        st.session_state["errors"] = errors
        st.session_state.pop("current", None)  # never touches "baseline"
    else:
        st.session_state["errors"] = []
        row = build_row(inputs, feature_columns)
        risk = float(pipeline.predict_proba(row)[0, death_index])
        patient = {c: (None if pd.isna(v) else v) for c, v in row.iloc[0].items()}
        now = datetime.now()
        # Every click gets a NEW id, so Evaluation can tell a re-assessment from the
        # baseline even if both happen within the same second. "baseline" is not touched.
        band = risk_band(risk, threshold)
        nursing_input = {**inputs["nursing"], "symptoms": list(inputs["nursing"]["symptoms"]),
                         "family_history": list(inputs["nursing"]["family_history"])}
        combined = rules.full_assessment(patient, nursing_input, band)
        st.session_state["assessment_count"] = st.session_state.get("assessment_count", 0) + 1
        st.session_state["current"] = {
            "id": st.session_state["assessment_count"],
            "risk": risk,
            "band": band,
            "at_risk": risk >= threshold,
            "patient": patient,
            "inputs": {**inputs, "history": dict(inputs["history"]), "nursing": nursing_input},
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

with right, st.container(key="card_results"):
    for message in st.session_state.get("errors", []):
        st.error(message)

    # By now every state change for this click is done: the button callbacks ran
    # before the script, and Assess Patient ran just above. So everything drawn
    # below reflects THIS click, never the previous one.
    result = st.session_state.get("current")
    saved = st.session_state.get("baseline")
    if result is None:
        if not st.session_state.get("errors"):
            waiting = (
                f" A baseline is saved ({saved['risk']:.1%}, {html.escape(saved['band'])}); "
                "assess again to compare." if saved is not None else ""
            )
            st.markdown(
                '<div class="vs-info">Fill in the assessment, or load a demo patient from the '
                f"sidebar, then press <b>Assess Patient</b>.{waiting}</div>",
                unsafe_allow_html=True,
            )
    else:
        risk, band = result["risk"], result["band"]
        ink, background = BAND_STYLE[band]

        # ---- Diagnosis: gauge + big number + band in words
        card_title("analytics", "Diagnosis")
        st.caption(f"Assessed at {result['time']}")
        st.plotly_chart(risk_gauge(risk, threshold), width="stretch",
                        config={"displayModeBar": False, "staticPlot": True})
        st.markdown(gauge_legend(threshold), unsafe_allow_html=True)
        alarm = "At or above the alarm threshold" if result["at_risk"] else "Below the alarm threshold"
        st.markdown(
            '<div class="risk-for">Risk of critical deterioration during this hospital stay</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="risk-box" style="background:{background};border-left-color:{ink};">'
            f'<div class="risk-value" style="color:{ink};">{risk:.2%}</div>'
            f'<div><div class="risk-word" style="color:{ink};">{band} risk</div>'
            f'<div class="risk-label">Out of 100 patients with similar findings, about '
            f"<b>{round(risk * 100) if round(risk * 100) >= 1 else 'fewer than 1'}</b> died in the hospital."
            f"<br><b>{alarm} ({threshold:.0%}).</b></div></div></div>",
            unsafe_allow_html=True,
        )
        if result.get("alert"):
            st.markdown(
                '<div class="vs-alert"><b>Patient feels fine, but the data disagrees.</b> '
                f'{html.escape(result["alert"])}</div>', unsafe_allow_html=True)
        if risk * 100 > GAUGE_MAX:
            st.caption(f"The gauge stops at {GAUGE_MAX}%; the number above is the true value.")
        st.markdown(
            f"**{risk / train_rate:.1f}x** the average risk of **{train_rate:.1%}** "
            f"(death rate among the {MIN_AGE}+ training patients)."
        )

        section_label("Vital signs")
        st.markdown(vital_tiles(result["patient"]), unsafe_allow_html=True)
        with st.expander("Full vital signs table"):
            st.dataframe(result["table"], hide_index=True, width="stretch")

        section_label("Abnormal findings")
        notes = result.get("notes", [])
        if notes:
            st.markdown(note_badges(notes), unsafe_allow_html=True)
        if not result["flags"]:
            st.markdown(
                '<div class="vs-flag" style="background:#ecfdf3;border-color:#abefc6;">'
                '<span class="vs-pill" style="background:#067647;">Normal</span>'
                "<span>No abnormal findings.</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(flag_badges(result["flags"]), unsafe_allow_html=True)

        section_label("Suggested nursing diagnoses")
        diagnoses = result.get("diagnoses", [])
        if diagnoses:
            st.markdown(
                '<div class="vs-watch"><ul>' + "".join(
                    f"<li><b>{html.escape(d['label'])}</b>"
                    + (f" related to {html.escape(', '.join(d['cues']))}" if d["cues"] else "")
                    + "</li>" for d in diagnoses) + "</ul></div>",
                unsafe_allow_html=True)
            st.caption(rules.DIAGNOSIS_DISCLAIMER)
        else:
            st.markdown('<div class="vs-watch">No nursing diagnosis suggested by the findings.</div>',
                        unsafe_allow_html=True)

        section_label("Watch for and prevent")
        watch = result.get("watch", [])
        if watch:
            blocks = []
            for item in watch:
                steps = rules.prevention_for(item)
                block = f'<div class="vs-prevent"><b>{html.escape(item)}</b>'
                if steps:
                    block += ('<div class="vs-prevent-by">Prevent by:</div><ul>'
                              + "".join(f"<li>{html.escape(x)}</li>" for x in steps) + "</ul>")
                blocks.append(block + "</div>")
            st.markdown('<div class="vs-watch">' + "".join(blocks) + "</div>", unsafe_allow_html=True)
            st.caption(rules.WATCH_FOR_DISCLAIMER)
        else:
            st.markdown(
                '<div class="vs-watch">No specific complication flagged by the vital signs. '
                "Continue routine monitoring.</div>",
                unsafe_allow_html=True,
            )

        # ---- Planning
        st.divider()
        card_title("checklist", "Planning - suggested nursing priorities")
        if not result["priorities"]:
            st.write("None - continue routine monitoring.")
        else:
            st.caption(rules.PRIORITY_DISCLAIMER)
        for group, items in result["priorities"].items():
            with st.container(border=True):
                st.markdown(f"**{group}**")
                st.markdown("\n".join(f"- {item}" for item in items))

        # ---- Evaluation
        st.divider()
        card_title("compare_arrows", "Evaluation")
        baseline = st.session_state.get("baseline")
        view = evaluation_state(baseline, result)
        with st.container(key="evaluation"):
            if view == "compare":
                change = risk - baseline["risk"]
                verdict = evaluation_verdict(change)
                direction = "down" if change < 0 else "up"
                words = (
                    "no meaningful change" if verdict == "Unchanged"
                    else f"risk went {direction} by {abs(change) * 100:.1f} percentage points"
                )
                if baseline["inputs"] == result["inputs"]:
                    words += " (same inputs as the baseline: change the vitals to compare)"
                eval_note(verdict,
                          f"<b>{verdict}:</b> {words}. Baseline {baseline['risk']:.1%} "
                          f"({baseline['band']}) &rarr; now {risk:.1%} ({band}).")
                st.plotly_chart(evaluation_chart(baseline, result, threshold), width="stretch",
                                config={"displayModeBar": False, "staticPlot": True},
                                key="evaluation_chart")
            elif view == "saved":
                eval_note("teal", "Baseline saved: update the vitals and press "
                                  "<b>Assess Patient</b> to compare.")
                st.plotly_chart(evaluation_chart(baseline, None, threshold), width="stretch",
                                config={"displayModeBar": False, "staticPlot": True},
                                key="evaluation_chart")
            else:
                st.caption("Save this result as a baseline, then re-assess after interventions.")

        b1, b2 = st.columns(2)
        with b1:
            st.button("Save as baseline", icon=":material/bookmark:", width="stretch",
                      on_click=save_baseline)
        with b2:
            if baseline is not None:
                st.button("Clear baseline", icon=":material/close:", width="stretch",
                          on_click=clear_baseline)

        st.divider()
        st.download_button(
            "Download assessment summary",
            data=summary_text(result, threshold, st.session_state.get("baseline")),
            file_name=f"vitalsense_assessment_{result['stamp'].replace(':', '').replace(' ', '_')}.txt",
            mime="text/plain", icon=":material/download:", type="primary", width="stretch",
        )

# ---------------- step indicator (drawn last, shown at the top)
result = st.session_state.get("current")
if result is None:
    current_step = 0
elif st.session_state.get("baseline") is not None:
    current_step = 3
else:
    current_step = 2
steps_slot.markdown(step_indicator(current_step), unsafe_allow_html=True)

st.divider()
st.markdown("**Decision-support tool only. Not a substitute for clinical judgment.**")
