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
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import clinical_rules as rules
import test_cases
from vitalsense_core import (
    HISTORY, LIMITS, MIN_AGE, build_row, load_bundle, risk_band, validate,
)

Y_TRAIN_FILE = "y_train.csv"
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

GAUGE_MAX = 20  # the gauge runs from 0% to 20%; the big number always shows the true value

CSS = """
<style>
.block-container { padding-top: 1.6rem; }
.vs-header {
    background: linear-gradient(120deg, #0f766e 0%, #115e59 100%);
    color: #ffffff; border-radius: 16px; padding: 20px 26px;
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 12px; margin-bottom: 14px;
    box-shadow: 0 4px 16px rgba(15, 118, 110, 0.25);
}
.vs-title { font-size: 2rem; font-weight: 800; letter-spacing: 0.01em; line-height: 1.1; }
.vs-subtitle { font-size: 0.98rem; opacity: 0.9; margin-top: 2px; }
.vs-badge {
    background: rgba(255, 255, 255, 0.16); border: 1px solid rgba(255, 255, 255, 0.45);
    border-radius: 999px; padding: 6px 14px; font-size: 0.85rem; font-weight: 600;
    white-space: nowrap;
}
.vs-steps { display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; }
.vs-step {
    flex: 1 1 150px; display: flex; align-items: center; gap: 10px;
    background: #ffffff; border: 1px solid #dbe3e6; border-radius: 12px;
    padding: 10px 14px; color: #667085; font-weight: 600;
}
.vs-step .num {
    width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-size: 0.85rem; background: #eef3f3; color: #667085;
    flex-shrink: 0;
}
.vs-step .sub { font-size: 0.75rem; font-weight: 500; display: block; }
.vs-step.done { color: #0f766e; }
.vs-step.done .num { background: #ccfbf1; color: #0f766e; }
.vs-step.current {
    background: #f0fdfa; border: 2px solid #0f766e; color: #134e4a;
    box-shadow: 0 2px 8px rgba(15, 118, 110, 0.15);
}
.vs-step.current .num { background: #0f766e; color: #ffffff; }

[class*="st-key-card_"] {
    background: #ffffff; border: 1px solid #e3e8ec; border-radius: 14px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05), 0 4px 14px rgba(16, 24, 40, 0.06);
    padding: 16px 22px 18px 22px;
}
.vs-section {
    color: #0f766e; font-size: 0.8rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; margin: 4px 0 2px 0;
}

.risk-word { font-size: 1.05rem; font-weight: 800; letter-spacing: 0.04em; text-transform: uppercase; }
.risk-value { font-size: 3.6rem; font-weight: 800; line-height: 1.05; }
.risk-label { color: #344054; font-size: 0.9rem; }
.risk-box { text-align: center; border-radius: 12px; padding: 10px 14px 14px 14px; margin-top: -6px; }

.vs-tiles {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr));
    gap: 10px; margin: 6px 0 14px 0;
}
.vs-tile { border-radius: 12px; padding: 10px 12px; border: 1px solid; border-left-width: 5px; }
.vs-tile .t-name { font-size: 0.78rem; font-weight: 700; color: #344054; }
.vs-tile .t-value { font-size: 1.25rem; font-weight: 800; color: #1f2933; line-height: 1.25; }
.vs-tile .t-unit { font-size: 0.75rem; font-weight: 500; color: #667085; }
.vs-tile .t-status { font-size: 0.78rem; font-weight: 800; letter-spacing: 0.03em; }
.vs-tile .t-note { font-size: 0.7rem; color: #667085; }

.vs-group { font-weight: 700; color: #1f2933; margin: 10px 0 6px 0; }
.vs-flag {
    display: flex; gap: 8px; align-items: flex-start; border-radius: 10px;
    padding: 7px 10px; margin-bottom: 6px; border: 1px solid; font-size: 0.9rem;
}
.vs-pill {
    border-radius: 999px; padding: 1px 9px; font-size: 0.72rem; font-weight: 800;
    color: #ffffff; white-space: nowrap; margin-top: 1px;
}
.vs-info {
    background: #f0fdfa; border: 1px solid #99f6e4; color: #134e4a;
    border-radius: 10px; padding: 14px 18px;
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
    y_train = pd.read_csv(Y_TRAIN_FILE).squeeze("columns")
    return float(y_train.mean())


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
    return state


def fill_form(inputs):
    """Button callback: put values in the form and clear the old result.

    The baseline is kept, so you can: load unstable -> assess -> save baseline
    -> load after interventions -> assess -> see the Evaluation.
    """
    st.session_state.update(form_state(inputs))
    st.session_state.pop("result", None)
    st.session_state["errors"] = []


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
    """Semicircle gauge with Low / Moderate / High zones at threshold/2 and threshold."""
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
                "tickvals": [0, moderate_cut, high_cut, 10, 15, GAUGE_MAX],
                "ticktext": ["0%", f"{moderate_cut:g}%", f"{high_cut:g}%", "10%", "15%",
                             f"{GAUGE_MAX}%+"],
                "tickfont": {"size": 12, "color": "#475467"},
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
    for x, text, colour in [(0.17, "LOW", "#067647"), (0.5, "MODERATE", "#8a6100"),
                            (0.83, "HIGH", "#b42318")]:
        fig.add_annotation(x=x, y=-0.08, text=f"<b>{text}</b>", showarrow=False,
                           font={"size": 11, "color": colour}, xref="paper", yref="paper")
    fig.update_layout(height=220, margin={"l": 30, "r": 30, "t": 20, "b": 25},
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def vital_tiles(patient):
    """One tile per vital: worst status of its readings, coloured and written in words."""
    findings = rules.assess(patient)
    ventilated = rules.on_ventilator(patient)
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


def evaluation_chart(baseline, result, threshold):
    """Two bars: baseline risk and new risk, with the band cut-offs as dashed lines."""
    labels = [f"Baseline ({baseline['time']})", f"Now ({result['time']})"]
    risks = [baseline["risk"] * 100, result["risk"] * 100]
    colours = [BAND_STYLE[baseline["band"]][0], BAND_STYLE[result["band"]][0]]
    fig = go.Figure(go.Bar(
        x=labels, y=risks, marker_color=colours, width=0.5,
        text=[f"{r:.1f}%" for r in risks], textposition="outside",
        textfont={"size": 14, "color": "#1f2933"},
    ))
    for cut, text, colour in [(threshold * 100, "High", "#b42318"),
                              (threshold / 2 * 100, "Moderate", "#8a6100")]:
        fig.add_hline(y=cut, line_dash="dash", line_color=colour, line_width=1.5,
                      annotation_text=f"{text} from {cut:g}%", annotation_position="top right",
                      annotation_font_color=colour)
    top = max(risks + [threshold * 100]) * 1.25
    fig.update_layout(
        height=260, margin={"l": 10, "r": 10, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        yaxis={"title": "Predicted risk (%)", "range": [0, top], "gridcolor": "#eef2f4"},
        showlegend=False,
    )
    return fig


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

    lines += [
        "",
        "DIAGNOSIS",
        f"  Predicted risk of critical deterioration: {result['risk']:.2%}",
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

    lines += ["", "PLANNING - SUGGESTED NURSING PRIORITIES"]
    if not result["priorities"]:
        lines.append("  None - continue routine monitoring.")
    else:
        lines.append(f"  {rules.PRIORITY_DISCLAIMER}")
    for group, items in result["priorities"].items():
        lines.append(f"  {group}:")
        lines += [f"    - {item}" for item in items]

    if baseline is not None and baseline["id"] != result["id"]:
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
    if abs(change) < 0.001:
        return "Unchanged", st.info
    if change < 0:
        return "Improved", st.success
    return "Worsened", st.warning


# ================================================================ page
st.set_page_config(page_title="VitalSense", page_icon=":material/monitor_heart:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="vs-header"><div>'
    '<div class="vs-title">VitalSense</div>'
    '<div class="vs-subtitle">Patient Deterioration Risk Assessment &middot; '
    "bedside nursing data</div></div>"
    '<div class="vs-badge">Adults 18+ &middot; Decision support only</div></div>',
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
        c1, c2, c3 = st.columns(3)
        with c1:
            inputs["gcs_eye"] = st.selectbox("Eye (1-4)", list(GCS_EYE), format_func=GCS_EYE.get, key="gcs_eye")
        with c2:
            inputs["gcs_verbal"] = st.selectbox(
                "Verbal (1-5)", list(GCS_VERBAL), format_func=GCS_VERBAL.get, key="gcs_verbal"
            )
        with c3:
            inputs["gcs_motor"] = st.selectbox(
                "Motor (1-6)", list(GCS_MOTOR), format_func=GCS_MOTOR.get, key="gcs_motor"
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

    assess_clicked = st.button("Assess Patient", type="primary", icon=":material/stethoscope:",
                               width="stretch")

# ---------------- the prediction (unchanged logic, same as test_cases.py)
if assess_clicked:
    errors = validate(inputs)
    if errors:
        st.session_state["errors"] = errors
        st.session_state.pop("result", None)
    else:
        st.session_state["errors"] = []
        row = build_row(inputs, feature_columns)
        risk = float(pipeline.predict_proba(row)[0, death_index])
        patient = {c: (None if pd.isna(v) else v) for c, v in row.iloc[0].items()}
        now = datetime.now()
        # Each assessment gets its own number, so Evaluation can tell a re-assessment
        # from the baseline even if both happen within the same second.
        st.session_state["assessment_count"] = st.session_state.get("assessment_count", 0) + 1
        st.session_state["result"] = {
            "id": st.session_state["assessment_count"],
            "risk": risk,
            "band": risk_band(risk, threshold),
            "at_risk": risk >= threshold,
            "patient": patient,
            "inputs": {**inputs, "history": dict(inputs["history"])},
            "table": rules.vital_signs_table(patient),
            "flags": rules.abnormal_flags(patient),
            "priorities": rules.nursing_priorities(patient),
            "time": now.strftime("%H:%M:%S"),
            "stamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        }

with right, st.container(key="card_results"):
    for message in st.session_state.get("errors", []):
        st.error(message)

    result = st.session_state.get("result")
    if result is None:
        if not st.session_state.get("errors"):
            st.markdown(
                '<div class="vs-info">Fill in the assessment (or load a demo patient from the '
                "sidebar) and press <b>Assess Patient</b>.</div>",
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
        alarm = "At or above the alarm threshold" if result["at_risk"] else "Below the alarm threshold"
        st.markdown(
            f'<div class="risk-box" style="background:{background};">'
            f'<div class="risk-word" style="color:{ink};">{band} risk</div>'
            f'<div class="risk-value" style="color:{ink};">{risk:.2%}</div>'
            '<div class="risk-label">predicted risk of critical deterioration (hospital death)'
            f"<br><b>{alarm} ({threshold:.0%})</b></div></div>",
            unsafe_allow_html=True,
        )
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
        if not result["flags"]:
            st.markdown(
                '<div class="vs-flag" style="background:#ecfdf3;border-color:#abefc6;">'
                '<span class="vs-pill" style="background:#067647;">Normal</span>'
                "<span>No abnormal findings.</span></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(flag_badges(result["flags"]), unsafe_allow_html=True)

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
        if baseline is not None and baseline["id"] != result["id"]:
            change = risk - baseline["risk"]
            verdict, show = evaluation_verdict(change)
            direction = "down" if change < 0 else "up"
            words = (
                "no meaningful change" if verdict == "Unchanged"
                else f"risk went {direction} by {abs(change) * 100:.1f} percentage points"
            )
            show(
                f"**{verdict}:** {words}. Baseline {baseline['risk']:.1%} ({baseline['band']}) "
                f"-> now {risk:.1%} ({band})."
            )
            st.plotly_chart(evaluation_chart(baseline, result, threshold), width="stretch",
                            config={"displayModeBar": False, "staticPlot": True})
        elif baseline is not None:
            st.info(f"Baseline saved: {baseline['risk']:.2%} ({baseline['band']}) at "
                    f"{baseline['time']}. Change the form after interventions and assess again "
                    "to compare.")
        else:
            st.caption("Save this result as a baseline, then re-assess after interventions.")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save as baseline", icon=":material/bookmark:", width="stretch"):
                st.session_state["baseline"] = {
                    "id": result["id"], "risk": risk, "band": band, "time": result["time"],
                }
                st.rerun()
        with b2:
            if baseline is not None and st.button("Clear baseline", icon=":material/close:",
                                                  width="stretch"):
                st.session_state.pop("baseline", None)
                st.rerun()

        st.divider()
        st.download_button(
            "Download assessment summary",
            data=summary_text(result, threshold, st.session_state.get("baseline")),
            file_name=f"vitalsense_assessment_{result['stamp'].replace(':', '').replace(' ', '_')}.txt",
            mime="text/plain", icon=":material/download:", type="primary", width="stretch",
        )

# ---------------- step indicator (drawn last, shown at the top)
result = st.session_state.get("result")
if result is None:
    current_step = 0
elif st.session_state.get("baseline") is not None:
    current_step = 3
else:
    current_step = 2
steps_slot.markdown(step_indicator(current_step), unsafe_allow_html=True)

st.divider()
st.markdown("**Decision-support tool only. Not a substitute for clinical judgment.**")
