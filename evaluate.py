
"""Evaluate the saved VITAL SENSE model and write slide-ready charts to charts/.

Produces:
  charts/01_confusion_matrix.png   - what the model got right and wrong
  charts/02_roc_curves.png         - both models' ranking ability
  charts/03_feature_importance.png - which inputs drive the prediction
  charts/04_calibration.png        - are the predicted probabilities honest

The logistic-regression comparison curve is refitted here from X_train.csv,
because only the winning model was saved.

Run with:  python evaluate.py
"""

import os

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_IN = "vitalsense_model.joblib"
CHART_DIR = "charts"
N_TOP_FEATURES = 15
N_CALIBRATION_BINS = 10

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECOND = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_SECOND,
        "axes.edgecolor": AXIS,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "figure.dpi": 150,
    }
)


def style_axes(ax, grid_axis="y"):
    """Recessive chrome: hairline grid behind the data, no boxing spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=1, zorder=0)
        ax.set_axisbelow(True)


print("=" * 70)
print("STEP 1: LOADING MODEL AND TEST SET")
print("=" * 70)

bundle = joblib.load(MODEL_IN)
pipeline = bundle["pipeline"]
threshold = bundle["threshold"]
feature_columns = bundle["feature_columns"]
model_name = bundle["model_name"]
uncalibrated = bundle["uncalibrated_pipeline"]
base_model_name = bundle["base_model_name"]
cal_method = bundle["calibration_method"]

X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv").squeeze("columns")

X_test = X_test[feature_columns]

print(f"model     : {model_name}")
print(f"threshold : {threshold:.2f}  (tuned on the calibrated scale)")
print(f"features  : {len(feature_columns)}")
print(f"X_test    : {X_test.shape[0]:,} x {X_test.shape[1]}")

os.makedirs(CHART_DIR, exist_ok=True)
print(f"charts go to: {os.path.abspath(CHART_DIR)}")

print()
print("=" * 70)
print("STEP 2: SCORING")
print("=" * 70)

proba = pipeline.predict_proba(X_test)[:, 1]
raw_proba = uncalibrated.predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)

auc = roc_auc_score(y_test, proba)
raw_auc = roc_auc_score(y_test, raw_proba)
recall = recall_score(y_test, pred, pos_label=1)
precision = precision_score(y_test, pred, pos_label=1, zero_division=0)
cm = confusion_matrix(y_test, pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

brier = brier_score_loss(y_test, proba)
raw_brier = brier_score_loss(y_test, raw_proba)

print(f"ROC-AUC {auc:.4f}   recall {recall:.4f}   precision {precision:.4f}")
print(f"Brier   {brier:.5f}  (uncalibrated {raw_brier:.5f})")

print()
print("Chart 1: confusion matrix ...")

fig, ax = plt.subplots(figsize=(6.4, 5.2))
row_totals = cm.sum(axis=1, keepdims=True)
shade = cm / row_totals

for i in range(2):
    for j in range(2):
        value = shade[i, j]
        colour = BLUE_RAMP[min(int(value * (len(BLUE_RAMP) - 1) + 0.5), len(BLUE_RAMP) - 1)]
        ax.add_patch(
            plt.Rectangle(
                (j + 0.012, i + 0.012), 0.976, 0.976, facecolor=colour, edgecolor="none"
            )
        )
        label_ink = "#ffffff" if value >= 0.5 else INK
        ax.text(
            j + 0.5,
            i + 0.42,
            f"{cm[i, j]:,}",
            ha="center",
            va="center",
            fontsize=22,
            fontweight="semibold",
            color=label_ink,
        )
        ax.text(
            j + 0.5,
            i + 0.68,
            f"{value * 100:.1f}% of row",
            ha="center",
            va="center",
            fontsize=9,
            color=label_ink,
        )

names = [["True negative", "False alarm"], ["Missed death", "Caught death"]]
for i in range(2):
    for j in range(2):
        ax.text(
            j + 0.5,
            i + 0.17,
            names[i][j],
            ha="center",
            va="center",
            fontsize=9,
            color="#ffffff" if shade[i, j] >= 0.5 else INK_SECOND,
        )

ax.set_xlim(0, 2)
ax.set_ylim(2, 0)
ax.set_xticks([0.5, 1.5])
ax.set_yticks([0.5, 1.5])
ax.set_xticklabels(["Predicted survive", "Predicted death"], color=INK_SECOND)
ax.set_yticklabels(["Actually\nsurvived", "Actually\ndied"], color=INK_SECOND)
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_title(f"Confusion matrix - {model_name} at threshold {threshold:.2f}")
ax.text(
    0,
    -0.12,
    f"{len(y_test):,} unseen test patients  ·  recall {recall:.1%}  ·  precision {precision:.1%}",
    transform=ax.transAxes,
    fontsize=9,
    color=INK_MUTED,
)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "01_confusion_matrix.png"), bbox_inches="tight")
plt.close(fig)

print("Chart 2: ROC curves (refitting logistic regression for comparison) ...")

X_train = pd.read_csv("X_train.csv")[feature_columns]
y_train = pd.read_csv("y_train.csv").squeeze("columns")

logreg = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]
)
logreg.fit(X_train, y_train)
logreg_proba = logreg.predict_proba(X_test)[:, 1]
logreg_auc = roc_auc_score(y_test, logreg_proba)

fpr_a, tpr_a, _ = roc_curve(y_test, proba)
fpr_b, tpr_b, _ = roc_curve(y_test, logreg_proba)

fig, ax = plt.subplots(figsize=(6.6, 5.6))
style_axes(ax, grid_axis="both")

ax.plot([0, 1], [0, 1], linestyle=(0, (4, 4)), color=AXIS, linewidth=1.5, zorder=1)
ax.text(0.52, 0.46, "random guessing", color=INK_MUTED, fontsize=9, rotation=36, ha="left")

ax.plot(fpr_b, tpr_b, color=SERIES_2, linewidth=2, zorder=2, label=f"Logistic regression  AUC {logreg_auc:.3f}")
ax.plot(
    fpr_a,
    tpr_a,
    color=SERIES_1,
    linewidth=2,
    zorder=3,
    label=f"{base_model_name}, calibrated  AUC {auc:.3f}",
)

op_fpr = fp / (fp + tn)
ax.plot(op_fpr, recall, "o", markersize=9, color=SERIES_1, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
ax.annotate(
    f"shipped threshold {threshold:.2f}\nrecall {recall:.0%}, false alarms {op_fpr:.0%}",
    xy=(op_fpr, recall),
    xytext=(op_fpr + 0.08, recall - 0.22),
    fontsize=9,
    color=INK_SECOND,
    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1),
)

legend = ax.legend(loc="lower right", frameon=False, fontsize=9.5)
for text in legend.get_texts():
    text.set_color(INK_SECOND)

ax.set_xlim(-0.01, 1.01)
ax.set_ylim(-0.01, 1.01)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set_xlabel("False alarm rate (survivors wrongly flagged)")
ax.set_ylabel("Recall (real deaths caught)")
ax.set_title("ROC curves - higher and further left is better")
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "02_roc_curves.png"), bbox_inches="tight")
plt.close(fig)

print(f"Chart 3: top {N_TOP_FEATURES} feature importances ...")

estimator = uncalibrated.named_steps["model"]
if hasattr(estimator, "feature_importances_"):
    scores = estimator.feature_importances_
    importance_label = "Importance (share of split quality)"
    footnote = (
        "Tree importance = how much each input improves the forest's splits.\n"
        "It shows what the model leans on, not what causes death."
    )
else:
    scores = np.abs(estimator.coef_[0])
    importance_label = "Absolute coefficient (standardised inputs)"
    footnote = "Size of each standardised coefficient; direction is not shown."

importances = (
    pd.Series(scores, index=feature_columns).sort_values(ascending=False).head(N_TOP_FEATURES)
)
ordered = importances.sort_values()

fig, ax = plt.subplots(figsize=(7.6, 6.4))
style_axes(ax, grid_axis="x")
ax.barh(ordered.index, ordered.values, color=SERIES_1, height=0.68, zorder=2)
span = ordered.values.max()
for name, value in ordered.items():
    ax.text(value + span * 0.015, name, f"{value:.3f}", va="center", fontsize=9, color=INK_SECOND)

ax.set_xlim(0, span * 1.14)
ax.set_xlabel(importance_label)
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.set_title(f"Top {N_TOP_FEATURES} features - {base_model_name}")
ax.text(0, -0.11, footnote, transform=ax.transAxes, fontsize=9, color=INK_MUTED, va="top")
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "03_feature_importance.png"), bbox_inches="tight")
plt.close(fig)

print(f"Chart 4: calibration curve ({N_CALIBRATION_BINS} quantile bins) ...")

curves = {}
for label, p in [("before", raw_proba), ("after", proba)]:
    prob_true, prob_pred = calibration_curve(
        y_test, p, n_bins=N_CALIBRATION_BINS, strategy="quantile"
    )
    curves[label] = (prob_pred, prob_true)

fig, ax = plt.subplots(figsize=(6.8, 6.0))
style_axes(ax, grid_axis="both")

upper = max(max(x.max(), y.max()) for x, y in curves.values()) * 1.12
ax.plot([0, upper], [0, upper], linestyle=(0, (4, 4)), color=AXIS, linewidth=1.5, zorder=1)
ax.text(upper * 0.58, upper * 0.625, "perfectly calibrated", color=INK_MUTED, fontsize=9, rotation=40)

series = [
    ("before", SERIES_2, f"Before - raw {base_model_name}  (Brier {raw_brier:.4f})"),
    ("after", SERIES_1, f"After - {cal_method} calibration  (Brier {brier:.4f})"),
]
for key, colour, label in series:
    x, y = curves[key]
    ax.plot(x, y, color=colour, linewidth=2, zorder=2, label=label)
    ax.plot(
        x, y, "o", markersize=9, color=colour,
        markeredgecolor=SURFACE, markeredgewidth=2, zorder=3,
    )

for key, colour, _ in series:
    x, y = curves[key]
    ax.annotate(
        f"said {x[-1]:.0%}, really {y[-1]:.0%}",
        xy=(x[-1], y[-1]),
        xytext=(-4, 12) if key == "after" else (6, -4),
        textcoords="offset points",
        fontsize=9,
        color=INK_SECOND,
        ha="right" if key == "after" else "left",
    )

ax.axvline(threshold, color=INK_MUTED, linewidth=1, linestyle=(0, (2, 3)), zorder=1)
ax.text(threshold, upper * 0.995, f" alarm threshold {threshold:.2f}", fontsize=9, color=INK_MUTED, va="top")

legend = ax.legend(loc="lower right", frameon=False, fontsize=9.5)
for text in legend.get_texts():
    text.set_color(INK_SECOND)

ax.set_xlim(0, upper)
ax.set_ylim(0, upper)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax.set_xlabel("Predicted risk of death (group average)")
ax.set_ylabel("Observed deaths in that group")
ax.set_title("Calibration before vs after - do the percentages come true?")
ax.text(
    0,
    -0.12,
    f"{len(y_test):,} test patients in {N_CALIBRATION_BINS} equal-sized risk groups.\n"
    "Below the line = the model over-states risk. The blue line sits on the diagonal.",
    transform=ax.transAxes,
    fontsize=9,
    color=INK_MUTED,
    va="top",
)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, "04_calibration.png"), bbox_inches="tight")
plt.close(fig)

print()
print("=" * 70)
print("SLIDE REPORT - copy from here")
print("=" * 70)
print(f"Model               : {model_name}")
print(f"Test patients       : {len(y_test):,} (never seen during training)")
print(f"Real deaths in test : {int(y_test.sum()):,} ({y_test.mean() * 100:.2f}%)")
print(f"Alarm threshold     : {threshold:.2f}  (tuned for >= {bundle['target_recall']:.0%} recall on the calibrated scale)")
print()
print(f"ROC-AUC             : {auc:.4f}   (uncalibrated {raw_auc:.4f})")
print(f"Brier score         : {brier:.5f}  (uncalibrated {raw_brier:.5f}, lower = honester numbers)")
print(f"Recall (sensitivity): {recall:.4f}   -> caught {tp:,} of {tp + fn:,} real deaths")
print(f"Precision           : {precision:.4f}   -> {tp:,} of {tp + fp:,} alarms were real")
print(f"Specificity         : {tn / (tn + fp):.4f}")
print()
print("Confusion matrix:")
print(f"  True negatives  (survived, no alarm) : {tn:>7,}")
print(f"  False positives (survived, alarmed)  : {fp:>7,}")
print(f"  False negatives (died, MISSED)       : {fn:>7,}")
print(f"  True positives  (died, alarmed)      : {tp:>7,}")
print()
print(f"Comparison          : logistic regression ROC-AUC {logreg_auc:.4f} vs {base_model_name} {auc:.4f}")
print()
top_cut = np.quantile(proba, 0.90)
top = proba >= top_cut
print("Honesty check (highest-risk 10% of test patients):")
print(f"  model now says they face  : {proba[top].mean():.1%} risk")
print(f"  before calibration it said: {raw_proba[top].mean():.1%} risk")
print(f"  they actually died at     : {y_test[top].mean():.1%}")
print()
print("Charts saved:")
for filename in sorted(os.listdir(CHART_DIR)):
    print(f"  {os.path.join(CHART_DIR, filename)}")
