
"""Train, calibrate, and save the VITAL SENSE model.

Pipeline of work:
  1-5  compare logistic regression vs random forest with 5-fold CV + a test score
  6    pick the winner by mean cross-validation ROC-AUC (training set only)
  7    wrap it in CalibratedClassifierCV (sigmoid vs isotonic) and pick the better
  8    re-tune the alarm threshold on out-of-fold CALIBRATED probabilities
  9    score the calibrated model on the untouched test set
  10   save model + threshold + feature order in one file

Run with:  python train_model.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

TARGET = "hospital_death"
MODEL_OUT = "vitalsense_model.joblib"
FEATURES_OUT = "feature_columns.json"
RANDOM_STATE = 42
N_FOLDS = 5
CALIBRATION_FOLDS = 5

TARGET_RECALL = 0.80


def pick_threshold(y_true, proba, target_recall):
    """Sweep cut-offs and return the strictest one that still hits the recall target.

    Strictest = highest threshold, which means the fewest false alarms among
    the options that clear the safety bar.
    """
    sweep = []
    for t in np.round(np.arange(0.01, 0.991, 0.01), 2):
        pred = (proba >= t).astype(int)
        sweep.append(
            {
                "threshold": float(t),
                "recall": recall_score(y_true, pred, pos_label=1),
                "precision": precision_score(y_true, pred, pos_label=1, zero_division=0),
                "flagged": int(pred.sum()),
            }
        )
    feasible = [row for row in sweep if row["recall"] >= target_recall]
    if feasible:
        return max(feasible, key=lambda row: row["threshold"]), sweep, True
    return max(sweep, key=lambda row: row["recall"]), sweep, False


def score_at(y_true, proba, t):
    """Metrics for the death class at one cut-off."""
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(y_true, pred, pos_label=1),
        "precision": precision_score(y_true, pred, pos_label=1, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def print_confusion(row):
    print("  Confusion matrix (rows = truth, cols = predicted):")
    print("              pred 0    pred 1")
    print(f"    true 0  {row['tn']:>8,}  {row['fp']:>8,}")
    print(f"    true 1  {row['fn']:>8,}  {row['tp']:>8,}")


print("=" * 70)
print("STEP 1: LOADING THE SPLITS")
print("=" * 70)
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_test = pd.read_csv("y_test.csv").squeeze("columns")

feature_columns = list(X_train.columns)

print(f"X_train: {X_train.shape[0]:,} x {X_train.shape[1]}")
print(f"X_test:  {X_test.shape[0]:,} x {X_test.shape[1]}")
print(f"train death rate: {y_train.mean() * 100:.3f}%")
print(f"test  death rate: {y_test.mean() * 100:.3f}%")

assert list(X_test.columns) == feature_columns, "X_test columns do not match X_train"

print()
print("=" * 70)
print("STEP 2: BUILDING PIPELINES")
print("=" * 70)

logreg_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]
)

forest_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            RandomForestClassifier(
                class_weight="balanced",
                n_estimators=300,
                min_samples_leaf=20,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
)

pipelines = {
    "LogisticRegression": logreg_pipe,
    "RandomForest": forest_pipe,
}

for name, pipe in pipelines.items():
    print(f"  {name:<20} steps: {' -> '.join(step for step, _ in pipe.steps)}")

print()
print("=" * 70)
print(f"STEP 3: {N_FOLDS}-FOLD STRATIFIED CV ON TRAINING SET (ROC-AUC)")
print("=" * 70)

cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
cv_results = {}

for name, pipe in pipelines.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    cv_results[name] = scores
    folds = "  ".join(f"{s:.4f}" for s in scores)
    print(f"  {name:<20} folds: {folds}")
    print(f"  {'':<20} mean: {scores.mean():.4f}   std: {scores.std():.4f}")

print()
print("=" * 70)
print("STEP 4: FIT ON FULL TRAIN, EVALUATE ON TEST SET (at the 0.50 default)")
print("=" * 70)

test_results = {}

for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    row = score_at(y_test, y_proba, 0.50)
    row["roc_auc"] = auc
    test_results[name] = row

    print()
    print(f"  --- {name} ---")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Recall    : {row['recall']:.4f}   (caught {row['tp']:,} of {row['tp'] + row['fn']:,} real deaths)")
    print(f"  Precision : {row['precision']:.4f}   ({row['tp']:,} of {row['tp'] + row['fp']:,} flagged were deaths)")
    print_confusion(row)

print()
print("=" * 70)
print("STEP 5: SUMMARY (uncalibrated, 0.50 cut-off)")
print("=" * 70)
header = (
    f"{'Model':<20} {'CV AUC':>8} {'CV std':>8} {'Test AUC':>9} "
    f"{'Recall':>8} {'Prec':>8} {'TP':>6} {'FN':>6} {'FP':>7} {'TN':>7}"
)
print(header)
print("-" * len(header))
for name in pipelines:
    cv_s = cv_results[name]
    r = test_results[name]
    print(
        f"{name:<20} {cv_s.mean():>8.4f} {cv_s.std():>8.4f} {r['roc_auc']:>9.4f} "
        f"{r['recall']:>8.4f} {r['precision']:>8.4f} {r['tp']:>6,} {r['fn']:>6,} "
        f"{r['fp']:>7,} {r['tn']:>7,}"
    )

print()
print("=" * 70)
print("STEP 6: PICKING THE MODEL")
print("=" * 70)

best_name = max(cv_results, key=lambda n: cv_results[n].mean())
best_pipe = pipelines[best_name]
best = test_results[best_name]
print(f"Winner by mean CV ROC-AUC (training set only): {best_name} ({cv_results[best_name].mean():.4f})")
print(f"  (its test ROC-AUC, shown for reference only: {best['roc_auc']:.4f})")

print()
print("=" * 70)
print("STEP 7: CALIBRATING (sigmoid vs isotonic)")
print("=" * 70)

calibrators = {
    "sigmoid": CalibratedClassifierCV(
        estimator=best_pipe, method="sigmoid", cv=CALIBRATION_FOLDS, ensemble=False
    ),
    "isotonic": CalibratedClassifierCV(
        estimator=best_pipe, method="isotonic", cv=CALIBRATION_FOLDS, ensemble=False
    ),
}

print("Scoring out-of-fold (nested CV) - this takes a few minutes ...")

oof = {}
for method, model in calibrators.items():
    proba = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    oof[method] = proba
    print(
        f"  {method:<9} Brier {brier_score_loss(y_train, proba):.5f}   "
        f"log-loss {log_loss(y_train, proba):.5f}   "
        f"ROC-AUC {roc_auc_score(y_train, proba):.4f}"
    )

oof_raw = cross_val_predict(
    best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
)[:, 1]
print(
    f"  {'none':<9} Brier {brier_score_loss(y_train, oof_raw):.5f}   "
    f"log-loss {log_loss(y_train, oof_raw):.5f}   "
    f"ROC-AUC {roc_auc_score(y_train, oof_raw):.4f}   <- uncalibrated baseline"
)

cal_method = min(oof, key=lambda m: brier_score_loss(y_train, oof[m]))
print()
print(f"Chosen calibration: {cal_method} (lowest Brier score)")

print()
print("=" * 70)
print("STEP 8: RE-TUNING THE THRESHOLD ON CALIBRATED PROBABILITIES")
print("=" * 70)
print(f"Target: recall >= {TARGET_RECALL:.0%} on the death class")

chosen, sweep, reached = pick_threshold(y_train, oof[cal_method], TARGET_RECALL)
if not reached:
    print("WARNING: target recall not reachable; using the highest-recall threshold.")
THRESHOLD = chosen["threshold"]

print()
print("Out-of-fold sweep (every 5th candidate up to 0.50):")
print(f"  {'thresh':>7} {'recall':>8} {'precision':>10} {'flagged':>9}")
for row in [r for r in sweep if r["threshold"] <= 0.50][::5]:
    mark = "  <- chosen" if row["threshold"] == THRESHOLD else ""
    print(
        f"  {row['threshold']:>7.2f} {row['recall']:>8.4f} "
        f"{row['precision']:>10.4f} {row['flagged']:>9,}{mark}"
    )
if THRESHOLD not in [r["threshold"] for r in sweep if r["threshold"] <= 0.50][::5]:
    print(
        f"  {chosen['threshold']:>7.2f} {chosen['recall']:>8.4f} "
        f"{chosen['precision']:>10.4f} {chosen['flagged']:>9,}  <- chosen"
    )

print()
print(f"Chosen threshold: {THRESHOLD:.2f}  (tuned on calibrated out-of-fold training probabilities)")
print(f"  out-of-fold recall    : {chosen['recall']:.4f}")
print(f"  out-of-fold precision : {chosen['precision']:.4f}")

print()
print("=" * 70)
print("STEP 9: FITTING FINAL CALIBRATED MODEL AND SCORING TEST SET")
print("=" * 70)

calibrated = CalibratedClassifierCV(
    estimator=best_pipe, method=cal_method, cv=CALIBRATION_FOLDS, ensemble=False
)
calibrated.fit(X_train, y_train)

uncalibrated_pipe = calibrated.calibrated_classifiers_[0].estimator

cal_proba = calibrated.predict_proba(X_test)[:, 1]
raw_proba = uncalibrated_pipe.predict_proba(X_test)[:, 1]

cal_auc = roc_auc_score(y_test, cal_proba)
raw_auc = roc_auc_score(y_test, raw_proba)
cal_row = score_at(y_test, cal_proba, THRESHOLD)

print(f"  Calibration method : {cal_method}")
print(f"  Threshold          : {THRESHOLD:.2f}")
print(f"  ROC-AUC            : {cal_auc:.4f}   (uncalibrated was {raw_auc:.4f})")
print(f"  Recall             : {cal_row['recall']:.4f}   (caught {cal_row['tp']:,} of {cal_row['tp'] + cal_row['fn']:,} real deaths)")
print(f"  Precision          : {cal_row['precision']:.4f}   ({cal_row['tp']:,} of {cal_row['tp'] + cal_row['fp']:,} alarms were real)")
print(f"  Brier score        : {brier_score_loss(y_test, cal_proba):.5f}   (uncalibrated {brier_score_loss(y_test, raw_proba):.5f}, lower is better)")
print_confusion(cal_row)

print()
print("  Highest-risk patients, predicted vs actual (top 10% by risk):")
top_cut = np.quantile(cal_proba, 0.90)
top_mask = cal_proba >= top_cut
print(f"    calibrated average prediction: {cal_proba[top_mask].mean():.1%}")
print(f"    uncalibrated average        : {raw_proba[top_mask].mean():.1%}")
print(f"    actually died               : {y_test[top_mask].mean():.1%}")

print()
print("=" * 70)
print("STEP 10: SAVING")
print("=" * 70)

bundle = {
    "pipeline": calibrated,
    "threshold": THRESHOLD,
    "feature_columns": feature_columns,
    "model_name": f"{best_name} + {cal_method} calibration",
    "base_model_name": best_name,
    "calibration_method": cal_method,
    "uncalibrated_pipeline": uncalibrated_pipe,
    "target_recall": TARGET_RECALL,
    "metrics": {
        "cv_roc_auc_mean": float(cv_results[best_name].mean()),
        "test_roc_auc": float(cal_auc),
        "test_roc_auc_uncalibrated": float(raw_auc),
        "test_recall_at_threshold": float(cal_row["recall"]),
        "test_precision_at_threshold": float(cal_row["precision"]),
        "test_brier": float(brier_score_loss(y_test, cal_proba)),
        "test_brier_uncalibrated": float(brier_score_loss(y_test, raw_proba)),
    },
}

joblib.dump(bundle, MODEL_OUT)
print(f"  saved {MODEL_OUT}  ({os.path.getsize(MODEL_OUT) / 1024**2:,.1f} MB)")
print(f"    pipeline  : {bundle['model_name']} (fitted)")
print(f"    threshold : {THRESHOLD:.2f}")
print(f"    features  : {len(feature_columns)} names, in order")

with open(FEATURES_OUT, "w", encoding="utf-8") as f:
    json.dump(feature_columns, f, indent=2)
print(f"  saved {FEATURES_OUT}  ({len(feature_columns)} features, in order)")

print()
print("To use it later:")
print("  import joblib, pandas as pd")
print(f"  b = joblib.load('{MODEL_OUT}')")
print("  row = pd.DataFrame([patient], columns=b['feature_columns'])")
print("  risk = b['pipeline'].predict_proba(row)[0, 1]   # now an honest percentage")
print("  at_risk = risk >= b['threshold']                # use this, not .predict()")
