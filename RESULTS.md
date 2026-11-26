# VitalSense - Results

Every number below was copied from actual program output on 2026-11-24:
`train_model.py` (saved in `train_log.txt`), `evaluate.py`, `test_cases.py`,
`audit.py`, and a read-only check of the data files.

The model was retrained to make the file smaller (section 7). All results below
are for the **new model** (`vitalsense_model.joblib`, 93.4 MB).

## 1. Dataset

| | Value |
|---|---|
| Raw records (`training_v2.csv`) | 91,713 |
| Removed: known age under 18 | 170 |
| Records used (`vitalsense_data.csv`) | 91,543 |
| Model inputs (features) | 27 |
| Training set (80%) | 73,234 records, 6,327 deaths |
| Test set (20%, never used for training) | 18,309 records, 1,582 deaths |

## 2. Class balance

| Outcome | Records | Share |
|---|---|---|
| Survived (`hospital_death = 0`) | 83,634 | 91.36% |
| Died (`hospital_death = 1`) | 7,909 | 8.64% |

The stratified split keeps the same death rate in both sets (train 8.639%, test 8.641%).

## 3. Models compared

| Model | Mean 5-fold CV ROC-AUC (training set) | ROC-AUC on test set |
|---|---|---|
| Logistic regression | 0.8540 (std 0.0033) | 0.8514 |
| Random forest (uncalibrated) | **0.8686** (std 0.0032) | 0.8653 |
| **Random forest + isotonic calibration (saved model)** | - | **0.8649** |

- The winner was chosen by **mean 5-fold CV ROC-AUC on the training set only**:
  the random forest (0.8686) beat logistic regression (0.8540). The test set played
  no part in the choice.
- Fold scores: logistic regression 0.8503, 0.8499, 0.8577, 0.8553, 0.8570;
  random forest 0.8667, 0.8668, 0.8717, 0.8649, 0.8731.

## 4. Saved model on the test set (18,309 patients)

| Metric | Value |
|---|---|
| Alarm threshold | **0.07** (7%). Tuned for >= 80% recall on calibrated out-of-fold **training** probabilities |
| ROC-AUC | **0.8649** |
| Recall (sensitivity) | **0.8306**: caught 1,314 of 1,582 real deaths |
| Precision | **0.2187**: 1,314 of 6,008 alarms were real deaths |
| Specificity | **0.7194** |

On training data (out-of-fold), the threshold of 0.07 gave a recall of 0.8298. On
the untouched test set it gave 0.8306, so the 80% target also holds on new patients.

### Confusion matrix (threshold 0.07)

| | Predicted survive | Predicted death |
|---|---|---|
| **Actually survived** | 12,033 (true negatives) | 4,694 (false alarms) |
| **Actually died** | 268 (missed deaths) | 1,314 (caught deaths) |

## 5. Calibration finding

A random forest trained with `class_weight="balanced"` overstates risk, because it
is deliberately pushed to pay attention to the rare death class. Isotonic
calibration (chosen over sigmoid because it had the lower out-of-fold Brier score,
0.05939 vs 0.05972) corrects the percentages without changing the order of the patients.

| | Before calibration | After isotonic calibration |
|---|---|---|
| Brier score (lower = more honest probabilities) | 0.12689 | **0.05992** |
| Highest-risk 10% of test patients: average predicted risk | 79.0% | **43.4%** |
| ...those patients' actual death rate | 41.7% | 41.7% |

**In one sentence:** before calibration the model said 79% for its highest-risk
patients, but 41.7% of them actually died. After calibration it says 43.4%, so the
percentage shown in the app can be read as a real probability.

## 6. Example patients (`test_cases.py`)

They run through the same code as the app. Bands: High >= 7.0%, Moderate >= 3.5%,
otherwise Low. Risks are shown with two decimals, like the app.

| Patient | Risk | Band | Expected | Result |
|---|---|---|---|---|
| 1. Stable patient (Mrs. Damerae), 77 F | 2.76% | Low | Low | PASS |
| 2. Unstable patient, 68 M, ventilated | 42.97% | High | High | PASS |
| 3. Patient 2 after interventions | 2.75% | Low | Lower than patient 2 | PASS |

Abnormal flags (from `clinical_rules.py`; a vital entered as a single reading
shows as one flag):

- **Patient 1:** Systolic BP 140 mmHg: cardiovascular concern (warning).
- **Patient 2:**
  - Respiratory: respiratory rate (lowest) 24 /min (warning) and (highest) 30 /min
    (URGENT), both with the ventilator caution; SpO2 86% (URGENT).
  - Cardiovascular: heart rate (lowest) 110 /min (warning) and (highest) 135 /min
    (URGENT); systolic BP (lowest) 85 mmHg (URGENT); diastolic BP 50 mmHg (warning).
  - Neurological: GCS total 9 (URGENT).
  - Temperature / infection: temperature 39.4 C (URGENT).
- **Patient 3:** Diastolic BP 50 mmHg: cardiovascular concern (warning). No new
  diastolic value was given after the interventions, so 50 was kept from patient 2.

Patients 1 and 3 have almost the same risk (2.76% vs 2.75%). Isotonic calibration
maps raw scores onto a small number of steps, so similar low-risk patients often
get nearly the same percentage.

## 7. Model size: old vs new

The first model file was 1,339 MB, too big for a reliable demo. Two changes in
`train_model.py`:

1. `CalibratedClassifierCV(..., ensemble=False)`: keeps **one** forest instead of five.
2. `RandomForestClassifier(..., min_samples_leaf=20)`: every leaf must hold at
   least 20 training patients, so the trees are much smaller.

Model selection by cross-validation, calibration and threshold tuning were all
re-run on training data only. The test set was used only for the final scores.

| | Old model | New model |
|---|---|---|
| File size | 1,339.1 MB | **93.4 MB** |
| Threshold | 0.08 | **0.07** |
| Test ROC-AUC | 0.8640 | **0.8649** |
| Test recall | 0.7914 | **0.8306** |
| Test precision | 0.2411 | **0.2187** |
| Missed deaths | 330 | **268** |
| False alarms | 3,941 | **4,694** |
| Brier score (calibrated) | 0.06013 | **0.05992** |

The new model is 93% smaller and ranks patients just as well. With its newly tuned
threshold it catches 62 more deaths, at the cost of 753 more false alarms.

## 8. Charts (in `charts/`, regenerated for the new model)

- `01_confusion_matrix.png`
- `02_roc_curves.png`
- `03_feature_importance.png`
- `04_calibration.png`
