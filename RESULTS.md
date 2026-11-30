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
shows as one flag). Updated 2026-11-27 for the American Heart Association (AHA)
blood pressure categories (section 9). The risks above did not change: the BP
rules only explain findings, they are not part of the model.

- **Patient 1:** Blood pressure 140/80 mmHg: High BP Stage 2, cardiovascular
  concern (warning). Systolic 140 is Stage 2 and diastolic 80 is Stage 1, so the
  higher category (Stage 2) is used.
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

## 9. Blood pressure rules (AHA categories, added 2026-11-27)

`clinical_rules.py` now names the high-BP category of each reading using the
American Heart Association categories. The model, the 0.07 threshold and the risk
calculation were not changed.

| Category | Systolic | | Diastolic | Shown as |
|---|---|---|---|---|
| Normal | < 120 | and | < 80 | no flag |
| Elevated | 120-129 | and | < 80 | note, not a flag |
| High BP Stage 1 | 130-139 | or | 80-89 | warning flag |
| High BP Stage 2 | >= 140 | or | >= 90 | warning flag |
| Hypertensive crisis | > 180 | and/or | > 120 | URGENT flag: "consult the physician immediately" |

- The overall category uses the **highest** systolic and diastolic readings. When
  they fall into different categories, the **higher** category is used.
- High BP gives **one** flag for the overall category. Low BP readings keep their own
  flags, and the low-BP rules (systolic < 100 warning, <= 90 URGENT; diastolic < 60
  warning, < 40 URGENT) are unchanged.
- Change from before: systolic 130-139 and diastolic 80-89 used to count as normal;
  they are now a Stage 1 warning. Crisis now needs **more than** 180 / 120 (before:
  180 / 120 or more).
- The "normal patient" in the `clinical_rules.py` tests was changed from 132/84 (now
  Stage 1) to 118/76 (AHA Normal).

Test output (`py -3.13 clinical_rules.py`): all 10 AHA category checks and 6 flag/note
checks passed, `0 failure(s)`. `py -3.13 test_cases.py`: 3/3 PASS, risks unchanged
(2.8%, 43.0%, 2.8%).

## 10. Nursing assessment, nursing diagnoses and prevention (added 2026-11-30)

New rule-based features in `clinical_rules.py` and `app.py`. **The model, the 0.07
threshold and the risk calculation did not change**: these features never feed the model.

- **Nursing assessment card** (not in the dataset, so not used by the AI): how the patient
  says they feel, their own words, symptoms (chest pain, shortness of breath, one-sided
  weakness, slurred speech and more), pain score 0-10, skin colour, capillary refill,
  family history.
- **"Feels fine, but the data disagrees" alert**: shown when the patient says they feel
  fine but there are abnormal findings or a Moderate/High risk.
- **Suggested nursing diagnoses** (NANDA-I style labels with "related to" cues), for
  example Impaired Gas Exchange, Decreased Cardiac Output, Risk for Shock, Risk for
  Ineffective Cerebral Tissue Perfusion, Hyperthermia, Acute Pain.
- **Watch for and prevent**: possible complications (respiratory failure, shock,
  dangerous heart rhythm / cardiac arrest, stroke, sepsis, and others), each with
  "prevent by" nursing actions.
- New demo patient **"I feel fine"**: 62 F, BP 160/100, says she is okay; risk 0.55% (Low),
  but the alert and the High BP Stage 2 flag still warn the nurse.

Checks run on 2026-11-30: `clinical_rules.py` 0 failure(s); `test_cases.py` 3/3 PASS with
unchanged risks (2.8%, 43.0%, 2.8%); app click-through of all four demo patients and the
Evaluation flow with 0 errors; a pain score of 12 is rejected.
