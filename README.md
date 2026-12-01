# VitalSense

**Live app: https://vitalsense-sac.streamlit.app**

VitalSense estimates an adult ICU patient's **probability of critical deterioration**
(in-hospital death, the dataset's `hospital_death` column) from bedside nursing
assessment data: vital signs, Glasgow Coma Scale, ventilation and medical history.

> **Decision-support tool only. Adults (18+) only. Not a diagnosis and not a
> substitute for clinical judgment.**

VitalSense is a **mobile-first web app**: a nurse can open the link on a phone at the
bedside, or on a laptop. It has these screens:

| Screen | What it does |
|---|---|
| **Welcome tour** | 4 short cards shown the first time the app is opened in a browser (Skip or Get started). "Replay the welcome tour" shows it again |
| **Home** | Landing page: what VitalSense does, the nurse's story behind it, how a bedside check works, who it is for, and 4 demo patients |
| **Assess** | A 6-step wizard, one screen at a time: Patient, Vital signs, Neuro (GCS), Nursing check, History, Review. Entries are kept when moving between steps; Review has an Edit button for each section |
| **Results** | One-line status (Act now / Needs attention / Stable), risk %, vital-sign tiles, and tabs for Findings, Nursing diagnoses, Prevent and Plan. Save baseline, Re-assess, Download summary, New patient |
| **Compare** | Evaluation: the saved baseline vs the newest assessment (Improved / Unchanged / Worsened) |
| **How it works** | System architecture (AI model and clinical rules side by side) and ADPIE |
| **About** | Dataset, model metrics and limitations |

The app follows the nursing process (ADPIE):

| Step | In the app |
|---|---|
| **Assessment** | The 6-step wizard: patient profile, 24-hour vital signs, GCS, nursing check (how the patient says they feel, symptoms, pain score, skin, capillary refill), medical and family history, then Review |
| **Diagnosis** | Risk of critical deterioration during this hospital stay (%), risk band (High / Moderate / Low), abnormal findings, suggested nursing diagnoses (NANDA-I style), and a "feels fine, but the data disagrees" alert |
| **Planning** | "Watch for and prevent": possible complications with prevention actions, and suggested nursing priorities for each flagged body system |
| **Evaluation** | Save a baseline, re-assess later, and compare before and after |

**What the AI does and what the rules do.** The machine learning model predicts only
the overall risk %, from the 27 dataset inputs. Everything else (abnormal flags, nursing
diagnoses, complications to watch for, prevention actions, nursing priorities, and the
nursing check) comes from simple clinical rules in `clinical_rules.py`. The
nursing check is **not** used by the model, because the training data does
not contain it.

How the risk band is chosen: **High** if risk >= the saved alarm threshold (7%),
**Moderate** if risk >= half of it (3.5%), otherwise **Low**. The app compares the
risk with the saved threshold. It never uses the model's `.predict()`.

## Dataset

- **WiDS Datathon 2020**, `training_v2.csv`: 91,713 ICU patient records.
  Column meanings are in `WiDS Datathon 2020 Dictionary.csv`.
- 170 records with a known age under 18 are removed, which leaves **91,543** records.
- The model uses **27 bedside inputs**: age, gender, BMI, elective surgery,
  ventilated, highest and lowest heart rate, respiratory rate, temperature,
  systolic and diastolic BP, lowest SpO2, the three GCS parts, and 8 history items.
- The APACHE death-probability columns (`apache_4a_hospital_death_prob`,
  `apache_4a_icu_death_prob`) are **not** used as inputs.

The CSV files are not included in the code. Put `training_v2.csv` and the
dictionary CSV in the project folder before running the pipeline.

## Install

Requires Python 3.13 (tested with 3.13.5).

```
py -3.13 -m pip install -r requirements.txt
```

## Run the pipeline (in this order)

Run each command from the project folder.

| # | Command | What it does | Output |
|---|---|---|---|
| 1 | `py -3.13 select_features.py` | Keeps the bedside columns and removes patients under 18 | `vitalsense_data.csv` |
| 2 | `py -3.13 preprocess.py` | 80/20 stratified train/test split (`random_state=42`) | `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `train_stats.json` (training death rate for the app) |
| 3 | `py -3.13 train_model.py` | Compares logistic regression and random forest with 5-fold CV on the training set, calibrates the winner, tunes the threshold on training data only | `vitalsense_model.joblib`, `feature_columns.json` |
| 4 | `py -3.13 evaluate.py` | Scores the untouched test set and draws the slide charts | `charts/` folder |

Optional checks:

- `py -3.13 explore_data.py`: first look at the raw dataset (size, death rate, missing data)
- `py -3.13 audit.py`: checks the project rules (no test-set leakage, no APACHE columns, adults only, and so on)
- `py -3.13 clinical_rules.py`: tests the abnormal-flag and nursing-priority rules
- `py -3.13 test_cases.py`: runs three example patients through the same code the app uses

Step 3 takes several minutes and creates a model file of about 93 MB.

## Start the app

```
py -3.13 -m streamlit run app.py
```

Then open http://localhost:8501 in a browser. To try it on a phone on the same Wi-Fi,
open the **Network URL** that Streamlit prints. The same app is online at
https://vitalsense-sac.streamlit.app (Streamlit Community Cloud, updated on every push). The theme is set in `.streamlit/config.toml`.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit multi-page web app (welcome tour, Home, Assess wizard, Results, Compare, How it works, About). Layout and display only |
| `app_backup.py` | The previous single-page version of the app, kept for reference |
| `vitalsense_core.py` | Input checks, building the model's input row, risk band. Shared by `app.py` and `test_cases.py` |
| `clinical_rules.py` | Rule-based abnormal flags, nursing diagnoses, complications to watch for and prevention, nursing priorities, and the nursing assessment rules. Separate from the ML model |
| `RESULTS.md` | Real numbers from the latest `evaluate.py` and `test_cases.py` runs |

## Limitations

- Adults only: the dataset's youngest patient is 16, so there is no data for children.
- Trained on ICU patients, mostly from US hospitals: a proof of concept, not validated for Philippine hospitals.
- The app keeps the patient and baseline only while the browser is open; it does not save patient records.
- The model does not use family history, symptoms, pain or skin findings; these feed the rules only.
- Decision support only: the nurse and physician make every clinical decision.
