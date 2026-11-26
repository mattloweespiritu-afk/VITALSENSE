"""Audit the VitalSense pipeline outputs for the five project rules.

Checks, using the files the pipeline actually saved:
  (1) no test-set leakage (imputer medians, overlap between train and test)
  (2) the APACHE death-probability columns are not used as features
  (3) the feature order in the model file matches X_train / X_test
  (4) gender is encoded consistently (M=1, F=0, blanks kept)
  (5) only adults (age 18+ or blank age) are in the data

Run after the pipeline, from the project folder:  python audit.py
"""

import json

import joblib
import pandas as pd

raw = pd.read_csv("training_v2.csv")
data = pd.read_csv("vitalsense_data.csv")
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv")
y_test = pd.read_csv("y_test.csv")
b = joblib.load("vitalsense_model.joblib")
with open("feature_columns.json", encoding="utf-8") as f:
    json_cols = json.load(f)

print("--- (2) APACHE probability columns ---")
bad = [c for c in raw.columns if "death_prob" in c]
print("death_prob columns in raw data:", bad)
for name, cols in [("vitalsense_data", data.columns), ("X_train", X_train.columns),
                   ("X_test", X_test.columns), ("bundle", b["feature_columns"])]:
    print(f"  in {name:<16}: {[c for c in cols if c in bad]}")
print("  any 'apache' column in features:", [c for c in b["feature_columns"] if "apache" in c])

print("\n--- (3) feature order ---")
fc = b["feature_columns"]
print("bundle == X_train columns :", fc == list(X_train.columns))
print("bundle == X_test columns  :", fc == list(X_test.columns))
print("bundle == feature_columns.json:", fc == json_cols)
print("calibrated model feature_names_in_ == bundle:",
      list(b["pipeline"].feature_names_in_) == fc)
print("uncalibrated pipeline feature_names_in_ == bundle:",
      list(b["uncalibrated_pipeline"].feature_names_in_) == fc)
print("hospital_death in features:", "hospital_death" in fc)

print("\n--- (4) gender ---")
print("raw values:", raw["gender"].value_counts(dropna=False).to_dict())
for name, X in [("X_train", X_train), ("X_test", X_test)]:
    print(f"{name} values:", X["gender"].value_counts(dropna=False).to_dict())
print("raw M+F total:", int(raw["gender"].isin(["M", "F"]).sum()))

print("\n--- (5) adults only ---")
for name, X in [("vitalsense_data", data), ("X_train", X_train), ("X_test", X_test)]:
    a = X["age"]
    print(f"{name:<16} rows {len(X):>6,}  min age {a.min():.0f}  under 18: {int((a < 18).sum())}"
          f"  blank age: {int(a.isna().sum()):,}")

print("\n--- (1) leakage: data-level checks ---")
print("train + test rows == vitalsense_data rows:", len(X_train) + len(X_test) == len(data))
print("y lengths match X:", len(y_train) == len(X_train), len(y_test) == len(X_test))
print("raw rows per encounter_id unique:", raw["encounter_id"].is_unique)
print("raw patient_id unique:", raw["patient_id"].is_unique)
print("exact duplicate rows in vitalsense_data:", int(data.duplicated().sum()))
both = X_train.merge(X_test.drop_duplicates(), how="inner")
print("exact rows appearing in BOTH train and test:", len(both))
imp = b["uncalibrated_pipeline"].named_steps["imputer"].statistics_
train_med = X_train.median().values
full_med = pd.concat([X_train, X_test]).median().values
print("imputer medians == X_train medians:", bool((abs(imp - train_med) < 1e-9).all()))
print("imputer medians == train+test medians:", bool((abs(imp - full_med) < 1e-9).all()))
print("calibrated model folds:", len(b["pipeline"].calibrated_classifiers_))

print("\n--- bundle ---")
print({k: b[k] for k in ["threshold", "model_name", "calibration_method", "target_recall"]})
print(b["metrics"])
