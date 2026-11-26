"""Keep only the columns VITAL SENSE needs, then save them to vitalsense_data.csv.

Run with:  python select_features.py
"""

import sys

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

CSV_IN = "training_v2.csv"
CSV_OUT = "vitalsense_data.csv"

KEEP_COLUMNS = [
    "d1_heartrate_max",
    "d1_heartrate_min",
    "d1_resprate_max",
    "d1_resprate_min",
    "d1_spo2_min",
    "d1_temp_max",
    "d1_temp_min",
    "d1_sysbp_max",
    "d1_sysbp_min",
    "d1_diasbp_max",
    "d1_diasbp_min",
    "gcs_eyes_apache",
    "gcs_verbal_apache",
    "gcs_motor_apache",
    "age",
    "gender",
    "bmi",
    "elective_surgery",
    "ventilated_apache",
    "diabetes_mellitus",
    "cirrhosis",
    "hepatic_failure",
    "immunosuppression",
    "leukemia",
    "lymphoma",
    "solid_tumor_with_metastasis",
    "aids",
    "hospital_death",
]

print("=" * 60)
print("STEP 1: LOADING")
print("=" * 60)
df = pd.read_csv(CSV_IN)
print(f"Loaded {CSV_IN}: {df.shape[0]:,} rows x {df.shape[1]:,} columns")

print()
print("=" * 60)
print("STEP 2: CHECKING COLUMN NAMES")
print("=" * 60)
missing_columns = [col for col in KEEP_COLUMNS if col not in df.columns]

if missing_columns:
    print(f"ERROR: {len(missing_columns)} column(s) not found in {CSV_IN}:")
    for col in missing_columns:
        print(f"  - {col}")
    sys.exit(1)

print(f"All {len(KEEP_COLUMNS)} requested columns were found.")

print()
print("=" * 60)
print("STEP 3: SELECTING COLUMNS")
print("=" * 60)
subset = df[KEEP_COLUMNS].copy()
print(f"Kept {subset.shape[1]} columns, dropped {df.shape[1] - subset.shape[1]}.")
print(f"New shape: {subset.shape[0]:,} rows x {subset.shape[1]} columns")

print()
print("=" * 60)
print("STEP 3b: REMOVING PATIENTS UNDER 18 (blank ages are kept)")
print("=" * 60)
age = subset["age"]
n_under_18 = int((age < 18).sum())
n_age_blank = int(age.isna().sum())
keep_rows = age.isna() | (age >= 18)
rows_before = len(subset)
subset = subset[keep_rows].copy()
print(f"Rows before        : {rows_before:,}")
print(f"Removed (age < 18) : {n_under_18:,}")
print(f"Kept with blank age: {n_age_blank:,}")
print(f"Rows after         : {len(subset):,}")
print(f"Youngest known age now: {subset['age'].min():.0f}")

print()
print("=" * 60)
print("STEP 4: MISSING PERCENTAGE PER KEPT COLUMN")
print("=" * 60)
n_rows = len(subset)
missing_pct = subset.isna().sum() / n_rows * 100
for col in KEEP_COLUMNS:
    n_missing = int(subset[col].isna().sum())
    print(f"  {col:<32} {n_missing:>7,} missing  ({missing_pct[col]:5.2f}%)")

worst = missing_pct.idxmax()
print()
print(f"Average missing across kept columns: {missing_pct.mean():.2f}%")
print(f"Worst column: {worst} ({missing_pct[worst]:.2f}%)")

print()
print("=" * 60)
print("STEP 5: SAVING")
print("=" * 60)
subset.to_csv(CSV_OUT, index=False)
print(f"Saved {CSV_OUT}: {subset.shape[0]:,} rows x {subset.shape[1]} columns")
