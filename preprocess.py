
"""Encode gender and make a stratified 80/20 train/test split.

Missing values are deliberately LEFT AS-IS here. They get filled during
training by a SimpleImputer(strategy="median") inside a scikit-learn Pipeline,
so the median is learned from the training fold only (no leakage from the test
set) and ships inside the saved model file for the GUI.

Run with:  python preprocess.py
"""

import json

import pandas as pd
from sklearn.model_selection import train_test_split

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

CSV_IN = "vitalsense_data.csv"
TARGET = "hospital_death"
GENDER_MAP = {"M": 1, "F": 0}
TEST_SIZE = 0.20
RANDOM_STATE = 42
STATS_FILE = "train_stats.json"  # training death rate for the app (train data only)

print("=" * 60)
print("STEP 1: LOADING")
print("=" * 60)
df = pd.read_csv(CSV_IN)
print(f"Loaded {CSV_IN}: {df.shape[0]:,} rows x {df.shape[1]} columns")

print()
print("=" * 60)
print("STEP 2: ENCODING gender (M=1, F=0)")
print("=" * 60)
print("Before:")
print(df["gender"].value_counts(dropna=False).to_string())

df["gender"] = df["gender"].map(GENDER_MAP)

print()
print("After:")
print(df["gender"].value_counts(dropna=False).to_string())
print(f"Still missing: {int(df['gender'].isna().sum()):,}  (left for the imputer)")

print()
print("=" * 60)
print("STEP 3: SPLITTING FEATURES (X) FROM TARGET (y)")
print("=" * 60)
X = df.drop(columns=[TARGET])
y = df[TARGET]
print(f"X: {X.shape[0]:,} rows x {X.shape[1]} columns")
print(f"y: {y.shape[0]:,} values ({TARGET})")
print(f"Overall {TARGET} rate: {y.mean() * 100:.2f}%")

print()
print("=" * 60)
print("STEP 4: TRAIN / TEST SPLIT (80 / 20, stratified)")
print("=" * 60)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)

for name, frame in [
    ("X_train", X_train),
    ("X_test", X_test),
    ("y_train", y_train),
    ("y_test", y_test),
]:
    shape = f"{frame.shape[0]:,} x {frame.shape[1]}" if frame.ndim == 2 else f"{frame.shape[0]:,}"
    print(f"  {name:<8} {shape}")

print()
print(f"  train rows: {len(X_train):,}  ({len(X_train) / len(X) * 100:.1f}%)")
print(f"  test rows:  {len(X_test):,}  ({len(X_test) / len(X) * 100:.1f}%)")

print()
print("=" * 60)
print(f"STEP 5: {TARGET} RATIO IN EACH SPLIT")
print("=" * 60)
for name, labels in [("full", y), ("train", y_train), ("test", y_test)]:
    n_died = int(labels.sum())
    n_lived = len(labels) - n_died
    print(
        f"  {name:<6} 0={n_lived:>6,}  1={n_died:>6,}   death rate = {labels.mean() * 100:.3f}%"
    )

print()
print("=" * 60)
print("STEP 6: SAVING")
print("=" * 60)
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_frame().to_csv("y_train.csv", index=False)
y_test.to_frame().to_csv("y_test.csv", index=False)
for filename in ["X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"]:
    print(f"  saved {filename}")

# The app shows "N x the average risk". It only needs ONE number, the training
# death rate, so it is saved here in a tiny file. The app then does not need
# the patient-level CSVs (which are not uploaded to GitHub).
train_stats = {
    "train_death_rate": float(y_train.mean()),
    "train_rows": int(len(y_train)),
    "train_deaths": int(y_train.sum()),
}
with open(STATS_FILE, "w", encoding="utf-8") as handle:
    json.dump(train_stats, handle, indent=2)
print(f"  saved {STATS_FILE}: {train_stats}")

print()
print("Missing values were NOT filled: SimpleImputer(median) goes inside the")
print("training Pipeline so it fits on train data only and saves with the model.")
