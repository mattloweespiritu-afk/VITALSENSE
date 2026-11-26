
"""Quick exploration of the WiDS Datathon 2020 ICU dataset."""

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

CSV_PATH = "training_v2.csv"

df = pd.read_csv(CSV_PATH)

print("=" * 60)
print("SHAPE")
print("=" * 60)
print(f"Rows:    {df.shape[0]:,}")
print(f"Columns: {df.shape[1]:,}")

print()
print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print()
print("=" * 60)
print("hospital_death COUNTS")
print("=" * 60)
counts = df["hospital_death"].value_counts().sort_index()
percents = df["hospital_death"].value_counts(normalize=True).sort_index() * 100
for label in counts.index:
    print(f"  {label}: {counts[label]:>7,}  ({percents[label]:.2f}%)")

print()
print("=" * 60)
print("TOP 20 COLUMNS BY MISSING VALUES")
print("=" * 60)
missing = df.isna().sum().sort_values(ascending=False).head(20)
for col, n_missing in missing.items():
    pct = n_missing / len(df) * 100
    print(f"  {col:<35} {n_missing:>7,}  ({pct:5.1f}%)")
