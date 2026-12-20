
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "customer_churn_negative_treated.csv"
)

df = pd.read_csv(DATA_PATH)

print("\n========== TREATMENT VERIFICATION ==========")

print("Dataset shape:", df.shape)

cols = [
    "avg_time_spent",
    "points_in_wallet",
    "avg_frequency_login_days"
]

for col in cols:
    print(f"\n{col}")
    print("Missing values:", df[col].isna().sum())
    print("Negative values:", (df[col] < 0).sum())

print("\n========== NEGATIVE FLAGS ==========")

for col in cols:
    flag = f"negative_{col}_flag"
    print(flag, ":", df[flag].sum())

print("\n========== FINAL STATUS ==========")

print("Remaining negative values:",
      sum((df[col] < 0).sum() for col in cols))

print("Total missing values in treated columns:",
      sum(df[col].isna().sum() for col in cols))
