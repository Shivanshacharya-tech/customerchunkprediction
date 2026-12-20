
import pandas as pd
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "customer_churn_intermediate.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "customer_churn_negative_treated.csv"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n========== NEGATIVE VALUE TREATMENT ==========")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# ============================================================
# 3. IDENTIFY NEGATIVE VALUE COLUMNS
# ============================================================

negative_cols = [
    "avg_time_spent",
    "points_in_wallet",
    "avg_frequency_login_days"
]


# ============================================================
# 4. CREATE NEGATIVE VALUE INDICATORS
# ============================================================

print("\n========== CREATING NEGATIVE FLAGS ==========")

for col in negative_cols:

    flag_col = f"negative_{col}_flag"

    df[flag_col] = (df[col] < 0).astype(int)

    print(
        f"{flag_col}: "
        f"{df[flag_col].sum()} negative records"
    )


# ============================================================
# 5. REPLACE NEGATIVE VALUES WITH NaN
# ============================================================

print("\n========== REPLACING INVALID VALUES ==========")

for col in negative_cols:

    count = (df[col] < 0).sum()

    df.loc[df[col] < 0, col] = float("nan")

    print(f"{col}: {count} values replaced with NaN")


# ============================================================
# 6. MEDIAN IMPUTATION
# ============================================================

print("\n========== MEDIAN IMPUTATION ==========")

for col in negative_cols:

    median_value = df[col].median()

    missing_before = df[col].isna().sum()

    df[col] = df[col].fillna(median_value)

    print(f"{col}")
    print(f"Median used: {median_value:.2f}")
    print(f"Values imputed: {missing_before}")


# ============================================================
# 7. VALIDATION
# ============================================================

print("\n========== VALIDATION ==========")

for col in negative_cols:

    print(f"\n{col}")

    print("Remaining missing:", df[col].isna().sum())

    print("Remaining negative:", (df[col] < 0).sum())


# ============================================================
# 8. SAVE TREATED DATASET
# ============================================================

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== TREATMENT COMPLETED ==========")

print("Final dataset shape:", df.shape)

print("Saved dataset:", OUTPUT_PATH)
