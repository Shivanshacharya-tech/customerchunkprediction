
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "customer_churn_feature_engineered.csv"
)

df = pd.read_csv(DATA_FILE)

TARGET = "churn_risk_score"

print("========== TARGET LEAKAGE AUDIT ==========")

# 1. Churn percentage by categorical feature
categorical_columns = [
    "membership_category",
    "feedback",
    "complaint_status",
    "past_complaint",
    "used_special_discount",
    "offer_application_preference",
    "joined_through_referral"
]

for col in categorical_columns:

    if col not in df.columns:
        continue

    print(f"\n========== {col.upper()} ==========")

    result = (
        df.groupby(col, dropna=False)[TARGET]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )

    result["churn_percentage"] = result["mean"] * 100

    print(
        result[["count", "churn_percentage"]].round(2)
    )

# 2. Numerical correlation with target
print("\n========== NUMERICAL CORRELATION ==========")

numeric_df = df.select_dtypes(include="number")

correlations = (
    numeric_df.corr()[TARGET]
    .drop(TARGET)
    .sort_values(key=abs, ascending=False)
)

print(correlations.round(4))

# 3. Check for constant or almost constant columns
print("\n========== LOW VARIANCE FEATURES ==========")

for col in df.columns:

    if col == TARGET:
        continue

    unique_count = df[col].nunique(dropna=False)

    if unique_count <= 1:
        print(f"{col}: CONSTANT FEATURE")

print("\n========== AUDIT COMPLETED ==========")
