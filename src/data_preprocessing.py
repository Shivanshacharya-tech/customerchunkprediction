
from datasets import load_dataset
import pandas as pd
import numpy as np
import os

print("Loading customer dataset...")

# Load Hugging Face dataset
ds = load_dataset("d0r1h/customer_churn")
df = ds["train"].to_pandas()

print("Original shape:", df.shape)

# Create a copy
df_clean = df.copy()

# 1. Remove unique security identifier
df_clean.drop(
    columns=["security_no"],
    inplace=True
)

# 2. Create referral availability feature
df_clean["has_referral_id"] = (
    df_clean["referral_id"] != "xxxxxxxx"
).astype(int)

# Remove raw referral ID
df_clean.drop(
    columns=["referral_id"],
    inplace=True
)

# 3. Replace placeholder values
placeholder_columns = [
    "joined_through_referral",
    "medium_of_operation"
]

for column in placeholder_columns:
    df_clean[column] = df_clean[column].replace(
        "?",
        np.nan
    )

# 4. Replace special login value
df_clean["days_since_last_login"] = (
    df_clean["days_since_last_login"]
    .replace(-999, np.nan)
)

# 5. Convert login frequency to numeric
df_clean["avg_frequency_login_days"] = (
    pd.to_numeric(
        df_clean["avg_frequency_login_days"],
        errors="coerce"
    )
)

# 6. Preserve negative values but flag them
df_clean["negative_time_flag"] = (
    df_clean["avg_time_spent"] < 0
).astype(int)

df_clean["negative_wallet_flag"] = (
    df_clean["points_in_wallet"] < 0
).astype(int)

# 7. Convert date columns
df_clean["joining_date"] = pd.to_datetime(
    df_clean["joining_date"],
    errors="coerce"
)

# Print results
print("\n========== CLEANED DATASET ==========")
print("Shape:", df_clean.shape)

print("\nMissing values:")
print(df_clean.isnull().sum())

print("\nData types:")
print(df_clean.dtypes)

print("\nNegative time records:")
print(df_clean["negative_time_flag"].sum())

print("\nNegative wallet records:")
print(df_clean["negative_wallet_flag"].sum())

# Save intermediate dataset
os.makedirs("data/processed", exist_ok=True)

df_clean.to_csv(
    "data/processed/customer_churn_intermediate.csv",
    index=False
)



print("\n========== NEGATIVE VALUE ANALYSIS ==========")

print("\nNegative avg_time_spent by target:")
print(
    df_clean[df_clean["avg_time_spent"] < 0]
    .groupby("churn_risk_score")["avg_time_spent"]
    .agg(["count", "mean", "min", "max"])
)

print("\nNegative points_in_wallet by target:")
print(
    df_clean[df_clean["points_in_wallet"] < 0]
    .groupby("churn_risk_score")["points_in_wallet"]
    .agg(["count", "mean", "min", "max"])
)

print("\nNegative login frequency by target:")
print(
    df_clean[df_clean["avg_frequency_login_days"] < 0]
    .groupby("churn_risk_score")["avg_frequency_login_days"]
    .agg(["count", "mean", "min", "max"])
)


print("\nIntermediate dataset saved successfully!")

