
from datasets import load_dataset
import pandas as pd

# Load dataset
ds = load_dataset("d0r1h/customer_churn")
df = ds["train"].to_pandas()

print("\n========== COLUMN AUDIT ==========")

for col in df.columns:
    print(
        f"{col:35} "
        f"Type: {str(df[col].dtype):10} "
        f"Unique: {df[col].nunique():6} "
        f"Missing: {df[col].isnull().sum()}"
    )

# Check suspicious identifier columns
print("\n========== IDENTIFIER ANALYSIS ==========")

for col in ["security_no", "referral_id"]:
    print(f"\n{col}")
    print("Unique values:", df[col].nunique())
    print(df[col].value_counts().head(10))

# Check numerical anomalies
print("\n========== NUMERICAL ANOMALIES ==========")

for col in [
    "age",
    "days_since_last_login",
    "avg_time_spent",
    "avg_transaction_value",
    "points_in_wallet"
]:
    print(f"\n{col}")
    numeric = pd.to_numeric(df[col], errors="coerce")

    print("Negative values:", (numeric < 0).sum())
    print("Minimum:", numeric.min())
    print("Maximum:", numeric.max())

# Investigate average login frequency
print("\n========== LOGIN FREQUENCY VALUES ==========")
print(
    df["avg_frequency_login_days"]
    .value_counts(dropna=False)
    .head(20)
)

# Check special placeholder values
print("\n========== POTENTIAL PLACEHOLDERS ==========")

for col in df.select_dtypes(include=["object", "str"]).columns:
    values = df[col].astype(str)

    for placeholder in ["?", "Unknown", "Error", "xxxxxxxx"]:
        count = values.str.lower().eq(placeholder.lower()).sum()

        if count > 0:
            print(f"{col}: {placeholder} = {count}")

print("\nFeature audit completed!")
