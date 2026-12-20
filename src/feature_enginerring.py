
import pandas as pd
from pathlib import Path

# ==========================================
# 1. SET PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_negative_treated.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_feature_engineered.csv"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("========== LOADING DATASET ==========")

df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# ==========================================
# 3. JOINING DATE FEATURES
# ==========================================

print("\n========== JOINING DATE FEATURES ==========")

if "joining_date" in df.columns:

    df["joining_date"] = pd.to_datetime(
        df["joining_date"],
        errors="coerce"
    )

    # Extract date-related features
    df["joining_year"] = df["joining_date"].dt.year
    df["joining_month"] = df["joining_date"].dt.month
    df["joining_day"] = df["joining_date"].dt.day
    df["joining_day_of_week"] = df["joining_date"].dt.dayofweek

    # Calculate customer tenure relative to the latest
    # joining date available in this dataset.
    latest_joining_date = df["joining_date"].max()

    if pd.notna(latest_joining_date):
        df["customer_tenure_days"] = (
            latest_joining_date - df["joining_date"]
        ).dt.days
    else:
        df["customer_tenure_days"] = pd.NA

    # Remove original date column
    df.drop(columns=["joining_date"], inplace=True)

    print("Joining date features created.")

# ==========================================
# 4. LAST VISIT TIME FEATURES
# ==========================================

print("\n========== LAST VISIT TIME FEATURES ==========")

if "last_visit_time" in df.columns:

    visit_time = pd.to_datetime(
        df["last_visit_time"].astype("string"),
        format="mixed",
        errors="coerce"
    )

    df["last_visit_hour"] = visit_time.dt.hour
    df["last_visit_minute"] = visit_time.dt.minute

    # Categorize the time of the last visit
    def categorize_time(hour):
        if pd.isna(hour):
            return "Unknown"
        elif 5 <= hour < 12:
            return "Morning"
        elif 12 <= hour < 17:
            return "Afternoon"
        elif 17 <= hour < 21:
            return "Evening"
        else:
            return "Night"

    df["last_visit_period"] = (
        df["last_visit_hour"].apply(categorize_time)
    )

    # Remove original time column
    df.drop(columns=["last_visit_time"], inplace=True)

    print("Last visit time features created.")

# ==========================================
# 5. VERIFY FEATURE ENGINEERING
# ==========================================

print("\n========== FEATURE ENGINEERING SUMMARY ==========")

print("Final dataset shape:", df.shape)

print("\nNew columns:")
new_features = [
    "joining_year",
    "joining_month",
    "joining_day",
    "joining_day_of_week",
    "customer_tenure_days",
    "last_visit_hour",
    "last_visit_minute",
    "last_visit_period"
]

for feature in new_features:
    if feature in df.columns:
        print(feature)

print("\nMissing values in engineered features:")

for feature in new_features:
    if feature in df.columns:
        print(feature, ":", df[feature].isnull().sum())

# ==========================================
# 6. SAVE ENGINEERED DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

print("\n========== SAVING COMPLETE ==========")
print("Saved to:", OUTPUT_FILE)
print("Final dataset shape:", df.shape)
print("\nFeature engineering completed successfully!")
