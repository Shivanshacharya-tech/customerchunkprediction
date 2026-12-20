
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "customer_churn_intermediate.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "negative_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD CLEANED DATASET
# ============================================================

print("\n========== LOADING CLEANED DATASET ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found at: {DATA_PATH}\n"
        "Please check the dataset filename and location."
    )

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ============================================================
# 3. IDENTIFY NEGATIVE VALUE COLUMNS
# ============================================================

negative_cols = [
    "avg_time_spent",
    "points_in_wallet",
    "avg_frequency_login_days"
]

for col in negative_cols:
    if col not in df.columns:
        raise ValueError(f"Required column missing: {col}")


# ============================================================
# 4. NEGATIVE VALUE COUNTS
# ============================================================

print("\n========== NEGATIVE VALUE COUNTS ==========")

negative_counts = []

for col in negative_cols:

    count = (df[col] < 0).sum()

    percentage = (count / len(df)) * 100

    negative_counts.append({
        "feature": col,
        "negative_count": count,
        "percentage": round(percentage, 2)
    })

    print(f"{col}: {count} ({percentage:.2f}%)")

negative_summary = pd.DataFrame(negative_counts)

negative_summary.to_csv(
    OUTPUT_DIR / "negative_value_counts.csv",
    index=False
)


# ============================================================
# 5. NEGATIVE VS NON-NEGATIVE STATISTICS
# ============================================================

print("\n========== NEGATIVE VS NON-NEGATIVE ANALYSIS ==========")

distribution_results = []

for col in negative_cols:

    negative_stats = df.loc[df[col] < 0, col].describe()

    positive_stats = df.loc[df[col] >= 0, col].describe()

    print(f"\nFeature: {col}")

    print("\nNegative values:")
    print(negative_stats)

    print("\nNon-negative values:")
    print(positive_stats)

    for group, stats in [
        ("negative", negative_stats),
        ("non_negative", positive_stats)
    ]:
        distribution_results.append({
            "feature": col,
            "group": group,
            "count": stats["count"],
            "mean": stats["mean"],
            "std": stats["std"],
            "min": stats["min"],
            "25%": stats["25%"],
            "median": stats["50%"],
            "75%": stats["75%"],
            "max": stats["max"]
        })

pd.DataFrame(distribution_results).to_csv(
    OUTPUT_DIR / "negative_distribution_analysis.csv",
    index=False
)


# ============================================================
# 6. NEGATIVE VALUES BY CHURN TARGET
# ============================================================

print("\n========== NEGATIVE VALUES BY CHURN TARGET ==========")

churn_results = []

for col in negative_cols:

    negative_records = df[df[col] < 0]

    grouped = negative_records.groupby(
        "churn_risk_score"
    )[col].agg(["count", "mean", "min", "max"])

    print(f"\n{col}:")
    print(grouped)

    grouped.to_csv(
        OUTPUT_DIR / f"{col}_by_churn.csv"
    )

    for target, row in grouped.iterrows():
        churn_results.append({
            "feature": col,
            "churn_risk_score": target,
            "count": row["count"],
            "mean": row["mean"],
            "min": row["min"],
            "max": row["max"]
        })

pd.DataFrame(churn_results).to_csv(
    OUTPUT_DIR / "negative_values_by_churn.csv",
    index=False
)


# ============================================================
# 7. CHURN RATE: NEGATIVE VS NON-NEGATIVE
# ============================================================

print("\n========== CHURN RATE COMPARISON ==========")

churn_rate_results = []

for col in negative_cols:

    temp = df.copy()

    temp["negative_flag"] = (
        temp[col] < 0
    ).astype(int)

    result = temp.groupby("negative_flag")[
        "churn_risk_score"
    ].agg(["count", "mean"])

    result.index = ["non_negative", "negative"]

    print(f"\n{col}:")
    print(result)

    for group, row in result.iterrows():
        churn_rate_results.append({
            "feature": col,
            "group": group,
            "count": row["count"],
            "churn_mean": row["mean"]
        })

pd.DataFrame(churn_rate_results).to_csv(
    OUTPUT_DIR / "churn_rate_comparison.csv",
    index=False
)


# ============================================================
# 8. NEGATIVE VALUE OVERLAP ANALYSIS
# ============================================================

print("\n========== NEGATIVE VALUE OVERLAP ==========")

flag_cols = []

for col in negative_cols:

    flag_col = f"negative_{col}"

    df[flag_col] = (
        df[col] < 0
    ).astype(int)

    flag_cols.append(flag_col)

overlap = df.groupby(flag_cols).size().reset_index(
    name="record_count"
)

print(overlap)

overlap.to_csv(
    OUTPUT_DIR / "negative_value_overlap.csv",
    index=False
)


# ============================================================
# 9. CORRELATION BETWEEN NEGATIVE FLAGS
# ============================================================

print("\n========== NEGATIVE FLAG CORRELATION ==========")

correlation = df[flag_cols].corr()

print(correlation)

correlation.to_csv(
    OUTPUT_DIR / "negative_flag_correlation.csv"
)


# ============================================================
# 10. SAMPLE NEGATIVE RECORDS
# ============================================================

print("\n========== SAMPLE NEGATIVE RECORDS ==========")

sample_cols = [
    "age",
    "membership_category",
    "days_since_last_login",
    "avg_transaction_value",
    "churn_risk_score"
]

sample_cols = [
    col for col in sample_cols if col in df.columns
]

for col in negative_cols:

    print(f"\nNegative samples for {col}:")

    samples = df.loc[
        df[col] < 0,
        [col] + sample_cols
    ].head(20)

    print(samples.to_string(index=False))

    samples.to_csv(
        OUTPUT_DIR / f"{col}_negative_samples.csv",
        index=False
    )


# ============================================================
# 11. QUANTILE ANALYSIS
# ============================================================

print("\n========== NUMERICAL QUANTILE ANALYSIS ==========")

quantiles = df[negative_cols].quantile([
    0,
    0.01,
    0.05,
    0.25,
    0.50,
    0.75,
    0.95,
    0.99,
    1
])

print(quantiles)

quantiles.to_csv(
    OUTPUT_DIR / "negative_value_quantiles.csv"
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n========== NEGATIVE VALUE ANALYSIS COMPLETED ==========")

print("Total records:", len(df))

print("\nNegative value summary:")
print(negative_summary)

print("\nAll analysis files saved inside:")
print(OUTPUT_DIR)
