
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "customer_churn_negative_treated.csv"
)

FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

sns.set_theme(style="whitegrid")


# ============================================================
# 3. TARGET DISTRIBUTION
# ============================================================

print("\n========== TARGET DISTRIBUTION ==========")

print(df["churn_risk_score"].value_counts())

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="churn_risk_score"
)

plt.title("Customer Churn Risk Distribution")
plt.xlabel("Churn Risk Score")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "target_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 4. NUMERICAL FEATURE DISTRIBUTIONS
# ============================================================

print("\n========== NUMERICAL DISTRIBUTIONS ==========")

numerical_columns = [
    "age",
    "days_since_last_login",
    "avg_time_spent",
    "avg_transaction_value",
    "avg_frequency_login_days",
    "points_in_wallet"
]

for column in numerical_columns:

    plt.figure(figsize=(7, 5))

    sns.histplot(
        data=df,
        x=column,
        bins=30,
        kde=True
    )

    plt.title(f"Distribution of {column}")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{column}_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 5. MEMBERSHIP CATEGORY ANALYSIS
# ============================================================

print("\n========== MEMBERSHIP ANALYSIS ==========")

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="membership_category",
    hue="churn_risk_score"
)

plt.title("Membership Category vs Churn Risk")

plt.xticks(rotation=35)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "membership_analysis.png",
    dpi=300
)

plt.close()


# ============================================================
# 6. CUSTOMER FEEDBACK ANALYSIS
# ============================================================

print("\n========== FEEDBACK ANALYSIS ==========")

plt.figure(figsize=(12, 5))

sns.countplot(
    data=df,
    x="feedback",
    hue="churn_risk_score"
)

plt.title("Customer Feedback vs Churn Risk")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "feedback_analysis.png",
    dpi=300
)

plt.close()


# ============================================================
# 7. REGION ANALYSIS
# ============================================================

print("\n========== REGION ANALYSIS ==========")

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="region_category",
    hue="churn_risk_score"
)

plt.title("Region vs Churn Risk")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "region_analysis.png",
    dpi=300
)

plt.close()


# ============================================================
# 8. NUMERICAL FEATURES VS CHURN
# ============================================================

print("\n========== NUMERICAL FEATURES VS CHURN ==========")

for column in numerical_columns:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="churn_risk_score",
        y=column
    )

    plt.title(f"{column} vs Churn Risk")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{column}_vs_churn.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 9. CORRELATION ANALYSIS
# ============================================================

print("\n========== CORRELATION ANALYSIS ==========")

correlation = df.select_dtypes(
    include="number"
).corr()

plt.figure(figsize=(15, 11))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=True,
    fmt=".2f"
)

plt.title("Customer Churn Feature Correlation")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "correlation_heatmap.png",
    dpi=300
)

plt.close()

correlation.to_csv(
    FIGURE_DIR / "correlation_matrix.csv"
)


# ============================================================
# 10. MEMBERSHIP CHURN SUMMARY
# ============================================================

print("\n========== MEMBERSHIP CHURN SUMMARY ==========")

membership_churn = df.groupby(
    "membership_category"
)["churn_risk_score"].agg(
    ["count", "mean"]
).sort_values(
    "mean",
    ascending=False
)

print(membership_churn)

membership_churn.to_csv(
    FIGURE_DIR / "membership_churn_summary.csv"
)


# ============================================================
# 11. NUMERICAL SUMMARY
# ============================================================

print("\n========== NUMERICAL SUMMARY ==========")

summary = df[numerical_columns].describe()

print(summary)

summary.to_csv(
    FIGURE_DIR / "numerical_summary.csv"
)


# ============================================================
# 12. COMPLETION
# ============================================================

print("\n========== EDA COMPLETED ==========")

print("Dataset shape:", df.shape)

print("Visualizations saved in:")
print(FIGURE_DIR)
