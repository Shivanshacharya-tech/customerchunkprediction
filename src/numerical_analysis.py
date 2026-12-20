
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
ds = load_dataset("d0r1h/customer_churn")
df = ds["train"].to_pandas()

os.makedirs("reports/figures", exist_ok=True)

# Numerical columns
numerical_columns = [
    "age",
    "days_since_last_login",
    "avg_time_spent",
    "avg_transaction_value",
    "points_in_wallet"
]

# Convert relevant columns to numeric
for column in numerical_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# 1. Statistical summary
print("\n========== NUMERICAL SUMMARY ==========")

print(df[numerical_columns].describe().round(2))

# 2. Average values by target
print("\n========== NUMERICAL FEATURES BY TARGET ==========")

print(
    df.groupby("churn_risk_score")[numerical_columns]
    .mean()
    .round(2)
)

# 3. Correlation with target
print("\n========== CORRELATION WITH TARGET ==========")

correlations = (
    df[numerical_columns + ["churn_risk_score"]]
    .corr(numeric_only=True)["churn_risk_score"]
    .sort_values(ascending=False)
)

print(correlations.round(3))

# 4. Correlation heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    df[numerical_columns + ["churn_risk_score"]].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Features Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    "reports/figures/numerical_correlation.png"
)

plt.show()

# 5. Boxplots by target
for column in numerical_columns:

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x="churn_risk_score",
        y=column
    )

    plt.title(f"{column} vs Churn Risk")
    plt.tight_layout()

    plt.savefig(
        f"reports/figures/{column}_target_boxplot.png"
    )

    plt.show()

print("\nNumerical analysis completed!")
