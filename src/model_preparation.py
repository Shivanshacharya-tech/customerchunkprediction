
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_feature_engineered.csv"
)

df = pd.read_csv(FILE_PATH)

print("========== MODEL PREPARATION ==========")

print("\nDataset shape:", df.shape)

print("\nTarget distribution:")
print(df["churn_risk_score"].value_counts())

print("\nTarget percentages:")
print(
    df["churn_risk_score"]
    .value_counts(normalize=True) * 100
)

print("\nNumerical columns:")
print(df.select_dtypes(include="number").columns.tolist())

print("\nCategorical columns:")
print(
    df.select_dtypes(include=["object", "category"]).columns.tolist()
)

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nDuplicate rows:", df.duplicated().sum())

print("\nTarget missing values:", df["churn_risk_score"].isnull().sum())
