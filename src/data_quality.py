
from datasets import load_dataset
import pandas as pd

# Load dataset
print("Loading dataset...")

ds = load_dataset("d0r1h/customer_churn")
df = ds["train"].to_pandas()

# 1. Dataset dimensions
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# 2. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\nMissing value percentage:")
print((df.isnull().mean() * 100).round(2))

# 3. Duplicate records
print("\n========== DUPLICATES ==========")
print("Duplicate rows:", df.duplicated().sum())

# 4. Data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 5. Numerical statistics
print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())

# 6. Categorical statistics
print("\n========== CATEGORICAL SUMMARY ==========")
print(df.describe(include="object"))

# 7. Unique values per column
print("\n========== UNIQUE VALUES ==========")

for column in df.columns:
    print(f"{column}: {df[column].nunique()} unique values")

# 8. Potential target columns
print("\n========== POSSIBLE TARGET COLUMNS ==========")

for column in df.columns:
    if df[column].nunique() <= 10:
        print(f"\n{column}")
        print(df[column].value_counts(dropna=False))

print("\nData quality analysis completed!")
