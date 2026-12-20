
from datasets import load_dataset
import pandas as pd

# Step 1: Load dataset from Hugging Face
print("Loading dataset...")

ds = load_dataset("d0r1h/customer_churn")

# Step 2: Display dataset structure
print("\n========== DATASET STRUCTURE ==========")
print(ds)

# Step 3: Check available splits
print("\n========== DATASET SPLITS ==========")
print(ds.keys())

# Step 4: Convert training data to Pandas
df = ds["train"].to_pandas()

# Step 5: Display first five records
print("\n========== FIRST FIVE ROWS ==========")
print(df.head())

# Step 6: Display dataset dimensions
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# Step 7: Display column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# Step 8: Display data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\nDataset exploration completed!")
