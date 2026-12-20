
from datasets import load_dataset
import pandas as pd

# Load dataset
ds = load_dataset("d0r1h/customer_churn")
df = ds["train"].to_pandas()

# Function for category analysis
def analyze_category(column):

    print(f"\n========== {column.upper()} ==========")

    result = pd.crosstab(
        df[column],
        df["churn_risk_score"],
        normalize="index"
    ) * 100

    print("\nPercentage distribution:")
    print(result.round(2))

    print("\nClass 1 customer percentage:")

    print(
        result[1].sort_values(ascending=False).round(2)
    )


# Analyze membership
analyze_category("membership_category")

# Analyze feedback
analyze_category("feedback")

# Analyze region
analyze_category("region_category")

print("\nCategory analysis completed!")
