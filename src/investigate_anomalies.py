
from datasets import load_dataset
import pandas as pd

# Load dataset
ds = load_dataset("d0r1h/customer_churn")
df = ds["train"].to_pandas()

print("\n========== DAYS SINCE LAST LOGIN ==========")

print(df["days_since_last_login"].value_counts().sort_index())

print("\nRows containing -999:")
print(
    df[df["days_since_last_login"] == -999]
    [["days_since_last_login", "churn_risk_score"]]
    .head(10)
)

print("\n========== AVG TIME SPENT ==========")

print(df["avg_time_spent"].describe())

print("\nNegative values:")
print(df[df["avg_time_spent"] < 0]["avg_time_spent"].describe())

print("\n========== POINTS IN WALLET ==========")

print(df["points_in_wallet"].describe())

print("\nNegative wallet values:")
print(df[df["points_in_wallet"] < 0]["points_in_wallet"].describe())

print("\n========== LOGIN FREQUENCY ==========")

frequency = pd.to_numeric(
    df["avg_frequency_login_days"],
    errors="coerce"
)

print(frequency.describe())

print("\nError records by target:")
print(
    pd.crosstab(
        df["avg_frequency_login_days"].eq("Error"),
        df["churn_risk_score"]
    )
)

print("\n========== REFERRAL INVESTIGATION ==========")

print(
    pd.crosstab(
        df["referral_id"].eq("xxxxxxxx"),
        df["churn_risk_score"]
    )
)

print("\nAnomaly investigation completed!")
