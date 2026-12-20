
import joblib
import pandas as pd

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = PROJECT_ROOT / "models" / "best_model.joblib"

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

model = joblib.load(MODEL_FILE)

# Get exact feature columns used during training
FEATURE_COLUMNS = list(model.feature_names_in_)

print("Churn prediction model loaded successfully!")
print("Model features:", len(FEATURE_COLUMNS))


# ==========================================
# 3. CUSTOMER PREDICTION FUNCTION
# ==========================================

def predict_customer(customer_data):

    """
    Accepts customer information as a dictionary.

    Returns:
        churn prediction
        churn probability
        prediction label
    """

    # Validate input
    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in customer_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing customer features: {missing_features}"
        )

    # Convert dictionary into DataFrame
    customer_df = pd.DataFrame(
        [customer_data],
        columns=FEATURE_COLUMNS
    )

    # Generate prediction
    prediction = int(model.predict(customer_df)[0])

    # Get probability corresponding to class 1
    probabilities = model.predict_proba(customer_df)[0]

    churn_class_index = list(model.classes_).index(1)

    churn_probability = float(
        probabilities[churn_class_index]
    )

    # Prediction result
    result = {
        "prediction": prediction,
        "prediction_label": (
            "Churn" if prediction == 1 else "No Churn"
        ),
        "churn_probability": round(
            churn_probability * 100, 2
        )
    }

    return result


# ==========================================
# 4. TEST PREDICTION MODULE
# ==========================================

if __name__ == "__main__":

    print("\n========== TESTING PREDICTION MODULE ==========")

    DATA_FILE = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "customer_churn_feature_engineered.csv"
    )

    df = pd.read_csv(DATA_FILE)

    # Use one existing customer row for testing
    sample_customer = df.iloc[0][FEATURE_COLUMNS].to_dict()

    result = predict_customer(sample_customer)

    print("\n========== CUSTOMER PREDICTION ==========")

    print("Prediction:", result["prediction_label"])

    print(
        "Churn Probability:",
        f"{result['churn_probability']}%"
    )

    print("\nPrediction module working successfully!")
