import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "customer_churn_feature_engineered.csv"
)

df = pd.read_csv(DATA_FILE)

TARGET = "churn_risk_score"

# Exclude the target and complaint_status from every experiment.
# Feedback is retained here so its contribution can be tested.
X = df.drop(columns=[TARGET, "complaint_status"], errors="ignore")
y = df[TARGET].astype(int)

# Use exactly the same train-test split for every experiment.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


def train_and_evaluate(X_train, X_test, y_train, y_test):
    # Identify feature types from the training data only.
    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }


# Each experiment removes the listed features from the same starting data.
experiments = {
    "Baseline": [],
    "Without Membership": ["membership_category"],
    "Without Feedback": ["feedback"],
    "Without Both": ["membership_category", "feedback"]
}

results = {}

print("\n========== FEATURE ABLATION EXPERIMENTS ==========")

for experiment_name, features_to_remove in experiments.items():
    print(f"\n========== {experiment_name.upper()} ==========")

    X_train_exp = X_train.drop(
        columns=features_to_remove,
        errors="ignore"
    )

    X_test_exp = X_test.drop(
        columns=features_to_remove,
        errors="ignore"
    )

    experiment_results = train_and_evaluate(
        X_train_exp,
        X_test_exp,
        y_train,
        y_test
    )

    results[experiment_name] = experiment_results
    print(pd.Series(experiment_results).round(4))


print("\n========== FINAL ABLATION COMPARISON ==========")

comparison = pd.DataFrame(results).T
print(comparison.round(4))


print("\n========== PERFORMANCE CHANGE FROM BASELINE ==========")

difference = comparison.subtract(
    comparison.loc["Baseline"],
    axis="columns"
)
print(difference.round(4))


# Save the comparison table.
OUTPUT_FILE = (
    ROOT / "data" / "processed"
    / "feature_ablation_results.csv"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(OUTPUT_FILE, index_label="Experiment")

print(f"\nResults saved to: {OUTPUT_FILE}")
print("\n========== EXPERIMENT COMPLETED ==========")
