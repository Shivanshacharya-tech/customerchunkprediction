
import pandas as pd
import joblib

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
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "processed"
    / "customer_churn_feature_engineered.csv"
)

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FILE = MODEL_DIR / "random_forest_pipeline.joblib"

# ==========================================
# 2. LOAD DATA
# ==========================================

print("========== LOADING DATASET ==========")

df = pd.read_csv(DATA_FILE)

TARGET = "churn_risk_score"

# Exclude possible post-outcome information
excluded_columns = [
    TARGET,
    "feedback",
    "complaint_status"
]

X = df.drop(columns=excluded_columns, errors="ignore")
y = df[TARGET].astype(int)

# ==========================================
# 3. IDENTIFY FEATURE TYPES
# ==========================================

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))

# ==========================================
# 4. PREPROCESSING
# ==========================================

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# ==========================================
# 5. RANDOM FOREST MODEL
# ==========================================

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# ==========================================
# 6. TRAIN-TEST SPLIT
# ==========================================

print("\n========== SPLITTING DATA ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 7. TRAIN MODEL
# ==========================================

print("\n========== TRAINING RANDOM FOREST ==========")

rf_model.fit(X_train, y_train)

print("Random Forest training completed!")

# ==========================================
# 8. PREDICTIONS
# ==========================================

y_pred = rf_model.predict(X_test)
y_probability = rf_model.predict_proba(X_test)[:, 1]

# ==========================================
# 9. EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\n========== RANDOM FOREST PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# 10. SAVE MODEL
# ==========================================

joblib.dump(rf_model, MODEL_FILE)

print("\nRandom Forest model saved successfully!")
print("Location:", MODEL_FILE)

print("\n========== PROCESS COMPLETED ==========")
