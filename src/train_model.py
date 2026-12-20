
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_feature_engineered.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "churn_risk_score"

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

if df[TARGET].isnull().any():
    raise ValueError("Target contains missing values.")

# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

print("\n========== PREPARING FEATURES ==========")

excluded_columns = [
    TARGET,
    "feedback",
    "complaint_status"
]

X = df.drop(columns=excluded_columns, errors="ignore")
y = df[TARGET].astype(int)

if set(y.unique()) != {0, 1}:
    raise ValueError("Target must contain binary labels 0 and 1.")

print("Feature shape:", X.shape)
print("Target distribution:")
print(y.value_counts())

# ==========================================
# 4. IDENTIFY FEATURE TYPES
# ==========================================

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

unsupported_features = [
    col for col in X.columns
    if col not in numerical_features + categorical_features
]

if unsupported_features:
    raise ValueError(
        f"Unsupported feature types: {unsupported_features}"
    )

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))

# ==========================================
# 5. CREATE PREPROCESSING PIPELINE
# ==========================================

print("\n========== CREATING PREPROCESSING PIPELINE ==========")

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# ==========================================
# 6. SPLIT INTO TRAIN / VALIDATION / TEST
# ==========================================

print("\n========== SPLITTING DATASET ==========")

# First: 80% development data, 20% final test data

X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second: divide development data into
# 75% training and 25% validation.
# Overall: 60% train, 20% validation, 20% test.

X_train, X_val, y_train, y_val = train_test_split(
    X_development,
    y_development,
    test_size=0.25,
    random_state=42,
    stratify=y_development
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ==========================================
# 7. DEFINE MODELS
# ==========================================

print("\n========== CREATING MODELS ==========")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# ==========================================
# 8. TRAIN AND VALIDATE MODELS
# ==========================================

print("\n========== TRAINING AND MODEL COMPARISON ==========")

results = {}
trained_models = {}

for name, classifier in models.items():

    print(f"\n========== TRAINING {name.upper()} ==========")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_val_pred = pipeline.predict(X_val)
    y_val_prob = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_val, y_val_pred),
        "Precision": precision_score(
            y_val, y_val_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_val_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, y_val_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, y_val_prob)
    }

    results[name] = metrics
    trained_models[name] = pipeline

    print("\nValidation Performance:")

    for metric, value in metrics.items():
        print(f"{metric:12}: {value:.4f}")

# ==========================================
# 9. SELECT BEST MODEL
# ==========================================

print("\n========== SELECTING BEST MODEL ==========")

comparison_df = pd.DataFrame(results).T

comparison_df = comparison_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nVALIDATION MODEL COMPARISON")
print(comparison_df.round(4))

best_model_name = comparison_df.index[0]
best_model = trained_models[best_model_name]

print("\nBest model:", best_model_name)

# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

print("\n========== FINAL TEST EVALUATION ==========")

y_test_pred = best_model.predict(X_test)
y_test_prob = best_model.predict_proba(X_test)[:, 1]

print("\nSelected Model:", best_model_name)

print("Accuracy  :", round(accuracy_score(y_test, y_test_pred), 4))
print("Precision :", round(precision_score(y_test, y_test_pred), 4))
print("Recall    :", round(recall_score(y_test, y_test_pred), 4))
print("F1 Score  :", round(f1_score(y_test, y_test_pred), 4))
print("ROC-AUC   :", round(roc_auc_score(y_test, y_test_prob), 4))

cm = confusion_matrix(y_test, y_test_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred))

# ==========================================
# 11. SAVE BEST MODEL
# ==========================================

print("\n========== SAVING FINAL MODEL ==========")

MODEL_FILE = MODEL_DIR / "best_model.joblib"

joblib.dump(best_model, MODEL_FILE)

print("Best model saved:", MODEL_FILE)

# ==========================================
# 12. SAVE MODEL COMPARISON
# ==========================================

COMPARISON_FILE = RESULTS_DIR / "model_comparison_results.csv"

comparison_df.to_csv(COMPARISON_FILE)

print("Comparison saved:", COMPARISON_FILE)

# ==========================================
# 13. SAVE FINAL TEST METRICS
# ==========================================

test_metrics = {
    "Model": best_model_name,
    "Accuracy": accuracy_score(y_test, y_test_pred),
    "Precision": precision_score(y_test, y_test_pred),
    "Recall": recall_score(y_test, y_test_pred),
    "F1 Score": f1_score(y_test, y_test_pred),
    "ROC-AUC": roc_auc_score(y_test, y_test_prob)
}

joblib.dump(
    {
        "model_name": best_model_name,
        "test_metrics": test_metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test,
            y_test_pred,
            output_dict=True
        )
    },
    MODEL_DIR / "evaluation_results.joblib"
)

print("\n========== TRAINING COMPLETED ==========")
