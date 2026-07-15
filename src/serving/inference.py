"""
Inference pipeline for Telco Customer Churn prediction.
"""

import os
import json
import pandas as pd
from xgboost import XGBClassifier


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.json")
FEATURE_FILE = os.path.join(ARTIFACTS_DIR, "feature_columns.json")

THRESHOLD = 0.35


# ============================================================
# LOAD MODEL
# ============================================================

model = XGBClassifier()

try:
    model.load_model(MODEL_PATH)
    print(f"✅ Model loaded successfully from {MODEL_PATH}")

except Exception as e:
    raise Exception(f"Failed to load model: {e}")


# ============================================================
# LOAD FEATURE COLUMNS
# ============================================================

try:
    with open(FEATURE_FILE, "r") as f:
        FEATURE_COLS = json.load(f)

    print(f"✅ Loaded {len(FEATURE_COLS)} feature columns")

except Exception as e:
    raise Exception(f"Failed to load feature columns: {e}")


# ============================================================
# FEATURE CONFIGURATION
# ============================================================

BINARY_MAP = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


# ============================================================
# FEATURE TRANSFORMATION
# ============================================================

def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df.columns = df.columns.str.strip()

    # Numeric conversion
    for col in NUMERIC_COLS:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

            df[col] = df[col].fillna(0)

    # Binary encoding
    for col, mapping in BINARY_MAP.items():

        if col in df.columns:

            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .map(mapping)
                .fillna(0)
                .astype(int)
            )

    # One-hot encoding
    object_cols = df.select_dtypes(
        include=["object"]
    ).columns.tolist()

    if object_cols:

        df = pd.get_dummies(
            df,
            columns=object_cols,
            drop_first=True
        )

    # Boolean to integer
    bool_cols = df.select_dtypes(
        include=["bool"]
    ).columns

    if len(bool_cols) > 0:

        df[bool_cols] = df[bool_cols].astype(int)

    # Match training features
    df = df.reindex(
        columns=FEATURE_COLS,
        fill_value=0
    )

    return df


# ============================================================
# PREDICTION
# ============================================================

def predict(input_dict: dict) -> str:

    df = pd.DataFrame([input_dict])

    df_encoded = _serve_transform(df)

    try:

        churn_probability = model.predict_proba(
            df_encoded
        )[:, 1][0]

    except Exception as e:

        raise Exception(
            f"Model prediction failed: {e}"
        )

    prediction = int(
        churn_probability >= THRESHOLD
    )

    if prediction == 1:

        return (
            f"Likely to churn "
            f"(Probability: {churn_probability:.2%})"
        )

    return (
        f"Not likely to churn "
        f"(Probability: {churn_probability:.2%})"
    )