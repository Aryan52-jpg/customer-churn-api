"""Helper functions shared by the Flask API (app/main.py) and the training routine.

The preprocessing follows the course instructions exactly:
drop customerID, convert TotalCharges to numeric, mean-impute numeric columns,
one-hot encode categorical columns (unknown categories are ignored).
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
TRANSFORMER_PATH = os.path.join(APP_DIR, "transformer.pkl")

# Columns that are never model inputs (IDs, the saved index column, the target)
NON_FEATURE_COLUMNS = ["customerID", "Churn", "Unnamed: 0", ""]

# Decision threshold for the "Yes"/"No" label
THRESHOLD = 0.5


def load_artifacts(model_path=MODEL_PATH, transformer_path=TRANSFORMER_PATH):
    """Load the trained model and the fitted preprocessing pipeline."""
    model = joblib.load(model_path)
    transformer = joblib.load(transformer_path)
    return model, transformer


def expected_columns(transformer):
    """Raw feature columns, in training order, that the transformer expects."""
    return list(transformer.feature_names_in_)


def customer_to_frame(customer, transformer):
    """Turn one raw customer dict into a single-row DataFrame in training format.

    - extra keys (customerID, Churn, index columns) are dropped
    - missing keys become NaN (numeric NaNs are mean-imputed by the pipeline,
      unseen/missing categories are ignored by the one-hot encoder)
    - TotalCharges is converted to a number, exactly as during training
    """
    if not isinstance(customer, dict):
        raise ValueError("'customer' must be a JSON object of feature: value pairs")
    columns = expected_columns(transformer)
    row = {col: customer.get(col, np.nan) for col in columns}
    df = pd.DataFrame([row], columns=columns)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # numeric columns must be numeric (JSON may carry them as strings)
    num_cols = _numeric_columns(transformer)
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # categorical columns must be text, like in training
    for col in columns:
        if col not in num_cols:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def _numeric_columns(transformer):
    for name, _, cols in transformer.transformers_:
        if name == "num":
            return list(cols)
    return []


def predict_customer(customer, model, transformer, threshold=THRESHOLD):
    """Score one customer. Returns the response dict sent by the API."""
    df = customer_to_frame(customer, transformer)
    features = transformer.transform(df)
    probability = float(model.predict_proba(features)[0, 1])
    return {
        "churn_probability": round(probability, 4),
        "churn_prediction": "Yes" if probability >= threshold else "No",
    }


# ----------------------------------------------------------------------------
# Training (run once to create model.pkl and transformer.pkl):
#   python -m app.utils --train path/to/gold_churn_data.csv
# ----------------------------------------------------------------------------
def build_preprocessor(X):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    return ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="mean"), numerical_cols),
        # sparse_output=False is the current name of the old sparse=False argument
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ])


def load_training_data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])  # saved index column
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    X = X.drop(columns=["customerID"])                                # Step 1
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")  # Step 2
    y = y.map({"Yes": 1, "No": 0})                                     # Step 3
    return X, y


def train_and_save(csv_path, model_path=MODEL_PATH, transformer_path=TRANSFORMER_PATH):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    X, y = load_training_data(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    transformer = build_preprocessor(X_train)                       # Steps 4-5
    X_train_t = transformer.fit_transform(X_train)                  # Step 6 (fit on training data only)
    X_test_t = transformer.transform(X_test)

    model = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                   class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train_t, y_train)

    proba = model.predict_proba(X_test_t)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "mean_train_probability": round(float(model.predict_proba(X_train_t)[:, 1].mean()), 4),
    }

    # Refit the pipeline + model on all data for the deployed version
    transformer = build_preprocessor(X)
    model.fit(transformer.fit_transform(X), y)
    joblib.dump(model, model_path, compress=3)
    joblib.dump(transformer, transformer_path)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and save the churn model + preprocessing pipeline")
    parser.add_argument("--train", required=True, help="path to gold_churn_data.csv")
    args = parser.parse_args()
    print(json.dumps(train_and_save(args.train), indent=2))
