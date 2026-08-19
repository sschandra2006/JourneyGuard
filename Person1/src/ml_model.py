"""
ML Abandonment Prediction Model Module for JourneyGuard AI (Person 1)

Trains a Logistic Regression model on customer behavioral features to predict purchase abandonment risk.
Includes training, evaluation, saving/loading, and prediction functions.
"""

import os
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "session_duration_sec",
    "checkout_duration_sec",
    "payment_attempts",
    "payment_failures",
    "delivery_days",
    "products_viewed",
    "reviews_viewed",
    "specifications_viewed",
    "comparisons",
    "support_contacts",
    "previous_orders",
    "discount_pct",
    "cart_value"
]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "abandonment_pipeline.pkl")


def train_and_evaluate_model(features_df: pd.DataFrame, random_state: int = 42) -> Tuple[Pipeline, Dict[str, float]]:
    """
    Trains LogisticRegression model on behavioral features and evaluates performance.

    Args:
        features_df: DataFrame containing the 13 feature columns and target 'abandoned'.
        random_state: Seed for reproducibility.

    Returns:
        pipeline: Trained scikit-learn Pipeline.
        metrics: Dictionary containing accuracy, precision, recall, f1, roc_auc.
    """
    X = features_df[FEATURE_COLUMNS]
    y = features_df["abandoned"]

    # Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    # Scikit-learn Pipeline with StandardScaler and LogisticRegression
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=random_state, max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    # Predict on test set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(round(accuracy_score(y_test, y_pred), 4)),
        "precision": float(round(precision_score(y_test, y_pred, zero_division=0), 4)),
        "recall": float(round(recall_score(y_test, y_pred, zero_division=0), 4)),
        "f1": float(round(f1_score(y_test, y_pred, zero_division=0), 4)),
        "roc_auc": float(round(roc_auc_score(y_test, y_prob), 4))
    }

    # Save model artifact
    save_model(pipeline)

    return pipeline, metrics


def save_model(pipeline: Pipeline, path: str = MODEL_PATH) -> None:
    """Saves trained pipeline to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)


def load_model(path: str = MODEL_PATH) -> Pipeline:
    """Loads trained pipeline from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at {path}. Please train model first.")
    return joblib.load(path)


def predict_abandonment(customer_features: Dict[str, Any], pipeline: Pipeline = None) -> Dict[str, Any]:
    """
    Predicts abandonment probability, risk score, and risk level for a customer.

    Args:
        customer_features: Dict containing feature key-values.
        pipeline: Optional pre-loaded model pipeline.

    Returns:
        Dict: {"probability": float, "risk_score": int, "risk_level": str}
    """
    if pipeline is None:
        pipeline = load_model()

    # Extract feature array in exact order
    feat_vector = [customer_features.get(col, 0) for col in FEATURE_COLUMNS]
    X_input = pd.DataFrame([feat_vector], columns=FEATURE_COLUMNS)

    probability = float(pipeline.predict_proba(X_input)[0, 1])
    risk_score = int(round(probability * 100))

    if risk_score <= 30:
        risk_level = "LOW"
    elif risk_score <= 60:
        risk_level = "MEDIUM"
    elif risk_score <= 80:
        risk_level = "HIGH"
    else:
        risk_level = "CRITICAL"

    return {
        "probability": round(probability, 4),
        "risk_score": risk_score,
        "risk_level": risk_level
    }
