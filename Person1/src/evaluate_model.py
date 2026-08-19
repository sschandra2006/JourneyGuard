"""
Detailed Model Accuracy & Performance Evaluation Script for JourneyGuard AI
"""

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.ml_model import FEATURE_COLUMNS, train_and_evaluate_model
from src.pipeline import initialize_pipeline


def evaluate_model_thoroughly():
    print("=" * 65)
    print("JOURNEYGUARD AI - ML MODEL ACCURACY & PERFORMANCE EVALUATION")
    print("=" * 65)

    # Load features dataset
    detection_df, _ = initialize_pipeline(seed=42)

    X = detection_df[FEATURE_COLUMNS]
    y = detection_df["abandoned"]

    # 1. Train / Test Evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline, metrics = train_and_evaluate_model(detection_df, random_state=42)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print("\n[1] HOLDOUT TEST SET PERFORMANCE (100 Samples / 20% Split):")
    print("-" * 55)
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)

    print(f"  - Test Accuracy        : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"  - Test ROC-AUC Score   : {roc:.4f}")
    print(f"  - Test F1 Score        : {f1:.4f}")

    print("\n[2] DETAILED CLASSIFICATION REPORT:")
    print("-" * 55)
    print(classification_report(y_test, y_pred, target_names=["Purchased (0)", "Abandoned (1)"]))

    print("[3] CONFUSION MATRIX:")
    print("-" * 55)
    cm = confusion_matrix(y_test, y_pred)
    print(f"  True Negatives  (Correct Purchased) : {cm[0, 0]}")
    print(f"  False Positives (Incorrect Abandoned): {cm[0, 1]}")
    print(f"  False Negatives (Incorrect Purchased): {cm[1, 0]}")
    print(f"  True Positives  (Correct Abandoned) : {cm[1, 1]}")

    # 2. 5-Fold Stratified Cross-Validation
    print("\n[4] 5-FOLD STRATIFIED CROSS-VALIDATION (All 500 Samples):")
    print("-" * 55)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        pipeline, X, y, cv=skf, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"]
    )

    for metric_name in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        scores = cv_results[f"test_{metric_name}"]
        print(f"  - {metric_name.capitalize():<12}: Mean = {scores.mean():.4f} (+/- {scores.std()*2:.4f}) | Folds: {np.round(scores, 4)}")

    # 3. Logistic Regression Coefficients (Feature Impact Analysis)
    print("\n[5] FEATURE IMPACT ANALYSIS (Logistic Regression Coefficients):")
    print("-" * 55)
    classifier = pipeline.named_steps["classifier"]
    coefs = classifier.coef_[0]
    feature_imp = pd.DataFrame({"Feature": FEATURE_COLUMNS, "Coefficient": coefs})
    feature_imp["Abs_Coef"] = feature_imp["Coefficient"].abs()
    feature_imp = feature_imp.sort_values(by="Abs_Coef", ascending=False)

    for _, row in feature_imp.iterrows():
        direction = "Increases Risk" if row["Coefficient"] > 0 else "Decreases Risk"
        print(f"  - {row['Feature']:<24}: Coef = {row['Coefficient']:+7.4f}  ({direction})")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    evaluate_model_thoroughly()
