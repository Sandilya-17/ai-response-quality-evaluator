"""
train_models.py
===============
Trains and evaluates multiple ML classifiers to predict AI response quality.
This mirrors the kind of evaluation work done in RLHF / AI annotation pipelines.

Models compared:
  - Logistic Regression (baseline)
  - Random Forest
  - Gradient Boosting (XGBoost-style)
  - Support Vector Machine

Outputs:
  - Saved model: models/best_model.pkl
  - Results CSV: models/model_comparison.csv
  - Feature importance: models/feature_importance.csv
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(path="data/ai_response_quality_dataset.csv"):
    df = pd.read_csv(path)
    print(f"✓ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    return df

# ─────────────────────────────────────────────
# 2. PREPROCESS
# ─────────────────────────────────────────────
def preprocess(df):
    df = df.copy()

    # Encode categoricals
    le_task = LabelEncoder()
    le_model = LabelEncoder()
    le_label = LabelEncoder()

    df["task_type_enc"]  = le_task.fit_transform(df["task_type"])
    df["model_name_enc"] = le_model.fit_transform(df["model_name"])
    df["label_enc"]      = le_label.fit_transform(df["quality_label"])

    FEATURES = [
        "task_type_enc", "model_name_enc",
        "prompt_length", "response_length",
        "factual_accuracy", "coherence", "relevance",
        "completeness", "harmlessness", "grammar_score",
        "hallucination_score"
    ]

    X = df[FEATURES]
    y = df["label_enc"]

    encoders = {
        "task": le_task,
        "model": le_model,
        "label": le_label,
        "features": FEATURES
    }

    print(f"✓ Features: {FEATURES}")
    print(f"✓ Classes: {list(le_label.classes_)}")
    return X, y, encoders

# ─────────────────────────────────────────────
# 3. TRAIN & EVALUATE
# ─────────────────────────────────────────────
def train_and_evaluate(X, y, encoders):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n✓ Train: {len(X_train)} | Test: {len(X_test)}")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42))
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42))
        ]),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    trained_models = {}
    best_score = 0
    best_name = None

    print("\n" + "="*65)
    print(f"{'Model':<25} {'CV Acc':>8} {'Test Acc':>9} {'F1':>8} {'Precision':>10} {'Recall':>8}")
    print("="*65)

    for name, pipeline in models.items():
        # Cross-validation
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="accuracy")
        cv_mean = cv_scores.mean()

        # Train on full train set
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred, average="weighted")
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted")

        print(f"{name:<25} {cv_mean:>8.4f} {acc:>9.4f} {f1:>8.4f} {prec:>10.4f} {rec:>8.4f}")

        results.append({
            "Model": name,
            "CV_Accuracy": round(cv_mean, 4),
            "Test_Accuracy": round(acc, 4),
            "F1_Score": round(f1, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4)
        })
        trained_models[name] = (pipeline, y_pred)

        if acc > best_score:
            best_score = acc
            best_name = name

    print("="*65)
    print(f"\n🏆 Best Model: {best_name} (Test Accuracy: {best_score:.4f})")

    # ── Detailed report for best model ──
    best_pipeline, best_pred = trained_models[best_name]
    print(f"\nDetailed Classification Report — {best_name}:")
    print(classification_report(y_test, best_pred,
                                 target_names=encoders["label"].classes_))

    # ── Feature importance (from Random Forest) ──
    rf_pipeline = trained_models["Random Forest"][0]
    rf_clf = rf_pipeline.named_steps["clf"]
    feat_imp = pd.DataFrame({
        "Feature": encoders["features"],
        "Importance": rf_clf.feature_importances_
    }).sort_values("Importance", ascending=False)

    print("\nTop Feature Importances (Random Forest):")
    print(feat_imp.to_string(index=False))

    return results, trained_models, best_name, feat_imp, X_test, y_test

# ─────────────────────────────────────────────
# 4. SAVE
# ─────────────────────────────────────────────
def save_artifacts(results, trained_models, best_name, feat_imp, encoders):
    os.makedirs("models", exist_ok=True)

    # Save best model + encoders
    best_pipeline = trained_models[best_name][0]
    with open("models/best_model.pkl", "wb") as f:
        pickle.dump({"model": best_pipeline, "encoders": encoders, "model_name": best_name}, f)
    print(f"\n✓ Saved best model → models/best_model.pkl")

    # Save comparison CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv("models/model_comparison.csv", index=False)
    print("✓ Saved comparison → models/model_comparison.csv")

    # Save feature importance
    feat_imp.to_csv("models/feature_importance.csv", index=False)
    print("✓ Saved feature importance → models/feature_importance.csv")


if __name__ == "__main__":
    df = load_data()
    X, y, encoders = preprocess(df)
    results, trained_models, best_name, feat_imp, X_test, y_test = train_and_evaluate(X, y, encoders)
    save_artifacts(results, trained_models, best_name, feat_imp, encoders)
    print("\n✅ Training complete!")
