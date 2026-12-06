"""
FINAL DATA SCIENCE CAPSTONE PROJECT
End-to-end machine learning classification workflow.

Dataset:
    Breast Cancer Wisconsin dataset bundled with scikit-learn.
    No external download is required.

Install:
    pip install pandas numpy matplotlib seaborn scikit-learn joblib

Run:
    python final_data_science_capstone.py

Outputs are saved in a folder named 'capstone_outputs'.
"""

from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_score, recall_score, f1_score,
    roc_auc_score, RocCurveDisplay
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = Path("capstone_outputs")
RANDOM_STATE = 42


def load_data():
    """Load the built-in dataset and return features, target, and metadata."""
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()
    target_names = list(dataset.target_names)
    return X, y, target_names


def exploratory_analysis(X, y):
    """Print summary information and save basic exploratory plots."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = X.copy()
    data["target"] = y

    print("\\n--- DATA OVERVIEW ---")
    print(f"Rows: {len(data)} | Columns: {data.shape[1]}")
    print("\\nMissing values (top 10):")
    print(data.isna().sum().sort_values(ascending=False).head(10))
    print("\\nDescriptive statistics:")
    print(X.describe().round(2).T.head(10))

    plt.figure(figsize=(6, 4))
    sns.countplot(x=y)
    plt.title("Target Class Distribution")
    plt.xlabel("Target (0 = malignant, 1 = benign)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # Use a manageable subset of features for a readable correlation plot.
    selected = X.columns[:10]
    plt.figure(figsize=(10, 8))
    sns.heatmap(X[selected].corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Correlation Heatmap (First 10 Features)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def build_models():
    """Create two reproducible classification pipelines."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced"
        )
    }


def evaluate_model(name, model, X_test, y_test):
    """Calculate and save classification metrics and diagnostic plots."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    print(f"\\n--- {name} ---")
    print(classification_report(
        y_test, predictions, target_names=["malignant", "benign"], zero_division=0
    ))

    display = ConfusionMatrixDisplay(
        confusion_matrix(y_test, predictions),
        display_labels=["malignant", "benign"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    plt.savefig(OUTPUT_DIR / f"{safe_name}_confusion_matrix.png", dpi=150)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title(f"{name} - ROC Curve")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{safe_name}_roc_curve.png", dpi=150)
    plt.close()

    return metrics


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    X, y, target_names = load_data()
    exploratory_analysis(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    results = []
    fitted_models = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        fitted_models[name] = model

        # Five-fold CV is performed on the training partition only.
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="f1"
        )
        metrics = evaluate_model(name, model, X_test, y_test)
        metrics["cv_f1_mean"] = float(cv_scores.mean())
        metrics["cv_f1_std"] = float(cv_scores.std())
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\\n--- MODEL COMPARISON ---")
    print(results_df.round(4).to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, OUTPUT_DIR / "best_model.joblib")

    summary = {
        "dataset": "Breast Cancer Wisconsin (scikit-learn built-in)",
        "target_names": target_names,
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model": best_name,
        "selection_metric": "test F1 score",
        "results": results,
        "caution": (
            "Educational demonstration only. This model is not intended "
            "for medical diagnosis or clinical decision-making."
        ),
    }
    with open(OUTPUT_DIR / "project_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print(f"\\nBest model by test F1 score: {best_name}")
    print(f"All outputs saved to: {OUTPUT_DIR.resolve()}")
    print("Note: This project is educational and must not be used for diagnosis.")


if __name__ == "__main__":
    main()
