"""
Data Science Tool Mastery Project
---------------------------------
A compact, reproducible demonstration of common data science tools:
NumPy, Pandas, Matplotlib, Seaborn, and Scikit-learn.

Dataset: Scikit-learn diabetes regression dataset.
Run: python data_science_tool_mastery.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the built-in diabetes dataset into Pandas objects."""
    dataset = load_diabetes(as_frame=True)
    features = dataset.data.copy()
    target = dataset.target.copy()
    return features, target


def inspect_and_clean(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Inspect data quality and perform basic cleaning."""
    print("\n--- Dataset overview ---")
    print(f"Shape: {features.shape}")
    print("\nData types:")
    print(features.dtypes)
    print("\nDescriptive statistics:")
    print(features.describe().round(3))
    print("\nMissing values per feature:")
    print(features.isna().sum())
    print(f"\nDuplicate feature rows: {features.duplicated().sum()}")

    # Keep feature and target rows aligned. The imputer in the model pipeline
    # handles any missing feature values without using test-set information.
    valid_target = target.notna()
    features = features.loc[valid_target].copy()
    target = target.loc[valid_target].copy()
    return features, target


def create_eda_plots(features: pd.DataFrame, target: pd.Series) -> None:
    """Save useful exploratory data analysis visualizations."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(target, kde=True)
    plt.title("Distribution of Diabetes Progression Target")
    plt.xlabel("Target value")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=150)
    plt.close()

    correlation_data = features.copy()
    correlation_data["target"] = target
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        correlation_data.corr(numeric_only=True),
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
    )
    plt.title("Feature and Target Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def train_and_evaluate(
    features: pd.DataFrame, target: pd.Series
) -> tuple[Pipeline, dict[str, float], pd.DataFrame]:
    """Train a linear regression pipeline and calculate test metrics."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
    }

    comparison = pd.DataFrame(
        {"actual": y_test.to_numpy(), "predicted": predictions}
    )
    return model, metrics, comparison


def save_model_outputs(
    model: Pipeline,
    metrics: dict[str, float],
    comparison: pd.DataFrame,
    feature_names: list[str],
) -> None:
    """Save evaluation plots and a text report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=comparison, x="actual", y="predicted")
    lower = min(comparison["actual"].min(), comparison["predicted"].min())
    upper = max(comparison["actual"].max(), comparison["predicted"].max())
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.title("Actual vs Predicted Values")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    coefficients = model.named_steps["regressor"].coef_
    coefficient_table = (
        pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
        .sort_values("coefficient", key=np.abs, ascending=False)
    )

    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=coefficient_table,
        x="coefficient",
        y="feature",
        color="steelblue",
    )
    plt.title("Linear Regression Feature Coefficients")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_coefficients.png", dpi=150)
    plt.close()

    with (OUTPUT_DIR / "model_metrics.txt").open("w", encoding="utf-8") as file:
        file.write("Test-set regression metrics\n")
        file.write("===========================\n")
        for metric_name, value in metrics.items():
            file.write(f"{metric_name}: {value:.4f}\n")
        file.write("\nNote: Educational demonstration only.\n")

    print("\n--- Test-set performance ---")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")
    print(f"\nOutputs saved to: {OUTPUT_DIR.resolve()}")


def main() -> None:
    """Run the complete data science workflow."""
    features, target = load_data()
    features, target = inspect_and_clean(features, target)
    create_eda_plots(features, target)
    model, metrics, comparison = train_and_evaluate(features, target)
    save_model_outputs(model, metrics, comparison, list(features.columns))


if __name__ == "__main__":
    main()
