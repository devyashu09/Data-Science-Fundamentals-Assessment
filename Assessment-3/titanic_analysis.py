"""
Real-World Dataset Analysis: Titanic Passenger Dataset

Install libraries:
pip install pandas numpy matplotlib seaborn

Run:
python titanic_analysis.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


# 1. Load Dataset
def load_data():
    print("Loading Titanic Dataset...")
    return pd.read_csv(DATA_URL)


# 2. Exploratory Data Analysis
def explore_data(df):
    print("\n--- DATASET OVERVIEW ---")
    print("Dataset Shape:", df.shape)

    print("\nFirst Five Records:")
    print(df.head())

    print("\nDataset Information:")
    df.info()

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nStatistical Summary:")
    print(df.describe())


# 3. Data Cleaning
def clean_data(df):
    cleaned = df.copy()

    # Remove duplicate records
    cleaned = cleaned.drop_duplicates()

    # Fill missing numerical values
    cleaned["age"] = cleaned["age"].fillna(
        cleaned["age"].median()
    )

    cleaned["fare"] = cleaned["fare"].fillna(
        cleaned["fare"].median()
    )

    # Fill missing categorical values
    for column in ["embarked", "embark_town", "deck"]:
        if cleaned[column].isnull().any():
            mode_values = cleaned[column].mode()

            if not mode_values.empty:
                cleaned[column] = cleaned[column].fillna(
                    mode_values.iloc[0]
                )

    return cleaned


# 4. Data Visualization
def create_visualizations(df):

    sns.set_theme()

    # Survival Count
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="survived")
    plt.title("Titanic Passenger Survival Count")
    plt.xlabel("Survived (0 = No, 1 = Yes)")
    plt.ylabel("Number of Passengers")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "survival_count.png")
    plt.show()

    # Survival by Passenger Class
    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=df,
        x="pclass",
        y="survived",
        errorbar=None
    )
    plt.title("Survival Rate by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "survival_by_class.png")
    plt.show()

    # Age Distribution
    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x="age", bins=25, kde=True)
    plt.title("Age Distribution of Passengers")
    plt.xlabel("Age")
    plt.ylabel("Number of Passengers")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "age_distribution.png")
    plt.show()

    # Survival by Gender
    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=df,
        x="sex",
        y="survived",
        errorbar=None
    )
    plt.title("Survival Rate by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "survival_by_gender.png")
    plt.show()


# 5. Statistical Analysis and Findings
def generate_findings(df):

    overall_survival = df["survived"].mean() * 100
    average_age = df["age"].mean()

    class_survival = (
        df.groupby("pclass")["survived"].mean() * 100
    )

    gender_survival = (
        df.groupby("sex")["survived"].mean() * 100
    )

    print("\n--- DATA ANALYSIS FINDINGS ---")

    print(f"Total Passengers: {len(df)}")
    print(f"Overall Survival Rate: {overall_survival:.2f}%")
    print(f"Average Passenger Age: {average_age:.2f}")

    print("\nSurvival Rate by Passenger Class:")
    print(class_survival)

    print("\nSurvival Rate by Gender:")
    print(gender_survival)

    report = f"""
TITANIC DATASET ANALYSIS REPORT

Total Passengers: {len(df)}
Overall Survival Rate: {overall_survival:.2f}%
Average Passenger Age: {average_age:.2f}

Survival Rate by Passenger Class:
{class_survival}

Survival Rate by Gender:
{gender_survival}

Conclusion:
The analysis shows differences in survival rates
across passenger classes and gender groups.
These findings describe patterns in the dataset
and do not establish causation.
"""

    with open(
        OUTPUT_DIR / "analysis_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)


# 6. Main Function
def main():

    # Load dataset
    data = load_data()

    # Explore dataset
    explore_data(data)

    # Clean dataset
    cleaned_data = clean_data(data)

    print("\n--- DATA CLEANING COMPLETED ---")
    print("Original Records:", len(data))
    print("Cleaned Records:", len(cleaned_data))

    print("\nRemaining Missing Values:")
    print(cleaned_data.isnull().sum())

    # Save cleaned dataset
    cleaned_data.to_csv(
        OUTPUT_DIR / "titanic_cleaned.csv",
        index=False
    )

    # Create visualizations
    create_visualizations(cleaned_data)

    # Generate findings
    generate_findings(cleaned_data)

    print("\nAnalysis Completed Successfully!")
    print("Check the output folder for results.")


if __name__ == "__main__":
    main()