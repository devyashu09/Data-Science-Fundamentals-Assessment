# Data Science Tool Mastery Project

## Project Overview

This project demonstrates practical proficiency with essential data
science tools and Python libraries. It follows a reproducible workflow:
loading data, exploring and cleaning it, visualizing patterns, preparing
features, training a machine-learning model, and evaluating results.

## Objectives

1.  Build familiarity with industry-standard data science libraries.
2.  Apply the tools through practical, repeatable exercises.
3.  Produce a portfolio-ready project with clear code, visualizations,
    and evaluation metrics.

## Tools and Libraries

-   **Python** -- core programming language
-   **Pandas** -- data loading, manipulation, and analysis
-   **NumPy** -- numerical operations
-   **Matplotlib and Seaborn** -- data visualization
-   **Scikit-learn** -- preprocessing, model training, and evaluation

## Dataset

The project uses the diabetes regression dataset included with
Scikit-learn. It contains 442 samples and 10 baseline features. The
target is a quantitative measure of disease progression one year after
baseline.

The dataset is loaded directly from Scikit-learn, so no separate
download is required.

## Project Workflow

1.  Load the dataset and inspect its dimensions and columns.
2.  Check for missing values and duplicate records.
3.  Generate descriptive statistics and explore feature distributions.
4.  Create a correlation heatmap and target-distribution plot.
5.  Split the data into training and testing sets.
6.  Train a preprocessing-and-regression pipeline.
7.  Evaluate the model using MAE, RMSE, and R².
8.  Review feature coefficients and save visualizations.

## Setup

Use Python 3.9 or newer. From this project directory, run:

``` bash
python -m venv .venv
```

Activate the environment, then install dependencies:

``` bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Run the project:

``` bash
python data_science_tool_mastery.py
```

## Expected Outputs

The script creates an `outputs/` folder containing:

-   `target_distribution.png`
-   `correlation_heatmap.png`
-   `actual_vs_predicted.png`
-   `feature_coefficients.png`
-   `model_metrics.txt`

The exact metric values may vary if the workflow or library versions are
changed.

## Skills Demonstrated

-   Dataset inspection and descriptive analysis
-   Data quality checks
-   Exploratory data analysis (EDA)
-   Data visualization
-   Train/test splitting
-   Feature scaling with a Scikit-learn pipeline
-   Linear regression and model evaluation
-   Saving reproducible project outputs

## Portfolio Improvement Ideas

-   Compare Linear Regression with Random Forest and Gradient Boosting.
-   Add cross-validation and hyperparameter tuning.
-   Track experiments and document model comparisons.
-   Add unit tests and a notebook explaining the findings.
-   Replace the built-in dataset with a domain-specific dataset relevant
    to your specialization.

## Project Structure

``` text
data_science_tool_mastery/
├── README.md
├── requirements.txt
└── data_science_tool_mastery.py
```

## Note

This is an educational demonstration, not a clinical prediction tool.
Model performance on this dataset should not be interpreted as medical
advice.
