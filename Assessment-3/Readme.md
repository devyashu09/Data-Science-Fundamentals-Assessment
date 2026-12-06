Real-World Dataset Analysis
Project Overview
This project performs exploratory data analysis (EDA) on the real-world Titanic passenger dataset. It explores passenger information, cleans missing data, calculates survival statistics, and creates visualizations to identify patterns.
Dataset
- Name: Titanic passenger dataset
- Source: Seaborn Data Repository
- URL: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv
- Topic: Passenger demographics, ticket class, fare, and survival outcome
The script downloads the dataset when it runs, so an internet connection is required.
Objectives
1. Load and inspect a real-world dataset.
2. Perform exploratory data analysis.
3. Handle missing values and duplicate records.
4. Calculate descriptive statistics and survival rates.
5. Create charts and interpret the findings.
Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
Project Structure
Real-World-Dataset-Analysis/
├── titanic_analysis.py
├── README.md
└── output/
    ├── titanic_cleaned.csv
    ├── analysis_findings.txt
    ├── survival_count.png
    ├── survival_by_class.png
    ├── age_distribution.png
    └── survival_by_sex.png
Installation and Execution
1. Install Python
Install Python 3.9 or later.
2. Install required libraries
pip install pandas numpy matplotlib seaborn
3. Run the program
python titanic_analysis.py
The program downloads the dataset and creates an output folder containing the cleaned CSV file, charts, and findings report.
Analysis Performed
- Dataset dimensions, first records, data types, and summary statistics
- Missing-value and duplicate inspection
- Median imputation for missing numerical values
- Mode imputation for selected categorical columns
- Survival rate by passenger class and sex
- Passenger age distribution
- Saved charts and a text summary of findings
Interpretation
The generated results help compare survival patterns across passenger groups. The analysis is descriptive and shows associations in the dataset; it does not prove that any one factor caused an outcome.
Limitations
The dataset contains historical passenger records and may have missing or imperfect information. Imputation choices can affect results. The analysis is intended for learning and should not be treated as a complete historical account.
Author
Devansh Kumar Gupta
B.Tech – Computer Science and Engineering