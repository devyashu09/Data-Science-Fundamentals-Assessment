# Hands-On Data Lab Implementation

## Project Overview
This project demonstrates basic data analysis concepts using Java. It performs simple calculations on a sample dataset, analyzes subject-wise marks, and displays the results through a text-based bar chart.

This project was developed as part of the **Hands-On Data Lab Implementation Assessment**.

## Objectives
- Work with datasets using Java arrays.
- Perform basic data analysis.
- Calculate statistical values such as mean, maximum, minimum, and range.
- Apply conditional statements to classify performance.
- Display data using a simple console-based visualization.

## Technologies Used
- **Programming Language:** Java
- **IDE:** Visual Studio Code
- **JDK:** Java Development Kit

## Project Structure

```text
Hands-On-Data-Lab/
│
└── DataLabImplementation.java
```

## Features
1. **Dataset Creation:** Stores subject names and marks in arrays.
2. **Mean Calculation:** Calculates the average marks.
3. **Maximum Value:** Finds the highest mark.
4. **Minimum Value:** Finds the lowest mark.
5. **Range Calculation:** Calculates the difference between maximum and minimum marks.
6. **Performance Analysis:** Classifies marks as Excellent, Good, or Needs Improvement.
7. **Data Visualization:** Displays a text-based bar chart in the console.

## Sample Dataset

| Subject | Marks |
|---|---:|
| Java | 85 |
| Python | 90 |
| Maths | 75 |
| Statistics | 80 |
| Database | 95 |

## How to Run the Project

### Step 1: Install Java
Install the Java Development Kit (JDK) and verify the installation:

```bash
java -version
javac -version
```

### Step 2: Open the Project
Open the project folder in Visual Studio Code or any Java-supported IDE.

### Step 3: Compile the Program

```bash
javac DataLabImplementation.java
```

### Step 4: Execute the Program

```bash
java DataLabImplementation
```

## Expected Output

```text
DATA LAB ANALYSIS
-------------------------
Subject       Marks
Java          85.0
Python        90.0
Maths         75.0
Statistics    80.0
Database      95.0

STATISTICAL ANALYSIS
-------------------------
Mean: 85.0
Maximum: 95.0
Minimum: 75.0
Range: 20.0

PERFORMANCE ANALYSIS
-------------------------
Java: Good
Python: Excellent
Maths: Good
Statistics: Good
Database: Excellent

DATA VISUALIZATION
-------------------------
Java         | ***************** 85.0
Python       | ****************** 90.0
Maths        | *************** 75.0
Statistics   | **************** 80.0
Database     | ******************* 95.0

Data Lab Completed Successfully!
```

*Note: The exact formatting may vary slightly depending on the code version.*

## Learning Outcomes
- Understanding arrays and loops in Java.
- Applying methods to organize code.
- Performing basic statistical calculations.
- Using conditional statements for data classification.
- Understanding simple data visualization.

## Limitations
The original assessment focuses on Python, Jupyter Notebook, and data analysis libraries such as Pandas and Matplotlib. This project is a Java-based demonstration of similar foundational concepts. It does not replace the required Python and Jupyter practical exercises.

## Author
**Devansh Kumar Gupta**  
B.Tech – Computer Science and Engineering

## Conclusion
This project provides practical experience with basic data analysis, statistical calculations, and console-based visualization using Java. It demonstrates how a small dataset can be processed and analyzed programmatically.