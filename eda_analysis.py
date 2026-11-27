
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("CODTECH DATA SCIENCE - TASK 1")
print("EXPLORATORY DATA ANALYSIS")

# Create a sample student performance dataset
data = {
    "Student": ["Arun", "Priya", "Rahul", "Sneha", "Kiran",
                "Divya", "Vijay", "Meena", "Ajay", "Kavya"],
    "Age": [20, 21, 20, 22, 21, 20, 23, 21, 22, 20],
    "Study_Hours": [2, 5, 3, 7, 4, 6, 2, 8, 5, 7],
    "Attendance": [65, 90, 70, 95, 80, 88, 60, 98, 85, 92],
    "Marks": [45, 85, 55, 95, 70, 82, 40, 98, 78, 90]
}

df = pd.DataFrame(data)

# Display dataset
print("\n1. DATASET")
print(df)

# Dataset information
print("\n2. DATASET INFORMATION")
print(df.info())

# Statistical summary
print("\n3. STATISTICAL SUMMARY")
print(df.describe())

# Check missing values
print("\n4. MISSING VALUES")
print(df.isnull().sum())

# Check duplicate records
print("\n5. DUPLICATE RECORDS")
print(df.duplicated().sum())

# Correlation analysis
print("\n6. CORRELATION")
print(df[["Age", "Study_Hours", "Attendance", "Marks"]].corr())

# Visualization 1: Marks distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Marks"], bins=5, kde=True)
plt.title("Distribution of Student Marks")
plt.xlabel("Marks")
plt.ylabel("Number of Students")
plt.savefig("marks_distribution.png")
plt.show()

# Visualization 2: Study hours vs marks
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Study_Hours", y="Marks")
plt.title("Study Hours vs Marks")
plt.savefig("study_hours_vs_marks.png")
plt.show()

# Visualization 3: Correlation heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(
    df[["Age", "Study_Hours", "Attendance", "Marks"]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Student Performance Correlation")
plt.savefig("correlation_heatmap.png")
plt.show()

# Visualization 4: Attendance vs marks
plt.figure(figsize=(8, 5))
sns.regplot(data=df, x="Attendance", y="Marks")
plt.title("Attendance vs Marks")
plt.savefig("attendance_vs_marks.png")
plt.show()


# Additional EDA insights
print("\n7. KEY FINDINGS")

print("Average Marks:", round(df["Marks"].mean(), 2))
print("Highest Marks:", df["Marks"].max())
print("Lowest Marks:", df["Marks"].min())
print("Average Attendance:", round(df["Attendance"].mean(), 2), "%")

top_student = df.loc[df["Marks"].idxmax()]
print("Top Performing Student:", top_student["Student"])
print("Top Student Marks:", top_student["Marks"])

print(
    "Correlation between Study Hours and Marks:",
    round(df["Study_Hours"].corr(df["Marks"]), 2)
)

print("\n8. EDA OBSERVATIONS")
print("- Students with more study hours generally score higher.")
print("- Attendance and marks show a positive relationship.")
print("- The dataset contains no missing values.")
print("- The dataset contains no duplicate records.")

print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY!")

