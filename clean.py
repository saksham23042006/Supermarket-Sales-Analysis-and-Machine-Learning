
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# Load Dataset
data = pd.read_csv(r"C:\Users\Admin\OneDrive\Desktop\end to end project\supermarket_sales_transactions.csv")
# Display First Five Rows
print(data.head())

# Dataset Information
print(data.info())

# Dataset Shape
print(data.shape)

# Column Names
print(data.columns)

# Data Types
print(data.dtypes)

# Statistical Information
print(data.describe())

# Check Missing Values
print(data.isnull().sum())

# Check Duplicate Records
print("Duplicate Records:", data.duplicated().sum())

# Check Unique Values
print(data.nunique())

# Convert Date Column
data["order_date"] = pd.to_datetime(data["order_date"])

# Check Missing Values Percentage
missing_percentage = (data.isnull().sum() / len(data)) * 100
print(missing_percentage)

# Handle Missing Values
for column in data.select_dtypes(include=["object"]).columns:
    data[column] = data[column].fillna(data[column].mode()[0])

for column in data.select_dtypes(include=["number"]).columns:
    data[column] = data[column].fillna(data[column].median())

# Remove Duplicate Records
data = data.drop_duplicates()

# Check Invalid Quantities
print(data[data["quantity"] <= 0])

# Check Invalid Prices
print(data[data["unit_price"] <= 0])

# Check Invalid Costs
print(data[data["unit_cost"] < 0])

# Validate Discount Rate
print(data[(data["discount_rate"] < 0) | (data["discount_rate"] > 1)])

# Validate Sales Calculation
data["calculated_sales"] = (
    data["unit_price"] * data["quantity"] - data["discount_amount"]
)

print(data[["net_sales", "calculated_sales"]].head())

# Validate Profit Calculation
data["calculated_profit"] = (
    data["net_sales"] - (data["unit_cost"] * data["quantity"])
)

print(data[["profit", "calculated_profit"]].head())

# Remove Temporary Validation Columns
data = data.drop(columns=["calculated_sales", "calculated_profit"])

# Check Final Missing Values
print(data.isnull().sum())

# Check Final Duplicates
print("Final Duplicates:", data.duplicated().sum())

# Final Dataset Information
print(data.info())

print("Final Dataset Shape:", data.shape)

import os

os.makedirs("dataset", exist_ok=True)

data.to_csv("dataset/cleaned_supermarket_data.csv", index=False)

print("Dataset saved successfully!")
