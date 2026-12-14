import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

data = pd.read_csv(r"dataset/cleaned_supermarket_data.csv")

data["order_date"] = pd.to_datetime(data["order_date"])

print(data.head())
print(data.shape)
print(data.info())

numerical_features = data.select_dtypes(include=["int64", "float64"]).columns
categorical_features = data.select_dtypes(include=["object"]).columns
print("Numerical Features:")
print(numerical_features)
print("\nCategorical Features:")
print(categorical_features)

for col in numerical_features:
    plt.figure(figsize=(8, 4))
    sns.histplot(data[col], kde=True)
    plt.title("Distribution of " + col)
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()
    
for col in numerical_features:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=data[col])
    plt.title("Boxplot of " + col)
    plt.show()
    
for col in categorical_features:
    print("\nFeature:", col)
    print(data[col].value_counts())
    
for col in categorical_features:
    plt.figure(figsize=(10, 5))
    data[col].value_counts().head(15).plot(kind="bar")
    plt.title("Count of " + col)
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.show()
    
# calculate outliers 
for col in numerical_features:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR
    outliers = data[(data[col] < lower_limit) | (data[col] > upper_limit)]
    print("\nFeature:", col)
    print("Lower Limit:", lower_limit)
    print("Upper Limit:", upper_limit)
    print("Number of Outliers:", len(outliers))
    
selected_features = [
    "unit_price",
    "quantity",
    "discount_rate",
    "net_sales",
    "profit"
]
sns.pairplot(data[selected_features])
plt.show()

data["year"] = data["order_date"].dt.year
data["month"] = data["order_date"].dt.month
data["month_name"] = data["order_date"].dt.month_name()
data["day"] = data["order_date"].dt.day
data["day_name"] = data["order_date"].dt.day_name()
data["quarter"] = data["order_date"].dt.quarter


# Summary 
print("TOTAL TRANSACTION LINES:", len(data))
print("TOTAL ORDERS:", data["order_id"].nunique())
print("TOTAL CUSTOMERS:", data["customer_id"].nunique())
print("TOTAL PRODUCTS:", data["product_id"].nunique())
print("TOTAL CATEGORIES:", data["category"].nunique())
print("TOTAL NET SALES:", data["net_sales"].sum())
print("TOTAL GROSS SALES:", data["gross_sales"].sum())
print("TOTAL PROFIT:", data["profit"].sum())
print("AVERAGE TRANSACTION LINE SALES:", data["net_sales"].mean())
print("AVERAGE PROFIT PER TRANSACTION LINE:", data["profit"].mean())
print("AVERAGE CUSTOMER AGE:", data["customer_age"].mean())
print("AVERAGE RATING:", data["rating"].mean())