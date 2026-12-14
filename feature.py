import pandas as pd
import numpy as np

data = pd.read_csv("dataset/cleaned_supermarket_data.csv")

data["order_date"] = pd.to_datetime(data["order_date"])

data["year"] = data["order_date"].dt.year
data["month"] = data["order_date"].dt.month
data["day"] = data["order_date"].dt.day
data["day_name"] = data["order_date"].dt.day_name()
data["total_cost"] = data["unit_cost"] * data["quantity"]

data["profit_margin"] = (data["profit"] / data["net_sales"]) * 100

data["discount_percentage"] = data["discount_rate"] * 100

print(data.head())

X = data[
    [
        "unit_price",
        "quantity",
        "discount_rate",
        "customer_age",
        "rating",
        "month",
        "day"
    ]
]
y = data["net_sales"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print(X_train.shape)
print(X_test.shape)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

model1 = LinearRegression()
model2 = DecisionTreeRegressor(random_state=42)
model3 = RandomForestRegressor(random_state=42)
model1.fit(X_train, y_train)
model2.fit(X_train, y_train)
model3.fit(X_train, y_train)

prediction1 = model1.predict(X_test)
prediction2 = model2.predict(X_test)
prediction3 = model3.predict(X_test)


# Model Evaluation 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

models = {
    "Linear Regression": prediction1,
    "Decision Tree": prediction2,
    "Random Forest": prediction3
}
for name, prediction in models.items():
    print("\nModel:", name)
    print("MAE:", mean_absolute_error(y_test, prediction))
    print("MSE:", mean_squared_error(y_test, prediction))
    print("R2 Score:", r2_score(y_test, prediction))
    
import matplotlib.pyplot as plt
plt.scatter(y_test, prediction3)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

import joblib

joblib.dump(model3, "sales_prediction_model.pkl")

print("Model Saved Successfully!")