# Linear Regression - House Price Prediction
# Author: Your Name

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. Create Dataset
# --------------------------------------------------

data = {
    "area_sqft": [
        500, 600, 650, 700, 750,
        800, 850, 900, 950, 1000,
        1100, 1200, 1300, 1400, 1500,
        1600, 1700, 1800, 1900, 2000
    ],

    "price_lakh": [
        25, 30, 32, 35, 38,
        40, 43, 46, 48, 52,
        57, 61, 65, 70, 75,
        80, 86, 90, 96, 102
    ]
}

df = pd.DataFrame(data)

print("\nDataset:")
print(df)


# --------------------------------------------------
# 2. Prepare Features and Target
# --------------------------------------------------

X = df[["area_sqft"]]
y = df["price_lakh"]


# --------------------------------------------------
# 3. Split Data into Training and Testing
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------------------------
# 4. Create and Train Linear Regression Model
# --------------------------------------------------

model = LinearRegression()

model.fit(X_train, y_train)


# --------------------------------------------------
# 5. Make Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)


# --------------------------------------------------
# 6. Model Evaluation
# --------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("-------------------------")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")


# --------------------------------------------------
# 7. Regression Equation
# --------------------------------------------------

slope = model.coef_[0]
intercept = model.intercept_

print("\nLinear Regression Equation:")
print(f"Price = {intercept:.2f} + ({slope:.4f} × Area)")


# --------------------------------------------------
# 8. Predict House Price
# --------------------------------------------------

area = 1250

prediction = model.predict([[area]])[0]

print("\nNew Prediction:")
print("-------------------------")
print(f"House Area: {area} sqft")
print(f"Predicted Price: ₹{prediction:.2f} lakh")


# --------------------------------------------------
# 9. Visualization
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    X,
    y,
    color="blue",
    label="Actual Data"
)

plt.plot(
    X,
    model.predict(X),
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.scatter(
    X_test,
    y_pred,
    color="green",
    s=80,
    label="Test Predictions"
)

plt.xlabel("House Area (sqft)")
plt.ylabel("Price (Lakh ₹)")
plt.title("House Price Prediction using Linear Regression")

plt.legend()
plt.grid(True)

plt.show()