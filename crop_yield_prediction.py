# Crop Yield Prediction Project
# This project predicts agricultural crop yield using basic ML techniques

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Reading the dataset collected from Kaggle
data = pd.read_csv("crop_dataset.csv")

# Cleaning column names to avoid issues during model training
data.columns = data.columns.str.strip()

# Selecting input features and target variable
X = data[["Rainfall", "Fertilizer", "Temperature"]]
y = data["Yield"]

# Splitting the dataset into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Training a Linear Regression model as a baseline
model = LinearRegression()
model.fit(X_train, y_train)

# Predicting crop yield on test data
y_pred = model.predict(X_test)

# Evaluating the model using regression metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Results")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Predicting yield for a new sample input
sample_input = pd.DataFrame(
    [[1485, 121, 16.5]],
    columns=["Rainfall", "Fertilizer", "Temperature"]
)

predicted_yield = model.predict(sample_input)
print("Predicted Yield for Sample Input:", predicted_yield[0])
