# Crop Yield Prediction using Machine Learning

## Problem Understanding
Agriculture productivity depends on environmental factors such as rainfall, fertilizer usage, and temperature.
The objective of this project is to build a machine learning model that predicts crop yield using a real-world public dataset.
This project focuses on understanding the complete machine learning workflow rather than maximizing accuracy.

## Dataset Description
The dataset used in this project is a publicly available crop yield dataset obtained from Kaggle.
It contains numerical features such as:
- Rainfall
- Fertilizer usage
- Temperature

The target variable is:
- Crop Yield

## Model Pipeline
The machine learning pipeline followed in this project:
1. Load the dataset
2. Perform data preprocessing
3. Select relevant features and target variable
4. Split data into training and testing sets
5. Train a Linear Regression model
6. Evaluate the model using regression metrics
7. Perform inference on new data

## Model Selection
Linear Regression was selected as a baseline model due to its simplicity and interpretability.
It helps in understanding the relationship between environmental factors and crop yield.

A Random Forest model was briefly experimented with, but it did not improve performance due to limited feature availability.
Hence, Linear Regression was finalized.

## Results and Metrics
The model was evaluated using:
- Mean Absolute Error (MAE)
- R² Score

Since this is a regression problem, accuracy was not used.

## Inference
The trained model predicts crop yield for new input values of rainfall, fertilizer usage, and temperature.

## Conclusion
This project demonstrates the end-to-end machine learning workflow including data preprocessing, model training,
evaluation, and inference using a real-world dataset.
