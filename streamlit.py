import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.title("Employee Salary Prediction")


if True:

    data = pd.read_csv(r"Employee_Dataset.csv")

    st.subheader("Dataset Preview")
    st.write(data.head())

    data['salary'] = pd.to_numeric(data['salary'], errors='coerce')
    data['experience_years'] = pd.to_numeric(data['experience_years'], errors='coerce')
    data['age'] = pd.to_numeric(data['age'], errors='coerce')

    data = data.dropna(subset=['age','salary','experience_years'])

    X = data[['age','experience_years']]
    y = data['salary']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)


    st.subheader("Make Prediction")

    age = st.number_input("Enter Age", min_value=18, max_value=70, value=30)
    experience = st.number_input("Enter Experience (Years)", min_value=0, max_value=40, value=5)

    if st.button("Predict Salary"):

        prediction = model.predict([[age, experience]])

        st.success(f"Predicted Salary: {prediction[0]:.2f}")

    y_pred = model.predict(X_test)

    st.subheader("Model Evaluation")
    results = pd.DataFrame({'Actual': y_test,'Predicted': y_pred})

    st.write(results)
    st.write("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
    st.write("Mean Squared Error:", mean_squared_error(y_test, y_pred))
    st.write("R² Score:", r2_score(y_test, y_pred))