
import streamlit as st
import pandas as pd
import joblib


model = joblib.load('icecream_model.pkl')


st.title("🍦 Ice Cream Sales Prediction")

st.write("Predict daily ice cream sales based on temperature and advertisements.")


temperature = st.number_input(
    "Temperature (°C)",
    min_value=0,
    max_value=50,
    value=30
)


advertisements = st.number_input(
    "Number of Advertisements",
    min_value=0,
    max_value=20,
    value=4
)

if st.button("Predict Sales"):

    input_data = pd.DataFrame({
        'Temperature': [temperature],
        'Advertisements': [advertisements]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Daily Sales: ₹{prediction[0] * 100:.2f}"
    )
