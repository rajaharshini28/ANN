import streamlit as st
import numpy as np
import joblib

from tensorflow.keras.models import load_model

# Load Model
model = load_model("iris_model.h5")

# Load Scaler
scaler = joblib.load("scaler.pkl")

st.title("🌸 Iris Flower Classifier")

st.write(
    "Predict whether the flower is Setosa, Versicolor, or Virginica."
)

# User Inputs
sepal_length = st.number_input(
    "Sepal Length",
    min_value=0.0
)

sepal_width = st.number_input(
    "Sepal Width",
    min_value=0.0
)

petal_length = st.number_input(
    "Petal Length",
    min_value=0.0
)

petal_width = st.number_input(
    "Petal Width",
    min_value=0.0
)

if st.button("Predict"):

    data = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    data = scaler.transform(data)

    prediction = model.predict(data)

    index = np.argmax(prediction)

    classes = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    st.success(
        f"Prediction: {classes[index]}"
    )