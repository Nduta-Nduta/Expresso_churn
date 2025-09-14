
# Expresso Churn - Streamlit App

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Load trained model and scaler
model = joblib.load("expresso_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load LabelEncoders
encoders = {}
for file in os.listdir("encoders"):
    if file.endswith("_le.pkl"):
        col_name = file.replace("_le.pkl", "")
        encoders[col_name] = joblib.load(os.path.join("encoders", file))

# Load dataset headers (first 10 rows) for feature names
df = pd.read_csv("Expresso_churn_dataset.csv", engine="python", nrows=10, on_bad_lines="skip")
df.columns = df.columns.str.strip().str.upper()
target_col = "REVENUE"
feature_cols = [col for col in df.columns if col != target_col]

# Collect user inputs
st.title("Expresso Churn Revenue Prediction")
st.markdown("Enter customer details to predict expected REVENUE.")

st.sidebar.header("Customer Features")
user_input = {}
for col in feature_cols:
    if col in encoders:
        options = encoders[col].classes_.tolist()
        user_input[col] = st.sidebar.selectbox(col, options)
    else:
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        user_input[col] = st.sidebar.number_input(col, min_value=min_val, max_value=max_val, value=min_val)

input_df = pd.DataFrame([user_input])

# Encode categorical columns
for col, le in encoders.items():
    input_df[col] = le.transform(input_df[col].astype(str))

# Scale features
input_scaled = scaler.transform(input_df)

# Predict REVENUE
if st.button("Predict REVENUE"):
    prediction = model.predict(input_scaled)
    st.success(f"Predicted REVENUE: {prediction[0]:.2f}")

