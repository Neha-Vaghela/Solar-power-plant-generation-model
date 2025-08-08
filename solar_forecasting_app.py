import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# --- Custom CSS Styling ---
st.markdown("""
    <style>
            
        body {
            background-color: #0f1117;
        }
        .main {
            background-color: #1e1e2f;
            color: white;
        }
        .stButton > button {
            background-color: #00c0ff;
            color: white;
            border-radius: 10px;
            padding: 0.6em 1.2em;
            font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

# --- Load Model and Scaler ---
model = joblib.load("solar_Power_Generation_Forecasting_model.pkl")
scaler = joblib.load("scaler.pkl")

# --- App Title ---
st.markdown("<h1 style='font-size: 2.2em;'>🔆 Solar DC Power Forecasting App</h1>", unsafe_allow_html=True)

st.markdown("Enter the **environmental conditions** and **date/time** to predict the solar DC power generation.")

# --- Input Section ---
st.header("📅 Date and Time Input")
col1, col2 = st.columns(2)
with col1:
    selected_date = st.date_input("Select Date", value=datetime(2020, 6, 15).date())
with col2:
    selected_time = st.time_input("Select Time", value=datetime(2020, 6, 15, 14, 0).time())
input_time = datetime.combine(selected_date, selected_time)

st.header("🌤 Environmental Conditions")
IRRADIATION = st.number_input("☀️ IRRADIATION", min_value=0.0, step=0.1, format="%.2f")
MODULE_TEMPERATURE = st.number_input("🌡 MODULE TEMPERATURE (°C)", min_value=0.0, step=0.1, format="%.2f")
AMBIENT_TEMPERATURE = st.number_input("🌫 AMBIENT TEMPERATURE (°C)", min_value=0.0, step=0.1, format="%.2f")

# --- Prediction ---
if st.button("Predict DC Power"):
    try:
        hour = input_time.hour
        day = input_time.day
        month = input_time.month
        day_of_week = input_time.weekday()

        # Input for model
        input_df = pd.DataFrame([[IRRADIATION, MODULE_TEMPERATURE, AMBIENT_TEMPERATURE]],
                                columns=['IRRADIATION', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE'])

        # Scale and predict
        input_scaled = scaler.transform(input_df)
        predicted_dc_power = model.predict(input_scaled)

        st.success(f"⚡ **Predicted DC Power:** `{predicted_dc_power[0]:.4f} kW`")

    except ValueError as e:
        st.error(f"🚫 An error occurred: {e}")
