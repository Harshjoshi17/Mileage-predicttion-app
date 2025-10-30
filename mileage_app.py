import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# --- Paths ---
# Use the project directory (where this file lives) as base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_file = os.path.join(BASE_DIR, "model/model.pkl")
scaler_file = os.path.join(BASE_DIR, "model/scaler.pkl")
csv_file = os.path.join(BASE_DIR, "data/car_data.csv")

# --- Load model, scaler, dataset ---
with open(model_file, "rb") as f:
    model = pickle.load(f)
with open(scaler_file, "rb") as f:
    scaler = pickle.load(f)

df = pd.read_csv(csv_file)

st.set_page_config(page_title="Car Mileage App", layout="wide")
st.title("🚗 Car Mileage Predictor & Suggestion App")

# --- Section 1: Predict mileage by car name ---
st.header("Predict Mileage by Car Name")
car_name_input = st.selectbox("Select a Car Name", df['car_name'].unique())
if st.button("Predict Mileage for Selected Car"):
    car_row = df[df['car_name'] == car_name_input]
    features = car_row[['cylinders', 'displacement_cc', 'horsepower_bhp', 'weight_kg',
                        'acceleration_0_100_s', 'model_year', 'origin']].values
    features_scaled = scaler.transform(features)
    mileage_pred = model.predict(features_scaled)[0]
    st.success(f"Predicted Mileage for {car_name_input}: {mileage_pred:.2f} km/l")

# --- Section 2: Suggest Best Cars by Custom Features ---
st.header("Suggest Top 5 Cars by Your Inputs")
st.subheader("Enter Car Specifications")
cylinders = st.number_input("Cylinders", 3, 12, 4)
displacement = st.number_input("Displacement (cc)", 50, 8000, 1500)
horsepower = st.number_input("Horsepower (bhp)", 30, 1000, 100)
weight = st.number_input("Weight (kg)", 500, 5000, 1200)
acceleration = st.number_input("0-100 km/h (s)", 2.0, 30.0, 10.0)
model_year = st.number_input("Model Year", 1950, 2030, 2020)
origin = st.selectbox("Origin (1=USA, 2=Europe, 3=Japan)", [1, 2, 3])

if st.button("Find Top 5 Cars"):
    input_vector = np.array([cylinders, displacement, horsepower, weight, acceleration, model_year, origin])
    
    # Compute Euclidean distance to all cars
    distances = np.linalg.norm(df[['cylinders', 'displacement_cc', 'horsepower_bhp',
                                   'weight_kg', 'acceleration_0_100_s', 'model_year', 'origin']].values - input_vector, axis=1)
    
    # Top 5 closest cars with highest mileage
    top5_idx = distances.argsort()[:10]  # take 10 closest first
    top5_cars = df.iloc[top5_idx].sort_values(by='mileage_kmpl', ascending=False).head(5)
    
    st.subheader("Top 5 Closest Cars with Best Mileage")
    st.table(top5_cars[['car_name', 'mileage_kmpl', 'cylinders', 'displacement_cc',
                        'horsepower_bhp', 'weight_kg', 'acceleration_0_100_s',
                        'model_year', 'origin']])
