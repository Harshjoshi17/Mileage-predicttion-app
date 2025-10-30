# scripts/train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import pickle
import os

# File paths
# Use the project directory (where this file lives) as base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(BASE_DIR, "data/car_data.csv")
model_file = os.path.join(BASE_DIR, "model/model.pkl")
scaler_file = os.path.join(BASE_DIR, "model/scaler.pkl")

# Load dataset
df = pd.read_csv(csv_file)
print(f"Loaded {len(df)} rows from dataset")

# Features and target
features = ['cylinders', 'displacement_cc', 'horsepower_bhp', 'weight_kg',
            'acceleration_0_100_s', 'model_year', 'origin']
X = df[features]
y = df['mileage_kmpl']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train_scaled, y_train)

# Evaluate
print(f"Train R²: {model.score(X_train_scaled, y_train):.4f}")
print(f"Test R²: {model.score(X_test_scaled, y_test):.4f}")

# Save model and scaler
os.makedirs(os.path.join(BASE_DIR, "model"), exist_ok=True)
with open(model_file, "wb") as f:
    pickle.dump(model, f)
with open(scaler_file, "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved successfully!")
