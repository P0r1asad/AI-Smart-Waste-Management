# ==========================================
# Routing Robustness Test
# ==========================================

import pandas as pd
import numpy as np
import joblib
from math import sqrt

np.random.seed(42)

# ------------------------------------------
# LOAD DATA
# ------------------------------------------

df = pd.read_csv("data/bin_sensor_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["bin_id", "timestamp"])

# ------------------------------------------
# CREATE FEATURES
# ------------------------------------------

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["lag_1"] = df.groupby("bin_id")["fill_level"].shift(1)
df["lag_2"] = df.groupby("bin_id")["fill_level"].shift(2)
df = df.dropna()

# ------------------------------------------
# LOAD FORECAST MODEL
# ------------------------------------------

model = joblib.load("models/fill_forecast_model.pkl")

features = ["lag_1", "lag_2", "hour", "day_of_week", "gas_level"]

df["predicted_clean"] = model.predict(df[features])

# ------------------------------------------
# ADD NOISE TO PREDICTIONS
# ------------------------------------------

noise = np.random.normal(0, 5, len(df))
df["predicted_noisy"] = df["predicted_clean"] + noise
df["predicted_noisy"] = df["predicted_noisy"].clip(0, 100)

# ------------------------------------------
# GET LATEST STATUS
# ------------------------------------------

latest_clean = df.groupby("bin_id").tail(1).copy()
latest_noisy = latest_clean.copy()

latest_clean["predicted_fill"] = latest_clean["predicted_clean"]
latest_noisy["predicted_fill"] = latest_noisy["predicted_noisy"]

# ------------------------------------------
# ROUTING FUNCTION
# ------------------------------------------

def calculate_route(latest_status):

    depot_x, depot_y = 0, 0
    TRUCK_CAPACITY = 4

    def distance(x1, y1, x2, y2):
        return sqrt((x1 - x2)**2 + (y1 - y2)**2)

    # Select bins above 60%
    bins = latest_status[latest_status["predicted_fill"] >= 60].copy()
    bins = bins.sort_values("predicted_fill", ascending=False).head(TRUCK_CAPACITY)

    total_distance = 0
    current_x, current_y = depot_x, depot_y

    for _, row in bins.iterrows():
        total_distance += distance(current_x, current_y, row["x"], row["y"])
        current_x, current_y = row["x"], row["y"]

    total_distance += distance(current_x, current_y, depot_x, depot_y)

    return total_distance, len(bins)

# ------------------------------------------
# COMPARE CLEAN VS NOISY
# ------------------------------------------

clean_distance, clean_bins = calculate_route(latest_clean)
noisy_distance, noisy_bins = calculate_route(latest_noisy)

print("\n===== ROUTING ROBUSTNESS RESULTS =====\n")

print(f"Clean Distance: {clean_distance:.2f}")
print(f"Bins Serviced (Clean): {clean_bins}\n")

print(f"Noisy Distance: {noisy_distance:.2f}")
print(f"Bins Serviced (Noisy): {noisy_bins}\n")

print(f"Distance Difference: {abs(clean_distance - noisy_distance):.2f}")