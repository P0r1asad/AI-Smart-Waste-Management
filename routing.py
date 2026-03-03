# ==========================================
# AI Smart Waste Management - Practical Multi-Trip Routing
# ==========================================

import pandas as pd
import numpy as np
import joblib
from math import sqrt

# ------------------------------------------
# 1. LOAD DATA
# ------------------------------------------

df = pd.read_csv("data/bin_sensor_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["bin_id", "timestamp"])

# ------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek

df["lag_1"] = df.groupby("bin_id")["fill_level"].shift(1)
df["lag_2"] = df.groupby("bin_id")["fill_level"].shift(2)

df = df.dropna()

# ------------------------------------------
# 3. LOAD FORECAST MODEL
# ------------------------------------------

model = joblib.load("models/fill_forecast_model.pkl")
features = ["lag_1", "lag_2", "hour", "day_of_week", "gas_level"]
df["predicted_fill"] = model.predict(df[features])

# ------------------------------------------
# 4. RISK CLASSIFICATION
# ------------------------------------------

def classify_risk(fill):
    if fill < 50:
        return "Low"
    elif fill < 65:
        return "Medium"
    elif fill < 80:
        return "High"
    else:
        return "Critical"

df["risk_level"] = df["predicted_fill"].apply(classify_risk)

risk_weight_map = {"Low":1, "Medium":2, "High":3, "Critical":4}
df["risk_weight"] = df["risk_level"].map(risk_weight_map)

df["priority_score"] = (
    0.5 * df["predicted_fill"] +
    0.2 * df["gas_level"] +
    0.3 * (df["risk_weight"] * 10)
)

# ------------------------------------------
# 5. GET LATEST BIN STATUS
# ------------------------------------------

latest_status = df.groupby("bin_id").tail(1).copy()

# ------------------------------------------
# 6. PRACTICAL SERVICE CONDITIONS
# ------------------------------------------

avg_fill = latest_status["predicted_fill"].mean()
dynamic_threshold = max(60, avg_fill)

GAS_EMERGENCY_THRESHOLD = 70
OVERFLOW_BUFFER = 85

bins_to_service = latest_status[
    (latest_status["predicted_fill"] >= dynamic_threshold) |
    (latest_status["gas_level"] >= GAS_EMERGENCY_THRESHOLD) |
    (latest_status["predicted_fill"] >= OVERFLOW_BUFFER)
].copy()

# ------------------------------------------
# 7. ROUTING SETUP
# ------------------------------------------

TRUCK_CAPACITY = 4
depot_x, depot_y = 0, 0

def distance(x1, y1, x2, y2):
    return sqrt((x1 - x2)**2 + (y1 - y2)**2)

total_distance_all_trips = 0
trip_number = 1

print("\n===== PRACTICAL MULTI-TRIP ROUTING =====\n")
print(f"Dynamic Threshold: {dynamic_threshold:.2f}%")
print(f"Total Urgent Bins: {len(bins_to_service)}")
print(f"Truck Capacity per Trip: {TRUCK_CAPACITY}\n")

while not bins_to_service.empty:

    print(f"--- Trip {trip_number} ---")

    # Select bins for this trip
    current_trip = bins_to_service.sort_values(
        "priority_score", ascending=False
    ).head(TRUCK_CAPACITY)

    remaining_bins = bins_to_service.drop(current_trip.index)

    # Nearest neighbor routing
    current_x, current_y = depot_x, depot_y
    trip_distance = 0

    trip_bins = current_trip.copy()

    while not trip_bins.empty:
        trip_bins["temp_distance"] = trip_bins.apply(
            lambda row: distance(current_x, current_y, row["x"], row["y"]), axis=1
        )

        next_bin = trip_bins.sort_values("temp_distance").iloc[0]

        trip_distance += next_bin["temp_distance"]
        current_x, current_y = next_bin["x"], next_bin["y"]

        trip_bins = trip_bins.drop(next_bin.name)

    trip_distance += distance(current_x, current_y, depot_x, depot_y)

    print(f"Bins Serviced: {len(current_trip)}")
    print(f"Trip Distance: {trip_distance:.2f}\n")

    total_distance_all_trips += trip_distance

    # Boost priority for deferred bins
    if not remaining_bins.empty:
        remaining_bins["priority_score"] += 5

    bins_to_service = remaining_bins
    trip_number += 1

print(f"Total Distance Across All Trips: {total_distance_all_trips:.2f}")