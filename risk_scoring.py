# ==========================================
# AI Smart Waste Management - Risk Scoring
# ==========================================

import pandas as pd
import joblib
import numpy as np

# ------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------

df = pd.read_csv("data/bin_sensor_data.csv")

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort by bin and time
df = df.sort_values(["bin_id", "timestamp"])

# ------------------------------------------
# 2. CREATE LAG FEATURES (same as training)
# ------------------------------------------

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek

df["lag_1"] = df.groupby("bin_id")["fill_level"].shift(1)
df["lag_2"] = df.groupby("bin_id")["fill_level"].shift(2)

df = df.dropna()

# ------------------------------------------
# 3. LOAD TRAINED FORECAST MODEL
# ------------------------------------------

model = joblib.load("models/fill_forecast_model.pkl")

features = ["lag_1", "lag_2", "hour", "day_of_week", "gas_level"]

# ------------------------------------------
# 4. PREDICT FILL LEVEL
# ------------------------------------------

df["predicted_fill"] = model.predict(df[features])

# ------------------------------------------
# 5. CHECK DISTRIBUTION (for analysis)
# ------------------------------------------

print("\n===== PREDICTED FILL DISTRIBUTION =====\n")
print(df["predicted_fill"].describe())

# ------------------------------------------
# 6. RISK CLASSIFICATION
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

# Map risk to numeric weight
risk_weight_map = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Critical": 4
}

df["risk_weight"] = df["risk_level"].map(risk_weight_map)

# ------------------------------------------
# 7. PRIORITY SCORE CALCULATION
# ------------------------------------------

df["priority_score"] = (
    0.6 * df["predicted_fill"] +
    0.2 * df["gas_level"] +
    0.2 * (df["risk_weight"] * 10)
)

# ------------------------------------------
# 8. GET LATEST STATUS PER BIN
# ------------------------------------------

latest_status = df.groupby("bin_id").tail(1)

# Sort by highest urgency
latest_status = latest_status.sort_values("priority_score", ascending=False)

# ------------------------------------------
# 9. DISPLAY RESULTS
# ------------------------------------------

print("\n===== BIN PRIORITY RANKING =====\n")

print(latest_status[[
    "bin_id",
    "predicted_fill",
    "gas_level",
    "risk_level",
    "risk_weight",
    "priority_score"
]])