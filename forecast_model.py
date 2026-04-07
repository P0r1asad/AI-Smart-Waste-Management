# ==========================================
# AI Smart Waste Management - Forecast Model
# ==========================================

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from xgboost import XGBRegressor
import joblib
import os

# ------------------------------------------
# 1. SIMULATE SMART BIN DATASET
# ------------------------------------------

np.random.seed(42)

NUM_BINS = 12
DAYS = 30
HOURS = 24
TOTAL_HOURS = DAYS * HOURS

start_time = datetime(2026, 1, 1)

bins = []

for i in range(NUM_BINS):
    bin_id = f"B{i+1}"
    x = np.random.randint(0, 100)
    y = np.random.randint(0, 100)
    
    fill = np.random.uniform(0, 20)
    
    for h in range(TOTAL_HOURS):
        timestamp = start_time + timedelta(hours=h)
        hour = timestamp.hour
        
        # Day vs night waste generation
        if 8 <= hour <= 20:
            increment = np.random.uniform(1.5, 4.0)
        else:
            increment = np.random.uniform(0.5, 1.5)
        
        fill += increment
        
        # Simulate bin emptying
        if fill >= 95:
            fill = np.random.uniform(3, 8)
        
        gas_level = fill * 0.6 + np.random.normal(0, 2)
        
        bins.append([
            bin_id,
            timestamp,
            x,
            y,
            round(fill, 2),
            round(max(gas_level, 0), 2)
        ])

df = pd.DataFrame(bins, columns=[
    "bin_id",
    "timestamp",
    "x",
    "y",
    "fill_level",
    "gas_level"
])

# ------------------------------------------
# SAVE DATA
# ------------------------------------------

if not os.path.exists("data"):
    os.makedirs("data")

df.to_csv("data/bin_sensor_data.csv", index=False)
print("Dataset saved as data/bin_sensor_data.csv")

# ------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------

df = df.sort_values(["bin_id", "timestamp"])

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek

df["lag_1"] = df.groupby("bin_id")["fill_level"].shift(1)
df["lag_2"] = df.groupby("bin_id")["fill_level"].shift(2)

df = df.dropna()

# ------------------------------------------
# 3. TRAIN TEST SPLIT
# ------------------------------------------

train_cutoff = start_time + timedelta(days=25)

train_df = df[df["timestamp"] < train_cutoff]
test_df = df[df["timestamp"] >= train_cutoff]

features = ["lag_1", "lag_2", "hour", "day_of_week", "gas_level"]
target = "fill_level"

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

# ------------------------------------------
# 4. MODEL TRAINING
# ------------------------------------------

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------------------------
# 5. EVALUATION
# ------------------------------------------

y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = mean_absolute_percentage_error(y_test, y_pred) * 100

print("=================================")
print("Forecasting Model Performance")
print("=================================")
print(f"RMSE  : {rmse:.2f}")
print(f"MAPE  : {mape:.2f}%")

# ------------------------------------------
# 6. SAVE MODEL
# ------------------------------------------

if not os.path.exists("models"):
    os.makedirs("models")

joblib.dump(model, "models/fill_forecast_model.pkl")

print("\nModel saved as models/fill_forecast_model.pkl")

# ------------------------------------------
# 7. PREDICTION FUNCTION (FOR PIPELINE)
# ------------------------------------------

loaded_model = joblib.load("models/fill_forecast_model.pkl")

def predict_fill(data):
    """
    Input: raw sensor row
    Output: predicted fill level
    """

    data = data.copy()

    # Convert timestamp
    data["timestamp"] = pd.to_datetime(data["timestamp"])

    # Create features
    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek

    # Approximate lag values (practical approach)
    data["lag_1"] = data["fill_level"]
    data["lag_2"] = data["fill_level"]

    features = ["lag_1", "lag_2", "hour", "day_of_week", "gas_level"]

    pred = loaded_model.predict(data[features])

    return float(pred[0])