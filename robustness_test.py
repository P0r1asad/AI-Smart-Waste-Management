import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# Load dataset
df = pd.read_csv("data/bin_sensor_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["bin_id", "timestamp"])

# Add noise to gas level (simulate sensor error)
np.random.seed(42)
df["gas_level"] += np.random.normal(0, 3, len(df))

# Introduce 5% missing values
mask = np.random.rand(len(df)) < 0.05
df.loc[mask, "gas_level"] = np.nan

print("Missing values introduced:", df["gas_level"].isna().sum())

# Handle missing values
df["gas_level"] = df["gas_level"].fillna(df["gas_level"].median())

# Create lag features
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["lag_1"] = df.groupby("bin_id")["fill_level"].shift(1)
df["lag_2"] = df.groupby("bin_id")["fill_level"].shift(2)

df = df.dropna()

# Load trained forecasting model
model = joblib.load("models/fill_forecast_model.pkl")

features = ["lag_1", "lag_2", "hour", "day_of_week", "gas_level"]

X = df[features]
y = df["fill_level"]

# Predict
y_pred = model.predict(X)

rmse = np.sqrt(mean_squared_error(y, y_pred))
mape = mean_absolute_percentage_error(y, y_pred) * 100

print("\n===== ROBUSTNESS TEST RESULTS =====")
print(f"RMSE after noise: {rmse:.2f}")
print(f"MAPE after noise: {mape:.2f}%")
