# ===== SMART WASTE MANAGEMENT PIPELINE =====

from computer_vision import detect_waste
from forecast_model import predict_fill
from risk_scoring import compute_risk
from routing import nearest_neighbor

import pandas as pd
import os
import random

print("\n===== SMART WASTE PIPELINE START =====\n")

# ------------------------------------------
# LOAD DATA
# ------------------------------------------

sensor_df = pd.read_csv("data/bin_sensor_data.csv")
sensor_df["timestamp"] = pd.to_datetime(sensor_df["timestamp"])

# ------------------------------------------
# LOAD IMAGES
# ------------------------------------------

image_folder = "images/train"

all_images = [
    f for f in os.listdir(image_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

if len(all_images) == 0:
    raise Exception("No images found!")

print(f"Total images found: {len(all_images)}")

# ------------------------------------------
# SELECT RANDOM IMAGES (CLEAN APPROACH)
# ------------------------------------------

num_bins = 5   
bins = [f"Bin_{i+1}" for i in range(num_bins)]

selected_images = random.sample(all_images, num_bins)

risk_scores = {}

# ------------------------------------------
# PROCESS EACH BIN
# ------------------------------------------

for i, bin_id in enumerate(bins):

    print(f"\n--- Processing {bin_id} ---")

    image_path = os.path.join(image_folder, selected_images[i])

    print(f"Using Image: {image_path}")

    # STEP 1: Computer Vision
    detection, confidence = detect_waste(image_path)

    print(f"Detection: {detection}")
    print(f"Confidence: {confidence:.2f}")

    # STEP 2: Forecast
    sample = sensor_df.iloc[[i]].copy()
    fill = predict_fill(sample)

    print(f"Predicted Fill Level: {fill:.2f}")

    # STEP 3: Risk Score
    risk = compute_risk(fill, detection, confidence)
    risk_scores[bin_id] = risk

    print(f"Risk Score: {risk:.3f}")

# ------------------------------------------
# IDENTIFY HIGH RISK BINS
# ------------------------------------------

threshold = 0.07

high_risk_bins = []

for b, r in risk_scores.items():
    print(f"Checking {b}: {r} >= {threshold}")
    if r >= threshold:
        high_risk_bins.append(b)
# ------------------------------------------
# ROUTING
# ------------------------------------------

if high_risk_bins:
    print("\n===== ROUTING =====")
    route = nearest_neighbor(high_risk_bins[0], high_risk_bins.copy())
    print("Optimized Route:", " -> ".join(route))
else:
    print("\nNo bins require immediate collection")