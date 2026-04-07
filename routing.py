import pandas as pd
from math import sqrt

def nearest_neighbor(start, bins):

    # Load latest data
    df = pd.read_csv("data/bin_sensor_data.csv")

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Get latest location for each bin
    latest = df.sort_values("timestamp").groupby("bin_id").tail(1)

    # Create location dictionary
    bin_locations = {
        f"Bin_{i+1}": (row["x"], row["y"])
        for i, (_, row) in enumerate(latest.iterrows())
    }

    # Distance function
    def distance(a, b):
        return sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

    route = [start]
    unvisited = bins.copy()
    unvisited.remove(start)

    current = start

    while unvisited:
        next_bin = min(
            unvisited,
            key=lambda b: distance(bin_locations[current], bin_locations[b])
        )
        route.append(next_bin)
        unvisited.remove(next_bin)
        current = next_bin

    return route