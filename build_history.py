"""Build customer_history.csv for policy.py."""

import sys
import pandas as pd

pack = sys.argv[1]

# Read both datasets
trips = pd.read_csv(pack + "/trips.csv")
recent = pd.read_csv(pack + "/recent_labelled.csv")

# Combine the two datasets
data = pd.concat([trips, recent], ignore_index=True)

# Keep completed trips only
completed = data[data["request_failed"] == 0]

# Count completed trips for each customer
history = completed.groupby("customer_id").size().reset_index(name="completed_trips")

# Save the file next to policy.py
history.to_csv("customer_history.csv", index=False)

print("wrote customer_history.csv")