import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("day.csv")
print("Table size:", df.shape)
print("Columns:", list(df.columns))
print(df.head(3).to_string())

df['dteday'] = pd.to_datetime(df['dteday'])
df = df.sort_values("dteday").reset_index(drop=True)

print ("Total missing values:", df.isna().sum().sum())
print("Date diapason:",df["dteday"].min(), " ->", df["dteday"].max())
full_range = pd.date_range(df["dteday"].min(), df["dteday"].max(), freq="D")
missing_dates = full_range.difference(df["dteday"])
print("Missing days in the calendar:", len(missing_dates))

print(df["cnt"].describe())

plt.figure(figsize=(12, 4))
# Plot raw daily demand to inspect trend, seasonality, and anomalies
plt.plot(df["dteday"], df["cnt"], linewidth=1.0)
plt.title("Daily Bike Sharing Demand (cnt)")
plt.xlabel("Date")
plt.ylabel("Daily Rentals")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# Daily bike rentals show a strong annual seasonality, a clear upward trend from 2011 to 2012, and a few sharp downward spikes (most notably near late October 2012), likely tied to severe weather rather than missing data.
# Print top 5 lowest-demand days to spot potential anomalies (e.g., severe weather)
print("\nLowest demand days:")
print(df.nsmallest(5, "cnt")[["dteday", "cnt", "weathersit", "temp", "workingday"]].to_string(index=False))

# Compare average demand across weekdays and user segments
by_weekday = df.groupby("weekday")[["cnt", "casual", "registered"]].mean().round(1)
print(by_weekday.to_string())

plt.figure(figsize=(8, 4))
plt.plot(by_weekday.index, by_weekday["registered"], marker="o", label="Registered")
plt.plot(by_weekday.index, by_weekday["casual"], marker="o", label="Casual")
plt.title("Average Rentals by Weekday")
plt.xlabel("Weekday (0=Sun, 6=Sat)")
plt.ylabel("Average Rentals")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()