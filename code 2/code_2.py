import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.ensemble import RandomForestRegressor

plt.style.use("seaborn-v0_8")

print("CWD:", os.getcwd())

# ---------------------------
# 1) LOAD AND PREPARE DATA
# ---------------------------
df = pd.read_csv(
    r"C:\Users\manju\OneDrive\Desktop\2-2 project\code\household_power_consumption.txt",
    sep=";",
    na_values="?",
    low_memory=False
)

df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True,
    format="%d/%m/%Y %H:%M:%S"
)
df = df.set_index("datetime")

# convert to numeric
for col in ["Global_active_power", "Global_reactive_power",
            "Voltage", "Global_intensity",
            "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["Global_active_power"])

# energy in kWh per minute
df["energy_kwh"] = df["Global_active_power"] * (1/60.0)

# time features
df["hour"] = df.index.hour
df["day"] = df.index.day
df["month"] = df.index.month
df["year"] = df.index.year
df["weekday"] = df.index.weekday      # 0=Mon
df["is_weekend"] = (df["weekday"] >= 5).astype(int)

print("Data shape after cleaning:", df.shape)

# ---------------------------
# 2) DAILY & WEEKLY AGGREGATES
# ---------------------------
daily = df.resample("D").agg({
    "energy_kwh": "sum",
    "Global_active_power": "mean",
    "Global_reactive_power": "mean",
    "Voltage": "mean",
    "Global_intensity": "mean"
})

weekly = df["energy_kwh"].resample("W").sum()

# plot daily energy
plt.figure(figsize=(12, 4))
daily["energy_kwh"].plot()
plt.title("Daily Household Electricity Consumption (kWh)")
plt.ylabel("kWh")
plt.tight_layout()
plt.show()

# boxplot by month (seasonality)
daily["month"] = daily.index.month
plt.figure(figsize=(10, 4))
sns.boxplot(x="month", y="energy_kwh", data=daily)
plt.title("Monthly Distribution of Daily Energy Consumption")
plt.xlabel("Month")
plt.ylabel("Daily kWh")
plt.tight_layout()
plt.show()

# ---------------------------
# 3) TIME SERIES DECOMPOSITION (ADVANCED EDA)
# ---------------------------
# use a subset (e.g., first 2 years) to keep it fast
daily_subset = daily["energy_kwh"].dropna().iloc[:730]

result = seasonal_decompose(daily_subset, model="additive", period=7)
fig = result.plot()
fig.set_size_inches(12, 8)
plt.suptitle("Time Series Decomposition of Daily Energy (Trend/Seasonal/Residual)", y=0.95)
plt.tight_layout()
plt.show()

# ---------------------------
# 4) HOURLY PATTERNS & WEEKDAY VS WEEKEND
# ---------------------------
hourly = df.groupby("hour")["energy_kwh"].mean()
hourly_wd = df[df["is_weekend"] == 0].groupby("hour")["energy_kwh"].mean()
hourly_we = df[df["is_weekend"] == 1].groupby("hour")["energy_kwh"].mean()

plt.figure(figsize=(8, 4))
hourly.plot(kind="bar")
plt.title("Average Energy Use by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Average kWh")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
hourly_wd.plot(label="Weekday")
hourly_we.plot(label="Weekend")
plt.legend()
plt.title("Hourly Usage: Weekday vs Weekend")
plt.xlabel("Hour of Day")
plt.ylabel("Average kWh")
plt.tight_layout()
plt.show()

# ---------------------------
# 5) CLUSTERING DAILY LOAD PROFILES (ADVANCED)
#    Each day = 24 features (energy per hour)
# ---------------------------
# pivot to daily x 24 hours matrix
hourly_all = df.groupby([df.index.date, df.index.hour])["energy_kwh"].sum().unstack(fill_value=0)
hourly_all.index = pd.to_datetime(hourly_all.index)  # index = day

print("Daily-hourly matrix shape:", hourly_all.shape)

# scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(hourly_all)

# choose number of clusters (e.g., 3)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

hourly_all["cluster"] = clusters

# plot average profile per cluster
plt.figure(figsize=(10, 5))
for c in range(k):
    profile = hourly_all[hourly_all["cluster"] == c].iloc[:, :-1].mean()
    plt.plot(range(24), profile, label=f"Cluster {c}")
plt.xticks(range(24))
plt.xlabel("Hour of Day")
plt.ylabel("Average kWh")
plt.title("Typical Daily Load Profiles by Cluster")
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------
# 6) SIMPLE FORECASTING MODEL (MACHINE LEARNING)
#    Predict next-day energy using previous day features
# ---------------------------
# prepare supervised learning dataset
daily_ml = daily.copy()
daily_ml["prev_day_kwh"] = daily_ml["energy_kwh"].shift(1)
daily_ml["prev2_day_kwh"] = daily_ml["energy_kwh"].shift(2)
daily_ml["weekday"] = daily_ml.index.weekday
daily_ml["month"] = daily_ml.index.month

daily_ml = daily_ml.dropna(subset=["prev_day_kwh", "prev2_day_kwh"])

features = ["prev_day_kwh", "prev2_day_kwh", "weekday", "month"]
X = daily_ml[features]
y = daily_ml["energy_kwh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
print(f"Random Forest next-day prediction RMSE: {rmse:.3f} kWh")

# compare true vs predicted
plt.figure(figsize=(10, 4))
plt.plot(y_test.index, y_test, label="Actual")
plt.plot(y_test.index, y_pred, label="Predicted")
plt.title("Next-Day Energy Consumption: Actual vs Predicted (Random Forest)")
plt.xlabel("Date")
plt.ylabel("kWh")
plt.legend()
plt.tight_layout()
plt.show()

print("Advanced analysis completed successfully")
