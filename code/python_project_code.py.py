import os
import pandas as pd
import matplotlib.pyplot as plt

print("CWD:", os.getcwd())

# 1) Load the data (ABSOLUTE PATH)
df = pd.read_csv(
    r"C:\Users\manju\OneDrive\Desktop\2-2 project\code\household_power_consumption.txt",
    sep=";",
    na_values="?",
    low_memory=False
)

# 2) Create datetime column
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    dayfirst=True,
    format="%d/%m/%Y %H:%M:%S"
)

# 3) Set datetime as index and clean
df = df.set_index("datetime")
df["Global_active_power"] = pd.to_numeric(df["Global_active_power"], errors="coerce")
df = df.dropna(subset=["Global_active_power"])

# 4) Convert power (kW) to energy (kWh) for each minute
df["energy_kwh"] = df["Global_active_power"] * (1/60.0)

# 5) Daily and weekly usage
daily = df["energy_kwh"].resample("D").sum()
weekly = df["energy_kwh"].resample("W").sum()

# 6) Plot daily usage
plt.figure(figsize=(10, 4))
daily.plot()
plt.title("Daily Household Electricity Consumption (kWh)")
plt.xlabel("Date")
plt.ylabel("kWh")
plt.tight_layout()
plt.show()

# 7) Plot weekly usage
plt.figure(figsize=(10, 4))
weekly.plot()
plt.title("Weekly Household Electricity Consumption (kWh)")
plt.xlabel("Week")
plt.ylabel("kWh")
plt.tight_layout()
plt.show()

# 8) Peak hours + weekday/weekend
df["hour"] = df.index.hour
df["weekday"] = df.index.weekday        # 0=Mon, 6=Sun
df["is_weekend"] = df["weekday"] >= 5

hourly = df.groupby("hour")["energy_kwh"].mean()
hourly_wd = df[~df["is_weekend"]].groupby("hour")["energy_kwh"].mean()
hourly_we = df[df["is_weekend"]].groupby("hour")["energy_kwh"].mean()

# 9) Plot average energy per hour
plt.figure(figsize=(8, 4))
hourly.plot(kind="bar")
plt.title("Average Energy Use by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Average kWh")
plt.tight_layout()
plt.show()

# 10) Plot weekday vs weekend pattern
plt.figure(figsize=(8, 4))
hourly_wd.plot(label="Weekday")
hourly_we.plot(label="Weekend")
plt.legend()
plt.title("Hourly Usage: Weekday vs Weekend")
plt.xlabel("Hour of Day")
plt.ylabel("Average kWh")
plt.tight_layout()
plt.show()

print("Script completed successfully")