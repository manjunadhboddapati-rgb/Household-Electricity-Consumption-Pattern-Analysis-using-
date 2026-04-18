import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1) Use FULL PATH or be sure file is in same folder
filename = r"C:\Users\manju\OneDrive\Desktop\2-2 project\code 2\household_power_consumption.txt"

# 2) Read WITHOUT parse_dates to avoid FutureWarning
df = pd.read_csv(
    filename,
    sep=';',
    na_values=['?'],
    low_memory=False
)

# 3) Create datetime index cleanly (no deprecation)
df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True)
df.set_index('datetime', inplace=True)
df.drop(columns=['Date', 'Time'], inplace=True)

# Convert columns to numeric
numeric_cols = df.columns
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

# Sub_metering_4
df['sub_metering_4'] = (df['Global_active_power'] * 1000 / 60) - (
    df['Sub_metering_1'] + df['Sub_metering_2'] + df['Sub_metering_3']
)

# Hourly resample
df_hourly = df.resample('H').agg({
    'Global_active_power': 'mean',
    'Voltage': 'mean',
    'Global_intensity': 'mean',
    'Sub_metering_1': 'sum',
    'Sub_metering_2': 'sum',
    'Sub_metering_3': 'sum',
    'sub_metering_4': 'sum'
})
df_hourly.dropna(inplace=True)

print(f"Hourly shape: {df_hourly.shape}")

# Add hour column
df_hourly['hour'] = df_hourly.index.hour

# Plots
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Time series
df_hourly['Global_active_power'].plot(ax=axes[0,0], title='Hourly Active Power')
axes[0,0].set_ylabel('kW')

# Daily avg
df_daily = df_hourly.resample('D')['Global_active_power'].mean()
df_daily.plot(ax=axes[0,1], title='Daily Patterns')
axes[0,1].set_ylabel('Avg kW')

# Hourly bar
hourly_avg = df_hourly.groupby('hour')['Global_active_power'].mean()
hourly_avg.plot(kind='bar', ax=axes[1,0], title='Avg by Hour')
axes[1,0].set_xlabel('Hour')
axes[1,0].tick_params(axis='x', rotation=0)

# Hist
df_hourly['Global_active_power'].hist(bins=50, ax=axes[1,1])
axes[1,1].set_title('Distribution')

plt.tight_layout()
plt.savefig('eda_plots.png')
plt.show()

# Peak Detection
threshold = df_hourly['Global_active_power'].mean() + 2 * df_hourly['Global_active_power'].std()
df_hourly['is_peak'] = df_hourly['Global_active_power'] > threshold

peak_hours = df_hourly[df_hourly['is_peak']].groupby('hour').size()
peak_hours.plot(kind='bar', title='Peak Periods', figsize=(10,4))
plt.xlabel('Hour')
plt.ylabel('# Peaks')
plt.xticks(rotation=0)
plt.savefig('peak_hours.png')
plt.show()

print("Top Peak Hours:\n", peak_hours.sort_values(ascending=False).head())

df_hourly.to_csv('household_analysis_hourly.csv')
print("Saved to 'household_analysis_hourly.csv'")