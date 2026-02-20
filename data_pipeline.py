import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

print("Generating Advanced 6G Network Slicing Data...")
np.random.seed(42)

# Generate 30 days of data, logged every 10 minutes
time_steps = 30 * 24 * 6 
timestamps = pd.date_range(start="2026-03-01", periods=time_steps, freq="10min")
time_array = np.arange(time_steps)

# --- 1. eMBB Traffic (Human-centric, predictable daily sine wave) ---
# Peaks mid-day, drops at night. Range: ~1.0 to 4.0 Tbps
daily_pattern = np.sin(time_array / (24 * 6 / (2 * np.pi))) 
embb_noise = np.random.normal(0, 0.2, time_steps)
embb_tbps = 2.5 + (daily_pattern * 1.5) + embb_noise
embb_tbps = np.maximum(embb_tbps, 0.1) # Prevent negative bandwidth

# --- 2. URLLC Traffic (Critical events, highly bursty and unpredictable) ---
# Low baseline, but random 1% chance of a massive traffic spike
urllc_tbps = np.random.normal(0.2, 0.05, time_steps) # Steady low baseline
spike_chances = np.random.rand(time_steps)
# Inject sudden spikes up to 3.0 Tbps to simulate emergencies/autonomous events
urllc_tbps[spike_chances > 0.99] += np.random.uniform(1.5, 3.0, size=len(urllc_tbps[spike_chances > 0.99]))
urllc_tbps = np.maximum(urllc_tbps, 0.05)

# --- 3. mMTC Traffic (Massive IoT, steady growth with high-frequency jitter) ---
# Represents millions of devices constantly pinging the network
mmtc_growth = np.linspace(0.5, 1.5, time_steps) # Gradual increase over the month
mmtc_jitter = np.random.normal(0, 0.1, time_steps)
mmtc_tbps = mmtc_growth + mmtc_jitter
mmtc_tbps = np.maximum(mmtc_tbps, 0.1)

# Calculate Total Network Load and IoT Devices (tied heavily to mMTC)
total_bandwidth_tbps = embb_tbps + urllc_tbps + mmtc_tbps
iot_devices = (mmtc_tbps * 100000) + np.random.normal(0, 2000, time_steps)
iot_devices = np.maximum(iot_devices, 50000).astype(int)

# Create DataFrame
df = pd.DataFrame({
    'Timestamp': timestamps,
    'eMBB_Tbps': embb_tbps,
    'URLLC_Tbps': urllc_tbps,
    'mMTC_Tbps': mmtc_tbps,
    'Total_Bandwidth_Tbps': total_bandwidth_tbps,
    'Active_IoT_Devices': iot_devices
})

# Save to CSV
df.to_csv('6g_traffic_data.csv', index=False)
print("Data generated! Saved as '6g_traffic_data.csv'")

# Quick mathematical summary for your research logs
print("\nDataset Summary Statistics (Tbps):")
print(f"eMBB  - Mean: {embb_tbps.mean():.2f}, Max: {embb_tbps.max():.2f}")
print(f"URLLC - Mean: {urllc_tbps.mean():.2f}, Max: {urllc_tbps.max():.2f}")
print(f"mMTC  - Mean: {mmtc_tbps.mean():.2f}, Max: {mmtc_tbps.max():.2f}") 