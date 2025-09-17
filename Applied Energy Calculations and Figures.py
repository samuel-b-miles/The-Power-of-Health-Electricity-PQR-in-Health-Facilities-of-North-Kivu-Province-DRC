#!/usr/bin/env python
# coding: utf-8

# 
# # MILES_PQR_Output Calculations & Figures
# 

# # Import libraries, data and pre-analysis

# ## Import libraries

# In[51]:


import pandas as pd
import os
import time
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ## Import data

# In[52]:


# Define filepaths for data input and output
IN_PATH = "data/raw/vf"  # Directory containing raw CSV files
OUT_PATH = "data/vf"  # Directory to save processed facility-specific data


# In[53]:


# Load data
## Power reliability data
saifi = pd.read_csv("data/saifi.csv")
saidi = pd.read_csv("data/saidi.csv")

## Power quality data
all_data = pd.read_csv("data/vf.csv")

## Power trace data
CSR4 = pd.read_csv("data/CSR4_Transition.csv")
CSR123_voltage = pd.read_csv("data/CSR123_voltage.csv")
CSR123_frequency = pd.read_csv("data/CSR123_frequency.csv")


# In[54]:


display(all_data)


# ## Define facility metadata mapping

# In[55]:


# === Facility Metadata Table ===
facility_metadata = pd.DataFrame({
    "DE_ID": [
        "CH1", "CH2", "CH3", "CH4", "CS1", "CS2", "CS3", "CS4", "CS5",
        "CSR1", "CSR2", "CSR3", "CSR4", "HGR1", "HGR10", "HGR11", "HGR2", "HGR3",
        "HGR4", "HGR5", "HGR6", "HGR7", "HGR8", "HGR9", "HP"
    ],
    "Facility Type": [
        "CH", "CH", "CH", "CH", "CS", "CS", "CS", "CS", "CS",
        "CSR", "CSR", "CSR", "CSR", "HGR", "HGR", "HGR", "HGR", "HGR",
        "HGR", "HGR", "HGR", "HGR", "HGR", "HGR", "Hôpital"
    ],
    "Power Source": [
        "Commercial Grid", "Power Source Transition", "Commercial Grid", "Commercial Grid", "Commercial Grid",
        "Autonomous", "Commercial Grid", "Commercial Grid", "Community Microgrid", "Community Microgrid",
        "Community Microgrid", "Community Microgrid", "Power Source Transition", "Commercial Grid",
        "Power Source Transition", "Autonomous", "Commercial Grid", "Commercial Grid", "Commercial Grid",
        "Community Microgrid", "Commercial Grid", "Autonomous", "Autonomous", "Community Microgrid",
        "Commercial Grid"
    ],
    "Power Tech": [
        "Hydro", "Hydro", "Hydro", "Hydro", "PV", "PV", "Hydro", "Hydro", "PV",
        "Hydro", "Hydro", "Hydro", "PV", "Hydro", "Hydro", "PV", "Hydro", "Hydro",
        "Hydro", "Hydro", "Hydro", "Thermal", "Thermal", "Hydro", "Hydro"
    ]
})

# === Full Facility Name → DE_ID (Anonymizer) ===
anonymizer = {
    "HGR Oicha": "HGR8", "HGR Masisi": "HGR7", "HGR Walikale": "HGR11",
    "CS Malepe": "CS2", "CH CUG Butembo": "CH2", "CUG Butembo": "CH2",
    "CSR Kitsombiro": "CSR3", "CSR Kiziba": "CSR4", "HGR Virunga": "HGR10",
    "HGR Beni": "HGR1", "HGR Katwa": "HGR2", "HGR Kitatumba": "HGR4",
    "CH Matanda": "CH4", "CS CCLK": "CS1", "Hôpital Provincial du Nord Kivu": "HP",
    "Hôpital Provincial": "HP", "HGR Kirotshe": "HGR3", "CH Heal Africa": "CH3",
    "Heal Africa": "CH3", "CS Murara": "CS3", "HGR Lubero": "HGR6",
    "CH CBCA Bethesda (Ndosho)": "CH1", "CH Bethesda Ndosho": "CH1",
    "CS Ngangi III": "CS4", "CSR Kipese": "CSR1", "CSR Kirumba": "CSR2",
    "HGR Kyondo": "HGR5", "HGR Rutshuru": "HGR9", "CS Nzulo": "CS5"
}

# === DE_ID → Combined Power Source Mapping ===
power_source_map = {
    "HGR11": "Autonomous - PV",
    "HGR7": "Autonomous - Thermal",
    "CS2": "Autonomous - PV",
    "HGR1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH2": "Transitioning",
    "HP": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR9": "Community Grid - Hydro",
    "HGR6": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH3": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR2": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS1": "Commercial Grid - PV/Thermal Hybrid",
    "HGR4": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR10": "Transitioning",
    "CH4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR2": "Community Grid - Hydro",
    "HGR5": "Community Grid - Hydro",
    "HGR3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR1": "Community Grid - Hydro",
    "CSR4": "Transitioning",
    "CS5": "Community Grid - PV",
    "CS4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR3": "Community Grid - Hydro",
    "HGR8": "Autonomous - Thermal"
}

facility_type_map = {
    "HP": ["Hôpital Provincial du Nord Kivu", "Hôpital Provincial"],
    "HGR": ["HGR Oicha", "HGR Masisi", "HGR Walikale", "HGR Virunga", "HGR Beni", "HGR Katwa", 
            "HGR Kitatumba", "HGR Kirotshe", "HGR Lubero", "HGR Kyondo", "HGR Rutshuru"],
    "CH": ["CH CUG Butembo", "CUG Butembo", "CH Matanda", "CH Heal Africa", "Heal Africa", 
           "CH CBCA Bethesda (Ndosho)", "CH Bethesda Ndosho"],
    "CSR": ["CSR Kitsombiro", "CSR Kiziba", "CSR Kipese", "CSR Kirumba"],
    "CS": ["CS Malepe", "CS CCLK", "CS Murara", "CS Ngangi III", "CS Nzulo"]
}


# # Analysis

# ## Compute PQR metrics

# In[56]:


# === Map Metadata to Each Facility ===
facility_type_lookup = dict(zip(facility_metadata["DE_ID"], facility_metadata["Facility Type"]))
power_tech_lookup = dict(zip(facility_metadata["DE_ID"], facility_metadata["Power Tech"]))
power_source_lookup = power_source_map  # already DE_ID-based


# In[57]:


# Recompute Metrics
fac_mean_saifi = saifi.groupby("Site")["SAIFI"].mean()
fac_median_saidi = saidi[saidi["SAIDI"] != 0].groupby("Site")["SAIDI"].median()
fac_uptime = 100 * ((24 - (fac_mean_saifi * fac_median_saidi.reindex(fac_mean_saifi.index, fill_value=0))) / 24)

fac_voltage = all_data.groupby("Site")["Voltage"].apply(lambda x: 100 * x.between(230 * 0.9, 230 * 1.1).mean())
fac_freq_10 = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * x.between(50 * 0.9, 50 * 1.1).mean())
fac_freq_5 = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * x.between(50 * 0.95, 50 * 1.05).mean())
fac_freq_1 = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * x.between(50 * 0.99, 50 * 1.01).mean())
fac_freq_01 = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * x.between(50 * 0.999, 50 * 1.001).mean())

facility_metrics_df = pd.DataFrame({
    "Site": fac_mean_saifi.index,
    "Mean SAIFI (count/day)": fac_mean_saifi.values,
    "Median SAIDI (hours/day)": fac_median_saidi.reindex(fac_mean_saifi.index, fill_value=0).values,
    "Uptime (%)": fac_uptime.values,
    "% Voltage (±10% of 230V)": fac_voltage.reindex(fac_mean_saifi.index, fill_value=0).values,
    "% Frequency (±10% of 50Hz)": fac_freq_10.reindex(fac_mean_saifi.index, fill_value=0).values,
    "% Frequency (±5% of 50Hz)": fac_freq_5.reindex(fac_mean_saifi.index, fill_value=0).values,
    "% Frequency (±1% of 50Hz)": fac_freq_1.reindex(fac_mean_saifi.index, fill_value=0).values
})


# In[58]:


# Apply anonymizer to facility_metrics_df
facility_metrics_df["DE_ID"] = facility_metrics_df["Site"].map(anonymizer).fillna(facility_metrics_df["Site"])

# Add facility metadata
facility_metrics_df["Facility Type"] = facility_metrics_df["DE_ID"].map(facility_type_lookup).fillna("Unknown")
facility_metrics_df["Power Source"] = facility_metrics_df["DE_ID"].map(power_source_lookup).fillna("Unknown")

# Extract the primary power source and assign it to 'Power Source Short'
facility_metrics_df["Power Source Short"] = facility_metrics_df["Power Source"].apply(lambda x: x.split()[0] if isinstance(x, str) else "Unknown")


# In[59]:


display(facility_metrics_df)


# In[60]:


import pandas as pd

# Assuming facility_metrics_df is already loaded/created earlier:
# facility_metrics_df has columns: "Site", "DE_ID", "Facility Type", "Power Source", "Power Source Short", etc.

# Example: Apply anonymizer to create the DE_ID column if not already done.
facility_metrics_df["DE_ID"] = facility_metrics_df["Site"].map(anonymizer).fillna(facility_metrics_df["Site"])

# Add facility metadata.
facility_metrics_df["Facility Type"] = facility_metrics_df["DE_ID"].map(facility_type_lookup).fillna("Unknown")
facility_metrics_df["Power Source"] = facility_metrics_df["DE_ID"].map(power_source_lookup).fillna("Unknown")
facility_metrics_df["Power Source Short"] = facility_metrics_df["Power Source"].apply(lambda x: x.split()[0] if isinstance(x, str) else "Unknown")

# Define your desired order for the facilities (using DE_ID values).
desired_order = [
    "HPNK", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]

# Create a new column "Display" that will be used for ordering on the y-axis.
facility_metrics_df["Display"] = pd.Categorical(facility_metrics_df["DE_ID"], categories=desired_order, ordered=True)

# Optionally, sort the DataFrame by the new Display column:
facility_metrics_df = facility_metrics_df.sort_values("Display").reset_index(drop=True)

# Now facility_metrics_df includes a "Display" column with your custom order.
print(facility_metrics_df[["Site", "DE_ID", "Display"]])


# ## Calculate summary statistics for Table 1

# ### Electrical PQR metrics, full sample

# In[61]:


# === Overall Aggregates ===
mean_saifi = fac_mean_saifi.mean()
mean_median_saidi = fac_median_saidi.mean()
uptime = fac_uptime.mean()
voltage_pct = 100 * all_data["Voltage"].between(230 * 0.9, 230 * 1.1).mean()
freq_pct_10 = 100 * all_data["Frequency"].between(50 * 0.9, 50 * 1.1).mean()
freq_pct_5 = 100 * all_data["Frequency"].between(50 * 0.95, 50 * 1.05).mean()
freq_pct_1 = 100 * all_data["Frequency"].between(50 * 0.99, 50 * 1.01).mean()
freq_pct_05 = 100 * all_data["Frequency"].between(50 * 0.995, 50 * 1.005).mean()
freq_pct_01 = 100 * all_data["Frequency"].between(50 * 0.999, 50 * 1.001).mean()

print(f"Mean SAIFI (count/day): {mean_saifi:.2f}")
print(f"Mean of facility-level median SAIDI (hours/day, excluding zeros): {mean_median_saidi:.2f}")
print(f"Uptime (%): {uptime:.2f}")
print(f"% Voltage within ±10% of 230V: {voltage_pct:.2f}%")
print(f"% Frequency within ±10% of 50Hz: {freq_pct_10:.2f}%")
print(f"% Frequency within ±5% of 50Hz: {freq_pct_5:.2f}%")
print(f"% Frequency within ±1% of 50Hz: {freq_pct_1:.2f}%")
print(f"% Frequency within ±.5% of 50Hz: {freq_pct_05:.2f}%")
print(f"% Frequency within ±.1% of 50Hz: {freq_pct_01:.2f}%")


# In[62]:


# Calculate overall aggregates
mean_saifi = fac_mean_saifi.mean()
stdv_saifi = fac_mean_saifi.std()
min_saifi = fac_mean_saifi.min()
max_saifi = fac_mean_saifi.max()

mean_median_saidi = fac_median_saidi.mean()
stdv_median_saidi = fac_median_saidi.std()
min_median_saidi = fac_median_saidi.min()
max_median_saidi = fac_median_saidi.max()

uptime = fac_uptime.mean()
stdv_uptime = fac_uptime.std()
min_uptime = fac_uptime.min()
max_uptime = fac_uptime.max()

voltage_pct = 100 * all_data["Voltage"].between(230 * 0.9, 230 * 1.1).mean()
stdv_voltage_pct = 100 * all_data["Voltage"].between(230 * 0.9, 230 * 1.1).std()
min_voltage_pct = 100 * all_data["Voltage"].between(230 * 0.9, 230 * 1.1).min()
max_voltage_pct = 100 * all_data["Voltage"].between(230 * 0.9, 230 * 1.1).max()

freq_pct_10 = 100 * all_data["Frequency"].between(50 * 0.9, 50 * 1.1).mean()
stdv_freq_pct_10 = 100 * all_data["Frequency"].between(50 * 0.9, 50 * 1.1).std()
min_freq_pct_10 = 100 * all_data["Frequency"].between(50 * 0.9, 50 * 1.1).min()
max_freq_pct_10 = 100 * all_data["Frequency"].between(50 * 0.9, 50 * 1.1).max()

freq_pct_5 = 100 * all_data["Frequency"].between(50 * 0.95, 50 * 1.05).mean()
stdv_freq_pct_5 = 100 * all_data["Frequency"].between(50 * 0.95, 50 * 1.05).std()
min_freq_pct_5 = 100 * all_data["Frequency"].between(50 * 0.95, 50 * 1.05).min()
max_freq_pct_5 = 100 * all_data["Frequency"].between(50 * 0.95, 50 * 1.05).max()

freq_pct_1 = 100 * all_data["Frequency"].between(50 * 0.99, 50 * 1.01).mean()
stdv_freq_pct_1 = 100 * all_data["Frequency"].between(50 * 0.99, 50 * 1.01).std()
min_freq_pct_1 = 100 * all_data["Frequency"].between(50 * 0.99, 50 * 1.01).min()
max_freq_pct_1 = 100 * all_data["Frequency"].between(50 * 0.99, 50 * 1.01).max()

freq_pct_05 = 100 * all_data["Frequency"].between(50 * 0.995, 50 * 1.005).mean()
stdv_freq_pct_05 = 100 * all_data["Frequency"].between(50 * 0.995, 50 * 1.005).std()
min_freq_pct_05 = 100 * all_data["Frequency"].between(50 * 0.995, 50 * 1.005).min()
max_freq_pct_05 = 100 * all_data["Frequency"].between(50 * 0.995, 50 * 1.005).max()

freq_pct_01 = 100 * all_data["Frequency"].between(50 * 0.999, 50 * 1.001).mean()
stdv_freq_pct_01 = 100 * all_data["Frequency"].between(50 * 0.999, 50 * 1.001).std()
min_freq_pct_01 = 100 * all_data["Frequency"].between(50 * 0.999, 50 * 1.001).min()
max_freq_pct_01 = 100 * all_data["Frequency"].between(50 * 0.999, 50 * 1.001).max()

# Print the overall aggregates along with std, min, max
print(f"Mean SAIFI (count/day): {mean_saifi:.2f} ({stdv_saifi:.2f}) [{min_saifi:.2f}, {max_saifi:.2f}]")
print(f"Mean of facility-level median SAIDI (hours/day, excluding zeros): {mean_median_saidi:.2f} ({stdv_median_saidi:.2f}) [{min_median_saidi:.2f}, {max_median_saidi:.2f}]")
print(f"Uptime (%): {uptime:.2f} ({stdv_uptime:.2f}) [{min_uptime:.2f}, {max_uptime:.2f}]")
print(f"% Voltage within ±10% of 230V: {voltage_pct:.2f}% ({stdv_voltage_pct:.2f}%) [{min_voltage_pct:.2f}%, {max_voltage_pct:.2f}%]")
print(f"% Frequency within ±10% of 50Hz: {freq_pct_10:.2f}% ({stdv_freq_pct_10:.2f}%) [{min_freq_pct_10:.2f}%, {max_freq_pct_10:.2f}%]")
print(f"% Frequency within ±5% of 50Hz: {freq_pct_5:.2f}% ({stdv_freq_pct_5:.2f}%) [{min_freq_pct_5:.2f}%, {max_freq_pct_5:.2f}%]")
print(f"% Frequency within ±1% of 50Hz: {freq_pct_1:.2f}% ({stdv_freq_pct_1:.2f}%) [{min_freq_pct_1:.2f}%, {max_freq_pct_1:.2f}%]")
print(f"% Frequency within ±.5% of 50Hz: {freq_pct_05:.2f}% ({stdv_freq_pct_05:.2f}%) [{min_freq_pct_05:.2f}%, {max_freq_pct_05:.2f}%]")
print(f"% Frequency within ±.1% of 50Hz: {freq_pct_01:.2f}% ({stdv_freq_pct_01:.2f}%) [{min_freq_pct_01:.2f}%, {max_freq_pct_01:.2f}%]")


# ### Electrical PQR metrics, by facility type

# In[63]:


# === Step 1: Group by 'Facility Type' and calculate the desired aggregates for each facility type ===
facility_type_stats = facility_metrics_df.groupby('Facility Type').agg(
    mean_saifi=('Mean SAIFI (count/day)', 'mean'),
    stdv_saifi=('Mean SAIFI (count/day)', 'std'),
    min_saifi=('Mean SAIFI (count/day)', 'min'),
    max_saifi=('Mean SAIFI (count/day)', 'max'),
    
    # Median outage duration (excluding zero outages)
    median_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].median()),  # Exclude zeros
    stdv_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].std()),  # Exclude zeros
    min_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].min()),  # Exclude zeros
    max_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].max()),  # Exclude zeros
    
    # Uptime stats
    mean_uptime=('Uptime (%)', 'mean'),
    stdv_uptime=('Uptime (%)', 'std'),
    min_uptime=('Uptime (%)', 'min'),
    max_uptime=('Uptime (%)', 'max'),
    
    # Voltage stats
    mean_voltage_pct=('% Voltage (±10% of 230V)', 'mean'),
    stdv_voltage_pct=('% Voltage (±10% of 230V)', 'std'),
    min_voltage_pct=('% Voltage (±10% of 230V)', 'min'),
    max_voltage_pct=('% Voltage (±10% of 230V)', 'max'),
    
    # Frequency stats
    mean_freq_pct_5=('% Frequency (±5% of 50Hz)', 'mean'),
    stdv_freq_pct_5=('% Frequency (±5% of 50Hz)', 'std'),
    min_freq_pct_5=('% Frequency (±5% of 50Hz)', 'min'),
    max_freq_pct_5=('% Frequency (±5% of 50Hz)', 'max')
).reset_index()

# Add 'n' column for the count of facilities by type
facility_type_stats['n'] = facility_metrics_df.groupby('Facility Type').size().values

# === Step 2: Reformatting to match requested output ===
facility_type_stats['Mean daily outage incidence (count/day) (stdv) [min, max]'] =     facility_type_stats.apply(lambda x: f"{x['mean_saifi']:.2f} outages / day, "
                                       f"({x['stdv_saifi']:.2f}) [{x['min_saifi']:.2f}, {x['max_saifi']:.2f}]", axis=1)

facility_type_stats['Median outage duration (hours/day, excluding days with zero outages) (stdv) [min, max]'] =     facility_type_stats.apply(lambda x: f"{x['median_saidi']:.2f} hours / day, "
                                       f"({x['stdv_saidi']:.2f}) [{x['min_saidi']:.2f}, {x['max_saidi']:.2f}]", axis=1)

facility_type_stats['Uptime (%) (stdv) [min, max]'] =     facility_type_stats.apply(lambda x: f"{x['mean_uptime']:.2f}%, "
                                       f"({x['stdv_uptime']:.2f}) [{x['min_uptime']:.2f}%, {x['max_uptime']:.2f}%]", axis=1)

facility_type_stats['% Voltage within ±10% of 230V (stdv) [min, max]'] =     facility_type_stats.apply(lambda x: f"{x['mean_voltage_pct']:.2f}%, "
                                       f"({x['stdv_voltage_pct']:.2f}) [{x['min_voltage_pct']:.2f}%, {x['max_voltage_pct']:.2f}%]", axis=1)

facility_type_stats['% Frequency within ±5% of 50Hz (stdv) [min, max]'] =     facility_type_stats.apply(lambda x: f"{x['mean_freq_pct_5']:.2f}%, "
                                       f"({x['stdv_freq_pct_5']:.2f}) [{x['min_freq_pct_5']:.2f}%, {x['max_freq_pct_5']:.2f}%]", axis=1)

# Select only the newly formatted columns and move 'n' to the leftmost
facility_type_summary = facility_type_stats[['n', 'Facility Type',
                                             'Mean daily outage incidence (count/day) (stdv) [min, max]',
                                             'Median outage duration (hours/day, excluding days with zero outages) (stdv) [min, max]',
                                             'Uptime (%) (stdv) [min, max]',
                                             '% Voltage within ±10% of 230V (stdv) [min, max]',
                                             '% Frequency within ±5% of 50Hz (stdv) [min, max]']]


# In[64]:


display(facility_type_summary)


# ### Electrical PQR metrics, by power source

# In[65]:


# === Step 1: Group by 'Power Source' and calculate the desired aggregates for each Power Source ===
power_source_stats = facility_metrics_df.groupby('Power Source').agg(
    mean_saifi=('Mean SAIFI (count/day)', 'mean'),
    stdv_saifi=('Mean SAIFI (count/day)', 'std'),
    min_saifi=('Mean SAIFI (count/day)', 'min'),
    max_saifi=('Mean SAIFI (count/day)', 'max'),
    
    # Median outage duration (excluding zero outages)
    median_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].median()),  # Exclude zeros
    stdv_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].std()),  # Exclude zeros
    min_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].min()),  # Exclude zeros
    max_saidi=('Median SAIDI (hours/day)', lambda x: x[x > 0].max()),  # Exclude zeros
    
    # Uptime stats
    mean_uptime=('Uptime (%)', 'mean'),
    stdv_uptime=('Uptime (%)', 'std'),
    min_uptime=('Uptime (%)', 'min'),
    max_uptime=('Uptime (%)', 'max'),
    
    # Voltage stats
    mean_voltage_pct=('% Voltage (±10% of 230V)', 'mean'),
    stdv_voltage_pct=('% Voltage (±10% of 230V)', 'std'),
    min_voltage_pct=('% Voltage (±10% of 230V)', 'min'),
    max_voltage_pct=('% Voltage (±10% of 230V)', 'max'),
    
    # Frequency stats
    mean_freq_pct_5=('% Frequency (±5% of 50Hz)', 'mean'),
    stdv_freq_pct_5=('% Frequency (±5% of 50Hz)', 'std'),
    min_freq_pct_5=('% Frequency (±5% of 50Hz)', 'min'),
    max_freq_pct_5=('% Frequency (±5% of 50Hz)', 'max')
).reset_index()

# Add 'n' column for the count of facilities by Power Source
power_source_stats['n'] = facility_metrics_df.groupby('Power Source').size().values

# === Step 2: Reformatting to match the requested output ===
power_source_stats['Mean daily outage incidence (count/day) (stdv) [min, max]'] =     power_source_stats.apply(lambda x: f"{x['mean_saifi']:.2f} outages / day, "
                                       f"({x['stdv_saifi']:.2f}) [{x['min_saifi']:.2f}, {x['max_saifi']:.2f}]", axis=1)

power_source_stats['Median outage duration (hours/day, excluding days with zero outages) (stdv) [min, max]'] =     power_source_stats.apply(lambda x: f"{x['median_saidi']:.2f} hours / day, "
                                       f"({x['stdv_saidi']:.2f}) [{x['min_saidi']:.2f}, {x['max_saidi']:.2f}]", axis=1)

power_source_stats['Uptime (%) (stdv) [min, max]'] =     power_source_stats.apply(lambda x: f"{x['mean_uptime']:.2f}%, "
                                       f"({x['stdv_uptime']:.2f}) [{x['min_uptime']:.2f}%, {x['max_uptime']:.2f}%]", axis=1)

power_source_stats['% Voltage within ±10% of 230V (stdv) [min, max]'] =     power_source_stats.apply(lambda x: f"{x['mean_voltage_pct']:.2f}%, "
                                       f"({x['stdv_voltage_pct']:.2f}) [{x['min_voltage_pct']:.2f}%, {x['max_voltage_pct']:.2f}%]", axis=1)

power_source_stats['% Frequency within ±5% of 50Hz (stdv) [min, max]'] =     power_source_stats.apply(lambda x: f"{x['mean_freq_pct_5']:.2f}%, "
                                       f"({x['stdv_freq_pct_5']:.2f}) [{x['min_freq_pct_5']:.2f}%, {x['max_freq_pct_5']:.2f}%]", axis=1)

# Select only the newly formatted columns and move 'n' to the leftmost
power_source_summary = power_source_stats[['n', 'Power Source',
                                           'Mean daily outage incidence (count/day) (stdv) [min, max]',
                                           'Median outage duration (hours/day, excluding days with zero outages) (stdv) [min, max]',
                                           'Uptime (%) (stdv) [min, max]',
                                           '% Voltage within ±10% of 230V (stdv) [min, max]',
                                           '% Frequency within ±5% of 50Hz (stdv) [min, max]']]


# In[66]:


display(power_source_summary)


# # Annex Calculations

# ## Voltage and Frequency (10%)

# In[67]:


# ================================
# Data Loading and Metadata Setup
# ================================
# Define file paths
IN_PATH = "data/saifi.csv"         # Example: SAIFI data file
ALL_DATA_PATH = "data/vf.csv"       # File with Voltage/Frequency data

# Load data
saifi = pd.read_csv(IN_PATH)
all_data = pd.read_csv(ALL_DATA_PATH)

# Facility metadata (DE_ID mapping)
anonymizer = {
    "HGR Oicha": "HGR8", 
    "HGR Masisi": "HGR7", 
    "HGR Walikale": "HGR11",
    "CS Malepe": "CS2", 
    "CH CUG Butembo": "CH2", 
    "CUG Butembo": "CH2",
    "CSR Kitsombiro": "CSR3", 
    "CSR Kiziba": "CSR4", 
    "HGR Virunga": "HGR10",
    "HGR Beni": "HGR1", 
    "HGR Katwa": "HGR2", 
    "HGR Kitatumba": "HGR4",
    "CH Matanda": "CH4", 
    "CS CCLK": "CS1", 
    "Hôpital Provincial du Nord Kivu": "HP",
    "Hôpital Provincial": "HP", 
    "HGR Kirotshe": "HGR3", 
    "CH Heal Africa": "CH3",
    "Heal Africa": "CH3", 
    "CS Murara": "CS3", 
    "HGR Lubero": "HGR6",
    "CH CBCA Bethesda (Ndosho)": "CH1", 
    "CH Bethesda Ndosho": "CH1",
    "CS Ngangi III": "CS4", 
    "CSR Kipese": "CSR1", 
    "CSR Kirumba": "CSR2",
    "HGR Kyondo": "HGR5", 
    "HGR Rutshuru": "HGR9", 
    "CS Nzulo": "CS5"
}

power_source_map = {
    "HGR11": "Autonomous - PV",
    "HGR7": "Autonomous - Thermal",
    "CS2": "Autonomous - PV",
    "HGR1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH2": "Transitioning",
    "HP": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR9": "Community Grid - Hydro",
    "HGR6": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH3": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR2": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS1": "Commercial Grid - PV/Thermal Hybrid",
    "HGR4": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR10": "Transitioning",
    "CH4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR2": "Community Grid - Hydro",
    "HGR5": "Community Grid - Hydro",
    "HGR3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR1": "Community Grid - Hydro",
    "CSR4": "Transitioning",
    "CS5": "Community Grid - PV",
    "CS4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR3": "Community Grid - Hydro",
    "HGR8": "Autonomous - Thermal"
}

# ================================
# Calculate Facility Metrics
# ================================

# (A) Existing Metrics (example for SAIFI, SAIDI, etc.)
# Here we already have computed metrics in a separate analysis cell.
# For this annex, we focus on Voltage and Frequency thresholds.

# Compute new voltage and frequency metrics from all_data.
# For Voltage: calculate % of values BELOW 90% (i.e., <207 V) and ABOVE 110% (i.e., >253 V).
voltage_below = all_data.groupby("Site")["Voltage"].apply(lambda x: 100 * (x < 230 * 0.9).mean())
voltage_above = all_data.groupby("Site")["Voltage"].apply(lambda x: 100 * (x > 230 * 1.1).mean())

# For Frequency: calculate % of values BELOW 90% (i.e., <45 Hz) and ABOVE 110% (i.e., >55 Hz).
freq_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.9).mean())
freq_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.1).mean())

# (B) Create a DataFrame with the new metrics.
facility_metrics_df = pd.DataFrame({
    "Site": voltage_below.index,
    "% Voltage below 90%": voltage_below.values,
    "% Voltage above 110%": voltage_above.values,
    "% Frequency below 90%": freq_below.values,
    "% Frequency above 110%": freq_above.values
})

# (C) Add a Display column using the anonymizer.
facility_metrics_df["Display"] = facility_metrics_df["Site"].map(anonymizer)
# Relabel "HPNK" as "HP" for display.
facility_metrics_df["Display"] = facility_metrics_df["Display"].replace({"HPNK": "HP"})

# (D) Define the desired order.
desired_order = [
    "HP", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]

# (E) Convert "Display" to a categorical with the desired order and sort accordingly.
facility_metrics_df["Display"] = pd.Categorical(facility_metrics_df["Display"],
                                                  categories=desired_order,
                                                  ordered=True)
facility_metrics_df = facility_metrics_df.sort_values("Display", ascending=False).reset_index(drop=True)

# Now facility_metrics_df is ordered as desired.
print(facility_metrics_df)

# The resulting DataFrame (facility_metrics_df) now contains:
# - Site: the original facility names.
# - % Voltage below 90%, % Voltage above 110%.
# - % Frequency below 90%, % Frequency above 110%.
# - Display: the anonymized DE_ID, ordered as desired (with "HP" at the top).

# You can now use facility_metrics_df for further analysis or export it.


# ## Frequency (5, 1, 0.1%)

# In[68]:



# Define desired order (the order in which facilities should appear)
desired_order = [
    "HP", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]

# Compute the frequency metrics.
# For Frequency, nominal is 50 Hz.
# Calculate % of values below and above specified thresholds.
freq_5_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.95).mean())
freq_5_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.05).mean())
freq_1_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.99).mean())
freq_1_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.01).mean())
freq_0_1_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.999).mean())
freq_0_1_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.001).mean())

# Create a DataFrame with these metrics.
freq_metrics_df = pd.DataFrame({
    "Site": freq_5_below.index,
    "% Frequency (±5% below)": freq_5_below.values,
    "% Frequency (±5% above)": freq_5_above.values,
    "% Frequency (±1% below)": freq_1_below.values,
    "% Frequency (±1% above)": freq_1_above.values,
    "% Frequency (±0.1% below)": freq_0_1_below.values,
    "% Frequency (±0.1% above)": freq_0_1_above.values
})

# Create a Display column using the anonymizer and relabel "HPNK" as "HP".
freq_metrics_df["Display"] = freq_metrics_df["Site"].map(anonymizer)
freq_metrics_df["Display"] = freq_metrics_df["Display"].replace({"HPNK": "HP"})

# Convert the Display column to a categorical type to enforce ordering.
freq_metrics_df["Display"] = pd.Categorical(freq_metrics_df["Display"], categories=desired_order, ordered=True)
freq_metrics_df = freq_metrics_df.sort_values("Display", ascending=False).reset_index(drop=True)

# Display the resulting DataFrame.
print(freq_metrics_df)

# Now freq_metrics_df contains the additional frequency metrics (for ±5%, ±1%, and ±0.1% off 50 Hz)
# in the desired order. You can export this table or use it in further analysis.


# In[69]:


# -------------------------
# Calculate Voltage Metrics
# -------------------------
# For Voltage: nominal = 230 V. 
volt_below = all_data.groupby("Site")["Voltage"].apply(lambda x: 100 * (x < 230 * 0.9).mean())
volt_above = all_data.groupby("Site")["Voltage"].apply(lambda x: 100 * (x > 230 * 1.1).mean())

# For Frequency: nominal = 50 Hz.
freq_10_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.9).mean())
freq_10_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.1).mean())
freq_5_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.95).mean())
freq_5_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.05).mean())
freq_1_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.99).mean())
freq_1_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.01).mean())
freq_0_1_below = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x < 50 * 0.999).mean())
freq_0_1_above = all_data.groupby("Site")["Frequency"].apply(lambda x: 100 * (x > 50 * 1.001).mean())

# -------------------------
# Build Metrics DataFrame
# -------------------------
metrics_df = pd.DataFrame({
    "Site": all_data.groupby("Site").size().index
})
metrics_df["DE_ID"] = metrics_df["Site"].map(anonymizer)
metrics_df["Display"] = metrics_df["DE_ID"].replace({"HPNK": "HP"})

metrics_df["% Voltage (<90%)"] = volt_below.reindex(metrics_df["Site"]).values
metrics_df["% Voltage (>110%)"] = volt_above.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (<90%)"] = freq_10_below.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (>110%)"] = freq_10_above.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (<95%)"] = freq_5_below.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (>105%)"] = freq_5_above.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (<99%)"] = freq_1_below.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (>101%)"] = freq_1_above.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (<99.9%)"] = freq_0_1_below.reindex(metrics_df["Site"]).values
metrics_df["% Frequency (>100.1%)"] = freq_0_1_above.reindex(metrics_df["Site"]).values

# -------------------------
# Reorder Metrics DataFrame
# -------------------------
# Define the desired order (Display) – with HP first, ending in CS5.
desired_order = [
    "HP", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]

# Convert "Display" to a categorical with the desired order and sort in ascending order.
metrics_df["Display"] = pd.Categorical(metrics_df["Display"], categories=desired_order, ordered=True)
metrics_df = metrics_df.sort_values("Display", ascending=True).reset_index(drop=True)

# Reorder columns: Facility (Display), DE_ID, then the metrics columns.
metrics_df = metrics_df[["Display", "DE_ID", "% Voltage (<90%)", "% Voltage (>110%)",
                           "% Frequency (<90%)", "% Frequency (>110%)",
                           "% Frequency (<95%)", "% Frequency (>105%)",
                           "% Frequency (<99%)", "% Frequency (>101%)",
                           "% Frequency (<99.9%)", "% Frequency (>100.1%)"]]

# Output the table as CSV text that you can copy and paste into Excel.
csv_text = metrics_df.to_csv(index=False)
print(csv_text)


# # Plot Figures

# ## Figure 3 - Outage incidence by facility (ordered by mean)

# In[70]:


import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Function to calculate descriptive statistics
def calculate_facility_stats(data, col):
    data = data.dropna(subset=[col])
    stats = data.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={"Site": "Original", "25%": "Q1", "50%": "Median", "75%": "Q3", "100%": "Q4"})
    stats = stats[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    stats["Facility"] = stats["Original"].map(anonymizer)
    return stats.sort_values("Mean", ascending=False).reset_index(drop=True)

# Function to create an improved boxplot with black outliers
def plot_boxplot(data, col, stats, title):
    plt.figure(figsize=(12, 10), dpi=300)
    
    # Power source colors
    power_colors = {
        "Autonomous - PV": "#0000FF",
        "Autonomous - Thermal": "#0066CC",
        "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
        "Commercial Grid - PV/Thermal Hybrid": "#800080",
        "Community Grid - Hydro": "#AA0055",
        "Community Grid - PV": "#D5002B",
        "Transitioning": "#FF0000"
    }
    
    median_color = "black"  # Force medians black

    facilities = stats["Original"]
    facility_labels = stats["Facility"]
    data_groups = [data[data["Site"] == site][col] for site in facilities]
    
    positions = [i * 1.3 for i in range(len(facilities))]

    bp = plt.boxplot(
        data_groups,
        vert=False,
        positions=positions,
        widths=1,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#780000", "markeredgecolor": "black", "markersize": 7},
        flierprops={"marker": "o", "markerfacecolor": "black", "markeredgecolor": "black", "markersize": 5},  # Black outliers
        boxprops={"facecolor": "#2C6E49", "edgecolor": "black"},
        medianprops={"color": median_color, "linewidth": 2},
        whiskerprops={"color": "black", "linewidth": 1.2},
        capprops={"color": "black", "linewidth": 1.2}
    )
    
    # Update box colors by power source
    for patch, ps in zip(bp['boxes'], stats["Power Source"]):
        patch.set_facecolor(power_colors.get(ps, "#2C6E49"))
    
    # Update mean markers
    for mean_marker, ps in zip(bp['means'], stats["Power Source"]):
        color = power_colors.get(ps, "#780000")
        mean_marker.set_markerfacecolor(color)
        mean_marker.set_markeredgecolor("black")
        mean_marker.set_markeredgewidth(3)
    
    plt.xlabel("Outage Incidence per Facility (Count/Day)", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333", pad=8)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")
    
    plt.xscale("symlog", linthresh=1)
    plt.xticks([0, 1, 10], ["0", "1", "10"])
    plt.yticks(positions, facility_labels, fontsize=12)
    
    # Legend
    legend_handles = [mpatches.Patch(color=color, label=key) for key, color in power_colors.items()]
    plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=12)
    plt.subplots_adjust(bottom=0.25)
    
    # Annotate top 3 outliers (x > 20)
    outlier_points = []
    for flier in bp['fliers']:
        xdata = flier.get_xdata()
        ydata = flier.get_ydata()
        for x, y in zip(xdata, ydata):
            if x > 20:
                outlier_points.append((x, y))
    for x, y in sorted(outlier_points, key=lambda pt: pt[0], reverse=True)[:3]:
        plt.annotate(f"{x:.1f}", xy=(x, y), xytext=(x * 1.05, y + 0.15),
                     textcoords="data", fontsize=10, color="black",
                     arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.show()

# --- Run ---
stats_saifi = calculate_facility_stats(saifi, "SAIFI")
stats_saifi["Power Source"] = stats_saifi["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))

print("Descriptive Statistics for Outage Incidence:\n", stats_saifi.to_string(index=False))

plot_boxplot(saifi, "SAIFI", stats_saifi,
             title="Distribution of outage incidence by facility (ordered by mean)")


# ## Figure 4 - Outage duration by facility type (ordered by mean)

# In[71]:


import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Function to calculate descriptive statistics for SAIDI,
# excluding zero values (except for HGR Walikale), and adding a Power Source column.
def calculate_facility_stats(data, col):
    data = data.dropna(subset=[col])
    data = data[~((data[col] == 0) & (data["Site"] != "HGR Walikale"))]
    
    stats = data.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={"Site": "Original", "25%": "Q1", "50%": "Median", 
                                  "75%": "Q3", "100%": "Q4"})
    stats = stats[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    
    stats["Facility"] = stats["Original"].map(anonymizer)
    stats["Power Source"] = stats["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
    return stats.sort_values("Mean", ascending=False).reset_index(drop=True)

# Function to create a refined boxplot for SAIDI with black outliers and custom spacing
def plot_boxplot(data, col, stats, title):
    plt.figure(figsize=(12, 10), dpi=300)
    
    power_colors = {
        "Autonomous - PV": "#0000FF",
        "Autonomous - Thermal": "#0066CC",
        "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
        "Commercial Grid - PV/Thermal Hybrid": "#800080",
        "Community Grid - Hydro": "#AA0055",
        "Community Grid - PV": "#D5002B",
        "Transitioning": "#FF0000"
    }

    median_color = "black"  # Force medians black

    grouped_data = []
    for site in stats["Original"]:
        if site == "HGR Walikale":
            subset = data[(data["Site"] == site) & data[col].notna()]
        else:
            subset = data[(data["Site"] == site) & data[col].notna() & (data[col] != 0)]
        grouped_data.append(subset[col])
    
    positions = np.arange(len(stats["Original"])) * 1.5

    bp = plt.boxplot(
        grouped_data,
        vert=False,
        positions=positions,
        widths=1,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#1D7874", 
                   "markeredgecolor": "black", "markersize": 7},
        flierprops={"marker": "o", "markerfacecolor": "black", 
                    "markeredgecolor": "black", "markersize": 5},  # Black outliers
        boxprops={"facecolor": "#A94438", "edgecolor": "black"},
        medianprops={"color": median_color, "linewidth": 2},
        whiskerprops={"color": "black", "linewidth": 1.2},
        capprops={"color": "black", "linewidth": 1.2}
    )
    
    # Color boxes by power source
    for patch, ps in zip(bp['boxes'], stats["Power Source"]):
        patch.set_facecolor(power_colors.get(ps, "#A94438"))
    
    # Color mean markers
    for mean_marker, ps in zip(bp['means'], stats["Power Source"]):
        color = power_colors.get(ps, "#1D7874")
        mean_marker.set_markerfacecolor(color)
        mean_marker.set_markeredgecolor("black")
        mean_marker.set_markeredgewidth(3)
    
    plt.xlabel("Outage Duration (Hours/Day)", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333", pad=8)
    plt.xscale("symlog", linthresh=1)
    plt.xticks([0, 1, 10], ["0", "1", "10"])
    
    labels = stats["Display"] if "Display" in stats.columns else stats["Facility"]
    plt.yticks(positions, labels, fontsize=12)
    
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")

    legend_handles = [mpatches.Patch(color=val, label=key) for key, val in power_colors.items()]
    plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), 
               ncol=4, fontsize=12)
    plt.subplots_adjust(bottom=0.25)
    
    # Annotate top 3 outliers (x > 20)
    outlier_points = []
    for flier in bp['fliers']:
        xdata, ydata = flier.get_xdata(), flier.get_ydata()
        for x, y in zip(xdata, ydata):
            if x > 20:
                outlier_points.append((x, y))
    for x, y in sorted(outlier_points, key=lambda pt: pt[0], reverse=True)[:3]:
        plt.annotate(f"{x:.1f}", xy=(x, y), xytext=(x*1.05, y+0.15),
                     textcoords="data", fontsize=10, color="black",
                     arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.show()

# --- Run ---
stats_saidi = calculate_facility_stats(saidi, "SAIDI")
stats_saidi["Display"] = stats_saidi["Facility"].replace({"HPNK": "HP"})

print("Descriptive Statistics for Outage Duration (Excluding Zero Days for All but HGR Walikale):\n",
      stats_saidi.to_string(index=False))

plot_boxplot(saidi, "SAIDI", stats_saidi, 
             title="Distribution of outage duration by facility (ordered by mean)")
    


# ## Figure 5 - Voltage by facility (ordered by mean)

# In[72]:


# Function to calculate descriptive statistics for Voltage and add Power Source info.
def calculate_facility_stats(data, col):
    data = data.dropna(subset=[col])
    stats = data.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={"Site": "Original", "25%": "Q1", "50%": "Median", "75%": "Q3", "100%": "Q4"})
    stats = stats[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    stats["Facility"] = stats["Original"].map(anonymizer)
    stats["Power Source"] = stats["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
    return stats.sort_values("Mean", ascending=False).reset_index(drop=True)

# Function to create a refined violin plot for Voltage, colored by Power Source.
def plot_violin(data, col, stats, title, xlabel):
    data = data.dropna(subset=[col])
    plt.figure(figsize=(12, 16), dpi=300)
    
    # Define power source colors (blue-to-red gradient)
    power_colors = {
        "Autonomous - PV": "#0000FF", 
        "Autonomous - Thermal": "#0066CC",
        "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
        "Commercial Grid - PV/Thermal Hybrid": "#800080",
        "Community Grid - Hydro": "#AA0055",
        "Community Grid - PV": "#D5002B",
        "Transitioning": "#FF0000"
    }
    
    # Shade ±10% of 230V
    plt.axvspan(230 * 0.9, 230 * 1.1, facecolor="lightgray", alpha=0.5, zorder=-2)
    plt.axvline(230, color="black", linestyle="--", linewidth=2, zorder=-1)
    plt.axvline(230 * 0.9, color="black", linestyle="--", linewidth=0.5, zorder=-1)
    plt.axvline(230 * 1.1, color="black", linestyle="--", linewidth=0.5, zorder=-1)
    
    # Prepare data
    data_list = [data[data["Site"] == site][col].dropna() for site in stats["Original"]]
    
    # Create violin plot with extrema
    parts = plt.violinplot(data_list, vert=False, showmeans=False, showmedians=True, showextrema=True)
    
    # Color violins
    for i, body in enumerate(parts["bodies"]):
        ps = stats["Power Source"].iloc[i]
        body.set_facecolor(power_colors.get(ps, "#6A5ACD"))
        body.set_edgecolor("black")
        body.set_alpha(0.8)
        body.set_linewidth(1)
        body.set_zorder(10)
    
    # Median line
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(2)
    
    # Whiskers (bars, min, max) forced to black
    if "cbars" in parts:
        parts["cbars"].set_color("black")
        parts["cbars"].set_linewidth(1.2)
    if "cmins" in parts:
        parts["cmins"].set_color("black")
        parts["cmins"].set_linewidth(1.2)
    if "cmaxes" in parts:
        parts["cmaxes"].set_color("black")
        parts["cmaxes"].set_linewidth(1.2)
    
    # Mean markers
    for idx, dvals in enumerate(data_list):
        if len(dvals) > 0:
            mean_val = np.mean(dvals)
            ps = stats["Power Source"].iloc[idx]
            color = power_colors.get(ps, "#9B2226")
            plt.plot(mean_val, idx + 1, marker="D", color=color, markersize=7,
                     markeredgecolor="black", markeredgewidth=2)
    
    # Labels
    plt.yticks(range(1, len(stats["Facility"]) + 1), stats["Facility"], fontsize=12, fontfamily="sans-serif")
    plt.xlabel(xlabel, fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333")
    
    # Legend
    legend_handles = [mpatches.Patch(color=val, label=key) for key, val in power_colors.items()]
    plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, fontsize=12)
    
    plt.tight_layout()
    plt.show()

# --- Run the functions ---
stats_voltage = calculate_facility_stats(all_data, "Voltage")
print("Descriptive Statistics for Voltage:\n", stats_voltage.to_string(index=False))
plot_violin(all_data, "Voltage", stats_voltage,
            title="Distribution of voltage by facility (ordered by mean)",
            xlabel="Voltage (Volts)")


# In[ ]:


#Figure 6
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.scale import ScaleBase
from matplotlib.transforms import Transform

# -------------------------------
# Custom Frequency Scale
# -------------------------------
class FrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True

    def transform_non_affine(self, x):
        x = np.array(x)
        # Piecewise transform:
        # For x ≤ 45: f(x) = x/45.
        # For 45 < x ≤ 55: f(x) = 1 + 3*(x - 45)/10.
        # For x > 55: f(x) = 4 + (x - 55)/45.
        return np.piecewise(x,
                            [x <= 45, (x > 45) & (x <= 55), x > 55],
                            [lambda x: x/45,
                             lambda x: 1 + 3*(x - 45)/10,
                             lambda x: 4 + (x - 55)/45])
    def inverted(self):
        return InvertedFrequencyTransform()

class InvertedFrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True

    def transform_non_affine(self, y):
        y = np.array(y)
        # Invert the piecewise transform:
        # For y ≤ 1: x = 45*y.
        # For 1 < y ≤ 4: x = 45 + 10*(y-1)/3.
        # For y > 4: x = 55 + 45*(y-4).
        return np.piecewise(y,
                            [y <= 1, (y > 1) & (y <= 4), y > 4],
                            [lambda y: 45*y,
                             lambda y: 45 + 10*(y-1)/3,
                             lambda y: 55 + 45*(y-4)])
    def inverted(self):
        return FrequencyTransform()

class FrequencyScale(ScaleBase):
    name = "frequency"
    def __init__(self, axis, **kwargs):
        ScaleBase.__init__(self, axis)
    def get_transform(self):
        return FrequencyTransform()
    def set_default_locators_and_formatters(self, axis):
        pass
    def limit_range_for_scale(self, vmin, vmax, minpos):
        return vmin, vmax

import matplotlib.scale as mscale
mscale.register_scale(FrequencyScale)
# -------------------------------
# End Custom Scale
# -------------------------------

# Load data
all_data = pd.read_csv("data/vf.csv")

# Updated anonymizer mapping
anonymizer = {
    "HGR Oicha": "HGR8", "HGR Masisi": "HGR7", "HGR Walikale": "HGR11",
    "CS Malepe": "CS2", "CH CUG Butembo": "CH2", "CUG Butembo": "CH2",
    "CSR Kitsombiro": "CSR3", "CSR Kiziba": "CSR4", "HGR Virunga": "HGR10",
    "HGR Beni": "HGR1", "HGR Katwa": "HGR2", "HGR Kitatumba": "HGR4",
    "CH Matanda": "CH4", "CS CCLK": "CS1", "Hôpital Provincial du Nord Kivu": "HPNK",
    "Hôpital Provincial": "HPNK", "HGR Kirotshe": "HGR3", "CH Heal Africa": "CH3",
    "Heal Africa": "CH3", "CS Murara": "CS3", "HGR Lubero": "HGR6",
    "CH CBCA Bethesda (Ndosho)": "CH1", "CH Bethesda Ndosho": "CH1",
    "CS Ngangi III": "CS4", "CSR Kipese": "CSR1", "CSR Kirumba": "CSR2",
    "HGR Kyondo": "HGR5", "HGR Rutshuru": "HGR9", "CS Nzulo": "CS5"
}

# Combined Power Source Mapping
power_source_map = {
    "HGR11": "Autonomous - PV",
    "HGR7": "Autonomous - Thermal",
    "CS2": "Autonomous - PV",
    "HGR1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH2": "Transitioning",
    "HPNK": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR9": "Community Grid - Hydro",
    "HGR6": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH3": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR2": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS1": "Commercial Grid - PV/Thermal Hybrid",
    "HGR4": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR10": "Transitioning",
    "CH4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR2": "Community Grid - Hydro",
    "HGR5": "Community Grid - Hydro",
    "HGR3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR1": "Community Grid - Hydro",
    "CSR4": "Transitioning",
    "CS5": "Community Grid - PV",
    "CS4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR3": "Community Grid - Hydro",
    "HGR8": "Autonomous - Thermal"
}

# Function to calculate descriptive statistics for Frequency and add Power Source info.
def calculate_facility_stats(data, col):
    data = data.dropna(subset=[col])
    stats = data.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={"Site": "Original", "25%": "Q1", "50%": "Median", "75%": "Q3", "100%": "Q4"})
    stats = stats[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    stats["Facility"] = stats["Original"].map(anonymizer)
    stats["Power Source"] = stats["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
    return stats.sort_values("Mean", ascending=False).reset_index(drop=True)

# Function to create violin plot with custom scale, black whiskers, and colored violins
def plot_frequency_violin(data, col, stats, title, xlabel):
    data = data.dropna(subset=[col])
    plt.figure(figsize=(12, 16), dpi=300)
    
    # Define power source colors (blue-to-red gradient)
    power_colors = {
        "Autonomous - PV": "#0000FF", 
        "Autonomous - Thermal": "#0066CC",
        "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
        "Commercial Grid - PV/Thermal Hybrid": "#800080",
        "Community Grid - Hydro": "#AA0055",
        "Community Grid - PV": "#D5002B",
        "Transitioning": "#FF0000"
    }
    
    nominal_frequency = 50
    # Shade ±10% region
    plt.axvspan(nominal_frequency * 0.90, nominal_frequency * 1.10,
                facecolor="lightgray", alpha=0.5, zorder=-5)
    # Thick dashed line at 50 Hz
    plt.axvline(nominal_frequency, color="black", linestyle="--", linewidth=2, zorder=-4)
    # Thin dashed lines at ±1% and ±5%
    for factor in [0.95, 0.99, 1.01, 1.05]:
        plt.axvline(nominal_frequency * factor, color="black", linestyle="--", linewidth=0.5, zorder=-4)
    
    # Apply custom frequency scale
    plt.xscale("frequency")
    
    # Custom ticks
    ticks = [10, 30, 40, 45, 50, 55, 70, 100]
    plt.xticks(ticks, [str(int(t)) for t in ticks], fontsize=12, fontfamily="sans-serif", color="#333333")
    
    # Prepare data list in order of stats["Original"]
    data_list = [data[data["Site"] == site][col].dropna() for site in stats["Original"]]
    
    # Create violins with extrema shown
    parts = plt.violinplot(data_list, vert=False, showmeans=False, showmedians=True, showextrema=True)
    
    # Raise violins to front
    for body in parts["bodies"]:
        body.set_zorder(10)
    
    # Force whiskers/bars black (medians left as-is per your request)
    if "cbars" in parts:
        parts["cbars"].set_color("black")
        parts["cbars"].set_linewidth(1.2)
    if "cmins" in parts:
        parts["cmins"].set_color("black")
        parts["cmins"].set_linewidth(1.2)
    if "cmaxes" in parts:
        parts["cmaxes"].set_color("black")
        parts["cmaxes"].set_linewidth(1.2)
    
    # Color violins by power source
    for i, body in enumerate(parts["bodies"]):
        ps = stats["Power Source"].iloc[i]
        body.set_facecolor(power_colors.get(ps, "#6A5ACD"))
        body.set_edgecolor("black")
        body.set_alpha(0.8)
        body.set_linewidth(1)
    
    # Add mean markers
    for idx, dvals in enumerate(data_list):
        if len(dvals) > 0:
            mean_val = np.mean(dvals)
            ps = stats["Power Source"].iloc[idx]
            color = power_colors.get(ps, "#9B2226")
            plt.plot(mean_val, idx + 1, marker="D", color=color, markersize=7,
                     markeredgecolor="black", markeredgewidth=2, zorder=10)
    
    # Y-axis labels
    plt.yticks(range(1, len(stats["Facility"]) + 1), stats["Facility"],
               fontsize=12, fontfamily="sans-serif")
    
    # Labels & title
    plt.xlabel(xlabel, fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333")
    
    # Legend
    legend_handles = [mpatches.Patch(color=val, label=key) for key, val in power_colors.items()]
    plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.05),
               ncol=4, fontsize=12)
    
    plt.tight_layout()
    plt.show()

# --- Run the functions ---
stats_frequency = calculate_facility_stats(all_data, "Frequency")
print("Descriptive Statistics for Frequency:\n", stats_frequency.to_string(index=False))
plot_frequency_violin(all_data, "Frequency", stats_frequency,
                      "Frequency by facility (ordered by facility type)",
                      "Frequency (Hertz)")


# ## Figure 7 - PQR by facility type

# In[86]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.scale as mscale
from matplotlib.scale import ScaleBase
from matplotlib.transforms import Transform

# 1. Define facility type mapping
facility_type_map = {
    "HPNK": ["Hôpital Provincial du Nord Kivu", "Hôpital Provincial"],
    "HGR": ["HGR Oicha", "HGR Masisi", "HGR Walikale", "HGR Virunga", "HGR Beni", "HGR Katwa",
            "HGR Kitatumba", "HGR Kirotshe", "HGR Lubero", "HGR Kyondo", "HGR Rutshuru"],
    "CH":  ["CH CUG Butembo", "CUG Butembo", "CH Matanda", "CH Heal Africa", "Heal Africa",
            "CH CBCA Bethesda (Ndosho)", "CH Bethesda Ndosho"],
    "CSR": ["CSR Kitsombiro", "CSR Kiziba", "CSR Kipese", "CSR Kirumba"],
    "CS":  ["CS Malepe", "CS CCLK", "CS Murara", "CS Ngangi III", "CS Nzulo"]
}
# Reverse map: Site → Facility Type code
facility_type_reverse_map = {
    site: code
    for code, sites in facility_type_map.items()
    for site in sites
}

# 2. Assign Facility Type to your dataframes
saifi["Facility Type"]   = saifi["Site"].map(facility_type_reverse_map)
saidi["Facility Type"]   = saidi["Site"].map(facility_type_reverse_map)
all_data["Facility Type"] = all_data["Site"].map(facility_type_reverse_map)

# 3. Prepare grouped datasets
saifi_grouped     = saifi.dropna(subset=["Facility Type"])
saidi_grouped     = saidi.dropna(subset=["Facility Type"])
frequency_grouped = all_data.dropna(subset=["Frequency"])
# Exclude zero SAIDI except for HGR Walikale
saidi_grouped = saidi_grouped[~((saidi_grouped["SAIDI"] == 0) & (saidi_grouped["Site"] != "HGR Walikale"))]

# 4. Common styling
facility_types = ["HPNK", "HGR", "CH", "CSR", "CS"]
type_label_map = {"HPNK": "HP", "HGR": "HGR", "CH": "CH", "CSR": "CSR", "CS": "CS"}
type_colors    = {"HP": "#1f77b4", "HGR": "#2ca02c", "CH": "#ff7f0e", "CSR": "#d62728", "CS": "#9467bd"}

# 5. Custom Frequency Scale
class FrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True
    def transform_non_affine(self, x):
        x = np.array(x)
        return np.piecewise(
            x,
            [x <= 45, (x > 45) & (x <= 55), x > 55],
            [lambda x: x/45,
             lambda x: 1 + 3*(x - 45)/10,
             lambda x: 4 + (x - 55)/45]
        )
    def inverted(self):
        return InvertedFrequencyTransform()

class InvertedFrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True
    def transform_non_affine(self, y):
        y = np.array(y)
        return np.piecewise(
            y,
            [y <= 1, (y > 1) & (y <= 4), y > 4],
            [lambda y: 45*y,
             lambda y: 45 + 10*(y-1)/3,
             lambda y: 55 + 45*(y-4)]
        )
    def inverted(self):
        return FrequencyTransform()

class FrequencyScale(ScaleBase):
    name = "frequency"
    def __init__(self, axis, **kwargs):
        super().__init__(axis)
    def get_transform(self):
        return FrequencyTransform()
    def set_default_locators_and_formatters(self, axis):
        pass
    def limit_range_for_scale(self, vmin, vmax, minpos):
        return vmin, vmax

mscale.register_scale(FrequencyScale)

# 6. Plot functions

def plot_incidence(ax, data, col="SAIFI"):
    groups    = [data[data["Facility Type"]==ft][col].dropna() for ft in facility_types]
    positions = [i*1.3 for i in range(len(facility_types))]
    bp        = ax.boxplot(
        groups, vert=False, positions=positions, widths=1,
        patch_artist=True, showmeans=True,
        meanprops={"marker":"D","markerfacecolor":"black","markeredgecolor":"black","markersize":6},
        flierprops={"marker":"o","markerfacecolor":"black","markeredgecolor":"black","markersize":5},  # ⬅️ black dots
        boxprops={"facecolor":"#CCCCCC","edgecolor":"black"},
        medianprops={"color":"#264653","linewidth":2},
        whiskerprops={"color":"black","linewidth":1.2},
        capprops={"color":"black","linewidth":1.2}
    )
    ax.margins(x=0.025)
    for patch, ft in zip(bp['boxes'], facility_types):
        patch.set_facecolor(type_colors[type_label_map[ft]])

    ax.set_yticks(positions)
    ax.set_yticklabels([type_label_map[ft] for ft in facility_types], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Outage Incidence (Count/Day)", fontsize=12)
    ax.set_ylabel("Facility Type", fontsize=12)
    ax.set_title("Outage Incidence by facility type", fontsize=14, pad=8)
    ax.grid(linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0,1,10])
    ax.set_xticklabels(["0","1","10"])

    out = []
    for fl in bp['fliers']:
        for x, y in zip(fl.get_xdata(), fl.get_ydata()):
            if x > 20:
                out.append((x, y))
    for x, y in sorted(out, key=lambda t: t[0], reverse=True)[:3]:
        ax.annotate(f"{x:.1f}", xy=(x, y), xytext=(x*1.05, y+0.15),
                    textcoords="data", fontsize=10,
                    arrowprops=dict(arrowstyle="->", lw=0.8))


def plot_duration(ax, data, col="SAIDI"):
    groups    = [data[data["Facility Type"]==ft][col].dropna() for ft in facility_types]
    positions = [i*1.3 for i in range(len(facility_types))]
    bp        = ax.boxplot(
        groups, vert=False, positions=positions, widths=1,
        patch_artist=True, showmeans=True,
        meanprops={"marker":"D","markerfacecolor":"black","markeredgecolor":"black","markersize":6},
        flierprops={"marker":"o","markerfacecolor":"black","markeredgecolor":"black","markersize":5},  # ⬅️ black dots
        boxprops={"facecolor":"#CCCCCC","edgecolor":"black"},
        medianprops={"color":"#D17C4A","linewidth":2},
        whiskerprops={"color":"black","linewidth":1.2},
        capprops={"color":"black","linewidth":1.2}
    )
    ax.margins(x=0.025)
    for patch, ft in zip(bp['boxes'], facility_types):
        patch.set_facecolor(type_colors[type_label_map[ft]])

    ax.set_yticks(positions)
    ax.set_yticklabels([type_label_map[ft] for ft in facility_types], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Outage Duration (Hours/Day)", fontsize=12)
    ax.set_ylabel("Facility type", fontsize=12)
    ax.set_title("Outage duration by facility type", fontsize=14, pad=8)
    ax.grid(linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0,1,10])
    ax.set_xticklabels(["0","1","10"])

    out = []
    for fl in bp['fliers']:
        for x, y in zip(fl.get_xdata(), fl.get_ydata()):
            if x > 20:
                out.append((x, y))
    for x, y in sorted(out, key=lambda t: t[0], reverse=True)[:3]:
        ax.annotate(f"{x:.1f}", xy=(x, y), xytext=(x*1.05, y+0.15),
                    textcoords="data", fontsize=10,
                    arrowprops=dict(arrowstyle="->", lw=0.8))


def plot_voltage(ax, data, col="Voltage"):
    groups    = [data[data["Facility Type"]==ft][col].dropna() for ft in facility_types]
    positions = np.arange(1, len(facility_types)+1)
    nominal   = 230
    ax.axvspan(nominal*0.90, nominal*1.10, facecolor="lightgray", alpha=0.5, zorder=-5)
    ax.axvline(nominal, color="black", linestyle="--", linewidth=2, zorder=-4)
    parts = ax.violinplot(groups, vert=False, positions=positions, showmeans=False, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        lbl = type_label_map[facility_types[i]]
        body.set_facecolor(type_colors[lbl])
        body.set_edgecolor("black")
        body.set_alpha(0.8)
        body.set_linewidth(1)
        body.set_zorder(10)
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(2)
        parts["cmedians"].set_zorder(10)
    for i, grp in enumerate(groups):
        if len(grp):
            m = np.mean(grp)
            lbl = type_label_map[facility_types[i]]
            ax.plot(m, positions[i], marker="D", color=type_colors[lbl],
                    markersize=7, markeredgecolor="black", markeredgewidth=2, zorder=10)
    ax.set_yticks(positions)
    ax.set_yticklabels([type_label_map[ft] for ft in facility_types], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Voltage (Volts)", fontsize=12)
    ax.set_ylabel("Facility Type", fontsize=12)
    ax.set_title("Voltage by facility type", fontsize=14, pad=8)


def plot_frequency(ax, data, col="Frequency"):
    groups    = [data[data["Facility Type"]==ft][col].dropna() for ft in facility_types]
    positions = np.arange(1, len(facility_types)+1)
    nominal   = 50
    ax.axvspan(nominal*0.90, nominal*1.10, facecolor="lightgray", alpha=0.5, zorder=-5)
    ax.axvline(nominal, color="black", linestyle="--", linewidth=2, zorder=-4)
    for f in [0.95, 0.99, 1.01, 1.05]:
        ax.axvline(nominal*f, color="black", linestyle="--", linewidth=0.5, zorder=-4)
    ax.set_xscale("frequency")
    ticks = [10,30,40,45,50,55,70,100]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(t)) for t in ticks], fontsize=12)
    parts = ax.violinplot(groups, vert=False, positions=positions, showmeans=False, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        lbl = type_label_map[facility_types[i]]
        body.set_facecolor(type_colors[lbl])
        body.set_edgecolor("black")
        body.set_alpha(0.8)
        body.set_linewidth(1)
        body.set_zorder(10)
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(2)
        parts["cmedians"].set_zorder(10)
    for i, grp in enumerate(groups):
        if len(grp):
            m = np.mean(grp)
            lbl = type_label_map[facility_types[i]]
            ax.plot(m, positions[i], marker="D", color=type_colors[lbl],
                    markersize=7, markeredgecolor="black", markeredgewidth=2, zorder=10)
    ax.set_yticks(positions)
    ax.set_yticklabels([type_label_map[ft] for ft in facility_types], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Frequency (Hertz)", fontsize=12)
    ax.set_ylabel("Facility Type", fontsize=12)
    ax.set_title("Frequency by facility type", fontsize=14, pad=8)


# 7. Build 2×2 subplot and render
fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
plot_incidence(axes[0,0], saifi_grouped)
plot_duration(axes[0,1], saidi_grouped)
plot_voltage(axes[1,0], all_data)
plot_frequency(axes[1,1], frequency_grouped)

# 8. Shared legend
handles = [mpatches.Patch(color=type_colors[l], label=l) for l in type_colors]
fig.legend(handles=handles, loc="lower center", ncol=len(handles),
           bbox_to_anchor=(0.5, -0.02), fontsize=11)

plt.tight_layout(rect=[0,0.05,1,1])
plt.show()


# ## Figure 8 - PQR by power source

# In[87]:


import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.scale as mscale
from matplotlib.scale import ScaleBase
from matplotlib.transforms import Transform

# 0. Timing decorator
def timeit(fn):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        print(f"{fn.__name__} took {elapsed:.2f}s")
        return result
    return wrapper

# 1. Assign Power Source consistently
for df, col in [(saifi, "SAIFI"), (saidi, "SAIDI"), (all_data, "Voltage")]:
    df["Facility"] = df["Site"].map(anonymizer)
    df["Power Source"] = df["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))

# Filter out missing values
saifi_filtered = saifi.dropna(subset=["SAIFI"])
saidi_filtered = saidi.dropna(subset=["SAIDI"])

# 2. Power sources and colors
power_sources = [
    "Autonomous - PV",
    "Autonomous - Thermal",
    "Commercial Grid - Hydro/Thermal Hybrid",
    "Commercial Grid - PV/Thermal Hybrid",
    "Community Grid - Hydro",
    "Community Grid - PV",
    "Transitioning"
]
multi_labels = [ps.replace(" - ", "\n- ") for ps in power_sources]
power_colors = {
    "Autonomous - PV": "#0000FF",
    "Autonomous - Thermal": "#2B00D5",
    "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
    "Commercial Grid - PV/Thermal Hybrid": "#800080",
    "Community Grid - Hydro": "#AA0055",
    "Community Grid - PV": "#D5002B",
    "Transitioning": "#FF0000"
}

# 3. Group values per power source
saifi_groups     = {ps: saifi_filtered.loc[saifi_filtered["Power Source"]==ps, "SAIFI"].dropna().values for ps in power_sources}
saidi_groups     = {ps: saidi_filtered.loc[saidi_filtered["Power Source"]==ps, "SAIDI"].dropna().values for ps in power_sources}
voltage_groups   = {ps: all_data.loc[all_data["Power Source"]==ps, "Voltage"].dropna().values for ps in power_sources}
frequency_groups = {ps: all_data.loc[all_data["Power Source"]==ps, "Frequency"].dropna().values for ps in power_sources}

# 4. Frequency scale
class FrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True
    def transform_non_affine(self, x):
        x = np.array(x)
        return np.piecewise(
            x,
            [x <= 45, (x > 45) & (x <= 55), x > 55],
            [lambda v: v/45,
             lambda v: 1 + 3*(v-45)/10,
             lambda v: 4 + (v-55)/45]
        )
    def inverted(self): return InvertedFrequencyTransform()

class InvertedFrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True
    def transform_non_affine(self, y):
        y = np.array(y)
        return np.piecewise(
            y,
            [y <= 1, (y > 1) & (y <= 4), y > 4],
            [lambda w: 45*w,
             lambda w: 45 + 10*(w-1)/3,
             lambda w: 55 + 45*(w-4)]
        )
    def inverted(self): return FrequencyTransform()

class FrequencyScale(ScaleBase):
    name = "frequency"
    def __init__(self, axis, **kwargs): super().__init__(axis)
    def get_transform(self): return FrequencyTransform()
    def set_default_locators_and_formatters(self, axis): pass
    def limit_range_for_scale(self, vmin, vmax, minpos): return vmin, vmax

mscale.register_scale(FrequencyScale)

# 5. Plotting functions
@timeit
def plot_incidence(ax, groups):
    positions = [i*1.3 for i in range(len(power_sources))]
    bp = ax.boxplot(
        [groups[ps] for ps in power_sources],
        vert=False, positions=positions, widths=1,
        patch_artist=True, showmeans=True,
        meanprops={"marker":"D","markerfacecolor":"black","markeredgecolor":"black","markersize":6},
        flierprops={"marker":"o","markerfacecolor":"black","markeredgecolor":"black","markersize":4},
        boxprops={"facecolor":"#CCCCCC","edgecolor":"black"},
        medianprops={"color":"black","linewidth":2},
        whiskerprops={"color":"black","linewidth":1.2},
        capprops={"color":"black","linewidth":1.2}
    )
    for patch, ps in zip(bp['boxes'], power_sources):
        patch.set_facecolor(power_colors[ps])
    ax.set_yticks(positions); ax.set_yticklabels(multi_labels, fontsize=12)
    ax.invert_yaxis(); ax.set_xlabel("Outage Incidence (Count/Day)", fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")
    ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0,1,10]); ax.set_xticklabels(["0","1","10"])

@timeit
def plot_duration(ax, groups):
    positions = [i*1.3 for i in range(len(power_sources))]
    bp = ax.boxplot(
        [groups[ps] for ps in power_sources],
        vert=False, positions=positions, widths=1,
        patch_artist=True, showmeans=True,
        meanprops={"marker":"D","markerfacecolor":"black","markeredgecolor":"black","markersize":6},
        flierprops={"marker":"o","markerfacecolor":"black","markeredgecolor":"black","markersize":4},
        boxprops={"facecolor":"#CCCCCC","edgecolor":"black"},
        medianprops={"color":"black","linewidth":2},
        whiskerprops={"color":"black","linewidth":1.2},
        capprops={"color":"black","linewidth":1.2}
    )
    for patch, ps in zip(bp['boxes'], power_sources):
        patch.set_facecolor(power_colors[ps])
    ax.set_yticks(positions); ax.set_yticklabels(multi_labels, fontsize=12)
    ax.invert_yaxis(); ax.set_xlabel("Outage Duration (Hours/Day)", fontsize=12)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")
    ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0,1,10]); ax.set_xticklabels(["0","1","10"])

@timeit
def plot_voltage(ax, groups):
    positions = np.arange(1, len(power_sources)+1); nominal = 230
    ax.axvspan(nominal*0.90, nominal*1.10, facecolor="lightgray", alpha=0.5, zorder=-5)
    ax.axvline(nominal, color="black", linestyle="--", linewidth=2, zorder=-4)
    parts = ax.violinplot([groups[ps] for ps in power_sources], vert=False, positions=positions, showmeans=False, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        ps = power_sources[i]
        body.set_facecolor(power_colors[ps]); body.set_edgecolor("black")
        body.set_alpha(0.8); body.set_linewidth(1); body.set_zorder(10)
    if "cmedians" in parts:
        parts["cmedians"].set_color("black"); parts["cmedians"].set_linewidth(2)
    for i, grp in enumerate([groups[ps] for ps in power_sources]):
        if len(grp):
            ax.plot(np.mean(grp), positions[i], marker="D", color=power_colors[power_sources[i]], 
                    markersize=7, markeredgecolor="black", markeredgewidth=2, zorder=10)
    ax.set_yticks(positions); ax.set_yticklabels(multi_labels, fontsize=12)
    ax.invert_yaxis(); ax.set_xlabel("Voltage (Volts)", fontsize=12)

@timeit
def plot_frequency(ax, groups):
    positions = np.arange(1, len(power_sources)+1); nominal = 50
    ax.axvspan(nominal*0.90, nominal*1.10, facecolor="lightgray", alpha=0.5, zorder=-5)
    ax.axvline(nominal, color="black", linestyle="--", linewidth=2, zorder=-4)
    for f in [0.95,0.99,1.01,1.05]:
        ax.axvline(nominal*f, color="black", linestyle="--", linewidth=0.5, zorder=-4)
    ax.set_xscale("frequency"); ticks=[10,30,40,45,50,55,70,100]
    ax.set_xticks(ticks); ax.set_xticklabels([str(int(t)) for t in ticks], fontsize=12)
    parts = ax.violinplot([groups[ps] for ps in power_sources], vert=False, positions=positions, showmeans=False, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        ps = power_sources[i]
        body.set_facecolor(power_colors[ps]); body.set_edgecolor("black")
        body.set_alpha(0.8); body.set_linewidth(1); body.set_zorder(10)
    if "cmedians" in parts:
        parts["cmedians"].set_color("black"); parts["cmedians"].set_linewidth(2)
    for i, grp in enumerate([groups[ps] for ps in power_sources]):
        if len(grp):
            ax.plot(np.mean(grp), positions[i], marker="D", color=power_colors[power_sources[i]],
                    markersize=7, markeredgecolor="black", markeredgewidth=2, zorder=10)
    ax.set_yticks(positions); ax.set_yticklabels(multi_labels, fontsize=12)
    ax.invert_yaxis(); ax.set_xlabel("Frequency (Hz)", fontsize=12)

# 6. Build & render
fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=400)
fig.subplots_adjust(wspace=0.4, hspace=0.1, left=0.2, right=0.95, top=0.95, bottom=0.08)

plot_incidence(axes[0,0], saifi_groups)
plot_duration(axes[0,1], saidi_groups)
plot_voltage(axes[1,0], voltage_groups)
plot_frequency(axes[1,1], frequency_groups)

handles = [mpatches.Patch(color=power_colors[ps], label=ps) for ps in power_sources]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), fontsize=13.2)

plt.show()


# ## Figure 9 - Transition power trace at CSR4

# In[88]:


import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Load data from CSV
df = pd.read_csv("data/CSR4_Transition.csv")

# Convert the Time column to datetime and sort the data by time
df["Time"] = pd.to_datetime(df["Time"])
df = df.sort_values("Time")

plt.figure(figsize=(12, 6), dpi=300)

# Draw the gray shaded area from 207 V to 253 V (230 V ±10%) behind the data
plt.axhspan(207, 253, facecolor="lightgray", alpha=0.5, zorder=0)

# Draw a horizontal solid black line at 230 V, thinner
plt.axhline(230, color="black", linestyle="-", linewidth=1, zorder=0)

# Plot the two voltage columns as scatter points.
plt.scatter(df["Time"], df["Voltage 3A1D2FCD (Csr Kiziba - comptabilite)"],
            s=9, color="blue", label="Secretary sensor", zorder=5)
plt.scatter(df["Time"], df["Voltage 521472B0 (Csr Kiziba - pharmacie)"],
            s=9, color="purple", label="Pharmacy sensor", zorder=5)

# Add vertical dashed line at July 14, 2022 at 10:30 AM.
transition_time = pd.Timestamp("2022-07-14 10:30:00")
plt.axvline(transition_time, color="black", linestyle="--", linewidth=1, zorder=1)

# Place the label horizontally at y=100 V, slightly offset in time (5 minutes later)
plt.text(transition_time + pd.Timedelta(minutes=5), 100, "Power source transition",
         fontsize=16, fontfamily="sans-serif", color="black",
         ha="left", va="center", rotation=0,
         bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))

# Set the x-axis limits to the range of the data.
plt.xlim(df["Time"].min(), df["Time"].max())
# Set y-axis limit from 0 to 300.
plt.ylim(0, 300)

plt.xlabel("", fontsize=16)
plt.ylabel("Voltage (V)", fontsize=16)
plt.title("", fontsize=16)

# Update legend with fontsize 16 and remove the frame.
plt.legend(frameon=False, fontsize=16, markerscale=2)

plt.grid(True, linestyle="--", alpha=0.7)
plt.xticks(rotation=45, fontsize=16)
plt.yticks(fontsize=16)

# Use DateFormatter to reformat x-axis tick labels.
date_fmt = mdates.DateFormatter("%B %d, %Y")
plt.gca().xaxis.set_major_formatter(date_fmt)

# Add "F)" label in top-left corner
plt.text(0.01, 0.98, "F)", transform=plt.gca().transAxes,
         fontsize=16, fontweight="bold", va="top", ha="left")

plt.tight_layout()
plt.show()


# ## Figure SI B.1 - Outage incidence at facilities (ordered by facility type)

# In[89]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Load data (ensure this file contains SAIFI data in a column named "SAIFI")
saifi = pd.read_csv("data/saifi.csv")

# Updated anonymizer mapping
anonymizer = {
    "HGR Oicha": "HGR8", 
    "HGR Masisi": "HGR7", 
    "HGR Walikale": "HGR11",
    "CS Malepe": "CS2", 
    "CH CUG Butembo": "CH2", 
    "CUG Butembo": "CH2",
    "CSR Kitsombiro": "CSR3", 
    "CSR Kiziba": "CSR4", 
    "HGR Virunga": "HGR10",
    "HGR Beni": "HGR1", 
    "HGR Katwa": "HGR2", 
    "HGR Kitatumba": "HGR4",
    "CH Matanda": "CH4", 
    "CS CCLK": "CS1", 
    "Hôpital Provincial du Nord Kivu": "HPNK",
    "Hôpital Provincial": "HPNK", 
    "HGR Kirotshe": "HGR3", 
    "CH Heal Africa": "CH3",
    "Heal Africa": "CH3", 
    "CS Murara": "CS3", 
    "HGR Lubero": "HGR6",
    "CH CBCA Bethesda (Ndosho)": "CH1", 
    "CH Bethesda Ndosho": "CH1",
    "CS Ngangi III": "CS4", 
    "CSR Kipese": "CSR1", 
    "CSR Kirumba": "CSR2",
    "HGR Kyondo": "HGR5", 
    "HGR Rutshuru": "HGR9", 
    "CS Nzulo": "CS5"
}

# Combined Power Source Mapping
power_source_map = {
    "HGR11": "Autonomous - PV",
    "HGR7": "Autonomous - Thermal",
    "CS2": "Autonomous - PV",
    "HGR1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH2": "Transitioning",
    "HPNK": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR9": "Community Grid - Hydro",
    "HGR6": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH3": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR2": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS1": "Commercial Grid - PV/Thermal Hybrid",
    "HGR4": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR10": "Transitioning",
    "CH4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR2": "Community Grid - Hydro",
    "HGR5": "Community Grid - Hydro",
    "HGR3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR1": "Community Grid - Hydro",
    "CSR4": "Transitioning",
    "CS5": "Community Grid - PV",
    "CS4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR3": "Community Grid - Hydro",
    "HGR8": "Autonomous - Thermal"
}

# Function to calculate descriptive statistics for SAIFI
def calculate_facility_stats(data, col):
    data = data.dropna(subset=[col])
    stats = data.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={"Site": "Original", "25%": "Q1", "50%": "Median", "75%": "Q3", "100%": "Q4"})
    stats = stats[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    stats["Facility"] = stats["Original"].map(anonymizer)
    stats["Power Source"] = stats["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
    return stats.reset_index(drop=True)

# Recalculate SAIFI statistics
stats_saifi = calculate_facility_stats(saifi, "SAIFI")
stats_saifi["Power Source"] = stats_saifi["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
stats_saifi["Display"] = stats_saifi["Facility"].replace({"HPNK": "HP"})

# Desired order
desired_order = [
    "HP", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]
stats_saifi["Display"] = pd.Categorical(stats_saifi["Display"], categories=desired_order, ordered=True)
stats_saifi = stats_saifi.sort_values("Display", ascending=False).reset_index(drop=True)

positions = np.arange(1, len(stats_saifi) + 1) * 1.7

# Correct power source colors
power_colors = {
    "Autonomous - PV": "#0000FF",
    "Autonomous - Thermal": "#0066CC",
    "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
    "Commercial Grid - PV/Thermal Hybrid": "#800080",
    "Community Grid - Hydro": "#AA0055",
    "Community Grid - PV": "#D5002B",
    "Transitioning": "#FF0000"
}

# Function to create the boxplot
def plot_boxplot(data, col, stats, title):
    plt.figure(figsize=(12, 8), dpi=300)
    
    bp = plt.boxplot(
        [data[data["Site"] == site][col] for site in stats["Original"]],
        vert=False,
        positions=positions,
        labels=stats["Display"],
        patch_artist=True,
        showmeans=True,
        widths=1.2,
        meanprops={"marker": "D", "markerfacecolor": "black", "markeredgecolor": "black", "markersize": 7},
        flierprops={"marker": "o", "markerfacecolor": "black", "markeredgecolor": "black", "markersize": 5},
        boxprops={"facecolor": "white", "edgecolor": "black"},
        medianprops={"color": "black", "linewidth": 2},
        whiskerprops={"color": "black", "linewidth": 1.2},
        capprops={"color": "black", "linewidth": 1.2}
    )
    
    # Color each box based on its Power Source
    for patch, ps in zip(bp['boxes'], stats["Power Source"]):
        patch.set_facecolor(power_colors.get(ps, "white"))
    
    # Update mean markers to match Power Source color with a thick black outline
    for mean_marker, ps in zip(bp['means'], stats["Power Source"]):
        color = power_colors.get(ps, "black")
        mean_marker.set_markerfacecolor(color)
        mean_marker.set_markeredgecolor("black")
        mean_marker.set_markeredgewidth(2)
    
    plt.xlabel("Outage Incidence (Count/Day)", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")
    
    plt.xscale("symlog", linthresh=1)
    plt.xticks([0, 1, 10], ["0", "1", "10"], fontsize=12, fontfamily="sans-serif", color="#333333")
    
    # Legend
    custom_legend_handles = [Line2D([0], [0], marker="s", color="w", label=label,
                                    markerfacecolor=color, markersize=20)
                             for label, color in power_colors.items()]
    plt.legend(handles=custom_legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), 
               ncol=3, fontsize=14, frameon=False)
    plt.subplots_adjust(bottom=0.25)
    
    plt.tight_layout()
    plt.show()

# --- Run ---
print("Descriptive Statistics for Outage Incidence:")
print(stats_saifi[["Original", "Facility", "Display", "Mean"]])
plot_boxplot(saifi, "SAIFI", stats_saifi, 
             title="Outage incidence by facility (ordered by facility type)")


# ## Figure SI B.2 - Outage duration at facilities (ordered by facility type)

# In[90]:


import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# --- Utility: Ensure site column exists ---
def normalize_site_column(df):
    # Try to find a usable facility column
    for candidate in ["Site", "Original", "Facility", "Name", "Unnamed: 0"]:
        if candidate in df.columns:
            df = df.rename(columns={candidate: "Site"})
            return df
    raise KeyError("No facility identifier column found. Expected one of: Site, Original, Facility, Name, Unnamed: 0")

# Function to calculate descriptive statistics for SAIDI,
# excluding zero values except for HGR Walikale, and adding a Power Source column.
def calculate_facility_stats(data, col):
    data = normalize_site_column(data)
    df = data.dropna(subset=[col])
    df = df[~((df[col] == 0) & (df["Site"] != "HGR Walikale"))]
    stats = df.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={
        "Site": "Original",
        "25%": "Q1", "50%": "Median", "75%": "Q3", "100%": "Q4"
    })[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    stats["Facility"]     = stats["Original"].map(anonymizer)
    stats["Power Source"] = stats["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
    return stats.reset_index(drop=True)

# Desired facility ordering
desired_order = [
    "HP", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]

# Standardized power source colors
power_colors = {
    "Autonomous - PV": "#0000FF",
    "Autonomous - Thermal": "#0066CC",
    "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
    "Commercial Grid - PV/Thermal Hybrid": "#800080",
    "Community Grid - Hydro": "#AA0055",
    "Community Grid - PV": "#D5002B",
    "Transitioning": "#FF0000"
}

# Function to create a refined boxplot for SAIDI with facility‐type ordering and symlog x‐axis
def plot_boxplot_by_type(data, col, stats, title):
    stats["Display"] = stats["Facility"].replace({"HPNK": "HP"})
    stats["Display"] = pd.Categorical(stats["Display"],
                                      categories=desired_order,
                                      ordered=True)
    stats = stats.sort_values("Display", ascending=False).reset_index(drop=True)

    grouped = []
    for site in stats["Original"]:
        sub = data[data["Site"] == site]
        if site != "HGR Walikale":
            sub = sub[sub[col] != 0]
        grouped.append(sub[col])

    positions = np.arange(len(stats)) * 1.5

    plt.figure(figsize=(12, 10), dpi=300)
    bp = plt.boxplot(
        grouped,
        vert=False,
        positions=positions,
        labels=stats["Display"],
        patch_artist=True,
        showmeans=True,
        widths=1,
        meanprops={"marker":"D","markerfacecolor":"black","markeredgecolor":"black","markersize":7},
        flierprops={"marker":"o","markerfacecolor":"black","markeredgecolor":"black","markersize":5},
        medianprops={"color":"black","linewidth":2},
        whiskerprops={"color":"black","linewidth":1.2},
        capprops={"color":"black","linewidth":1.2},
    )

    for box, ps in zip(bp["boxes"], stats["Power Source"]):
        box.set_facecolor(power_colors.get(ps, "white"))
    for mean_marker, ps in zip(bp["means"], stats["Power Source"]):
        c = power_colors.get(ps, "black")
        mean_marker.set_markerfacecolor(c)
        mean_marker.set_markeredgecolor("black")
        mean_marker.set_markeredgewidth(2)

    plt.xscale("symlog", linthresh=1)
    plt.xticks([0, 1, 10], ["0", "1", "10"], fontsize=12)

    plt.xlabel("Outage Duration (Hours/Day)", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")

    handles = [mpatches.Patch(color=v, label=k) for k, v in power_colors.items()]
    plt.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12),
               ncol=4, fontsize=12, frameon=False)
    plt.subplots_adjust(bottom=0.25)

    plt.tight_layout()
    plt.show()

# --- Run the revised plot ---
saidi = pd.read_csv("data/saidi.csv")
saidi = normalize_site_column(saidi)

stats_saidi = calculate_facility_stats(saidi, "SAIDI")
print("Descriptive Statistics (reordered by facility type):")
print(stats_saidi[["Original", "Facility", "Mean"]].to_string(index=False))

plot_boxplot_by_type(saidi, "SAIDI", stats_saidi,
                     title="Outage duration by facility (ordered by facility type)")


# ## Figure SI B.3 - Voltage at facilities (ordered by facility type)

# In[91]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Load data (ensure this file contains Voltage data in a column named "Voltage")
all_data = pd.read_csv("data/vf.csv")

# Updated anonymizer mapping (consistent with SAIFI, SAIDI, and Voltage figures)
anonymizer = {
    "HGR Oicha": "HGR8", 
    "HGR Masisi": "HGR7", 
    "HGR Walikale": "HGR11",
    "CS Malepe": "CS2", 
    "CH CUG Butembo": "CH2", 
    "CUG Butembo": "CH2",
    "CSR Kitsombiro": "CSR3", 
    "CSR Kiziba": "CSR4", 
    "HGR Virunga": "HGR10",
    "HGR Beni": "HGR1", 
    "HGR Katwa": "HGR2", 
    "HGR Kitatumba": "HGR4",
    "CH Matanda": "CH4", 
    "CS CCLK": "CS1", 
    "Hôpital Provincial du Nord Kivu": "HP",
    "Hôpital Provincial": "HP", 
    "HGR Kirotshe": "HGR3", 
    "CH Heal Africa": "CH3",
    "Heal Africa": "CH3", 
    "CS Murara": "CS3", 
    "HGR Lubero": "HGR6",
    "CH CBCA Bethesda (Ndosho)": "CH1", 
    "CH Bethesda Ndosho": "CH1",
    "CS Ngangi III": "CS4", 
    "CSR Kipese": "CSR1", 
    "CSR Kirumba": "CSR2",
    "HGR Kyondo": "HGR5", 
    "HGR Rutshuru": "HGR9", 
    "CS Nzulo": "CS5"
}

# Combined Power Source Mapping (DE_ID → Combined Power Source)
power_source_map = {
    "HGR11": "Autonomous - PV",
    "HGR7": "Autonomous - Thermal",
    "CS2": "Autonomous - PV",
    "HGR1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH2": "Transitioning",
    "HP": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR9": "Community Grid - Hydro",
    "HGR6": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH3": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR2": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS1": "Commercial Grid - PV/Thermal Hybrid",
    "HGR4": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR10": "Transitioning",
    "CH4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR2": "Community Grid - Hydro",
    "HGR5": "Community Grid - Hydro",
    "HGR3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR1": "Community Grid - Hydro",
    "CSR4": "Transitioning",
    "CS5": "Community Grid - PV",
    "CS4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR3": "Community Grid - Hydro",
    "HGR8": "Autonomous - Thermal"
}

# Function to calculate descriptive statistics for Voltage and add Power Source info.
def calculate_facility_stats(data, col):
    data = data.dropna(subset=[col])
    stats = data.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={"Site": "Original", "25%": "Q1", "50%": "Median", "75%": "Q3", "100%": "Q4"})
    stats = stats[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    stats["Facility"] = stats["Original"].map(anonymizer)
    stats["Power Source"] = stats["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
    return stats.sort_values("Mean", ascending=False).reset_index(drop=True)

# Recalculate Voltage statistics.
stats_voltage = calculate_facility_stats(all_data, "Voltage")

# Create a new "Display" column based on the anonymized facility.
stats_voltage["Display"] = stats_voltage["Facility"].replace({"HPNK": "HP"})

# Define the desired order.
desired_order = [
    "HP", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]

# Convert "Display" to a categorical with the desired order and sort in descending order.
stats_voltage["Display"] = pd.Categorical(stats_voltage["Display"], categories=desired_order, ordered=True)
stats_voltage = stats_voltage.sort_values("Display", ascending=False).reset_index(drop=True)

# Define discrete power source colors
power_colors = {
    "Autonomous - PV": "#0000FF",
    "Autonomous - Thermal": "#0066CC",
    "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
    "Commercial Grid - PV/Thermal Hybrid": "#800080",
    "Community Grid - Hydro": "#AA0055",
    "Community Grid - PV": "#D5002B",
    "Transitioning": "#FF0000"
}

# Function to create a refined violin plot for Voltage, colored by Power Source.
def plot_violin(data, col, stats, title, xlabel):
    data = data.dropna(subset=[col])
    plt.figure(figsize=(12, 16), dpi=300)
    
    # Shade the area between 207V and 253V (230V ±10%)
    plt.axvspan(230 * 0.9, 230 * 1.1, facecolor="lightgray", alpha=0.5, zorder=-5)
    plt.axvline(230, color="black", linestyle="--", linewidth=2, zorder=-4)
    for factor in [0.9, 1.1]:
        plt.axvline(230 * factor, color="black", linestyle="--", linewidth=0.5, zorder=-4)
        
    # Prepare data
    data_list = [data[data["Site"] == site][col].dropna() for site in stats["Original"]]
    
    # Violin plot with extrema
    parts = plt.violinplot(data_list, vert=False, showmeans=False, showmedians=True, showextrema=True)
    
    # Force extrema and medians black
    if "cmedians" in parts:
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(2)
    if "cbars" in parts:
        parts["cbars"].set_color("black")
        parts["cbars"].set_linewidth(1.2)
    if "cmins" in parts:
        parts["cmins"].set_color("black")
        parts["cmins"].set_linewidth(1.2)
    if "cmaxes" in parts:
        parts["cmaxes"].set_color("black")
        parts["cmaxes"].set_linewidth(1.2)
    
    # Color violins
    for i, body in enumerate(parts["bodies"]):
        ps = stats["Power Source"].iloc[i]
        body.set_facecolor(power_colors.get(ps, "#6A5ACD"))
        body.set_edgecolor("black")
        body.set_alpha(0.8)
        body.set_linewidth(1)
    
    # Add mean markers
    for idx, dvals in enumerate(data_list):
        if len(dvals) > 0:
            mean_val = np.mean(dvals)
            ps = stats["Power Source"].iloc[idx]
            color = power_colors.get(ps, "#9B2226")
            plt.plot(mean_val, idx + 1, marker="D", color=color, markersize=7,
                     markeredgecolor="black", markeredgewidth=2, zorder=10)
    
    # Axis labels
    plt.yticks(range(1, len(stats["Facility"]) + 1), stats["Facility"], fontsize=12, fontfamily="sans-serif")
    plt.xlabel(xlabel, fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333")
    
    # Legend
    legend_handles = [mpatches.Patch(color=val, label=key) for key, val in power_colors.items()]
    plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.05),
               ncol=4, fontsize=12)
    
    plt.tight_layout()
    plt.show()

# --- Run the functions ---
print("Descriptive Statistics for Voltage:")
print(stats_voltage.to_string(index=False))
plot_violin(
    all_data, "Voltage", stats_voltage,
    title="Voltage by facility (ordered by facility type)",
    xlabel="Voltage (Volts)"
)


# ## Figure SI B.4 - Frequency at facilities (ordered by facility type)

# In[92]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.scale import ScaleBase
from matplotlib.transforms import Transform

# -------------------------------
# Custom Frequency Scale
# -------------------------------
class FrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True

    def transform_non_affine(self, x):
        x = np.array(x)
        return np.piecewise(
            x,
            [x <= 45, (x > 45) & (x <= 55), x > 55],
            [lambda x: x/45,
             lambda x: 1 + 3*(x - 45)/10,
             lambda x: 4 + (x - 55)/45]
        )
    def inverted(self):
        return InvertedFrequencyTransform()

class InvertedFrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True

    def transform_non_affine(self, y):
        y = np.array(y)
        return np.piecewise(
            y,
            [y <= 1, (y > 1) & (y <= 4), y > 4],
            [lambda y: 45*y,
             lambda y: 45 + 10*(y-1)/3,
             lambda y: 55 + 45*(y-4)]
        )
    def inverted(self):
        return FrequencyTransform()

class FrequencyScale(ScaleBase):
    name = "frequency"
    def __init__(self, axis, **kwargs):
        super().__init__(axis)
    def get_transform(self):
        return FrequencyTransform()
    def set_default_locators_and_formatters(self, axis):
        pass
    def limit_range_for_scale(self, vmin, vmax, minpos):
        return vmin, vmax

import matplotlib.scale as mscale
mscale.register_scale(FrequencyScale)
# -------------------------------
# End Custom Scale
# -------------------------------

# Load data
all_data = pd.read_csv("data/vf.csv")

# Anonymizer mapping
anonymizer = {
    "HGR Oicha": "HGR8", "HGR Masisi": "HGR7", "HGR Walikale": "HGR11",
    "CS Malepe": "CS2", "CH CUG Butembo": "CH2", "CUG Butembo": "CH2",
    "CSR Kitsombiro": "CSR3", "CSR Kiziba": "CSR4", "HGR Virunga": "HGR10",
    "HGR Beni": "HGR1", "HGR Katwa": "HGR2", "HGR Kitatumba": "HGR4",
    "CH Matanda": "CH4", "CS CCLK": "CS1", "Hôpital Provincial du Nord Kivu": "HPNK",
    "Hôpital Provincial": "HPNK", "HGR Kirotshe": "HGR3", "CH Heal Africa": "CH3",
    "Heal Africa": "CH3", "CS Murara": "CS3", "HGR Lubero": "HGR6",
    "CH CBCA Bethesda (Ndosho)": "CH1", "CH Bethesda Ndosho": "CH1",
    "CS Ngangi III": "CS4", "CSR Kipese": "CSR1", "CSR Kirumba": "CSR2",
    "HGR Kyondo": "HGR5", "HGR Rutshuru": "HGR9", "CS Nzulo": "CS5"
}

# Power Source Mapping
power_source_map = {
    "HGR11": "Autonomous - PV",
    "HGR7": "Autonomous - Thermal",
    "CS2": "Autonomous - PV",
    "HGR1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH2": "Transitioning",
    "HPNK": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR9": "Community Grid - Hydro",
    "HGR6": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH1": "Commercial Grid - Hydro/Thermal Hybrid",
    "CH3": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR2": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS1": "Commercial Grid - PV/Thermal Hybrid",
    "HGR4": "Commercial Grid - Hydro/Thermal Hybrid",
    "HGR10": "Transitioning",
    "CH4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR2": "Community Grid - Hydro",
    "HGR5": "Community Grid - Hydro",
    "HGR3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CS3": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR1": "Community Grid - Hydro",
    "CSR4": "Transitioning",
    "CS5": "Community Grid - PV",
    "CS4": "Commercial Grid - Hydro/Thermal Hybrid",
    "CSR3": "Community Grid - Hydro",
    "HGR8": "Autonomous - Thermal"
}

# Desired order of facilities
desired_order = [
    "HP", "HGR1", "HGR2", "HGR3", "HGR4", "HGR5", "HGR6",
    "HGR7", "HGR8", "HGR9", "HGR10", "HGR11",
    "CH1", "CH2", "CH3", "CH4",
    "CSR1", "CSR2", "CSR3", "CSR4",
    "CS1", "CS2", "CS3", "CS4", "CS5"
]

# Function to calculate descriptive statistics for Frequency
def calculate_facility_stats(data, col):
    data = data.dropna(subset=[col])
    stats = data.groupby("Site")[col].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).reset_index()
    stats = stats.rename(columns={"Site": "Original", "25%": "Q1", "50%": "Median", "75%": "Q3", "100%": "Q4"})
    stats = stats[["Original", "mean", "std", "Q1", "Median", "Q3", "Q4"]]
    stats.columns = ["Original", "Mean", "Std Dev", "Q1", "Median", "Q3", "Q4"]
    stats["Facility"] = stats["Original"].map(anonymizer)
    stats["Power Source"] = stats["Facility"].map(lambda x: power_source_map.get(x, "Unknown"))
    # Enforce display order
    stats["Display"] = stats["Facility"].replace({"HPNK": "HP"})
    stats["Display"] = pd.Categorical(stats["Display"], categories=desired_order, ordered=True)
    stats = stats.sort_values("Display", ascending=False).reset_index(drop=True)
    return stats

# Plot Frequency violins
def plot_frequency_violin(data, col, stats, title, xlabel):
    data = data.dropna(subset=[col])
    plt.figure(figsize=(12, 16), dpi=300)

    power_colors = {
        "Autonomous - PV": "#0000FF", 
        "Autonomous - Thermal": "#0066CC",
        "Commercial Grid - Hydro/Thermal Hybrid": "#5500AA",
        "Commercial Grid - PV/Thermal Hybrid": "#800080",
        "Community Grid - Hydro": "#AA0055",
        "Community Grid - PV": "#D5002B",
        "Transitioning": "#FF0000"
    }
    
    nominal_frequency = 50
    # Shade ±10% region
    plt.axvspan(nominal_frequency * 0.90, nominal_frequency * 1.10,
                facecolor="lightgray", alpha=0.5, zorder=-5)
    plt.axvline(nominal_frequency, color="black", linestyle="--", linewidth=2, zorder=-4)
    for factor in [0.95, 0.99, 1.01, 1.05]:
        plt.axvline(nominal_frequency * factor, color="black", linestyle="--", linewidth=0.5, zorder=-4)
    
    plt.xscale("frequency")
    ticks = [10, 30, 40, 45, 50, 55, 70, 100]
    plt.xticks(ticks, [str(int(t)) for t in ticks], fontsize=12, fontfamily="sans-serif", color="#333333")
    
    data_list = [data[data["Site"] == site][col].dropna() for site in stats["Original"]]
    parts = plt.violinplot(data_list, vert=False, showmeans=False, showmedians=True, showextrema=True)
    
    for body in parts["bodies"]:
        body.set_zorder(10)
    
    # Whiskers black
    if "cbars" in parts:
        parts["cbars"].set_color("black"); parts["cbars"].set_linewidth(1.2)
    if "cmins" in parts:
        parts["cmins"].set_color("black"); parts["cmins"].set_linewidth(1.2)
    if "cmaxes" in parts:
        parts["cmaxes"].set_color("black"); parts["cmaxes"].set_linewidth(1.2)
    if "cmedians" in parts:
        parts["cmedians"].set_color("black"); parts["cmedians"].set_linewidth(2)
    
    for i, body in enumerate(parts["bodies"]):
        ps = stats["Power Source"].iloc[i]
        body.set_facecolor(power_colors.get(ps, "#6A5ACD"))
        body.set_edgecolor("black")
        body.set_alpha(0.8)
        body.set_linewidth(1)
    
    for idx, dvals in enumerate(data_list):
        if len(dvals) > 0:
            mean_val = np.mean(dvals)
            ps = stats["Power Source"].iloc[idx]
            color = power_colors.get(ps, "#9B2226")
            plt.plot(mean_val, idx + 1, marker="D", color=color, markersize=7,
                     markeredgecolor="black", markeredgewidth=2, zorder=10)
    
    plt.yticks(range(1, len(stats["Facility"]) + 1), stats["Display"],
               fontsize=12, fontfamily="sans-serif")
    plt.xlabel(xlabel, fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.ylabel("Facility", fontsize=14, fontfamily="sans-serif", color="#333333")
    plt.title(title, fontsize=16, fontfamily="sans-serif", color="#333333")
    
    legend_handles = [mpatches.Patch(color=val, label=key) for key, val in power_colors.items()]
    plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.05),
               ncol=4, fontsize=12)
    
    plt.tight_layout()
    plt.show()

# --- Run ---
stats_frequency = calculate_facility_stats(all_data, "Frequency")
print("Descriptive Statistics for Frequency:\n", stats_frequency.to_string(index=False))
plot_frequency_violin(all_data, "Frequency", stats_frequency,
                      "Frequency by facility (ordered by facility type)",
                      "Frequency (Hertz)")


# ## Figure SI B.5.1 - Power traces

# In[93]:


import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

# Load data from CSV
df = pd.read_csv("data/CSR123_voltage.csv")

# Convert the Time column to datetime and sort the data by time
df["Time"] = pd.to_datetime(df["Time"])
df = df.sort_values("Time")

plt.figure(figsize=(12, 6), dpi=300)

# Draw the gray shaded area from 207 V to 253 V (230 V ±10%) behind the data
plt.axhspan(207, 253, facecolor="lightgray", alpha=0.5, zorder=0)
# Draw a horizontal solid black line at 230 V (thinner)
plt.axhline(230, color="black", linestyle="-", linewidth=1, zorder=0)

# Plot the five voltage columns as scatter points with distinct colors
plt.scatter(df["Time"], df["Voltage 2DE89EC5 (Csr Kitsambiro - Radiographie)"],
            s=9, color="#2A5E9F", label="CSR3 - Radiography", zorder=5)
plt.scatter(df["Time"], df["Voltage 368D9899 (Csr Kirumba - Bureau IT)"],
            s=9, color="#B06618", label="CSR2 - Administration", zorder=5)
plt.scatter(df["Time"], df["Voltage 73767055 (Csr Kirumba - Administration)"],
            s=9, color="#5E8A47", label="CSR1 - Administration", zorder=5)
plt.scatter(df["Time"], df["Voltage 90B93B78 (Csr Kipese - Operating room)"],
            s=9, color="#A02F33", label="CSR1 - Operating room", zorder=5)
plt.scatter(df["Time"], df["Voltage F472BAF6 (Csr Kitsambiro - Lab)"],
            s=9, color="#7567A0", label="CSR3 - Lab", zorder=5)

# Set the x-axis limits to the range of the data and y-axis from 0 to 350 V.
plt.xlim(df["Time"].min(), df["Time"].max())
plt.ylim(0, 350)

plt.xlabel("", fontsize=12)
plt.ylabel("Voltage (V)", fontsize=12)
plt.title("", fontsize=14)

# Place the legend entirely beneath the graph using custom legend handles.
legend_handles = [
    Line2D([0], [0], marker="o", color="w", label="CSR1 - Operating room",
           markerfacecolor="#A02F33", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR2 - Administration",
           markerfacecolor="#5E8A47", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR2 - Nurse office",
           markerfacecolor="#B06618", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR3 - Lab",
           markerfacecolor="#7567A0", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR3 - Radiography",
           markerfacecolor="#2A5E9F", markersize=20)
]
plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, fontsize=12, frameon=False)

plt.grid(True, linestyle="--", alpha=0.7)
plt.xticks(rotation=45)

# Use DateFormatter to reformat x-axis tick labels.
date_fmt = mdates.DateFormatter("%B %d, %Y")
plt.gca().xaxis.set_major_formatter(date_fmt)

plt.subplots_adjust(bottom=0.25)
plt.tight_layout()
plt.show()


# ## Figure SI B.5.2 - Power traces

# In[94]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.scale import ScaleBase
from matplotlib.transforms import Transform
import matplotlib.scale as mscale

# -------------------------------
# Custom Frequency Scale (for y-axis) – adjusted for 25–75 Hz region
# -------------------------------
class FrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True

    def transform_non_affine(self, x):
        x = np.array(x)
        # Piecewise transform:
        # For x ≤ 25: f(x) = x/25.
        # For 25 < x ≤ 75: f(x) = 1 + 0.03*(x - 25) [so 25->1, 75->2.5].
        # For x > 75: f(x) = 2.5 + (x - 75)/90.
        return np.piecewise(x,
                            [x <= 25, (x > 25) & (x <= 75), x > 75],
                            [lambda x: x / 25,
                             lambda x: 1 + 0.03 * (x - 25),
                             lambda x: 2.5 + (x - 75) / 90])
    
    def inverted(self):
        return InvertedFrequencyTransform()

class InvertedFrequencyTransform(Transform):
    input_dims = output_dims = 1
    is_separable = True

    def transform_non_affine(self, y):
        y = np.array(y)
        # Invert the piecewise transform:
        # For y ≤ 1: x = 25 * y.
        # For 1 < y ≤ 2.5: x = 25 + (y - 1) / 0.03.
        # For y > 2.5: x = 75 + 90 * (y - 2.5).
        return np.piecewise(y,
                            [y <= 1, (y > 1) & (y <= 2.5), y > 2.5],
                            [lambda y: 25 * y,
                             lambda y: 25 + (y - 1) / 0.03,
                             lambda y: 75 + 90 * (y - 2.5)])
    
    def inverted(self):
        return FrequencyTransform()

class FrequencyScale(ScaleBase):
    name = "frequency"
    def __init__(self, axis, **kwargs):
        ScaleBase.__init__(self, axis)
    def get_transform(self):
        return FrequencyTransform()
    def set_default_locators_and_formatters(self, axis):
        # We'll set ticks manually.
        pass
    def limit_range_for_scale(self, vmin, vmax, minpos):
        return vmin, vmax

mscale.register_scale(FrequencyScale)
# -------------------------------
# End Custom Scale
# -------------------------------

# Load data from CSV for CSR123_frequency
df = pd.read_csv("data/CSR123_frequency.csv")
df["Time"] = pd.to_datetime(df["Time"])
df = df.sort_values("Time")

plt.figure(figsize=(12, 6), dpi=150)

# Draw background elements on the y-axis:
# Shade the area from 25 Hz to 75 Hz (50 Hz ±50%) behind the data.
plt.axhspan(45, 55, facecolor="lightgray", alpha=0.5, zorder=-5)
# Draw a thick horizontal dashed line at 50 Hz.
plt.axhline(50, color="black", linestyle="--", linewidth=2, zorder=-4)
# Draw very thin dashed lines at the boundaries (25 and 75 Hz) and at ±5% and ±1%.
for factor in [0.45, 0.475, 0.495, 0.505, 0.525, 0.55]:
    plt.axhline(50 * factor / 0.5, color="black", linestyle="--", linewidth=1.5, zorder=-4)
# Note: The above line is a bit contrived – you can adjust the factors as needed.

# Plot the five frequency columns as scatter points with distinct colors.
plt.scatter(df["Time"], df["Frequency 2DE89EC5 (Csr Kitsambiro - Radiographie)"],
            s=9, color="#2A5E9F", label="CSR3-Radiographie", zorder=5)
plt.scatter(df["Time"], df["Frequency 368D9899 (Csr Kirumba - Bureau IT)"],
            s=9, color="#B06618", label="CSR2-Nurse office", zorder=5)
plt.scatter(df["Time"], df["Frequency 73767055 (Csr Kirumba - Administration)"],
            s=9, color="#5E8A47", label="CSR2-Administration", zorder=5)
plt.scatter(df["Time"], df["Frequency 90B93B78 (Csr Kipese - Operating room)"],
            s=9, color="#A02F33", label="CSR1-Operating room", zorder=5)
plt.scatter(df["Time"], df["Frequency F472BAF6 (Csr Kitsambiro - Lab)"],
            s=9, color="#7567A0", label="CSR3 - Lab", zorder=5)

# Set the x-axis limits to the full data range.
plt.xlim(df["Time"].min(), df["Time"].max())
# Set the y-axis limits to focus on the region of interest.
plt.ylim(25, 75)

plt.xlabel("")
plt.ylabel("Frequency (Hz)", fontsize=12)
plt.title("")

from matplotlib.lines import Line2D

# Define custom legend handles with larger marker size.
legend_handles = [
    Line2D([0], [0], marker="o", color="w", label="CSR1-Operating room",
           markerfacecolor="#A02F33", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR2-Nurse office",
           markerfacecolor="#B06618", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR2-Administration",
           markerfacecolor="#5E8A47", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR3-Lab",
           markerfacecolor="#7567A0", markersize=20),
    Line2D([0], [0], marker="o", color="w", label="CSR3-Radiography",
           markerfacecolor="#2A5E9F", markersize=20)
]

plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), 
           ncol=5, fontsize=12, frameon=False)

plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), 
           ncol=5, fontsize=12, frameon=False)
plt.grid(True, linestyle="--", alpha=0.7)
plt.xticks(rotation=45)

# Format x-axis tick labels as "Month Day, Year"
date_fmt = mdates.DateFormatter("%B %d, %Y")
plt.gca().xaxis.set_major_formatter(date_fmt)

# Apply the custom frequency scale transformation to the y-axis.
plt.yscale("frequency")

# Define custom y-ticks: for instance, we want ticks at 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75.
ticks = [25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
plt.yticks(ticks, [str(tick) for tick in ticks], fontsize=12, fontfamily="sans-serif", color="#333333")

plt.tight_layout()
plt.show()


# ## Figure SI D.1 - Comparisons between facility types and power sources

# ## ANOVA Statistical Tests

# In[97]:


# --- PATCH: SciPy compatibility + safety checks for your current notebook ---

import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

# 1) Compatibility wrapper for mannwhitneyu (handles SciPy versions without `method=`)
def _mw_u(x, y, alternative="two-sided"):
    try:
        U, p = stats.mannwhitneyu(x, y, alternative=alternative, method="asymptotic")
    except TypeError:
        U, p = stats.mannwhitneyu(x, y, alternative=alternative)
    return U, p

# 2) Rebind cliffs_delta to use the wrapper
def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x); y = np.asarray(y)
    nx, ny = len(x), len(y)
    U, _ = _mw_u(x, y, alternative="two-sided")
    return float((2*U)/(nx*ny) - 1)

# 3) Rebind kruskal_and_posthoc in-place to use the wrapper + keep your BH/Dunn logic
if "kruskal_and_posthoc" in globals():
    _kruskal_eta2_epsilon2 = kruskal_eta2_epsilon2  # from your earlier cell
    def kruskal_and_posthoc(df: pd.DataFrame, outcome: str, group_col: str):
        sub = df[[group_col, outcome]].dropna()
        groups = [g[outcome].values for _, g in sub.groupby(group_col)]
        labels = list(sub[group_col].dropna().unique())

        # Omnibus
        H, p = stats.kruskal(*groups, nan_policy="omit")
        eff = _kruskal_eta2_epsilon2(H, N=len(sub), k=len(groups))
        omnibus = pd.DataFrame([{
            "outcome": outcome, "grouping": group_col, "k_groups": len(groups), "N": len(sub),
            "H": H, "p": p, "eta2_H": eff["eta2_H"], "epsilon2": eff["epsilon2"]
        }])

        # Post-hoc: try Dunn; else MW + BH
        post_df = None
        try:
            import scikit_posthocs as sp
            dunn = sp.posthoc_dunn(sub, val_col=outcome, group_col=group_col, p_adjust="fdr_bh")
            dunn_long = dunn.reset_index().melt(id_vars="index", var_name="group_j", value_name="p_adj")
            dunn_long = dunn_long.rename(columns={"index":"group_i"})
            dunn_long = dunn_long[~(dunn_long["group_i"] == dunn_long["group_j"])]
            post_df = dunn_long.copy()
        except Exception:
            pass

        if post_df is None or len(post_df) == 0:
            pairs = list(combinations(labels, 2))
            raw = []
            for a, b in pairs:
                xa = sub.loc[sub[group_col] == a, outcome].values
                xb = sub.loc[sub[group_col] == b, outcome].values
                U, p_raw = _mw_u(xa, xb, alternative="two-sided")
                raw.append((a, b, U, p_raw))
            # BH FDR
            try:
                from statsmodels.stats.multitest import multipletests
                p_adj = multipletests([r[3] for r in raw], alpha=0.05, method="fdr_bh")[1]
            except Exception:
                # simple BH fallback
                pvals = np.array([r[3] for r in raw], float)
                order = np.argsort(pvals)
                ranked = pvals[order]
                q = ranked * len(pvals) / (np.arange(len(pvals)) + 1)
                q = np.minimum.accumulate(q[::-1])[::-1]
                p_adj = np.empty_like(q); p_adj[order] = np.clip(q, 0, 1)

            post_df = pd.DataFrame({
                "group_i": [r[0] for r in raw],
                "group_j": [r[1] for r in raw],
                "U": [r[2] for r in raw],
                "p_adj": p_adj
            })

        # Augment with medians + Cliff's δ
        medians = sub.groupby(group_col)[outcome].median().to_dict()
        rows = []
        for _, r in post_df.iterrows():
            gi, gj = r["group_i"], r["group_j"]
            xi = sub.loc[sub[group_col] == gi, outcome].values
            xj = sub.loc[sub[group_col] == gj, outcome].values
            rows.append({
                "outcome": outcome,
                "group_i": gi, "group_j": gj,
                "median_i": medians.get(gi, np.nan),
                "median_j": medians.get(gj, np.nan),
                "diff_median": float(np.median(xi) - np.median(xj)),
                "cliffs_delta": cliffs_delta(xi, xj),
                "p_adj": float(r["p_adj"])
            })
        post_aug = pd.DataFrame(rows).sort_values(["outcome","group_i","group_j"]).reset_index(drop=True)
        return omnibus, post_aug

# 4) Optional: quick sanity check on your df_facility & outcomes (run after you build df_facility)
def sanity_check_df(df_facility: pd.DataFrame, outcomes: list, g1="facility_type", g2="power_source_simple"):
    print("N facilities:", len(df_facility))
    print("Outcome columns present:", [c for c in outcomes if c in df_facility.columns])
    print("\nFacility types & counts:\n", df_facility[g1].value_counts(dropna=False))
    print("\nPower sources (simple) & counts:\n", df_facility[g2].value_counts(dropna=False))
    for y in outcomes:
        if y in df_facility.columns:
            nonnum = df_facility[y].dtype.kind not in "ifu"
            if nonnum:
                df_facility[y] = pd.to_numeric(df_facility[y], errors="coerce")
    return df_facility


# ## Power source and facility comparisons (Kruskal etc)

# In[98]:


# === Facility-level boxplots with Kruskal + MWU (BH/FDR) ===
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ---------- 1) Facility-level collapse ----------
def facility_level(df, value_col, newname=None):
    """Collapse to one median per facility."""
    d = df[["Site", "Facility Type", value_col]].dropna().copy()
    if value_col == "SAIDI":
        d = d[~((d[value_col] == 0) & (d["Site"] != "HGR Walikale"))]
    out = (
        d.groupby(["Site", "Facility Type"], as_index=False)[value_col]
          .median()
    )
    return out.rename(columns={value_col: newname if newname else f"{value_col}_med"})

# Example: voltage/frequency stats are already collapsed
stats_voltage   = calculate_facility_stats(all_data, "Voltage")
stats_frequency = calculate_facility_stats(all_data, "Frequency")

# Build facility-level dfs
saifi_fac = facility_level(saifi_grouped, "SAIFI", newname="SAIFI_med")
saidi_fac = facility_level(saidi_grouped, "SAIDI", newname="SAIDI_med")

# Voltage/frequency: reuse stats + map back to facility type
reverse_map = {site: cat for cat, names in facility_type_map.items() for site in names}
volt_fac = stats_voltage[["Original","Median"]].copy()
volt_fac["Site"] = volt_fac["Original"]
volt_fac["Facility Type"] = volt_fac["Site"].map(reverse_map)
volt_fac = volt_fac.rename(columns={"Median":"volt_med"})

freq_fac = stats_frequency[["Original","Median"]].copy()
freq_fac["Site"] = freq_fac["Original"]
freq_fac["Facility Type"] = freq_fac["Site"].map(reverse_map)
freq_fac = freq_fac.rename(columns={"Median":"freq_med"})

# ---------- 2) Stats helpers ----------
def _mw_u(x, y):
    try:
        U, p = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    except TypeError:
        U, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    return U, p

def _bh(pvals):
    pvals = np.asarray(pvals, float)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * len(pvals) / (np.arange(len(pvals)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out

def omnibus_and_posthoc(groups, alpha=0.05):
    out = {"omnibus_p": np.nan, "pairs": []}
    if sum(len(g) > 0 for g in groups) > 1:
        try:
            H, p_omni = stats.kruskal(*groups)
            out["omnibus_p"] = p_omni
        except ValueError:
            pass
    idxs, pvals = [], []
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            g1, g2 = groups[i], groups[j]
            if len(g1) and len(g2):
                _, p = _mw_u(g1, g2)
                idxs.append((i, j)); pvals.append(p)
    if pvals:
        vals = _bh(pvals)
        for (i, j), v in zip(idxs, vals):
            if v < alpha:
                stars = "***" if v < 0.001 else "**" if v < 0.01 else "*"
                out["pairs"].append({"i": i, "j": j, "val": float(v), "stars": stars})
    return out

def draw_sig_stars(ax, sig_pairs, positions, offset=0.08):
    """Draw significance stars for pairwise tests (horizontal boxplots)."""
    if not sig_pairs:
        return
    xmin, xmax = ax.get_xlim()
    for level, s in enumerate(sig_pairs, start=1):
        y1, y2 = positions[s["i"]], positions[s["j"]]
        bar_x = xmax + offset*level*(xmax - xmin)
        # vertical bar
        ax.plot([bar_x, bar_x], [y1, y2], lw=1.2, c='k', clip_on=False)
        # short horizontal ticks
        ax.plot([bar_x, bar_x+0.015*(xmax-xmin)], [y1, y1], lw=1.2, c='k', clip_on=False)
        ax.plot([bar_x, bar_x+0.015*(xmax-xmin)], [y2, y2], lw=1.2, c='k', clip_on=False)
        # star text
        ax.text(bar_x+0.02*(xmax-xmin), (y1+y2)/2, s["stars"],
                ha='left', va='center', fontsize=12, color='k', clip_on=False)

# ---------- 3) Facility-level boxplot ----------
def plot_facility_level_box(ax, df_fac, value_col, title, xlab, symlog=False):
    groups    = [df_fac.loc[df_fac["Facility Type"]==ft, value_col].dropna().to_numpy()
                 for ft in facility_types]
    positions = [i*1.3 for i in range(len(facility_types))]

    bp = ax.boxplot(
        groups, vert=False, positions=positions, widths=1,
        patch_artist=True, showmeans=True,
        meanprops={"marker":"D","markerfacecolor":"black","markersize":6},
        boxprops={"facecolor":"#CCCCCC","edgecolor":"black"},
        medianprops={"color":"#D17C4A","linewidth":2},
        whiskerprops={"color":"black","linewidth":1.2},
        capprops={"color":"black","linewidth":1.2}
    )
    for patch, ft in zip(bp['boxes'], facility_types):
        patch.set_facecolor(type_colors[type_label_map[ft]])

    # y-axis labels with n
    yticks = []
    for ft, g in zip(facility_types, groups):
        label = f"{type_label_map[ft]} (n={len(g)})"
        yticks.append(label)

    ax.set_yticks(positions)
    ax.set_yticklabels(yticks, fontsize=11)
    ax.invert_yaxis()

    ax.set_xlabel(xlab, fontsize=12)
    ax.set_ylabel("Facility Type", fontsize=12)
    ax.set_title(title, fontsize=13, pad=8)

    if symlog:
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks([0,1,10]); ax.set_xticklabels(["0","1","10"])

    res = omnibus_and_posthoc(groups)
    if not np.isnan(res["omnibus_p"]):
        ax.set_title(f"{title}\nKruskal p={res['omnibus_p']:.3f}", fontsize=12)

    if res["pairs"]:
        draw_sig_stars(ax, res["pairs"], positions)

# ---------- 4) Build 2×2 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)

plot_facility_level_box(
    axes[0,0], saifi_fac, "SAIFI_med",
    "Outage incidence by facility type", "Outage Incidence (Count/Day)", symlog=True)
plot_facility_level_box(
    axes[0,1], saidi_fac, "SAIDI_med",
    "Outage duration by facility type", "Outage Duration (Hours/Day)", symlog=True)
plot_facility_level_box(
    axes[1,0], volt_fac, "volt_med",
    "Voltage by facility type", "Voltage (Volts)")
plot_facility_level_box(
    axes[1,1], freq_fac, "freq_med",
    "Frequency by facility type", "Frequency (Hertz)")

handles = [mpatches.Patch(color=type_colors[l], label=l) for l in type_colors]
fig.legend(handles=handles, loc="lower center", ncol=len(handles),
           bbox_to_anchor=(0.5, -0.02), fontsize=11)

plt.tight_layout(rect=[0,0.05,1,1])
plt.show()


# In[99]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# --- Collapse facility-level ---
def facility_level(df, site_col, ps_col, value_col, newname=None):
    """Collapse to one median per facility, preserving power source."""
    d = df[[site_col, ps_col, value_col]].dropna().copy()
    out = (
        d.groupby([site_col, ps_col], as_index=False)[value_col]
          .median()
    )
    return out.rename(columns={value_col: newname if newname else f"{value_col}_med"})

# --- Ensure Power Source exists in all_data ---
if "Power Source" not in all_data.columns:
    tmp = pd.concat([
        saifi_filtered[[SITE_col_saifi, PS_col_saifi]],
        saidi_filtered[[SITE_col_saidi, PS_col_saidi]]
    ], ignore_index=True).dropna().drop_duplicates()
    site_to_ps = dict(zip(tmp.iloc[:,0].astype(str).str.strip(),
                          tmp.iloc[:,1].astype(str).str.strip()))
    all_data["Power Source"] = all_data[SITE_col_all].astype(str).str.strip().map(site_to_ps)
    PS_col_all = "Power Source"

# Build facility-level datasets
saifi_fac_ps = facility_level(saifi_filtered, SITE_col_saifi, PS_col_saifi, SAIFI_col, "SAIFI_med")
saidi_fac_ps = facility_level(saidi_filtered, SITE_col_saidi, PS_col_saidi, SAIDI_col, "SAIDI_med")
volt_fac_ps  = facility_level(all_data, SITE_col_all, PS_col_all, V_col, "volt_med")
freq_fac_ps  = facility_level(all_data, SITE_col_all, PS_col_all, F_col, "freq_med")

# --- Stats helpers ---
def _mw_u(x, y):
    """Mann–Whitney U test with fallback for flat groups."""
    try:
        _, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    except ValueError:
        # Happens when all values are identical across groups
        p = 1.0
    return p

def _bh(pvals):
    pvals = np.asarray(pvals, float)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * len(pvals) / (np.arange(len(pvals)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q); out[order] = np.clip(q, 0, 1)
    return out

def omnibus_and_posthoc(groups, alpha=0.05):
    out = {"omnibus_p": np.nan, "pairs": []}
    # Kruskal–Wallis omnibus
    if sum(len(g) > 0 for g in groups) > 1:
        try:
            _, p_omni = stats.kruskal(*groups)
            out["omnibus_p"] = p_omni
        except ValueError:
            pass
    # Pairwise MWU
    idxs, pvals = [], []
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            if len(groups[i]) and len(groups[j]):
                p = _mw_u(groups[i], groups[j])
                idxs.append((i, j)); pvals.append(p)
    # Adjust and collect significant pairs
    if pvals:
        vals = _bh(pvals)
        for (i, j), v in zip(idxs, vals):
            if v < alpha:
                stars = "***" if v < 0.001 else "**" if v < 0.01 else "*"
                out["pairs"].append({"i": i, "j": j, "val": float(v), "stars": stars})
    return out

def draw_sig_stars(ax, sig_pairs, positions, offset=0.08):
    if not sig_pairs:
        return
    xmin, xmax = ax.get_xlim()
    for level, s in enumerate(sig_pairs, start=1):
        y1, y2 = positions[s["i"]], positions[s["j"]]
        bar_x = xmax + offset*level*(xmax - xmin)
        ax.plot([bar_x, bar_x], [y1, y2], lw=1.2, c='k', clip_on=False)
        ax.plot([bar_x, bar_x+0.015*(xmax-xmin)], [y1, y1], lw=1.2, c='k', clip_on=False)
        ax.plot([bar_x, bar_x+0.015*(xmax-xmin)], [y2, y2], lw=1.2, c='k', clip_on=False)
        ax.text(bar_x+0.02*(xmax-xmin), (y1+y2)/2, s["stars"],
                ha='left', va='center', fontsize=12, color='k', clip_on=False)

# --- Plotting function ---
def plot_box_by_ps(ax, df_fac, value_col, title, xlab,
                  highlight_band=None, vline=None, symlog=False):
    avail_ps = [ps for ps in power_sources if ps in df_fac["Power Source"].unique()]
    if not avail_ps:
        ax.text(0.5,0.5,f"No {title} data",ha="center",va="center",transform=ax.transAxes)
        return
    positions = [i*1.3 for i in range(len(avail_ps))]
    groups = [df_fac.loc[df_fac["Power Source"]==ps, value_col].to_numpy() for ps in avail_ps]

    # Reference shading
    if highlight_band:
        ax.axvspan(*highlight_band, facecolor="lightgray", alpha=0.5, zorder=-5)
    if vline:
        for v in np.atleast_1d(vline):
            ax.axvline(v, color="black", linestyle="--", linewidth=1.5, zorder=-4)

    bp = ax.boxplot(
        groups, vert=False, positions=positions, widths=1,
        patch_artist=True, showmeans=True,
        meanprops={"marker":"D","markerfacecolor":"black","markeredgecolor":"black","markersize":6},
        boxprops={"facecolor":"#CCCCCC","edgecolor":"black"},
        medianprops={"color":"#D17C4A","linewidth":2},
        whiskerprops={"color":"black","linewidth":1.2},
        capprops={"color":"black","linewidth":1.2}
    )
    for patch, ps in zip(bp['boxes'], avail_ps):
        patch.set_facecolor(power_colors.get(ps, "#CCCCCC"))

    # y-axis labels with n
    labels = [f"{ps.replace(' - ', ' ')} (n={len(g)})" for ps,g in zip(avail_ps,groups)]
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=11)

    ax.invert_yaxis()
    ax.set_xlabel(xlab, fontsize=12)
    ax.set_title(title, fontsize=13, pad=8)
    if symlog:
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks([0,1,10]); ax.set_xticklabels(["0","1","10"])
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#BEBEBE")

    # Stats + stars
    res = omnibus_and_posthoc(groups)
    if not np.isnan(res["omnibus_p"]):
        ax.set_title(f"{title}\nKruskal p={res['omnibus_p']:.3f}", fontsize=12)
    if res["pairs"]:
        draw_sig_stars(ax, res["pairs"], positions)

# --- Build figure ---
fig, axes = plt.subplots(2,2,figsize=(16,12),dpi=400)
fig.subplots_adjust(wspace=0.4,hspace=0.35,left=0.2,right=0.95,top=0.95,bottom=0.10)

plot_box_by_ps(axes[0,0], saifi_fac_ps, "SAIFI_med",
               "Outage incidence by power source","Outage Incidence (Count/Day)", symlog=True)
plot_box_by_ps(axes[0,1], saidi_fac_ps, "SAIDI_med",
               "Outage duration by power source","Outage Duration (Hours/Day)", symlog=True)
plot_box_by_ps(axes[1,0], volt_fac_ps, "volt_med",
               "Voltage by power source","Median Voltage (V)", highlight_band=[230*0.90,230*1.10], vline=230)
plot_box_by_ps(axes[1,1], freq_fac_ps, "freq_med",
               "Frequency by power source","Median Frequency (Hz)", highlight_band=[50*0.95,50*1.05], vline=50)

handles = [mpatches.Patch(color=power_colors[ps], label=ps) for ps in power_sources]
fig.legend(handles=handles,loc="lower center",ncol=3,
           bbox_to_anchor=(0.5,-0.02),fontsize=13.2)

plt.show()

