import pandas as pd
import numpy as np
import os

# Filenames - ensure these are in your current folder
excel_file = 'Residential-Building-Data-Set.xlsx'
supp_file = 'project_data_real.csv'

# 1. LOAD THE DATA
print("Reading original Excel file...")
# We use read_excel for the .xlsx file. 
# We skip the first 2 rows of headers to get to the raw numbers.
df = pd.read_excel(excel_file, header=None, skiprows=2)

# 2. DEFINE THE IEEE HEADERS (V-1 to V-29 and Lags)
physical_vars = ['V-1', 'V-2', 'V-3', 'V-4', 'V-5', 'V-6', 'V-7', 'V-8']
lag_vars = []
for lag in range(1, 6):
    for v in range(11, 30):
        lag_vars.append(f"V-{v}_Lag{lag}")
output_vars = ['V-9', 'V-10']

# Full column list (Date columns + Physical + Lags + Outputs)
all_cols = ['Year', 'Quarter', 'C_Year', 'C_Quarter'] + physical_vars + lag_vars + output_vars
df.columns = all_cols

# 3. ADD YOUR REQUESTED MATERIAL CATEGORY
df_supp = pd.read_csv(supp_file)
df.insert(5, 'Material_Category', df_supp['material_category'])

# 4. APPLY YOUR SPECIFIC LABELS
rename_map = {
    'V-1': 'Location_Index',
    'V-2': 'Total_Built_up_Area',
    'V-5': 'Estimated_Labor_Cost',
    'V-10': 'Actual_Construction_Cost'
}
df.rename(columns=rename_map, inplace=True)

# 5. CLEAN DATA FOR DNN (Convert strings to numbers and fill gaps)
df = df.apply(pd.to_numeric, errors='coerce')
df = df.fillna(df.mean())

# 6. SAVE
df.to_csv('ieee_residential_project_data.csv', index=False)

print("\n--- DONE ---")
print("File Generated: ieee_residential_project_data.csv")
print("Target Variable (y): 'Actual_Construction_Cost'")
print("Core Input Labels (X): 'Location_Index', 'Material_Category', 'Total_Built_up_Area', 'Estimated_Labor_Cost'")
