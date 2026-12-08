

import pandas as pd
from pathlib import Path

# Step 1: Load Dataset
BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "dataset" / "weatherHistory.csv"

df = pd.read_csv(file_path)

print("Original Dataset:", df.shape)

# Step 2: Select Required Columns
df = df[
    [
        "Temperature (C)",
        "Wind Speed (km/h)",
        "Humidity",
        "Precip Type",
        "Visibility (km)"
    ]
].copy()

print("\nSelected Columns:")
print(df.head())

# Step 3: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Handle Missing Values
df["Precip Type"] = df["Precip Type"].fillna("Unknown")

# Step 5: Remove Missing Target Values
df = df.dropna(subset=["Visibility (km)"])

# Step 6: Remove Duplicate Records
print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

# Step 7: Check Data Types
print("\nData Types:")
print(df.dtypes)

# Step 8: Check Final Dataset
print("\nFinal Dataset Shape:", df.shape)

print("\nFinal Missing Values:")
print(df.isnull().sum())

# Step 9: Save Cleaned Dataset
output_path = BASE_DIR / "dataset" / "cleaned_weather.csv"

df.to_csv(output_path, index=False)

print("\nData Cleaning Completed Successfully!")
print("Cleaned Dataset Saved:", output_path)
