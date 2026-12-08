
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Load Cleaned Dataset
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "dataset" / "cleaned_weather.csv"
)

print("EDA Started Successfully")
print(df.head())

# 2. Dataset Information
print("\nDataset Information")
print(df.info())

# 3. Statistical Analysis
print("\nStatistical Summary")
print(df.describe())

# 4. Visibility Distribution
plt.figure(figsize=(8, 5))
sns.histplot(
    df["Visibility (km)"],
    bins=30,
    kde=True
)
plt.title("Visibility Distribution")
plt.xlabel("Visibility (km)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 5. Temperature vs Visibility
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Temperature (C)",
    y="Visibility (km)",
    alpha=0.3
)
plt.title("Temperature vs Visibility")
plt.tight_layout()
plt.show()

# 6. Humidity vs Visibility
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Humidity",
    y="Visibility (km)",
    alpha=0.3
)
plt.title("Humidity vs Visibility")
plt.tight_layout()
plt.show()

# 7. Wind Speed vs Visibility
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Wind Speed (km/h)",
    y="Visibility (km)",
    alpha=0.3
)
plt.title("Wind Speed vs Visibility")
plt.tight_layout()
plt.show()

# 8. Correlation Heatmap
numeric_df = df.select_dtypes(
    include="number"
)

plt.figure(figsize=(8, 6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Weather Features Correlation")
plt.tight_layout()
plt.show()

# 9. Precipitation Analysis
plt.figure(figsize=(7, 5))
sns.boxplot(
    data=df,
    x="Precip Type",
    y="Visibility (km)"
)
plt.title("Precipitation Type vs Visibility")
plt.tight_layout()
plt.show()

print("\nEDA Completed Successfully!")
