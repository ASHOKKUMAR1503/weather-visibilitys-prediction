
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split

# Step 1: Load Cleaned Dataset
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "dataset" / "cleaned_weather.csv"
)

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# Step 2: Select Input Features
X = df[
    [
        "Temperature (C)",
        "Wind Speed (km/h)",
        "Humidity",
        "Precip Type"
    ]
]

# Step 3: Select Output Target
Y = df["Visibility (km)"]

print("\nInput Features:")
print(X.head())

print("\nOutput Target:")
print(Y.head())

# Step 4: Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    random_state=42
)

# Step 5: Display Split Information
print("\n========== DATA SPLITTING ==========")

print("Total Records:", len(df))

print("Training Input:", X_train.shape)
print("Testing Input:", X_test.shape)

print("Training Output:", Y_train.shape)
print("Testing Output:", Y_test.shape)

print("\nFeature Selection Completed!")
