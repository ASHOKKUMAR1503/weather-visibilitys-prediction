
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import mean_squared_error, r2_score

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load the cleaned dataset from the preprocessing output or project root.
data_path = BASE_DIR / "dataset" / "cleaned_weather.csv"
if not data_path.is_file():
    data_path = BASE_DIR / "cleaned_weather.csv"
df = pd.read_csv(data_path)

# Input features
features = [
    "Temperature (C)",
    "Wind Speed (km/h)",
    "Humidity",
    "Precip Type"
]

X = df[features]
y = df["Visibility (km)"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(),
     ["Temperature (C)", "Wind Speed (km/h)", "Humidity"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
     ["Precip Type"])
])

# KNN is close to the Random Forest validation score while keeping the
# deployed artifact small enough for a lightweight web service.
models = {
    "KNN Regression": KNeighborsRegressor(n_neighbors=5)
}

best_model = None
best_name = None
best_rmse = float("inf")
best_r2 = float("-inf")

# Train and find best model
for name, algorithm in models.items():

    print("Training:", name)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("regression", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    if rmse < best_rmse:
        best_rmse = rmse
        best_r2 = r2
        best_model = pipeline
        best_name = name

# Create models folder
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

# Save compact deployment model without overwriting the original model.
model_path = models_dir / "deploy_weather_model.pkl"

joblib.dump(best_model, model_path, compress=3)

# Save model information
model_info = {
    "algorithm": best_name,
    "rmse": best_rmse,
    "r2_score": best_r2
}

joblib.dump(model_info, models_dir / "deploy_weather_model_info.pkl")

print("\n===== COMPACT DEPLOYMENT MODEL SAVED =====")
print("Algorithm:", best_name)
print("RMSE:", round(best_rmse, 4))
print("Saved location:", model_path)
