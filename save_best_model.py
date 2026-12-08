
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

from sklearn.metrics import mean_squared_error, r2_score

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(BASE_DIR / "dataset" / "cleaned_weather.csv")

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

# Models
models = {
    "Linear Regression": LinearRegression(),
    "KNN Regression": KNeighborsRegressor(n_neighbors=5),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=15,
        random_state=42
    ),
    "SVR": SVR(kernel="rbf", C=10, epsilon=0.1)
}

best_model = None
best_name = None
best_rmse = float("inf")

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
        best_model = pipeline
        best_name = name

# Create models folder
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)

# Save best model
model_path = models_dir / "best_weather_model.pkl"

joblib.dump(best_model, model_path)

# Save model information
model_info = {
    "algorithm": best_name,
    "rmse": best_rmse
}

joblib.dump(model_info, models_dir / "model_info.pkl")

print("\n===== BEST MODEL SAVED =====")
print("Algorithm:", best_name)
print("RMSE:", round(best_rmse, 4))
print("Saved location:", model_path)
