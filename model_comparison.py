
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "dataset" / "cleaned_weather.csv")

# Features and target
features = [
    "Temperature (C)",
    "Wind Speed (km/h)",
    "Humidity",
    "Precip Type"
]

X = df[features]
y = df["Visibility (km)"]

# Split dataset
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

# Five algorithms
models = {
    "Linear Regression": LinearRegression(),

    "KNN Regression": KNeighborsRegressor(
        n_neighbors=5
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=15,
        random_state=42
    ),

    "SVR": SVR(
        kernel="rbf",
        C=10,
        epsilon=0.1
    )
}

results = []

# Train and evaluate
for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("regression", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Algorithm": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

# Comparison table
result_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")
print(result_df.round(4).to_string(index=False))

# Save results
result_df.to_csv(
    BASE_DIR / "model_comparison_results.csv",
    index=False
)

# Find best model based on lowest RMSE
best_model = result_df.loc[result_df["RMSE"].idxmin()]

print("\n===== BEST MODEL =====")
print("Algorithm:", best_model["Algorithm"])
print("RMSE:", round(best_model["RMSE"], 4))
print("R2 Score:", round(best_model["R2 Score"], 4))

# RMSE comparison chart
plt.figure(figsize=(10, 5))
plt.bar(result_df["Algorithm"], result_df["RMSE"])
plt.title("RMSE Comparison of 5 Algorithms")
plt.xlabel("Algorithms")
plt.ylabel("RMSE")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# R2 comparison chart
plt.figure(figsize=(10, 5))
plt.bar(result_df["Algorithm"], result_df["R2 Score"])
plt.title("R2 Score Comparison of 5 Algorithms")
plt.xlabel("Algorithms")
plt.ylabel("R2 Score")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()
