
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load Dataset
BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "dataset" / "cleaned_weather.csv"
)

# 2. Select Input and Output
X = df[
    [
        "Temperature (C)",
        "Wind Speed (km/h)",
        "Humidity",
        "Precip Type"
    ]
]

y = df["Visibility (km)"]

# 3. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# 4. Preprocessing
preprocessor = ColumnTransformer([
    (
        "num",
        StandardScaler(),
        [
            "Temperature (C)",
            "Wind Speed (km/h)",
            "Humidity"
        ]
    ),
    (
        "cat",
        OneHotEncoder(handle_unknown="ignore"),
        ["Precip Type"]
    )
])

# 5. Create KNN Model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("regression", KNeighborsRegressor(
        n_neighbors=5,
        weights="uniform"
    ))
])

# 6. Train Model
model.fit(X_train, y_train)

print("KNN Regression Training Completed!")

# 7. Prediction
y_pred = model.predict(X_test)

# 8. Evaluation
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nKNN REGRESSION RESULTS")

print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# 9. Actual vs Predicted
comparison = pd.DataFrame({
    "Actual Visibility": y_test.values[:10],
    "Predicted Visibility": y_pred[:10]
})

print("\nACTUAL VS PREDICTED")
print(comparison)

# 10. Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.4
)

plt.xlabel("Actual Visibility (km)")
plt.ylabel("Predicted Visibility (km)")
plt.title("KNN - Actual vs Predicted")

plt.tight_layout()
plt.show()

print("\nKNN Regression Completed Successfully!")