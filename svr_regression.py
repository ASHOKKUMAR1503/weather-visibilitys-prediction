
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "dataset" / "cleaned_weather.csv")

# Input and output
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

# SVR Model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("regression", SVR(kernel="rbf", C=10, epsilon=0.1))
])

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("SUPPORT VECTOR REGRESSION RESULTS")
print("---------------------------------")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Actual vs Predicted
result = pd.DataFrame({
    "Actual Visibility": y_test.values[:10],
    "Predicted Visibility": y_pred[:10]
})

print("\nPrediction Results:")
print(result)

# Plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("Actual Visibility (km)")
plt.ylabel("Predicted Visibility (km)")
plt.title("SVR - Actual vs Predicted")
plt.show()
