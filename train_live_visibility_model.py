import joblib
import pandas as pd
import requests
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
TRAINING_LOCATIONS = {
    "Salem": (11.6643, 78.1460),
    "Chennai": (13.0827, 80.2707),
    "London": (51.5072, -0.1276),
    "New York": (40.7128, -74.0060),
    "Cairo": (30.0444, 31.2357),
    "Sydney": (-33.8688, 151.2093),
    "Toronto": (43.6532, -79.3832),
    "Singapore": (1.3521, 103.8198),
    "Nairobi": (-1.2921, 36.8219)
}
NUMERIC_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "cloud_cover",
    "pressure_msl",
    "latitude",
    "longitude",
    "month"
]
CATEGORICAL_FEATURES = ["weather_code"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "visibility_km"


def fetch_location_history(name: str, latitude: float, longitude: float) -> pd.DataFrame:
    response = requests.get(
        ARCHIVE_URL,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
            "hourly": (
                "temperature_2m,relative_humidity_2m,precipitation,"
                "weather_code,wind_speed_10m,visibility,cloud_cover,pressure_msl"
            ),
            "timezone": "auto"
        },
        timeout=45
    )
    response.raise_for_status()
    hourly = response.json().get("hourly")
    if not hourly or not hourly.get("time"):
        raise ValueError(f"Historical weather data is empty for {name}.")

    frame = pd.DataFrame(hourly)
    frame["latitude"] = latitude
    frame["longitude"] = longitude
    frame["location"] = name
    return frame


def build_training_data() -> pd.DataFrame:
    frames = [
        fetch_location_history(name, latitude, longitude)
        for name, (latitude, longitude) in TRAINING_LOCATIONS.items()
    ]
    data = pd.concat(frames, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["time"])
    data["month"] = data["timestamp"].dt.month
    data["weather_code"] = pd.to_numeric(
        data["weather_code"], errors="coerce"
    ).astype("Int64")
    data[TARGET] = pd.to_numeric(data["visibility"], errors="coerce") / 1000
    data = data.dropna(subset=FEATURES + [TARGET])
    data["weather_code"] = data["weather_code"].astype(int).astype(str)
    if data.empty:
        raise ValueError("No complete historical weather rows were returned.")
    return data


def build_model() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC_FEATURES),
        (
            "weather_code",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORICAL_FEATURES
        )
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        (
            "regression",
            HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=42
            )
        )
    ])


def build_regional_model() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC_FEATURES),
        (
            "weather_code",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORICAL_FEATURES
        )
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        (
            "regression",
            RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=42
            )
        )
    ])


def main() -> None:
    data = build_training_data()
    train_mask = data["timestamp"] < pd.Timestamp("2025-10-01")
    training = data.loc[train_mask]
    testing = data.loc[~train_mask]
    if training.empty or testing.empty:
        raise ValueError("The historical data cannot be split for validation.")

    model = build_model()
    model.fit(training[FEATURES], training[TARGET])
    predictions = model.predict(testing[FEATURES])
    mae = mean_absolute_error(testing[TARGET], predictions)
    rmse = mean_squared_error(testing[TARGET], predictions) ** 0.5

    regional_models = {}
    regional_mae = {}
    for location in TRAINING_LOCATIONS:
        location_training = training.loc[training["location"] == location]
        location_testing = testing.loc[testing["location"] == location]
        if location_training.empty or location_testing.empty:
            raise ValueError(f"Not enough historical data to train for {location}.")
        regional_model = build_regional_model()
        regional_model.fit(
            location_training[FEATURES],
            location_training[TARGET]
        )
        regional_predictions = regional_model.predict(
            location_testing[FEATURES]
        )
        regional_models[location] = regional_model
        regional_mae[location] = float(
            mean_absolute_error(
                location_testing[TARGET],
                regional_predictions
            )
        )

    baseline = joblib.load(MODELS_DIR / "best_weather_model.pkl")
    snow_codes = {71, 73, 75, 77, 85, 86}
    rain_codes = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82}
    baseline_input = pd.DataFrame({
        "Temperature (C)": testing["temperature_2m"],
        "Wind Speed (km/h)": testing["wind_speed_10m"],
        "Humidity": testing["relative_humidity_2m"] / 100,
        "Precip Type": [
            "snow" if code in snow_codes
            else "rain" if code in rain_codes or precipitation > 0
            else "Unknown"
            for code, precipitation in zip(
                testing["weather_code"].astype(int),
                testing["precipitation"]
            )
        ]
    })
    baseline_predictions = baseline.predict(baseline_input)
    baseline_mae = mean_absolute_error(testing[TARGET], baseline_predictions)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({
        "global_model": model,
        "regional_models": regional_models,
        "training_locations": TRAINING_LOCATIONS
    }, MODELS_DIR / "live_visibility_model.pkl")
    joblib.dump({
        "algorithm": "HistGradientBoostingRegressor",
        "training_locations": len(TRAINING_LOCATIONS),
        "training_rows": len(training),
        "validation_rows": len(testing),
        "validation_mae_km": float(mae),
        "validation_rmse_km": float(rmse),
        "regional_validation_mae_km": regional_mae,
        "baseline_validation_mae_km": float(baseline_mae)
    }, MODELS_DIR / "live_visibility_model_info.pkl")

    print(f"Training rows: {len(training)}")
    print(f"Validation rows: {len(testing)}")
    print(f"New model validation MAE: {mae:.2f} km")
    print(f"Previous model validation MAE: {baseline_mae:.2f} km")
    print("Saved models/live_visibility_model.pkl")


if __name__ == "__main__":
    main()
