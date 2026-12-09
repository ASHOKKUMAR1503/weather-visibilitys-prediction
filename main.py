
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from datetime import date, datetime, timedelta
import joblib
import pandas as pd
from pathlib import Path
import re
import math
import requests
import threading
import time

# Project path
BASE_DIR = Path(__file__).resolve().parent

# Create FastAPI app - only once
app = FastAPI(
    title="Weather Visibility Prediction API",
    description="Machine Learning based Weather Visibility Prediction",
    version="1.0"
)

app.mount(
    "/assets",
    StaticFiles(directory=BASE_DIR / "frontend"),
    name="assets"
)

# Load ML model
MODEL_PATH = BASE_DIR / "models" / "deploy_weather_model.pkl"
model = joblib.load(MODEL_PATH)
MODEL_INFO_PATH = BASE_DIR / "models" / "deploy_weather_model_info.pkl"
model_info = joblib.load(MODEL_INFO_PATH)
LIVE_MODEL_PATH = BASE_DIR / "models" / "deploy_live_visibility_model.pkl"
live_model_bundle = joblib.load(LIVE_MODEL_PATH)

PHOTON_URL = "https://photon.komoot.io/api/"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_nominatim_lock = threading.Lock()
_last_nominatim_request = 0.0
_forecast_cache = {}
_forecast_cache_lock = threading.Lock()
_FORECAST_CACHE_TTL_SECONDS = 600
_FORECAST_CACHE_MAX_ENTRIES = 32
PLACE_TYPES = {
    "city",
    "town",
    "village",
    "hamlet",
    "suburb",
    "neighbourhood",
    "quarter",
    "locality",
    "country",
    "state",
    "county"
}
WEATHER_CONDITIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    56: "Freezing drizzle",
    57: "Heavy freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Rain showers",
    81: "Rain showers",
    82: "Heavy rain showers",
    85: "Snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Thunderstorm with hail"
}

# Input data
class WeatherInput(BaseModel):
    temperature: float
    wind_speed: float = Field(..., ge=0)
    humidity: float = Field(..., ge=0, le=1)
    precip_type: str

def search_photon(query: str, limit: int = 50) -> list:
    response = requests.get(
        PHOTON_URL,
        params={
            "q": query,
            "limit": limit,
            "lang": "en"
        },
        headers={"User-Agent": "WeatherVisibilityPrediction/1.0"},
        timeout=10
    )
    response.raise_for_status()
    return response.json().get("features") or []

def search_nominatim(query: str, limit: int = 5) -> list:
    global _last_nominatim_request
    with _nominatim_lock:
        wait_time = 1 - (time.monotonic() - _last_nominatim_request)
        if wait_time > 0:
            time.sleep(wait_time)
        _last_nominatim_request = time.monotonic()
        response = requests.get(
            NOMINATIM_URL,
            params={
                "q": query,
                "format": "jsonv2",
                "addressdetails": 1,
                "limit": limit
            },
            headers={
                "User-Agent": "WeatherVisibilityPrediction/1.0 (local weather forecast app)"
            },
            timeout=10
        )
    response.raise_for_status()
    results = response.json()
    query_words = {
        word for word in re.findall(r"[a-z0-9]+", query.casefold())
        if len(word) > 1
    }

    locations = []
    for result in results:
        name = result.get("name")
        result_type = result.get("type")
        latitude = result.get("lat")
        longitude = result.get("lon")
        if (
            not name
            or result_type not in PLACE_TYPES
            or latitude is None
            or longitude is None
        ):
            continue

        result_words = set(
            re.findall(
                r"[a-z0-9]+",
                f"{name} {result.get('display_name', '')}".casefold()
            )
        )
        if query_words and len(query_words & result_words) / len(query_words) < 0.6:
            continue

        locations.append({
            "name": name,
            "latitude": float(latitude),
            "longitude": float(longitude)
        })
    return locations

def suggestion_matches_query(query: str, label: str) -> bool:
    query_parts = query.casefold().split(",", 1)
    place_words = set(re.findall(r"[a-z0-9]+", label.split(",", 1)[0].casefold()))
    label_words = set(re.findall(r"[a-z0-9]+", label.casefold()))
    place_query_words = set(re.findall(r"[a-z0-9]+", query_parts[0]))
    if not place_query_words or not place_words:
        return False
    if not all(
        any(label_word.startswith(word) for label_word in place_words)
        for word in place_query_words
    ):
        return False

    context_words = set()
    if len(query_parts) > 1:
        context_words = set(re.findall(r"[a-z0-9]+", query_parts[1]))
    if not context_words:
        return True

    state_codes = (
        "al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma "
        "mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn "
        "tx ut vt va wa wv wi wy"
    ).split()
    state_names = (
        "alabama alaska arizona arkansas california colorado connecticut "
        "delaware florida georgia hawaii idaho illinois indiana iowa kansas "
        "kentucky louisiana maine maryland massachusetts michigan minnesota "
        "mississippi missouri montana nebraska nevada new_hampshire new_jersey "
        "new_mexico new_york north_carolina north_dakota ohio oklahoma oregon "
        "pennsylvania rhode_island south_carolina south_dakota tennessee "
        "texas utah vermont virginia washington west_virginia wisconsin wyoming"
    ).split()
    aliases = {
        code: tuple(name.split("_"))
        for code, name in zip(state_codes, state_names)
    }
    aliases.update({
        "us": ("united", "states"),
        "usa": ("united", "states"),
        "uk": ("united", "kingdom"),
        "uae": ("united", "arab", "emirates")
    })
    expanded_words = {
        alias_word
        for word in context_words
        for alias_word in aliases.get(word, (word,))
    }
    return expanded_words.issubset(label_words)

def select_live_visibility_model(latitude: float, longitude: float):
    return live_model_bundle["global_model"], "Global HistGradientBoosting"

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "frontend" / "index.html")

@app.get("/health")
def health():
    return {
        "message": "Weather Visibility Prediction API is running"
    }

# Prediction API
@app.post("/predict")
def predict_weather(data: WeatherInput):

    input_data = pd.DataFrame([{
        "Temperature (C)": data.temperature,
        "Wind Speed (km/h)": data.wind_speed,
        "Humidity": data.humidity,
        "Precip Type": data.precip_type
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_visibility_km": round(float(prediction), 2),
        "unit": "km",
        "best_algorithm": model_info.get("algorithm", "Saved model")
    }

@app.get("/city-suggestions")
def city_suggestions(query: str = Query(..., min_length=1, max_length=100)):
    query = query.strip()
    if not query:
        return {"suggestions": []}

    search_term = query.split(",", 1)[0].strip()
    if not search_term:
        return {"suggestions": []}
    if len(search_term) < 2:
        return {"suggestions": []}

    provider_errors = []
    locations = []
    photon_features = []
    suggestions = []
    try:
        response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": search_term,
                "count": 50,
                "language": "en",
                "format": "json"
            },
            timeout=10
        )
        response.raise_for_status()
        locations = response.json().get("results") or []
    except requests.RequestException as exc:
        provider_errors.append(f"Open-Meteo: {exc}")

    try:
        photon_features = search_photon(search_term)
    except requests.RequestException as exc:
        provider_errors.append(f"Photon: {exc}")

    seen = set()
    for location in locations:
        name = location.get("name")
        latitude = location.get("latitude")
        longitude = location.get("longitude")
        if (
            not name
            or location.get("feature_code") == "AIRP"
            or latitude is None
            or longitude is None
        ):
            continue
        label = ", ".join(
            dict.fromkeys(
                part for part in (
                    name,
                    location.get("admin3"),
                    location.get("admin2"),
                    location.get("admin1"),
                    location.get("country")
                )
                if part
            )
        )
        if not suggestion_matches_query(query, label):
            continue
        key = (name.casefold(), label.casefold())
        if key in seen:
            continue
        suggestions.append({
            "name": name,
            "label": label,
            "query": label,
            "latitude": latitude,
            "longitude": longitude,
            "type": "country" if location.get("feature_code") == "PCLI" else "place"
        })
        seen.add(key)

    for feature in photon_features:
        properties = feature.get("properties") or {}
        coordinates = (feature.get("geometry") or {}).get("coordinates") or []
        name = properties.get("name")
        if (
            properties.get("osm_key") != "place"
            or properties.get("osm_value") not in PLACE_TYPES
            or not name
            or len(coordinates) != 2
        ):
            continue

        label_parts = []
        for part in (
            name,
            properties.get("city"),
            properties.get("district"),
            properties.get("county"),
            properties.get("state"),
            properties.get("country")
        ):
            if part and part.casefold() not in {
                existing.casefold() for existing in label_parts
            }:
                label_parts.append(part)
        label = ", ".join(label_parts)
        if not suggestion_matches_query(query, label):
            continue
        key = (name.lower(), label.lower())
        if key in seen:
            continue

        suggestions.append({
            "name": name,
            "label": label,
            "query": label,
            "latitude": coordinates[1],
            "longitude": coordinates[0],
            "type": properties.get("osm_value", "place")
        })
        seen.add(key)

    if provider_errors and not suggestions:
        raise HTTPException(
            status_code=502,
            detail=f"Place search service is unavailable: {'; '.join(provider_errors)}"
        )

    place_priority = {
        "city": 0,
        "town": 1,
        "village": 2,
        "hamlet": 3,
        "locality": 4,
        "suburb": 5,
        "neighbourhood": 5,
        "quarter": 5,
        "county": 6,
        "state": 7,
        "country": 8
    }
    suggestions.sort(key=lambda item: (
        item["name"].casefold() != search_term.casefold(),
        not item["label"].casefold().endswith("india"),
        place_priority.get(item.get("type"), 6),
        item["label"].casefold()
    ))
    return {"suggestions": suggestions[:50]}

def _wttr_weather_code(description: str) -> int:
    condition = description.casefold()
    if "thunder" in condition:
        return 95
    if any(term in condition for term in ("snow", "sleet", "ice pellet")):
        return 71
    if any(term in condition for term in ("fog", "mist", "haze", "smok")):
        return 45
    if "drizzle" in condition:
        return 51
    if "shower" in condition:
        return 80
    if "rain" in condition:
        return 61
    if "overcast" in condition:
        return 3
    if "cloud" in condition:
        return 2
    if "sun" in condition or "clear" in condition:
        return 0
    return 3


def _fetch_wttr_weather(latitude: float, longitude: float) -> dict:
    response = requests.get(
        f"https://wttr.in/{latitude},{longitude}",
        params={"format": "j1"},
        headers={"User-Agent": "WeatherVisibilityPrediction/1.0"},
        timeout=10
    )
    response.raise_for_status()
    payload = response.json()
    try:
        current = payload["current_condition"][0]
        local_date = payload["weather"][0]["date"]
        observation_time = current["observation_time"]
        description = current["weatherDesc"][0]["value"].strip()
        local_time = datetime.strptime(
            f"{local_date} {observation_time}",
            "%Y-%m-%d %I:%M %p"
        ).isoformat()
        normalized_current = {
            "temperature_2m": float(current["temp_C"]),
            "relative_humidity_2m": float(current["humidity"]),
            "precipitation": float(current["precipMM"]),
            "weather_code": _wttr_weather_code(description),
            "wind_speed_10m": float(current["windspeedKmph"]),
            "visibility": float(current["visibility"]) * 1000,
            "cloud_cover": float(current["cloudcover"]),
            "pressure_msl": float(current["pressure"]),
            "time": local_time
        }
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Fallback weather service returned incomplete conditions."
        ) from exc

    return {
        "current": normalized_current,
        "timezone": None,
        "condition_description": description
    }


def _metno_weather_code(symbol_code: str) -> int:
    condition = re.sub(
        r"_(day|night|polartwilight)$",
        "",
        symbol_code.casefold()
    )
    if "thunder" in condition:
        return 95
    if "snow" in condition or "sleet" in condition:
        return 71
    if "fog" in condition:
        return 45
    if "rain" in condition:
        return 61
    if "overcast" in condition:
        return 3
    if "cloud" in condition:
        return 2
    if "fair" in condition:
        return 1
    if "clear" in condition:
        return 0
    return 3


def _calculate_sun_times(value: date, latitude: float, longitude: float) -> tuple:
    day_of_year = value.timetuple().tm_yday
    lng_hour = longitude / 15.0

    def calculate(is_sunrise: bool) -> str:
        approximate = day_of_year + (
            (6 - lng_hour) / 24 if is_sunrise else (18 - lng_hour) / 24
        )
        mean_anomaly = 0.9856 * approximate - 3.289
        true_longitude = (
            mean_anomaly
            + 1.916 * math.sin(math.radians(mean_anomaly))
            + 0.020 * math.sin(math.radians(2 * mean_anomaly))
            + 282.634
        ) % 360
        right_ascension = (
            math.degrees(
                math.atan(0.91764 * math.tan(math.radians(true_longitude)))
            )
        ) % 360
        right_ascension += (
            90 * (math.floor(true_longitude / 90) - math.floor(right_ascension / 90))
        )
        right_ascension /= 15
        declination = math.asin(
            0.39782 * math.sin(math.radians(true_longitude))
        )
        zenith_cosine = math.cos(math.radians(90.833))
        local_hour_angle = math.acos(
            (
                zenith_cosine
                - math.sin(declination) * math.sin(math.radians(latitude))
            )
            / (
                math.cos(declination) * math.cos(math.radians(latitude))
            )
        )
        hour_angle = (
            360 - math.degrees(local_hour_angle)
        ) / 15 if is_sunrise else math.degrees(local_hour_angle) / 15
        local_mean_time = (
            hour_angle
            + right_ascension
            - 0.06571 * approximate
            - 6.622
        )
        utc_hours = (local_mean_time - lng_hour) % 24
        offset_minutes = (
            330
            if 5 <= latitude <= 38 and 68 <= longitude <= 97
            else round(longitude / 15 * 60)
        )
        local_minutes = round(
            (utc_hours * 60 + offset_minutes) % (24 * 60)
        )
        hour, minute = divmod(local_minutes, 60)
        return f"{value.isoformat()}T{hour:02d}:{minute:02d}"

    return calculate(True), calculate(False)


def _fetch_metno_forecast(latitude: float, longitude: float) -> dict:
    response = requests.get(
        "https://api.met.no/weatherapi/locationforecast/2.0/compact",
        params={"lat": latitude, "lon": longitude},
        headers={
            "User-Agent": (
                "WeatherVisibilityPrediction/1.0 "
                "https://github.com/ASHOKKUMAR1503/weather-visibilitys-prediction"
            )
        },
        timeout=10
    )
    response.raise_for_status()
    payload = response.json()
    series = (payload.get("properties") or {}).get("timeseries")
    if not isinstance(series, list) or not series:
        raise ValueError("Alternative forecast provider returned no forecast.")

    daily = {}
    try:
        first_timestamp = datetime.fromisoformat(
            series[0]["time"].replace("Z", "+00:00")
        )
        first_date = first_timestamp.date()
        for item in series:
            observation = datetime.fromisoformat(
                item["time"].replace("Z", "+00:00")
            )
            data = item["data"]
            details = data["instant"]["details"]
            temperature = float(details["air_temperature"])
            wind_speed = float(details["wind_speed"]) * 3.6
            observation_date = observation.date()
            date_key = observation_date.isoformat()
            day = daily.setdefault(date_key, {
                "temperatures": [],
                "daytime_temperatures": [],
                "nighttime_temperatures": [],
                "precipitation": 0.0,
                "has_precipitation": False,
                "wind_speeds": [],
                "conditions": {}
            })
            day["temperatures"].append(temperature)
            day["wind_speeds"].append(wind_speed)
            if 6 <= observation.hour < 18:
                day["daytime_temperatures"].append(temperature)
            else:
                night_date = (
                    observation_date - timedelta(days=1)
                    if observation.hour < 6
                    else observation_date
                )
                night_day = daily.setdefault(night_date.isoformat(), {
                    "temperatures": [],
                    "daytime_temperatures": [],
                    "nighttime_temperatures": [],
                    "precipitation": 0.0,
                    "has_precipitation": False,
                    "wind_speeds": [],
                    "conditions": {}
                })
                night_day["nighttime_temperatures"].append(temperature)

            forecast_period = None
            for period_name in (
                "next_1_hours",
                "next_6_hours",
                "next_12_hours"
            ):
                period = data.get(period_name)
                if period:
                    forecast_period = period
                    break
            if forecast_period:
                period_details = forecast_period.get("details") or {}
                precipitation = period_details.get("precipitation_amount")
                if precipitation is not None:
                    day["precipitation"] += float(precipitation)
                    day["has_precipitation"] = True
                symbol = (
                    (forecast_period.get("summary") or {}).get("symbol_code")
                )
                if symbol:
                    weather_code = _metno_weather_code(symbol)
                    day["conditions"][weather_code] = (
                        day["conditions"].get(weather_code, 0) + 1
                    )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Alternative forecast provider returned invalid data."
        ) from exc

    forecast_days = []
    for day_offset in range(7):
        forecast_date = (first_date + timedelta(days=day_offset)).isoformat()
        values = daily.get(forecast_date)
        if not values or not values["temperatures"]:
            raise ValueError(
                "Alternative forecast provider returned incomplete days."
            )
        weather_code = max(
            values["conditions"],
            key=values["conditions"].get
        ) if values["conditions"] else 3
        daytime_temperatures = values["daytime_temperatures"]
        nighttime_temperatures = values["nighttime_temperatures"]
        sunrise, sunset = _calculate_sun_times(
            date.fromisoformat(forecast_date),
            latitude,
            longitude
        )
        forecast_days.append({
            "date": forecast_date,
            "condition": WEATHER_CONDITIONS.get(
                weather_code,
                "Variable conditions"
            ),
            "day_high_c": round(max(
                daytime_temperatures or values["temperatures"]
            ), 1),
            "night_low_c": round(min(
                nighttime_temperatures or values["temperatures"]
            ), 1),
            "daily_high_c": round(max(values["temperatures"]), 1),
            "daily_low_c": round(min(values["temperatures"]), 1),
            "precipitation_probability_percent": None,
            "precipitation_mm": round(values["precipitation"], 1),
            "wind_speed_max_kmh": round(max(values["wind_speeds"]), 1),
            "sunrise": sunrise,
            "sunset": sunset
        })

    return {
        "timezone": "Asia/Kolkata" if (
            5 <= latitude <= 38 and 68 <= longitude <= 97
        ) else "UTC",
        "source": "MET Norway",
        "days": forecast_days
    }


def _get_cached_forecast(cache_key):
    with _forecast_cache_lock:
        cache_entry = _forecast_cache.get(cache_key)
        if cache_entry is None:
            return None
        cached_at, forecast = cache_entry
        if time.monotonic() - cached_at < _FORECAST_CACHE_TTL_SECONDS:
            return forecast
        del _forecast_cache[cache_key]
    return None


def _store_cached_forecast(cache_key, forecast):
    with _forecast_cache_lock:
        if (
            cache_key not in _forecast_cache
            and len(_forecast_cache) >= _FORECAST_CACHE_MAX_ENTRIES
        ):
            _forecast_cache.pop(next(iter(_forecast_cache)))
        _forecast_cache[cache_key] = (time.monotonic(), forecast)


@app.get("/live-weather")
def live_weather(
    city: str = Query(default="Salem", min_length=1, max_length=100),
    latitude: float | None = Query(default=None, ge=-90, le=90),
    longitude: float | None = Query(default=None, ge=-180, le=180),
    location_name: str | None = Query(default=None, max_length=100)
):
    city = city.strip()
    if not city:
        raise HTTPException(status_code=422, detail="Enter a city name.")
    if (latitude is None) != (longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Latitude and longitude must be provided together."
        )

    location = None
    provider_errors = []
    if latitude is not None and longitude is not None:
        location = {
            "name": location_name or city.split(",", 1)[0].strip(),
            "latitude": latitude,
            "longitude": longitude
        }
    else:
        locations = []
        try:
            location_response = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={
                    "name": city,
                    "count": 1,
                    "language": "en",
                    "format": "json"
                },
                timeout=10
            )
            location_response.raise_for_status()
            locations = location_response.json().get("results") or []
        except requests.RequestException as exc:
            provider_errors.append(f"Open-Meteo: {exc}")

        if locations:
            location = locations[0]
        else:
            search_name = city.split(",", 1)[0].strip().casefold()
            try:
                features = search_photon(city, limit=10)
            except requests.RequestException as exc:
                provider_errors.append(f"Photon: {exc}")
                features = []

            for feature in features:
                properties = feature.get("properties") or {}
                coordinates = (feature.get("geometry") or {}).get("coordinates") or []
                if (
                    properties.get("osm_key") == "place"
                    and properties.get("osm_value") in PLACE_TYPES
                    and properties.get("name", "").casefold() == search_name
                    and len(coordinates) == 2
                ):
                    location = {
                        "name": properties["name"],
                        "latitude": coordinates[1],
                        "longitude": coordinates[0]
                    }
                    break

            if location is None:
                try:
                    nominatim_locations = search_nominatim(city)
                except requests.RequestException as exc:
                    provider_errors.append(f"OpenStreetMap: {exc}")
                    nominatim_locations = []
                if nominatim_locations:
                    location = nominatim_locations[0]

            if location is None:
                if provider_errors:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Live place search is unavailable: {'; '.join(provider_errors)}"
                    )
                raise HTTPException(
                    status_code=404,
                    detail=f"No city or area found for '{city}'."
                )

    try:
        weather_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,precipitation,"
                    "weather_code,wind_speed_10m,visibility,cloud_cover,"
                    "pressure_msl"
                ),
                "timezone": "auto",
                "wind_speed_unit": "kmh"
            },
            timeout=10
        )
        weather_response.raise_for_status()
        weather = weather_response.json()
    except requests.RequestException as open_meteo_error:
        try:
            weather = _fetch_wttr_weather(
                float(location["latitude"]),
                float(location["longitude"])
            )
        except (requests.RequestException, ValueError) as fallback_error:
            raise HTTPException(
                status_code=502,
                detail=(
                    "Live weather services are unavailable. "
                    f"Open-Meteo: {open_meteo_error}; "
                    f"wttr.in: {fallback_error}"
                )
            ) from fallback_error

    current = weather.get("current") or {}
    required_fields = (
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "weather_code",
        "wind_speed_10m",
        "visibility",
        "cloud_cover",
        "pressure_msl",
        "time"
    )
    if any(current.get(field) is None for field in required_fields):
        raise HTTPException(
            status_code=502,
            detail="Live weather service returned incomplete conditions."
        )

    temperature = float(current["temperature_2m"])
    humidity = float(current["relative_humidity_2m"])
    wind_speed = float(current["wind_speed_10m"])
    precipitation = float(current["precipitation"])
    weather_code = int(current["weather_code"])

    snow_codes = {71, 73, 75, 77, 85, 86}
    rain_codes = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82}
    if weather_code in snow_codes:
        precip_type = "snow"
    elif weather_code in rain_codes or precipitation > 0:
        precip_type = "rain"
    else:
        precip_type = "Unknown"

    live_input = pd.DataFrame([{
        "temperature_2m": temperature,
        "relative_humidity_2m": humidity,
        "precipitation": precipitation,
        "weather_code": str(weather_code),
        "wind_speed_10m": wind_speed,
        "cloud_cover": float(current["cloud_cover"]),
        "pressure_msl": float(current["pressure_msl"]),
        "latitude": float(location["latitude"]),
        "longitude": float(location["longitude"]),
        "month": pd.Timestamp(current["time"]).month
    }])
    live_model, live_algorithm = select_live_visibility_model(
        float(location["latitude"]),
        float(location["longitude"])
    )
    prediction = live_model.predict(live_input)[0]
    local_time_value = str(current["time"]).replace(" ", "T")
    if len(local_time_value) == 16:
        local_time_value = f"{local_time_value}:00"
    timezone_value = weather.get("timezone")
    if not timezone_value:
        timezone_value = "Asia/Kolkata" if (
            5 <= float(location["latitude"]) <= 38
            and 68 <= float(location["longitude"]) <= 97
        ) else None

    return {
        "city": location["name"],
        "latitude": round(float(location["latitude"]), 4),
        "longitude": round(float(location["longitude"]), 4),
        "local_time": local_time_value,
        "timezone": timezone_value,
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": round(wind_speed, 2),
        "precip_type": precip_type,
        "precipitation_mm": round(precipitation, 2),
        "cloud_cover_percent": float(current["cloud_cover"]),
        "pressure_hpa": float(current["pressure_msl"]),
        "weather_condition": weather.get("condition_description")
        or WEATHER_CONDITIONS.get(weather_code, "Current conditions"),
        "weather_code": weather_code,
        "api_visibility_km": round(float(current["visibility"]) / 1000, 2),
        "predicted_visibility_km": round(float(prediction), 2),
        "best_algorithm": live_algorithm
    }

@app.get("/forecast")
def weather_forecast(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180)
):
    cache_key = (round(latitude, 4), round(longitude, 4))
    cached_forecast = _get_cached_forecast(cache_key)
    if cached_forecast is not None:
        return cached_forecast

    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "hourly": "temperature_2m",
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,precipitation_sum,"
                    "wind_speed_10m_max,sunrise,sunset"
                ),
                "forecast_days": 8,
                "timezone": "auto",
                "wind_speed_unit": "kmh"
            },
            timeout=10
        )
        response.raise_for_status()
        weather = response.json()
    except requests.RequestException:
        try:
            fallback_forecast = _fetch_metno_forecast(latitude, longitude)
        except (requests.RequestException, ValueError) as fallback_error:
            raise HTTPException(
                status_code=502,
                detail="Seven-day forecast is temporarily unavailable."
            ) from fallback_error
        _store_cached_forecast(cache_key, fallback_forecast)
        return fallback_forecast

    daily = weather.get("daily") or {}
    hourly = weather.get("hourly") or {}
    daily_dates = daily.get("time")
    daily_fields = (
        "weather_code",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_probability_max",
        "precipitation_sum",
        "wind_speed_10m_max",
        "sunrise",
        "sunset"
    )
    hourly_times = hourly.get("time")
    hourly_temperatures = hourly.get("temperature_2m")
    if (
        not isinstance(daily_dates, list)
        or len(daily_dates) != 8
        or any(
            not isinstance(daily.get(field), list)
            or len(daily[field]) != len(daily_dates)
            for field in daily_fields
        )
        or not isinstance(hourly_times, list)
        or not isinstance(hourly_temperatures, list)
        or len(hourly_times) != len(hourly_temperatures)
        or not weather.get("timezone")
    ):
        raise HTTPException(
            status_code=502,
            detail="Live forecast service returned incomplete conditions."
        )

    daytime_temperatures = {}
    nighttime_temperatures = {}
    try:
        for timestamp, temperature in zip(hourly_times, hourly_temperatures):
            if temperature is None:
                continue
            observation = datetime.fromisoformat(timestamp)
            observation_date = observation.date().isoformat()
            if 6 <= observation.hour < 18:
                daytime_temperatures.setdefault(observation_date, []).append(
                    float(temperature)
                )
            else:
                night_date = (
                    observation.date() - timedelta(days=1)
                    if observation.hour < 6
                    else observation.date()
                ).isoformat()
                nighttime_temperatures.setdefault(night_date, []).append(
                    float(temperature)
                )
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Live forecast service returned invalid hourly data."
        ) from exc

    forecast_days = []
    for index, forecast_date in enumerate(daily_dates[:7]):
        values = {
            field: daily[field][index]
            for field in daily_fields
        }
        if any(value is None for value in values.values()):
            raise HTTPException(
                status_code=502,
                detail="Live forecast service returned incomplete daily data."
            )
        try:
            date.fromisoformat(forecast_date)
            daily_high = float(values["temperature_2m_max"])
            daily_low = float(values["temperature_2m_min"])
            day_high = max(
                daytime_temperatures.get(forecast_date, [daily_high])
            )
            night_low = min(
                nighttime_temperatures.get(
                    forecast_date,
                    [daily_low]
                )
            )
            weather_code = int(values["weather_code"])
            forecast_days.append({
                "date": forecast_date,
                "condition": WEATHER_CONDITIONS.get(
                    weather_code,
                    "Variable conditions"
                ),
                "day_high_c": round(day_high, 1),
                "night_low_c": round(night_low, 1),
                "daily_high_c": round(daily_high, 1),
                "daily_low_c": round(daily_low, 1),
                "precipitation_probability_percent": int(
                    values["precipitation_probability_max"]
                ),
                "precipitation_mm": round(
                    float(values["precipitation_sum"]),
                    1
                ),
                "wind_speed_max_kmh": round(
                    float(values["wind_speed_10m_max"]),
                    1
                ),
                "sunrise": values["sunrise"],
                "sunset": values["sunset"]
            })
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Live forecast service returned invalid daily data."
            ) from exc

    forecast_result = {
        "timezone": weather["timezone"],
        "source": "Open-Meteo",
        "days": forecast_days
    }
    _store_cached_forecast(cache_key, forecast_result)
    return forecast_result

@app.get("/history")
def weather_history(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    selected_date: date = Query(..., alias="date")
):
    latest_available_date = date.today() - timedelta(days=5)
    if selected_date < date(1940, 1, 1):
        raise HTTPException(
            status_code=422,
            detail="Historical weather data is available from 1940 onward."
        )
    if selected_date > latest_available_date:
        raise HTTPException(
            status_code=422,
            detail=(
                "Historical data may lag by five days. Choose an end date "
                f"on or before {latest_available_date.isoformat()}."
            )
        )

    daily_fields = (
        "weather_code",
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
        "sunrise",
        "sunset"
    )
    hourly_fields = (
        "temperature_2m",
        "apparent_temperature",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "wind_direction_10m",
        "cloud_cover",
        "pressure_msl",
        "weather_code",
        "visibility",
        "shortwave_radiation"
    )
    try:
        response = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "start_date": selected_date.isoformat(),
                "end_date": selected_date.isoformat(),
                "hourly": ",".join(hourly_fields),
                "daily": ",".join(daily_fields),
                "timezone": "auto",
                "wind_speed_unit": "kmh"
            },
            timeout=20
        )
        response.raise_for_status()
        weather = response.json()
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Historical weather service is unavailable: {exc}"
        ) from exc

    daily = weather.get("daily") or {}
    daily_dates = daily.get("time")
    hourly = weather.get("hourly") or {}
    hourly_times = hourly.get("time")
    if (
        not isinstance(daily_dates, list)
        or daily_dates != [selected_date.isoformat()]
        or any(
            not isinstance(daily.get(field), list)
            or len(daily[field]) != 1
            for field in daily_fields
        )
        or not isinstance(hourly_times, list)
        or not hourly_times
        or any(
            not isinstance(hourly.get(field), list)
            or len(hourly[field]) != len(hourly_times)
            for field in hourly_fields
        )
        or not weather.get("timezone")
    ):
        raise HTTPException(
            status_code=502,
            detail="Historical weather service returned incomplete data."
        )

    def rounded_or_none(value, digits=1):
        return round(float(value), digits) if value is not None else None

    try:
        daily_values = {
            field: daily[field][0]
            for field in daily_fields
        }
        daily_weather_code = daily_values["weather_code"]
        day_summary = {
            "date": selected_date.isoformat(),
            "condition": WEATHER_CONDITIONS.get(
                int(daily_weather_code),
                "Variable conditions"
            ) if daily_weather_code is not None else "Unavailable",
            "temperature_mean_c": rounded_or_none(
                daily_values["temperature_2m_mean"]
            ),
            "temperature_max_c": rounded_or_none(
                daily_values["temperature_2m_max"]
            ),
            "temperature_min_c": rounded_or_none(
                daily_values["temperature_2m_min"]
            ),
            "precipitation_mm": rounded_or_none(
                daily_values["precipitation_sum"]
            ),
            "wind_speed_max_kmh": rounded_or_none(
                daily_values["wind_speed_10m_max"]
            ),
            "sunrise": daily_values["sunrise"],
            "sunset": daily_values["sunset"]
        }

        hourly_records = []
        for index, timestamp in enumerate(hourly_times):
            observation = datetime.fromisoformat(timestamp)
            if observation.date() != selected_date:
                raise ValueError("Hourly record does not match the selected date.")
            weather_code = hourly["weather_code"][index]
            visibility_m = hourly["visibility"][index]
            hourly_records.append({
                "time": timestamp,
                "temperature_c": rounded_or_none(
                    hourly["temperature_2m"][index]
                ),
                "feels_like_c": rounded_or_none(
                    hourly["apparent_temperature"][index]
                ),
                "humidity_percent": rounded_or_none(
                    hourly["relative_humidity_2m"][index],
                    0
                ),
                "precipitation_mm": rounded_or_none(
                    hourly["precipitation"][index]
                ),
                "wind_speed_kmh": rounded_or_none(
                    hourly["wind_speed_10m"][index]
                ),
                "wind_direction_degrees": rounded_or_none(
                    hourly["wind_direction_10m"][index],
                    0
                ),
                "cloud_cover_percent": rounded_or_none(
                    hourly["cloud_cover"][index],
                    0
                ),
                "pressure_hpa": rounded_or_none(
                    hourly["pressure_msl"][index],
                    1
                ),
                "condition": WEATHER_CONDITIONS.get(
                    int(weather_code),
                    "Variable conditions"
                ) if weather_code is not None else "Unavailable",
                "visibility_km": (
                    round(float(visibility_m) / 1000, 2)
                    if visibility_m is not None
                    else None
                ),
                "solar_radiation_wm2": rounded_or_none(
                    hourly["shortwave_radiation"][index],
                    0
                )
            })
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Historical weather service returned invalid hourly data."
        ) from exc

    return {
        "timezone": weather["timezone"],
        "day": day_summary,
        "hours": hourly_records
    }

