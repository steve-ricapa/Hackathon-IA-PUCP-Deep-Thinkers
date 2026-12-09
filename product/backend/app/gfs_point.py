"""GFS puntual independiente del checkpoint IA; no es downscaling."""
from datetime import datetime, timezone
import math
import requests


def get_gfs_point(latitude: float, longitude: float, hours: int = 24) -> dict:
    response = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": latitude, "longitude": longitude,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m",
        "models": "gfs_global", "wind_speed_unit": "ms", "timezone": "GMT", "forecast_hours": hours,
    }, timeout=30)
    response.raise_for_status()
    data = response.json()
    hourly = data["hourly"]
    keys = ("time", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m")
    if not hourly["time"] or any(len(hourly[k]) != len(hourly["time"]) for k in keys):
        raise ValueError("Open-Meteo devolvió series horarias inconsistentes.")
    frames = []
    for timestamp, temperature, humidity, speed, direction in zip(*(hourly[k] for k in keys)):
        if any(x is None or not math.isfinite(x) for x in (temperature, humidity, speed, direction)):
            continue
        angle = math.radians(direction)
        frames.append({"time": timestamp + "Z", "temperature_c": temperature, "relative_humidity_percent": humidity,
                       "wind_speed_ms": speed, "wind_direction_from_deg": direction,
                       "u_ms": -speed * math.sin(angle), "v_ms": -speed * math.cos(angle)})
    if not frames:
        raise ValueError("Open-Meteo no devolvió horas completas.")
    return {"source": "Open-Meteo GFS global", "resolution_km_approx": 27,
            "requested": {"latitude": latitude, "longitude": longitude},
            "returned": {"latitude": data["latitude"], "longitude": data["longitude"]},
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "model_run_time": None, "frames": frames}
