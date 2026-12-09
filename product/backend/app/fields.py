import numpy as np


def vapor_pressure_deficit(prediction: np.ndarray) -> np.ndarray:
    """FAO-56: T en kelvin, RH en porcentaje; resultado en kPa."""
    rh = prediction[..., 0]
    t = prediction[..., 1] - 273.15
    if not np.isfinite(rh).all() or not np.isfinite(t).all() or np.any((rh < 0) | (rh > 100)) or np.any(t <= -237.3):
        raise ValueError("T o RH fuera del dominio válido para VPD.")
    return 0.6108 * np.exp(17.27 * t / (t + 237.3)) * (1 - rh / 100)


def select_weather_field(prediction: np.ndarray, variable: str) -> tuple[np.ndarray, str, np.ndarray | None]:
    """Select a display field without changing the model grid or its row orientation."""
    if prediction.ndim != 3 or prediction.shape[-1] != 4 or not np.isfinite(prediction).all():
        raise ValueError("Campo esperado finito con shape (70,35,4), orden RH/T/U/V.")
    if prediction.shape[:2] != (70, 35):
        raise ValueError("La salida meteorológica debe permanecer en la grilla 70×35 del modelo.")
    if variable == "VPD":
        return vapor_pressure_deficit(prediction), "kPa", None
    if variable == "wind_speed":
        u, v = prediction[..., 2], prediction[..., 3]
        speed = np.hypot(u, v)
        # U/V son componentes de movimiento hacia este/norte; rumbo clockwise desde norte.
        bearing_to = (np.degrees(np.arctan2(u, v)) + 360) % 360
        bearing_to[speed < 0.1] = -1
        return speed, "m/s", bearing_to
    channels = {"RH": (0, "%"), "T": (1, "°C"), "U": (2, "m/s"), "V": (3, "m/s")}
    if variable not in channels:
        raise ValueError(f"Variable no admitida: {variable}")
    index, unit = channels[variable]
    field = prediction[..., index] - 273.15 if variable == "T" else prediction[..., index]
    return field, unit, None
