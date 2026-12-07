"""
Lluvia en el punto de la chacra, desde Open-Meteo (gratis, sin clave).

Nuestro modelo no predice lluvia (la competencia solo tiene RH, T, U y V), así que esta es la única variable del
producto que NO sale del modelo: se usa para no recomendar fumigar si va a llover y para no regar si ya llueve.
Es una sola llamada a la API por chacra y se guarda en caché una hora.
"""
import numpy as np
import pandas as pd
import requests

API = 'https://api.open-meteo.com/v1/forecast'


def lluvia_punto(lat, lon, past_hours=48, forecast_hours=102):
    """DataFrame con 'hora' (Lima), 'lluvia_mm' (mm en esa hora) y 'prob_lluvia' (%, puede venir vacía)."""
    r = requests.get(API, params=dict(latitude=lat, longitude=lon, hourly='precipitation,precipitation_probability',
                                      timezone='GMT', past_hours=past_hours, forecast_hours=forecast_hours), timeout=30)
    r.raise_for_status()
    h = r.json()['hourly']
    df = pd.DataFrame({'hora': pd.to_datetime(h['time']) - pd.Timedelta(hours=5),
                       'lluvia_mm': np.array(h.get('precipitation') or [np.nan] * len(h['time']), dtype=float),
                       'prob_lluvia': np.array([np.nan if v is None else v for v in
                                                (h.get('precipitation_probability') or [None] * len(h['time']))], dtype=float)})
    return df


def lluvia_puntos(puntos, past_hours=48, forecast_hours=102):
    """Lluvia de varios puntos en UNA llamada a la API. puntos: {nombre: (lat, lon)} → {nombre: DataFrame}."""
    nombres = list(puntos)
    r = requests.get(API, params=dict(latitude=','.join(str(puntos[n][0]) for n in nombres),
                                      longitude=','.join(str(puntos[n][1]) for n in nombres),
                                      hourly='precipitation,precipitation_probability', timezone='GMT',
                                      past_hours=past_hours, forecast_hours=forecast_hours), timeout=60)
    r.raise_for_status()
    js = r.json(); js = js if isinstance(js, list) else [js]
    out = {}
    for n, j in zip(nombres, js):
        h = j['hourly']
        out[n] = pd.DataFrame({'hora': pd.to_datetime(h['time']) - pd.Timedelta(hours=5),
                               'lluvia_mm': np.array(h.get('precipitation') or [np.nan] * len(h['time']), dtype=float),
                               'prob_lluvia': np.array([np.nan if v is None else v for v in
                                                        (h.get('precipitation_probability') or [None] * len(h['time']))], dtype=float)})
    return out
