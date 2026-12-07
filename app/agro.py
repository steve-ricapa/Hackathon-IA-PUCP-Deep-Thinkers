"""
Reglas agronómicas de Chakra 3K: convierten la serie horaria del modelo (T, RH, U, V a 3 km) en un plan
para el agricultor. Funciones puras, sin interfaz, para poder probarlas solas.

Umbrales (referencias de extensión agrícola de uso común):
- Fumigación: viento entre 3 y 15 km/h (menos: aire en calma con inversión térmica y deriva; más: deriva por
  viento), Delta T entre 2 y 8 °C (diferencia entre temperatura y bulbo húmedo: debajo de 2 la gota no se
  seca y escurre; encima de 8 se evapora antes de llegar a la hoja), temperatura entre 5 y 28 °C, de día.
- Heladas: el modelo predice la temperatura del aire a 2 m. La hoja, en noches despejadas, suele estar 1 a 3 °C
  más fría. Cada cultivo se daña desde una temperatura crítica en la planta (papa y maíz −2 °C, quinua −4 °C antes
  de florecer y más sensible en floración); se avisa "helada" si el aire baja a crítica + 2 °C y "riesgo" si baja
  a crítica + 4 °C. Para el cultivo genérico: helada desde 0 °C y riesgo desde 2 °C.
- Riego: la demanda de agua de la atmósfera se mide con el déficit de presión de vapor (DPV, kPa). Regar
  temprano, con poco viento y DPV bajo, pierde menos agua por evaporación. Si viene helada, regar en la
  tarde ayuda: el suelo húmedo guarda y suelta más calor durante la noche.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

UTC_A_LIMA = -5


def hora_local(times_utc):
    return pd.to_datetime(np.asarray(times_utc).astype(str), format='%Y%m%d%H') + pd.Timedelta(hours=UTC_A_LIMA)


def serie_punto(Y, times, i, j, lluvia=None):
    """Serie horaria en un píxel (i = fila desde el sur, j = columna desde el oeste).
    lluvia: DataFrame opcional de lluvia.lluvia_punto() (Open-Meteo); si no hay, las columnas de lluvia quedan vacías."""
    rh, tk, u, v = (Y[:, i, j, k] for k in range(4))
    df = pd.DataFrame({'hora': hora_local(times), 'T': tk - 273.15, 'RH': np.clip(rh, 1, 100),
                       'viento_kmh': np.hypot(u, v) * 3.6,
                       'dir_viento': (np.degrees(np.arctan2(-u, -v)) % 360)})   # de dónde viene, 0 = norte
    df['DPV'] = dpv(df['T'].values, df['RH'].values)
    df['DeltaT'] = df['T'] - bulbo_humedo(df['T'].values, df['RH'].values)
    df['punto_rocio'] = punto_rocio(df['T'].values, df['RH'].values)
    if lluvia is not None and len(lluvia):
        df = df.merge(lluvia, on='hora', how='left')
    else:
        df['lluvia_mm'] = np.nan; df['prob_lluvia'] = np.nan
    return df


def hay_lluvia(df):
    return df['lluvia_mm'].notna().any()


def lluvia_cerca(df, horas=3):
    """True si en esta hora o en las siguientes `horas` - 1 se esperan ≥ 0.5 mm o probabilidad ≥ 50 %
    (el producto necesita unas horas sin lluvia para secar sobre la hoja)."""
    mm = df['lluvia_mm'].fillna(0).values; pr = df['prob_lluvia'].fillna(0).values
    out = np.zeros(len(df), bool)
    for k in range(len(df)):
        out[k] = mm[k:k + horas].sum() >= 0.5 or pr[k:k + horas].max(initial=0) >= 50
    return out


def dpv(t, rh):
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return es * (1 - rh / 100)


def punto_rocio(t, rh):
    a, b = 17.27, 237.7
    g = a * t / (b + t) + np.log(np.clip(rh, 1, 100) / 100)
    return b * g / (a - g)


def bulbo_humedo(t, rh):
    """Fórmula de Stull (2011), válida para RH 5–99 % y T −20 a 50 °C."""
    rh = np.clip(rh, 5, 99)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def punto_cardinal(grados):
    return ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'][int(((grados + 22.5) % 360) // 45)]


# ---------------------------------------------------------------------------
# Fumigación
# ---------------------------------------------------------------------------
def apto_fumigar(df):
    dia = df['hora'].dt.hour.between(6, 17)
    llueve = lluvia_cerca(df)
    ok = (dia & df['viento_kmh'].between(3, 15) & df['DeltaT'].between(2, 8) & df['T'].between(5, 28) & ~llueve)
    motivo = np.where(~dia, 'noche',
             np.where(llueve, 'lluvia',
             np.where(df['viento_kmh'] > 15, 'mucho viento',
             np.where(df['viento_kmh'] < 3, 'aire en calma (deriva)',
             np.where(df['DeltaT'] < 2, 'muy húmedo (escurre)',
             np.where(df['DeltaT'] > 8, 'muy seco (se evapora)',
             np.where(~df['T'].between(5, 28), 'temperatura', 'ok')))))))
    return ok.values, motivo


def ventanas_fumigar(df, min_horas=2):
    """Bloques de horas seguidas aptas para fumigar: lista de (inicio, fin, viento medio, DeltaT medio)."""
    ok, _ = apto_fumigar(df)
    hora = df['hora'].values
    bloques, cur = [], []
    for k in range(len(df)):
        if ok[k] and cur and hora[k] - hora[cur[-1]] == np.timedelta64(1, 'h'):
            cur.append(k)
            continue
        if len(cur) >= min_horas:
            bloques.append(cur)
        cur = [k] if ok[k] else []
    if len(cur) >= min_horas:
        bloques.append(cur)
    out = []
    for b in bloques:
        g = df.iloc[b]
        out.append((g['hora'].iloc[0], g['hora'].iloc[-1] + pd.Timedelta(hours=1), g['viento_kmh'].mean(), g['DeltaT'].mean()))
    return out


# ---------------------------------------------------------------------------
# Heladas
# ---------------------------------------------------------------------------
# Temperatura (°C) en la planta desde la que hay daño por helada, por cultivo.
# - Papa y maíz: −2 a −3 °C (FAO, 2010, "Protección contra las heladas", cap. 4, cuadro 4.5, según Ventskevich 1958).
# - Quinua: tolera −4 °C en hojas jóvenes con poca pérdida, pero en floración −4 °C le quita 66 % del rendimiento
#   (Jacobsen et al., 2000): por eso se separan las dos etapas.
# La alerta usa la temperatura del AIRE a 2 m (lo que predice el modelo). En noches despejadas la hoja está
# 1–3 °C más fría que el aire, así que: "helada" si el aire baja a crítica + 2 °C y "riesgo" si baja a crítica + 4 °C.
CULTIVOS = {
    'Cualquier cultivo (genérico)':   dict(critica=-2, fuente='criterio general'),
    'Papa':                           dict(critica=-2, fuente='FAO 2010, cuadro 4.5'),
    'Maíz':                           dict(critica=-2, fuente='FAO 2010, cuadro 4.5'),
    'Quinua (hojas, antes de florecer)': dict(critica=-4, fuente='Jacobsen et al. 2000'),
    'Quinua (en floración)':          dict(critica=-2, fuente='Jacobsen et al. 2000 (−4 °C: −66 % de rendimiento)'),
}
MARGEN_HOJA = 2


def umbrales(cultivo='Cualquier cultivo (genérico)'):
    """(helada, riesgo): temperaturas del aire a 2 m desde las que se avisa."""
    c = CULTIVOS[cultivo]['critica']
    return c + MARGEN_HOJA, c + 2 * MARGEN_HOJA


def noches(df, cultivo='Cualquier cultivo (genérico)'):
    """Una fila por noche (18:00 a 08:00, hora de Lima): mínima, hora de la mínima y nivel de alerta."""
    h = df['hora']
    clave = (h - pd.Timedelta(hours=8)).dt.normalize()          # la noche del lunes incluye la madrugada del martes
    noct = df[(h.dt.hour >= 18) | (h.dt.hour <= 8)].copy()
    noct['noche'] = clave[noct.index]
    filas = []
    for d, g in noct.groupby('noche'):
        if len(g) < 6:                                           # noches incompletas al borde del pronóstico
            continue
        k = g['T'].idxmin()
        tmin = g.loc[k, 'T']
        uh, ur = umbrales(cultivo)
        nivel = 'helada' if tmin <= uh else 'riesgo' if tmin <= ur else 'sin riesgo'
        filas.append(dict(noche=d, tmin=tmin, hora_min=g.loc[k, 'hora'], nivel=nivel,
                          horas_riesgo=int((g['T'] <= ur).sum()), horas_helada=int((g['T'] <= uh).sum())))
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Riego
# ---------------------------------------------------------------------------
def dias_riego(df):
    """Por día: demanda de agua (DPV medio de 9 a 16 h) y la mejor hora para regar (5 a 9 h, menor DPV y viento)."""
    filas = []
    for d, g in df.groupby(df['hora'].dt.normalize()):
        tarde = g[g['hora'].dt.hour.between(9, 16)]
        manana = g[g['hora'].dt.hour.between(5, 9)]
        if len(tarde) < 5 or len(manana) < 3:
            continue
        dmed = tarde['DPV'].mean()
        demanda = 'alta' if dmed > 1.2 else 'media' if dmed > 0.6 else 'baja'
        costo = manana['DPV'] / max(manana['DPV'].max(), 1e-6) + manana['viento_kmh'] / max(manana['viento_kmh'].max(), 1e-6)
        mejor = manana.loc[costo.idxmin(), 'hora']
        mm = g['lluvia_mm'].sum(min_count=1)
        filas.append(dict(dia=d, dpv=dmed, demanda=demanda, mejor_hora=mejor, lluvia_mm=mm,
                          no_regar=bool(mm >= 5) if not np.isnan(mm) else False,
                          tmax=g['T'].max(), rh_min=g['RH'].min()))
    return pd.DataFrame(filas)


DIAS = ['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo']


def fecha_corta(ts):
    return f"{DIAS[ts.weekday()]} {ts.day:02d}/{ts.month:02d}"


def plan(df, cultivo='Cualquier cultivo (genérico)'):
    """Resumen en frases cortas para el agricultor."""
    out = []
    n = noches(df, cultivo)
    for _, r in n.iterrows():
        if r['nivel'] != 'sin riesgo':
            out.append(('helada' if r['nivel'] == 'helada' else 'riesgo',
                        f"Noche del {fecha_corta(r['noche'])}: {'HELADA' if r['nivel'] == 'helada' else 'riesgo de helada'}, "
                        f"mínima {r['tmin']:.1f} °C cerca de las {r['hora_min'].hour}:00. "
                        f"Cubre o riega en la tarde los cultivos sensibles."))
    for ini, fin, vto, dt in ventanas_fumigar(df)[:4]:
        out.append(('fumigar', f"Fumigar: {fecha_corta(ini)} de {ini.hour}:00 a {fin.hour}:00 "
                               f"(viento {vto:.0f} km/h, Delta T {dt:.1f} °C)."))
    for _, r in dias_riego(df).iterrows():
        out.append(('riego', texto_riego(r)))
    return out


def texto_riego(r):
    if r['no_regar']:
        return f"Riego {fecha_corta(r['dia'])}: no hace falta, se esperan {r['lluvia_mm']:.0f} mm de lluvia."
    return (f"Riego {fecha_corta(r['dia'])}: demanda {r['demanda']} (DPV {r['dpv']:.2f} kPa); "
            f"mejor hora {r['mejor_hora'].hour}:00.")


DIAS_CORTOS = ['lun', 'mar', 'mié', 'jue', 'vie', 'sáb', 'dom']


def mensaje_whatsapp(nombre, altitud, df, cultivo='Cualquier cultivo (genérico)'):
    """Plan corto para mandar por WhatsApp (sin tablas ni gráficos: se lee bien en cualquier celular)."""
    d = lambda ts: f"{DIAS_CORTOS[ts.weekday()]} {ts.day:02d}/{ts.month:02d}"
    n, vent, rieg = noches(df, cultivo), ventanas_fumigar(df), dias_riego(df)
    lin = [f"🌱 *Chakra 3K* · {nombre} ({altitud:.0f} m)" + ('' if cultivo.startswith('Cualquier') else f" · {cultivo}"),
           f"Del {d(df['hora'].iloc[0])} al {d(df['hora'].iloc[-1])}", '']
    malas = n[n['nivel'] != 'sin riesgo'] if len(n) else n
    if len(malas):
        for _, r in malas.iterrows():
            lin.append(f"❄️ {'HELADA' if r['nivel'] == 'helada' else 'Riesgo de helada'} la noche del {d(r['noche'])}: "
                       f"{r['tmin']:.1f} °C a las {r['hora_min'].hour}:00. Cubre o riega en la tarde.")
    else:
        lin.append(f"❄️ Sin helada (mínima {n['tmin'].min():.1f} °C)." if len(n) else '❄️ Sin helada.')
    lin.append('🧴 Fumigar: ' + ('; '.join(f"{d(a)} {a.hour}–{b.hour} h" for a, b, *_ in vent[:4]) if vent
                                 else 'no hay buenas horas estos días.'))
    for _, r in rieg.iterrows():
        lin.append('💧 ' + (f"{d(r['dia'])}: no riegues, lloverá {r['lluvia_mm']:.0f} mm." if r['no_regar']
                           else f"{d(r['dia'])}: riega a las {r['mejor_hora'].hour}:00 (demanda {r['demanda']})."))
    lin += ['', '_Clima a 3 km con IA · Deep Thinkers, Hackathon IA PUCP_']
    return '\n'.join(lin)
