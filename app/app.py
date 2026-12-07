"""
Chakra 3K · el clima de tu chacra, a 3 km.
Plan diario para agricultores del Callejón de Huaylas: cuándo fumigar, cuándo regar y cuándo protegerse de las heladas.

    GFS actual (Open-Meteo, 27 km)  →  modelo final de Deep Thinkers (3 km)  →  plan para la chacra

Uso (desde la raíz del repositorio):
    streamlit run app/app.py
"""
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
sys.path.insert(0, str(APP))
import agro                                   # noqa: E402
import quechua                                # noqa: E402
from urllib.parse import quote                # noqa: E402
from common import interp, interp_weights     # noqa: E402

DATA, MODELS = RAIZ / 'data', RAIZ / 'models'
HORAS_PLAN = 72                                # horas que se muestran al agricultor

CHACRAS = {   # nombre: (lat, lon)  — todas dentro del dominio de 3 km
    'Huaraz': (-9.527, -77.528), 'Carhuaz': (-9.282, -77.646), 'Marcará': (-9.322, -77.604),
    'Yungay': (-9.139, -77.744), 'Caraz': (-9.048, -77.810), 'Recuay': (-9.722, -77.456),
    'Ticapampa': (-9.759, -77.444), 'Aija': (-9.780, -77.610), 'Chavín de Huántar': (-9.587, -77.177),
    'Huari': (-9.348, -77.170), 'Pomabamba': (-8.820, -77.460), 'Piscobamba': (-8.862, -77.358),
    'Chiquián': (-10.152, -77.157),
}

st.set_page_config(page_title='Chakra 3K', page_icon='🌱', layout='wide')


# ---------------------------------------------------------------------------
# Datos y modelo (con caché: el modelo se carga una vez; el pronóstico se baja como mucho cada hora)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def cargar_modelo():
    from modelo_final import ModeloFinal
    return ModeloFinal(DATA, MODELS)


@st.cache_resource(show_spinner=False)
def cargar_static():
    return dict(np.load(DATA / 'static.npz'))


@st.cache_data(show_spinner=False, ttl=3600)
def gfs_actual():
    from gfs_forecast import get_gfs_forecast
    X, t = get_gfs_forecast(forecast_hours=HORAS_PLAN + 30, past_hours=48, cache_path=str(APP / 'gfs_cache.npz'))
    return X, np.asarray(t).astype(str)


@st.cache_data(show_spinner=False, ttl=3600)
def lluvia_actual(lat, lon):
    from lluvia import lluvia_punto
    return lluvia_punto(lat, lon, past_hours=48, forecast_hours=HORAS_PLAN + 30)


@st.cache_data(show_spinner=False)
def datos_caso_real():
    import caso_real
    return caso_real.calcular(str(DATA), cargar_static())


@st.cache_data(show_spinner=False, ttl=3600)
def lluvia_pueblos():
    from lluvia import lluvia_puntos
    return lluvia_puntos(CHACRAS, past_hours=48, forecast_hours=HORAS_PLAN + 30)


@st.cache_data(show_spinner=False)
def gfs_demo(dia):
    """Modo demo: GFS de la data de la competencia (test, jul–ago 2024), 2 días antes y 4 después del día elegido."""
    te = np.load(DATA / 'test.npz')
    t = te['times'].astype(str); ts = pd.to_datetime(t, format='%Y%m%d%H')
    ini = pd.Timestamp(dia) + pd.Timedelta(hours=5)                 # 00:00 de Lima = 05 UTC
    m = (ts >= ini - pd.Timedelta(hours=48)) & (ts < ini + pd.Timedelta(hours=HORAS_PLAN + 30))
    return te['X'][m].astype(np.float32), t[m]


@st.cache_data(show_spinner=False)
def predecir(X, times):
    m = cargar_modelo()
    return m.predecir(X, times)


def suavizar_00utc(Y, times):
    """En la data de entrenamiento, el WRF se reinicia cada día a las 00 UTC (19:00 en Lima): esa hora es un salto
    aislado (su error frente al promedio de las 23 y la 01 UTC es 4 veces el de otras horas) y el modelo lo aprendió.
    Para el agricultor no es clima real, así que en el producto esa hora se reemplaza por el promedio de sus vecinas."""
    Y = Y.copy(); ts = pd.to_datetime(np.asarray(times).astype(str), format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    for i, k in enumerate(ts):
        a, b = pos.get(k - pd.Timedelta(hours=1)), pos.get(k + pd.Timedelta(hours=1))
        if k.hour == 0 and a is not None and b is not None:
            Y[i] = (Y[a] + Y[b]) / 2
    return Y


def sin_emojis(msg):
    """El enlace de WhatsApp en la computadora no siempre conserva los emojis (salen como un rombo con ?):
    en el enlace se cambian por palabras. En el mensaje para copiar se mantienen."""
    for a, b in (('🌱 ', ''), ('❄️ ', '- '), ('🧴 ', '- '), ('💧 ', '- '), ('_', '')):
        msg = msg.replace(a, b)
    return msg


def pixel(static, lat, lon):
    return int(np.abs(static['wrf_lats'] - lat).argmin()), int(np.abs(static['wrf_lons'] - lon).argmin())


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
VERDE, ROJO, NARANJA, AZUL, GRIS = '#2e7d32', '#c62828', '#ef6c00', '#1565c0', '#9e9e9e'

# Error (RMSE) en validación fuera de muestra: 16–30 jun 2024, horas evaluadas, modelo entrenado sin esas fechas.
# GFS = interpolación bilineal del GFS a 3 km (lo que daría una app sin modelo). U-Net = UNA sola red de la parte B
# (experimentos_v9, control C0); el modelo final mezcla 34 redes y un proceso gaussiano, y es mejor.
VALIDACION = pd.DataFrame({
    'Variable': ['Temperatura (°C)', 'Humedad relativa (%)', 'Viento este–oeste U (m/s)', 'Viento norte–sur V (m/s)'],
    'GFS 27 km': [3.67, 15.07, 2.48, 2.58],
    'Modelo 3 km (1 red)': [0.88, 9.78, 1.63, 1.53],
})
VALIDACION['Reducción'] = (1 - VALIDACION['Modelo 3 km (1 red)'] / VALIDACION['GFS 27 km']).map(lambda x: f'{x:.0%}')


def grafico_horario(df, df_gfs, cultivo):
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True, constrained_layout=True)
    ok, _ = agro.apto_fumigar(df)
    for a in ax:
        for k in np.where(ok)[0]:
            a.axvspan(df['hora'].iloc[k], df['hora'].iloc[k] + pd.Timedelta(hours=1), color=VERDE, alpha=0.10, lw=0)
        for x in pd.date_range(df['hora'].iloc[0].normalize(), df['hora'].iloc[-1], freq='D')[1:]:
            a.axvline(x, color=GRIS, lw=0.6, ls=':')
        a.grid(alpha=0.25); a.spines[['top', 'right']].set_visible(False)
    ax[0].plot(df_gfs['hora'], df_gfs['T'], color=GRIS, lw=1.5, ls='--', label='GFS 27 km (sin modelo)')
    ax[0].plot(df['hora'], df['T'], color=ROJO, lw=2.2, label='Chakra 3K (modelo a 3 km)')
    uh, ur = agro.umbrales(cultivo)
    ax[0].axhspan(min(df['T'].min(), df_gfs['T'].min(), uh - 1) - 1, ur, color=AZUL, alpha=0.08, lw=0)
    ax[0].axhline(uh, color=AZUL, lw=1); ax[0].axhline(ur, color=AZUL, lw=0.8, ls='--')
    ax[0].set_ylabel('Temperatura (°C)'); ax[0].legend(loc='upper left', fontsize=9, frameon=False)
    ax[1].plot(df['hora'], df['viento_kmh'], color=AZUL, lw=2)
    ax[1].axhspan(3, 15, color=VERDE, alpha=0.08, lw=0)
    ax[1].set_ylabel('Viento (km/h)')
    if agro.hay_lluvia(df):
        axl = ax[1].twinx()
        axl.bar(df['hora'] + pd.Timedelta(minutes=30), df['lluvia_mm'].fillna(0), width=1 / 24, color='#5c6bc0', alpha=0.45)
        axl.set_ylabel('Lluvia (mm/h)', color='#5c6bc0'); axl.set_ylim(0, max(2, df['lluvia_mm'].max() * 1.3))
        axl.spines[['top']].set_visible(False)
    ax[2].plot(df['hora'], df['RH'], color='#00838f', lw=2, label='Humedad relativa (%)')
    ax2 = ax[2].twinx(); ax2.plot(df['hora'], df['DPV'], color=NARANJA, lw=1.6, label='DPV (kPa)')
    ax2.set_ylabel('DPV (kPa)', color=NARANJA); ax2.spines[['top']].set_visible(False)
    ax[2].set_ylabel('Humedad (%)', color='#00838f')
    import matplotlib.dates as mdates
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%d/%m\n%H:%M'))
    ax[0].set_title(f'Franjas verdes: horas aptas para fumigar · Banda azul: riesgo de helada para tu cultivo (≤ {ur} °C)'
                    + (' · Barras: lluvia' if agro.hay_lluvia(df) else ''), fontsize=10, loc='left')
    return fig


def mapa_tmin(static, Y, I, times, idx_noche, i, j, nombre):
    lats, lons = static['wrf_lats'], static['wrf_lons']
    ext = [lons.min(), lons.max(), lats.min(), lats.max()]
    t3 = Y[idx_noche, ..., 1].min(0) - 273.15
    tg = I[idx_noche, ..., 1].min(0) - 273.15
    vmin, vmax = np.floor(min(t3.min(), tg.min())), np.ceil(max(t3.max(), tg.max()))
    fig, ax = plt.subplots(1, 2, figsize=(9, 7.4), constrained_layout=True)
    for a, campo, tit in ((ax[0], tg, 'GFS 27 km (sin modelo)'), (ax[1], t3, 'Chakra 3K (modelo a 3 km)')):
        im = a.imshow(campo, origin='lower', extent=ext, cmap='RdYlBu_r', vmin=vmin, vmax=vmax, aspect='auto')
        a.contour(np.linspace(ext[0], ext[1], 35), np.linspace(ext[2], ext[3], 70), campo, levels=[0],
                  colors='k', linewidths=1.2)
        a.contour(np.linspace(ext[0], ext[1], 35), np.linspace(ext[2], ext[3], 70), static['dem'],
                  levels=[3000, 4000, 5000], colors='k', linewidths=0.3, alpha=0.4)
        a.plot(lons[j], lats[i], marker='*', ms=16, mec='k', mfc='yellow')
        a.annotate(nombre, (lons[j], lats[i]), xytext=(6, 6), textcoords='offset points', fontsize=9, weight='bold')
        a.set_title(tit, fontsize=11); a.set_xlabel('Longitud')
    ax[0].set_ylabel('Latitud')
    fig.colorbar(im, ax=ax, shrink=0.7, label='Temperatura mínima de la noche (°C) · línea negra = 0 °C')
    return fig


def _elegir_en_mapa():
    """Callback: el clic en el mapa guarda el punto y cambia el selector de lugar (antes de redibujar)."""
    sel = st.session_state.get('mapa_chacra')
    objs = (sel or {}).get('selection', {}).get('objects', {}).get('pixeles', [])
    if objs:
        st.session_state['mapa_pt'] = (float(objs[0]['lat']), float(objs[0]['lon']))
        st.session_state['lugar'] = PUNTO_MAPA


PUNTO_MAPA = '📍 Punto elegido en el mapa'


def mapa_para_elegir(static, lat, lon):
    import pydeck as pdk
    LAT, LON = np.meshgrid(static['wrf_lats'], static['wrf_lons'], indexing='ij')
    dem = static['dem']
    col = (plt.get_cmap('terrain')(np.clip((dem - 500) / 5800, 0, 1) * 0.75 + 0.22)[..., :3] * 255).astype(int)   # color por altitud
    pix = pd.DataFrame({'lat': LAT.ravel(), 'lon': LON.ravel(), 'alt': dem.ravel().round(),
                        'r': col[..., 0].ravel(), 'g': col[..., 1].ravel(), 'b': col[..., 2].ravel()})
    import unicodedata
    sin_tilde = lambda t: unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode()   # el mapa solo dibuja ASCII
    pue = pd.DataFrame([{'nombre': sin_tilde(k), 'lat': v[0], 'lon': v[1]} for k, v in CHACRAS.items()])
    capas = [pdk.Layer('ScatterplotLayer', pix, id='pixeles', get_position='[lon, lat]', get_radius=1300,
                       get_fill_color='[r, g, b, 120]', pickable=True, auto_highlight=True),
             pdk.Layer('TextLayer', pue, get_position='[lon, lat]', get_text='nombre', get_size=13,
                       get_color=[20, 20, 20], get_alignment_baseline="'bottom'" ),
             pdk.Layer('ScatterplotLayer', pd.DataFrame({'lat': [lat], 'lon': [lon]}), get_position='[lon, lat]',
                       get_radius=2200, get_fill_color=[255, 215, 0, 230], get_line_color=[0, 0, 0], stroked=True,
                       line_width_min_pixels=2)]
    st.pydeck_chart(pdk.Deck(layers=capas, initial_view_state=pdk.ViewState(latitude=-9.33, longitude=-77.57, zoom=8.0), map_style='light',
                             tooltip={'text': '{alt} m · clic para elegir'}),
                    on_select=_elegir_en_mapa, selection_mode='single-object', key='mapa_chacra', height=520)
    st.caption('Cada punto es un píxel de 3 km (color = altitud). Haz clic en tu chacra; el círculo amarillo es el punto elegido.')


def vista_caso_real(static):
    import caso_real
    from matplotlib.colors import ListedColormap
    with st.spinner('Revisando febrero–junio de 2024…'):
        s, noche, w, g, agro_mask = datos_caso_real()
    st.subheader('📅 Caso real: ¿qué habría pasado con el pronóstico de 27 km?')
    st.markdown(f"Entre febrero y junio de 2024 ({s['noches']} noches), en las zonas de cultivo del Callejón "
                f"(entre {caso_real.ZONA_AGRICOLA[0]} y {caso_real.ZONA_AGRICOLA[1]} m), comparamos la temperatura mínima "
                f"de cada noche que daría una app con el **GFS de 27 km** contra el **WRF a 3 km**, el modelo físico que "
                f"Chakra 3K aprendió a reproducir (data oficial de la competencia).")
    k1, k2, k3 = st.columns(3)
    k1.metric('Alertas de helada falsas del GFS', f"{s['falsas'] / max(s['avisos_gfs'], 1):.0%}",
              help=f"{s['falsas']:,} de {s['avisos_gfs']:,} avisos (GFS ≤ 0 °C) en píxeles donde el WRF marcó más de 2 °C")
    k2.metric('Heladas reales que el GFS no vio', f"{s['no_vistas'] / max(s['heladas'], 1):.0%}",
              help=f"{s['no_vistas']} de {s['heladas']} heladas del WRF (≤ 0 °C) en las que el GFS marcaba más de 2 °C")
    k3.metric('Error del GFS en la mínima de la noche', f"{s['error_gfs']:.1f} °C",
              help='Error medio absoluto frente al WRF, en las zonas de cultivo')
    st.markdown(f"**Tres de cada cuatro alertas de helada del pronóstico global habrían sido falsas**: el agricultor "
                f"cubre o riega para nada, y después deja de creer en las alertas. Y aun así, el GFS no vio una de cada "
                f"tres heladas reales. Chakra 3K reproduce el WRF con un error de temperatura de **0.9 °C** en días que "
                f"no vio al entrenar (ver *¿Qué tan confiable es?*).")
    st.markdown(f"#### La noche del {agro.fecha_corta(noche)} de 2024")
    lats, lons = static['wrf_lats'], static['wrf_lons']; ext = [lons.min(), lons.max(), lats.min(), lats.max()]
    vmin, vmax = np.floor(min(w.min(), g.min())), np.ceil(max(w.max(), g.max()))
    fig, ax = plt.subplots(1, 3, figsize=(13, 7), constrained_layout=True)
    for a, campo, tit in ((ax[0], g, 'GFS 27 km (app común)'), (ax[1], w, 'WRF 3 km (lo que pasó)')):
        im = a.imshow(campo, origin='lower', extent=ext, cmap='RdYlBu_r', vmin=vmin, vmax=vmax, aspect='auto')
        a.contour(np.linspace(ext[0], ext[1], 35), np.linspace(ext[2], ext[3], 70), campo, levels=[0], colors='k', linewidths=1.2)
        a.set_title(tit, fontsize=12)
    fig.colorbar(im, ax=ax[:2], shrink=0.6, label='Mínima de la noche (°C) · línea negra = 0 °C', location='bottom')
    cat = caso_real.categorias(w, g, agro_mask)
    cmap = ListedColormap(['#eeeeee', '#c8e6c9', '#1565c0', '#e53935', '#6a1b9a'])
    ax[2].imshow(cat, origin='lower', extent=ext, cmap=cmap, vmin=0, vmax=4, aspect='auto', interpolation='nearest')
    ax[2].set_title('Si hubiera usado el GFS', fontsize=12)
    from matplotlib.patches import Patch
    ax[2].legend(handles=[Patch(color=c, label=l) for c, l in zip(cmap.colors[1:], ['Sin helada: bien', 'Helada avisada',
                 'Falsa alarma', 'Helada no vista'])], loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False)
    for nom, (la, lo) in CHACRAS.items():
        for a in ax:
            a.plot(lo, la, 'k.', ms=4)
        ax[2].annotate(nom.split(' de ')[0], (lo, la), xytext=(3, 3), textcoords='offset points', fontsize=7)
    st.pyplot(fig)
    st.caption(f"Zona de cultivo: {s['pixeles']} píxeles de 3 km entre {caso_real.ZONA_AGRICOLA[0]} y "
               f"{caso_real.ZONA_AGRICOLA[1]} m (en gris, fuera de esa zona). Falsa alarma: el GFS marca ≤ 0 °C y el WRF más de "
               f"2 °C. Helada no vista: el WRF marca ≤ 0 °C y el GFS más de 2 °C.")


def vista_comunidad(static, Y, times, ver, cultivo, lluvias, idioma='Español'):
    st.subheader('🏘️ Vista de la comunidad: todos los pueblos con una sola corrida del modelo')
    st.caption('Para la agencia agraria, la municipalidad o la cooperativa: qué pueblos necesitan aviso de helada y '
               'dónde se puede fumigar estos días. Ordenado por la noche más fría.')
    filas = []
    for nom, (la, lo) in CHACRAS.items():
        i, j = pixel(static, la, lo)
        d = agro.serie_punto(Y[ver], times[ver], i, j, lluvias.get(nom) if lluvias else None)
        n = agro.noches(d, cultivo); v = agro.ventanas_fumigar(d); r = agro.dias_riego(d)
        peor = n.loc[n['tmin'].idxmin()] if len(n) else None
        filas.append({'Pueblo': nom, 'Altitud (m)': int(static['dem'][i, j]),
                      'Mín. noche (°C)': round(float(peor['tmin']), 1) if peor is not None else None,
                      'Helada': ({'helada': '🔴 helada', 'riesgo': '🟠 riesgo', 'sin riesgo': '🟢 no'}[peor['nivel']]
                                 + (f" ({agro.fecha_corta(peor['noche'])})" if peor['nivel'] != 'sin riesgo' else '')
                                 if peor is not None else '—'),
                      'Horas para fumigar': int(sum((b - a).total_seconds() // 3600 for a, b, *_ in v)),
                      'Primera ventana': (f'{agro.fecha_corta(v[0][0])} {v[0][0].hour}–{v[0][1].hour} h' if v else '—'),
                      'Lluvia 3 días (mm)': (round(d['lluvia_mm'].sum(), 1) if agro.hay_lluvia(d) else '—'),
                      'Días sin regar': int(r['no_regar'].sum()) if len(r) else 0})
    tabla = pd.DataFrame(filas).sort_values('Mín. noche (°C)')
    st.dataframe(tabla, hide_index=True, height=35 * (len(tabla) + 1) + 3)
    n_h = (tabla['Helada'].str.startswith('🔴')).sum(); n_r = (tabla['Helada'].str.startswith('🟠')).sum()
    st.markdown(f'**Resumen:** {n_h} pueblos con helada y {n_r} con riesgo para **{cultivo.lower()}**; '
                f'{(tabla["Horas para fumigar"] > 0).sum()} de {len(tabla)} tienen horas buenas para fumigar.')
    alerta = [f"🌱 *Chakra 3K* · Aviso para el Callejón de Huaylas ({cultivo})"]
    for _, r in tabla.iterrows():
        if not r['Helada'].startswith('🟢'):
            alerta.append(f"- {r['Pueblo']} ({r['Altitud (m)']} m): {r['Helada'][2:]}, mínima {r['Mín. noche (°C)']} °C")
    if len(alerta) == 1:
        alerta.append('Sin heladas en los pueblos estos días.')
    texto = quechua.aviso_comunidad_qu(tabla, cultivo) if idioma.startswith('Quechua') else '\n'.join(alerta)
    st.link_button('📲 Mandar el aviso de la comunidad por WhatsApp', 'https://wa.me/?text=' + quote(sin_emojis(texto)))
    if idioma.startswith('Quechua'):
        st.caption('Traducción preliminar al quechua de Áncash: conviene que la revise un hablante antes de mandarla.')


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------
st.markdown("""<div style="background:linear-gradient(90deg,#1b5e20,#2e7d32 55%,#558b2f);padding:18px 26px;border-radius:14px;color:white;margin-bottom:8px">
<div style="font-size:2.3rem;font-weight:800;line-height:1.1">🌱 Chakra 3K</div>
<div style="font-size:1.1rem;margin-top:4px">El clima de tu chacra, a 3 km · Callejón de Huaylas, Áncash</div>
<div style="font-size:0.95rem;opacity:.9;margin-top:6px">❄️ Heladas &nbsp;·&nbsp; 🧴 Cuándo fumigar &nbsp;·&nbsp; 💧 Cuándo regar &nbsp;·&nbsp; 📲 Por WhatsApp, en español o quechua</div>
</div>""", unsafe_allow_html=True)

faltan = [f for f in (DATA / 'train.npz', DATA / 'static.npz', MODELS / 'ensemble.pt') if not f.exists()]
if faltan:
    st.error('Faltan archivos: ' + ', '.join(str(f.relative_to(RAIZ)) for f in faltan) +
             '. La data se baja de Kaggle a `data/` y `ensemble.pt` de Drive a `models/` (ver README).')
    st.stop()
static = cargar_static()

with st.sidebar:
    vista = st.radio('Vista', ['Mi chacra', 'Comunidad (todos los pueblos)', 'Caso real (2024)'])
    idioma = st.radio('Idioma de los mensajes', ['Español', 'Quechua (runasimi)'], horizontal=True)
    st.header('Tu chacra')
    opciones = ([PUNTO_MAPA] if 'mapa_pt' in st.session_state else []) + list(CHACRAS) + ['Otro (coordenadas)']
    if st.session_state.get('lugar') not in opciones:
        st.session_state['lugar'] = opciones[0]
    nombre = st.selectbox('Lugar', opciones, key='lugar', help='También puedes hacer clic en el mapa de la página.')
    cultivo = st.selectbox('Cultivo', list(agro.CULTIVOS), help='Cambia desde qué temperatura se avisa la helada.')
    if nombre == PUNTO_MAPA:
        lat, lon = st.session_state['mapa_pt']
        nombre = f'Punto {lat:.3f}, {lon:.3f}'
    elif nombre == 'Otro (coordenadas)':
        lat = st.number_input('Latitud', -10.26, -8.41, -9.30, 0.01, format='%.3f')
        lon = st.number_input('Longitud', -78.03, -77.11, -77.60, 0.01, format='%.3f')
        nombre = f'{lat:.2f}, {lon:.2f}'
    else:
        lat, lon = CHACRAS[nombre]
    st.header('Pronóstico')
    fuente = st.radio('Fuente del GFS', ['Pronóstico actual (Open-Meteo)', 'Demo sin internet (julio 2024)'])
    dia_demo = None
    if fuente.startswith('Demo'):
        dia_demo = st.date_input('Día de inicio', date(2024, 7, 10), min_value=date(2024, 7, 4), max_value=date(2024, 7, 31))
    st.caption('Modelo: el mismo de la submission final de Kaggle (0.51666): 60 % proceso gaussiano, '
               '40 % ensamble de U-Net, con recencia y corrección de las 00 UTC. Hora de Lima.')

if vista.startswith('Caso real'):
    vista_caso_real(static)
    st.stop()

modelo = cargar_modelo()
if not modelo.gp_listo():
    st.info('Primera vez: se prepara el proceso gaussiano con `data/train.npz` (10–20 min, solo una vez). '
            'Puedes adelantarlo con `python app/modelo_final.py`.')

with st.spinner('Bajando el GFS y corriendo el modelo a 3 km…'):
    try:
        X, times = gfs_demo(dia_demo) if dia_demo else gfs_actual()
    except Exception as e:                                       # sin internet o Open-Meteo caído
        st.error(f'No se pudo bajar el pronóstico de Open-Meteo ({e}). Usa el modo demo.')
        st.stop()
    Y = suavizar_00utc(predecir(X, times), times)
    I = interp(X, interp_weights(static))                       # GFS interpolado: lo que se vería sin el modelo

i, j = pixel(static, lat, lon)
hora = agro.hora_local(times)
inicio = pd.Timestamp(dia_demo) if dia_demo else pd.Timestamp(datetime.now(timezone.utc) + timedelta(hours=-5)).tz_localize(None).floor('h')
ver = np.where((hora >= inicio) & (hora < inicio + pd.Timedelta(hours=HORAS_PLAN)))[0]

if vista.startswith('Comunidad'):
    lluvias = None
    if not dia_demo:
        try:
            lluvias = lluvia_pueblos()
        except Exception:
            st.warning('No se pudo bajar la lluvia de Open-Meteo: la tabla no la considera.')
    vista_comunidad(static, Y, times, ver, cultivo, lluvias, idioma)
    st.stop()

with st.expander('🗺️ Elegir mi chacra en el mapa', expanded=False):
    mapa_para_elegir(static, lat, lon)
ll = None
if not dia_demo:
    try:
        ll = lluvia_actual(lat, lon)
    except Exception:
        st.warning('No se pudo bajar la lluvia de Open-Meteo: el plan no la considera.')
df = agro.serie_punto(Y[ver], times[ver], i, j, ll)
df_gfs = agro.serie_punto(I[ver], times[ver], i, j)

st.subheader(f'📍 {nombre} · píxel de 3 km a {static["dem"][i, j]:.0f} m de altitud')
st.caption(f'{agro.fecha_corta(df["hora"].iloc[0])} {df["hora"].iloc[0].hour}:00 a '
           f'{agro.fecha_corta(df["hora"].iloc[-1])} {df["hora"].iloc[-1].hour}:00 (hora de Lima)'
           + (' · DEMO con GFS de julio 2024' if dia_demo else ''))

# --- 1. Alertas y plan ---
n = agro.noches(df, cultivo); vent = agro.ventanas_fumigar(df); rieg = agro.dias_riego(df)
m1, m2, m3, m4 = st.columns(4)
peor = n.loc[n['tmin'].idxmin()] if len(n) else None
m1.metric('❄️ Noche más fría', f"{peor['tmin']:.1f} °C" if peor is not None else '—',
          {'helada': 'HELADA', 'riesgo': 'riesgo de helada', 'sin riesgo': 'sin helada'}[peor['nivel']] if peor is not None else None,
          delta_color='inverse' if peor is not None and peor['nivel'] != 'sin riesgo' else 'off', delta_arrow='off', border=True)
m2.metric('🧴 Horas para fumigar', f"{int(sum((b - a).total_seconds() // 3600 for a, b, *_ in vent))} h",
          (f"desde {agro.fecha_corta(vent[0][0])} {vent[0][0].hour}:00" if vent else 'no fumigues'), delta_color='off', delta_arrow='off', border=True)
m3.metric('🌧️ Lluvia (3 días)', f"{df['lluvia_mm'].sum():.0f} mm" if agro.hay_lluvia(df) else '—',
          'Open-Meteo' if agro.hay_lluvia(df) else 'sin datos en demo', delta_color='off', delta_arrow='off', border=True)
m4.metric('💧 Días para regar', f"{int((~rieg['no_regar']).sum()) if len(rieg) else 0} de {len(rieg)}",
          'los demás llueve' if len(rieg) and rieg['no_regar'].any() else None, delta_color='off', delta_arrow='off', border=True)
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('#### ❄️ Heladas')
    st.caption(f"{cultivo}: daño desde {agro.CULTIVOS[cultivo]['critica']} °C en la planta "
               f"({agro.CULTIVOS[cultivo]['fuente']}). Aviso si el aire baja a {agro.umbrales(cultivo)[1]} °C.")
    if len(n) and (n['nivel'] != 'sin riesgo').any():
        for _, r in n[n['nivel'] != 'sin riesgo'].iterrows():
            txt = (f"**Noche del {agro.fecha_corta(r['noche'])}:** mínima **{r['tmin']:.1f} °C** cerca de las "
                   f"{r['hora_min'].hour}:00. Cubre tu {cultivo.split(' (')[0].lower()} o riega en la tarde.")
            (st.error if r['nivel'] == 'helada' else st.warning)(('HELADA · ' if r['nivel'] == 'helada' else 'Riesgo · ') + txt)
    else:
        st.success('Sin riesgo de helada en las próximas noches' +
                   (f" (mínima {n['tmin'].min():.1f} °C)." if len(n) else '.'))
with c2:
    st.markdown('#### 🧴 Fumigar')
    if vent:
        for ini, fin, vto, dt in vent[:4]:
            st.success(f"**{agro.fecha_corta(ini)}, {ini.hour}:00 a {fin.hour}:00** · viento {vto:.0f} km/h, "
                       f"Delta T {dt:.1f} °C")
    else:
        ok, mot = agro.apto_fumigar(df)
        dia = df['hora'].dt.hour.between(6, 17).values
        causa = pd.Series(mot[dia]).value_counts()
        causa = causa[causa.index != 'ok']
        principal = causa.index[0] if len(causa) else 'condiciones'
        st.warning(f'No hay ventanas de 2 horas o más para fumigar estos días. Motivo principal en las horas de día: '
                   f'**{principal}**. Espera a que cambie el pronóstico.')
with c3:
    st.markdown('#### 💧 Riego')
    for _, r in rieg.iterrows():
        if r['no_regar']:
            st.info(f"🌧️ **{agro.fecha_corta(r['dia'])}:** no hace falta regar, se esperan **{r['lluvia_mm']:.0f} mm** de lluvia.")
            continue
        icono = {'alta': '🔴', 'media': '🟠', 'baja': '🟢'}[r['demanda']]
        st.info(f"{icono} **{agro.fecha_corta(r['dia'])}:** demanda {r['demanda']} "
                f"(DPV {r['dpv']:.2f} kPa). Mejor hora: **{r['mejor_hora'].hour}:00**.")
if agro.hay_lluvia(df):
    st.caption('🌧️ La lluvia viene del pronóstico de Open-Meteo para tu chacra (nuestro modelo no predice lluvia): '
               'no se recomienda fumigar si llueve en las 3 horas siguientes, ni regar si el día suma 5 mm o más.')
else:
    st.caption('🌧️ Sin datos de lluvia en el modo demo: revisa si va a llover antes de fumigar.')

# --- WhatsApp ---
msg = (quechua.mensaje_whatsapp_qu if idioma.startswith('Quechua') else agro.mensaje_whatsapp)(nombre, static['dem'][i, j], df, cultivo)
cw1, cw2 = st.columns([1, 3])
with cw1:
    st.link_button('📲 Mandar el plan por WhatsApp', 'https://wa.me/?text=' + quote(sin_emojis(msg)))
with cw2:
    with st.expander('Ver el mensaje (para copiar o mandar por SMS)'):
        st.code(msg, language=None)
        if idioma.startswith('Quechua'):
            st.caption('Traducción preliminar al quechua de Áncash: conviene que la revise un hablante antes de mandarla.')

# --- 2. Resumen por día ---
st.markdown('### Resumen por día')
filas = []
for d, g in df.groupby(df['hora'].dt.normalize()):
    v = [w for w in vent if w[0].normalize() == d]
    nn = n[n['noche'] == d]
    filas.append({'Día': agro.fecha_corta(d), 'Máx (°C)': round(g['T'].max(), 1), 'Mín (°C)': round(g['T'].min(), 1),
                  'Humedad mín (%)': round(g['RH'].min()), 'Viento máx (km/h)': round(g['viento_kmh'].max()),
                  'Lluvia (mm)': (round(g['lluvia_mm'].sum(), 1) if g['lluvia_mm'].notna().any() else '—'),
                  'Fumigar': ', '.join(f'{a.hour}–{b.hour} h' for a, b, *_ in v) or '—',
                  'Helada esa noche': (f"{nn['tmin'].iloc[0]:.1f} °C · {nn['nivel'].iloc[0]}" if len(nn) else '—')})
st.dataframe(pd.DataFrame(filas), hide_index=True)

# --- 3. Hora por hora ---
st.markdown('### Hora por hora en tu chacra')
st.pyplot(grafico_horario(df, df_gfs, cultivo))
dif = (df['T'] - df_gfs['T']).abs()
st.caption(f'En este píxel, el modelo a 3 km cambia la temperatura del GFS en {dif.mean():.1f} °C en promedio '
           f'(hasta {dif.max():.1f} °C). El GFS de 27 km promedia el fondo del valle con las laderas.')

# --- 4. Mapa ---
st.markdown('### Mapa de la próxima noche: ¿dónde hiela?')
noche = df['hora'].iloc[0].normalize()
h_all = agro.hora_local(times)
idx = np.where(((h_all >= noche + pd.Timedelta(hours=18)) & (h_all <= noche + pd.Timedelta(hours=32))))[0]
if len(idx) >= 6:
    st.pyplot(mapa_tmin(static, Y, I, times, idx, i, j, nombre.split(',')[0]))
    st.caption('Mismo pronóstico, dos resoluciones. A 27 km el GFS no ve los valles ni las quebradas; a 3 km se '
               'distingue dónde la helada llega a la chacra. Curvas finas: 3000, 4000 y 5000 m.')

# --- 5. Confianza ---
st.markdown('### ¿Qué tan confiable es?')
c1, c2 = st.columns([1, 1])
with c1:
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    yy = np.arange(4)
    rel_g = np.ones(4); rel_m = VALIDACION['Modelo 3 km (1 red)'] / VALIDACION['GFS 27 km']
    ax.barh(yy + 0.2, rel_g, height=0.38, color=GRIS, label='GFS 27 km (sin modelo)')
    ax.barh(yy - 0.2, rel_m, height=0.38, color=VERDE, label='Chakra 3K (una red del modelo)')
    for k in range(4):
        ax.text(rel_g[k] + 0.02, yy[k] + 0.2, f"{VALIDACION['GFS 27 km'][k]:g}", va='center', fontsize=9)
        ax.text(rel_m[k] + 0.02, yy[k] - 0.2, f"{VALIDACION['Modelo 3 km (1 red)'][k]:g}", va='center', fontsize=9, color=VERDE)
    ax.set_yticks(yy, VALIDACION['Variable']); ax.invert_yaxis(); ax.set_xlim(0, 1.25)
    ax.set_xlabel('Error frente al WRF a 3 km (relativo al GFS = 1)')
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.45, -0.28), ncol=2)
    ax.spines[['top', 'right']].set_visible(False)
    st.pyplot(fig)
with c2:
    st.dataframe(VALIDACION, hide_index=True)
st.caption('Error medio (RMSE) frente al modelo físico WRF a 3 km, en días que el modelo **no vio al entrenar** '
           '(16–30 de junio de 2024). El de temperatura baja de 3.7 °C a 0.9 °C. Medido con una sola red; el modelo final '
           '(mezcla de 48 redes y un proceso gaussiano) es mejor: 0.51666 en el leaderboard de Kaggle.')

with st.expander('¿Cómo decide Chakra 3K?'):
    st.markdown(agro.__doc__.split('Umbrales', 1)[1].replace('\n- ', '\n\n- '))
    st.markdown('**De dónde sale:** pronóstico GFS de Open-Meteo (27 km, cada hora) → modelo de downscaling del equipo '
                'Deep Thinkers, el mismo con el que competimos en Kaggle → temperatura, humedad y viento cada 3 km → reglas '
                'de arriba en el píxel de tu chacra. El modelo no pronostica lluvia: antes de fumigar, revisa si va a llover.\n\n'
                '**Hora 19:00:** en la data de entrenamiento el WRF se reinicia cada día a las 00 UTC (19:00 en Lima) y esa hora '
                'tiene un salto artificial; Chakra 3K la reemplaza por el promedio de las 18:00 y las 20:00.')
