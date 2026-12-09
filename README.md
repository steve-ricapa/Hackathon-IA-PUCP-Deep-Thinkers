# 🌱 Chakra 3K · el clima de tu chacra, a 3 km

> **Prototipo adicional:** [Simulador experimental de incendios forestales](#simulador-experimental-de-incendios-forestales) (independiente de Chakra 3K).

**Equipo Deep Thinkers · Hackathon IA PUCP 2026**

Chakra 3K le dice a un agricultor del **Callejón de Huaylas** (Áncash) qué hacer en su chacra los próximos 3 días:

- ❄️ **Heladas:** qué noche hiela en *su* chacra, a qué hora y qué tan fuerte, para cubrir o regar a tiempo.
- 🧴 **Fumigación:** en qué horas el viento y la humedad dejan fumigar sin que el producto se pierda por deriva o evaporación.
- 💧 **Riego:** qué días la atmósfera pide más agua y a qué hora regar para perder menos (y cuándo no hace falta porque va a llover).
- 📲 **WhatsApp:** el plan en un mensaje corto, listo para mandar.
- 🌾 **Por cultivo:** la alerta de helada cambia según el cultivo (papa, maíz, quinua antes o durante la floración).
- 🏘️ **Vista de la comunidad:** todos los pueblos del Callejón en una tabla, para la agencia agraria o la cooperativa.
- 🗺️ **Mapa:** elige tu chacra con un clic, en cualquier píxel de 3 km del dominio.
- 🗣️ **Quechua:** los mensajes de WhatsApp también en runasimi de Áncash (traducción preliminar).
- 📅 **Caso real (2024):** en febrero–junio de 2024, 3 de cada 4 alertas de helada del pronóstico de 27 km habrían
  sido falsas y una de cada tres heladas reales no se habría visto, frente al WRF a 3 km que Chakra 3K reproduce.

El pronóstico global (GFS) ve el Callejón en cuadrados de **27 km**: mezcla el fondo del valle (2500 m) con las
laderas y los nevados (más de 5000 m). Chakra 3K lo baja a **3 km** con el mismo modelo de IA con el que competimos
en Kaggle, y aplica reglas agronómicas en el píxel de la chacra. En días que el modelo no vio al entrenar, el error de
temperatura baja de 3.7 °C (GFS) a 0.9 °C.

| | |
|---|---|
| **Video pitch** | _[link al video]_ |
| **Reporte del producto** | [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) |
| **Modelo** | [`train/README.md`](train/README.md) · **0.51832** en el leaderboard público de Kaggle |
| **Integrantes** | Steve Ricapa · Jean Luka Terrazo Santiago · Juan David Velo Poma · Jean Piero Huaylla |

## Cómo usarlo

Se ejecuta en local (Windows, macOS o Linux; no necesita GPU).

**1. Clona el repositorio e instala las librerías**

```bash
git clone https://github.com/steve-ricapa/Hackathon-IA-PUCP-Deep-Thinkers.git
cd Hackathon-IA-PUCP-Deep-Thinkers
python -m venv .venv
.venv\Scripts\activate            # Windows  (en macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Baja la data de la competencia** a `data/` (desde la pestaña *Data* de Kaggle, o con la API):

```bash
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

En Windows también puedes descomprimir el zip con el Explorador. Deben quedar `data/train.npz`, `data/test.npz` y
`data/static.npz`.

**3. Baja los pesos grandes** desde los links de [`models/README.md`](models/README.md) y guárdalos en `models/`:
`ensemble.pt` (~394 MB) y las cuatro U-Net de recencia `recencia_unet_sin.pt`, `recencia_unet_tau45.pt`,
`recencia_unet_sin_s1000.pt` y `recencia_unet_tau45_s1000.pt` (~166 MB c/u).

**4. Prepara el modelo (una sola vez, 10–20 min)** y abre la app:

```bash
python app/modelo_final.py        # ajusta el proceso gaussiano con data/train.npz y lo guarda en models/gp_cache_tau60.npz
streamlit run app/app.py          # se abre en el navegador: http://localhost:8501
```

En la app eliges tu chacra (de la lista, con un clic en el mapa o por coordenadas), tu cultivo y la fuente:

- **Pronóstico actual:** baja el GFS más reciente de Open-Meteo (gratis, sin clave). Se guarda en caché una hora.
- **Demo sin internet:** usa el GFS de julio de 2024 de la data de la competencia.

## Qué hay adentro

```text
GFS (Open-Meteo, 0.25°)  →  modelo final (3 km)  →  reglas agronómicas  →  plan para la chacra  →  WhatsApp
  app/gfs_forecast.py        app/modelo_final.py       app/agro.py            app/app.py
                                  lluvia del punto (Open-Meteo) ↗  app/lluvia.py
```

| Carpeta | Contenido |
|---|---|
| `app/` | El producto: `app.py` (interfaz Streamlit), `agro.py` (reglas de heladas, fumigación y riego, y el mensaje de WhatsApp), `lluvia.py` (lluvia de Open-Meteo), `quechua.py` (mensajes en quechua), `caso_real.py` (análisis de 2024), `modelo_final.py` (la mezcla de Kaggle), `unet_jp.py`, `model.py` y `common.py` (las redes), `gfs_forecast.py` (descarga del GFS). |
| `train/` | Notebooks reproducibles de la submission final (solo data oficial), en orden: `submission_notebook.ipynb` (A + B, 60/40), `hora00_notebook.ipynb` (corrección de las 00 UTC) y `recencia_v19.ipynb` (recencia; `recencia_v17.ipynb` es la de respaldo y `recencia_v16.ipynb` una anterior). Experimentos y bitácora del modelo. |
| `models/` | Pesos: `ensemble.pt` y `recencia_unet_*.pt` en Drive (links en `models/README.md`); `unet_*.pt` (parte A de versiones anteriores) en el repo. |
| `data/` | La data de Kaggle (no se sube a GitHub). |
| `.streamlit/` | Colores de la app. |

**El modelo es el mismo de la submission final (v19, 0.51832):** 60 % *proceso gaussiano local* (Jean
Piero) + 40 % *ensamble de U-Net residuales* (Jean Luka), con dos ajustes: a las **00 UTC**, hora en que el WRF se
reinicia y es casi una interpolación del GFS, una regresión por píxel; y **recencia**, más peso a las últimas semanas
del train, que se parecen más a julio–agosto. Todo entrenado solo con la data oficial. Detalle en
[`train/README.md`](train/README.md).

## Simulador experimental de incendios forestales

Piloto para Huaraz, Áncash. Permite seleccionar un punto de inicio, reproducir los perímetros simulados en un mapa 3D y comparar el GFS de ~27 km con el pronóstico de ~3 km del modelo v19. Es una herramienta de exploración, **no** un pronóstico de incendios ni un sistema de alerta o evacuación.

- **Frontend:** React y Cesium muestran el terreno, las capas meteorológicas y la evolución del perímetro. Nginx sirve la web y reenvía las peticiones a la API.
- **Backend:** FastAPI obtiene GFS de Open-Meteo, usa v19 para el pronóstico de 3 km y ejecuta ForeFire sobre el paisaje del piloto. Las cachés y los resultados guardados se almacenan en un volumen local.

### Ejecutar con Docker

1. Instala Docker con Compose v2. Desde la raíz del repositorio, copia `.env.example` a `.env` (`cp .env.example .env` en Git Bash o `Copy-Item .env.example .env` en PowerShell).
2. Configura `DATA_SOURCE_DIR` y `MODEL_SOURCE_DIR` con tus rutas locales. Para usar IA v19, necesitas los archivos oficiales `train.npz` y `static.npz`, los cinco pesos del equipo y una caché GP v19 compatible registrada. Reutiliza una caché compatible si ya la tienes. Consulta la [guía de preparación](product/POST_GAME_VERIFICATION.md) para los artefactos y el terreno Copernicus. No subas datos, pesos, claves, cachés ni resultados privados a Git.
3. Arranca el simulador y abre [http://localhost:8080](http://localhost:8080):

   ```bash
   docker compose -p fire-simulator-v1 up --build -d --wait
   ```

   Para detenerlo sin borrar los resultados guardados, usa `docker compose -p fire-simulator-v1 stop`. El arranque de Docker no descarga pesos ni prepara el GP.

[Manual de uso](product/README.md) · [Arquitectura](product/ARCHITECTURE.md) · [Fuentes de datos](product/DATA_SOURCES.md) · [Resumen para la presentación](product/PRESENTATION.md)

## Reglas de datos

- El modelo se entrenó **solo con la data oficial** de la competencia.
- El GFS y la lluvia de Open-Meteo se usan **solo en el producto** (no para entrenar).
- La data de Kaggle no se redistribuye: por eso cada usuario la baja a `data/`.
- No hay claves de API en el código.

## Licencia y referencia

MIT (ver `LICENSE`).

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution
climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial
Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
