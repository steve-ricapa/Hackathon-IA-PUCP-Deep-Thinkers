# NINA · planificación ante incendios forestales

**Equipo Deep Thinkers · Hackathon IA PUCP 2026**

NINA ayuda a **analistas de gestión de riesgos y responsables de brigadas forestales** a explorar qué sectores podrían alcanzar distintos escenarios de propagación en Huaraz, Áncash. Compara el viento del GFS (~27 km) con el de v19 (~3 km) sobre el mismo terreno 3D y permite identificar sectores que conviene revisar al planificar recursos de contención. Es apoyo experimental a la planificación: **no pronostica dónde ocurrirán incendios ni sustituye el mando de emergencias**.

## Instalación rápida de NINA

**Configuración recomendada para la evaluación:** Docker con Compose v2, contenedores Linux amd64, CPU de 4 hilos disponibles, 8 GB asignados a Docker (preferiblemente 16 GB de RAM en el equipo), 15 GB libres, Internet y navegador con WebGL 2. No requiere GPU para inferencia. No se ha certificado un mínimo inferior.

```sh
git clone https://github.com/steve-ricapa/Hackathon-IA-PUCP-Deep-Thinkers.git
cd Hackathon-IA-PUCP-Deep-Thinkers
```

**Si ya tienes los datos oficiales**, copia `train.npz` y `static.npz` a `data/`; no los vuelvas a descargar. Si no, inicia sesión en [Kaggle → Data](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data), pulsa **Join Competition**, acepta las reglas y descarga solo esos dos archivos. Si recibes un ZIP, extrae esos archivos directamente dentro de `data/`. No necesitas `test.npz`. Alternativa con la CLI oficial (`python -m pip install kaggle six` en un entorno virtual y `kaggle auth login`):

```sh
kaggle competitions download -c hackathon-ia-pucp-2026 -f static.npz -p data
kaggle competitions download -c hackathon-ia-pucp-2026 -f train.npz -p data
```

Desde la raíz, ejecuta estos dos comandos en orden. No necesitas crear `.env` para usar los valores predeterminados:

```sh
docker compose -p nina run --rm --build --no-deps backend python scripts/prepare_nina.py
docker compose -p nina up --build -d --wait
```

Abre **[http://localhost:8080](http://localhost:8080)**. La preparación obtiene y comprueba los cinco checkpoints de Drive, ajusta o reutiliza el GP oficial en CPU, obtiene Copernicus/WorldCover/EGM2008 y genera el terreno 3D. No ejecuta inferencia. Repite el mismo comando de preparación si se interrumpe; conserva los volúmenes. Las imágenes Esri se solicitan al navegar, no se redistribuyen. `.env.example` describe los ajustes opcionales; NASA FIRMS no es requisito.

### Simular y comparar

1. Elige un punto en el mapa y **1 hora** para la primera prueba. Deja seleccionada **IA v19 — 3 km** y **Actual · Open-Meteo**.
2. Pulsa **Simular propagación** para ver el perímetro y recorrer el tiempo, o **Comparar ambos pronósticos** para aplicar GFS y v19 al mismo punto, horizonte y paisaje. Las capas muestran viento, temperatura, humedad y sequedad. La diferencia de perímetros no mide precisión.
3. Tras completar una inferencia actual, **Demo · último lote local** permite calcular otros escenarios con ese pronóstico real anterior, sin otra inferencia ni nueva consulta meteorológica. La fecha del lote se indica en pantalla. Un clon nuevo no trae un lote precargado: no se redistribuyen salidas privadas.

### Tiempos y solución de problemas

- Mediciones de la entrega: **37,2 s** para descargar y verificar los cinco pesos y **35,3 s** para preparar el terreno en un volumen nuevo. Reutilizarlos tomó **1,5 s** y **0,2 s**, respectivamente. La instalación completa no se cronometró: Kaggle respondió `401` en la prueba limpia.
- Referencia del piloto anterior: **602 s** acumulados de las recetas del GP y **562,4 s** de inferencia CPU para 120 horas de contexto. Los tiempos varían por equipo y red. Consulta el [registro de validación](BITACORA.md#registro-de-investigaciones-en-curso).
- **Kaggle devuelve `401` o `403`:** verifica que tu sesión esté activa y que hayas aceptado las reglas de la competencia. Si la CLI sigue fallando, descarga los dos archivos desde la pestaña **Data** con un navegador autenticado.
- **IA no disponible:** termina el comando de preparación y recarga. Revisa `http://localhost:8080/api/v1/readiness` para ver qué falta. NINA no cambia a GFS por su cuenta.
- **Drive bloqueado o sin cuota:** puedes bajar los archivos exactos desde [los enlaces del equipo](models/README.md), configurar `MODEL_SOURCE_DIR` en `.env` y repetir la preparación. Se verifican los hashes antes de usarlos.
- **Primera compilación lenta:** Docker descarga dependencias públicas. Si se interrumpe, repite el mismo comando, sin `--no-cache`, para reutilizar las capas completadas. No hay imágenes públicas verificadas en GHCR. El GP y el pronóstico procesado se mantienen locales; la entrega no incluye un paquete de demo precargado.
- **Puerto ocupado o poca memoria:** usa otro `FRONTEND_PORT` en `.env`, o detén cargas pesadas ajenas a la prueba. Usa `docker compose -p nina logs --tail 100 backend` para diagnosticar. `docker compose -p nina stop` conserva datos y resultados.

**Arquitectura:** React/Cesium → Nginx → FastAPI → v19 (Open-Meteo) y ForeFire; perfiles del terreno y cachés en volúmenes locales. [Manual](product/README.md) · [Arquitectura](product/ARCHITECTURE.md) · [Fuentes de datos y licencias](product/DATA_SOURCES.md).

## Submission de Kaggle (separada de NINA)

La submission final reportó **0,51832**. Para reproducirla, sigue el [orden y las instrucciones de los notebooks](train/README.md), desde `submission_notebook.ipynb` hasta `recencia_v19.ipynb`, con los [artefactos oficiales](models/README.md) y datos autorizados por la competencia. No uses pronósticos de Open-Meteo para entrenar, evaluar o producir esa submission. La instalación de NINA nunca la ejecuta ni la envía.

## 🌱 Chakra 3K · el clima de tu chacra, a 3 km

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
