# Simulador experimental de incendios forestales

Piloto para explorar cómo cambia la propagación simulada al usar distintas fuentes meteorológicas en Huaraz, Áncash. No es un pronóstico de incendios ni una herramienta de emergencia. El simulador es independiente de Chakra 3K.

## Abrir el piloto

1. Abre `http://localhost:8080`. La vista regional de Huaraz usa imágenes Esri sobre el DSM Copernicus GLO-30 corregido a altura elipsoidal con EGM2008.
2. En la primera visita puedes seguir el recorrido o explorar por tu cuenta. **Cómo usar** lo vuelve a abrir. Elige un punto en el mapa, la duración y el pronóstico, y pulsa **Simular propagación**. El panel muestra los resultados cuando termina; **Configurar otro escenario** conserva el resultado visible mientras eliges otro punto.
3. Usa **Comparar ambos pronósticos** para ejecutar ambos escenarios sobre el mismo paisaje con el mismo lote GFS. Para repetir una comparación sin solicitar meteorología, abre `http://localhost:8080/?demo=<id>` o pega el identificador en **Abrir resultados guardados**. Las URLs de demo no abren automáticamente el recorrido. El mapa satelital sigue necesitando conexión.

## Inicio tras la autorización de ejecución

Configura `.env` a partir de `.env.example`, apuntando `DATA_SOURCE_DIR` y `MODEL_SOURCE_DIR` a directorios privados. Descarga los cinco pesos del equipo con `python product/backend/scripts/download_v19_weights.py <MODEL_SOURCE_DIR>` (requiere `requests`). El backend solo monta `train.npz` y `static.npz` del conjunto oficial. No copies a Git datos, pesos, cachés, demostraciones ni claves. Sigue [el procedimiento de preparación](POST_GAME_VERIFICATION.md) para la caché GP v19 y el terreno. Conserva el volumen `fire-simulator-v1_app-cache` al ejecutar `docker compose -p fire-simulator-v1 up --build -d --wait`.

Para repetir la verificación end-to-end con un pronóstico nuevo: `python product/backend/scripts/verify_live_v19.py <carpeta-privada>` (requiere `numpy` y `requests`). Guarda el JSON comprobado por SHA-256 en el volumen y en la carpeta privada indicada. Para restaurarlo, copia el JSON sin cambiar su nombre a `/app/cache/replays/` y abre su ID; no necesita los registros separados de simulación.

**Límites:** Rothermel usa viento espacial por hora, relieve y combustible indicativo no calibrado. T, RH y VPD son diagnósticos; no intervienen directamente en la propagación. Los perímetros simulan áreas encerradas, no áreas quemadas observadas. La comparación no mide habilidad predictiva.

**Navegación:** clic para elegir un punto, arrastre izquierdo para desplazar, rueda para acercar y arrastre derecho, central o con Ctrl para orbitar e inclinar. La brújula restablece el norte. La capa «Tiempo de llegada» muestra la primera inclusión por intervalos de tiempo; está desactivada por defecto.

**NASA FIRMS (optativo):** solicita una clave gratuita en [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/map_key/), configura `FIRMS_MAP_KEY` en el `.env` local y recrea el backend con Compose. El estado aparece en «Fuentes y supuestos»; la consulta VIIRS se hace bajo demanda desde el servidor. No publiques la clave. Las detecciones son anomalías térmicas, no perímetros confirmados.

Para la presentación: [resumen](PRESENTATION.md). Para interpretar las salidas: [notas científicas](SCIENTIFIC_NOTES.md) y [fuentes](DATA_SOURCES.md). El [historial de desarrollo](DEVELOPMENT_STATUS.md) describe fases previas, no el estado actual.
