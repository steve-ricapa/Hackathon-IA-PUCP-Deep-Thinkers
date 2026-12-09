# NINA · planificación ante incendios forestales

**Equipo Deep Thinkers · Hackathon IA PUCP 2026**

NINA ayuda a **analistas de gestión de riesgos y responsables de brigadas forestales** a explorar qué sectores podrían alcanzar distintos escenarios de propagación en Huaraz, Áncash. Compara el viento del GFS (~27 km) con el de v19 (~3 km) sobre el mismo terreno 3D y permite identificar sectores que conviene revisar al planificar recursos de contención. Es apoyo experimental a la planificación: **no pronostica dónde ocurrirán incendios ni sustituye el mando de emergencias**.

## Instalación rápida de NINA

**Configuración recomendada para la evaluación:** PC x86-64 con **16 GB de RAM o más**, **8 GB disponibles para Docker** y **4 hilos de CPU libres**. También se necesitan Docker con Compose v2, 15 GB libres en disco, conexión a Internet y un navegador con WebGL 2. No requiere GPU. Estas son recomendaciones, no mínimos certificados.

**Reserva tiempo antes de la revisión.** La primera preparación tardó **17 min 31 s** en un clon limpio con los datos oficiales ya copiados y las dependencias de Docker disponibles. La primera inferencia v19 en CPU, sin un pronóstico en caché, tardó **entre 9 y 15 min** en las pruebas del equipo. La compilación de Docker y la descarga de los datos de Kaggle van aparte.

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

**Antes de la demo:** comprueba que `docker compose -p nina ps` muestre ambos servicios como `healthy`, que [la API de disponibilidad](http://localhost:8080/api/v1/readiness) devuelva `ready: true` y que el mapa indique **Copernicus GLO-30 3D · Huaraz**.

### Simular y comparar

1. Usa el punto inicial cerca de Huaraz (aprox. **−9,548°, −77,551°**) y elige **1 hora** para la primera prueba. Deja seleccionada **IA v19 — 3 km** y **Actual · Open-Meteo**. Reducir las horas simuladas reduce el trabajo de ForeFire, pero no el contexto que necesita v19 para su primera inferencia.
2. Pulsa **Simular propagación** para ver el perímetro y recorrer el tiempo, o **Comparar ambos pronósticos** para aplicar GFS y v19 al mismo punto, horizonte y paisaje. Las capas muestran viento, temperatura, humedad y sequedad. La diferencia de perímetros no mide precisión.
3. **Para una revisión en vivo**, prepara el pronóstico antes: con **IA v19** y **Actual** seleccionados, pulsa **Opciones avanzadas → Explorar el pronóstico actual sin simular**. Después selecciona **Demo · último lote local** y simula o compara sin repetir la inferencia. NINA indica la fecha del lote; no lo presenta como pronóstico actualizado. Un clon nuevo no trae un lote precargado.

### Tiempos y solución de problemas

- **Clon limpio, volúmenes nuevos y dependencias Docker reutilizadas:** 73,3 s para los pesos, 15 min 24 s para el GP, 35,9 s para el terreno y **1 min 9 s** para compilar con las dependencias disponibles y arrancar ambos servicios. No incluye la descarga de Kaggle ni una compilación de dependencias sin caché.
- **Prueba de punta a punta en ese clon:** con cuatro hilos configurados, el primer pronóstico de Open-Meteo procesado por v19 tardó **9 min 9 s** desde la API (8 min 46 s de inferencia CPU). Con el pronóstico ya listo, la comparación de **3 horas simuladas** entre GFS y v19 con ForeFire Rothermel tardó **6,1 s**. También se verificaron las capas meteorológicas y la reproducción guardada. Son mediciones de un escenario, no garantías para cualquier ubicación o equipo.
- **Si la propagación tarda:** mientras calcula, NINA bloquea los clics repetidos. Puedes consultar `docker compose -p nina logs -f backend`; pulsa `Ctrl+C` para dejar de ver los logs sin cancelar el cálculo. Si la inferencia terminó pero la propagación falló, prueba un punto distinto dentro del piloto con **Demo · último lote local** para evitar otro cálculo de v19.
- **PC con más CPU:** prueba `FORECAST_CPU_THREADS=6` (u `8` si tienes al menos 8 hilos libres en Docker) en `.env` **antes** de preparar y arrancar. Docker Desktop o WSL 2 deben tener asignados esos recursos; la variable no los añade por sí sola. Deja margen para el navegador y el sistema. No se ha medido la mejora con más hilos; en una laptop, deja el valor predeterminado de `4`.
- **Kaggle devuelve `401` o `403`:** verifica que tu sesión esté activa y que hayas aceptado las reglas de la competencia. Si la CLI sigue fallando, descarga los dos archivos desde la pestaña **Data** con un navegador autenticado.
- **IA no disponible:** termina el comando de preparación y recarga. Revisa `http://localhost:8080/api/v1/readiness` para ver qué falta. NINA no cambia a GFS por su cuenta.
- **Drive bloqueado o sin cuota:** puedes bajar los archivos exactos desde [los enlaces del equipo](models/README.md), configurar `MODEL_SOURCE_DIR` en `.env` y repetir la preparación. Se verifican los hashes antes de usarlos.
- **Primera compilación lenta:** Docker descarga dependencias públicas. Si se interrumpe, repite el mismo comando, sin `--no-cache`, para reutilizar las capas completadas. No hay imágenes públicas verificadas en GHCR. El GP y el pronóstico procesado se mantienen locales; la entrega no incluye un paquete de demo precargado.
- **Puerto ocupado o poca memoria:** usa otro `FRONTEND_PORT` en `.env`, o detén cargas pesadas ajenas a la prueba. Usa `docker compose -p nina logs --tail 100 backend` para diagnosticar. `docker compose -p nina stop` conserva datos y resultados.

**Arquitectura:** React/Cesium → Nginx → FastAPI → v19 (Open-Meteo) y ForeFire; perfiles del terreno y cachés en volúmenes locales. [Manual](product/README.md) · [Arquitectura](product/ARCHITECTURE.md) · [Fuentes de datos y licencias](product/DATA_SOURCES.md).

## Submission de Kaggle (separada de NINA)

La submission final reportó **0,51832**. Para reproducirla, sigue el [orden y las instrucciones de los notebooks](train/README.md), desde `submission_notebook.ipynb` hasta `recencia_v19.ipynb`, con los [artefactos oficiales](models/README.md) y datos autorizados por la competencia. No uses pronósticos de Open-Meteo para entrenar, evaluar o producir esa submission. La instalación de NINA nunca la ejecuta ni la envía.

## Reglas de datos

- El modelo se entrenó **solo con la data oficial** de la competencia.
- NINA usa el pronóstico GFS de Open-Meteo para simular, no para entrenar el modelo.
- La data de Kaggle no se redistribuye: por eso cada usuario la baja a `data/`.
- No hay claves de API en el código.

## Equipo

Steve Ricapa · Jean Luka Terrazo Santiago · Juan David Velo Poma · Jean Piero Huaylla.

## Licencia y referencia

MIT (ver `LICENSE`).

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution
climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial
Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
