# Arquitectura implementada

Monolito modular en dos contenedores. `frontend` compila React + TypeScript + Vite y sirve estáticos con Nginx; `backend` expone FastAPI, OpenAPI y los adaptadores científicos. No hay base de datos, cola externa ni microservicios. Un volumen Compose conserva la caché científica. No hay aún trabajos/perímetros que persistir.

```text
React/Cesium → Nginx /api → FastAPI
                         ├─ datos.gfs → Open-Meteo gfs_global
                         ├─ modelo.final.ModeloFinal (CPU; hash requerido)
                         ├─ static.npz → cobertura y malla DEM
                         └─ simulación → HTTP 503 explícito (ForeFire no verificado)
```

Contratos: `GET /api/v1/health`, `/readiness`, `/domain`, `/landscape/metadata`, `/landscape/terrain`, `/weather/metadata`, `/weather/field`; `POST /weather/refresh`; `GET /hotspots`; `POST /simulations`. API de simulación valida dominio y horizontes, pero no acepta ni devuelve resultados mientras no haya motor verificado. No se añadieron endpoints vacíos para jobs/comparación.

La caché meteorológica usa SHA-256 de parámetros (modelo, horizonte, coordenadas GFS, offsets, preprocesamiento y variante de modelo), TTL de una hora y NPZ sin objetos. Escritura atómica mediante archivo temporal + `os.replace`. La carga del modelo se hace una vez, serializada con lock. La app no cae a GFS a resolución gruesa si la IA falta.

`MODEL_SHA256` es obligatorio y se compara con el archivo antes de cargarlo. El script de preparación del GP usa solo el train y guarda caché/manifiesto en volumen. El artefacto B requiere confianza externa del checksum, porque el código heredado lo carga con pickle de PyTorch.
