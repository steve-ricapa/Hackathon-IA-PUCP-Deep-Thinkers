# Fuentes de datos

| Fuente | Uso previsto/real | Resolución y disponibilidad | Licencia/atribución y límites |
|---|---|---|---|
| Dataset oficial de la hackathon (`data/train.npz`, `static.npz`) | Inferencia del modelo y DEM | GFS/WRF en grillas oficiales; static 70×35 en el dominio de Áncash | Se monta localmente; no se distribuye. No se abre `test.npz`. |
| Open-Meteo Forecast API, `gfs_global` | Adaptador de pronóstico actual, pendiente de ejecución con pesos disponibles | GFS ~0.25°; consulta horaria sobre grilla del contrato | Atribuir Open-Meteo; límites de cuota/retención del proveedor deben revisarse antes de despliegue. |
| OpenStreetMap tiles | Mapa base visible | Teselas web, requiere conexión | Atribución «© OpenStreetMap contributors» visible en la UI; cumplir Tile Usage Policy. |
| NASA FIRMS | Previsto, no integrado | VIIRS para Perú sujeto a API y disponibilidad | Requiere MAP_KEY backend, atribución y control de cuotas; no hay detecciones ficticias. |
| Copernicus DEM / ESA WorldCover / OpenStreetMap vectorial | Evaluadas como posibilidades, no descargadas ni incorporadas | Sin capa instalada | No se afirma cobertura, licencia o adquisición en esta iteración. |

ForeFire no es una fuente de datos; su versión, API Python, licencia y modelos disponibles aún están pendientes de verificación.
