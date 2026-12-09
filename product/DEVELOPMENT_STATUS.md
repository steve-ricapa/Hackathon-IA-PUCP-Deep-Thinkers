# Estado de desarrollo V1

**Fase 6, parcial:** GFS recarga un paisaje por hora en el mismo frente; snapshots cada cinco minutos, con rechazo de horas ausentes y del borde del dominio. Ejecución de 3 h por API: 36 snapshots, tres campos, 4,15 s; otra de 12 h desde navegador. VPD GFS disponible como indicador atmosférico. La superposición compara resultados guardados por tiempo transcurrido y no certifica que estén pareados. Faltan WorldCover/Copernicus, FIRMS y modelo IA verificable. Captura: `C:/Users/steve/AppData/Local/Temp/opencode/fire-phase6-vpd-comparison.png`.

**Fase 5:** se verificó desde API y navegador un escenario GFS → NetCDF → ForeFire 2.6.0 Rothermel con DEM oficial interpolado, viento GFS espacial y combustible uniforme supuesto, 12 frames en seis minutos. Se verificaron cinco contrastes sintéticos independientes de viento, pendiente y combustible. En ensayo aparte la recarga de viento 2→8 m/s conservó el frente; el flujo de producto aún no habilita evolución meteorológica temporal. No hay WorldCover/Copernicus/centros poblados ni comparación GFS/IA. Captura local `C:/Users/steve/AppData/Local/Temp/opencode/fire-phase5-landscape.png`. Salidas históricas de fases anteriores que describan terreno plano se refieren al modo anterior/diagnóstico.

**Fase 4:** consulta real Open-Meteo 2026-12-07 19:08 UTC: matriz `(24,17,13,4)` para 19 UTC–18 UTC siguiente; T/RH/U/V se guardan en caché y se muestran en mapa con hora seleccionable y resolución ~27 km. La grilla es visual: el motor aún recibe un único punto y hora. Rothermel 2.6.0 se integró en la API/UI usando fila 1 del combustible de prueba oficial (no calibrado), humedad de combustible Md=0.1 supuesta, terreno plano, seis minutos, 12 perímetros; API y navegador verificados. Una prueba pareada de viento uniforme girado cambió la dirección del frente; no demuestra sensibilidad espacial o temporal. Capturas locales `C:/Users/steve/AppData/Local/Temp/opencode/fire-v4-wind-final.png` y `fire-v4-rothermel-final.png`. Motor: una ejecución API 3,51 s. Sin IA por faltantes de artefactos; sin DEM físico, combustible espacial, FIRMS, exposición ni comparación pareada.

**Fase 3:** smoke test sintético Rothermel completado, con combustible del ejemplo oficial y sin DEM real; permanece fuera del modo de producto. La persistencia en `app-cache` se verificó creando 12 frames, reiniciando el backend y recuperando el mismo identificador vía API y selector en navegador, sin recalcular. Tiempo medido de esa ejecución: 1,568 s (una observación, no benchmark). El encuadre por geometría y la vista regional están implementados; captura `C:/Users/steve/AppData/Local/Temp/opencode/fire-phase3.png`. Los artefactos IA no cambiaron: faltan `ensemble.pt`, hash confiable y GP; no se abrió test.

**Actualización fase 2:** ForeFire 2.6.0 se instaló y ejecutó en Linux con los ejemplos oficiales `Iso` y `WindDriven` con arrays sintéticos. API y frontend arrancaron vía Docker; la API produjo 12 frames tanto con viento sintético como con GFS actual. El escenario GFS probado usó U=3.5096/V=1.0730 m/s, primera hora 2026-12-07 18 UTC, viento constante, combustible uniforme supuesto `vv_coeff=0.1`, terreno plano. Área encerrada final 8.591,97 m²; no es superficie quemada ni validación predictiva. En navegador se comprobó iniciar simulación y activar reproducción; captura tras ajuste de elevación y cámara en `C:/Users/steve/AppData/Local/Temp/opencode/fire-simulation-final.png`: el perímetro sigue siendo visualmente pequeño; falta mejorar la presentación. Filas de abajo son históricas de la fase anterior.

| Funcionalidad | Estado | Evidencia / bloqueo |
|---|---|---|
| React + Vite + TypeScript, layout cartográfico claro | Implementado sin verificar | `frontend/src`; no hay Node local para compilar ni navegador de prueba ejecutado. |
| Cesium, mapa OSM, selección de punto y malla DEM oficial | Parcialmente implementado | `landscape/terrain` sirve DEM si `static.npz` está montado; Cesium render no verificado. Sin token/terreno global. |
| FastAPI, OpenAPI, readiness, dominio, metadata | Implementado sin verificar | `backend/app/main.py`; FastAPI/Pydantic ausentes en entorno. |
| Open-Meteo GFS → normalización exacta → predictor 60/40 | Parcialmente implementado | Adaptador y contrato en código; bloqueado por `ensemble.pt`, SHA confiable, caché GP y dependencias. No hay llamada ni inferencia ejecutada. |
| Persistencia de caché y preparación GP segura | Implementado sin verificar | NPZ no-pickle y manifest con escritura atómica; script no ejecutado. |
| Focos NASA FIRMS | No implementado | El API informa sin detecciones/adaptador; no inventa datos. |
| Modo de demostración reproducible | No implementado | No hay caso autorizado congelado con pesos y salidas verificadas; no se empaquetan datos ni resultados sintéticos. |
| ForeFire, perímetros y ciclo de trabajos | No implementado | No verificada instalación/licencia/API; POST devuelve 503, sin perímetro ficticio. |
| Comparación meteorológica/propagación GFS vs IA | No implementado | No existe motor ni resultados pareados. |
| Combustible, exposición, centros poblados | No implementado | No hay fuente/correspondencia validada. |
| Docker Compose | Implementado sin verificar | Definición y Dockerfiles creados; `docker compose build/up` no ejecutados. |
| Lockfile frontend | No implementado | `package.json` fija versiones directas; falta `package-lock.json` para fijar también el árbol transitivo. |
| Verificación de navegador y captura | No implementado | Requiere frontend compilado y backend ejecutándose. |

## Verificaciones locales de esta iteración

- **4 tests `unittest` pasaron**: conversión Open-Meteo y unidades, orientación/vector U/V, bounds/orden del grid estático sintético y claves de caché.
- **11 módulos Python parsean** y `docker compose config --quiet` valida la configuración.
- El dominio se leyó desde el `static.npz` oficial del worktree original, sin abrir ningún otro NPZ: grillas 17×13 y 70×35, bounds WRF `lat −10.26420…−8.40310`, `lon −78.03300…−77.10360`.
- `docker compose build frontend` no pudo empezar: Docker Desktop Linux Engine no está activo (`npipe ... dockerDesktopLinuxEngine: The system cannot find the file specified`). No hay Node local (`node: command not found`), FastAPI/Pydantic/SciPy no están instalados, y `pyforefire` no está instalado.
- Bases/guía de Drive no fueron legibles en esta sesión (redirección a login); páginas de ForeFire y FIRMS agotaron timeout. Esas fuentes deben revisarse desde acceso autorizado.

## Bloqueos prioritarios

1. Confirmar con el propietario el checkpoint B que corresponde a la entrega y su SHA-256 de origen; no inferirlo de leaderboard.
2. Montar datos oficiales permitidos, preparar GP una vez con `prepare_model.py` y comprobar inferencia CPU real.
3. Verificar ForeFire en Linux, API Python, licencia, modelo de fuego y entradas meteorológicas aceptadas; acordar la integración física antes de generar perímetros.
4. Instalar/build con lockfile frontend, levantar Docker y hacer prueba visual y vertical real. Actualmente no hay Node ni FastAPI en el entorno y no se instalaron dependencias.
