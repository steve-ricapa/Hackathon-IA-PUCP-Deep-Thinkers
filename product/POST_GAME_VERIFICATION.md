# Preparación y verificación del piloto

Esta guía conserva el plan de verificación original y sus advertencias. Los resultados del cierre se registran por separado en la bitácora. Mantener CPU como dispositivo por defecto.

## Modelo v19

- Fuente: `deep-thinkers/main` `8caa2fa` (implementación `app/modelo_final.py`, commit `6d3d1ef`). El equipo reporta 0,51832; aquí no se ha reproducido.
- El checkpoint B y las dos redes de semilla 0 se descargaron previamente y tienen manifiesto local. Faltan `recencia_unet_sin_s1000.pt` y `recencia_unet_tau45_s1000.pt` (aprox. 166 MB cada uno). Solo tras autorización de descarga: `python product/backend/scripts/download_v19_weights.py <directorio_privado_checkpoints>`. Los hashes calculados no prueban autenticidad independiente. Si una descarga queda interrumpida, conservar y revisar el `.part`; el script nunca sobrescribe uno existente.
- Revisar los cinco archivos en contenedor aislado sin red, credenciales ni Docker socket mediante `torch.load(..., weights_only=True)` y `load_state_dict` estricto, antes de cualquier inferencia. El código del producto usa la carga restringida.
- v19 usa GP τ=60 y lambda ×0,5; **la caché parcial v17 no es reutilizable**, aunque cambie de nombre. En un directorio privado nuevo, montar solo `train.npz`, `static.npz` y el código v19; establecer `GP_WORK_DIR` y ejecutar `product/backend/scripts/prepare_v19_gp.py` en CPU con límites explícitos. Conservar el recibo para reanudar solo con los mismos hashes. Tras terminar, usar `register_v19_gp.py <ruta_gp_cache_tau60_lam05.npz>` con el volumen de caché del producto. Nunca ejecutar el `__main__` del código original: abre `test.npz`.

## Terreno e imágenes

Cesium necesita **un proveedor real de elevación**, no solo la imagen satelital. Configurar `VITE_TERRAIN_URL` para terrain tiles Cesium compatibles con CORS y verificar su fuente/datum, o `VITE_CESIUM_ION_TOKEN` de navegador restringido a World Terrain. Sin ellos la interfaz anuncia elipsoide plano; no hay garantía de relieve. El token se incorpora al frontend, por lo que no debe ser administrativo. Revisar condiciones y créditos de Esri World Imagery antes de la presentación; verificar CORS, cobertura y disponibilidad. El acceso y la calidad no se han probado en esta fase.

El DSM Copernicus también se puede preparar localmente para Cesium, **sin ion ni CTB**. El generador usa Rasterio, NumPy y SciPy, recorta el piloto, convierte metros ortométricos EGM2008 a metros elipsoidales con `h = H + N` usando un GeoTIFF georreferenciado de ondulación `N`, y publica un directorio atómico con hashes, disponibilidad y teselas `heightmap-1.0` (nivel máximo 13, ≈38 m de muestreo por vértice en Huaraz; la malla física sigue a 200 m). Se rechazan datos no finitos. En el margen **fuera** del piloto la altura se funde hacia el elipsoide y no representa elevaciones reales allí. Obtener una rejilla EGM2008 de referencia autorizada y comprobar su signo, unidades y cobertura; los metadatos del script no certifican el datum por sí solos.

Tras autorización, en el backend con su caché y el raster geoidal disponible, ejecutar `python /app/scripts/build_local_terrain.py --dem /app/cache/territory/copernicus.tif --geoid <rejilla-egm2008.tif> --geoid-source <fuente-y-versión> --output /app/cache/terrain-tiles`. Si ese directorio ya existe, preparar uno distinto y sustituirlo solo después de verificarlo. Con `VITE_TERRAIN_URL` y token vacíos, Cesium intenta el endpoint local. Confirmar `layer.json`, gzip, niveles, vecinos, alturas en puntos de control y oclusión con Cesium 1.128. No se ha generado terreno en esta fase.

## Capas auxiliares y reproducción

- FIRMS: configurar `FIRMS_MAP_KEY` solo en el backend; la interfaz consulta bajo demanda la API de Área VIIRS NOAA-20, no hace descargas globales. Probar 200 con cero registros, fallo upstream y selección de anclaje; las detecciones son anomalías térmicas.
- Exposición: preparar un GeoJSON **público y licenciado** de WGS84 recortado en `/app/cache/territory/exposure.geojson`, con `source`, `license` a nivel raíz y `properties.kind` `settlement`, `road` o `infrastructure`. El endpoint cruza el snapshot solicitado con un índice espacial; no incluye datos poblacionales.
- Exportación privada: una comparación completada guarda un JSON en `/app/cache/replays/<sha256>.json`. Conservarlo en privado; para restaurarlo en otro caché local, copiar el JSON con su nombre original y abrir su identificador en la interfaz. No es un paquete totalmente offline de cartografía: no incorpora mosaicos satelitales, tiles locales ni capas externas. No publicar las predicciones ni archivos privados.

## Después de autorizar ejecución

1. Descargar e inspeccionar los dos checkpoints nuevos y revisar su manifiesto; preparar y registrar el GP v19 en CPU.
2. Configurar rutas oficiales de `train.npz` y `static.npz`, directorio privado de pesos, y terreno/imagen autorizados; reconstruir los dos contenedores sin activar GPU.
3. Ejecutar `python -m unittest discover -s product/backend/tests -p 'test_*.py'` con dependencias instaladas; incluye `test_local_refinement.py`. Revisar fallos antes de habilitar el producto.
4. Solicitar inferencia con GFS actual. Comprobar shape `(N,70,35,4)`, ejes, horas, RH/T/U/V, unidades y finitud; anotar tiempos y hashes, sin inferir que el score público se reprodujo.
5. Ejecutar Rothermel GFS y v19 y luego la comparación de una acción. Verificar firma, timestamps, igualdad de territorio y motor, intersección y áreas, sin interpretarlas como validación de precisión.
6. En navegador, inspeccionar terreno inclinado, atribuciones, selección, profundidad, polígonos sobre montañas y huecos, cámara, partículas de viento, rendimiento, evolución y capas. Hacer capturas reales solo entonces. Revisar alineamiento horizontal/vertical del DSM físico y del terreno visual.
7. Comprobar persistencia, reproducción y manejo de fallos de red, ausencia de token, geometrías inválidas y bordes del piloto. No modificar `main`, abrir `test.npz`, generar submissions ni hacer push.

**Regresión visual:** con el mismo escenario, comparar vista cenital y oblicua desde ambos lados de una cresta. El tramo detrás de la cresta debe desaparecer sin elevar líneas ni rellenos; los huecos deben mostrar el mapa y los frentes separados deben seguir separados. Mover la línea de tiempo y activar llegada: cada banda debe representar solo su primera inclusión observada en snapshots. Cambiar a viento calmo y a campo uniforme conocido, luego ocultar la pestaña y desmontar el visor; comprobar dirección, ausencia de trazas estáticas, pausa y liberación de recursos. Repetir sin tiles locales, en el borde del piloto y con una tesela no disponible, verificando que la interfaz no anuncie relieve donde no lo tiene. Estas comprobaciones están pendientes.

### Comandos orientativos, **solo después de autorización** (Git Bash, Windows)

Las rutas deben revisarse antes de ejecutarlos. El segundo directorio GP debe ser nuevo y distinto de la caché parcial v17. Los comandos no conceden acceso GPU al contenedor.

```bash
# Descargar/verificar los cinco pesos con el Python que ya tiene requests.
C:/Users/steve/Desktop/Hackathon-IA-PUCP-2026/.venv/Scripts/python.exe \
  product/backend/scripts/download_v19_weights.py .private/experiments/steve-v17-integration/checkpoints

# Tras inspeccionar los pesos con weights_only=True, preparar la imagen y el producto.
DATA_SOURCE_DIR='C:/Users/steve/Desktop/Hackathon-IA-PUCP-2026/data' \
MODEL_SOURCE_DIR="$(pwd)/.private/experiments/steve-v17-integration/checkpoints" \
docker compose -p fire-simulator-v1 up --build -d --wait

# Preparar GP separado, solo CPU; montar exclusivamente train y static.
mkdir -p .private/experiments/steve-v19-integration/gp
MSYS_NO_PATHCONV=1 docker run --rm --network none --memory 5g --cpus 4 \
  -e CUDA_VISIBLE_DEVICES='' -e OPENBLAS_NUM_THREADS=2 -e GP_WORK_DIR=/gp \
  -v "$(pwd)/.private/experiments/steve-v19-integration/gp:/gp" \
  -v 'C:/Users/steve/Desktop/Hackathon-IA-PUCP-2026/data/train.npz:/app/data/train.npz:ro' \
  -v 'C:/Users/steve/Desktop/Hackathon-IA-PUCP-2026/data/static.npz:/app/data/static.npz:ro' \
  fire-simulator-v1-backend python /app/scripts/prepare_v19_gp.py

# Registrar solo después del éxito completo del comando anterior.
MSYS_NO_PATHCONV=1 docker run --rm --network none --volumes-from fire-simulator-v1-backend-1 \
  -v "$(pwd)/.private/experiments/steve-v19-integration/gp:/gp:ro" \
  fire-simulator-v1-backend python /app/scripts/register_v19_gp.py /gp/gp_cache_tau60_lam05.npz
```

Para el terreno se usó `https://cdn.proj.org/us_nga_egm08_25.tif` (NGA EGM2008, 2,5 minutos de arco; SHA-256 `4191d471eefebf24091b56dbc604353cb3b8cf8cc70e448bb9ae56a272bef17a`). Los rasters del piloto se pueden preparar con `docker compose -p fire-simulator-v1 exec -T backend python -c "from app.territory import cached_tile; cached_tile('copernicus'); cached_tile('worldcover')"`. Monta la rejilla en solo lectura al ejecutar el generador sobre el volumen `fire-simulator-v1_app-cache`.
