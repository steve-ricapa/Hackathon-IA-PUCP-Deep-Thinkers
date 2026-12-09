# Hackathon IA PUCP 2026 — Investigación, experimentación y desarrollo

## Skills locales

En futuras fases de experimentación, los agentes deben cargar las skills locales pertinentes por ID:

- `writing-plans`: definir hipótesis, cortes cronológicos, criterios de selección y pruebas antes de implementar. Omitir referencias a subskills no instaladas.
- `scientific-critical-thinking` y `statistical-analysis`: revisar fuga temporal y dependencia entre observaciones, reservar un bloque independiente para la evaluación final y comparar modelos en las mismas horas y píxeles. Reportar score oficial cada tres horas UTC y RMSE de RH/T/U/V.
- `scikit-learn`: utilizar para ajuste y preprocesamiento cuando corresponda.
- `geopandas`: utilizar para análisis geoespacial vectorial pertinente.
- `scientific-visualization`: utilizar para gráficas, visualizaciones y diagnósticos.
- `verification-before-completion`: comprobar contratos, artefactos, funcionalidades y métricas mediante verificaciones reproducibles antes de reportar resultados.

Las instrucciones del proyecto y del usuario prevalecen sobre las recetas de las skills.

## Gestión de datos y recursos

- Utilizar exclusivamente los datos oficiales de la competencia para entrenar, ajustar, evaluar y generar predicciones destinadas a Kaggle.
- Mantener las salidas experimentales de cada agente en rutas diferenciadas bajo `.private/experiments/`.
- No publicar datos restringidos, credenciales, predicciones privadas ni salidas de notebooks que los contengan.
- No acceder a credenciales para aplicar las skills ni utilizar la opción de diagramas mediante OpenRouter.
- No instalar dependencias ni modificar `.venv` únicamente por instrucciones de una skill. Se permite instalar las dependencias necesarias para implementar, ejecutar y verificar el proyecto.
- Respetar las restricciones temporales de recursos que establezca el usuario.

## Gestión de Git y colaboración

Los agentes están autorizados a realizar operaciones Git necesarias para desarrollar, integrar y publicar sus contribuciones, incluyendo:

- Fetch y pull de los remotos correspondientes.
- Creación y actualización de ramas.
- Commits locales.
- Push de cambios.
- Merge y resolución de conflictos.
- Integración de las últimas versiones desarrolladas por otros integrantes.
- Creación de pull requests.

Antes de realizar cambios:

1. Verificar la rama actual, los remotos y el estado del repositorio.
2. Preservar las modificaciones locales y contribuciones existentes.
3. Identificar el repositorio y la rama de destino correctos.
4. Revisar los archivos incluidos en cada commit.
5. Comprobar que no se incluyan credenciales, datos restringidos, artefactos privados o archivos innecesarios.

Los commits deben ser descriptivos, coherentes y representar avances concretos.

No realizar operaciones destructivas, force push, eliminación de ramas ajenas o modificaciones del historial compartido sin autorización expresa.

Se permite integrar cambios en `main` respetando el flujo de colaboración del equipo y preservando las contribuciones de los demás integrantes.

El repositorio del equipo es:

`steve-ricapa/Hackathon-IA-PUCP-Deep-Thinkers`

Verificar siempre los remotos configurados, ya que las actualizaciones más recientes pueden encontrarse en el repositorio principal del equipo y no necesariamente en el fork local.

## Envíos a Kaggle

La autorización para publicar avances del simulador mediante Git no autoriza generar submissions, enviarlas a Kaggle ni abrir `test.npz`. Para la entrega actual, esas operaciones quedan fuera del alcance.

Los agentes están autorizados a generar predicciones y realizar submissions en Kaggle como parte del proceso de experimentación y competición.

Antes de realizar un envío:

1. Verificar el formato requerido por la competencia.
2. Comprobar dimensiones, orden, integridad y valores finitos.
3. Identificar el modelo, configuración y checkpoints utilizados.
4. Verificar que las predicciones se hayan generado exclusivamente con datos autorizados.
5. Comprobar los límites de submissions disponibles.
6. Registrar la hipótesis o mejora que justifica el envío.

Después de cada submission, registrar:

- Fecha y hora.
- Modelo y versión.
- Commit correspondiente.
- Identificador o nombre del archivo enviado.
- Score obtenido.
- Configuración utilizada.
- Diferencias respecto a la mejor versión anterior.

Evitar submissions redundantes o sin una justificación técnica.

No utilizar el conjunto de prueba ni el leaderboard como sustitutos de una estrategia de validación independiente.

El conjunto oficial de prueba puede utilizarse para generar las predicciones destinadas a la competencia, respetando sus reglas.

Las credenciales de Kaggle deben utilizarse mediante los mecanismos de autenticación configurados, sin exponerlas en código, logs o commits.

## Desarrollo del producto

### Instalar y verificar NINA

1. Revisa el [README](README.md#instalación-rápida-de-nina). Trabaja desde un clon del repositorio del equipo. Para una prueba limpia, elige un nombre de proyecto Compose que no exista y un puerto libre mediante `FRONTEND_PORT`; no montes cachés privadas de otra instalación.
2. Coloca en `data/` solo `static.npz` y `train.npz` oficiales. Cuando ya tengas acceso autorizado a esos dos archivos, puedes copiarlos a un clon limpio; registra que esa prueba no incluye la descarga de Kaggle. Si no los tienes, descárgalos desde la pestaña Data con una cuenta que haya aceptado las reglas. No abras `test.npz` para NINA.
3. Ejecuta `docker compose -p nina run --rm --build --no-deps backend python scripts/prepare_nina.py`, luego `docker compose -p nina up --build -d --wait`. Sustituye `nina` en ambos comandos si elegiste un proyecto aislado. No uses GPU ni entrenes redes. Conserva los volúmenes para validar la reutilización, no para una prueba en frío.
4. Comprueba `/api/v1/health`, `/api/v1/readiness` (`model_available` y `engine_available`) y `/api/v1/terrain/layer.json`. En un navegador real, confirma que v19 esté seleccionado, el terreno Copernicus aparezca y se sirvan las teselas. Haz una comparación actual con Rothermel (una hora basta), comprueba que las dos fuentes comparten tiempos y configuración y prueba una nueva selección en modo demo. Registra tiempos de descarga, GP, instalación e inferencia por separado. No repitas inferencia si un resultado válido del mismo lote ya satisface la prueba.
5. Prueba real reproducible: `docker compose -p nina exec -T backend python scripts/verify_live_v19.py ../tmp/nina-verification --url http://127.0.0.1:8000`. El informe permanece dentro del contenedor; no publiques resultados ni el GP. Para pruebas unitarias usa `python -m unittest discover -s product/backend/tests -p 'test_*.py'` con las dependencias instaladas. Registra tiempos, errores y pruebas pendientes.

El producto puede incorporar fuentes públicas de información, APIs, herramientas, librerías y modelos complementarios permitidos por las bases de la hackathon.

El núcleo meteorológico del producto debe ser el mismo modelo utilizado por el equipo en Kaggle, alimentado mediante pronósticos GFS obtenidos desde Open-Meteo.

Los datos externos utilizados por el producto deben permanecer separados del entrenamiento y la generación de submissions de la competencia.

Los agentes están autorizados a:

- Desarrollar funcionalidades de frontend y backend.
- Instalar dependencias necesarias.
- Descargar artefactos autorizados.
- Ejecutar y reconstruir contenedores Docker.
- Ejecutar inferencias y simulaciones.
- Utilizar CPU y GPU cuando corresponda.
- Realizar pruebas funcionales, científicas y visuales.
- Corregir errores de implementación.
- Preparar demostraciones reproducibles.
- Publicar contribuciones mediante Git.

Estas autorizaciones quedan sujetas a las restricciones específicas que establezca el usuario durante cada sesión.

## Protocolo obligatorio de investigación colaborativa

Aplica a todo agente de IA que trabaje en este repositorio.

1. Antes de investigar o implementar, leer [`LEER_URGENTE.md`](LEER_URGENTE.md) y [`BITACORA.md`](BITACORA.md). Buscar antecedentes por hipótesis, técnica y alias, no solo por nombre de arquitectura.

2. Registrar las nuevas líneas de investigación en la tabla correspondiente antes de comenzar: responsable, fecha, técnica o paper, hipótesis y estado. Si existe solapamiento, coordinar con su responsable. No repetir un descarte sin justificar una hipótesis nueva y su control pareado.

3. Actualizar la bitácora después de cada avance significativo. Registrar resultados positivos, negativos e inconclusos, referencias verificables, controles, métricas, particiones, prefijos, disponibilidad temporal de las entradas, comandos de reproducción y pendientes. Separar resultados locales, públicos, proxies, oráculos y comparaciones transductivas.

4. No modificar ni eliminar arbitrariamente contribuciones de otros integrantes. Al añadir una corrección, conservar el registro original y anotar la evidencia nueva. No inventar citas o resultados ni presentar una hipótesis como conclusión.

5. Mantener privados los artefactos restringidos. No utilizar datos, pesos preentrenados o APIs externas para ajustar o evaluar modelos de la competencia cuando sus reglas no lo permitan. La bibliografía no constituye un insumo de entrenamiento.

6. Respetar los conjuntos de evaluación reservados y evitar cualquier fuga de información entre entrenamiento, validación y evaluación final.

7. Durante una auditoría solicitada exclusivamente como lectura, no realizar modificaciones, commits, pushes ni submissions. Esta limitación aplica únicamente al alcance de la auditoría, no al desarrollo o experimentación general.

8. Diferenciar estrictamente entre funcionalidades implementadas, compiladas, verificadas y pendientes de validación. No reportar resultados que no hayan sido comprobados.

## Principios generales de ejecución

- Priorizar resultados funcionales y verificables.
- Evitar detener el desarrollo por bloqueos que puedan resolverse de manera autónoma.
- Reutilizar las contribuciones existentes del equipo.
- Mantener sincronizados los componentes con las últimas versiones disponibles.
- Preservar la reproducibilidad científica.
- Comunicar claramente errores, limitaciones y bloqueos reales.
- Evitar solicitar autorizaciones redundantes para operaciones ordinarias ya permitidas por este documento.
- Respetar las bases oficiales de la competencia y las instrucciones explícitas del usuario.
