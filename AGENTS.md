# Hackathon IA PUCP 2026 — experimentos de ML

En futuras fases de experimentación, ambos agentes deben cargar las skills locales pertinentes por ID:

- `writing-plans`: definir hipótesis, cortes cronológicos, criterios de selección y pruebas antes de implementar. Omitir los pasos de commit, push y las referencias a subskills no instaladas.
- `scientific-critical-thinking` y `statistical-analysis`: revisar fuga temporal y dependencia entre observaciones, reservar un bloque independiente para la evaluación final y comparar modelos en las mismas horas y píxeles. Reportar score oficial cada tres horas UTC y RMSE de RH/T/U/V.
- `scikit-learn` para ajuste y preprocesamiento cuando corresponda, `geopandas` solo para análisis geoespacial vectorial pertinente y `scientific-visualization` para gráficas y diagnósticos locales.
- `verification-before-completion`: comprobar contratos, artefactos y métricas con verificaciones reproducibles antes de reportar resultados.

Usar solo datos oficiales, con salidas por agente en rutas distintas bajo `.private/experiments/`. No compartir datos, predicciones privadas ni salidas de notebooks que los contengan. No acceder a credenciales para aplicar las skills ni usar la opción de diagramas vía OpenRouter. No instalar dependencias ni modificar `.venv` por instrucciones de una skill. No hacer commits ni submissions; las restricciones del proyecto y del usuario prevalecen sobre las recetas de las skills.

No hacer pushes durante los experimentos. Como excepción, con autorización explícita del propietario se permite migrar el historial ya versionado de `main` al repositorio privado `steve-ricapa/Hackathon-IA-PUCP-Deep-Thinkers`, sin forzar el push ni incluir datos, credenciales, predicciones, pesos o archivos privados. No publicar en el fork original.

## Protocolo obligatorio de investigación colaborativa

Aplica a **todo agente de IA** que trabaje en este repositorio, además de las reglas anteriores.

1. Antes de investigar o implementar, leer [`LEER_URGENTE.md`](LEER_URGENTE.md) y [`BITACORA.md`](BITACORA.md). Buscar antecedentes por hipótesis, técnica y alias, no solo por nombre de arquitectura.
2. Registrar la línea nueva en la tabla de investigaciones antes de comenzar: responsable, fecha, técnica o paper, hipótesis y estado. Si existe solapamiento, coordinar con su responsable. No repetir un descarte sin justificar una hipótesis nueva y su control pareado.
3. Actualizar la bitácora después de cada avance significativo. Registrar resultados positivos, negativos e inconclusos, referencias verificables, control y métricas, partición, prefijos, disponibilidad temporal de las entradas, comando de reproducción y pendientes. Separar resultados locales, públicos, proxies, oráculos y comparaciones transductivas.
4. No modificar ni eliminar contribuciones de otros integrantes. Al añadir una corrección, conservar el registro original y anotar la evidencia nueva. No inventar citas o resultados, ni presentar una hipótesis como conclusión.
5. Mantener privados los artefactos y no utilizar datos, pesos preentrenados o APIs externas para ajustar o evaluar sin autorización verificable. La bibliografía no es un insumo de entrenamiento. No abrir evaluaciones reservadas ni hacer submissions o escrituras Git como parte de una auditoría. Cualquier publicación autorizada debe quedar limitada a los archivos expresamente aprobados.
