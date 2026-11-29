# Deep Thinkers — leer antes de investigar

**Plazo: miércoles 2 de diciembre de 2026.** Hasta entonces, prioricemos investigar y coordinar antes de abrir nuevos experimentos. La meta es construir un híbrido que mejore el downscaling de GFS (27 km) a WRF (3 km), acercarnos a **0,500 local** y sostener la mejora en el tiempo.

- **Campeón local causal:** Steve, `r17-local-privileged`, **0,495747** en C0–C2.
- **Mejor público documentado del equipo:** Jean, **v10, 0,49550** en Kaggle. Es otro protocolo: usa contexto GFS bidireccional y pseudoetiquetas. No se compara directamente con R17.

Antes de empezar, lee la [bitácora](BITACORA.md) y [registra tu línea](BITACORA.md#registro-de-investigaciones-en-curso) con responsable, fecha e hipótesis. Si alguien ya está trabajando en ella, coordinen o elijan preguntas complementarias. No repitas una prueba descartada sin explicar qué hipótesis o control cambia.

Busca papers y formulaciones que expliquen **qué información de GFS puede recuperar la estructura local de WRF**: forzamiento e inicialización, escalas espaciales, relieve, memoria y límites de observabilidad. Para cada propuesta híbrida indica qué aportaría a los modelos actuales, qué información necesita y cómo se distinguiría su efecto de un cambio de protocolo.

Registra avances, resultados positivos **y negativos**, controles, referencias, comandos y pendientes. **Un resultado negativo bien controlado también es un avance.** No publiques datos, predicciones, pesos ni credenciales. Sigue el [protocolo para agentes](AGENTS.md#protocolo-obligatorio-de-investigación-colaborativa).
