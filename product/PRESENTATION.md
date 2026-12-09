# Simulador de incendios forestales — resumen para el PPT

## 1 · Problema
Explorar cómo distintos campos meteorológicos cambian la propagación simulada de un incendio en el piloto de Huaraz. Es un prototipo de análisis, no una alerta ni una herramienta de respuesta a emergencias.

## 2 · Cómo funciona
GFS de Open-Meteo (~27 km) → modelo meteorológico v19 (~3 km) → viento horario para ForeFire/Rothermel → perímetros sobre un mapa Cesium. La malla física de 200 m no aumenta la resolución del pronóstico. El piloto usa elevación Copernicus y clases WorldCover como aproximación de combustible.

## 3 · Qué se comparará
Misma ignición, relieve, combustible, horizonte, motor y horas; solo cambia la meteorología. La interfaz prepara una comparación de perímetros, superficies e intersecciones. Una diferencia no demuestra que un modelo sea mejor.

## 4 · Qué está demostrado y qué no
- **Antes de la actualización:** el piloto GFS de Huaraz se ejecutó y produjo 36 snapshots en tres horas simuladas. La salida es un perímetro de escenario, no una observación de área quemada.
- **En código, sin prueba funcional todavía:** adaptador v19, terreno 3D local, viento animado, tiempo de llegada aproximado y reproducción privada.
- **Pendiente:** dos pesos adicionales de v19, caché GP v19 y validación del flujo completo y del visor. El equipo reporta 0,51832 para v19 (`8caa2fa`); no es un resultado verificado por este simulador ni una métrica de precisión de incendios.

La integración de código no equivale a un despliegue ni a una validación funcional. Véase [verificación pendiente](POST_GAME_VERIFICATION.md).
