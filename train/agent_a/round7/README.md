# R7: residual espectral

Inspirado por Yang et al. (2024), [Fourier Neural Operators for Arbitrary Resolution Climate Data Downscaling](https://jmlr.org/papers/v25/23-0597.html). Aquí se toma la mezcla no local de bajas frecuencias, no se extrapola a resoluciones arbitrarias: las coordenadas GFS y WRF se conectan con el remuestreo físico del starter.

- CNN: starter de 48 canales. FNO: la misma CNN más una rama en GFS de rango 12, cinco modos, coordenadas y tres celdas de padding reflectante.
- REFINE: FNO más un residual en WRF sobre anomalías, GFS alineado y DEM. HOURS: REFINE con peso relativo 1,5 para horas puntuables y 1 para las demás.
- Todos desde cero, semilla inicial 0; AdamW, batch 32, OneCycle de 18 épocas. La última semana anterior a cada corte elige entre 12/15/18 épocas; el ajuste externo usa todo el prefijo del corte con el calendario original.
- En desarrollo se comparan mezclas fijas de 15/30/50% contra R4. Confirmación de tres semillas solo si hay ganancia estable. El umbral final es +0,003 agrupado, ningún corte peor, mayoría de semanas positivas y caída en C3 no mayor a 0,001. C3 es histórico, no independiente.

Desde el workspace original con `train/shared/`, los módulos anteriores y artefactos privados locales de R3/R4:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -q train.agent_a.round7.test_round7 train.test_shared
.\.venv\Scripts\python.exe -B -m train.agent_a.round7.run development
.\.venv\Scripts\python.exe -B -m train.agent_a.round7.report
.\.venv\Scripts\python.exe -B -m train.agent_a.round7.integrate freeze
.\.venv\Scripts\python.exe -B -m train.agent_a.round7.integrate final
```

La prueba de desarrollo tiene un límite de 55 minutos incluida la espera de CUDA. Reutiliza corridas archivadas con `summary.json`. No ejecutar una segunda instancia de entrenamiento. El reporte de integración requiere los manifiestos de A y B. Las órdenes anteriores no acceden a Kaggle. El protocolo compartido está en `.private/experiments/round7/`; los resultados de A, en `agent_a/` debajo de esa ruta.
