# R28 · Cadena cronológica con cachés y predictibilidad del residual grueso

**Sin promoción.** Reconstrucción `R28_CACHED_FORWARD`: **0,494755839** en las 327 horas C0–C2 (111/104/112), **+0,000345728** vs R27 parcial y **−0,000990806** vs R17 histórico. RMSE **8,9419 pp / 0,8435 K / 1,5703 / 1,4059 m/s**. C0/C1/C2 **0,484007 / 0,500570 / 0,500862**. El RRR de rango 8 mejora a EOF de rango 8 por **+0,000124**, pero pierde **−0,001311** frente a no corregir y **−0,000235** frente a ridge sin rango. No justifica cambios al campeón.

## H0 · Qué se reconstruyó y qué no

Se recompuso la cadena R3→R17 en E0/E1 y C0–C2 (E0/E1 **0,546975 / 0,553176**); P0 se usa para arranque de R3/R4/R7, no como residual del corrector. Ya no se usan directamente los campos R17 proxy de abril ni se propaga el delta de R4 con un coeficiente fijo hasta R17.

| Paso | Alcance |
|---|---|
| R3 | Ensemble R26: miembros y estado verificados por hash; recomputadas corrección del starter y selección de pesos con OOF anteriores. No se recuperaron originales P0/E0/E1; son refits R26. Los miembros C0–C2 se reutilizan y el roster/épocas siguen siendo elegidos históricamente. |
| R4 | Ridge U/V ajustado desde cero sobre residuos de los R3 cronológicos anteriores, estado guardado. |
| R7 | 18 candidatos CPU nuevos: seis recetas de B × P0/E0/E1, selección anidada en la última semana previa; C0–C2 bancos de candidatos y checkpoints verificados. Se vuelve a elegir referencia/candidato por canal mediante SSE anterior. En V se eligió `clock-lags` para E0 y C2; identidad en E1/C0/C1. La verificación con el score bruto de R7, sin clip previo, reprodujo las 18 selecciones; el primer paso de fitting había usado el score con clip. |
| R8/R9 | Se verificaron tres semillas por familia A1/branch, hashes de forecasts, estados y normalizadores. Reensamble común sobre R4/R7 nuevos. Abril usa los ajustes de R10 e21 de las mismas recetas, en lugar de los checkpoints originales inexistentes de R8/R9 para esos cortes. |
| R10 | Recalculado el ancla viento/T/RH, incluida la conversión log-vapor condicionada al T del nuevo ensamble. Se recompone sobre esa ancla el paso alto de PLS, las sustituciones MKL, los kernels por región y el patrón térmico, usando salidas locales al prefijo verificadas por timestamp/hash. El mismo ensamblador con la entrada anterior reproduce R10 archivado (atol `7e-5`, rtol `2e-7`). No se volvió a entrenar cada caché intermedia de análogos/PLS/MKL. |
| R12–R17 | Se vuelven a aplicar en orden incrementos de kernels entrenados sobre climatología/alineación GFS de cada prefijo, no sobre errores del R9 antiguo. Reajuste independiente en los cinco cortes reprodujo R12 RH/T y U/V, R14 y R17 con errores máximos **1,15×10⁻⁷ / 1,49×10⁻⁸ / 2,92×10⁻⁸ / 4,28×10⁻⁹** en unidades de cada salida. La inferencia no requiere WRF evaluado. |

La comprobación independiente de los **30** normalizadores/climatologías A1/rama reconstruidos exclusivamente con sus prefijos obtuvo error máximo **0** en `x_mean`, `x_sd`, climatología y escalas WRF, y climatología GFS.

Escalera C0–C2: R3 **0,473286** → R4 **0,474423** → R7 **0,475154** → R8 **0,483322** → R9 **0,484402** → R10 **0,494079** → R12 **0,494471** → R14 **0,494701** → R17 **0,494756**. Es una reconstrucción por prefijos **con cachés**, no certificación integral desde cero ni selección anidada de toda la receta. C0–C2 siguen siendo desarrollo reutilizado. No se abrió C3 ni test. Todos los campos de R28 se calcularon con datos oficiales, GFS contemporáneo/pasado y cero CUDA.

## H1 · D/P en el control de R28

| km | % SSE U/V normalizada gruesa / fina | Oráculo grueso / fino (Δscore) |
|---:|---:|---:|
| 9 | 75,90 / 24,10 | +0,160362 / +0,040563 |
| 15 | 49,75 / 50,25 | +0,091635 / +0,092885 |
| 27 | 30,90 / 69,10 | +0,053013 / +0,140139 |

Se verificaron `DP=I`, conservación y reconstrucción; fracción normalizada del término cruzado **7,0×10⁻⁷ / 2,94×10⁻⁶ / 6,9×10⁻⁷**. D/P es ortogonal con el peso de área, no exactamente con SSE oficial sin peso. Se usa QR separable de P: optimizar SSE en las coordenadas ortonormales equivale a optimizar SSE gruesa normalizada en los píxeles de WRF. No se compara SSE de la malla reducida sin ese cambio de métrica. Auditoría de acumulación: el primer reporte del nuevo ensamble detectó error de reducción en `float32`; presupuesto final con resta y SSE en `float64`, sin cambio de protocolo.

## H2–H7 · Resultados sobre el diseño A y ablaciones

| Método | Rango | km | Score | Δscore | SSE gruesa | Δ oráculo del mismo espacio | ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sin corrector | — | 9 | 0,494756 | 0 | 484.939,84 | — | — |
| Media residual sola | 0 | 9 | 0,493245 | −0,001511 | 491.239,23 | — | — |
| Ridge directo al residual | ≤64 | 9 | 0,493680 | −0,001076 | 489.546,87 | +0,069333 | −1,55 % |
| EOF→ridge | 8 | 9 | 0,493322 | −0,001434 | 490.963,93 | +0,032017 | −4,48 % |
| RRR | 4 | 9 | 0,493321 | −0,001434 | 490.966,51 | +0,019172 | −7,48 % |
| RRR seleccionado | 8 | 9 | 0,493445 | −0,001311 | 490.468,66 | +0,027587 | −4,75 % |
| RRR | 16 | 9 | 0,493517 | −0,001239 | 490.196,99 | +0,038400 | −3,23 % |
| RRR | 32 | 9 | 0,493645 | −0,001111 | 489.679,32 | +0,052937 | −2,10 % |
| PLS→ridge | 8 | 9 | 0,493445 | −0,001311 | 490.468,66 | +0,027587 | −4,75 % |
| WRF grueso sin offset, ridge | ≤64 | 9 | 0,363590 | −0,131166 | 1.123.791,18 | — | — |
| RRR sensibilidad | 8 | 15 | 0,494069 | −0,000687 | 320.765,47 | +0,021594 | −3,18 % |
| RRR sensibilidad | 8 | 27 | 0,494194 | −0,000562 | 199.821,67 | +0,019212 | −2,92 % |

La selección (dos validaciones antes de C0, una en la cola de E0 con purga de 24 h y E0→E1) eligió la penalización mayor ensayada, `λ=10n`; rango 8 en A y 32 para los cuatro diseños ampliados. Los rangos no se reeligieron en C0–C2. El diagnóstico RRR A tiene `F=−1,14 %`, RMSE **8,9419 / 0,8435 / 1,5731 / 1,4147**, y empeora a pesar de sacar algo de señal respecto a media sola (−0,001511) y a cuatro rotaciones OOF por bloques de 72 h (−0,001472 a −0,001827); el nulo conserva tramos, no es un test confirmatorio con 4 permutaciones. Los mismos rangos EOF/RRR se comparan con α común. A rango 8, RRR explica **17,2/25,6/27,3 %** de energía residual centrada en C0/C1/C2, menos que EOF (**18,5/29,7/31,9 %**). RRR a rango 32 tiene **19/21/23** modos con R² positivo versus **17/18/24** en EOF, sin ganancia de campo agrupada. En C1 su modo principal tuvo **r=0,263 pero R²=−0,110**. Ángulos principales de RRR8: **18,7–84,7° / 9,5–88,3°** entre cortes sucesivos; norma de diferencia de proyectores **2,782 / 2,131** (máximo 4). El gráfico privado y JSON incluyen energía, R², correlación, ganancia, escalas y amplitud por modo. Un índice de modo entre cortes no identifica el mismo patrón físico.

| Diseño 9 km | Δ RRR | Δ ridge | Δ EOF |
|---|---:|---:|---:|
| A | −0,001311 | −0,001076 | −0,001434 |
| A+B | −0,001192 | −0,001110 | −0,001276 |
| A+C | −0,001313 | −0,001260 | −0,001412 |
| A+D | −0,001057 | −0,001008 | −0,001198 |
| A+B+C+D | −0,001227 | −0,001177 | −0,001338 |

B usa diferencias por hora exacta, flags y Δt; C usa la innovación de un ridge GFS ajustado con targets previos a E0, jamás con WRF, y una máscara de lag disponible. D usa coarse y gradientes de la base, sin desacuerdo de miembros. El presupuesto de hasta 64 PC se mantiene; al volver a ajustar la proyección, añadir un bloque cambia la representación, no es una prueba de información condicional pura. C no aporta una ventaja. D reduce la pérdida respecto a A pero su ridge pareado sigue mejor. Ridge al campo absoluto sin offset no es equivalente. Con offset fijo `B`, `||Y−(B+XA)||²=||(Y−B)−XA||²` a igual penalización y rango: no se ajustó dos veces el mismo objetivo. PLS y RRR **coinciden en esta configuración**: X está blanqueada, la deflación PLS sigue los ejes singulares del cross-covariance y el ridge isotrópico reduce cada eje por el mismo factor. No es una réplica independiente ni una equivalencia general de PLS y RRR. La grilla en α evalúa principalmente contracción de la corrección, no del intercepto, para PCs prácticamente blanqueados.

**Estabilidad.** RRR/A: Δ C0/C1/C2 **+0,000695 / −0,003999 / −0,000940**; **2/6** semanas, **17/41** ventanas de 24 h y **7/15** de 72 h. Peor exclusión **−0,001796**; bootstrap pareado de 72 h estratificado, descriptivo: **[−0,002656, +0,000058]**. Viento fuerte: **+0,001674 / −0,000103 / −0,003303**; oeste C1 **−0,008730**. El archivo conserva todos los tercios y horas UTC. Sensibilidad C1/C2 entrenando solo con otros cortes C anteriores: RRR **−0,008798**, ridge **−0,008458** (menos historial y otro régimen, no contraste aislado de abril). Ningún gate H8/H9 se cumple; no KRR/RFF/Nyström/MLP ni extensión fina o RH/T. No hay razón para inferir un límite irreducible ni un camino a 0,65–0,70.

## Coste y reproducción

Reensamble con caché de R7 **65 s CPU**; bloque científico final **83 s** con **1.242 MiB RSS pico**; reajuste de verificación R12–R17 **248 s CPU**. **31 MiB** de estados de corrección, **≈1,24 GiB** de archivos locales (incluye 18 estados R7 y los campos por etapa). Pasaron los dos replays, **27 pruebas dirigidas** y la revisión SHA-256 de 21 estados de corrección, cinco bloques del control y la figura. No se midió reconstrucción desde un clon limpio. Los estados serializan el corrector aplicado a las features verificadas; no son un paquete de producto autónomo.

```powershell
$env:OPENBLAS_NUM_THREADS='2'
$r28 = 'import sys,runpy; from pathlib import Path; sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages")); runpy.run_module("train.agent_a.round28.run",run_name="__main__")'
.\.venv\Scripts\python.exe -B -c $r28 --baseline-only --audit
.\.venv\Scripts\python.exe -B -c $r28 --audit
$kernels = $r28.Replace('round28.run', 'round28.kernel_audit')
.\.venv\Scripts\python.exe -B -c $kernels --audit
```

Sin `--audit` genera los resultados usando cachés verificadas en el workspace original. R28 depende del árbol histórico y del worktree legado B de solo lectura. Publicación autorizada: solo código, documentación y entrada de bitácora R28 desde `pruebas_steve`, sin modificar `main` ni publicar los resultados privados o el índice histórico.
