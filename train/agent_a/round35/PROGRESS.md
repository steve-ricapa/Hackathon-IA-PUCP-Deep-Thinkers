# R35 · transiciones de viento y reconstrucción a 9 km

**Sin promoción.** El mejor SCORE nuevo en E1 fue **0,553323687** (control **0,553176197**), un ridge convencional mezclado al **2,858 %** con peso OOF E0, no un experto de giros. Los modelos con regímenes ganan a su regresión local pareada, pero ni los selectores de régimen que leen la clase WRF de evaluación superan R28 con esta familia de expertos. No se abrieron C0–C2, 0,52 no se verificó y no se alcanzó 0,60. R17 **0,495746645** conserva el campeonato histórico.

## H01–H04 · qué información haría falta

E0/E1: **112/79** horas cada 3 h UTC, **2.450 píxeles/h**, R28 agrupado **0,549516598**. Oráculos evalúan predicciones vectoriales reales, SSE por canal en float64 y escalas oficiales; no se convierte un porcentaje de SSE euclídea en SCORE. Dirección perfecta conserva `||B||`; rapidez perfecta conserva `B/||B||`. Se aplica sólo cuando la dirección que hay que usar tiene rapidez ≥0,3 m/s; demás celdas conservan B. Para grueso, la conservación de rapidez se verifica en D, no después de reconstruir con P y sumar detalle. Para el detalle se proyecta la intervención a `ker D` (la proyección puede alterar rapidez), y estas ganancias no se suman a las gruesas. Los tests comprueban DP=I, cierre, detalle nulo en D y ortogonalidad espacial con peso de área.

| Oráculo sobre las 191 h | Dirección perfecta | Rapidez perfecta |
|---|---:|---:|
| Campo completo | **0,643918178** | 0,568185983 |
| Grueso 9 km con detalle fijo | **0,614822169** | 0,568549859 |
| Grueso 15 km con detalle fijo | 0,594082356 | 0,566896238 |
| Grueso 27 km con detalle fijo | 0,575812853 | 0,565915599 |
| Detalle respecto de 9 km | 0,564847189 | 0,552700304 |

El oráculo direccional grueso 9 km reduce RMSE U/V a **1,104/0,986** (E0) y **1,092/0,971 m/s** (E1). Un evento coherente requiere que el promedio vectorial de una región gire ≥60° y giren ≥60° al menos 25 % de sus celdas D, usando extremos ≥0,3 m/s. De **2.131 pares región-hora válidos**, **504** cumplen el criterio, sólo **24** a la tarde en horas puntuadas (E0 18, E1 6). Acumulan **5,48/8,39 %** de la SSE U/V en **celdas D de 9 km** al restringir a tarde (no la métrica oficial con P). Por separado, los giros vespertinos **locales a 3 km**, no necesariamente coherentes, acumulan **14,29/17,35 %** de SSE U/V oficial. La mayoría de episodios coherentes registrados son de un paso puntuado (341 aislados de 409; los huecos cortan episodios).

- Sustituir el vector completo de 9 km para **todos** los eventos coherentes da **0,576231**, y para sólo los vespertinos **0,556949**. El techo con vector 9 km conocido sobre *cualquier* giro local de esa malla es **0,594268**; corregir toda la tarde incluso a 3 km da **0,597874**. Ninguno autoriza extrapolar a C0–C2. Hacen falta dirección fuera de esos eventos, rapidez y/o otros componentes; contar giros no basta.
- En todo el panel, errores donde el signo V de R28 difiere de WRF y `|V_WRF|≥1` acumulan **31,69 %** de SSE normalizada **V**; cuando además se considera la cohorte independiente `|V_R28|<0,3` y `|V_WRF|≥1` se obtiene **9,66 %**, no sumable a la anterior. Las tablas privadas separan calma, sectores, hora, relieve, regiones, velocidad y escala.

## H05–H10 · detectar un evento no es predecir el viento

Etiquetas t−3→t exactas: 0–30°, 30–60°, 60–120°, ≥120°, calma/indefinido distinguido de hueco; sentido circular, rapidez, cambio de rapidez, sector final. Doce regiones contiguas fijas 4×3 en D, sin escoger sus bordes por errores reservados. Hora/celdas son dependientes; se documenta soporte por hora, semana y región, sin significancia a nivel píxel. «Anticipar» es inferir el giro WRF de t respecto a t−3, usando GFS **hasta t**. No certifica un aviso con horizonte futuro.

| Detector E1 (870 pares válidos; 209 eventos) | AP | Brier | Log loss | Recall / precisión a 0,5 |
|---|---:|---:|---:|---:|
| Frecuencia regional | 0,280 | 0,1803 | 0,5446 | 0 / 0 |
| Frecuencia por reloj | 0,571 | 0,1436 | 0,4429 | 0,225 / 0,734 |
| GFS actual | 0,558 | 0,1432 | 0,4396 | 0,163 / 0,680 |
| Historial causal | 0,602 | 0,1382 | 0,4291 | 0,258 / 0,730 |
| Historial + hodógrafa | **0,674** | **0,1254** | **0,3954** | **0,411 / 0,782** |

La hodógrafa mejora también en E0 (AP **0,670** vs reloj **0,569**), pero a 21 UTC el AP en E1 es **0,233** vs actual **0,328** y sólo hay 6 positivos de 117; ninguno de los brazos detectó un positivo con umbral 0,5 en esa cohorte. ECE en cinco bandas del brazo hodógrafa E1 **0,0331** vs reloj **0,0260**: el mejor Brier no implica mejor calibración local de todos los bins. Sector4 acierta **71,8 %** de las 948 regiones-hora (incluida calma); 8 sectores **58,2 %** en una tarea más difícil, con menor MAE discreto visible en casos no calmos. Estado GFS previo explícito baja log loss del sector4 **0,76494→0,76334**, pero no aporta una ventaja útil al campo (**+0,0000226** vs sector4 independiente); no HMM. No se estimaron mezclas von Mises adicionales: los sectores ya permiten cuantificar la brecha de selección y sufriría el mismo déficit de campo dentro del régimen.

## H11–H20 · diagnóstico de la brecha y profundización

Expertos reconstruyen el **campo absoluto** a 9 km como climatología de prefijo + regresión compartida + desviación por estado entrenada con contracción. RH/T y detalle de R28 fijos. La mezcla usa la esperanza vectorial, sin normalizar el promedio ni sustituirlo por MAP. Prefijos E0/E1: **1.023/1.357 horas** disponibles para el detector y **342/454** puntuables para la regresión. La información oracular del selector se agrega en escalones (ocurrencia, sentido, sector, bin de rapidez); no se comparan como si fueran anidados en el mismo estimador óptimo.

| E1, 79 h | SCORE | Lectura |
|---|---:|---|
| Regresión local global con las mismas entradas | 0,524043052 | Baseline de expertos |
| Giro binario causal / oráculo selector | 0,524426 / 0,524952 | Saber que gira no da el vector |
| Giro y sentido oráculo / más sector final oráculo | 0,525779 / 0,526694 | Complementos útiles pero débiles |
| Sector 4 y rapidez, mezcla causal / MAP | 0,528659 / 0,521673 | Media vectorial mejor que la clase más probable |
| Sector 4 y rapidez, selector oráculo | 0,534423 | Aun con clase perfecta no alcanza a R28 |
| V condicional de signo, causal / V con signo oráculo | 0,523949 / 0,539909 | El signo real importa; la clasificación no basta para recuperar V |
| Cabeza vespertina con contracción | 0,524787 | +0,000744 sobre regresión local; aún por debajo de R28 |
| Ridge global / RRR8 con campo absoluto | 0,534147 / 0,533616 | Ambos superiores al experto causal |
| Control R28 | **0,553176197** | Mejor que todos los reemplazos |

El mejor experto causal (`sector4_speed_soft`) aporta **+0,00625/+0,00462** frente a su control local en E0/E1, pero aumenta la SSE gruesa a 9 km **24,59/23,50 %** vs R28; en E1 aumenta SSE de celdas D **en eventos** (3.954→4.324) **y fuera** (5.303→7.108). El selector oráculo no rescata la reconstrucción. El problema observado combina resolución interna del campo/representación, identificación imperfecta del estado y falta de complementariedad, no sólo descalibración.

**Profundización (36 ajustes completos):** tres semillas × dos anchos × UV/multitarea × tres cortes. 2.968/7.408 parámetros, 64 épocas, mismas inicializaciones, actualizaciones y peso L2; el control no recibe gradiente de cabezas auxiliares. La MSE vectorial de entrenamiento por mini-lote desciende (~0,17–0,23 a ~0,086–0,091); las cabezas extra no producen ganancia estable. UV/multitarea ancho 16: **0,510459/0,510355** en el corte interno E0, **0,519391/0,519447** en E0 y **0,527696/0,527585** en E1. Ancho 40 en E1 **0,527115/0,526968**; cambiar capacidad y promediar semillas no resuelve el déficit. No se escalaron más arquitecturas ni basis buscando en E1.

**Integración.** Se usó el producto escalar con el residual OOF E0, no riesgo de error. Los pesos para expertos se contrajeron a cero; sólo ridge convencional conservó **0,02858**, SCORE **0,553323687**, RMSE U/V **1,428831/1,246893 m/s**, rapidez **1,261145 m/s** y MAE circular **30,034°** (R28 pareado **30,049°** en 186.124 píxeles-hora). Recupera **0,1363 %** de SSE gruesa y **0,315 %** del margen inicial E1 a 0,60; restan **0,0466763**. Gana 2/2 semanas y 3/4 episodios no vacíos de 72 h, peor exclusión semanal **+0,0000730**; no hay una segunda validación de esa mezcla ni alcance de la puerta para C. R28 y RH/T se conservan para el resto de diagnósticos. Agrupando previamente la SSE de 191 h, los reemplazos sin mezcla obtienen **0,524168** (sector/rapidez), **0,531338** (mismo selector oráculo), **0,529091** (ridge) y **0,549517** (R28).

**Historia y H20.** Proxy adyacente R7→R8 (no A1 aislado) Δ completo **+0,007842/+0,002161** y a RH/T fijos **+0,001577/+0,000510** en E0/E1. R9→R10 aporta **+0,006620/+0,006124** completo, **+0,003560/+0,003528** en U/V fijos RH/T. Una puerta dura de +0,005 sobre **U/V** habría descartado ambos componentes, por eso también se examinan oráculo y controles pareados. Regenerado el término U/V **`low8` nativo de R10** desde fuente y cotejado bit a bit con ambos archivados (`max abs=0`). Dentro de ese kernel, sensibilizar a similitud de probabilidades de giro OOF dio **+0,000000764/−0,000002601** y a sector **−0,000001448/−0,000001450** (E0/E1); reloj pareado **−0,000005127/−0,000002932**. No modificar R10 ni A1: la señal no justifica reentrenar el linaje completo y no se recuperó el A1 original temprano. No se ha establecido un techo informacional de GFS.

**Verificación:** 11 pruebas, incluyendo circularidad, D/P, límites de calma, contracción, independencia de GFS posterior y etiquetas OOF. Recarga de 79 h sin miembro `Y` en un clon preparado con R16 y bancos privados: error máximo **3,55×10⁻¹⁵ m/s** en sector4 y **2,66×10⁻¹⁵ m/s** en ridge, comparando sus campos absolutos y mezclados. La tabla privada `RESULTS.csv` contiene **174** filas únicas de los paneles principales; `r10.json` guarda el contraste histórico. No confundir con ajuste autónomo de R28 ni con confirmación prospectiva: E0/E1 han sido reutilizados y el clon histórico sigue sin R8/R3. Próximo paso si aparece una fuente causal nueva: contrastar su capacidad de predecir **dirección espacial dentro del sector**, no sólo la ocurrencia. [Protocolo](EXPERIMENTS.md) · [Conformidad](CONFORMITY.md) · [Comandos](REPLAY.md).

Referencia metodológica: Kassis, Agarwal, He, Patel y Brueckner (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065); para los antecedentes del mismo dominio, [R17–R34 en bitácora](../../../BITACORA.md). No se usó bibliografía como fuente de datos.
