# models/

Pesos del modelo final (v19, **0.51832** en el leaderboard público): mezcla 60 % A + 40 % B con recencia y corrección
de las 00 UTC. Los generan `train/submission_notebook.ipynb` (`ensemble.pt`, `unet_*.pt`) y `train/recencia_v19.ipynb`
(`recencia_unet_*.pt`; los de semilla 0 también los genera `recencia_v17.ipynb`), en la pestaña *Output* de Kaggle o en `models/` si se corren en local.

| Archivo | Parte | Tamaño | Dónde está |
|---|---|---|---|
| `ensemble.pt` | B · 28 U-Net (v12, Jean Luka) | ~394 MB | **Drive** (pasa el límite de 100 MB de GitHub) |
| `recencia_unet_sin.pt` | B · 10 U-Net sin recencia (`P0`, v16, v17 y v19) | ~166 MB | **Drive** |
| `recencia_unet_tau45.pt` | B · las mismas 10 U-Net con recencia τ = 45 días (`P1`, v17 y v19) | ~166 MB | **Drive** |
| `recencia_unet_sin_s1000.pt` | B · 10 U-Net sin recencia, semillas +1000 (`P0`, v19) | ~166 MB | **Drive** |
| `recencia_unet_tau45_s1000.pt` | B · las mismas con recencia τ = 45 días, semillas +1000 (`P1`, v19) | ~166 MB | **Drive** |
| `recencia_unet_tau60.pt` | Igual con τ = 60 (`P1` de v16; ni la final v19 ni el respaldo v17 lo usan) | ~166 MB | **Drive** |
| `b_full_tau60.pt` | B completo reentrenado con recencia (v18) | ~394 MB | **no se sube**: v18 no es la final (no mejoró en los 3 cortes de validación) |
| `unet_5h.pt`, `unet_7h.pt`, `unet_ancha.pt`, `unet_mixup.pt`, `unet_metrica.pt`, `unet_huber.pt` | A · 6 U-Net (Jean Piero; desde v17 el modelo final no las usa) | 1.6–3.7 MB c/u | en este repo |

El **proceso gaussiano** de la parte A no tiene pesos: es una regresión de kernel en forma cerrada que se recalcula
con `data/train.npz` (unos minutos en CPU) y se guarda en `gp_cache_tau60_lam05.npz` (no se sube). La corrección de las
00 UTC tampoco tiene pesos: se ajusta en segundos con `data/train.npz`.

**Descargas (Drive):**

| Archivo | Link | Lo usa |
|---|---|---|
| `ensemble.pt` | https://drive.google.com/file/d/11rokysP9XEdEVPf0e_gxb3Akk-v5JhLF/view?usp=sharing | v16, v17, v19 |
| `recencia_unet_sin.pt` | https://drive.google.com/file/d/1V7ikzS5A1KRgnCPAyOPF0RB4W3qUga-3/view?usp=sharing | v16, v17, v19 |
| `recencia_unet_tau45.pt` | https://drive.google.com/file/d/1mI7zlT6uOnw7DYg1zgZmV7gmtaaI2Y9Y/view?usp=sharing | v17 (respaldo), v19 (final) |
| `recencia_unet_sin_s1000.pt` | https://drive.google.com/file/d/1BKm1VB9gJ4IP2ez1Xh-5ej2w9reM5D9e/view?usp=sharing | v19 (final) |
| `recencia_unet_tau45_s1000.pt` | https://drive.google.com/file/d/1fSCHqmkuON_hJRrXTfyi96MrfIbisy9N/view?usp=sharing | v19 (final) |
| `recencia_unet_tau60.pt` | https://drive.google.com/file/d/1o3Qu-pzgczK2o8Mn9PEX0WMunauuj-ih/view?usp=sharing | v16 |

El producto (`app/modelo_final.py`, v19) necesita `ensemble.pt` y las cuatro `recencia_unet_{sin,tau45}{,_s1000}.pt`.
Guárdalos en `models/` con esos nombres. Un `.pt` de PyTorch es un zip por dentro: si el navegador lo baja como
`.zip`, solo renómbralo, sin descomprimir.
