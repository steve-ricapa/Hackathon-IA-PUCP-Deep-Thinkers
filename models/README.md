# models/

Pesos del modelo final (mezcla 60 % A + 40 % B, **0.50996** en el leaderboard público).
Los genera `train/submission_notebook.ipynb` (pestaña *Output* de Kaggle).

| Archivo | Parte | Tamaño | Dónde está |
|---|---|---|---|
| `ensemble.pt` | B · 28 U-Net (v12, Jean Luka) | ~394 MB | **Drive** (pasa el límite de 100 MB de GitHub) |
| `unet_5h.pt`, `unet_7h.pt`, `unet_ancha.pt`, `unet_mixup.pt`, `unet_metrica.pt`, `unet_huber.pt` | A · 6 U-Net (Jean Piero) | 1.6–3.7 MB c/u | en este repo |

El **proceso gaussiano** de la parte A no tiene pesos: es una regresión de kernel en forma cerrada que se recalcula
con `data/train.npz` (unos minutos en CPU).

**Descarga de `ensemble.pt`:** https://drive.google.com/file/d/11rokysP9XEdEVPf0e_gxb3Akk-v5JhLF/view?usp=sharing

Guárdalo como `models/ensemble.pt`. Un `.pt` de PyTorch es un zip por dentro: si el navegador lo baja como `.zip`,
solo renómbralo a `ensemble.pt`, sin descomprimir.
