# Procedencia del modelo de entrega (auditoría local)

## Definición documentada

`modelo/final.py` define la predicción final como `0.6 × A + 0.4 × B`:

- **A:** proceso gaussiano local + 6 U-Net; el GP se ajusta en inferencia con `train.npz` y su caché depende de ese entrenamiento. Configuraciones U-Net están en `UNETS` del código.
- **B:** ensamble v12 documentado como 28 miembros (25 U-Net + 3 CNN según auditoría previa); el checkpoint y configuración serializada exactos no están en este clon.
- Fuente de definición descrita: `train/submission_notebook.ipynb`; reporte de producto: leaderboard público 0.50996 y ejecución del notebook 0.50991. Son cifras distintas, sin manifest/hash de salida que una una con un checkpoint local.

La cifra aproximada **0.52** no se vincula a ningún checkpoint mediante evidencia encontrada. No se presume que sea `0.50996`, `0.50991` o el artefacto local. No se accedió a test, C3 ni leaderboard durante esta implementación.

## Checkpoints A presentes al auditar el worktree original

Hashes SHA-256 locales, obtenidos sin deserializar/ejecutar los archivos:

| Archivo | Bytes | SHA-256 |
|---|---:|---|
| `models/unet_5h.pt` | 1,738,212 | `dde7971ab2d4ad810d834df53a36ad443df21ab7e3bc22d2bfcd5966ab12b2e5` |
| `models/unet_7h.pt` | 1,743,332 | `0acc81dc3bb27df6040557f1ba7d699ebb9e90b57d5c18b403f5c8860044b5e0` |
| `models/unet_ancha.pt` | 3,752,949 | `1ef88953a33cc383d6a0444fa7cb5c4e424618956d6e7e2954ca24c942c2b05c` |
| `models/unet_huber.pt` | 1,665,845 | `c7f5fe813398bdc712d109876f2902c0cddfb8d694ed48a5ec6afde096f1cf8a` |
| `models/unet_metrica.pt` | 1,665,979 | `63bff298bbda2a1ea7c1067c162ad4a8d2d740d1a5a0767810c5cfd2f771ed3a` |
| `models/unet_mixup.pt` | 1,733,877 | `12965920de7239644876026a93645174457c06b17d41bd45fd87ec0dca5adcbe` |

Los pesos A se habían cargado estrictamente en una verificación previa del trabajo Chakra; en esta rama no se volvieron a deserializar. Los hashes identifican archivos, no acreditan score.

## Bloqueo B

`models/README.md` identifica `ensemble.pt` (~394 MB) en Google Drive. El archivo no está en el worktree original ni en esta rama; `models/gp_cache.npz` tampoco estaba presente. No se descargó nada. Antes de cualquier carga se requiere hash confiable comunicado/verificado por el propietario (`MODEL_SHA256`), y el loader histórico de B usa `torch.load(weights_only=False)`. El script local también deja `model-manifest.json` con hashes de train/static, A, B, código y GP, sin afirmar reproducción del leaderboard.

La arquitectura declarada/config de la entrega no sustituye el artefacto B: hasta disponer de él no se certifica el ensamble completo ni la inferencia del producto.
