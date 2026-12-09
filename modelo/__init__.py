"""Capa de modelo: inferencia del downscaling, sin dependencias de Streamlit.

    final.py      mezcla 0.6·A + 0.4·B y parte A (GP + 6 U-Net)
    ensamble.py   parte B (ensamble residual) y utilidades de guardado/carga
    unet.py       arquitectura U-Net de la parte A
    common.py     ventanas, interpolación y métrica oficial

Importar `modelo.final` requiere scipy (GP). Las demás piezas solo requieren numpy/torch.
"""
