"""
comun.py — utilidades compartidas por nuestros scripts.

`construir_tp(cfg)` es `modelos.construir` más una opción: si cfg["act"] == "relu6",
reemplaza todas las ReLU por ReLU6. ReLU6 se exporta como Clip(0, 6), que ESP-DL
soporta, y acota el rango de las activaciones: la cuantización int8 pierde menos.
"""

import torch.nn as nn

from modelos import construir


def a_relu6(modulo: nn.Module) -> nn.Module:
    for nombre, hijo in modulo.named_children():
        if isinstance(hijo, nn.ReLU):
            setattr(modulo, nombre, nn.ReLU6(inplace=True))
        else:
            a_relu6(hijo)
    return modulo


def construir_tp(cfg, num_clases: int = 100):
    modelo = construir(cfg, num_clases)
    if isinstance(cfg, dict) and cfg.get("act") == "relu6":
        a_relu6(modelo)
    return modelo
