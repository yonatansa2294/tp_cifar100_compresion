"""
cle.py — Cross-Layer Equalization (Nagel et al., 2019, "Data-Free Quantization")
para nuestras redes stem + bloques dws, antes de exportar a ONNX.

Por qué: para el ESP32-S3, esp-ppq cuantiza los pesos de cada Conv por TENSOR (una
sola escala, potencia de 2; sólo el ESP32-P4 usa una escala por canal). En una
depthwise cada canal tiene un rango muy distinto, y una única escala los aplasta.

Qué hace: pliega cada BatchNorm en su Conv y, para cada par productor→consumidor
separado por una ReLU, divide el canal i del productor por s_i y multiplica la
entrada i del consumidor por s_i. Como ReLU(x/s) = ReLU(x)/s (s > 0), la salida
float no cambia, pero los rangos por canal quedan parejos (s_i = sqrt(r1_i / r2_i)).
No cambia pesos, MACs ni pico: sólo cómo se reparten los valores.

    uv run python cle.py salidas/c_b_kd.pth            # -> salidas/c_b_kd_cle.onnx
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import torch.nn as nn

from comun import construir_tp
from modelos import DWS, exportar_onnx


@torch.no_grad()
def plegar_bn(modelo: nn.Module) -> nn.Module:
    """Conv(sin bias) -> BN  pasa a  Conv(con bias) -> Identity."""
    for m in modelo.modules():
        if isinstance(m, nn.Sequential) and len(m) >= 2 and isinstance(m[0], nn.Conv2d) \
                and isinstance(m[1], nn.BatchNorm2d):
            conv, bn = m[0], m[1]
            k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            nueva = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                              conv.padding, groups=conv.groups, bias=True)
            nueva.weight.copy_(conv.weight * k.view(-1, 1, 1, 1))
            b0 = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
            nueva.bias.copy_(bn.bias + (b0 - bn.running_mean) * k)
            m[0], m[1] = nueva, nn.Identity()
    return modelo


def _cadena(modelo: nn.Module) -> list[nn.Conv2d]:
    feats = modelo.features
    assert all(isinstance(b, DWS) for b in feats[1:]), "cle.py sólo soporta redes stem + bloques dws"
    convs = [feats[0][0]]
    for b in feats[1:]:
        convs += [b.f[0][0], b.f[1][0]]
    return convs


@torch.no_grad()
def equalizar(modelo: nn.Module, iteraciones: int = 20) -> nn.Module:
    modelo = plegar_bn(copy.deepcopy(modelo).eval().cpu())
    convs = _cadena(modelo)
    for _ in range(iteraciones):
        for i, p in enumerate(convs):
            q = convs[i + 1] if i + 1 < len(convs) else modelo.fc
            r1 = p.weight.abs().flatten(1).amax(1)                       # rango por canal de salida
            if isinstance(q, nn.Conv2d) and q.groups > 1:                # depthwise: canal i -> canal i
                r2 = q.weight.abs().flatten(1).amax(1)
            else:                                                        # conv 1x1 o Linear: columna i
                r2 = q.weight.abs().transpose(0, 1).flatten(1).amax(1)
            s = torch.sqrt(r1 / r2.clamp_min(1e-12)).clamp(1e-3, 1e3)
            p.weight.div_(s.view(-1, 1, 1, 1))
            p.bias.div_(s)
            if isinstance(q, nn.Conv2d) and q.groups > 1:
                q.weight.mul_(s.view(-1, 1, 1, 1))
            elif isinstance(q, nn.Conv2d):
                q.weight.mul_(s.view(1, -1, 1, 1))
            else:
                q.weight.mul_(s.view(1, -1))
    return modelo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pth", type=Path)
    ap.add_argument("--iteraciones", type=int, default=20)
    ap.add_argument("--salida", type=Path, default=None)
    args = ap.parse_args()

    ck = torch.load(args.pth, map_location="cpu")
    modelo = construir_tp(ck["cfg"])
    modelo.load_state_dict(ck["state_dict"])
    modelo.eval()
    eq = equalizar(modelo, args.iteraciones)

    x = torch.randn(64, 3, 32, 32)
    dif = (modelo(x) - eq(x)).abs().max().item()
    print(f"diferencia máxima de logits float (debe ser ~0): {dif:.2e}")

    salida = args.salida or args.pth.with_name(args.pth.stem + "_cle.onnx")
    exportar_onnx(eq, salida)
    print(f"exportado: {salida}")


if __name__ == "__main__":
    main()
