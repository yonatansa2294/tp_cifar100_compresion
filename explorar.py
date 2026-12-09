"""
explorar.py — mide las métricas de recurso de las arquitecturas candidatas sin entrenarlas.

Usa las mismas funciones que evaluar.py (MACs, pico) y cuantiza con esp-ppq sobre
datos aleatorios sólo para obtener el tamaño real del .espdl (no mide accuracy).

    uv run python explorar.py              # todas
    uv run python explorar.py o_dws b_dws  # algunas
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import onnx
import torch

import evaluar as ev
from arquitecturas import CANDIDATOS
from comun import construir_tp as construir
from modelos import exportar_onnx


def medir(cfg: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / "m.onnx"
        exportar_onnx(construir(cfg), ruta)
        m = ev.simplificar(onnx.load(str(ruta)))
        shapes = ev._shapes(m)
        r = {"params": ev.contar_parametros(m), "macs": ev.contar_macs(m, shapes)}
        r["pico"], r["pico_en"] = ev.pico_activaciones(m, shapes)
        r["malos"] = ev.ops_no_permitidos(m)
        simpl = Path(tmp) / "s.onnx"
        onnx.save(m, str(simpl))
        calib = [torch.randn(32, 3, 32, 32) for _ in range(2)]
        with ev.silencio():
            ev.cuantizar(simpl, Path(tmp) / "m.espdl", calib, "cpu")
        r["pesos"] = (Path(tmp) / "m.espdl").stat().st_size
    return r


def main():
    ev.fijar_hashseed()
    nombres = sys.argv[1:] or list(CANDIDATOS)
    print(f"{'modelo':10s} {'params':>8s} {'espdl KB':>9s} {'MACs M':>7s} {'pico KB':>8s}  "
          f"niveles posibles (sin accuracy)   pico en")
    for n in nombres:
        r = medir(CANDIDATOS[n])
        ok = [nom for nom, pmax, amax, mmax, _ in ev.NIVELES
              if r["pesos"] <= pmax and r["pico"] <= amax and r["macs"] <= mmax]
        score = 0.5 * r["pesos"] / ev.BASE_BYTES + 0.5 * r["macs"] / ev.BASE_MACS
        extra = f"  OPS MALOS {sorted(r['malos'])}" if r["malos"] else ""
        print(f"{n:10s} {r['params']:8,d} {r['pesos'] / 1024:9.1f} {r['macs'] / 1e6:7.2f} "
              f"{r['pico'] / 1024:8.1f}  {', '.join(ok) or '-':20s} score {score:.4f}  "
              f"{r['pico_en']}{extra}", flush=True)


if __name__ == "__main__":
    main()
