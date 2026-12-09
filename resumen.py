"""
resumen.py — junta los salidas/*.eval.json (de evaluar.py --json) en una tabla.

Marca la frontera de Pareto (accuracy int8 contra score: ningún otro modelo tiene a la
vez mejor accuracy y menor score) y los niveles de cada modelo. Guarda la tabla en
resultados/resumen.md y resultados/resumen.csv.

    uv run python resumen.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def cargar(carpeta: Path) -> list[dict]:
    filas = []
    for f in sorted(carpeta.glob("*.eval.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "acc_int8" not in r:
            continue
        filas.append({
            "modelo": r["modelo"].removesuffix(".onnx"),
            "params": r["parametros"],
            "pesos_kb": r["pesos_bytes"] / 1024,
            "macs_m": r["macs"] / 1e6,
            "pico_kb": r["pico_activaciones_bytes"] / 1024,
            "acc_float": 100 * r.get("acc_float", float("nan")),
            "acc_int8": 100 * r["acc_int8"],
            "niveles": ", ".join(r.get("niveles", [])) or "-",
            "compite": r.get("compite", False),
            "score": r["score"],
        })
    return filas


def pareto(filas: list[dict]) -> None:
    for a in filas:
        a["pareto"] = not any(b["score"] <= a["score"] and b["acc_int8"] >= a["acc_int8"]
                              and (b["score"] < a["score"] or b["acc_int8"] > a["acc_int8"])
                              for b in filas)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    filas = cargar(RAIZ / "salidas")
    pareto(filas)
    filas.sort(key=lambda r: r["score"])
    out = RAIZ / "resultados"
    out.mkdir(exist_ok=True)

    cab = ["Modelo", "Pesos (KB)", "MACs (M)", "Pico (KB)", "Acc float", "Acc int8", "Niveles",
           "Score", "Pareto"]
    lineas = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    for r in filas:
        lineas.append(
            f"| {r['modelo']} | {r['pesos_kb']:.1f} | {r['macs_m']:.2f} | {r['pico_kb']:.1f} | "
            f"{r['acc_float']:.2f} | {r['acc_int8']:.2f} | {r['niveles']} | {r['score']:.4f} | "
            f"{'★' if r['pareto'] else ''} |")
    texto = "\n".join(lineas)
    (out / "resumen.md").write_text(texto + "\n", encoding="utf-8")
    with open(out / "resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(texto)

    comp = [r for r in filas if r["compite"]]
    if comp:
        mejor = min(comp, key=lambda r: r["score"])
        print(f"\nMejor modelo que compite: {mejor['modelo']}  score {mejor['score']:.4f}, "
              f"acc int8 {mejor['acc_int8']:.2f} % (margen {mejor['acc_int8'] - 63:.2f} sobre 63 %)")


if __name__ == "__main__":
    main()
