"""
podar.py — poda estructurada iterativa + fine-tuning (con KD opcional) para redes
stem + bloques dws.

En cada paso:
  1. Para cada tensor intermedio (salida del stem y de cada pointwise) ordena los
     canales por |gamma| de su BatchNorm (network slimming) y elimina el `ratio` menos
     importante. Se eliminan canales enteros: la conv que los produce, la depthwise
     que los procesa y las columnas de la pointwise (o del Linear) que los consume.
     Así bajan pesos, MACs y pico, que es lo que mide evaluar.py.
  2. Fine-tuning corto (SGD + coseno, KD opcional) para recuperar accuracy.
  3. Guarda <nombre>_pN.pth/.onnx, y <nombre>_pN_cle.onnx (con Cross-Layer
     Equalization, ver cle.py), que es el que conviene evaluar.

Cada paso deja un modelo nuevo: un punto más de la curva de Pareto.

    uv run python podar.py salidas/p_dws_kd.pth --pasos 5 --ratio 0.08 --ft-epocas 25 \
        --teacher baseline_resnet56.pth --nombre poda_p
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cle import equalizar
from comun import construir_tp
from datos import augment, batches, cargar_splits, normalizar
from entrenar import evaluar
from modelos import DWS, exportar_onnx


def contar(modelo):
    return sum(p.numel() for p in modelo.parameters())


@torch.no_grad()
def _copiar_conv_bn(src: nn.Sequential, dst: nn.Sequential, out_idx, in_idx=None):
    w = src[0].weight[out_idx]
    if in_idx is not None:
        w = w[:, in_idx]
    dst[0].weight.copy_(w)
    for a in ("weight", "bias", "running_mean", "running_var"):
        getattr(dst[1], a).copy_(getattr(src[1], a)[out_idx])


@torch.no_grad()
def estadisticas(modelo: nn.Module, x: torch.Tensor, bs: int = 500):
    """Media y desvío por canal (post-ReLU) de lo que consume cada capa siguiente:
    la salida de cada depthwise (la lee su pointwise, píxel a píxel) y la salida
    promediada de la última pointwise (la lee el Linear)."""
    bloques = list(modelo.features[1:])
    acc = [[0.0, 0.0, 0] for _ in range(len(bloques) + 1)]

    def sumar(k, v):  # v: [muestras, canales]
        acc[k][0] = acc[k][0] + v.sum(0)
        acc[k][1] = acc[k][1] + (v * v).sum(0)
        acc[k][2] += v.shape[0]

    ganchos = [b.f[0].register_forward_hook(
        lambda m, i, o, k=k: sumar(k, o.float().permute(0, 2, 3, 1).flatten(0, 2)))
        for k, b in enumerate(bloques)]
    ganchos.append(bloques[-1].register_forward_hook(
        lambda m, i, o: sumar(len(bloques), o.float().mean((2, 3)))))
    modelo.eval()
    for j in range(0, len(x), bs):
        modelo(x[j:j + bs])
    for g in ganchos:
        g.remove()
    out = []
    for s, s2, n in acc:
        media = s / n
        out.append((media, (s2 / n - media * media).clamp_min(0).sqrt()))
    return out


@torch.no_grad()
def podar(modelo: nn.Module, cfg: dict, ratio: float, x_cal: torch.Tensor, minimo: int = 8):
    """Devuelve (modelo_podado, cfg_podado) con los pesos de los canales que quedan.

    Compensación: un canal eliminado no aporta sólo variación sino también un valor medio
    (constante) que la capa siguiente usa como sesgo. Ese aporte medio se pasa al sesgo
    del consumidor: running_mean de la BN de la pointwise, o el bias del Linear final.
    """
    assert not cfg.get("head"), "podar.py no soporta 'head'"
    stem, bloques = modelo.features[0], list(modelo.features[1:])
    assert all(isinstance(b, DWS) for b in bloques), "podar.py sólo soporta redes stem + bloques dws"
    st = estadisticas(modelo, x_cal)
    m = [media for media, _ in st]

    # Importancia del canal j: desvío de lo que llega al consumidor x norma de los pesos
    # que lo leen (la parte constante se compensa abajo, la variable se pierde).
    consumidores = [b.f[1][0].weight[:, :, 0, 0] for b in bloques] + [modelo.fc.weight]
    bns = [stem[1]] + [b.f[1][1] for b in bloques]  # BN de cada productor (para los tamaños)
    keep = []
    for (_, desvio), w, bn in zip(st, consumidores, bns):
        c = bn.num_features
        n = max(minimo, c - max(1, round(ratio * c))) if c > minimo else c
        importancia = desvio * w.norm(dim=0)
        idx = importancia.argsort(descending=True)[:n].sort().values
        keep.append(idx)

    nuevo_cfg = {"stem": (len(keep[0]), stem[0].stride[0]),
                 "stages": [("dws", len(keep[i + 1]), 1, b.f[0][0].stride[0], 1)
                            for i, b in enumerate(bloques)]}
    if cfg.get("act"):
        nuevo_cfg["act"] = cfg["act"]

    nuevo = construir_tp(nuevo_cfg).to(next(modelo.parameters()).device)
    def quitados(k):
        mask = torch.ones(bns[k].num_features, dtype=torch.bool, device=keep[k].device)
        mask[keep[k]] = False
        return mask

    _copiar_conv_bn(stem, nuevo.features[0], keep[0])
    for i, (b, b2) in enumerate(zip(bloques, nuevo.features[1:])):
        _copiar_conv_bn(b.f[0], b2.f[0], keep[i])                 # depthwise: canal i -> canal i
        _copiar_conv_bn(b.f[1], b2.f[1], keep[i + 1], keep[i])    # pointwise
        q = quitados(i)                                           # entradas quitadas de la pointwise
        w = b.f[1][0].weight[:, :, 0, 0]                          # [out, in]
        delta = w[:, q] @ m[i][q]                                 # aporte medio perdido
        b2.f[1][1].running_mean.sub_(delta[keep[i + 1]])
    q = quitados(len(bloques))
    nuevo.fc.weight.copy_(modelo.fc.weight[:, keep[-1]])
    nuevo.fc.bias.copy_(modelo.fc.bias + modelo.fc.weight[:, q] @ m[-1][q])
    return nuevo, nuevo_cfg


def ajustar(modelo, teacher, xtr, ytr, epocas, lr, wd, bs, T, alpha, dev):
    if epocas <= 0:
        return
    opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    pasos = epocas * ((len(xtr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pasos)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    for _ in range(epocas):
        modelo.train()
        for xb, yb in batches(xtr, ytr, bs, shuffle=True):
            xb = augment(xb).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                s = modelo(xb)
                loss = F.cross_entropy(s, yb)
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(F.log_softmax(s.float() / T, 1), F.softmax(t.float() / T, 1),
                                  reduction="batchmean") * T ** 2
                    loss = alpha * kd + (1 - alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()


def guardar(modelo, cfg, salidas: Path, nombre: str):
    modelo = modelo.float().to(memory_format=torch.contiguous_format).eval()
    torch.save({"cfg": cfg, "state_dict": modelo.state_dict()}, salidas / f"{nombre}.pth")
    exportar_onnx(modelo, salidas / f"{nombre}.onnx")
    exportar_onnx(equalizar(modelo), salidas / f"{nombre}_cle.onnx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path, help=".pth entrenado (state_dict + cfg)")
    ap.add_argument("--pasos", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.08, help="fracción de canales a quitar por paso")
    ap.add_argument("--ft-epocas", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--salidas", type=Path, default=Path(__file__).resolve().parent / "salidas")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.salidas.mkdir(parents=True, exist_ok=True)
    nombre = args.nombre or f"{args.base.stem}_poda"

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    ck = torch.load(args.base, map_location=dev)
    cfg = ck["cfg"]
    modelo = construir_tp(cfg).to(dev)
    modelo.load_state_dict(ck["state_dict"])

    teacher = None
    if args.teacher:
        tk = torch.load(args.teacher, map_location=dev)
        teacher = construir_tp(tk["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(tk["state_dict"])
        teacher.eval()

    hist = [{"paso": 0, "params": contar(modelo), "val": evaluar(modelo, xva, yva), "cfg": cfg}]
    print(f"[{nombre}] base {args.base.name}: {hist[0]['params']:,} parámetros, val {hist[0]['val']:.4f}",
          flush=True)
    t0 = time.time()
    for paso in range(1, args.pasos + 1):
        modelo, cfg = podar(modelo, cfg, args.ratio, xtr[:5000])
        modelo = modelo.to(memory_format=torch.channels_last)
        val_podado = evaluar(modelo, xva, yva)
        ajustar(modelo, teacher, xtr, ytr, args.ft_epocas, args.lr, args.wd, args.bs, args.T, args.alpha, dev)
        val = evaluar(modelo, xva, yva)
        hist.append({"paso": paso, "params": contar(modelo), "val_tras_podar": val_podado, "val": val,
                     "cfg": cfg, "seg": round(time.time() - t0)})
        print(f"[{nombre}] paso {paso}: {contar(modelo):,} parámetros, val {val_podado:.4f} tras podar "
              f"-> {val:.4f} tras FT ({time.time() - t0:.0f}s)", flush=True)
        guardar(modelo, cfg, args.salidas, f"{nombre}_p{paso}")
        modelo = modelo.to(dev)
        (args.salidas / f"{nombre}.log.json").write_text(json.dumps(
            {"base": str(args.base), "args": {k: str(v) for k, v in vars(args).items()}, "historia": hist},
            indent=2))
    print(f"[{nombre}] listo ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
