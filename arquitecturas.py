"""
Arquitecturas candidatas del TP, en el formato declarativo de modelos.py.

Reglas de diseño que salen del evaluador (pico = buffers int8 vivos):
  - A 32x32 cada canal ocupa 1 KB. Sólo el stem trabaja a esa resolución, y la
    capa siguiente ya baja a 16x16 (una dw con stride 2: entrada C KB + salida C/4 KB).
  - Un bloque residual tiene vivos 3 tensores (entrada, c1, c2); un bloque sin
    atajo (dws) sólo 2. Por eso usamos sobre todo bloques dws.
  - Pesos ~ 1 byte por parámetro + ~24 KB de metadatos y bias: el presupuesto
    real de parámetros es ~130 K (Bronce), ~100 K (Plata) y ~35 K (Oro).
  - El Linear final cuesta C_final x 100 parámetros: es el costo fijo a cuidar.

Las tuplas de stage son (tipo, canales, n_bloques, stride, expansion).
"""

CANDIDATOS: dict[str, dict] = {
    # --- Bronce / Plata: ~100 K parámetros, todos los bloques dws ---
    "b_dws": {
        "stem": (24, 1),
        "stages": [
            ("dws", 64, 1, 2, 1), ("dws", 64, 2, 1, 1),      # 16x16
            ("dws", 128, 1, 2, 1), ("dws", 128, 3, 1, 1),    # 8x8
            ("dws", 192, 1, 2, 1),                           # 4x4
        ],
    },
    # Más cómputo a 16x16 (los MACs sobran en Bronce; los pesos no).
    "b_dws16": {
        "stem": (24, 1),
        "stages": [
            ("dws", 64, 1, 2, 1), ("dws", 64, 4, 1, 1),      # 16x16
            ("dws", 128, 1, 2, 1), ("dws", 128, 3, 1, 1),    # 8x8
            ("dws", 160, 1, 2, 1),                           # 4x4
        ],
    },
    # Variante ResNet: bloques basic a 16x16 (residual: C <= 42 para el pico).
    "b_res": {
        "stem": (24, 1),
        "stages": [
            ("dws", 40, 1, 2, 1), ("basic", 40, 2, 1, 1),    # 16x16
            ("dws", 96, 1, 2, 1), ("dws", 96, 2, 1, 1),      # 8x8
            ("dws", 160, 1, 2, 1),                           # 4x4
        ],
    },
    # --- Plata: más angosto ---
    "p_dws": {
        "stem": (16, 1),
        "stages": [
            ("dws", 48, 1, 2, 1), ("dws", 48, 2, 1, 1),      # 16x16
            ("dws", 112, 1, 2, 1), ("dws", 112, 3, 1, 1),    # 8x8
            ("dws", 160, 1, 2, 1),                           # 4x4
        ],
    },
    # --- Oro: ~35 K parámetros, pico <= 16 KB ---
    "o_dws": {
        "stem": (12, 1),
        "stages": [
            ("dws", 32, 1, 2, 1), ("dws", 32, 1, 1, 1),      # 16x16
            ("dws", 64, 1, 2, 1), ("dws", 64, 2, 1, 1),      # 8x8
            ("dws", 128, 1, 2, 1),                           # 4x4
        ],
    },

    # --- Competencia (ronda 2): menos MACs a 16x16 ---
    # Para el score, 1 M de MACs vale lo mismo que ~7,5 KB de pesos. A 16x16 cada
    # parámetro de una pointwise cuesta 256 MACs; a 4x4, sólo 16. Así que adelgazamos
    # 16x16 y dejamos los canales para 8x8 y 4x4.
    "c_a": {
        "stem": (16, 1),
        "stages": [
            ("dws", 32, 1, 2, 1), ("dws", 32, 1, 1, 1),      # 16x16
            ("dws", 96, 1, 2, 1), ("dws", 96, 3, 1, 1),      # 8x8
            ("dws", 192, 1, 2, 1),                           # 4x4
        ],
    },
    "c_b": {
        "stem": (16, 1),
        "stages": [
            ("dws", 32, 1, 2, 1), ("dws", 32, 1, 1, 1),      # 16x16
            ("dws", 80, 1, 2, 1), ("dws", 80, 3, 1, 1),      # 8x8
            ("dws", 160, 1, 2, 1), ("dws", 160, 1, 1, 1),    # 4x4
        ],
    },
    "c_c": {
        "stem": (16, 1),
        "stages": [
            ("dws", 32, 1, 2, 1),                            # 16x16
            ("dws", 96, 1, 2, 1), ("dws", 96, 2, 1, 1),      # 8x8
            ("dws", 160, 1, 2, 1),                           # 4x4
        ],
    },
}

# --- Ronda 3: las mismas, con ReLU6 (activaciones acotadas => menos pérdida en int8) ---
# DESCARTADO sin entrenar: ESP-DL fusiona Conv+ReLU pero guarda cada Clip (ReLU6) como
# una capa aparte, y el .espdl crece ~20 KB (c_b: 107,7 -> 127,4 KB, score +0,010).
# La pérdida int8 la atacamos con Cross-Layer Equalization (cle.py), que no cuesta pesos.
CANDIDATOS["c_a6"] = {**CANDIDATOS["c_a"], "act": "relu6"}
CANDIDATOS["c_b6"] = {**CANDIDATOS["c_b"], "act": "relu6"}
