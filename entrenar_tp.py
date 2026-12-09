"""
entrenar_tp.py — entrena las arquitecturas de arquitecturas.py con la receta oficial
(entrenar.py de la cátedra: SGD + OneCycle, crop+flip, AMP, KD opcional).

Sólo registra nuestras configuraciones en modelos.CONFIGS y delega en el script oficial,
así la receta es exactamente la de la cátedra. Mismos argumentos:

    uv run python entrenar_tp.py o_dws --epocas 200
    uv run python entrenar_tp.py b_dws --epocas 200 --teacher baseline_resnet56.pth --nombre b_dws_kd
"""

import modelos
from arquitecturas import CANDIDATOS
from comun import construir_tp

modelos.CONFIGS.update(CANDIDATOS)  # mismo dict que importa entrenar.py

import entrenar  # noqa: E402  (después de registrar las configs)

entrenar.construir = construir_tp  # agrega la opción "act": "relu6" de las configs

if __name__ == "__main__":
    entrenar.main()
