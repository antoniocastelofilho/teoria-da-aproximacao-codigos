"""Capítulo 6: curvas de Bézier (cúbica da Figura 6.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from casteljau import casteljau
from desenha_bezier import desenha_bezier
from eleva_grau import eleva_grau

P = np.array([[0, 0], [0.8, 2.2], [3.0, 2.4], [3.6, 0.2]])
C, esq, dir_ = casteljau(P, 0.4)
print("C(0,4) =", C)
print("pontos de controle do trecho [0; 0,4]:\n", esq)
print("pontos de controle do trecho [0,4; 1]:\n", dir_)
Q = eleva_grau(P)
print("pontos de controle em grau 4:\n", Q)
print("a curva é a mesma:", np.allclose(casteljau(Q, 0.4)[0], C))
print("vértices da poligonal com tolerância 0,01:", len(desenha_bezier(P, 0.01)))
