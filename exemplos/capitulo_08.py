"""Capítulo 8: NURBS (Tabela 8.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from casteljau import casteljau
from circulo_nurbs import circulo_nurbs
from insere_no import insere_no
from nurbs import nurbs

u = np.linspace(0, 1, 2001)
raio = lambda C: np.max(np.abs(np.linalg.norm(C, axis=1) - 1))
print("erro no raio do círculo")
for m in (2, 4, 8, 16):                 # m arcos de Bézier de grau 3
    a = 2 * np.pi / m
    k = 4 / 3 * np.tan(a / 4)
    c, s = np.cos(a), np.sin(a)
    P = np.array([[1, 0], [1, k], [c + k * s, s - k * c], [c, s]])
    print("%2d cúbicas   %.1e" % (m, raio(np.array([casteljau(P, x)[0] for x in u]))))
t, P, w = circulo_nurbs()
C = nurbs(t, 2, P, w, u)
print("NURBS        %.1e" % raio(C))

H = np.column_stack([w[:, None] * P, w])        # coordenadas homogêneas
t2, H2 = insere_no(t, 2, H, 0.1)
C2 = nurbs(t2, 2, H2[:, :2] / H2[:, 2:], H2[:, 2], u)
print("inserir o nó 0,1 não muda a curva:", np.allclose(C, C2))
