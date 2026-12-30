"""Capítulo 7: splines e B-splines (Tabelas 7.1 a 7.3)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from spline_cubica import spline_cubica
from base_bspline import base_bspline
from de_boor import de_boor
from spline_suave import spline_suave

X = np.linspace(0, 1, 20001)
print("interpolação de exp\n m   completa   natural")
for m in (10, 20, 40, 80):
    x = np.linspace(0, 1, m + 1)
    e1 = np.max(np.abs(spline_cubica(x, np.exp(x), X, (1, np.e)) - np.exp(X)))
    e2 = np.max(np.abs(spline_cubica(x, np.exp(x), X) - np.exp(X)))
    print("%2d   %.2e   %.2e" % (m, e1, e2))

f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
xd, u = np.linspace(0, 1, 61), np.linspace(0, 1, 1001)
y = f(xd) + 0.1 * np.random.default_rng(5).normal(size=61)
print("ajuste de dados com ruído\n m   eqm")
for m in (3, 5, 10, 20, 40):
    t = np.r_[np.zeros(3), np.linspace(0, 1, m + 1), np.ones(3)]
    c = np.linalg.lstsq(base_bspline(t, 3, xd), y, rcond=None)[0]
    print("%2d   %.3f" % (m, np.sqrt(np.mean((base_bspline(t, 3, u) @ c - f(u))**2))))
print("de Boor e a matriz da base dão o mesmo valor em 0,3:",
      np.isclose(de_boor(t, 3, c, 0.3), (base_bspline(t, 3, [0.3]) @ c)[0]))

print("spline de suavização, com os mesmos dados\nlambda   eqm")
for lam in (1e-8, 1e-6, 1e-5, 1e-4, 1e-2):
    s = spline_cubica(xd, spline_suave(xd, y, lam), u)
    print("%.0e    %.3f" % (lam, np.sqrt(np.mean((s - f(u))**2))))
