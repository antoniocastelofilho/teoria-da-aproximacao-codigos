"""Chapter 7: splines and B-splines (Tables 7.1 to 7.3)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from cubic_spline import cubic_spline
from bspline_basis import bspline_basis
from de_boor import de_boor
from smoothing_spline import smoothing_spline

X = np.linspace(0, 1, 20001)
print("interpolation of exp\n m   complete   natural")
for m in (10, 20, 40, 80):
    x = np.linspace(0, 1, m + 1)
    e1 = np.max(np.abs(cubic_spline(x, np.exp(x), X, (1, np.e)) - np.exp(X)))
    e2 = np.max(np.abs(cubic_spline(x, np.exp(x), X) - np.exp(X)))
    print("%2d   %.2e   %.2e" % (m, e1, e2))

f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
xd, u = np.linspace(0, 1, 61), np.linspace(0, 1, 1001)
y = f(xd) + 0.1 * np.random.default_rng(5).normal(size=61)
print("fit of noisy data\n m   rms")
for m in (3, 5, 10, 20, 40):
    t = np.r_[np.zeros(3), np.linspace(0, 1, m + 1), np.ones(3)]
    c = np.linalg.lstsq(bspline_basis(t, 3, xd), y, rcond=None)[0]
    print("%2d   %.3f" % (m, np.sqrt(np.mean((bspline_basis(t, 3, u) @ c - f(u))**2))))
print("de Boor and the basis matrix give the same value at 0.3:",
      np.isclose(de_boor(t, 3, c, 0.3), (bspline_basis(t, 3, [0.3]) @ c)[0]))

print("smoothing spline, with the same data\nlambda   rms")
for lam in (1e-8, 1e-6, 1e-5, 1e-4, 1e-2):
    s = cubic_spline(xd, smoothing_spline(xd, y, lam), u)
    print("%.0e    %.3f" % (lam, np.sqrt(np.mean((s - f(u))**2))))
