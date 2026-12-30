"""Chapter 4: polynomial interpolation (Table 4.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from divided_differences import divided_differences
from barycentric import barycentric
from lebesgue_constant import lebesgue_constant

x = np.array([0.0, 1.0, 2.0, 3.0])
print("divided differences of x^3 at 0, 1, 2, 3:", divided_differences(x, x**3))

f = lambda x: 1 / (1 + 25 * x**2)
print(" n   nodes       error      Lebesgue constant")
for n in (5, 10, 20):
    t = np.concatenate([np.linspace(-1, 1, 20001), 1 - np.linspace(0, 2 / n, 2001)])
    equal = np.linspace(-1, 1, n + 1)
    cheb = np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * n + 2))
    for name, xn in (("equal", equal), ("Chebyshev", cheb)):
        e = np.max(np.abs(barycentric(xn, f(xn), t) - f(t)))
        print("%2d   %-9s   %.4f     %.4g" % (n, name, e, lebesgue_constant(xn, t)))
