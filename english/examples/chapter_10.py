"""Chapter 10: radial basis functions (Tables 10.2 and 10.3)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from rbf import rbf
from thin_plate import thin_plate


def franke(X):
    """Franke function, used in the tests of Chapters 9 to 11."""
    x, y = 9 * X.T
    return (0.75 * np.exp(-((x - 2)**2 + (y - 2)**2) / 4)
            + 0.75 * np.exp(-(x + 1)**2 / 49 - (y + 1) / 10)
            + 0.5 * np.exp(-((x - 7)**2 + (y - 3)**2) / 4)
            - 0.2 * np.exp(-(x - 4)**2 - (y - 7)**2))


def corput(i, b):
    r, f = 0.0, 1.0
    while i:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def points(N):
    """The N points of the book: some on the boundary, the others from Halton."""
    m = round(np.sqrt(N) / 2)
    s, o = np.arange(m) / m, np.zeros(m)
    B = np.r_[np.c_[s, o], np.c_[1 + o, s], np.c_[1 - s, 1 + o], np.c_[o, 1 - s]]
    H = [[corput(i, 2), corput(i, 3)] for i in range(1, N - 4 * m + 1)]
    return np.r_[B, H]


g = np.linspace(0, 1, 61)
T = np.array([[a, b] for b in g for a in g])
rms = lambda s: np.sqrt(np.mean((s - franke(T))**2))
multi = lambda r: np.sqrt(1 + (5 * r)**2)
wendland = lambda r: np.maximum(1 - r, 0)**4 * (1 + 4 * r)
print("exact data: N, multiquadric, Wendland, thin plate")
for N in (100, 400):
    X = points(N)
    y = franke(X)
    print("%4d   %.0e   %.0e   %.0e" % (N, rms(rbf(multi, X, y, T)[0]),
          rms(rbf(wendland, X, y, T)[0]), rms(thin_plate(X, y, T))))
X = points(400)
z = franke(X) + 0.05 * np.random.default_rng(3).normal(size=400)
print("noisy data, Wendland function\nlambda   error")
for lam in (0, 0.001, 0.01, 0.1, 1, 10):
    print("%-6g   %.3f" % (lam, rms(rbf(wendland, X, z, T, lam)[0])))
