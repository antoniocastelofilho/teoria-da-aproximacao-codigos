"""Chapter 9: scattered data in the plane (Tables 9.1 and 9.2)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from linear_triangles import linear_triangles
from moving_ls_2d import moving_ls_2d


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
print("exact data: N, triangulation, moving k=1, moving k=2")
for N in (100, 400):
    X = points(N)
    y = franke(X)
    print("%4d   %.1e   %.1e   %.1e" % (N, rms(linear_triangles(X, y, T)),
          rms(moving_ls_2d(X, y, 3 / np.sqrt(N), 1, T)),
          rms(moving_ls_2d(X, y, 4 / np.sqrt(N), 2, T))))
X = points(400)
z = franke(X) + 0.05 * np.random.default_rng(3).normal(size=400)
print("noisy data: triangulation %.3f, moving (k=2, h=0.3) %.3f"
      % (rms(linear_triangles(X, z, T)), rms(moving_ls_2d(X, z, 0.3, 2, T))))
