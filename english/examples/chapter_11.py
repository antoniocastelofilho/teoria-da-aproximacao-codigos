"""Chapter 11: applications (Tables 11.3 and 11.5 and simple cases)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from galerkin import galerkin
from coons import coons, no_fold
from poisson_fem import poisson_fem
from poisson_rbf import poisson_rbf
from network import network
from equidistribute import equidistribute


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
# Galerkin with linear elements: -u'' + (1 + x) u = f, u = sin(pi x) e^x
pi = np.pi
u = lambda x: np.sin(pi * x) * np.exp(x)
f = lambda x: (-np.exp(x) * ((1 - pi**2) * np.sin(pi * x) + 2 * pi * np.cos(pi * x))
               + (1 + x) * u(x))
r, p = np.polynomial.legendre.leggauss(8)
print("Galerkin: unknowns, error of u")
for N in (8, 16, 32, 64):
    m, h = np.linspace(0, 1, N + 1), 1 / N
    x = (m[:-1, None] + h / 2 + h / 2 * r).ravel()
    w = np.tile(h / 2 * p, N)
    I, k = np.eye(N + 1)[:, 1:-1], np.minimum((x * N).astype(int), N - 1)
    B = np.array([np.interp(x, m, e) for e in I.T]).T
    c = galerkin(B, (I[k + 1] - I[k]) * N, w, 1 + x, f(x))
    print("%2d   %.1e" % (N - 1, np.sqrt(w @ (u(x) - B @ c)**2)))

# Coons formula: interior control points from those on the boundary
P = np.zeros((4, 4, 2))
P[:, 0] = [(0, 0), (0.4, 0.25), (0.9, 0.25), (1.4, 0)]
P[:, 3] = [(0.1, 1), (0.5, 1.2), (0.9, 0.8), (1.3, 1.1)]
P[0] = [(0, 0), (-0.15, 0.3), (-0.05, 0.7), (0.1, 1)]
P[3] = [(1.4, 0), (1.6, 0.4), (1.5, 0.8), (1.3, 1.1)]
print("Coons, smallest determinant: %.3f" % no_fold(coons(P)))

# Poisson on the square, with u = e^y sin 2x (the book uses a curved region)
n = 10
s = np.linspace(0, 1, n + 1)
X = np.array([[a, b] for a in s for b in s])
k = lambda i, j: i * (n + 1) + j
tri = np.array([v for i in range(n) for j in range(n) for v in
                ([k(i, j), k(i + 1, j), k(i + 1, j + 1)],
                 [k(i, j), k(i + 1, j + 1), k(i, j + 1)])])
boundary = np.any((X == 0) | (X == 1), axis=1)
U = lambda X: np.sin(2 * X[..., 0]) * np.exp(X[..., 1])
F = lambda X: 3 * U(X)
print("Poisson on the square: finite elements %.1e, Gaussians %.1e" % (
    np.max(np.abs(poisson_fem(X, tri, boundary, F, U(X)) - U(X))),
    np.max(np.abs(poisson_rbf(X, boundary, F(X), U(X), T, 2) - U(T)))))

# Adaptive mesh for arctan(50(x - 1/2))
a = lambda x: np.arctan(50 * (x - 0.5))
z = np.linspace(0, 1, 20001)
d2 = -2 * 50**3 * (z - 0.5) / (1 + 2500 * (z - 0.5)**2)**2
G = np.sqrt(np.abs(d2))
for name, m in (("uniform", np.linspace(0, 1, 41)),
                ("adaptive", equidistribute(G + 0.05 * G.mean(), z, 40))):
    print("%s mesh, N = 40: error %.1e" % (name, np.max(np.abs(a(z) - np.interp(z, m, a(m))))))

# Neural network with the 400 noisy data (a few seconds)
X = points(400)
z = franke(X) + 0.05 * np.random.default_rng(3).normal(size=400)
S = network(X, z, 20, 10000)
print("network, n = 20: error in the data %.3f, error in the function %.3f"
      % (np.sqrt(np.mean((S(X) - z)**2)), rms(S(T))))
