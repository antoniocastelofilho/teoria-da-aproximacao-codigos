"""Capítulo 11: aplicações (Tabelas 11.3 e 11.5 e casos simples)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from galerkin import galerkin
from coons import coons, nao_dobra
from poisson_mef import poisson_mef
from poisson_rbf import poisson_rbf
from rede import rede
from equidistribui import equidistribui


def franke(X):
    """Função de Franke, usada nos testes dos Capítulos 9 a 11."""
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


def pontos(N):
    """Os N pontos do livro: parte no bordo, os outros de Halton."""
    m = round(np.sqrt(N) / 2)
    s, o = np.arange(m) / m, np.zeros(m)
    B = np.r_[np.c_[s, o], np.c_[1 + o, s], np.c_[1 - s, 1 + o], np.c_[o, 1 - s]]
    H = [[corput(i, 2), corput(i, 3)] for i in range(1, N - 4 * m + 1)]
    return np.r_[B, H]


g = np.linspace(0, 1, 61)
T = np.array([[a, b] for b in g for a in g])
eqm = lambda s: np.sqrt(np.mean((s - franke(T))**2))
# Galerkin com elementos lineares: -u'' + (1 + x) u = f, u = sen(pi x) e^x
pi = np.pi
u = lambda x: np.sin(pi * x) * np.exp(x)
f = lambda x: (-np.exp(x) * ((1 - pi**2) * np.sin(pi * x) + 2 * pi * np.cos(pi * x))
               + (1 + x) * u(x))
r, p = np.polynomial.legendre.leggauss(8)
print("Galerkin: incógnitas, erro de u")
for N in (8, 16, 32, 64):
    m, h = np.linspace(0, 1, N + 1), 1 / N
    x = (m[:-1, None] + h / 2 + h / 2 * r).ravel()
    w = np.tile(h / 2 * p, N)
    I, k = np.eye(N + 1)[:, 1:-1], np.minimum((x * N).astype(int), N - 1)
    B = np.array([np.interp(x, m, e) for e in I.T]).T
    c = galerkin(B, (I[k + 1] - I[k]) * N, w, 1 + x, f(x))
    print("%2d   %.1e" % (N - 1, np.sqrt(w @ (u(x) - B @ c)**2)))

# Fórmula de Coons: pontos de controle do interior a partir do bordo
P = np.zeros((4, 4, 2))
P[:, 0] = [(0, 0), (0.4, 0.25), (0.9, 0.25), (1.4, 0)]
P[:, 3] = [(0.1, 1), (0.5, 1.2), (0.9, 0.8), (1.3, 1.1)]
P[0] = [(0, 0), (-0.15, 0.3), (-0.05, 0.7), (0.1, 1)]
P[3] = [(1.4, 0), (1.6, 0.4), (1.5, 0.8), (1.3, 1.1)]
print("Coons, menor determinante: %.3f" % nao_dobra(coons(P)))

# Poisson no quadrado, com u = e^y sen 2x (o livro usa uma região curva)
n = 10
s = np.linspace(0, 1, n + 1)
X = np.array([[a, b] for a in s for b in s])
k = lambda i, j: i * (n + 1) + j
tri = np.array([v for i in range(n) for j in range(n) for v in
                ([k(i, j), k(i + 1, j), k(i + 1, j + 1)],
                 [k(i, j), k(i + 1, j + 1), k(i, j + 1)])])
bordo = np.any((X == 0) | (X == 1), axis=1)
U = lambda X: np.sin(2 * X[..., 0]) * np.exp(X[..., 1])
F = lambda X: 3 * U(X)
print("Poisson no quadrado: elementos finitos %.1e, gaussianas %.1e" % (
    np.max(np.abs(poisson_mef(X, tri, bordo, F, U(X)) - U(X))),
    np.max(np.abs(poisson_rbf(X, bordo, F(X), U(X), T, 2) - U(T)))))

# Malha adaptada para arctg(50(x - 1/2))
a = lambda x: np.arctan(50 * (x - 0.5))
z = np.linspace(0, 1, 20001)
d2 = -2 * 50**3 * (z - 0.5) / (1 + 2500 * (z - 0.5)**2)**2
G = np.sqrt(np.abs(d2))
for nome, m in (("uniforme", np.linspace(0, 1, 41)),
                ("adaptada", equidistribui(G + 0.05 * G.mean(), z, 40))):
    print("malha %s, N = 40: erro %.1e" % (nome, np.max(np.abs(a(z) - np.interp(z, m, a(m))))))

# Rede neural com os 400 dados com ruído (alguns segundos)
X = pontos(400)
z = franke(X) + 0.05 * np.random.default_rng(3).normal(size=400)
S = rede(X, z, 20, 10000)
print("rede, n = 20: erro nos dados %.3f, erro na função %.3f"
      % (np.sqrt(np.mean((S(X) - z)**2)), eqm(S(T))))
