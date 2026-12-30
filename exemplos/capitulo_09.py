"""Capítulo 9: dados espalhados no plano (Tabelas 9.1 e 9.2)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from linear_triangulos import linear_triangulos
from mq_moveis_2d import mq_moveis_2d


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
print("dados exatos: N, triangulação, móveis k=1, móveis k=2")
for N in (100, 400):
    X = pontos(N)
    y = franke(X)
    print("%4d   %.1e   %.1e   %.1e" % (N, eqm(linear_triangulos(X, y, T)),
          eqm(mq_moveis_2d(X, y, 3 / np.sqrt(N), 1, T)),
          eqm(mq_moveis_2d(X, y, 4 / np.sqrt(N), 2, T))))
X = pontos(400)
z = franke(X) + 0.05 * np.random.default_rng(3).normal(size=400)
print("dados com ruído: triangulação %.3f, móveis (k=2, h=0,3) %.3f"
      % (eqm(linear_triangulos(X, z, T)), eqm(mq_moveis_2d(X, z, 0.3, 2, T))))
