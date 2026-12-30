"""Gera as figuras e os números das tabelas do capítulo 9."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from validacao import validacao
from scipy.spatial import cKDTree, Delaunay
from linear_triangulos import linear_triangulos
from mq_moveis_2d import mq_moveis_2d

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]

def franke(X):
    x, y = 9 * X.T
    return (0.75 * np.exp(-((x - 2)**2 + (y - 2)**2) / 4) + 0.75 * np.exp(-(x + 1)**2 / 49 - (y + 1) / 10)
            + 0.5 * np.exp(-((x - 7)**2 + (y - 3)**2) / 4) - 0.2 * np.exp(-(x - 4)**2 - (y - 7)**2))

def corput(i, b):
    r, f = 0.0, 1.0
    while i:
        f /= b; r += f * (i % b); i //= b
    return r

def pontos(N):
    """N pontos: 2 sqrt(N) igualmente espaçados no bordo e os outros de Halton."""
    m = round(np.sqrt(N) / 2); s = np.arange(m) / m; o = np.zeros(m)
    B = np.r_[np.c_[s, o], np.c_[1 + o, s], np.c_[1 - s, 1 + o], np.c_[o, 1 - s]]
    return np.r_[B, [[corput(i, 2), corput(i, 3)] for i in range(1, N - 4 * m + 1)]]

g = np.linspace(0, 1, 61)
T = np.array([[a, b] for b in g for a in g]); F = franke(T)
rms = lambda s: np.sqrt(np.mean((s - F)**2))
rng = np.random.default_rng(3)
for N in (100, 400, 1600):
    X = pontos(N); y = franke(X)
    print(N, "delta %.3f" % cKDTree(X).query(T)[0].max(), "tri %.1e" % rms(linear_triangulos(X, y, T)),
          "mq1 %.1e" % rms(mq_moveis_2d(X, y, 3 / np.sqrt(N), 1, T)), "mq2 %.1e" % rms(mq_moveis_2d(X, y, 4 / np.sqrt(N), 2, T)))
X = pontos(400); z = franke(X) + 0.05 * rng.normal(size=400)
E1 = linear_triangulos(X, z, T); print("ruido tri %.3f" % rms(E1))
for h in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
    print("ruido h", h, *["%.3f" % rms(mq_moveis_2d(X, z, h, k, T)) if k < 2 or h > .12 else "-" for k in (1, 2)])
for k in (1, 2):  # demora alguns minutos
    for h in (0.15, 0.2, 0.3, 0.4, 0.5):
        print("validação", k, h, "%.4f" % validacao(lambda v: mq_moveis_2d(X, v, h, k, X), z))
E2 = mq_moveis_2d(X, z, 0.3, 2, T)

# figura 1: superfície de Franke, dados com ruído
fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.95), layout="constrained", sharey=True)
niveis = np.arange(0.1, 1.2, 0.1)
for a, S, nome in zip(ax, (F, E1, E2), ("função", "triangulação", "mínimos quadrados\nmóveis")):
    a.contour(g, g, S.reshape(61, 61), niveis, colors=[cores[0]], linewidths=0.8)
    a.set_title(nome, fontsize=9); a.set_aspect("equal")
    a.set_xticks([0, 0.5, 1], ["0", "0,5", "1"]); a.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    a.set(xlim=(0, 1), ylim=(0, 1))
    for l in ("top", "right"): a.spines[l].set_visible(True)
ax[0].plot(*X.T, ".", color="0.55", ms=1.3)
fig.savefig(raiz / "Figuras/franke.pdf")

# figura 2: rede no triângulo e triangulação de Delaunay
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.2), layout="constrained")
V = np.array([[0, 0], [3, 0], [1.2, 2.4]])
P = {(i, j, 3 - i - j): (i * V[0] + j * V[1] + (3 - i - j) * V[2]) / 3 for i in range(4) for j in range(4 - i)}
for p in P:
    for d in ((1, -1, 0), (0, 1, -1), (1, 0, -1)):
        q = tuple(np.add(p, d))
        if q in P: a.plot(*np.array([P[p], P[q]]).T, color="0.65", lw=0.8)
for p, c in P.items():
    a.plot(*c, "o", color=cores[0], ms=3.5)
    a.annotate("".join(map(str, p)), c, xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8,
               bbox=dict(fc="white", ec="none", pad=0.4))
a.set_aspect("equal"); a.axis("off"); a.margins(0.08)
rng = np.random.default_rng(12)
X = np.array([[0.1, 0.2], [0.95, 0.05], [2.0, 0.15], [2.9, 0.4], [0.5, 0.95], [1.35, 0.85], [2.3, 1.1], [0.2, 1.9], [1.2, 1.75], [2.1, 2.0], [2.9, 1.7]])
D = Delaunay(X)
b.triplot(*X.T, D.simplices, color="0.5", lw=0.8)
b.plot(*X.T, "o", color=cores[0], ms=3.5)
j = D.find_simplex([[1.7, 1.3]])[0]; W = X[D.simplices[j]]
c = np.linalg.solve(2 * (W[1:] - W[0]), (W[1:]**2 - W[0]**2).sum(1)); r = np.hypot(*(W[0] - c))
b.fill(*W.T, color=cores[1], alpha=0.25)
q = np.linspace(0, 2 * np.pi, 200); b.plot(c[0] + r * np.cos(q), c[1] + r * np.sin(q), "--", color=cores[1], lw=1.1)
b.set_aspect("equal"); b.axis("off")
fig.savefig(raiz / "Figuras/triangulos.pdf")
