"""Gera as figuras e os números das tabelas do capítulo 8."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from nurbs import nurbs
from insere_no import insere_no
from circulo_nurbs import circulo_nurbs

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
u = np.linspace(0, 1, 1001)
def limpa(a):
    a.set_aspect("equal"); a.axis("off")

# figura 1: cônicas com pesos 1, w, 1, e efeito de um peso
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained")
P = np.array([[0, 0], [1.2, 1.7], [2.4, 0]])
a.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
t1 = np.array([0, 0, 0, 1, 1, 1.0])
for w, cor, est, nome in [(3, cores[1], "--", "hipérbole, $w=3$"), (1, cores[0], "-", "parábola, $w=1$"),
                          (0.3, cores[2], ":", "elipse, $w=0{,}3$")]:
    C = nurbs(t1, 2, P, [1, w, 1], u)
    a.plot(*C.T, est, color=cor, lw=1.6, label=nome)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8, handlelength=2.4)
a.annotate("$P_0$", P[0], xytext=(-9, -3), textcoords="offset points", ha="center")
a.annotate("$P_1$", P[1], xytext=(9, -2), textcoords="offset points", ha="center")
a.annotate("$P_2$", P[2], xytext=(9, -3), textcoords="offset points", ha="center")
limpa(a)
t3 = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2]) / 2
P = np.array([[0, 0], [0.4, 1.5], [1.6, 2.2], [2.8, 1.5], [3.2, 0]])
b.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
D = []
for w, cor, est in [(6, cores[1], "--"), (1, cores[0], "-"), (0.2, cores[2], ":")]:
    W = [1, 1, w, 1, 1]
    b.plot(*nurbs(t3, 3, P, W, u).T, est, color=cor, lw=1.6, label="$w_2=" + str(w).replace(".", "{,}") + "$")
    D.append(nurbs(t3, 3, P, W, [0.36])[0])
D = np.array(D)
b.plot([D[2, 0], P[2, 0]], [D[2, 1], P[2, 1]], color="0.2", lw=0.7)
b.plot(*D.T, "k.", ms=5)
b.annotate("$P_2$", P[2], xytext=(0, 4), textcoords="offset points", ha="center")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8, handlelength=2.4)
limpa(b)
fig.savefig(raiz / "Figuras/pesos_nurbs.pdf")

# figura 2: círculo com nove pontos e inserção de um nó
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained", width_ratios=[1, 1.45])
t, P, w = circulo_nurbs()
a.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
a.plot(*nurbs(t, 2, P, w, u).T, color=cores[0], lw=1.6)
for i, (dx, dy) in enumerate([(-15, -2), (-7, -9), (0, -10), (8, -9), (9, -2), (8, 5), (0, 5), (-7, 5)]):
    a.annotate(f"$P_{i}$" if i else "$P_0{=}P_8$", P[i], xytext=(dx if i else -19, dy), textcoords="offset points", ha="center")
limpa(a)
t = np.array([0, 0, 0, 0, .2, .4, .6, .8, 1, 1, 1, 1])
P = np.array([[0, 0], [0.3, 1.6], [1.6, 2.1], [2.4, 0.6], [3.6, 0.3], [4.3, 1.9], [5.5, 2.0], [5.8, 0.2]])
t2, Q = insere_no(t, 3, P, 0.5)
b.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
b.plot(*nurbs(t, 3, P, np.ones(8), u).T, color=cores[0], lw=1.6)
b.plot(*Q[2:7].T, "s--", color=cores[1], lw=1.1, ms=3)
for i, (dx, dy) in {2: (3, 4), 3: (-8, -8), 4: (6, -9), 5: (0, 5)}.items():
    b.annotate(f"$P_{i}$", P[i], xytext=(dx, dy), textcoords="offset points", ha="center")
limpa(b)
fig.savefig(raiz / "Figuras/circulo_nurbs.pdf")

# figura 3: superfícies de revolução
def revolucao(tv, k, G, wg, v, m=121):
    tc, Pc, wc = circulo_nurbs()
    A = nurbs(tc, 2, Pc, wc, np.linspace(0, 1, m)); g = nurbs(tv, k, G, wg, v)
    return A[:, None, 0] * g[:, 0], A[:, None, 1] * g[:, 0], np.ones((m, 1)) * g[:, 1]
def tela(x, y, z, az=0.55, el=0.42):
    p = -np.sin(az) * x + np.cos(az) * y
    q = np.cos(az) * x + np.sin(az) * y
    return p, z * np.cos(el) - q * np.sin(el), q * np.cos(el) + z * np.sin(el)
def desenha(a, S, passo, cor):
    X, Y, F = tela(*S)
    n = np.cross(np.stack([np.gradient(s, axis=0) for s in S], -1), np.stack([np.gradient(s, axis=1) for s in S], -1))
    vis = tela(n[..., 0], n[..., 1], n[..., 2])[2] >= 0
    for x, y, s in [*zip(X[::passo], Y[::passo], vis[::passo]), *zip(X.T[::passo], Y.T[::passo], vis.T[::passo])]:
        a.plot(x, y, color="0.8", lw=0.5)
        a.plot(np.where(s, x, np.nan), np.where(s, y, np.nan), color=cor, lw=0.9)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.6, 2.4), layout="constrained")
r = np.sqrt(0.5)
G = np.array([[0, -1], [1, -1], [1, 0], [1, 1], [0, 1.0]])
tg = np.array([0, 0, 0, 1, 1, 2, 2, 2]) / 2
desenha(a, revolucao(tg, 2, G, [1, r, 1, r, 1], np.linspace(1e-3, 1 - 1e-3, 101)), 10, cores[0])
limpa(a)
G = np.array([[0.7, 0], [1.6, 0.5], [1.3, 1.7], [0.3, 2.0], [0.8, 3.0]])
desenha(b, revolucao(t3, 3, G, np.ones(5), np.linspace(0, 1, 101)), 10, cores[1])
limpa(b)
fig.savefig(raiz / "Figuras/revolucao.pdf")

# tabela: círculo feito de m cúbicas de Bézier e da NURBS de grau 2
for m in (2, 4, 8, 16):
    q = 2 * np.pi / m
    h = 4 / 3 * np.tan(q / 4)
    P = np.array([[1, 0], [1, h], [np.cos(q) + h * np.sin(q), np.sin(q) - h * np.cos(q)], [np.cos(q), np.sin(q)]])
    s = np.linspace(0, 1, 20001)[:, None]
    C = (1 - s)**3 * P[0] + 3 * s * (1 - s)**2 * P[1] + 3 * s**2 * (1 - s) * P[2] + s**3 * P[3]
    print(m, "cúbicas", 3 * m + 1, "pontos, erro %.1e" % abs(np.linalg.norm(C, axis=1) - 1).max())
tc, Pc, wc = circulo_nurbs()
print("NURBS", len(Pc), "pontos, erro %.1e" % abs(np.linalg.norm(nurbs(tc, 2, Pc, wc, np.linspace(0, 1, 2001)), axis=1) - 1).max())
