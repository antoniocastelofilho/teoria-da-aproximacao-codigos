"""Gera as figuras e os números da tabela do capítulo 6."""
from math import comb
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from casteljau import casteljau
from eleva_grau import eleva_grau
from desenha_bezier import desenha_bezier

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]


def curva(P, t):
    n = len(P) - 1
    return sum(comb(n, k) * (t**k * (1 - t)**(n - k))[:, None] * P[k] for k in range(n + 1))


t = np.linspace(0, 1, 401)
P = np.array([[0, 0], [0.8, 2.2], [3.0, 2.4], [3.6, 0.2]])

# figura 1: de Casteljau e subdivisão
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained")
C = curva(P, t)
for e in (a, b):
    e.plot(*C.T, "-", color=cores[0], lw=1.6)
    e.plot(*P.T, "o-", color="0.55", lw=0.9, ms=3.5)
    e.set_aspect("equal"); e.axis("off")
    e.set(xlim=(-0.45, 4.05), ylim=(-0.4, 2.8))
Q, s = P, 0.4
for l, c in (("--", cores[1]), (":", cores[2])):
    Q = (1 - s) * Q[:-1] + s * Q[1:]
    a.plot(*Q.T, "o", ls=l, color=c, lw=1.2, ms=3)
X, E, D = casteljau(P, s)
a.plot(*X, "o", color="black", ms=4.5)
a.annotate("$C(0{,}4)$", X, xytext=(0, -5), textcoords="offset points", ha="center", va="top")
for i, d in enumerate([(-7, -3), (-7, 3), (7, 3), (7, -3)]):
    a.annotate(f"$P_{i}$", P[i], xytext=d, textcoords="offset points", ha="center", va="center")
b.plot(*E.T, "s--", color=cores[1], lw=1.2, ms=3)
b.plot(*D.T, "^:", color=cores[2], lw=1.4, ms=3)
fig.savefig(raiz / "Figuras/casteljau.pdf")


# tabela: distância entre curva e polígono, no mesmo parâmetro
def distancia(R):
    n = len(R) - 1
    L = np.array([np.interp(t, np.arange(n + 1) / n, R[:, i]) for i in range(2)]).T
    X = np.array([casteljau(R, s)[0] for s in t])
    return np.max(np.linalg.norm(X - L, axis=1))


pedacos, R, grau = [P], P, 3
M = np.max(np.linalg.norm(np.diff(P, 2, axis=0), axis=1))
print("M", M)
for m in range(6):
    alvo = 3 * 2**m
    while len(R) - 1 < alvo:
        R = eleva_grau(R)
    print(m, alvo, "subdiv %.5f cota %.5f | elev %.5f cota %.5f" % (max(distancia(p) for p in pedacos),
          0.75 * M / 4**m, distancia(R), 6 * M / 4 / (alvo - 1)))
    pedacos = [q for p in pedacos for q in casteljau(p, 0.5)[1:]]
V = desenha_bezier(P, 0.01)
print("poligonal com tol 0,01:", len(V), "vertices")

# figura 2: a letra B, com retas e cúbicas
k = 4 / 3 * (np.sqrt(2) - 1)


def bojo(x0, x1, y0, y1):
    """Contorno direito de (x0, y1) a (x0, y0): dois quartos de elipse."""
    ym, rx, ry = (y0 + y1) / 2, x1 - x0, (y1 - y0) / 2
    return [np.array([[x0, y1], [x0 + k * rx, y1], [x1, ym + k * ry], [x1, ym]]),
            np.array([[x1, ym], [x1, ym - k * ry], [x0 + k * rx, y0], [x0, y0]])]


reta = lambda *p: [np.array([p[i], p[i + 1]], dtype=float) for i in range(len(p) - 1)]
fora = (reta((1.6, 0), (0, 0), (0, 7), (1.6, 7)) + bojo(1.6, 3.6, 3.7, 7)
        + bojo(1.6, 4.1, 0, 3.7))
alto = bojo(1.6, 2.6, 4.15, 6.4) + reta((1.6, 4.15), (0.9, 4.15), (0.9, 6.4), (1.6, 6.4))
baixo = bojo(1.6, 3.1, 0.6, 3.5) + reta((1.6, 0.6), (0.9, 0.6), (0.9, 3.5), (1.6, 3.5))
from matplotlib.path import Path as Caminho
from matplotlib.patches import PathPatch
fig, (a, b) = plt.subplots(1, 2, figsize=(4.4, 2.9), layout="constrained")
vs, cs = [], []
for contorno in (fora, alto, baixo):
    v = np.vstack([contorno[0][:1]] + [desenha_bezier(p, 0.01)[1:] for p in contorno])
    if contorno is not fora:
        v = v[::-1]               # sentido contrário: abre o furo
    vs.append(v); cs.append([Caminho.MOVETO] + [Caminho.LINETO] * (len(v) - 1))
    for p in contorno:
        a.plot(*curva(p, t).T, "-", color=cores[0], lw=1.5)
        a.plot(*p.T, "o-" if len(p) == 4 else "o", color=cores[1], lw=0.7, ms=2.4)
b.add_patch(PathPatch(Caminho(np.vstack(vs), np.concatenate(cs)), facecolor=cores[0], lw=0))
for e in (a, b):
    e.set_aspect("equal"); e.axis("off"); e.set(xlim=(-0.3, 4.4), ylim=(-0.3, 7.3))
fig.savefig(raiz / "Figuras/letra.pdf")
print("cubicas", sum(len(p) == 4 for c in (fora, alto, baixo) for p in c), "retas", sum(len(p) == 2 for c in (fora, alto, baixo) for p in c), "vertices", sum(map(len, vs)))
q = bojo(0, 1, -1, 1)[0]; r = np.linalg.norm(curva(q, np.linspace(0, 1, 100001)), axis=1)
print("arco", r.max() - 1, r.min() - 1)

# superfície de Bézier bicúbica e a sua rede de controle
z = np.array([[0, 0.7, 0.7, 0], [0.9, 2.2, 2.2, 0.9], [0.9, 2.2, 2.2, 0.9], [0, 0.7, 0.7, 0]])
R = np.array([[[i, j, z[i, j]] for j in range(4)] for i in range(4)], dtype=float)
w = np.linspace(0, 1, 41)
Bw = np.array([comb(3, k) * w**k * (1 - w)**(3 - k) for k in range(4)]).T
S = np.einsum("ai,bj,ijl->abl", Bw, Bw, R)
fig = plt.figure(figsize=(4.4, 3.3))
e = fig.add_subplot(projection="3d", computed_zorder=False)
e.plot_surface(*np.moveaxis(S, 2, 0), rstride=4, cstride=4, color="#CFE3F2", shade=False,
               edgecolor=cores[0], lw=0.5, zorder=1)
for i in range(4):
    e.plot(*R[i].T, "o-", color=cores[1], lw=0.9, ms=2.8, zorder=2)
    e.plot(*R[:, i].T, "-", color=cores[1], lw=0.9, zorder=2)
for (i, j), d in {(0, 0): (-0.25, -0.2, 0), (3, 0): (0, -0.3, -0.1), (3, 3): (0.25, 0.15, 0)}.items():
    e.text(*(R[i, j] + d), "$P_{%d%d}$" % (i, j), ha="center", va="center")
e.set_axis_off(); e.view_init(28, -62); e.set_box_aspect((3, 3, 2.0), zoom=1.1)
fig.savefig(raiz / "Figuras/superficie.pdf")
