"""Generate the figures and the numbers of the table of Chapter 6."""
from math import comb
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from casteljau import casteljau
from elevate_degree import elevate_degree
from draw_bezier import draw_bezier

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]


def curve(P, t):
    n = len(P) - 1
    return sum(comb(n, k) * (t**k * (1 - t)**(n - k))[:, None] * P[k] for k in range(n + 1))


t = np.linspace(0, 1, 401)
P = np.array([[0, 0], [0.8, 2.2], [3.0, 2.4], [3.6, 0.2]])

# figure 1: de Casteljau and subdivision
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained")
C = curve(P, t)
for e in (a, b):
    e.plot(*C.T, "-", color=colors[0], lw=1.6)
    e.plot(*P.T, "o-", color="0.55", lw=0.9, ms=3.5)
    e.set_aspect("equal"); e.axis("off")
    e.set(xlim=(-0.45, 4.05), ylim=(-0.4, 2.8))
Q, s = P, 0.4
for l, c in (("--", colors[1]), (":", colors[2])):
    Q = (1 - s) * Q[:-1] + s * Q[1:]
    a.plot(*Q.T, "o", ls=l, color=c, lw=1.2, ms=3)
X, E, D = casteljau(P, s)
a.plot(*X, "o", color="black", ms=4.5)
a.annotate("$C(0.4)$", X, xytext=(0, -5), textcoords="offset points", ha="center", va="top")
for i, d in enumerate([(-7, -3), (-7, 3), (7, 3), (7, -3)]):
    a.annotate(f"$P_{i}$", P[i], xytext=d, textcoords="offset points", ha="center", va="center")
b.plot(*E.T, "s--", color=colors[1], lw=1.2, ms=3)
b.plot(*D.T, "^:", color=colors[2], lw=1.4, ms=3)
fig.savefig(root / "Figures/casteljau.pdf")


# table: distance between curve and polygon, at the same parameter
def distance(R):
    n = len(R) - 1
    L = np.array([np.interp(t, np.arange(n + 1) / n, R[:, i]) for i in range(2)]).T
    X = np.array([casteljau(R, s)[0] for s in t])
    return np.max(np.linalg.norm(X - L, axis=1))


pieces, R, degree = [P], P, 3
M = np.max(np.linalg.norm(np.diff(P, 2, axis=0), axis=1))
print("M", M)
for m in range(6):
    target = 3 * 2**m
    while len(R) - 1 < target:
        R = elevate_degree(R)
    print(m, target, "subdiv %.5f bound %.5f | elev %.5f bound %.5f" % (max(distance(p) for p in pieces),
          0.75 * M / 4**m, distance(R), 6 * M / 4 / (target - 1)))
    pieces = [q for p in pieces for q in casteljau(p, 0.5)[1:]]
V = draw_bezier(P, 0.01)
print("polygonal line with tol 0.01:", len(V), "vertices")

# figure 2: the letter B, with segments and cubics
k = 4 / 3 * (np.sqrt(2) - 1)


def bowl(x0, x1, y0, y1):
    """Right outline from (x0, y1) to (x0, y0): two quarters of an ellipse."""
    ym, rx, ry = (y0 + y1) / 2, x1 - x0, (y1 - y0) / 2
    return [np.array([[x0, y1], [x0 + k * rx, y1], [x1, ym + k * ry], [x1, ym]]),
            np.array([[x1, ym], [x1, ym - k * ry], [x0 + k * rx, y0], [x0, y0]])]


segment = lambda *p: [np.array([p[i], p[i + 1]], dtype=float) for i in range(len(p) - 1)]
outer = (segment((1.6, 0), (0, 0), (0, 7), (1.6, 7)) + bowl(1.6, 3.6, 3.7, 7)
        + bowl(1.6, 4.1, 0, 3.7))
top = bowl(1.6, 2.6, 4.15, 6.4) + segment((1.6, 4.15), (0.9, 4.15), (0.9, 6.4), (1.6, 6.4))
bottom = bowl(1.6, 3.1, 0.6, 3.5) + segment((1.6, 0.6), (0.9, 0.6), (0.9, 3.5), (1.6, 3.5))
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
fig, (a, b) = plt.subplots(1, 2, figsize=(4.4, 2.9), layout="constrained")
vs, cs = [], []
for outline in (outer, top, bottom):
    v = np.vstack([outline[0][:1]] + [draw_bezier(p, 0.01)[1:] for p in outline])
    if outline is not outer:
        v = v[::-1]               # opposite orientation: opens the hole
    vs.append(v); cs.append([MplPath.MOVETO] + [MplPath.LINETO] * (len(v) - 1))
    for p in outline:
        a.plot(*curve(p, t).T, "-", color=colors[0], lw=1.5)
        a.plot(*p.T, "o-" if len(p) == 4 else "o", color=colors[1], lw=0.7, ms=2.4)
b.add_patch(PathPatch(MplPath(np.vstack(vs), np.concatenate(cs)), facecolor=colors[0], lw=0))
for e in (a, b):
    e.set_aspect("equal"); e.axis("off"); e.set(xlim=(-0.3, 4.4), ylim=(-0.3, 7.3))
fig.savefig(root / "Figures/letter.pdf")
print("cubics", sum(len(p) == 4 for c in (outer, top, bottom) for p in c), "segments", sum(len(p) == 2 for c in (outer, top, bottom) for p in c), "vertices", sum(map(len, vs)))
q = bowl(0, 1, -1, 1)[0]; r = np.linalg.norm(curve(q, np.linspace(0, 1, 100001)), axis=1)
print("arc", r.max() - 1, r.min() - 1)

# bicubic Bézier surface and its control net
z = np.array([[0, 0.7, 0.7, 0], [0.9, 2.2, 2.2, 0.9], [0.9, 2.2, 2.2, 0.9], [0, 0.7, 0.7, 0]])
R = np.array([[[i, j, z[i, j]] for j in range(4)] for i in range(4)], dtype=float)
w = np.linspace(0, 1, 41)
Bw = np.array([comb(3, k) * w**k * (1 - w)**(3 - k) for k in range(4)]).T
S = np.einsum("ai,bj,ijl->abl", Bw, Bw, R)
fig = plt.figure(figsize=(4.4, 3.3))
e = fig.add_subplot(projection="3d", computed_zorder=False)
e.plot_surface(*np.moveaxis(S, 2, 0), rstride=4, cstride=4, color="#CFE3F2", shade=False,
               edgecolor=colors[0], lw=0.5, zorder=1)
for i in range(4):
    e.plot(*R[i].T, "o-", color=colors[1], lw=0.9, ms=2.8, zorder=2)
    e.plot(*R[:, i].T, "-", color=colors[1], lw=0.9, zorder=2)
for (i, j), d in {(0, 0): (-0.25, -0.2, 0), (3, 0): (0, -0.3, -0.1), (3, 3): (0.25, 0.15, 0)}.items():
    e.text(*(R[i, j] + d), "$P_{%d%d}$" % (i, j), ha="center", va="center")
e.set_axis_off(); e.view_init(28, -62); e.set_box_aspect((3, 3, 2.0), zoom=1.1)
fig.savefig(root / "Figures/surface.pdf")
