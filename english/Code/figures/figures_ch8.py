"""Generate the figures and the numbers of the tables of Chapter 8."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from nurbs import nurbs
from insert_knot import insert_knot
from nurbs_circle import nurbs_circle

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
u = np.linspace(0, 1, 1001)
def clean(a):
    a.set_aspect("equal"); a.axis("off")

# figure 1: conics with weights 1, w, 1, and effect of one weight
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained")
P = np.array([[0, 0], [1.2, 1.7], [2.4, 0]])
a.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
t1 = np.array([0, 0, 0, 1, 1, 1.0])
for w, color, style, name in [(3, colors[1], "--", "hyperbola, $w=3$"), (1, colors[0], "-", "parabola, $w=1$"),
                          (0.3, colors[2], ":", "ellipse, $w=0.3$")]:
    C = nurbs(t1, 2, P, [1, w, 1], u)
    a.plot(*C.T, style, color=color, lw=1.6, label=name)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8, handlelength=2.4)
a.annotate("$P_0$", P[0], xytext=(-9, -3), textcoords="offset points", ha="center")
a.annotate("$P_1$", P[1], xytext=(9, -2), textcoords="offset points", ha="center")
a.annotate("$P_2$", P[2], xytext=(9, -3), textcoords="offset points", ha="center")
clean(a)
t3 = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2]) / 2
P = np.array([[0, 0], [0.4, 1.5], [1.6, 2.2], [2.8, 1.5], [3.2, 0]])
b.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
D = []
for w, color, style in [(6, colors[1], "--"), (1, colors[0], "-"), (0.2, colors[2], ":")]:
    W = [1, 1, w, 1, 1]
    b.plot(*nurbs(t3, 3, P, W, u).T, style, color=color, lw=1.6, label=f"$w_2={w}$")
    D.append(nurbs(t3, 3, P, W, [0.36])[0])
D = np.array(D)
b.plot([D[2, 0], P[2, 0]], [D[2, 1], P[2, 1]], color="0.2", lw=0.7)
b.plot(*D.T, "k.", ms=5)
b.annotate("$P_2$", P[2], xytext=(0, 4), textcoords="offset points", ha="center")
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8, handlelength=2.4)
clean(b)
fig.savefig(root / "Figures/nurbs_weights.pdf")

# figure 2: circle with nine points and insertion of a knot
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained", width_ratios=[1, 1.45])
t, P, w = nurbs_circle()
a.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
a.plot(*nurbs(t, 2, P, w, u).T, color=colors[0], lw=1.6)
for i, (dx, dy) in enumerate([(-15, -2), (-7, -9), (0, -10), (8, -9), (9, -2), (8, 5), (0, 5), (-7, 5)]):
    a.annotate(f"$P_{i}$" if i else "$P_0{=}P_8$", P[i], xytext=(dx if i else -19, dy), textcoords="offset points", ha="center")
clean(a)
t = np.array([0, 0, 0, 0, .2, .4, .6, .8, 1, 1, 1, 1])
P = np.array([[0, 0], [0.3, 1.6], [1.6, 2.1], [2.4, 0.6], [3.6, 0.3], [4.3, 1.9], [5.5, 2.0], [5.8, 0.2]])
t2, Q = insert_knot(t, 3, P, 0.5)
b.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
b.plot(*nurbs(t, 3, P, np.ones(8), u).T, color=colors[0], lw=1.6)
b.plot(*Q[2:7].T, "s--", color=colors[1], lw=1.1, ms=3)
for i, (dx, dy) in {2: (3, 4), 3: (-8, -8), 4: (6, -9), 5: (0, 5)}.items():
    b.annotate(f"$P_{i}$", P[i], xytext=(dx, dy), textcoords="offset points", ha="center")
clean(b)
fig.savefig(root / "Figures/nurbs_circle.pdf")

# figure 3: surfaces of revolution
def revolution(tv, k, G, wg, v, m=121):
    tc, Pc, wc = nurbs_circle()
    A = nurbs(tc, 2, Pc, wc, np.linspace(0, 1, m)); g = nurbs(tv, k, G, wg, v)
    return A[:, None, 0] * g[:, 0], A[:, None, 1] * g[:, 0], np.ones((m, 1)) * g[:, 1]
def project(x, y, z, az=0.55, el=0.42):
    p = -np.sin(az) * x + np.cos(az) * y
    q = np.cos(az) * x + np.sin(az) * y
    return p, z * np.cos(el) - q * np.sin(el), q * np.cos(el) + z * np.sin(el)
def draw(a, S, step, color):
    X, Y, F = project(*S)
    n = np.cross(np.stack([np.gradient(s, axis=0) for s in S], -1), np.stack([np.gradient(s, axis=1) for s in S], -1))
    vis = project(n[..., 0], n[..., 1], n[..., 2])[2] >= 0
    for x, y, s in [*zip(X[::step], Y[::step], vis[::step]), *zip(X.T[::step], Y.T[::step], vis.T[::step])]:
        a.plot(x, y, color="0.8", lw=0.5)
        a.plot(np.where(s, x, np.nan), np.where(s, y, np.nan), color=color, lw=0.9)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.6, 2.4), layout="constrained")
r = np.sqrt(0.5)
G = np.array([[0, -1], [1, -1], [1, 0], [1, 1], [0, 1.0]])
tg = np.array([0, 0, 0, 1, 1, 2, 2, 2]) / 2
draw(a, revolution(tg, 2, G, [1, r, 1, r, 1], np.linspace(1e-3, 1 - 1e-3, 101)), 10, colors[0])
clean(a)
G = np.array([[0.7, 0], [1.6, 0.5], [1.3, 1.7], [0.3, 2.0], [0.8, 3.0]])
draw(b, revolution(t3, 3, G, np.ones(5), np.linspace(0, 1, 101)), 10, colors[1])
clean(b)
fig.savefig(root / "Figures/revolution.pdf")

# table: circle made of m Bézier cubics and of the NURBS of degree 2
for m in (2, 4, 8, 16):
    q = 2 * np.pi / m
    h = 4 / 3 * np.tan(q / 4)
    P = np.array([[1, 0], [1, h], [np.cos(q) + h * np.sin(q), np.sin(q) - h * np.cos(q)], [np.cos(q), np.sin(q)]])
    s = np.linspace(0, 1, 20001)[:, None]
    C = (1 - s)**3 * P[0] + 3 * s * (1 - s)**2 * P[1] + 3 * s**2 * (1 - s) * P[2] + s**3 * P[3]
    print(m, "cubics", 3 * m + 1, "points, error %.1e" % abs(np.linalg.norm(C, axis=1) - 1).max())
tc, Pc, wc = nurbs_circle()
print("NURBS", len(Pc), "points, error %.1e" % abs(np.linalg.norm(nurbs(tc, 2, Pc, wc, np.linspace(0, 1, 2001)), axis=1) - 1).max())
