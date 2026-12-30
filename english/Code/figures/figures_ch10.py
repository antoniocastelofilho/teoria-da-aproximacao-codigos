"""Generate the figures and the numbers of the tables of Chapter 10."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from cross_validation import cross_validation
from rbf import rbf
from thin_plate import thin_plate

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]

def franke(X):
    x, y = 9 * X.T
    return (0.75 * np.exp(-((x - 2)**2 + (y - 2)**2) / 4) + 0.75 * np.exp(-(x + 1)**2 / 49 - (y + 1) / 10)
            + 0.5 * np.exp(-((x - 7)**2 + (y - 3)**2) / 4) - 0.2 * np.exp(-(x - 4)**2 - (y - 7)**2))

def corput(i, b):
    r, f = 0.0, 1.0
    while i:
        f /= b; r += f * (i % b); i //= b
    return r

def points(N):
    """N points: 2 sqrt(N) equally spaced on the boundary and the others from Halton."""
    m = round(np.sqrt(N) / 2); s = np.arange(m) / m; o = np.zeros(m)
    B = np.r_[np.c_[s, o], np.c_[1 + o, s], np.c_[1 - s, 1 + o], np.c_[o, 1 - s]]
    return np.r_[B, [[corput(i, 2), corput(i, 3)] for i in range(1, N - 4 * m + 1)]]

g = np.linspace(0, 1, 61)
T = np.array([[a, b] for b in g for a in g]); F = franke(T)
rms = lambda s: np.sqrt(np.mean((s - F)**2))
rng = np.random.default_rng(3)
gauss = lambda e: lambda r: np.exp(-(e * r)**2)
inverse = lambda e: lambda r: 1 / np.sqrt(1 + (e * r)**2)
multi = lambda e: lambda r: np.sqrt(1 + (e * r)**2)
wendland = lambda R: lambda r: np.maximum(1 - r / R, 0)**4 * (1 + 4 * r / R)
spherical = lambda R: lambda r: np.where(r < R, 1 - 1.5 * r / R + 0.5 * (r / R)**3, 0)

for N in (100, 400, 1600):
    X = points(N); y = franke(X)
    for name, phi in (("gauss 8", gauss(8)), ("multi 5", multi(5)), ("wendland 1", wendland(1.0))):
        s, c = rbf(phi, X, y, T); print(N, name, "%.1e %.1e" % (rms(s), c))
    print(N, "thin plate %.1e" % rms(thin_plate(X, y, T)))
X = points(400); y = franke(X); z = y + 0.05 * rng.normal(size=400)
for lam in (0.001, 0.01, 0.1, 1, 10):
    print("validation", lam, "%.4f" % cross_validation(lambda v: rbf(wendland(1.0), X, v, X, lam)[0], z))
for lam in (0, 0.001, 0.01, 0.1, 1, 10):
    print("lambda", lam, "%.3f" % rms(rbf(wendland(1.0), X, z, T, lam)[0]))

# figure 1: profiles and trade-off between error and conditioning
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.4), layout="constrained")
r = np.linspace(0, 1.5, 301)
for phi, color, style, name in ((gauss(2), colors[0], "-", "Gaussian, $\\varepsilon=2$"), (inverse(2), colors[1], "--", "inverse multiq., $\\varepsilon=2$"),
                            (wendland(1.0), colors[2], ":", "Wendland, $R=1$"), (spherical(1.0), "0.35", "-.", "spherical, $R=1$")):
    a.plot(r, phi(r), style, color=color, lw=1.4, label=name)
a.set(xlabel="$r$", ylim=(0, 1.02), xlim=(0, 1.5))
a.set_xticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"]); a.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=8)
E = np.geomspace(2, 40, 45)
R = np.array([(rms(s), c) for s, c in (rbf(gauss(e), X, y, T) for e in E)])
b.loglog(E, R[:, 0], "-", color=colors[0], lw=1.4)
lim = E[R[:, 1] > 1e16].max()
b.axvspan(E[0], lim, color="0.88", lw=0)
b.set(xlabel="$\\varepsilon$", ylabel="error", xlim=(E[0], E[-1]))
b.set_xticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"]); b.minorticks_off()
fig.savefig(root / "Figures/radial.pdf"); print("limit", lim)

# figure 2: interpolation and smoothing
fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.8), layout="constrained", sharey=True)
levels = np.arange(0.1, 1.2, 0.1)
for a, S, name in zip(ax, (F, rbf(wendland(1.0), X, z, T)[0], rbf(wendland(1.0), X, z, T, 0.1)[0]), ("function", "$\\lambda=0$", "$\\lambda=0.1$")):
    a.contour(g, g, S.reshape(61, 61), levels, colors=[colors[0]], linewidths=0.8)
    a.set_title(name, fontsize=9); a.set_aspect("equal")
    a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); a.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    a.set(xlim=(0, 1), ylim=(0, 1))
    for l in ("top", "right"): a.spines[l].set_visible(True)
fig.savefig(root / "Figures/smoothing.pdf")
