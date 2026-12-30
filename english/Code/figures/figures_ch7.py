"""Generate the figures and the numbers of the tables of Chapter 7."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from cross_validation import cross_validation
from bspline_basis import bspline_basis
from cubic_spline import cubic_spline
from smoothing_spline import smoothing_spline

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
u = np.linspace(0, 1, 1001)
t = np.r_[np.zeros(3), np.linspace(0, 1, 6), np.ones(3)]      # n = 7, cubic

# figure 1: the basis and local control
N = bspline_basis(t, 3, u)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for i in range(N.shape[1]):
    s = N[:, i] > 0
    a.plot(u[s], N[s, i], ["-", "--", ":"][i % 3], color=colors[i % 3], lw=1.3)
a.set(xlabel="$x$", ylim=(0, 1.02))
a.set_xticks(np.linspace(0, 1, 6), ["0", "0.2", "0.4", "0.6", "0.8", "1"])
a.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
P = np.array([[0, 0], [0.3, 1.6], [1.6, 2.1], [2.4, 0.6], [3.6, 0.3], [4.3, 1.9], [5.5, 2.0], [5.8, 0.2]])
Q = P.copy(); Q[2] = [1.9, 3.1]
b.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
b.plot(*Q[1:4].T, "o--", color="0.6", lw=0.8, ms=3)
b.plot(*(N @ Q).T, "--", color=colors[1], lw=1.4)
b.plot(*(N @ P).T, "-", color=colors[0], lw=1.6)
b.annotate("$P_2$", P[2], xytext=(0.3, 3.0), ha="center", va="center",
           arrowprops=dict(arrowstyle="-", color="0.3", lw=0.6, shrinkB=2))
b.annotate("$P_2$ moved", Q[2], xytext=(5, 1), textcoords="offset points")
b.set_aspect("equal"); b.axis("off")
fig.savefig(root / "Figures/bsplines.pdf")
print("C changes up to u =", u[np.abs(N[:, 2]) > 0][[0, -1]])

# figure 2: the noisy data of Chapter 5
f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
rng = np.random.default_rng(5)
xd = np.linspace(0, 1, 61)
y = f(xd) + 0.1 * rng.normal(size=61)
fig, a = plt.subplots(figsize=(3.9, 2.5), layout="constrained")
a.plot(xd, y, "o", color="0.65", ms=2.4)
style = {10: ("-", colors[0]), 40: (":", colors[1])}
for m in (3, 5, 10, 20, 40):
    tt = np.r_[np.zeros(3), np.linspace(0, 1, m + 1), np.ones(3)]
    A = bspline_basis(tt, 3, xd)
    s = bspline_basis(tt, 3, u) @ np.linalg.lstsq(A, y, rcond=None)[0]
    print("validation %.4f" % cross_validation(lambda v: A @ np.linalg.lstsq(A, v, rcond=None)[0], y))
    e = s - f(u)
    print("fit", m, m + 3, "rms %.3f max %.3f cond %.1f" % (np.sqrt(np.mean(e**2)), abs(e).max(), np.linalg.cond(A)))
    if m in style:
        a.plot(u, s, style[m][0], color=style[m][1], lw=1.4, label=f"{m} intervals")
a.set(xlabel="$x$"); a.legend(loc="upper left", bbox_to_anchor=(0.5, 0.35), fontsize=8)
a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); a.set_yticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"])
fig.savefig(root / "Figures/spline_fit.pdf")

# table: interpolation error
r = lambda x: 1 / (1 + 25 * x**2)
T, X = np.linspace(-1, 1, 20001), np.linspace(0, 1, 20001)
for n in (10, 20, 40, 80):
    x, z = np.linspace(-1, 1, n + 1), np.linspace(0, 1, n + 1)
    d = 50 / 26**2
    e1 = np.max(np.abs(cubic_spline(x, r(x), T, (d, -d)) - r(T)))
    e2 = np.max(np.abs(cubic_spline(z, np.exp(z), X, (1, np.e)) - np.exp(X)))
    e3 = np.max(np.abs(cubic_spline(z, np.exp(z), X) - np.exp(X)))
    print(n, "%.2e %.2e %.2e" % (e1, e2, e3))

# smoothing splines: the same noisy data
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.6), layout="constrained")
a.plot(xd, y, "o", color="0.65", ms=2.2)
style = {1e-7: (":", colors[1], "$10^{-7}$"), 1e-5: ("-", colors[0], "$10^{-5}$"), 1e-3: ("--", colors[2], "$10^{-3}$")}
Ls = 10.0**np.arange(-8, -1.9, 0.25)
V, E = [], []
for lam in Ls:
    fit = lambda v: smoothing_spline(xd, v, lam)
    s = fit(y)
    e = cubic_spline(xd, s, u) - f(u)
    V.append(cross_validation(fit, y)); E.append(np.sqrt(np.mean(e**2)))
    H = np.array([fit(v) for v in np.eye(61)])
    if abs(np.log10(lam) - round(np.log10(lam))) < 1e-9:
        print("lambda %.0e df %.1f data %.3f validation %.4f error %.3f" % (lam, np.trace(H),
              np.sqrt(np.mean((s - y)**2)), V[-1], E[-1]))
        lam = 10.0**round(np.log10(lam))
        for L in style:
            if np.isclose(lam, L):
                a.plot(u, e + f(u), style[L][0], color=style[L][1], lw=1.3, label=r"$\lambda=$" + style[L][2])
print("minima", Ls[np.argmin(V)], Ls[np.argmin(E)])
a.set(xlabel="$x$"); a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); a.set_yticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"])
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=1, fontsize=8, handlelength=1.8)
b.semilogx(Ls, V, "-", color=colors[0], lw=1.4, label=r"cross-validation")
b.semilogx(Ls, E, "--", color=colors[1], lw=1.4, label="error with respect to $f$")
b.set(xlabel=r"$\lambda$", ylim=(0, 0.25)); b.set_xticks([1e-8, 1e-5, 1e-2]); b.minorticks_off()
b.set_yticks([0, 0.1, 0.2], ["0", "0.1", "0.2"])
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.8)
fig.savefig(root / "Figures/smoothing_spline.pdf")
