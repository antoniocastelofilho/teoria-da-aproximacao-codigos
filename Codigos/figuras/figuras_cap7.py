"""Gera as figuras e os números das tabelas do capítulo 7."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from validacao import validacao
from base_bspline import base_bspline
from spline_cubica import spline_cubica
from spline_suave import spline_suave

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
u = np.linspace(0, 1, 1001)
t = np.r_[np.zeros(3), np.linspace(0, 1, 6), np.ones(3)]      # n = 7, cúbica

# figura 1: a base e o controle local
N = base_bspline(t, 3, u)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for i in range(N.shape[1]):
    s = N[:, i] > 0
    a.plot(u[s], N[s, i], ["-", "--", ":"][i % 3], color=cores[i % 3], lw=1.3)
a.set(xlabel="$x$", ylim=(0, 1.02))
a.set_xticks(np.linspace(0, 1, 6), ["0", "0,2", "0,4", "0,6", "0,8", "1"])
a.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
P = np.array([[0, 0], [0.3, 1.6], [1.6, 2.1], [2.4, 0.6], [3.6, 0.3], [4.3, 1.9], [5.5, 2.0], [5.8, 0.2]])
Q = P.copy(); Q[2] = [1.9, 3.1]
b.plot(*P.T, "o-", color="0.6", lw=0.8, ms=3)
b.plot(*Q[1:4].T, "o--", color="0.6", lw=0.8, ms=3)
b.plot(*(N @ Q).T, "--", color=cores[1], lw=1.4)
b.plot(*(N @ P).T, "-", color=cores[0], lw=1.6)
b.annotate("$P_2$", P[2], xytext=(0.3, 3.0), ha="center", va="center",
           arrowprops=dict(arrowstyle="-", color="0.3", lw=0.6, shrinkB=2))
b.annotate("$P_2$ movido", Q[2], xytext=(5, 1), textcoords="offset points")
b.set_aspect("equal"); b.axis("off")
fig.savefig(raiz / "Figuras/bsplines.pdf")
print("C muda ate u =", u[np.abs(N[:, 2]) > 0][[0, -1]])

# figura 2: os dados com ruído do capítulo 5
f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
rng = np.random.default_rng(5)
xd = np.linspace(0, 1, 61)
y = f(xd) + 0.1 * rng.normal(size=61)
fig, a = plt.subplots(figsize=(3.9, 2.5), layout="constrained")
a.plot(xd, y, "o", color="0.65", ms=2.4)
estilo = {10: ("-", cores[0]), 40: (":", cores[1])}
for m in (3, 5, 10, 20, 40):
    tt = np.r_[np.zeros(3), np.linspace(0, 1, m + 1), np.ones(3)]
    A = base_bspline(tt, 3, xd)
    s = base_bspline(tt, 3, u) @ np.linalg.lstsq(A, y, rcond=None)[0]
    print("validação %.4f" % validacao(lambda v: A @ np.linalg.lstsq(A, v, rcond=None)[0], y))
    e = s - f(u)
    print("ajuste", m, m + 3, "eqm %.3f max %.3f cond %.1f" % (np.sqrt(np.mean(e**2)), abs(e).max(), np.linalg.cond(A)))
    if m in estilo:
        a.plot(u, s, estilo[m][0], color=estilo[m][1], lw=1.4, label=f"{m} intervalos")
a.set(xlabel="$x$"); a.legend(loc="upper left", bbox_to_anchor=(0.5, 0.35), fontsize=8)
a.set_xticks([0, 0.5, 1], ["0", "0,5", "1"]); a.set_yticks([0, 0.5, 1, 1.5], ["0", "0,5", "1", "1,5"])
fig.savefig(raiz / "Figuras/ajuste_spline.pdf")

# tabela: erro da interpolação
r = lambda x: 1 / (1 + 25 * x**2)
T, X = np.linspace(-1, 1, 20001), np.linspace(0, 1, 20001)
for n in (10, 20, 40, 80):
    x, z = np.linspace(-1, 1, n + 1), np.linspace(0, 1, n + 1)
    d = 50 / 26**2
    e1 = np.max(np.abs(spline_cubica(x, r(x), T, (d, -d)) - r(T)))
    e2 = np.max(np.abs(spline_cubica(z, np.exp(z), X, (1, np.e)) - np.exp(X)))
    e3 = np.max(np.abs(spline_cubica(z, np.exp(z), X) - np.exp(X)))
    print(n, "%.2e %.2e %.2e" % (e1, e2, e3))

# splines de suavização: os mesmos dados com ruído
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.6), layout="constrained")
a.plot(xd, y, "o", color="0.65", ms=2.2)
estilo = {1e-7: (":", cores[1], "$10^{-7}$"), 1e-5: ("-", cores[0], "$10^{-5}$"), 1e-3: ("--", cores[2], "$10^{-3}$")}
Ls = 10.0**np.arange(-8, -1.9, 0.25)
V, E = [], []
for lam in Ls:
    ajusta = lambda v: spline_suave(xd, v, lam)
    s = ajusta(y)
    e = spline_cubica(xd, s, u) - f(u)
    V.append(validacao(ajusta, y)); E.append(np.sqrt(np.mean(e**2)))
    H = np.array([ajusta(v) for v in np.eye(61)])
    if abs(np.log10(lam) - round(np.log10(lam))) < 1e-9:
        print("lambda %.0e graus %.1f dados %.3f validação %.4f erro %.3f" % (lam, np.trace(H),
              np.sqrt(np.mean((s - y)**2)), V[-1], E[-1]))
        lam = 10.0**round(np.log10(lam))
        for L in estilo:
            if np.isclose(lam, L):
                a.plot(u, e + f(u), estilo[L][0], color=estilo[L][1], lw=1.3, label=r"$\lambda=$" + estilo[L][2])
print("mínimos", Ls[np.argmin(V)], Ls[np.argmin(E)])
a.set(xlabel="$x$"); a.set_xticks([0, 0.5, 1], ["0", "0,5", "1"]); a.set_yticks([0, 0.5, 1, 1.5], ["0", "0,5", "1", "1,5"])
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=1, fontsize=8, handlelength=1.8)
b.semilogx(Ls, V, "-", color=cores[0], lw=1.4, label=r"validação cruzada")
b.semilogx(Ls, E, "--", color=cores[1], lw=1.4, label="erro em relação a $f$")
b.set(xlabel=r"$\lambda$", ylim=(0, 0.25)); b.set_xticks([1e-8, 1e-5, 1e-2]); b.minorticks_off()
b.set_yticks([0, 0.1, 0.2], ["0", "0,1", "0,2"])
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.8)
fig.savefig(raiz / "Figuras/spline_suave.pdf")
