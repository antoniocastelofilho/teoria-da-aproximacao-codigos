"""Generate the figures and the table of Chapter 3."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from remez import remez
from fk_approximation import fk_approximation

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
error = lambda f, n: remez(f, n)[2][-1][1]
f1, f3 = np.abs, lambda x: np.abs(x)**3
g = lambda x: 1 / (1 + 25 * x**2)

fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.7), layout="constrained")
ns = np.array([4, 8, 16, 32, 64])
for f, s, c, m, r in [(f1, 1, colors[0], "o", r"$|x|$"), (f3, 3, colors[1], "s", r"$|x|^3$")]:
    e = np.array([error(f, n) for n in ns])
    a.loglog(ns, e, m, color=c, ms=4.5, label=r)
    a.loglog(ns, e[-1] * (ns / ns[-1])**(-float(s)), "-" if s == 1 else "--", color=c, lw=1)
    a.text(13, e[2] * 1.9, f"order $n^{{-{s}}}$", color=c)
a.set(xlabel="$n$", ylabel="$E_n(f)$")
a.set_xticks(ns, [str(n) for n in ns]); a.minorticks_off()
a.legend(loc="lower left", handletextpad=0.2)
nr = np.arange(4, 65, 6)
e = np.array([error(g, n) for n in nr])
rho = (1 + np.sqrt(26)) / 5
b.semilogy(nr, e, "^", color=colors[2], ms=4.5)
b.semilogy(nr, e[-1] * rho**(nr[-1] - nr.astype(float)), "-", color=colors[2], lw=1)
b.text(33, e[4] * 1.6, r"order $(\rho^*)^{-n}$", color=colors[2])
b.set_title(r"$1/(1+25x^2)$", fontsize=9); b.set(xlabel="$n$", xlim=(0, 68))
fig.savefig(root / "Figures/order.pdf")

x = np.cos(np.pi * np.arange(20001) / 20000)
num = lambda v: f"{v:.5f}"
with open(root / "Code/figures/table_abs.tex", "w", encoding="utf-8") as t:
    for n in ns:
        k = np.max(np.abs(fk_approximation(f1, n, x) - f1(x)))
        t.write(f"${n}$ & ${num(error(f1, n))}$ & ${num(k)}$ & ${num(6 / n)}$\\\\\n")

# Fejér and Fejér-Korovkin kernels
t = np.linspace(-np.pi, np.pi, 2001)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained", sharey=True)
for n, style, color in ((5, "--", colors[1]), (15, "-", colors[0])):
    j = np.arange(1, n + 1)
    F = 1 + 2 * np.cos(np.outer(t, j)) @ (1 - j / (n + 1))
    c = np.sin((np.arange(n + 1) + 1) * np.pi / (n + 2))
    K = np.abs(np.exp(1j * np.outer(t, np.arange(n + 1))) @ c)**2 / np.sum(c**2)
    for e, k in ((a, F), (b, K)):
        e.plot(t, k, style, color=color, lw=1.2, label="$n=%d$" % n)
        print("mean", np.mean(k[:-1]), "minimum", k.min())
a.set_title("Fejér, $F_n$", fontsize=9); b.set_title("Fejér-Korovkin, $K_n$", fontsize=9)
for e in (a, b):
    e.set(xlabel="$t$"); e.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    e.legend(loc="upper right", handlelength=1.4, fontsize=8, borderpad=0)
fig.savefig(root / "Figures/kernels.pdf")
