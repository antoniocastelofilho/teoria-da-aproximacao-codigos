"""Gera a figura e a tabela do capítulo 3."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from remez import remez
from aproxima_fk import aproxima_fk

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
erro = lambda f, n: remez(f, n)[2][-1][1]
f1, f3 = np.abs, lambda x: np.abs(x)**3
g = lambda x: 1 / (1 + 25 * x**2)

fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.7), layout="constrained")
ns = np.array([4, 8, 16, 32, 64])
for f, s, c, m, r in [(f1, 1, cores[0], "o", r"$|x|$"), (f3, 3, cores[1], "s", r"$|x|^3$")]:
    e = np.array([erro(f, n) for n in ns])
    a.loglog(ns, e, m, color=c, ms=4.5, label=r)
    a.loglog(ns, e[-1] * (ns / ns[-1])**(-float(s)), "-" if s == 1 else "--", color=c, lw=1)
    a.text(13, e[2] * 1.9, f"ordem $n^{{-{s}}}$", color=c)
a.set(xlabel="$n$", ylabel="$E_n(f)$")
a.set_xticks(ns, [str(n) for n in ns]); a.minorticks_off()
a.legend(loc="lower left", handletextpad=0.2)
nr = np.arange(4, 65, 6)
e = np.array([erro(g, n) for n in nr])
rho = (1 + np.sqrt(26)) / 5
b.semilogy(nr, e, "^", color=cores[2], ms=4.5)
b.semilogy(nr, e[-1] * rho**(nr[-1] - nr.astype(float)), "-", color=cores[2], lw=1)
b.text(33, e[4] * 1.6, r"ordem $(\rho^*)^{-n}$", color=cores[2])
b.set_title(r"$1/(1+25x^2)$", fontsize=9); b.set(xlabel="$n$", xlim=(0, 68))
fig.savefig(raiz / "Figuras/ordem.pdf")

x = np.cos(np.pi * np.arange(20001) / 20000)
num = lambda v: f"{v:.5f}".replace(".", "{,}")
with open(raiz / "Codigos/figuras/tabela_abs.tex", "w", encoding="utf-8") as t:
    for n in ns:
        k = np.max(np.abs(aproxima_fk(f1, n, x) - f1(x)))
        t.write(f"${n}$ & ${num(erro(f1, n))}$ & ${num(k)}$ & ${num(6 / n)}$\\\\\n")

# núcleos de Fejér e de Fejér-Korovkin
t = np.linspace(-np.pi, np.pi, 2001)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained", sharey=True)
for n, est, cor in ((5, "--", cores[1]), (15, "-", cores[0])):
    j = np.arange(1, n + 1)
    F = 1 + 2 * np.cos(np.outer(t, j)) @ (1 - j / (n + 1))
    c = np.sin((np.arange(n + 1) + 1) * np.pi / (n + 2))
    K = np.abs(np.exp(1j * np.outer(t, np.arange(n + 1))) @ c)**2 / np.sum(c**2)
    for e, k in ((a, F), (b, K)):
        e.plot(t, k, est, color=cor, lw=1.2, label="$n=%d$" % n)
        print("média", np.mean(k[:-1]), "mínimo", k.min())
a.set_title("Fejér, $F_n$", fontsize=9); b.set_title("Fejér-Korovkin, $K_n$", fontsize=9)
for e in (a, b):
    e.set(xlabel="$t$"); e.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    e.legend(loc="upper right", handlelength=1.4, fontsize=8, borderpad=0)
fig.savefig(raiz / "Figuras/nucleos.pdf")
