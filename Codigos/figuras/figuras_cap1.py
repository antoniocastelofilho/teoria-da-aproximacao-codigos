"""Gera as figuras e a tabela do capítulo 1."""
from math import comb
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from bernstein import bernstein
from erro_bernstein import erro_bernstein as erro

f = lambda x: np.abs(x - 0.5)                # contínua, com um bico
g = lambda x: np.sin(np.pi * x)              # suave

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
virgula = lambda v, _=None: f"{v:g}".replace(".", ",")
cores = ["#0072B2", "#B85C00", "#007A5A"]
x = np.linspace(0, 1, 801)

# Figura 1: base de grau 5
fig, ax = plt.subplots(figsize=(4.8, 2.9))
n = 5
for k in range(n + 1):
    y = comb(n, k) * x**k * (1 - x)**(n - k)
    ax.plot(x, y, color=cores[k % 3], ls=["-", "--"][k // 3], lw=1.5)
    xm = k / n
    ym = comb(n, k) * xm**k * (1 - xm)**(n - k)
    ax.annotate(f"$b_{{{k},5}}$", (xm, ym), xytext=({0: 13, 5: -13}.get(k, 0), 0 if k in (0, 5) else 5), textcoords="offset points",
                ha="center")
ax.set(xlabel="$x$", ylim=(0, 1.12), xlim=(-0.03, 1.03))
ax.xaxis.set_major_formatter(virgula); ax.yaxis.set_major_formatter(virgula)
fig.savefig(raiz / "Figuras/base.pdf")

# Figura 2: B_n f para f(x) = |x - 1/2|
fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.plot(x, f(x), color="black", lw=1.6, label="$f$")
for n, c, ls in zip([4, 16, 64], cores, ["--", "-.", ":"]):
    ax.plot(x, bernstein(f, n, x), color=c, ls=ls, lw=1.6, label=f"$B_{{{n}}}f$")
ax.set(xlabel="$x$", ylim=(0, 0.52), xlim=(-0.01, 1.01))
ax.legend(loc="upper center")
ax.xaxis.set_major_formatter(virgula); ax.yaxis.set_major_formatter(virgula)
fig.savefig(raiz / "Figuras/bico.pdf")

# Figura 3 e tabela: ordem do erro
ns = np.array([4, 8, 16, 32, 64, 128, 256, 512, 1024])
ef = np.array([erro(f, n) for n in ns]); eg = np.array([erro(g, n) for n in ns])
fig, ax = plt.subplots(figsize=(4.8, 3.1))
ax.loglog(ns, ef, "o-", color=cores[0], ms=4, label=r"$f(x)=|x-1/2|$")
ax.loglog(ns, eg, "s-", color=cores[1], ms=4, label=r"$g(x)=\mathrm{sen}(\pi x)$")
ax.loglog(ns, 1 / np.sqrt(2 * np.pi * ns), "--", color="0.35", lw=1, label=r"$(2\pi n)^{-1/2}$")
ax.loglog(ns, np.pi**2 / (8 * ns), ":", color="0.35", lw=1.3, label=r"$\pi^2/(8n)$")
ax.set(xlabel="$n$", ylabel="erro máximo")
ax.legend(loc="lower left")
fig.savefig(raiz / "Figuras/erro.pdf")

num = lambda v: f"{v:.5f}".replace(".", "{,}")
with open(raiz / "Codigos/figuras/tabela_erro.tex", "w", encoding="utf-8") as t:
    for n in [4, 16, 64, 256, 1024]:
        a, b = erro(f, n), erro(g, n)
        t.write(f"{n} & ${num(a)}$ & ${num(a*np.sqrt(n))}$ & ${num(b)}$ & ${num(b*n)}$ \\\\\n")
