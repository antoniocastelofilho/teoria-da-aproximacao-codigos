"""Gera as figuras e as tabelas do capítulo 2."""
from math import factorial
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial import chebyshev as ch
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from bernstein import bernstein
from remez import remez
from remez_racional import remez_racional
from pade import pade
from numpy.polynomial import polynomial as P

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
virgula = lambda v, _=None: f"{v:g}".replace(".", ",").replace("-", "\u2212")
cores = ["#0072B2", "#B85C00", "#007A5A"]
x = np.linspace(-1, 1, 2001)

# Figura 1: polinômios de Chebyshev
fig, ax = plt.subplots(figsize=(4.8, 2.9))
for n, c, ls in zip([2, 3, 5], cores, ["--", "-.", "-"]):
    ax.plot(x, np.cos(n * np.arccos(x)), color=c, ls=ls, lw=1.5, label=f"$T_{n}$")
ax.axhline(0, color="0.7", lw=0.6, zorder=0)
ax.set(xlabel="$x$", ylim=(-1.1, 1.1), xlim=(-1.02, 1.02))
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.xaxis.set_major_formatter(virgula); ax.yaxis.set_major_formatter(virgula)
fig.savefig(raiz / "Figuras/chebyshev.pdf")

# Figura 2: alternância do erro para exp, n = 4
c, ref, hist = remez(np.exp, 4)
E = hist[-1][1]
fig, ax = plt.subplots(figsize=(4.8, 2.9))
taylor = sum(x**j / factorial(j) for j in range(5))
ax.plot(x, 1e4 * (np.exp(x) - ch.chebval(x, c)), color=cores[0], lw=1.6)
ax.plot(ref, 1e4 * (np.exp(ref) - ch.chebval(ref, c)), "o", color=cores[1], ms=5, zorder=3)
for s in (1, -1):
    ax.axhline(s * 1e4 * E, color="0.4", ls="--", lw=0.9)
ax.axhline(0, color="0.7", lw=0.6, zorder=0)
ax.text(1.05, 1e4 * E, "$E_4(f)$", va="center"); ax.text(1.05, -1e4 * E, "$-E_4(f)$", va="center")
ax.set(xlabel="$x$", ylabel=r"erro $\times\,10^4$", xlim=(-1.04, 1.04))
ax.xaxis.set_major_formatter(virgula); ax.yaxis.set_major_formatter(virgula)
fig.savefig(raiz / "Figuras/alternancia.pdf")

def num(v, d=2):
    m, e = f"{v:.{d}e}".split("e")
    return f"${m.replace('.', '{,}')}\\cdot10^{{{int(e)}}}$"

# Tabela 1: melhor aproximação, Taylor e Bernstein para exp em [-1, 1]
with open(raiz / "Codigos/figuras/tabela_exp.tex", "w", encoding="utf-8") as t:
    for n in range(1, 8):
        E = remez(np.exp, n)[2][-1][1]
        ty = np.max(np.abs(np.exp(x) - sum(x**j / factorial(j) for j in range(n + 1))))
        be = np.max(np.abs(np.exp(x) - bernstein(lambda s: np.exp(2 * s - 1), n, (x + 1) / 2)))
        t.write(f"{n} & {num(E)} & {num(ty)} & {num(be)} \\\\\n")

# Tabela 2: iterações de Remez para |x - 0,3|, n = 6
with open(raiz / "Codigos/figuras/tabela_remez.tex", "w", encoding="utf-8") as t:
    f = lambda s: np.abs(s - 0.3)
    for k, (h, M) in enumerate(remez(f, 6)[2]):
        dif = num(M - h, 1) if M - h > 1e-12 else "$<10^{-12}$"
        t.write(f"{k} & ${h:.8f}$ & ${M:.8f}$ & {dif} \\\\\n".replace("0.", "0{,}"))

# Fração de Newman para |x|, na forma da demonstração do teorema
def newman(s, n):
    xi = np.exp(-np.arange(n) / np.sqrt(n))
    q = np.prod((xi - s[:, None]) / (xi + s[:, None]), axis=1)
    return s * (1 - q) / (1 + q)
s = np.concatenate([[0], np.logspace(-12, 0, 100001)])      # |x| é par
erro_newman = lambda n: np.max(np.abs(s - newman(s, n)))
raiz_t = lambda u: np.sqrt((1 + u) / 2)                     # sqrt(t), t em [0, 1]

# Tabela 3: exp, com N + 1 coeficientes
with open(raiz / "Codigos/figuras/tabela_racional_exp.tex", "w", encoding="utf-8") as t:
    for n in range(1, 5):
        c = [1 / factorial(k) for k in range(2 * n + 1)]
        p, q = pade(c, n, n)
        ty = np.max(np.abs(np.exp(x) - P.polyval(x, c)))
        ep = np.max(np.abs(np.exp(x) - P.polyval(x, p) / P.polyval(x, q)))
        t.write(f"{2*n} & {num(ty)} & {num(ep)} & {num(remez(np.exp, 2*n)[2][-1][1])}"
                f" & {num(remez_racional(np.exp, n, n)[3])} \\\\\n")

# Tabela 4: |x|, polinômios, Newman e melhor fração
with open(raiz / "Codigos/figuras/tabela_racional_abs.tex", "w", encoding="utf-8") as t:
    for n in (4, 8, 16, 36, 64, 100):
        m = num(remez_racional(raiz_t, n // 2, n // 2)[3], 1) if n <= 8 else "--"
        t.write(f"{n} & {num(remez(np.abs, n)[2][-1][1])} & {num(erro_newman(n))}"
                f" & {num(3 * np.exp(-n**0.5))} & {m} \\\\\n")

# Tabela do exercício sobre ln(1 + x)
c = [0] + [(-1) ** (k + 1) / k for k in range(1, 11)]
with open(raiz / "Codigos/figuras/tabela_pade_log.tex", "w", encoding="utf-8") as t:
    for n in range(1, 6):
        p, q = pade(c, n, n)
        linha = []
        for b in (1, 4):
            u = np.linspace(0, b, 4001)
            linha += [np.max(np.abs(np.log1p(u) - P.polyval(u, p) / P.polyval(u, q))),
                      np.max(np.abs(np.log1p(u) - P.polyval(u, c[:2 * n + 1])))]
        t.write(f"{n} & " + " & ".join(num(v, 1) for v in linha) + " \\\\\n")

# Figura 3: |x| por polinômios e por frações; ln(1 + x) por Taylor e por Padé
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.0, 2.5))
ns = np.arange(2, 41, 2)
a1.semilogy(ns, [remez(np.abs, n)[2][-1][1] for n in ns], "-o", color=cores[0], ms=3, lw=1.2, label="melhor polinômio")
a1.semilogy(ns, [erro_newman(n) for n in ns], "--s", color=cores[1], ms=3, lw=1.2, label="fração de Newman")
a1.semilogy(ns[:4], [remez_racional(raiz_t, n // 2, n // 2)[3] for n in ns[:4]], ":^", color=cores[2], ms=4, lw=1.4,
            label="melhor fração")
a1.set(xlabel="$n$", ylabel="erro", ylim=(5e-5, 0.3)); a1.minorticks_off()
u = np.linspace(-0.9, 4, 800)
p, q = pade(c[:9], 4, 4)
a2.plot(u, np.log1p(u), color="0.6", lw=3.5, label=r"$\ln(1+x)$")
a2.plot(u, P.polyval(u, p) / P.polyval(u, q), "--", color=cores[1], lw=1.3, label="Padé $[4/4]$")
a2.plot(u, P.polyval(u, c[:9]), "-", color=cores[0], lw=1.2, label="Taylor, grau 8")
a2.set(xlabel="$x$", ylim=(-2.6, 2.2), xlim=(-1, 4.05)); a2.xaxis.set_major_formatter(virgula); a2.yaxis.set_major_formatter(virgula)
for a in (a1, a2): a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
fig.tight_layout(w_pad=2)
fig.savefig(raiz / "Figuras/racional.pdf")
