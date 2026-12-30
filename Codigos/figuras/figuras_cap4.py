"""Gera a figura e a tabela do capítulo 4."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from remez import remez
from baricentrica import baricentrica
from constante_lebesgue import constante_lebesgue

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]
f = lambda x: 1 / (1 + 25 * x**2)
iguais = lambda n: np.linspace(-1, 1, n + 1)
cheb = lambda n: np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * n + 2))

t = np.linspace(-1, 1, 1001)
fig, eixos = plt.subplots(1, 2, figsize=(4.8, 2.6), sharey=True, layout="constrained")
for a, nos, nome in zip(eixos, (iguais, cheb), ("igualmente espaçados", "Chebyshev")):
    x = nos(10)
    a.plot(t, f(t), "--", color=cores[0], lw=1.2, label="$f$")
    a.plot(t, baricentrica(x, f(x), t), "-", color=cores[1], lw=1.2, label="$L_{10}f$")
    a.plot(x, f(x), "o", color="black", ms=3, label="nós")
    a.set_title(nome, fontsize=9)
    a.set(xlabel="$x$", ylim=(-0.5, 2.1))
    a.set_xticks([-1, 0, 1])
eixos[0].set_yticks([0, 0.5, 1, 1.5, 2], ["0", "0,5", "1", "1,5", "2"])
eixos[1].legend(loc="upper right")
fig.savefig(raiz / "Figuras/runge.pdf")


def num(v):
    if 1e-3 <= v < 1000:
        s = f"{v:.4f}" if v < 1 else f"{v:.3f}" if v < 10 else f"{v:.1f}"
        return "$" + s.replace(".", "{,}") + "$"
    m, e = f"{v:.2e}".split("e")
    return "$" + m.replace(".", "{,}") + rf"\cdot10^{{{int(e)}}}$"


with open(raiz / "Codigos/figuras/tabela_runge.tex", "w", encoding="utf-8") as arq:
    linhas = []
    for n in (5, 10, 20, 30, 40, 50):
        t = np.concatenate([np.linspace(-1, 1, 20001), 1 - np.linspace(0, 2 / n, 2001)])
        v = []
        for x in (iguais(n), cheb(n)):
            v += [np.max(np.abs(baricentrica(x, f(x), t) - f(t))), constante_lebesgue(x, t)]
        v.append(remez(f, n)[2][-1][1])
        linhas.append(f"${n}$ & " + " & ".join(num(u) for u in v) + r"\\")
    arq.write("\n".join(linhas) + "\n")

# função de Lebesgue: soma dos |l_j(x)|, para os dois tipos de nós
v = np.linspace(-1, 1, 4001)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
n = 10
for e, nos, cor, tit in ((a, np.linspace(-1, 1, n + 1), cores[1], "igualmente espaçados"),
                         (b, np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * n + 2)), cores[0], "Chebyshev")):
    L = sum(np.abs(np.nan_to_num(baricentrica(nos, linha, v), nan=1)) for linha in np.eye(n + 1))
    print("Lebesgue", tit, L.max())
    e.plot(v, L, "-", color=cor, lw=1.3)
    e.plot(nos, np.ones(n + 1), "o", color="0.35", ms=2.8)
    e.set_title(tit, fontsize=9); e.set(xlabel="$x$", ylim=(0, None)); e.set_xticks([-1, 0, 1])
b.set_ylim(0, 4)
fig.savefig(raiz / "Figuras/lebesgue.pdf")
