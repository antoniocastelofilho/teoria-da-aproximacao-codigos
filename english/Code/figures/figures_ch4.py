"""Generate the figures and the table of Chapter 4."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from remez import remez
from barycentric import barycentric
from lebesgue_constant import lebesgue_constant

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
f = lambda x: 1 / (1 + 25 * x**2)
equal = lambda n: np.linspace(-1, 1, n + 1)
cheb = lambda n: np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * n + 2))

t = np.linspace(-1, 1, 1001)
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.6), sharey=True, layout="constrained")
for a, nodes, name in zip(axes, (equal, cheb), ("equally spaced", "Chebyshev")):
    x = nodes(10)
    a.plot(t, f(t), "--", color=colors[0], lw=1.2, label="$f$")
    a.plot(t, barycentric(x, f(x), t), "-", color=colors[1], lw=1.2, label="$L_{10}f$")
    a.plot(x, f(x), "o", color="black", ms=3, label="nodes")
    a.set_title(name, fontsize=9)
    a.set(xlabel="$x$", ylim=(-0.5, 2.1))
    a.set_xticks([-1, 0, 1])
axes[0].set_yticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
axes[1].legend(loc="upper right")
fig.savefig(root / "Figures/runge.pdf")


def num(v):
    if 1e-3 <= v < 1000:
        s = f"{v:.4f}" if v < 1 else f"{v:.3f}" if v < 10 else f"{v:.1f}"
        return "$" + s + "$"
    m, e = f"{v:.2e}".split("e")
    return "$" + m + rf"\cdot10^{{{int(e)}}}$"


with open(root / "Code/figures/table_runge.tex", "w", encoding="utf-8") as file:
    rows = []
    for n in (5, 10, 20, 30, 40, 50):
        t = np.concatenate([np.linspace(-1, 1, 20001), 1 - np.linspace(0, 2 / n, 2001)])
        v = []
        for x in (equal(n), cheb(n)):
            v += [np.max(np.abs(barycentric(x, f(x), t) - f(t))), lebesgue_constant(x, t)]
        v.append(remez(f, n)[2][-1][1])
        rows.append(f"${n}$ & " + " & ".join(num(u) for u in v) + r"\\")
    file.write("\n".join(rows) + "\n")

# Lebesgue function: sum of the |l_j(x)|, for the two types of nodes
v = np.linspace(-1, 1, 4001)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
n = 10
for e, nodes, color, title in ((a, np.linspace(-1, 1, n + 1), colors[1], "equally spaced"),
                         (b, np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * n + 2)), colors[0], "Chebyshev")):
    L = sum(np.abs(np.nan_to_num(barycentric(nodes, row, v), nan=1)) for row in np.eye(n + 1))
    print("Lebesgue", title, L.max())
    e.plot(v, L, "-", color=color, lw=1.3)
    e.plot(nodes, np.ones(n + 1), "o", color="0.35", ms=2.8)
    e.set_title(title, fontsize=9); e.set(xlabel="$x$", ylim=(0, None)); e.set_xticks([-1, 0, 1])
b.set_ylim(0, 4)
fig.savefig(root / "Figures/lebesgue.pdf")
