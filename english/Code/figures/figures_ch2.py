"""Generate the figures and the tables of Chapter 2."""
from math import factorial
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial import chebyshev as ch
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from bernstein import bernstein
from remez import remez
from rational_remez import rational_remez
from pade import pade
from numpy.polynomial import polynomial as P

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
plain = lambda v, _=None: f"{v:g}".replace("-", "\u2212")
colors = ["#0072B2", "#B85C00", "#007A5A"]
x = np.linspace(-1, 1, 2001)

# Figure 1: Chebyshev polynomials
fig, ax = plt.subplots(figsize=(4.8, 2.9))
for n, c, ls in zip([2, 3, 5], colors, ["--", "-.", "-"]):
    ax.plot(x, np.cos(n * np.arccos(x)), color=c, ls=ls, lw=1.5, label=f"$T_{n}$")
ax.axhline(0, color="0.7", lw=0.6, zorder=0)
ax.set(xlabel="$x$", ylim=(-1.1, 1.1), xlim=(-1.02, 1.02))
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.xaxis.set_major_formatter(plain); ax.yaxis.set_major_formatter(plain)
fig.savefig(root / "Figures/chebyshev.pdf")

# Figure 2: alternation of the error for exp, n = 4
c, ref, hist = remez(np.exp, 4)
E = hist[-1][1]
fig, ax = plt.subplots(figsize=(4.8, 2.9))
taylor = sum(x**j / factorial(j) for j in range(5))
ax.plot(x, 1e4 * (np.exp(x) - ch.chebval(x, c)), color=colors[0], lw=1.6)
ax.plot(ref, 1e4 * (np.exp(ref) - ch.chebval(ref, c)), "o", color=colors[1], ms=5, zorder=3)
for s in (1, -1):
    ax.axhline(s * 1e4 * E, color="0.4", ls="--", lw=0.9)
ax.axhline(0, color="0.7", lw=0.6, zorder=0)
ax.text(1.05, 1e4 * E, "$E_4(f)$", va="center"); ax.text(1.05, -1e4 * E, "$-E_4(f)$", va="center")
ax.set(xlabel="$x$", ylabel=r"error $\times\,10^4$", xlim=(-1.04, 1.04))
ax.xaxis.set_major_formatter(plain); ax.yaxis.set_major_formatter(plain)
fig.savefig(root / "Figures/alternation.pdf")

def num(v, d=2):
    m, e = f"{v:.{d}e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"

# Table 1: best approximation, Taylor, and Bernstein for exp on [-1, 1]
with open(root / "Code/figures/table_exp.tex", "w", encoding="utf-8") as t:
    for n in range(1, 8):
        E = remez(np.exp, n)[2][-1][1]
        ty = np.max(np.abs(np.exp(x) - sum(x**j / factorial(j) for j in range(n + 1))))
        be = np.max(np.abs(np.exp(x) - bernstein(lambda s: np.exp(2 * s - 1), n, (x + 1) / 2)))
        t.write(f"{n} & {num(E)} & {num(ty)} & {num(be)} \\\\\n")

# Table 2: Remez iterations for |x - 0.3|, n = 6
with open(root / "Code/figures/table_remez.tex", "w", encoding="utf-8") as t:
    f = lambda s: np.abs(s - 0.3)
    for k, (h, M) in enumerate(remez(f, 6)[2]):
        diff = num(M - h, 1) if M - h > 1e-12 else "$<10^{-12}$"
        t.write(f"{k} & ${h:.8f}$ & ${M:.8f}$ & {diff} \\\\\n")

# Newman's fraction for |x|, in the form used in the proof
def newman(s, n):
    xi = np.exp(-np.arange(n) / np.sqrt(n))
    q = np.prod((xi - s[:, None]) / (xi + s[:, None]), axis=1)
    return s * (1 - q) / (1 + q)
s = np.concatenate([[0], np.logspace(-12, 0, 100001)])      # |x| is even
newman_error = lambda n: np.max(np.abs(s - newman(s, n)))
root_t = lambda u: np.sqrt((1 + u) / 2)                     # sqrt(t), t in [0, 1]

# Table 3: exp, with N + 1 coefficients
with open(root / "Code/figures/table_rational_exp.tex", "w", encoding="utf-8") as t:
    for n in range(1, 5):
        c = [1 / factorial(k) for k in range(2 * n + 1)]
        p, q = pade(c, n, n)
        ty = np.max(np.abs(np.exp(x) - P.polyval(x, c)))
        ep = np.max(np.abs(np.exp(x) - P.polyval(x, p) / P.polyval(x, q)))
        t.write(f"{2*n} & {num(ty)} & {num(ep)} & {num(remez(np.exp, 2*n)[2][-1][1])}"
                f" & {num(rational_remez(np.exp, n, n)[3])} \\\\\n")

# Table 4: |x|, polynomials, Newman, and best fraction
with open(root / "Code/figures/table_rational_abs.tex", "w", encoding="utf-8") as t:
    for n in (4, 8, 16, 36, 64, 100):
        m = num(rational_remez(root_t, n // 2, n // 2)[3], 1) if n <= 8 else "--"
        t.write(f"{n} & {num(remez(np.abs, n)[2][-1][1])} & {num(newman_error(n))}"
                f" & {num(3 * np.exp(-n**0.5))} & {m} \\\\\n")

# Table of the exercise on ln(1 + x)
c = [0] + [(-1) ** (k + 1) / k for k in range(1, 11)]
with open(root / "Code/figures/table_pade_log.tex", "w", encoding="utf-8") as t:
    for n in range(1, 6):
        p, q = pade(c, n, n)
        row = []
        for b in (1, 4):
            u = np.linspace(0, b, 4001)
            row += [np.max(np.abs(np.log1p(u) - P.polyval(u, p) / P.polyval(u, q))),
                      np.max(np.abs(np.log1p(u) - P.polyval(u, c[:2 * n + 1])))]
        t.write(f"{n} & " + " & ".join(num(v, 1) for v in row) + " \\\\\n")

# Figure 3: |x| by polynomials and by fractions; ln(1 + x) by Taylor and Padé
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.0, 2.5))
ns = np.arange(2, 41, 2)
a1.semilogy(ns, [remez(np.abs, n)[2][-1][1] for n in ns], "-o", color=colors[0], ms=3, lw=1.2, label="best polynomial")
a1.semilogy(ns, [newman_error(n) for n in ns], "--s", color=colors[1], ms=3, lw=1.2, label="Newman's fraction")
a1.semilogy(ns[:4], [rational_remez(root_t, n // 2, n // 2)[3] for n in ns[:4]], ":^", color=colors[2], ms=4, lw=1.4,
            label="best fraction")
a1.set(xlabel="$n$", ylabel="error", ylim=(5e-5, 0.3)); a1.minorticks_off()
u = np.linspace(-0.9, 4, 800)
p, q = pade(c[:9], 4, 4)
a2.plot(u, np.log1p(u), color="0.6", lw=3.5, label=r"$\ln(1+x)$")
a2.plot(u, P.polyval(u, p) / P.polyval(u, q), "--", color=colors[1], lw=1.3, label="Padé $[4/4]$")
a2.plot(u, P.polyval(u, c[:9]), "-", color=colors[0], lw=1.2, label="Taylor, degree 8")
a2.set(xlabel="$x$", ylim=(-2.6, 2.2), xlim=(-1, 4.05)); a2.xaxis.set_major_formatter(plain); a2.yaxis.set_major_formatter(plain)
for a in (a1, a2): a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
fig.tight_layout(w_pad=2)
fig.savefig(root / "Figures/rational.pdf")
