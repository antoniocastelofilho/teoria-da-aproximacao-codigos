"""Gera as figuras e os números das tabelas do capítulo 10."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from validacao import validacao
from rbf import rbf
from placa_fina import placa_fina

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]

def franke(X):
    x, y = 9 * X.T
    return (0.75 * np.exp(-((x - 2)**2 + (y - 2)**2) / 4) + 0.75 * np.exp(-(x + 1)**2 / 49 - (y + 1) / 10)
            + 0.5 * np.exp(-((x - 7)**2 + (y - 3)**2) / 4) - 0.2 * np.exp(-(x - 4)**2 - (y - 7)**2))

def corput(i, b):
    r, f = 0.0, 1.0
    while i:
        f /= b; r += f * (i % b); i //= b
    return r

def pontos(N):
    """N pontos: 2 sqrt(N) igualmente espaçados no bordo e os outros de Halton."""
    m = round(np.sqrt(N) / 2); s = np.arange(m) / m; o = np.zeros(m)
    B = np.r_[np.c_[s, o], np.c_[1 + o, s], np.c_[1 - s, 1 + o], np.c_[o, 1 - s]]
    return np.r_[B, [[corput(i, 2), corput(i, 3)] for i in range(1, N - 4 * m + 1)]]

g = np.linspace(0, 1, 61)
T = np.array([[a, b] for b in g for a in g]); F = franke(T)
rms = lambda s: np.sqrt(np.mean((s - F)**2))
rng = np.random.default_rng(3)
gauss = lambda e: lambda r: np.exp(-(e * r)**2)
inversa = lambda e: lambda r: 1 / np.sqrt(1 + (e * r)**2)
multi = lambda e: lambda r: np.sqrt(1 + (e * r)**2)
wendland = lambda R: lambda r: np.maximum(1 - r / R, 0)**4 * (1 + 4 * r / R)
esferica = lambda R: lambda r: np.where(r < R, 1 - 1.5 * r / R + 0.5 * (r / R)**3, 0)

for N in (100, 400, 1600):
    X = pontos(N); y = franke(X)
    for nome, phi in (("gauss 8", gauss(8)), ("multi 5", multi(5)), ("wendland 1", wendland(1.0))):
        s, c = rbf(phi, X, y, T); print(N, nome, "%.1e %.1e" % (rms(s), c))
    print(N, "placa %.1e" % rms(placa_fina(X, y, T)))
X = pontos(400); y = franke(X); z = y + 0.05 * rng.normal(size=400)
for lam in (0.001, 0.01, 0.1, 1, 10):
    print("validação", lam, "%.4f" % validacao(lambda v: rbf(wendland(1.0), X, v, X, lam)[0], z))
for lam in (0, 0.001, 0.01, 0.1, 1, 10):
    print("lambda", lam, "%.3f" % rms(rbf(wendland(1.0), X, z, T, lam)[0]))

# figura 1: perfis e compromisso entre erro e condicionamento
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.4), layout="constrained")
r = np.linspace(0, 1.5, 301)
for phi, cor, est, nome in ((gauss(2), cores[0], "-", "gaussiana, $\\varepsilon=2$"), (inversa(2), cores[1], "--", "multiq. inversa, $\\varepsilon=2$"),
                            (wendland(1.0), cores[2], ":", "Wendland, $R=1$"), (esferica(1.0), "0.35", "-.", "esférica, $R=1$")):
    a.plot(r, phi(r), est, color=cor, lw=1.4, label=nome)
a.set(xlabel="$r$", ylim=(0, 1.02), xlim=(0, 1.5))
a.set_xticks([0, 0.5, 1, 1.5], ["0", "0,5", "1", "1,5"]); a.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=8)
E = np.geomspace(2, 40, 45)
R = np.array([(rms(s), c) for s, c in (rbf(gauss(e), X, y, T) for e in E)])
b.loglog(E, R[:, 0], "-", color=cores[0], lw=1.4)
lim = E[R[:, 1] > 1e16].max()
b.axvspan(E[0], lim, color="0.88", lw=0)
b.set(xlabel="$\\varepsilon$", ylabel="erro", xlim=(E[0], E[-1]))
b.set_xticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"]); b.minorticks_off()
fig.savefig(raiz / "Figuras/radiais.pdf"); print("limite", lim)

# figura 2: interpolação e suavização
fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.8), layout="constrained", sharey=True)
niveis = np.arange(0.1, 1.2, 0.1)
for a, S, nome in zip(ax, (F, rbf(wendland(1.0), X, z, T)[0], rbf(wendland(1.0), X, z, T, 0.1)[0]), ("função", "$\\lambda=0$", "$\\lambda=0{,}1$")):
    a.contour(g, g, S.reshape(61, 61), niveis, colors=[cores[0]], linewidths=0.8)
    a.set_title(nome, fontsize=9); a.set_aspect("equal")
    a.set_xticks([0, 0.5, 1], ["0", "0,5", "1"]); a.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
    a.set(xlim=(0, 1), ylim=(0, 1))
    for l in ("top", "right"): a.spines[l].set_visible(True)
fig.savefig(raiz / "Figuras/suavizacao.pdf")
