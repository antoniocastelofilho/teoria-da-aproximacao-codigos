"""Gera as figuras e os números das tabelas do capítulo 5."""
from pathlib import Path
from math import comb
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
raiz = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(raiz / "Codigos/python"))
from mq_restrito import mq_restrito
from mq_positivos import mq_positivos
from mq_moveis import mq_moveis
from fft import fft
from coef_chebyshev import coef_chebyshev
from clenshaw import clenshaw
from remez import remez

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # datas das fontes
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
cores = ["#0072B2", "#B85C00", "#007A5A"]


def base(n, x):
    """Base de Bernstein de grau n nos pontos x."""
    return np.array([comb(n, k) * x**k * (1 - x)**(n - k) for k in range(n + 1)]).T


# dados com ruído
f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
rng = np.random.default_rng(5)
xd = np.linspace(0, 1, 61)
y = f(xd) + 0.1 * rng.normal(size=61)
t = np.linspace(0, 1, 1001)
B01 = base(7, np.array([0.0, 1.0]))
ajustes = {
    "global": base(7, t) @ np.linalg.lstsq(base(7, xd), y, rcond=None)[0],
    "com restrições": base(7, t) @ mq_restrito(base(7, xd), y, B01, f(np.array([0.0, 1.0]))),
    "móveis": mq_moveis(xd, y, 0.1, 1, t)}
for nome, s in ajustes.items():
    e = s - f(t)
    print(nome, "rms %.4f max %.4f pontas %.4f %.4f" % (np.sqrt(np.mean(e**2)), abs(e).max(), e[0], e[-1]))

# ajuste monótono: c_0 livre e diferenças não negativas
g = lambda x: 1 - np.exp(-5 * x)
y2 = g(xd) + 0.1 * rng.normal(size=61)
n = 9
S = np.tril(np.ones((n + 1, n + 1)))      # c = S d
livre = base(n, t) @ np.linalg.lstsq(base(n, xd), y2, rcond=None)[0]
d = mq_positivos(base(n, xd) @ S, y2, livres=[0])
mono = base(n, t) @ (S @ d)
print("d", np.round(d, 3), "min dif", np.diff(mono).min())
for nome, s in (("livre", livre), ("monótono", mono)):
    print(nome, "rms %.4f max %.4f" % (np.sqrt(np.mean((s - g(t))**2)), abs(s - g(t)).max()))

fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 3.0), layout="constrained")
a.plot(xd, y, "o", color="0.65", ms=2.2)
for (nome, s), c, l in zip(ajustes.items(), cores, ("--", ":", "-")):
    a.plot(t, s, l, color=c, lw=1.4, label=nome)
b.plot(xd, y2, "o", color="0.65", ms=2.2)
b.plot(t, livre, "--", color=cores[0], lw=1.4, label="sem restrição")
b.plot(t, mono, "-", color=cores[1], lw=1.4, label="monótono")
for e in (a, b):
    e.set(xlabel="$x$")
    e.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
    e.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.8)
a.set_yticks([0, 0.5, 1, 1.5], ["0", "0,5", "1", "1,5"])
b.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
fig.savefig(raiz / "Figuras/minimos.pdf")

# condicionamento: potências de x em [0, 1], coeficientes todos iguais a 1
x = np.linspace(0, 1, 101)
for n in (4, 8, 12):
    A = np.vander(x, n + 1, increasing=True)
    v = A @ np.ones(n + 1)
    Q, R = np.linalg.qr(A)
    qr = np.linalg.solve(R, Q.T @ v)
    normais = np.linalg.solve(A.T @ A, A.T @ v)
    print(n, "cond %.2e  normais %.1e  QR %.1e  Bernstein %.1f" % (np.linalg.cond(A),
          np.linalg.norm(normais - 1) / np.sqrt(n + 1), np.linalg.norm(qr - 1) / np.sqrt(n + 1),
          np.linalg.cond(base(n, x))))

# escolha do raio dos mínimos quadrados móveis por validação cruzada
from validacao import validacao
for h in (0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3):
    ajusta = lambda v: mq_moveis(xd, v, h, 1, xd)
    print("h %.2f dados %.4f validação %.4f erro %.4f" % (h, np.sqrt(np.mean((ajusta(y) - y)**2)),
          validacao(ajusta, y), np.sqrt(np.mean((mq_moveis(xd, y, h, 1, t) - f(t))**2))))

# séries de Fourier: fenômeno de Gibbs e coeficientes de Chebyshev
u = np.linspace(-np.pi, np.pi, 4001)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.5), layout="constrained")
a.plot([-np.pi, 0, 0, np.pi], [-1, -1, 1, 1], color="0.6", lw=1)
for m, est, cor in ((3, "--", cores[1]), (15, "-", cores[0])):
    S = 4 / np.pi * sum(np.sin((2 * j - 1) * u) / (2 * j - 1) for j in range(1, m + 1))
    a.plot(u, S, est, color=cor, lw=1.1, label="$n=%d$" % (2 * m - 1))
    print("Gibbs", 2 * m - 1, S.max())
a.set(xlabel=r"$\theta$", ylim=(-1.3, 1.3))
a.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"]); a.set_yticks([-1, 0, 1])
a.legend(loc="lower right", handlelength=1.6)
r = lambda x: 1 / (1 + 25 * x**2)
for g, nome, est, cor in ((np.abs, r"$|x|$", "o", cores[0]), (r, r"$1/(1+25x^2)$", "s", cores[1]), (np.exp, "$e^x$", "^", cores[2])):
    c = np.abs(coef_chebyshev(g, 2**14)[:81])
    k = np.arange(81)[c > 1e-15] if nome == "$e^x$" else np.arange(0, 81, 4)
    b.semilogy(k, c[k], est, color=cor, ms=2.6, label=nome)
b.set(xlabel="$k$", ylabel="$|a_k|$", ylim=(1e-16, 10))
b.set_yticks([1e0, 1e-5, 1e-10, 1e-15]); b.minorticks_off()
b.legend(loc="lower right", handletextpad=0.1, borderpad=0)
fig.savefig(raiz / "Figuras/fourier.pdf")

# tabela: série e interpolação de Chebyshev contra a melhor aproximação
X = np.cos(np.pi * np.arange(20001) / 20000)
for nome, g in (("|x|", np.abs), ("Runge", r)):
    A = coef_chebyshev(g, 2**16)
    for n in (8, 16, 32, 64):
        print(nome, n, "E %.2e série %.2e interpolação %.2e" % (remez(g, n)[2][-1][1],
              abs(clenshaw(A[:n + 1], X) - g(X)).max(), abs(clenshaw(coef_chebyshev(g, n), X) - g(X)).max()))

# espectro de dados com ruído
N, sigma = 128, 0.8
th = 2 * np.pi * np.arange(N) / N
sinal = lambda v: 2 * np.cos(3 * v) - np.sin(7 * v) + 0.6 * np.cos(12 * v)
yr = sinal(th) + sigma * np.random.default_rng(3).normal(size=N)
c = fft(yr) / N
fica = np.abs(c) > 3 * sigma / np.sqrt(N)
s = (fft(np.where(fica, c, 0).conj())).conj().real         # transformada inversa
print("frequências", np.flatnonzero(fica), "erro antes %.3f depois %.3f" % (
      np.sqrt(np.mean((yr - sinal(th))**2)), np.sqrt(np.mean((s - sinal(th))**2))))
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.5), layout="constrained")
a.vlines(np.arange(65), 0, np.abs(c[:65]), color=cores[0], lw=1.1)
a.axhline(3 * sigma / np.sqrt(N), color=cores[1], lw=1, ls="--")
a.set(xlabel="$k$", ylabel=r"$|\hat{c}_k|$", ylim=(0, 1.15))
a.set_xticks([3, 7, 12, 32, 64]); a.set_yticks([0, 0.5, 1], ["0", "0,5", "1"])
b.plot(th, yr, "o", color="0.65", ms=2.2, label="dados")
b.plot(u + np.pi, sinal(u + np.pi), "--", color=cores[1], lw=1, label="sinal")
b.plot(th, s, "-", color=cores[0], lw=1.3, label="filtrado")
b.set(xlabel=r"$\theta$"); b.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=8, handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
fig.savefig(raiz / "Figuras/espectro.pdf")
