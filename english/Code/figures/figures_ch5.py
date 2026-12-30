"""Generate the figures and the numbers of the tables of Chapter 5."""
from pathlib import Path
from math import comb
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from constrained_ls import constrained_ls
from nonnegative_ls import nonnegative_ls
from moving_ls import moving_ls
from fft import fft
from chebyshev_coefficients import chebyshev_coefficients
from clenshaw import clenshaw
from remez import remez

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]


def basis(n, x):
    """Bernstein basis of degree n at the points x."""
    return np.array([comb(n, k) * x**k * (1 - x)**(n - k) for k in range(n + 1)]).T


# noisy data
f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
rng = np.random.default_rng(5)
xd = np.linspace(0, 1, 61)
y = f(xd) + 0.1 * rng.normal(size=61)
t = np.linspace(0, 1, 1001)
B01 = basis(7, np.array([0.0, 1.0]))
fits = {
    "global": basis(7, t) @ np.linalg.lstsq(basis(7, xd), y, rcond=None)[0],
    "constrained": basis(7, t) @ constrained_ls(basis(7, xd), y, B01, f(np.array([0.0, 1.0]))),
    "moving": moving_ls(xd, y, 0.1, 1, t)}
for name, s in fits.items():
    e = s - f(t)
    print(name, "rms %.4f max %.4f endpoints %.4f %.4f" % (np.sqrt(np.mean(e**2)), abs(e).max(), e[0], e[-1]))

# monotone fit: c_0 free and nonnegative differences
g = lambda x: 1 - np.exp(-5 * x)
y2 = g(xd) + 0.1 * rng.normal(size=61)
n = 9
S = np.tril(np.ones((n + 1, n + 1)))      # c = S d
free = basis(n, t) @ np.linalg.lstsq(basis(n, xd), y2, rcond=None)[0]
d = nonnegative_ls(basis(n, xd) @ S, y2, free=[0])
mono = basis(n, t) @ (S @ d)
print("d", np.round(d, 3), "min diff", np.diff(mono).min())
for name, s in (("free", free), ("monotone", mono)):
    print(name, "rms %.4f max %.4f" % (np.sqrt(np.mean((s - g(t))**2)), abs(s - g(t)).max()))

fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 3.0), layout="constrained")
a.plot(xd, y, "o", color="0.65", ms=2.2)
for (name, s), c, l in zip(fits.items(), colors, ("--", ":", "-")):
    a.plot(t, s, l, color=c, lw=1.4, label=name)
b.plot(xd, y2, "o", color="0.65", ms=2.2)
b.plot(t, free, "--", color=colors[0], lw=1.4, label="unconstrained")
b.plot(t, mono, "-", color=colors[1], lw=1.4, label="monotone")
for e in (a, b):
    e.set(xlabel="$x$")
    e.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    e.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handlelength=1.8)
a.set_yticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"])
b.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
fig.savefig(root / "Figures/leastsquares.pdf")

# conditioning: powers of x on [0, 1], all coefficients equal to 1
x = np.linspace(0, 1, 101)
for n in (4, 8, 12):
    A = np.vander(x, n + 1, increasing=True)
    v = A @ np.ones(n + 1)
    Q, R = np.linalg.qr(A)
    qr = np.linalg.solve(R, Q.T @ v)
    normal = np.linalg.solve(A.T @ A, A.T @ v)
    print(n, "cond %.2e  normal %.1e  QR %.1e  Bernstein %.1f" % (np.linalg.cond(A),
          np.linalg.norm(normal - 1) / np.sqrt(n + 1), np.linalg.norm(qr - 1) / np.sqrt(n + 1),
          np.linalg.cond(basis(n, x))))

# choice of the radius of moving least squares by cross-validation
from cross_validation import cross_validation
for h in (0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3):
    fit = lambda v: moving_ls(xd, v, h, 1, xd)
    print("h %.2f data %.4f validation %.4f error %.4f" % (h, np.sqrt(np.mean((fit(y) - y)**2)),
          cross_validation(fit, y), np.sqrt(np.mean((moving_ls(xd, y, h, 1, t) - f(t))**2))))

# Fourier series: Gibbs phenomenon and Chebyshev coefficients
u = np.linspace(-np.pi, np.pi, 4001)
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.5), layout="constrained")
a.plot([-np.pi, 0, 0, np.pi], [-1, -1, 1, 1], color="0.6", lw=1)
for m, style, color in ((3, "--", colors[1]), (15, "-", colors[0])):
    S = 4 / np.pi * sum(np.sin((2 * j - 1) * u) / (2 * j - 1) for j in range(1, m + 1))
    a.plot(u, S, style, color=color, lw=1.1, label="$n=%d$" % (2 * m - 1))
    print("Gibbs", 2 * m - 1, S.max())
a.set(xlabel=r"$\theta$", ylim=(-1.3, 1.3))
a.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"]); a.set_yticks([-1, 0, 1])
a.legend(loc="lower right", handlelength=1.6)
r = lambda x: 1 / (1 + 25 * x**2)
for g, name, style, color in ((np.abs, r"$|x|$", "o", colors[0]), (r, r"$1/(1+25x^2)$", "s", colors[1]), (np.exp, "$e^x$", "^", colors[2])):
    c = np.abs(chebyshev_coefficients(g, 2**14)[:81])
    k = np.arange(81)[c > 1e-15] if name == "$e^x$" else np.arange(0, 81, 4)
    b.semilogy(k, c[k], style, color=color, ms=2.6, label=name)
b.set(xlabel="$k$", ylabel="$|a_k|$", ylim=(1e-16, 10))
b.set_yticks([1e0, 1e-5, 1e-10, 1e-15]); b.minorticks_off()
b.legend(loc="lower right", handletextpad=0.1, borderpad=0)
fig.savefig(root / "Figures/fourier.pdf")

# table: Chebyshev series and interpolation against the best approximation
X = np.cos(np.pi * np.arange(20001) / 20000)
for name, g in (("|x|", np.abs), ("Runge", r)):
    A = chebyshev_coefficients(g, 2**16)
    for n in (8, 16, 32, 64):
        print(name, n, "E %.2e series %.2e interpolation %.2e" % (remez(g, n)[2][-1][1],
              abs(clenshaw(A[:n + 1], X) - g(X)).max(), abs(clenshaw(chebyshev_coefficients(g, n), X) - g(X)).max()))

# spectrum of noisy data
N, sigma = 128, 0.8
th = 2 * np.pi * np.arange(N) / N
signal = lambda v: 2 * np.cos(3 * v) - np.sin(7 * v) + 0.6 * np.cos(12 * v)
yr = signal(th) + sigma * np.random.default_rng(3).normal(size=N)
c = fft(yr) / N
keep = np.abs(c) > 3 * sigma / np.sqrt(N)
s = (fft(np.where(keep, c, 0).conj())).conj().real         # inverse transform
print("frequencies", np.flatnonzero(keep), "error before %.3f after %.3f" % (
      np.sqrt(np.mean((yr - signal(th))**2)), np.sqrt(np.mean((s - signal(th))**2))))
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.5), layout="constrained")
a.vlines(np.arange(65), 0, np.abs(c[:65]), color=colors[0], lw=1.1)
a.axhline(3 * sigma / np.sqrt(N), color=colors[1], lw=1, ls="--")
a.set(xlabel="$k$", ylabel=r"$|\hat{c}_k|$", ylim=(0, 1.15))
a.set_xticks([3, 7, 12, 32, 64]); a.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
b.plot(th, yr, "o", color="0.65", ms=2.2, label="data")
b.plot(u + np.pi, signal(u + np.pi), "--", color=colors[1], lw=1, label="signal")
b.plot(th, s, "-", color=colors[0], lw=1.3, label="filtered")
b.set(xlabel=r"$\theta$"); b.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=8, handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
fig.savefig(root / "Figures/spectrum.pdf")
