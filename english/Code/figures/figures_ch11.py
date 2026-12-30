"""Generate the figures and the numbers of the tables of Chapter 11."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import comb
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "Code/python"))
from galerkin import galerkin
from equidistribute import equidistribute
from coons import coons, no_fold
from poisson_fem import poisson_fem
from poisson_rbf import poisson_rbf
from network import network

import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)      # font dates
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "cm", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
colors = ["#0072B2", "#B85C00", "#007A5A"]
pi = np.pi

# ---- Galerkin in one variable: -u'' + (1+x) u = f, u = sin(pi x) e^x
u = lambda x: np.sin(pi * x) * np.exp(x)
du = lambda x: np.exp(x) * (pi * np.cos(pi * x) + np.sin(pi * x))
q = lambda x: 1 + x
f = lambda x: -np.exp(x) * ((1 - pi**2) * np.sin(pi * x) + 2 * pi * np.cos(pi * x)) + q(x) * u(x)
g8, w8 = np.polynomial.legendre.leggauss(8)
def quad(mesh):
    h = np.diff(mesh)
    return ((mesh[:-1] + h / 2)[:, None] + h[:, None] / 2 * g8).ravel(), (h[:, None] / 2 * w8).ravel()
def errors(B, dB, x, w):
    c = galerkin(B, dB, w, q(x), f(x))
    return np.sqrt(w @ (du(x) - dB @ c)**2), np.sqrt(w @ (u(x) - B @ c)**2)
def linear(N):
    m = np.linspace(0, 1, N + 1); x, w = quad(m); I = np.eye(N + 1)[:, 1:-1]
    B = np.array([np.interp(x, m, e) for e in I.T]).T
    k = np.minimum((x * N).astype(int), N - 1)
    return errors(B, (I[k + 1] - I[k]) * N, x, w)
def polynomials(n):
    x, w = quad(np.linspace(0, 1, 11)); L = np.polynomial.legendre.legvander(2 * x - 1, n)
    k = np.arange(1, n)
    return errors((L[:, 2:] - L[:, :-2]) / (2 * (2 * k + 1)), L[:, 1:-1], x, w)
print("Galerkin linear (unknowns, error of the derivative, error)")
for N in (4, 8, 16, 32, 64): print(N - 1, "%.1e %.1e" % linear(N))
print("Galerkin polynomials (degree)")
for n in (4, 6, 8, 10, 12): print(n, n - 1, "%.1e %.1e" % polynomials(n))

# ---- equidistribution for the square root of x
fine = np.linspace(0, 1, 200001)**8
def mesh_error(m):
    return np.max(np.abs(np.sqrt(fine) - np.interp(fine, m, np.sqrt(m))))
print("root: N, uniform, (i/N)^4")
for N in (10, 20, 40, 80): print(N, "%.1e %.1e" % (mesh_error(np.linspace(0, 1, N + 1)), mesh_error(np.linspace(0, 1, N + 1)**4)))
# layer: f(x) = arctan(50(x - 1/2)); g bounded below
c = lambda x: np.arctan(50 * (x - 0.5)); ddc = lambda x: -2 * 50**3 * (x - 0.5) / (1 + 2500 * (x - 0.5)**2)**2
z = np.linspace(0, 1, 20001)
def mesh_c(N):
    g = np.sqrt(np.abs(ddc(z))); return equidistribute(g + 0.05 * g.mean(), z, N)
print("layer: N, uniform, adaptive")
ec = lambda m: np.max(np.abs(c(z) - np.interp(z, m, c(m))))
for N in (10, 20, 40, 80, 160): print(N, "%.1e %.1e" % (ec(np.linspace(0, 1, N + 1)), ec(mesh_c(N))))

# ---- Coons meshes
def frame(bottom, top, left, right):
    P = np.zeros((4, 4, 2)); P[:, 0], P[:, 3], P[0], P[3] = bottom, top, left, right
    return coons(P)
good = frame([(0, 0), (0.4, 0.25), (0.9, 0.25), (1.4, 0)], [(0.1, 1), (0.5, 1.2), (0.9, 0.8), (1.3, 1.1)],
             [(0, 0), (-0.15, 0.3), (-0.05, 0.7), (0.1, 1)], [(1.4, 0), (1.6, 0.4), (1.5, 0.8), (1.3, 1.1)])
bad = frame([(0, 0), (0.4, 1.4), (0.9, 1.4), (1.4, 0)], [(0.1, 1), (0.5, 1.2), (0.9, 1.2), (1.3, 1.1)],
            [(0, 0), (-0.15, 0.3), (-0.05, 0.7), (0.1, 1)], [(1.4, 0), (1.6, 0.4), (1.5, 0.8), (1.3, 1.1)])
def bern(n, t): return np.array([comb(n, i) * t**i * (1 - t)**(n - i) for i in range(n + 1)]).T
def surface(P, s, t): return np.einsum("ai,bj,ijc->abc", bern(3, s), bern(3, t), P)
print("criterion:", "%.3f %.3f" % (no_fold(good), no_fold(bad)))
def mesh_of(P, n):
    s = np.linspace(0, 1, n + 1); X = surface(P, s, s).reshape(-1, 2)
    k = lambda i, j: i * (n + 1) + j
    tri = [t for i in range(n) for j in range(n) for t in
           ([k(i, j), k(i + 1, j), k(i + 1, j + 1)], [k(i, j), k(i + 1, j + 1), k(i, j + 1)])]
    i, j = np.divmod(np.arange((n + 1)**2), n + 1)
    return X, np.array(tri), (i % n == 0) | (j % n == 0)

# ---- Poisson
U = lambda X: np.sin(2 * X[..., 0]) * np.exp(X[..., 1]); 
F = lambda X: 3 * U(X)
for n in (5, 10, 20, 40):
    X, tri, boundary = mesh_of(good, n)
    sides = X[tri] - X[np.roll(tri, 1, axis=1)]; l = np.linalg.norm(sides, axis=2)
    a, b, d = l.T; ang = max(np.degrees(np.arccos((p**2 + r**2 - s**2) / (2 * p * r))).max() for p, r, s in ((a, b, d), (b, d, a), (a, d, b)))
    e = np.abs(poisson_fem(X, tri, boundary, F, U(X)) - U(X)).max()
    line = "%d N=%d h=%.3f ang=%.0f fem %.1e" % (n, (n - 1)**2, l.max(), ang, e)
    if n <= 20:
        T, _, _ = mesh_of(good, 33)
        for eps in (1, 2, 3, 4, 5): line += " | rbf%g %.1e" % (eps, np.abs(poisson_rbf(X, boundary, F(X), U(X), T, eps) - U(T)).max())
    print(line)

fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.3), layout="constrained")
for a, P in zip(ax, (good, bad)):
    s = np.linspace(0, 1, 13); S = surface(P, np.linspace(0, 1, 101), s)
    a.plot(S[..., 0], S[..., 1], color=colors[0], lw=0.6)
    S = surface(P, s, np.linspace(0, 1, 101)); a.plot(S[..., 0].T, S[..., 1].T, color=colors[0], lw=0.6)
    e, d = np.linspace(0, 1, 101), np.array([0.0, 1.0])
    S = surface(P, e, d); a.plot(S[..., 0], S[..., 1], color="k", lw=1.3)
    S = surface(P, d, e); a.plot(S[..., 0].T, S[..., 1].T, color="k", lw=1.3)
    a.set_aspect("equal"); a.axis("off")
fig.savefig(root / "Figures/meshes.pdf")

fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.1), layout="constrained")
m = mesh_c(20); a.plot(z, c(z), color="0.6", lw=1); a.plot(m, c(m), "o", ms=3, color=colors[0])
a.plot(m, 0 * m - 2, "|", ms=6, color=colors[0]); a.set(xlabel="$x$", xlim=(-0.02, 1.02), ylim=(-2.2, 1.8))
a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
Ns = np.array([10, 20, 40, 80, 160, 320])
b.loglog(Ns, [ec(np.linspace(0, 1, N + 1)) for N in Ns], "--s", ms=3, lw=1.2, color=colors[1], label="uniform")
b.loglog(Ns, [ec(mesh_c(N)) for N in Ns], "-o", ms=3, lw=1.2, color=colors[0], label="adaptive")
b.set(xlabel="$N$", ylabel="error"); b.set_xticks([10, 40, 160], ["10", "40", "160"]); b.minorticks_off(); b.legend(fontsize=8)
fig.savefig(root / "Figures/adaptive.pdf")

# ---- segments needed to draw a Bézier cubic
Pc = np.array([(0, 0), (1, 2), (3, 2), (4, 0)], float)
L = np.linalg.norm(np.diff(Pc, 2, axis=0), axis=1).max()
Bz = lambda t: bern(3, t) @ Pc
for N in (4, 8, 16, 32):
    m = np.linspace(0, 1, N + 1); t = np.linspace(0, 1, 6401); V = Bz(m)
    W = np.c_[np.interp(t, m, V[:, 0]), np.interp(t, m, V[:, 1])]
    print("bezier", N, "%.1e bound %.1e" % (np.linalg.norm(W - Bz(t), axis=1).max(), 6 * L / 8 / N**2))

# ---- learning: approximation and noise
rng = np.random.default_rng(1); target = lambda x: np.exp(-x) * np.sin(6 * x)
N, dp = 60, 0.2; x = np.linspace(-1, 1, N); y0 = target(x); degrees = np.arange(0, 21)
Q, _ = np.linalg.qr(np.polynomial.legendre.legvander(x, 20))
Y = y0 + dp * rng.normal(size=(2000, N))
med = lambda e: np.mean(np.sum(e**2, axis=1)) / N
apr, tot, tre = [], [], []
for k in degrees:
    B = Q[:, :k + 1]; S = Y @ B @ B.T
    apr.append(np.mean((y0 - B @ (B.T @ y0))**2)); tot.append(med(S - y0)); tre.append(med(S - Y))
apr, tot, tre = map(np.array, (apr, tot, tre))
print("difference from the formula", np.abs(tot - apr - dp**2 * (degrees + 1) / N).max(), "best degree", degrees[tot.argmin()], tot.min())
fig, (a, b) = plt.subplots(1, 2, figsize=(4.8, 2.5), layout="constrained")
a.semilogy(degrees, tot, "-o", ms=3, lw=1.2, color=colors[0], label="mean error")
a.semilogy(degrees, apr, "--", lw=1.2, color=colors[1], label="approximation")
a.semilogy(degrees, dp**2 * (degrees + 1) / N, ":", lw=1.4, color=colors[2], label="noise")
a.set(xlabel="degree", ylabel="square error", ylim=(1e-4, 3)); a.set_xticks([0, 5, 10, 15, 20])
a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncols=2, columnspacing=1)

# ---- cosines with random weights: exp(-|x|^2/2) on [-1,1]^d
ns = 2**np.arange(2, 13)
for d, color, style in ((2, colors[0], "-o"), (5, colors[1], "--s"), (20, colors[2], ":^")):
    X = rng.uniform(-1, 1, size=(500, d)); alv = np.exp(-np.sum(X**2, axis=1) / 2); R = []
    for n in ns:
        R.append(np.sqrt(np.mean([np.mean((np.cos(X @ rng.normal(size=(d, n))).mean(axis=1) - alv)**2) for _ in range(20)])))
    print("cosines d", d, " ".join("%.1e" % r for r in R))
    b.loglog(ns, R, style, ms=3, lw=1.2, color=color, label="$d=%d$" % d)
b.loglog(ns, ns**-0.5, color="0.6", lw=1, label="$n^{-1/2}$")
b.set(xlabel="$n$", ylabel="error"); b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncols=2, columnspacing=1)
b.set_xticks([10, 100, 1000], ["10", "100", "1000"]); b.minorticks_off()
fig.savefig(root / "Figures/learning.pdf")

# ---- network with the 400 noisy data points of Chapters 9 and 10
def franke(X):
    x, y = 9 * X.T
    return (0.75 * np.exp(-((x - 2)**2 + (y - 2)**2) / 4) + 0.75 * np.exp(-(x + 1)**2 / 49 - (y + 1) / 10)
            + 0.5 * np.exp(-((x - 7)**2 + (y - 3)**2) / 4) - 0.2 * np.exp(-(x - 4)**2 - (y - 7)**2))

def corput(i, b):
    r, f = 0.0, 1.0
    while i:
        f /= b; r += f * (i % b); i //= b
    return r

def points(N):
    """N points: 2 sqrt(N) equally spaced on the boundary and the others from Halton."""
    m = round(np.sqrt(N) / 2); s = np.arange(m) / m; o = np.zeros(m)
    B = np.r_[np.c_[s, o], np.c_[1 + o, s], np.c_[1 - s, 1 + o], np.c_[o, 1 - s]]
    return np.r_[B, [[corput(i, 2), corput(i, 3)] for i in range(1, N - 4 * m + 1)]]

g = np.linspace(0, 1, 61)
T = np.array([[a, b] for b in g for a in g]); Fr = franke(T)
rms = lambda s: np.sqrt(np.mean((s - Fr)**2))
rng = np.random.default_rng(3)
X = points(400); z = franke(X) + 0.05 * rng.normal(size=400)
for n in (5, 10, 20, 40, 100):
    s = network(X, z, n, 10000); print("network", n, "training %.3f error %.3f" % (np.sqrt(np.mean((s(X) - z)**2)), rms(s(T))))
s = network(X, z, 100, 300000)  # long training: the network begins to learn the noise
print("network 100, 300000 steps: training %.3f error %.3f" % (np.sqrt(np.mean((s(X) - z)**2)), rms(s(T))))
