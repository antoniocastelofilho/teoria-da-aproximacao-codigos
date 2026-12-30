"""Chapter 5: least squares and series (Tables 5.2 to 5.4)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from math import comb
from constrained_ls import constrained_ls
from moving_ls import moving_ls
from nonnegative_ls import nonnegative_ls
from cross_validation import cross_validation
from fft import fft
from chebyshev_coefficients import chebyshev_coefficients
from clenshaw import clenshaw


def basis(n, x):
    """Bernstein basis of degree n at the points x."""
    return np.array([comb(n, k) * x**k * (1 - x)**(n - k) for k in range(n + 1)]).T


def show(name, e):
    print("%-27s %.3f   %.3f" % (name, np.sqrt(np.mean(e**2)), np.max(np.abs(e))))


f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
g = lambda x: 1 - np.exp(-5 * x)
rng = np.random.default_rng(5)          # the same noise as in the book
xd = np.linspace(0, 1, 61)
y = f(xd) + 0.1 * rng.normal(size=61)
y2 = g(xd) + 0.1 * rng.normal(size=61)
t, ends = np.linspace(0, 1, 1001), np.array([0.0, 1.0])

print("fit                        rms     maximum error")
c = constrained_ls(basis(7, xd), y, basis(7, ends), f(ends))
show("degree 7, fixed at the ends", basis(7, t) @ c - f(t))
show("moving, degree 1", moving_ls(xd, y, 0.1, 1, t) - f(t))
S = np.tril(np.ones((10, 10)))          # c = S d, with d_k >= 0 for k >= 1
d = nonnegative_ls(basis(9, xd) @ S, y2, free=[0])
show("degree 9, monotone", basis(9, t) @ (S @ d) - g(t))

print("   h   cross-validation")
for h in (0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3):
    print("%.2f   %.4f" % (h, cross_validation(lambda v: moving_ls(xd, v, h, 1, xd), y)))

# Chebyshev: partial sum of the series and interpolation, for 1/(1 + 25 x^2)
r = lambda x: 1 / (1 + 25 * x**2)
X = np.cos(np.pi * np.arange(20001) / 20000)
A = chebyshev_coefficients(r, 2**16)            # almost the coefficients of the series
print(" n   series     interpolation")
for n in (8, 16, 32, 64):
    e1 = np.max(np.abs(clenshaw(A[:n + 1], X) - r(X)))
    e2 = np.max(np.abs(clenshaw(chebyshev_coefficients(r, n), X) - r(X)))
    print("%2d   %.2e   %.2e" % (n, e1, e2))

# FFT: a noisy signal, of which only the strong frequencies are kept
N, sigma = 128, 0.8
th = 2 * np.pi * np.arange(N) / N
signal = 2 * np.cos(3 * th) - np.sin(7 * th) + 0.6 * np.cos(12 * th)
data = signal + sigma * np.random.default_rng(3).normal(size=N)
c = fft(data) / N
print("fft agrees with NumPy's:", np.allclose(c, np.fft.fft(data) / N))
keep = np.abs(c) > 3 * sigma / np.sqrt(N)
s = fft(np.where(keep, c, 0).conj()).conj().real    # inverse transform
rms = lambda v: np.sqrt(np.mean((v - signal)**2))
print("frequencies kept:", np.flatnonzero(keep[:N // 2]))
print("error before %.3f, after %.3f" % (rms(data), rms(s)))
