import numpy as np
from numpy.polynomial import chebyshev as ch


def fk_approximation(f, n, x, m=8192):
    """Approximation of f in Pi_n, at the points x of
    [-1, 1], by the Fejér-Korovkin kernel in
    t = arccos x."""
    a = np.sin(np.pi * np.arange(1, n + 2) / (n + 2))
    rho = np.convolve(a, a[::-1])[n:] / np.dot(a, a)
    t = 2 * np.pi * np.arange(m) / m
    c = 2 * np.fft.rfft(f(np.cos(t))).real[:n + 1] / m
    c[0] /= 2                       # mean of f(cos t)
    return ch.chebval(x, rho * c)
