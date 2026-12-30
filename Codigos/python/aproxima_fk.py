import numpy as np
from numpy.polynomial import chebyshev as ch


def aproxima_fk(f, n, x, m=8192):
    """Aproximação de f em Pi_n, nos pontos x de [-1, 1],
    pelo núcleo de Fejér-Korovkin em t = arccos x."""
    a = np.sin(np.pi * np.arange(1, n + 2) / (n + 2))
    rho = np.convolve(a, a[::-1])[n:] / np.dot(a, a)
    t = 2 * np.pi * np.arange(m) / m
    c = 2 * np.fft.rfft(f(np.cos(t))).real[:n + 1] / m
    c[0] /= 2                       # média de f(cos t)
    return ch.chebval(x, rho * c)
