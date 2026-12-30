import numpy as np
from numpy.polynomial import chebyshev as ch

from solve_reference import solve_reference
from exchange_reference import exchange_reference


def remez(f, n, tol=1e-10, grid=20001, max_iter=50):
    """Best approximation of f on [-1, 1] by polynomials
    of degree <= n."""
    x = np.cos(np.pi * np.arange(grid)[::-1] / (grid - 1))
    k = np.arange(n + 2) * (grid - 1) / (n + 1)
    ref = x[np.round(k).astype(int)]  # extrema of T_{n+1}
    history = []
    floor = 1e-14 * np.max(np.abs(f(x)))  # rounding
    for _ in range(max_iter):
        c, h = solve_reference(f, ref, n)
        e = f(x) - ch.chebval(x, c)
        M = np.max(np.abs(e))
        history.append((abs(h), M))  # |h| <= E_n(f) <= M
        if M - abs(h) <= tol * M + floor:
            break
        ref = exchange_reference(x, e, ref)
    return c, ref, history
