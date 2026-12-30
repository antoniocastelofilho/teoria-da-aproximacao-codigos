import numpy as np


def moving_ls(xd, y, h, k, t):
    """Moving least squares of degree k and radius h, for
    the data (xd, y), evaluated at the points t."""
    s = np.empty(len(t))
    for i, x in enumerate(t):
        u = (xd - x) / h
        near = np.abs(u) < 1
        u, v = u[near], y[near]
        r = (1 - np.abs(u))**2 * np.sqrt(4 * np.abs(u) + 1)
        A = np.vander(u, k + 1, increasing=True)
        A = r[:, None] * A
        c = np.linalg.lstsq(A, r * v, rcond=None)[0]
        s[i] = c[0]                   # value at u = 0
    return s
