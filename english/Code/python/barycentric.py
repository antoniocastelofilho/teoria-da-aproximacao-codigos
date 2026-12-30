import numpy as np


def barycentric(xn, yn, t):
    """Value, at the points t, of the polynomial that
    interpolates (xn, yn), by the barycentric formula."""
    D = xn[:, None] - xn
    np.fill_diagonal(D, 1.0)
    C = 4 / (xn.max() - xn.min())     # avoids underflow
    lam = 1 / np.prod(C * D, axis=1)
    d = t[:, None] - xn
    i, j = np.nonzero(d == 0)         # points at nodes
    d[i, j] = 1.0
    q = lam / d
    p = (q @ yn) / q.sum(axis=1)
    p[i] = yn[j]
    return p
