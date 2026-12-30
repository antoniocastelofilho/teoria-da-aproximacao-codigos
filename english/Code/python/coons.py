import numpy as np


def coons(P):
    """Fill in, by the Coons formula, the interior control
    points P[i, j], from those on the boundary."""
    m, n = P.shape[0] - 1, P.shape[1] - 1
    s = (np.arange(m + 1) / m)[:, None, None]
    t = (np.arange(n + 1) / n)[None, :, None]
    A = (1 - s) * P[:1] + s * P[-1:]
    B = (1 - t) * P[:, :1] + t * P[:, -1:]
    C = (1 - t) * A[:, :1] + t * A[:, -1:]
    return A + B - C


def no_fold(P):
    """Smallest det(difference in i, difference in j)."""
    U = np.diff(P, axis=0).reshape(-1, 2)
    V = np.diff(P, axis=1).reshape(-1, 2)
    return np.min(np.outer(U[:, 0], V[:, 1])
                  - np.outer(U[:, 1], V[:, 0]))
