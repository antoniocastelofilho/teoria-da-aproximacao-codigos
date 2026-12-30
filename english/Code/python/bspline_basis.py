import numpy as np


def bspline_basis(t, k, x):
    """Matrix with N_{i,k}(x_j) in row j and column i,
    for x between t[k] and t[-k-1]."""
    end = t[-k-1]        # at end, limit from the left
    x = np.asarray(x, dtype=float)[:, None]
    N = (t[:-1] <= x) & (x < t[1:])
    N = N | ((x == end) & (t[:-1] < end) & (end == t[1:]))
    N = N.astype(float)
    for l in range(1, k + 1):
        d = t[l:] - t[:-l]
        d = np.where(d > 0, d, np.inf)        # 0/0 = 0
        N = ((x - t[:-l-1]) / d[:-1] * N[:, :-1]
             + (t[l+1:] - x) / d[1:] * N[:, 1:])
    return N
