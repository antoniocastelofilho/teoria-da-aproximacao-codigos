import numpy as np


def de_boor(t, k, P, u):
    """Point C(u) of the B-spline curve of degree k with
    knots t and control points P, t[k] <= u <= t[-k-1]."""
    n = len(P) - 1
    j = np.searchsorted(t, u, side="right") - 1
    j = min(j, np.searchsorted(t, t[n+1]) - 1)
    d = np.array(P[j-k:j+1], dtype=float)
    for l in range(1, k + 1):
        for i in range(k, l - 1, -1):
            a, b = t[j-k+i], t[j+1+i-l]
            c = (u - a) / (b - a)
            d[i] = (1 - c) * d[i-1] + c * d[i]
    return d[k]
