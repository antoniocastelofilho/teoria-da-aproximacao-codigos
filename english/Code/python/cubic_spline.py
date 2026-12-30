import numpy as np


def cubic_spline(x, y, xx, ends=None):
    """Cubic spline that interpolates (x, y), evaluated at
    xx. ends = (f'(a), f'(b)): complete; None: natural."""
    n = len(x) - 1
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    A, r = 2 * np.eye(n + 1), np.zeros(n + 1)
    for i in range(1, n):
        A[i, i-1] = h[i-1] / (h[i-1] + h[i])
        A[i, i+1] = h[i] / (h[i-1] + h[i])
        r[i] = 6 * (d[i] - d[i-1]) / (h[i-1] + h[i])
    if ends is not None:
        A[0, 1] = A[n, n-1] = 1
        r[0] = 6 * (d[0] - ends[0]) / h[0]
        r[n] = 6 * (ends[1] - d[-1]) / h[-1]
    M = np.linalg.solve(A, r)         # M_i = s''(x_i)
    i = np.clip(np.searchsorted(x, xx) - 1, 0, n - 1)
    p, q = xx - x[i], x[i+1] - xx
    s = (q * y[i] + p * y[i+1]) / h[i]
    c = (h[i] + q) * M[i] + (h[i] + p) * M[i+1]
    return s - p * q * c / (6 * h[i])
