import numpy as np


def smoothing_spline(x, y, lam):
    """Values, at the points x, of the natural cubic
    spline s that minimizes the sum of (s(x_i) - y_i)^2
    plus lam times the integral of (s'')^2."""
    h, m = np.diff(x), len(x) - 1
    D = np.diff(np.eye(m + 1), axis=0) / h[:, None]
    # Q^T y gives the slope jumps at the interior nodes.
    Q = np.diff(D, axis=0).T
    R = np.diag((h[:-1] + h[1:]) / 3)
    R += np.diag(h[1:-1] / 6, 1)
    R += np.diag(h[1:-1] / 6, -1)
    M = np.linalg.solve(R + lam * Q.T @ Q, Q.T @ y)
    return y - lam * Q @ M
