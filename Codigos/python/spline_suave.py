import numpy as np


def spline_suave(x, y, lam):
    """Valores, nos pontos x, da spline cúbica natural s
    que minimiza a soma dos (s(x_i) - y_i)^2 mais lam
    vezes a integral de (s'')^2."""
    h, m = np.diff(x), len(x) - 1
    D = np.diff(np.eye(m + 1), axis=0) / h[:, None]
    # Q^T y dá os saltos da inclinação nos nós interiores.
    Q = np.diff(D, axis=0).T
    R = np.diag((h[:-1] + h[1:]) / 3)
    R += np.diag(h[1:-1] / 6, 1)
    R += np.diag(h[1:-1] / 6, -1)
    M = np.linalg.solve(R + lam * Q.T @ Q, Q.T @ y)
    return y - lam * Q @ M
