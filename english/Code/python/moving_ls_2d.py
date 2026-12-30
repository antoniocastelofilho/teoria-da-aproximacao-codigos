import numpy as np


def moving_ls_2d(X, y, h, k, T):
    """Moving least squares of degree k and radius h, for
    the data (X, y) in the plane, evaluated at T."""
    exp = [(i, j) for i in range(k + 1)
           for j in range(k + 1 - i)]  # (0, 0) first
    s = np.empty(len(T))
    for l, x in enumerate(T):
        U = (X - x) / h
        r = np.hypot(U[:, 0], U[:, 1])
        near = r < 1
        U, r = U[near], r[near]
        w = (1 - r)**2 * np.sqrt(4 * r + 1)
        A = [w * U[:, 0]**i * U[:, 1]**j for i, j in exp]
        c = np.linalg.lstsq(np.transpose(A), w * y[near],
                            rcond=None)[0]
        s[l] = c[0]                       # value at U = 0
    return s
