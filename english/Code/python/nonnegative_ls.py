import numpy as np


def nonnegative_ls(A, y, free=(), tol=1e-10):
    """Minimize |Ac - y| subject to c_j >= 0 for every j
    that is not in free."""
    m = A.shape[1]
    L = np.isin(np.arange(m), free)
    P = L.copy()          # coefficients not fixed at 0
    c = np.zeros(m)
    while True:
        while True:
            z = np.zeros(m)
            w = np.linalg.lstsq(A[:, P], y, rcond=None)[0]
            z[P] = w
            bad = P & ~L & (z <= 0)
            if not bad.any():
                break
            r = c[bad] / (c[bad] - z[bad])
            t = r.min()
            c = c + t * (z - c)
            P = L | (P & (c > tol))
        c = z
        lam = A.T @ (A @ c - y)       # multipliers
        lam[P] = 0
        if lam.min() >= -tol:
            return c
        P[np.argmin(lam)] = True
