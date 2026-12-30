import numpy as np


def mq_positivos(A, y, livres=(), tol=1e-10):
    """Minimiza |Ac - y| sujeito a c_j >= 0 para todo j
    que não está em livres."""
    m = A.shape[1]
    L = np.isin(np.arange(m), livres)
    P = L.copy()          # coeficientes não fixados em 0
    c = np.zeros(m)
    while True:
        while True:
            z = np.zeros(m)
            w = np.linalg.lstsq(A[:, P], y, rcond=None)[0]
            z[P] = w
            ruins = P & ~L & (z <= 0)
            if not ruins.any():
                break
            r = c[ruins] / (c[ruins] - z[ruins])
            t = r.min()
            c = c + t * (z - c)
            P = L | (P & (c > tol))
        c = z
        lam = A.T @ (A @ c - y)       # multiplicadores
        lam[P] = 0
        if lam.min() >= -tol:
            return c
        P[np.argmin(lam)] = True
