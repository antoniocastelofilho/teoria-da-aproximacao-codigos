import numpy as np


def mq_restrito(A, y, B, d):
    """Minimiza |Ac - y| sujeito a Bc = d, com as linhas
    de B independentes, por redução ao núcleo de B."""
    r = B.shape[0]
    Q, R = np.linalg.qr(B.T, mode="complete")
    Y, Z = Q[:, :r], Q[:, r:]   # Z: base do núcleo
    c0 = Y @ np.linalg.solve(R[:r].T, d)
    q = y - A @ c0
    v = np.linalg.lstsq(A @ Z, q, rcond=None)[0]
    return c0 + Z @ v
