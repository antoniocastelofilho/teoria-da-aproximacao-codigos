import numpy as np


def constrained_ls(A, y, B, d):
    """Minimize |Ac - y| subject to Bc = d, with the rows
    of B independent, by reduction to the kernel of B."""
    r = B.shape[0]
    Q, R = np.linalg.qr(B.T, mode="complete")
    Y, Z = Q[:, :r], Q[:, r:]   # Z: basis of the kernel
    c0 = Y @ np.linalg.solve(R[:r].T, d)
    q = y - A @ c0
    v = np.linalg.lstsq(A @ Z, q, rcond=None)[0]
    return c0 + Z @ v
