import numpy as np
from numpy.polynomial import chebyshev as ch

from exchange_reference import exchange_reference


def rational_remez(f, m, n, tol=1e-9, grid=20001):
    """Best approximation p/q of f on [-1, 1], degrees m
    and n, if the error has an alternation of m + n + 2."""
    x = np.cos(np.pi * np.arange(grid)[::-1] / (grid - 1))
    k = np.arange(m + n + 2) * (grid - 1) / (m + n + 1)
    ref = x[np.round(k).astype(int)]
    s = (-1.0) ** np.arange(m + n + 2)
    for _ in range(50):
        P, Q = ch.chebvander(ref, m), ch.chebvander(ref, n)
        Z = np.linalg.qr(P, mode="complete")[0][:, m + 1:]
        A = Z.T @ (f(ref)[:, None] * Q)   # Z^T P = 0
        B = Z.T @ (s[:, None] * Q)
        h, V = np.linalg.eig(np.linalg.solve(B, A))
        signs = np.sign((Q @ V).real).sum(axis=0)
        j = np.argmax(np.abs(signs))      # q without zeros
        h, q = h[j].real, V[:, j].real
        p = np.linalg.lstsq(P, (f(ref) - s * h) * (Q @ q),
                            rcond=None)[0]
        e = f(x) - ch.chebval(x, p) / ch.chebval(x, q)
        M = np.max(np.abs(e))
        if M - abs(h) <= tol * M:
            break
        ref = exchange_reference(x, e, ref)
    return p, q, abs(h), M            # |h| <= E <= M
