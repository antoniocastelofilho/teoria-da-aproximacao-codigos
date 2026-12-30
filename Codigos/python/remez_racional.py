import numpy as np
from numpy.polynomial import chebyshev as ch

from troca_referencia import troca_referencia


def remez_racional(f, m, n, tol=1e-9, malha=20001):
    """Melhor aproximação p/q de f em [-1, 1], com graus
    m e n, se o erro tem uma alternância de m + n + 2."""
    x = np.cos(np.pi * np.arange(malha)[::-1] / (malha - 1))
    k = np.arange(m + n + 2) * (malha - 1) / (m + n + 1)
    ref = x[np.round(k).astype(int)]
    s = (-1.0) ** np.arange(m + n + 2)
    for _ in range(50):
        P, Q = ch.chebvander(ref, m), ch.chebvander(ref, n)
        Z = np.linalg.qr(P, mode="complete")[0][:, m + 1:]
        A = Z.T @ (f(ref)[:, None] * Q)   # Z^T P = 0
        B = Z.T @ (s[:, None] * Q)
        h, V = np.linalg.eig(np.linalg.solve(B, A))
        sinais = np.sign((Q @ V).real).sum(axis=0)
        j = np.argmax(np.abs(sinais))     # q sem zeros
        h, q = h[j].real, V[:, j].real
        p = np.linalg.lstsq(P, (f(ref) - s * h) * (Q @ q),
                            rcond=None)[0]
        e = f(x) - ch.chebval(x, p) / ch.chebval(x, q)
        M = np.max(np.abs(e))
        if M - abs(h) <= tol * M:
            break
        ref = troca_referencia(x, e, ref)
    return p, q, abs(h), M            # |h| <= E <= M
