import numpy as np
from numpy.polynomial import chebyshev as ch

from resolve_referencia import resolve_referencia
from troca_referencia import troca_referencia


def remez(f, n, tol=1e-10, malha=20001, max_iter=50):
    """Melhor aproximação de f em [-1, 1] por polinômios de
    grau <= n."""
    x = np.cos(np.pi * np.arange(malha)[::-1] / (malha - 1))
    k = np.arange(n + 2) * (malha - 1) / (n + 1)
    ref = x[np.round(k).astype(int)]  # extremos de T_{n+1}
    historia = []
    piso = 1e-14 * np.max(np.abs(f(x)))  # arredondamento
    for _ in range(max_iter):
        c, h = resolve_referencia(f, ref, n)
        e = f(x) - ch.chebval(x, c)
        M = np.max(np.abs(e))
        historia.append((abs(h), M))  # |h| <= E_n(f) <= M
        if M - abs(h) <= tol * M + piso:
            break
        ref = troca_referencia(x, e, ref)
    return c, ref, historia
