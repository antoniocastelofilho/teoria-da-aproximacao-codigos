import numpy as np


def pade(c, m, n):
    """Aproximante de Padé [m/n] da série de coeficientes
    c[0], ..., c[m+n]. Devolve p e q, com q(0) = 1, em
    ordem crescente de potências."""
    c = np.asarray(c, dtype=float)
    a = lambda k: c[k] if k >= 0 else 0.0
    b = np.ones(1)
    if n > 0:
        A = [[a(m + i - j) for j in range(1, n + 1)]
             for i in range(1, n + 1)]
        d = -c[m + 1:m + n + 1]
        b = np.append(1.0, np.linalg.solve(A, d))
    p = np.convolve(b, c[:m + 1])[:m + 1]
    return p, b
