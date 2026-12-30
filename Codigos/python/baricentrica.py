import numpy as np


def baricentrica(xn, yn, t):
    """Valor, nos pontos t, do polinômio que interpola os
    dados (xn, yn), pela fórmula baricêntrica."""
    D = xn[:, None] - xn
    np.fill_diagonal(D, 1.0)
    C = 4 / (xn.max() - xn.min())     # evita underflow
    lam = 1 / np.prod(C * D, axis=1)
    d = t[:, None] - xn
    i, j = np.nonzero(d == 0)         # pontos que são nós
    d[i, j] = 1.0
    q = lam / d
    p = (q @ yn) / q.sum(axis=1)
    p[i] = yn[j]
    return p
