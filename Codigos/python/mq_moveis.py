import numpy as np


def mq_moveis(xd, y, h, k, t):
    """Mínimos quadrados móveis de grau k e raio h, para os
    dados (xd, y), avaliados nos pontos t."""
    s = np.empty(len(t))
    for i, x in enumerate(t):
        u = (xd - x) / h
        perto = np.abs(u) < 1
        u, v = u[perto], y[perto]
        r = (1 - np.abs(u))**2 * np.sqrt(4 * np.abs(u) + 1)
        A = np.vander(u, k + 1, increasing=True)
        A = r[:, None] * A
        c = np.linalg.lstsq(A, r * v, rcond=None)[0]
        s[i] = c[0]                   # valor em u = 0
    return s
