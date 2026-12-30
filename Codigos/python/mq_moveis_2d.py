import numpy as np


def mq_moveis_2d(X, y, h, k, T):
    """Mínimos quadrados móveis de grau k e raio h, para os
    dados (X, y) no plano, avaliados nos pontos T."""
    exp = [(i, j) for i in range(k + 1)
           for j in range(k + 1 - i)]  # (0, 0) primeiro
    s = np.empty(len(T))
    for l, x in enumerate(T):
        U = (X - x) / h
        r = np.hypot(U[:, 0], U[:, 1])
        perto = r < 1
        U, r = U[perto], r[perto]
        w = (1 - r)**2 * np.sqrt(4 * r + 1)
        A = [w * U[:, 0]**i * U[:, 1]**j for i, j in exp]
        c = np.linalg.lstsq(np.transpose(A), w * y[perto],
                            rcond=None)[0]
        s[l] = c[0]                       # valor em U = 0
    return s
