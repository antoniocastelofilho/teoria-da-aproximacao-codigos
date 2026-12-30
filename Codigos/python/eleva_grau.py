import numpy as np


def eleva_grau(P):
    """Pontos de controle da curva em um grau a mais."""
    n = len(P) - 1
    s = np.arange(1, n + 1)[:, None] / (n + 1)
    Q = s * P[:-1] + (1 - s) * P[1:]
    return np.vstack([P[0], Q, P[-1]])
