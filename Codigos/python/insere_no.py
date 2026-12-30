import numpy as np


def insere_no(t, k, P, x):
    """Insere o nó x, com t[k] <= x < t[-k-1]. P pode conter
    coordenadas homogêneas. Devolve os nós e os pontos."""
    P = np.asarray(P, dtype=float)
    j = np.searchsorted(t, x, side="right") - 1
    Q = np.insert(P, j, 0, axis=0)
    for i in range(j - k + 1, j + 1):
        a = (x - t[i]) / (t[i+k] - t[i])
        Q[i] = (1 - a) * P[i-1] + a * P[i]
    return np.insert(t, j + 1, x), Q
