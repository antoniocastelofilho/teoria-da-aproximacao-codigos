import numpy as np


def base_bspline(t, k, x):
    """Matriz com N_{i,k}(x_j) na linha j e na coluna i,
    para x entre t[k] e t[-k-1]."""
    fim = t[-k-1]        # em fim, limite à esquerda
    x = np.asarray(x, dtype=float)[:, None]
    N = (t[:-1] <= x) & (x < t[1:])
    N = N | ((x == fim) & (t[:-1] < fim) & (fim == t[1:]))
    N = N.astype(float)
    for l in range(1, k + 1):
        d = t[l:] - t[:-l]
        d = np.where(d > 0, d, np.inf)        # 0/0 = 0
        N = ((x - t[:-l-1]) / d[:-1] * N[:, :-1]
             + (t[l+1:] - x) / d[1:] * N[:, 1:])
    return N
