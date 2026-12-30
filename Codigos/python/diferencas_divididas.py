import numpy as np


def diferencas_divididas(x, y):
    """Coeficientes f[x_0], ..., f[x_0, ..., x_n] da
    forma de Newton."""
    c = np.array(y, dtype=float)
    for k in range(1, len(x)):
        c[k:] = (c[k:] - c[k-1:-1]) / (x[k:] - x[:-k])
    return c
