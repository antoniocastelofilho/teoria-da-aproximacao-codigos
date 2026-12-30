import numpy as np


def divided_differences(x, y):
    """Coefficients f[x_0], ..., f[x_0, ..., x_n] of the
    Newton form."""
    c = np.array(y, dtype=float)
    for k in range(1, len(x)):
        c[k:] = (c[k:] - c[k-1:-1]) / (x[k:] - x[:-k])
    return c
