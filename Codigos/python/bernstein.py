import numpy as np


def bernstein(f, n, x):
    """Calcula B_n f nos pontos x de [0, 1] pela
    recorrência da base."""
    x = np.asarray(x, dtype=float)
    c = f(np.arange(n + 1) / n)     # valores f(k/n)
    c = np.repeat(c[:, None], x.size, axis=1)
    for _ in range(n):              # combinações convexas
        c = (1 - x) * c[:-1] + x * c[1:]
    return c[0]
