import numpy as np


def bernstein(f, n, x):
    """Evaluate B_n f at the points x of [0, 1] by the
    basis recurrence."""
    x = np.asarray(x, dtype=float)
    c = f(np.arange(n + 1) / n)     # values f(k/n)
    c = np.repeat(c[:, None], x.size, axis=1)
    for _ in range(n):              # convex combinations
        c = (1 - x) * c[:-1] + x * c[1:]
    return c[0]
