import numpy as np


def clenshaw(a, x):
    """Valor de a_0/2 + a_1 T_1(x) + ... + a_n T_n(x)."""
    b1 = b2 = np.zeros_like(x, dtype=float)
    for c in a[:0:-1]:                  # a_n, ..., a_1
        b1, b2 = c + 2 * x * b1 - b2, b1
    return a[0] / 2 + x * b1 - b2
