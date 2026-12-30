import numpy as np


def elevate_degree(P):
    """Control points of the curve in one degree higher."""
    n = len(P) - 1
    s = np.arange(1, n + 1)[:, None] / (n + 1)
    Q = s * P[:-1] + (1 - s) * P[1:]
    return np.vstack([P[0], Q, P[-1]])
