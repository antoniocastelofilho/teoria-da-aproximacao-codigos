import numpy as np

from bernstein import bernstein


def bernstein_error(f, n, points=2001):
    """Largest error |B_n f - f| on a uniform grid
    of [0, 1]."""
    x = np.linspace(0, 1, points)
    return np.max(np.abs(bernstein(f, n, x) - f(x)))
