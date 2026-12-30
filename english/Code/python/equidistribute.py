import numpy as np


def equidistribute(g, x, N):
    """Mesh of N intervals on which the integral of g > 0
    is divided into equal parts. g: values at x."""
    S = np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(x))
    S = np.concatenate([[0.0], S])
    return np.interp(np.linspace(0, S[-1], N + 1), S, x)
