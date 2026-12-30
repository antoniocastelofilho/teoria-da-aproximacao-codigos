import numpy as np


def equidistribui(g, x, N):
    """Malha de N intervalos em que a integral de g > 0
    se divide em partes iguais. g: valores em x."""
    S = np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(x))
    S = np.concatenate([[0.0], S])
    return np.interp(np.linspace(0, S[-1], N + 1), S, x)
