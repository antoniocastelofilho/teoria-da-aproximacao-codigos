import numpy as np

from baricentrica import baricentrica


def constante_lebesgue(xn, t):
    """Máximo, nos pontos t, da soma dos |l_j|."""
    I = np.eye(len(xn))
    L = [baricentrica(xn, e, t) for e in I]
    return np.max(np.sum(np.abs(L), axis=0))
