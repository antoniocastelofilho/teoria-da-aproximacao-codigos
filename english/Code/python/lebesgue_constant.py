import numpy as np

from barycentric import barycentric


def lebesgue_constant(xn, t):
    """Maximum, over the points t, of the sum of |l_j|."""
    I = np.eye(len(xn))
    L = [barycentric(xn, e, t) for e in I]
    return np.max(np.sum(np.abs(L), axis=0))
