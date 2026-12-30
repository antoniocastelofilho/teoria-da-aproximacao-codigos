import numpy as np

from bernstein import bernstein


def erro_bernstein(f, n, pontos=2001):
    """Maior erro |B_n f - f| em uma malha
    uniforme de [0, 1]."""
    x = np.linspace(0, 1, pontos)
    return np.max(np.abs(bernstein(f, n, x) - f(x)))
