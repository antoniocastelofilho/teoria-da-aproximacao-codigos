import numpy as np


def circulo_nurbs():
    """Nós, pontos e pesos do círculo unitário (grau 2)."""
    P = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0],
                  [-1, -1], [0, -1], [1, -1], [1, 0]])
    w = np.where(np.arange(9) % 2, np.sqrt(0.5), 1.0)
    t = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]) / 4
    return t, P, w
