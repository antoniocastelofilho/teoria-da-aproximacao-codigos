import numpy as np
from de_boor import de_boor


def nurbs(t, k, P, w, u):
    """Pontos C(u) da curva NURBS de grau k, com nós t,
    pontos de controle P e pesos w."""
    P, w = np.asarray(P, dtype=float), np.asarray(w)
    H = np.column_stack([w[:, None] * P, w])   # homogêneas
    C = np.array([de_boor(t, k, H, x) for x in u])
    return C[:, :-1] / C[:, -1:]
