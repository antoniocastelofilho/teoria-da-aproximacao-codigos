import numpy as np


def rbf(phi, X, y, T, lam=0.0):
    """Ajusta os dados (X, y) por translações de phi(r) e
    dá os valores em T e a condição da matriz.
    lam = 0: interpola; lam > 0: suaviza."""
    def dist(A, B):
        return np.linalg.norm(A[:, None] - B[None], axis=2)
    A = phi(dist(X, X)) + lam * np.eye(len(X))
    c = np.linalg.solve(A, y)
    return phi(dist(T, X)) @ c, np.linalg.cond(A)
