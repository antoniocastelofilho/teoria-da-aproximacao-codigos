import numpy as np


def rbf(phi, X, y, T, lam=0.0):
    """Fit the data (X, y) by translates of phi(r) and give
    the values at T and the condition of the matrix.
    lam = 0: interpolates; lam > 0: smooths."""
    def dist(A, B):
        return np.linalg.norm(A[:, None] - B[None], axis=2)
    A = phi(dist(X, X)) + lam * np.eye(len(X))
    c = np.linalg.solve(A, y)
    return phi(dist(T, X)) @ c, np.linalg.cond(A)
