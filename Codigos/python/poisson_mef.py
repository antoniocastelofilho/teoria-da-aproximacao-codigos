import numpy as np


def poisson_mef(X, tri, bordo, f, g):
    """Elementos finitos lineares para -Lap u = f, u = g
    no bordo. X: nós; tri: vértices dos triângulos."""
    N = len(X)
    K, b = np.zeros((N, N)), np.zeros(N)
    for t in tri:
        M = np.column_stack([np.ones(3), X[t]])
        area = abs(np.linalg.det(M)) / 2
        G = np.linalg.inv(M)[1:]       # gradientes da base
        K[np.ix_(t, t)] += area * G.T @ G
        b[t] += area / 3 * f(X[t].mean(axis=0))
    u = np.where(bordo, g, 0.0)
    i = ~bordo
    u[i] = np.linalg.solve(K[np.ix_(i, i)], (b - K @ u)[i])
    return u
