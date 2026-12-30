import numpy as np


def poisson_fem(X, tri, boundary, f, g):
    """Linear finite elements for -Lap u = f, u = g on the
    boundary. X: nodes; tri: vertices of the triangles."""
    N = len(X)
    K, b = np.zeros((N, N)), np.zeros(N)
    for t in tri:
        M = np.column_stack([np.ones(3), X[t]])
        area = abs(np.linalg.det(M)) / 2
        G = np.linalg.inv(M)[1:]       # basis gradients
        K[np.ix_(t, t)] += area * G.T @ G
        b[t] += area / 3 * f(X[t].mean(axis=0))
    u = np.where(boundary, g, 0.0)
    i = ~boundary
    u[i] = np.linalg.solve(K[np.ix_(i, i)], (b - K @ u)[i])
    return u
