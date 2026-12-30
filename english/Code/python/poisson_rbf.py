import numpy as np


def poisson_rbf(X, boundary, f, g, T, eps):
    """Symmetric collocation with Gaussians: -Lap u = f
    inside, u = g on the boundary. Solution at T."""
    def block(A, B, k):  # (-Lap)^k of Phi
        D = eps * (A[:, None] - B[None])
        z = np.sum(D**2, axis=2)
        p = (1, 4 * eps**2 * (1 - z),
             16 * eps**4 * (z**2 - 4 * z + 2))[k]
        return p * np.exp(-z)
    I, B = X[~boundary], X[boundary]
    A = np.block([[block(I, I, 2), block(I, B, 1)],
                  [block(B, I, 1), block(B, B, 0)]])
    r = np.append(f[~boundary], g[boundary])
    c = np.linalg.solve(A, r)
    return np.hstack([block(T, I, 1), block(T, B, 0)]) @ c
