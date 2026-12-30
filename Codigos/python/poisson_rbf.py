import numpy as np


def poisson_rbf(X, bordo, f, g, T, eps):
    """Colocação simétrica com gaussianas: -Lap u = f no
    interior, u = g no bordo. Dá a solução em T."""
    def bloco(A, B, k):  # (-Lap)^k de Phi
        D = eps * (A[:, None] - B[None])
        z = np.sum(D**2, axis=2)
        p = (1, 4 * eps**2 * (1 - z),
             16 * eps**4 * (z**2 - 4 * z + 2))[k]
        return p * np.exp(-z)
    I, B = X[~bordo], X[bordo]
    A = np.block([[bloco(I, I, 2), bloco(I, B, 1)],
                  [bloco(B, I, 1), bloco(B, B, 0)]])
    c = np.linalg.solve(A, np.append(f[~bordo], g[bordo]))
    return np.hstack([bloco(T, I, 1), bloco(T, B, 0)]) @ c
