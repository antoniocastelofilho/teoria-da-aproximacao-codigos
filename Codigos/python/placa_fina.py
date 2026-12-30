import numpy as np


def placa_fina(X, y, T, lam=0.0):
    """Spline de placa fina no plano, com dados (X, y),
    avaliada em T. lam > 0 suaviza os dados."""
    def phi(A, B):
        r2 = np.sum((A[:, None] - B[None])**2, axis=2)
        return r2 * np.log(np.where(r2 > 0, r2, 1)) / 2
    N = len(X)
    P = np.column_stack([np.ones(N), X])
    A = np.block([[phi(X, X) + lam * np.eye(N), P],
                  [P.T, np.zeros((3, 3))]])
    c = np.linalg.solve(A, np.append(y, np.zeros(3)))
    return phi(T, X) @ c[:N] + c[N] + T @ c[N+1:]
