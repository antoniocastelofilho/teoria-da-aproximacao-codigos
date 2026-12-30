import numpy as np

from casteljau import casteljau


def desenha_bezier(P, tol):
    """Vértices de uma poligonal que dista no máximo tol
    da curva de Bézier de pontos de controle P."""
    n = len(P) - 1
    M = 0.0
    if n > 1:
        D = np.diff(P, 2, axis=0)
        M = np.max(np.linalg.norm(D, axis=1))
    if n * M / 4 <= tol:
        return np.array(P, dtype=float)
    _, A, B = casteljau(P, 0.5)
    A = desenha_bezier(A, tol)
    return np.vstack([A, desenha_bezier(B, tol)[1:]])
