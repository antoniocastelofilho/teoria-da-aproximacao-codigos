import numpy as np


def galerkin(B, dB, w, q, f):
    """Coeficientes da solução de -u'' + q u = f.
    B, dB: valores e derivadas da base (nas colunas) nos
    pontos de uma quadratura de pesos w; q, f: valores."""
    K = dB.T @ (w[:, None] * dB)
    K += B.T @ ((w * q)[:, None] * B)
    return np.linalg.solve(K, B.T @ (w * f))
