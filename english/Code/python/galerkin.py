import numpy as np


def galerkin(B, dB, w, q, f):
    """Coefficients of the solution of -u'' + q u = f.
    B, dB: values and derivatives of the basis (in the
    columns) at the points of a quadrature with weights w;
    q, f: values at these points."""
    K = dB.T @ (w[:, None] * dB)
    K += B.T @ ((w * q)[:, None] * B)
    return np.linalg.solve(K, B.T @ (w * f))
