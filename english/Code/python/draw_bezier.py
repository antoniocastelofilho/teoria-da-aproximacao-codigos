import numpy as np

from casteljau import casteljau


def draw_bezier(P, tol):
    """Vertices of a polygonal line at a distance of at most
    tol from the Bézier curve with control points P."""
    n = len(P) - 1
    M = 0.0
    if n > 1:
        D = np.diff(P, 2, axis=0)
        M = np.max(np.linalg.norm(D, axis=1))
    if n * M / 4 <= tol:
        return np.array(P, dtype=float)
    _, A, B = casteljau(P, 0.5)
    A = draw_bezier(A, tol)
    return np.vstack([A, draw_bezier(B, tol)[1:]])
