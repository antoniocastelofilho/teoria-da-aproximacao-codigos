import numpy as np
from de_boor import de_boor


def nurbs(t, k, P, w, u):
    """Points C(u) of the NURBS curve of degree k, with
    knots t, control points P, and weights w."""
    P, w = np.asarray(P, dtype=float), np.asarray(w)
    H = np.column_stack([w[:, None] * P, w])  # homogeneous
    C = np.array([de_boor(t, k, H, x) for x in u])
    return C[:, :-1] / C[:, -1:]
