import numpy as np
from scipy.spatial import Delaunay


def linear_triangles(X, y, T):
    """Linear interpolation on the Delaunay triangulation
    of the points X (N x 2), evaluated at T; nan outside."""
    D = Delaunay(X)
    j = D.find_simplex(T)
    M = D.transform[j]
    tau = np.einsum("ijk,ik->ij", M[:, :2], T - M[:, 2])
    tau = np.column_stack([tau, 1 - tau.sum(axis=1)])
    s = np.sum(tau * y[D.simplices[j]], axis=1)
    return np.where(j >= 0, s, np.nan)
