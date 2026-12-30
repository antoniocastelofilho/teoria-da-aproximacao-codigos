import numpy as np


def casteljau(P, t):
    """Point C(t) of the Bézier curve with control points
    P (one per row), and polygons of the two pieces."""
    Q = np.array(P, dtype=float)
    left, right = [Q[0]], [Q[-1]]
    while len(Q) > 1:
        Q = (1 - t) * Q[:-1] + t * Q[1:]
        left.append(Q[0])
        right.append(Q[-1])
    right.reverse()
    return Q[0], np.array(left), np.array(right)
