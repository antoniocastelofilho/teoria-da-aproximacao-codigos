import numpy as np
from numpy.polynomial import chebyshev as ch


def solve_reference(f, ref, n):
    """Solve p(x_i) + (-1)^i h = f(x_i), with p in the
    basis T_0, ..., T_n."""
    A = np.column_stack([ch.chebvander(ref, n),
                         (-1.0) ** np.arange(n + 2)])
    sol = np.linalg.solve(A, f(ref))
    return sol[:-1], sol[-1]
