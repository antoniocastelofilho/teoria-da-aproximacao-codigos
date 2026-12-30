import numpy as np
from numpy.polynomial import chebyshev as ch


def resolve_referencia(f, ref, n):
    """Resolve p(x_i) + (-1)^i h = f(x_i), com p na
    base T_0, ..., T_n."""
    A = np.column_stack([ch.chebvander(ref, n),
                         (-1.0) ** np.arange(n + 2)])
    sol = np.linalg.solve(A, f(ref))
    return sol[:-1], sol[-1]
