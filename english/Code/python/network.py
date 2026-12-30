import numpy as np


def network(X, y, n, steps, eta=0.01, seed=0):
    """Fit s(x) = b + sum of c_j tanh(w_j . x + v_j), with
    n neurons, to the data (X, y) (Adam method)."""
    r = np.random.default_rng(seed)
    N, d = X.shape
    p = [r.normal(size=(d, n)) * 4, r.normal(size=n) * 2,
         np.zeros(n), np.array(np.mean(y))]
    m, q = [0 * a for a in p], [0 * a for a in p]
    for k in range(1, steps + 1):
        W, v, c, b = p
        Z = np.tanh(X @ W + v)
        e = 2 * (Z @ c + b - y) / N  # derivative in s(x_i)
        E = e[:, None] * c * (1 - Z**2)  # chain rule
        G = [X.T @ E, E.sum(axis=0), Z.T @ e, e.sum()]
        for i, g in enumerate(G):
            m[i] = 0.9 * m[i] + 0.1 * g
            q[i] = 0.999 * q[i] + 0.001 * g**2
            t = m[i] / (1 - 0.9**k)
            z = q[i] / (1 - 0.999**k)
            p[i] = p[i] - eta * t / (np.sqrt(z) + 1e-8)
    W, v, c, b = p
    return lambda T: np.tanh(T @ W + v) @ c + b
