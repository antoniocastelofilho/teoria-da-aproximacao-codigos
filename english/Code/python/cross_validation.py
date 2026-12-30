import numpy as np


def cross_validation(fit, y):
    """Cross-validation measure. fit(y) gives the values of
    the fit at the data points and is linear in y."""
    H = np.array([fit(e) for e in np.eye(len(y))]).T
    r = (y - H @ y) / (1 - np.diag(H))
    return np.sqrt(np.mean(r**2))
