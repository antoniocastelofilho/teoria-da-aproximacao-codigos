import numpy as np


def fft(y):
    """Discrete transform of y, without the factor 1/N.
    The number of data must be a power of 2."""
    N = len(y)
    if N == 1:
        return np.asarray(y, dtype=complex)
    P, I = fft(y[::2]), fft(y[1::2])    # even and odd
    w = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    return np.concatenate([P + w * I, P - w * I])
