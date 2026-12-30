import numpy as np


def chebyshev_coefficients(f, n):
    """Coefficients a_0, ..., a_n of the polynomial that
    interpolates f at the points cos(j pi/n):
    a_0/2 + a_1 T_1 + ... + a_n T_n."""
    y = f(np.cos(np.pi * np.arange(n + 1) / n))
    y = np.concatenate([y, y[-2:0:-1]])      # 2n values
    a = np.fft.fft(y).real[:n+1] / n
    a[n] = a[n] / 2
    return a
