import numpy as np


def fft(y):
    """Transformada discreta de y, sem o fator 1/N.
    O número de dados deve ser uma potência de 2."""
    N = len(y)
    if N == 1:
        return np.asarray(y, dtype=complex)
    P, I = fft(y[::2]), fft(y[1::2])    # pares e ímpares
    w = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    return np.concatenate([P + w * I, P - w * I])
