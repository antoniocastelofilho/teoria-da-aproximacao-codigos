import numpy as np


def troca_referencia(x, e, ref):
    """Nova referência: máximos locais de |e|,
    incluindo o máximo global."""
    s = np.where(e >= 0, 1, -1)
    mudou = s[1:] != s[:-1]
    faixa = np.concatenate([[0], np.cumsum(mudou)])
    novo = [int(i) for i in np.searchsorted(x, ref)]
    g = int(np.argmax(np.abs(e)))   # máximo global
    if np.all(np.diff(s[novo]) != 0):   # sinais alternados
        for j, i in enumerate(novo):
            ids = np.flatnonzero(faixa == faixa[i])
            novo[j] = int(ids[np.argmax(np.abs(e[ids]))])
    if g not in novo:               # troca de um ponto
        j = int(np.searchsorted(novo, g))
        if j == 0:
            igual = s[novo[0]] == s[g]
            novo = [g] + (novo[1:] if igual else novo[:-1])
        elif j == len(novo):
            igual = s[novo[-1]] == s[g]
            novo = (novo[:-1] if igual else novo[1:]) + [g]
        else:
            novo[j if s[novo[j]] == s[g] else j - 1] = g
    return x[novo]
