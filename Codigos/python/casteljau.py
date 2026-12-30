import numpy as np


def casteljau(P, t):
    """Ponto C(t) da curva de Bézier de pontos de controle P
    (um por linha) e polígonos dos trechos [0,t] e [t,1]."""
    Q = np.array(P, dtype=float)
    esq, dir = [Q[0]], [Q[-1]]
    while len(Q) > 1:
        Q = (1 - t) * Q[:-1] + t * Q[1:]
        esq.append(Q[0])
        dir.append(Q[-1])
    dir.reverse()
    return Q[0], np.array(esq), np.array(dir)
