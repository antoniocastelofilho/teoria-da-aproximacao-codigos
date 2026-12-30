import numpy as np


def validacao(ajusta, y):
    """Medida da validação cruzada. ajusta(y) dá os valores
    do ajuste nos pontos dos dados e é linear em y."""
    H = np.array([ajusta(e) for e in np.eye(len(y))]).T
    r = (y - H @ y) / (1 - np.diag(H))
    return np.sqrt(np.mean(r**2))
