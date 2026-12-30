"""Capítulo 4: interpolação polinomial (Tabela 4.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from diferencas_divididas import diferencas_divididas
from baricentrica import baricentrica
from constante_lebesgue import constante_lebesgue

x = np.array([0.0, 1.0, 2.0, 3.0])
print("diferenças divididas de x^3 em 0, 1, 2, 3:", diferencas_divididas(x, x**3))

f = lambda x: 1 / (1 + 25 * x**2)
print(" n   nós         erro       constante de Lebesgue")
for n in (5, 10, 20):
    t = np.concatenate([np.linspace(-1, 1, 20001), 1 - np.linspace(0, 2 / n, 2001)])
    iguais = np.linspace(-1, 1, n + 1)
    cheb = np.cos((2 * np.arange(n + 1) + 1) * np.pi / (2 * n + 2))
    for nome, xn in (("iguais", iguais), ("Chebyshev", cheb)):
        e = np.max(np.abs(baricentrica(xn, f(xn), t) - f(t)))
        print("%2d   %-9s   %.4f     %.4g" % (n, nome, e, constante_lebesgue(xn, t)))
