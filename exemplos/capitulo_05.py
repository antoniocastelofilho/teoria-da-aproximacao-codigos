"""Capítulo 5: mínimos quadrados e séries (Tabelas 5.2 a 5.4)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from math import comb
from mq_restrito import mq_restrito
from mq_moveis import mq_moveis
from mq_positivos import mq_positivos
from validacao import validacao
from fft import fft
from coef_chebyshev import coef_chebyshev
from clenshaw import clenshaw


def base(n, x):
    """Base de Bernstein de grau n nos pontos x."""
    return np.array([comb(n, k) * x**k * (1 - x)**(n - k) for k in range(n + 1)]).T


def mostra(nome, e):
    print("%-26s %.3f   %.3f" % (nome, np.sqrt(np.mean(e**2)), np.max(np.abs(e))))


f = lambda x: x + np.exp(-100 * (x - 0.35)**2)
g = lambda x: 1 - np.exp(-5 * x)
rng = np.random.default_rng(5)          # o mesmo ruído do livro
xd = np.linspace(0, 1, 61)
y = f(xd) + 0.1 * rng.normal(size=61)
y2 = g(xd) + 0.1 * rng.normal(size=61)
t, pontas = np.linspace(0, 1, 1001), np.array([0.0, 1.0])

print("ajuste                     eqm     erro máximo")
c = mq_restrito(base(7, xd), y, base(7, pontas), f(pontas))
mostra("grau 7, fixado nas pontas", base(7, t) @ c - f(t))
mostra("móveis, grau 1", mq_moveis(xd, y, 0.1, 1, t) - f(t))
S = np.tril(np.ones((10, 10)))          # c = S d, com d_k >= 0 para k >= 1
d = mq_positivos(base(9, xd) @ S, y2, livres=[0])
mostra("grau 9, monótono", base(9, t) @ (S @ d) - g(t))

print("   h   validação cruzada")
for h in (0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3):
    print("%.2f   %.4f" % (h, validacao(lambda v: mq_moveis(xd, v, h, 1, xd), y)))

# Chebyshev: soma parcial da série e interpolação, para 1/(1 + 25 x^2)
r = lambda x: 1 / (1 + 25 * x**2)
X = np.cos(np.pi * np.arange(20001) / 20000)
A = coef_chebyshev(r, 2**16)            # quase os coeficientes da série
print(" n   série      interpolação")
for n in (8, 16, 32, 64):
    e1 = np.max(np.abs(clenshaw(A[:n + 1], X) - r(X)))
    e2 = np.max(np.abs(clenshaw(coef_chebyshev(r, n), X) - r(X)))
    print("%2d   %.2e   %.2e" % (n, e1, e2))

# FFT: um sinal com ruído, do qual ficam só as frequências fortes
N, sigma = 128, 0.8
th = 2 * np.pi * np.arange(N) / N
sinal = 2 * np.cos(3 * th) - np.sin(7 * th) + 0.6 * np.cos(12 * th)
dados = sinal + sigma * np.random.default_rng(3).normal(size=N)
c = fft(dados) / N
print("fft coincide com a da NumPy:", np.allclose(c, np.fft.fft(dados) / N))
fica = np.abs(c) > 3 * sigma / np.sqrt(N)
s = fft(np.where(fica, c, 0).conj()).conj().real    # transformada inversa
eqm = lambda v: np.sqrt(np.mean((v - sinal)**2))
print("frequências que ficam:", np.flatnonzero(fica[:N // 2]))
print("erro antes %.3f, depois %.3f" % (eqm(dados), eqm(s)))
