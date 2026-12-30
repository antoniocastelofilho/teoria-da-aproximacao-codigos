"""Capítulo 2: algoritmo de Remez e funções racionais (Tabelas 2.1 a 2.4)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from remez import remez      # usa resolve_referencia e troca_referencia
from pade import pade
from remez_racional import remez_racional

print("n   E_n(exp)")
for n in range(1, 8):
    c, ref, historia = remez(np.exp, n)
    print("%d   %.2e" % (n, historia[-1][1]))
c, ref, historia = remez(lambda x: np.abs(x - 0.3), 6)
print("|x - 0,3|, n = 6: cotas |h| <= E_6 <= M em cada iteração")
for h, M in historia:
    print("%.8f   %.8f" % (h, M))
print("coeficientes na base de Chebyshev:", np.round(c, 5))
print("pontos da alternância:", np.round(ref, 5))

# Funções racionais: exp em [-1, 1], com graus n e n
x = np.linspace(-1, 1, 2001)
print("n   Padé [n/n]   melhor fração")
for n in range(1, 5):
    a = 1 / np.cumprod([1] + list(range(1, 2 * n + 1)))     # 1/k!
    p, q = pade(a, n, n)
    e = np.exp(x) - np.polyval(p[::-1], x) / np.polyval(q[::-1], x)
    print("%d   %.2e     %.2e" % (n, np.max(np.abs(e)), remez_racional(np.exp, n, n)[3]))

# |x| é par: com t = x^2, basta aproximar a raiz de t em [0, 1]
raiz = lambda u: np.sqrt((1 + u) / 2)
print("n   |x|: melhor polinômio   melhor fração")
for n in (4, 8):
    print("%d        %.2e            %.1e" % (n, remez(np.abs, n)[2][-1][1],
                                              remez_racional(raiz, n // 2, n // 2)[3]))
