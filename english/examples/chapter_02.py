"""Chapter 2: Remez algorithm and rational functions (Tables 2.1 to 2.4)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from remez import remez      # uses solve_reference and exchange_reference
from pade import pade
from rational_remez import rational_remez

print("n   E_n(exp)")
for n in range(1, 8):
    c, ref, history = remez(np.exp, n)
    print("%d   %.2e" % (n, history[-1][1]))
c, ref, history = remez(lambda x: np.abs(x - 0.3), 6)
print("|x - 0.3|, n = 6: bounds |h| <= E_6 <= M at each iteration")
for h, M in history:
    print("%.8f   %.8f" % (h, M))
print("coefficients in the Chebyshev basis:", np.round(c, 5))
print("alternation points:", np.round(ref, 5))

# Rational functions: exp on [-1, 1], with degrees n and n
x = np.linspace(-1, 1, 2001)
print("n   Padé [n/n]   best fraction")
for n in range(1, 5):
    a = 1 / np.cumprod([1] + list(range(1, 2 * n + 1)))     # 1/k!
    p, q = pade(a, n, n)
    e = np.exp(x) - np.polyval(p[::-1], x) / np.polyval(q[::-1], x)
    print("%d   %.2e     %.2e" % (n, np.max(np.abs(e)), rational_remez(np.exp, n, n)[3]))

# |x| is even: with t = x^2, approximate the square root of t on [0, 1]
root = lambda u: np.sqrt((1 + u) / 2)
print("n   |x|: best polynomial   best fraction")
for n in (4, 8):
    print("%d        %.2e            %.1e" % (n, remez(np.abs, n)[2][-1][1],
                                              rational_remez(root, n // 2, n // 2)[3]))
