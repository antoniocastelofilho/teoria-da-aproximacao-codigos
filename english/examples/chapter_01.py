"""Chapter 1: Bernstein polynomials (Table 1.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from bernstein import bernstein
from bernstein_error import bernstein_error

f = lambda x: np.abs(x - 0.5)
g = lambda x: np.sin(np.pi * x)
print("B_4 f(1/2) =", bernstein(f, 4, [0.5])[0])
print("   n   error for f   error for g")
for n in (4, 16, 64, 256):
    print("%4d   %.5f       %.5f" % (n, bernstein_error(f, n), bernstein_error(g, n)))
