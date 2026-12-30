"""Capítulo 1: polinômios de Bernstein (Tabela 1.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from bernstein import bernstein
from erro_bernstein import erro_bernstein

f = lambda x: np.abs(x - 0.5)
g = lambda x: np.sin(np.pi * x)
print("B_4 f(1/2) =", bernstein(f, 4, [0.5])[0])
print("   n   erro para f   erro para g")
for n in (4, 16, 64, 256):
    print("%4d   %.5f       %.5f" % (n, erro_bernstein(f, n), erro_bernstein(g, n)))
