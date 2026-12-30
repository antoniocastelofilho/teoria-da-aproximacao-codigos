"""Capítulo 3: núcleo de Fejér-Korovkin (Tabela 3.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Codigos" / "python"))
import numpy as np
from aproxima_fk import aproxima_fk
from remez import remez

x = np.cos(np.pi * np.arange(20001) / 20000)
print(" n   E_n(|x|)   Fejér-Korovkin")
for n in (4, 8, 16, 32, 64):
    fk = np.max(np.abs(aproxima_fk(np.abs, n, x) - np.abs(x)))
    print("%2d   %.5f    %.5f" % (n, remez(np.abs, n)[2][-1][1], fk))
