"""Chapter 8: NURBS (Table 8.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from casteljau import casteljau
from nurbs_circle import nurbs_circle
from insert_knot import insert_knot
from nurbs import nurbs

u = np.linspace(0, 1, 2001)
radius = lambda C: np.max(np.abs(np.linalg.norm(C, axis=1) - 1))
print("error in the radius of the circle")
for m in (2, 4, 8, 16):                 # m Bézier arcs of degree 3
    a = 2 * np.pi / m
    k = 4 / 3 * np.tan(a / 4)
    c, s = np.cos(a), np.sin(a)
    P = np.array([[1, 0], [1, k], [c + k * s, s - k * c], [c, s]])
    print("%2d cubics    %.1e" % (m, radius(np.array([casteljau(P, x)[0] for x in u]))))
t, P, w = nurbs_circle()
C = nurbs(t, 2, P, w, u)
print("NURBS        %.1e" % radius(C))

H = np.column_stack([w[:, None] * P, w])        # homogeneous coordinates
t2, H2 = insert_knot(t, 2, H, 0.1)
C2 = nurbs(t2, 2, H2[:, :2] / H2[:, 2:], H2[:, 2], u)
print("inserting the knot 0.1 does not change the curve:", np.allclose(C, C2))
