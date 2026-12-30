"""Chapter 6: Bézier curves (cubic of Figure 6.1)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code" / "python"))
import numpy as np
from casteljau import casteljau
from draw_bezier import draw_bezier
from elevate_degree import elevate_degree

P = np.array([[0, 0], [0.8, 2.2], [3.0, 2.4], [3.6, 0.2]])
C, left, right = casteljau(P, 0.4)
print("C(0.4) =", C)
print("control points of the piece [0, 0.4]:\n", left)
print("control points of the piece [0.4, 1]:\n", right)
Q = elevate_degree(P)
print("control points in degree 4:\n", Q)
print("the curve is the same:", np.allclose(casteljau(Q, 0.4)[0], C))
print("vertices of the polygonal line with tolerance 0.01:", len(draw_bezier(P, 0.01)))
