# Approximation Theory: codes of the book

Python codes of the book *Approximation Theory*, by Antonio Castelo Filho, the English version of *Teoria da Aproximação*. There are 38 codes for the methods, identical to the printed listings, and the 11 programs that generate the figures and the numbers in the tables. The codes of the Portuguese edition are in the [main folder](../README.md) of this repository.

## Getting started

You need Python 3 with NumPy, SciPy, and Matplotlib. In a terminal, inside this folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
python examples/chapter_01.py
```

On Windows, the second line is `.venv\Scripts\activate`, and `python3` may be called `python` or `py`.

Each program in `examples/` uses the codes of one chapter and prints the results on the screen. Most of them take a few seconds.

## What each folder contains

| Folder | Contents |
|---|---|
| `Code/python/` | the codes of the methods, each in a file with the name of the function |
| `examples/` | a short program for each chapter, to see the codes at work |
| `Code/figures/` | the programs that generate the figures and the numbers in the tables |
| `Figures/` | the figures of the book, in PDF |

## Where each code is

The numbers and pages are those of the book.

### Chapter 1: Weierstrass and the Bernstein Polynomials

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 1.1 | 17 | [`bernstein`](Code/python/bernstein.py) | Evaluation of *Bₙf* by the basis recurrence |  |
| 1.2 | 17 | [`bernstein_error`](Code/python/bernstein_error.py) | Maximum error of *Bₙf* on a uniform grid | [`bernstein`](Code/python/bernstein.py) |

### Chapter 2: Best Approximation and Chebyshev

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 2.1 | 40 | [`solve_reference`](Code/python/solve_reference.py) | Solution of (2.3) on a reference |  |
| 2.2 | 41 | [`exchange_reference`](Code/python/exchange_reference.py) | Exchange of points of the reference |  |
| 2.3 | 41 | [`remez`](Code/python/remez.py) | Remez algorithm | [`solve_reference`](Code/python/solve_reference.py), [`exchange_reference`](Code/python/exchange_reference.py) |
| 2.4 | 43 | [`pade`](Code/python/pade.py) | Padé approximant |  |
| 2.5 | 44 | [`rational_remez`](Code/python/rational_remez.py) | Remez algorithm for rational functions | [`exchange_reference`](Code/python/exchange_reference.py) |

### Chapter 3: Order of Approximation

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 3.1 | 62 | [`fk_approximation`](Code/python/fk_approximation.py) | Approximation by the Fejér-Korovkin kernel |  |

### Chapter 4: Interpolation

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 4.1 | 77 | [`divided_differences`](Code/python/divided_differences.py) | Divided differences |  |
| 4.2 | 78 | [`barycentric`](Code/python/barycentric.py) | Evaluation of the interpolant by the barycentric formula |  |
| 4.3 | 78 | [`lebesgue_constant`](Code/python/lebesgue_constant.py) | Lebesgue constant, computed on a grid | [`barycentric`](Code/python/barycentric.py) |

### Chapter 5: Least Squares

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 5.1 | 105 | [`constrained_ls`](Code/python/constrained_ls.py) | Least squares with equality constraints |  |
| 5.2 | 105 | [`moving_ls`](Code/python/moving_ls.py) | Moving least squares in one variable |  |
| 5.3 | 106 | [`nonnegative_ls`](Code/python/nonnegative_ls.py) | Least squares with nonnegative coefficients |  |
| 5.4 | 106 | [`fft`](Code/python/fft.py) | Fast Fourier transform |  |
| 5.5 | 107 | [`chebyshev_coefficients`](Code/python/chebyshev_coefficients.py) | Chebyshev coefficients of the interpolant |  |
| 5.6 | 107 | [`clenshaw`](Code/python/clenshaw.py) | Evaluation of a Chebyshev sum |  |
| 5.7 | 108 | [`cross_validation`](Code/python/cross_validation.py) | Cross-validation measure |  |

### Chapter 6: Bézier Curves

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 6.1 | 122 | [`casteljau`](Code/python/casteljau.py) | De Casteljau algorithm with subdivision |  |
| 6.2 | 122 | [`draw_bezier`](Code/python/draw_bezier.py) | Drawing by subdivision, with guaranteed tolerance | [`casteljau`](Code/python/casteljau.py) |
| 6.3 | 123 | [`elevate_degree`](Code/python/elevate_degree.py) | Degree elevation |  |

### Chapter 7: Splines and B-splines

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 7.1 | 141 | [`cubic_spline`](Code/python/cubic_spline.py) | Interpolating cubic spline, complete or natural |  |
| 7.2 | 142 | [`bspline_basis`](Code/python/bspline_basis.py) | Matrix of the values of the B-splines |  |
| 7.3 | 142 | [`de_boor`](Code/python/de_boor.py) | De Boor algorithm |  |
| 7.4 | 144 | [`smoothing_spline`](Code/python/smoothing_spline.py) | Smoothing cubic spline |  |

### Chapter 8: NURBS

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 8.1 | 160 | [`nurbs`](Code/python/nurbs.py) | Points of a NURBS curve | [`de_boor`](Code/python/de_boor.py) |
| 8.2 | 160 | [`nurbs_circle`](Code/python/nurbs_circle.py) | Unit circle as a NURBS of degree 2 |  |
| 8.3 | 160 | [`insert_knot`](Code/python/insert_knot.py) | Knot insertion |  |

### Chapter 9: Approximation in Several Variables

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 9.1 | 176 | [`linear_triangles`](Code/python/linear_triangles.py) | Linear interpolation on a triangulation |  |
| 9.2 | 176 | [`moving_ls_2d`](Code/python/moving_ls_2d.py) | Moving least squares in the plane |  |

### Chapter 10: Radial Basis Functions

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 10.1 | 191 | [`rbf`](Code/python/rbf.py) | Interpolation and smoothing by radial functions |  |
| 10.2 | 192 | [`thin_plate`](Code/python/thin_plate.py) | Thin plate spline |  |

### Chapter 11: Applications

| Code | Page | File | What it does | Uses |
|---|---|---|---|---|
| 11.1 | 215 | [`galerkin`](Code/python/galerkin.py) | Galerkin method for problem (11.3) |  |
| 11.2 | 216 | [`coons`](Code/python/coons.py) | Coons formula and test of Theorem 11.12 |  |
| 11.3 | 216 | [`poisson_fem`](Code/python/poisson_fem.py) | Linear finite elements for the Poisson equation |  |
| 11.4 | 217 | [`poisson_rbf`](Code/python/poisson_rbf.py) | Symmetric collocation with Gaussians |  |
| 11.5 | 218 | [`network`](Code/python/network.py) | Neural network with one layer, trained by the Adam method |  |
| 11.6 | 221 | [`equidistribute`](Code/python/equidistribute.py) | Mesh that equidistributes the integral of g |  |

The listings in the book omit the first lines of the file, with the `import` statements. The files here are complete. The column "Uses" indicates the other codes that each one needs: keep them in the same folder.

## Using a code in your program

The files in `Code/python/` only define functions, and for this reason they show nothing when run alone. To use one of them, open Python in that folder:

```python
import numpy as np
from bernstein import bernstein

x = np.linspace(0, 1, 5)
print(bernstein(np.exp, 20, x))
```

To use them from another folder, first add the path, as the programs in `examples/` do:

```python
import sys
sys.path.insert(0, "path/to/Code/python")
```

## Regenerating the figures and the tables

```
python Code/figures/figures_ch1.py
```

| Program | Figures of the book |
|---|---|
| [`figures_ch1.py`](Code/figures/figures_ch1.py) | 1.1, 1.2, 1.3 |
| [`figures_ch2.py`](Code/figures/figures_ch2.py) | 2.1, 2.2, 2.3 |
| [`figures_ch3.py`](Code/figures/figures_ch3.py) | 3.1, 3.2 |
| [`figures_ch4.py`](Code/figures/figures_ch4.py) | 4.1, 4.2 |
| [`figures_ch5.py`](Code/figures/figures_ch5.py) | 5.1, 5.2, 5.3 |
| [`figures_ch6.py`](Code/figures/figures_ch6.py) | 6.1, 6.2, 6.3 |
| [`figures_ch7.py`](Code/figures/figures_ch7.py) | 7.1, 7.2, 7.3 |
| [`figures_ch8.py`](Code/figures/figures_ch8.py) | 8.1, 8.2, 8.3 |
| [`figures_ch9.py`](Code/figures/figures_ch9.py) | 9.1, 9.2 |
| [`figures_ch10.py`](Code/figures/figures_ch10.py) | 10.1, 10.2 |
| [`figures_ch11.py`](Code/figures/figures_ch11.py) | 11.1, 11.2, 11.3 |

The programs write the figures to `Figures/`, over the ones that are there. The numbers of the tables appear on the screen or, in Chapters 1 to 4, go to files `table_*.tex` in `Code/figures/`. The programs of Chapters 9, 10, and 11 may take a few minutes.

## Differences from the book

Two values are dominated by rounding error and change with the computer and the version of NumPy: the error of the Gaussian for N = 1600, in Table 10.2, and that of the Gaussians for n = 20, in Table 11.4. Expect the order of magnitude, or less, and not the same digits.

Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, and Matplotlib 3.11.2.

## License

The codes are under the MIT license, in the file [LICENSE](../LICENSE): they can be used, modified, and distributed, as long as the copyright notice is kept. The license does not extend to the text of the book or to the figures in `Figures/`.
