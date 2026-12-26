# Equation Solver

A desktop calculator in Python that solves math problems, shows the steps and draws the
result. You can also go the other way: **drag an arrow or a solution with the mouse, and
the numbers and the equation change with it.**

![Dragging a vector, a root and a solution](docs/demo.gif)

## What it does

| Page | Topics |
| --- | --- |
| Equations | linear to higher degree, exponential, logarithmic, trigonometric, complex roots, systems in x, y, z, differential equations |
| Geometry | 16 shapes: perimeter, area and volume from any known values |
| Trigonometry | identities, inverse functions, standard values, any triangle |
| Calculus | limits, derivatives, integrals, series, and lists of formulas |
| Physics | integrals for motion, work, pressure, electricity, gravity, fields |
| Matrices | types of a matrix, determinant, inverse, eigenvalues, decompositions |
| Statistics | describing data, distributions, confidence intervals, tests |
| Numerical | root finding, interpolation, integration, differential equations |
| Vectors | products, lines and planes, gradient, divergence and curl |

![A system of three equations in space](docs/system3d.png)

## Moving things with the mouse

- **Drag a circle or its arrow** to change all its numbers.
- **Drag the small arrow x, y or z** to change only that number.
- **Drag an empty place** in a 3D plot to turn it.

This works with the vectors and points of the Vectors page, the cross product of the
Matrices page, the roots of a polynomial, and the solutions of a system of equations.
For example, moving the root 2 of `x^2 - 5x + 6 = 0` to 2.2 writes `x^2 - 5.2x + 6.6 = 0`.

## Install and run

Download this repository, open a terminal in its folder, and then:

```bash
pip install -r requirements.txt
```

```bash
python equation_solver.py
```

The window uses Tkinter, which comes with Python on Windows. On Ubuntu or Debian, install
it with `sudo apt install python3-tk`. Tested with Python 3.12 on Linux.

## How to type an equation

| You type | It means |
| --- | --- |
| `x^2 - 5x + 6 = 0` | a quadratic equation |
| `e^(2x) - 3e^x + 2 = 0` | an exponential equation |
| `x + y = 3` and `x - y = 1`, one per line | a system |
| `y'' + 4y = 0`, `y(0) = 1`, `y'(0) = 0`, one per line | a differential equation with conditions |
| `٢س + ٦ = ٠` | Arabic letters and digits work too |

## Built with

[SymPy](https://www.sympy.org) for exact algebra, [NumPy](https://numpy.org) and
[SciPy](https://scipy.org) for numbers, [Matplotlib](https://matplotlib.org) for the
plots, and Tkinter for the window.

## License

[MIT](LICENSE)
