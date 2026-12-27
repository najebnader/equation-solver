# Equation Solver

A desktop calculator in Python that solves math problems, shows the steps and draws the
result. You can also go the other way: **drag an arrow or a solution with the mouse, and
the numbers and the equation change with it.**

## Download for Windows

**[⬇ Download EquationSolver_Full.exe](https://github.com/najebnader/equation-solver/raw/download/EquationSolver_Full.exe)** (84 MB)

Open the file and the program starts. You do not need Python or a license key. If Windows shows
"Windows protected your PC", press **More info** and then **Run anyway**: it says this because
the file has no paid certificate.

![Typing a problem, then dragging a root and a vector with the mouse](docs/demo.gif)

## What it does

| Page | Topics |
| --- | --- |
| Any Problem | one box for equations, integrals, derivatives, limits, sums and matrices, written as in a book |
| Equations | linear to higher degree, exponential, logarithmic, trigonometric, complex roots, systems in x, y, z, differential equations |
| Geometry | 16 shapes: perimeter, area and volume from any known values |
| Trigonometry | identities, inverse functions, standard values, any triangle |
| Calculus | limits, derivatives, integrals, series, and lists of formulas |
| Physics | integrals for motion, work, pressure, electricity, gravity, fields |
| Matrices | types of a matrix, determinant, inverse, eigenvalues, decompositions |
| Statistics | describing data, distributions, confidence intervals, tests |
| Numerical | root finding, interpolation, integration, differential equations |
| Vectors | products, lines and planes, gradient, divergence and curl |
| 50 Formulas | areas, solids, lines, sums, money and physics: leave any value of a formula empty, and the program finds it |
| Formula Sheets | 20 sheets to look up a formula, an area or a volume, with a search in all of them |

![A system of three equations in space](docs/system3d.png)

## The menus

| Menu | What it does |
| --- | --- |
| File | a new problem, save as PDF, exit |
| Edit | undo, cut, copy, paste, select all, copy the solution, find a formula |
| Problems | the twelve pages. The arrow next to a page opens its topics, such as *Calculus > Formulas > Integration rules*. The button with the name of the page opens the same list |
| Settings | colors, size of the text, font, number of digits, degrees or radians, the plot (thickness, grid, names of the curves), the PDF (paper, date, plot), the page and the window at the start, and more |
| Help | about the program, its version, and this page |

![The arrows in the menu: Calculus, Formulas, Integration rules](docs/menus.png)

### Colors

A correct result is green. Red means that something is wrong or was not solved, for example
`2 + 2 = 5`. The button **Colors** changes these colors, the background of the result and the
colors of the curves. It also has ready sets, such as a dark one and one for color blindness.

![A correct result in green and a wrong one in red](docs/right_wrong.png)

![The window Colors](docs/colors.png)

## Looking up a formula

The button **Formulas** (Ctrl+F) opens the formula sheets from any page: algebra, geometry,
trigonometry, calculus, physics, matrices, statistics, amplifiers and networks. Choose a sheet
from the list, or type a word such as `volume` or `tan 2x`. Arabic words such as `حجم الكرة`
work too. A double click on a formula opens the page that calculates with it.

![The sheet with the formulas of geometry](docs/formula_sheets.png)

## Moving things with the mouse

- **Drag a circle or its arrow** to change all its numbers.
- **Drag the small arrow x, y or z** to change only that number.
- **Drag an empty place** in a 3D plot to turn it.

This works with the vectors and points of the Vectors page, the cross product of the
Matrices page, the roots of a polynomial, and the solutions of a system of equations.
For example, moving the root 2 of `x^2 - 5x + 6 = 0` to 2.2 writes `x^2 - 5.2x + 6.6 = 0`.

## Run it from the code

This needs Python. Download this repository, open a terminal in its folder, and then:

```bash
pip install -r requirements.txt
```

```bash
python equation_solver.py
```

The window uses Tkinter, which comes with Python on Windows. On Ubuntu or Debian, install
it with `sudo apt install python3-tk`. Tested with Python 3.12 on Linux.

## One box for any problem

The program opens on the **Any Problem** page. Type a problem as the book writes it and
press *Solve and Plot*. The buttons above the box type the signs, and the Tab key goes to
the next empty place. **Clear** empties the boxes of the open page, the result and the plot.

![An integral with its steps and the area under the line](docs/any_problem.png)

| You type | It means |
| --- | --- |
| `∫ 0 to 3 (3 - x) dx` or `∫_0^3 (3 - x) dx` | a definite integral (`int` works in place of `∫`) |
| `∫ x e^x dx` | an integral without limits |
| `d/dx x^2 sin(x)` | a derivative |
| `lim x->0 sin(x)/x` | a limit |
| `Σ n=1 to 5 n^2` | a sum |
| `x^2 - 5x + 6 = 0`, or `a x^2 + b x + c = 0` | an equation |
| `f(x) = x^2 + 1` and then `∫ 0 to 2 f(x) dx` | a function to use in the next lines |
| `det [1 2; 3 4]` | a matrix, with `;` between its rows |

If an exercise gives only the values of some integrals, type them first, one per line.
If you type only the question, the program writes these lines for you, with `□` in place
of the numbers:

```text
∫ 0 to 4 f(x) dx = 6
∫ 0 to 2 f(x) dx = -1
∫ 2 to 4 f(x) dx
```

The answer is 7. The page does not solve inequalities or problems written in words.

## Saving a solution

**Save as PDF**, next to *Solve and Plot*, writes the problem, the solution with its steps
and the plot on A4 sheets. The plot is saved as you see it, also after you turned it or
moved a point. The button works on all the pages.

## How to type an equation

| You type | It means |
| --- | --- |
| `x^2 - 5x + 6 = 0` | a quadratic equation |
| `e^(2x) - 3e^x + 2 = 0` | an exponential equation |
| `sin 2x cos x = 1/2` | the same as `sin(2x) * cos(x) = 1/2` |
| `x + y = 3` and `x - y = 1`, one per line | a system |
| `y'' + 4y = 0`, `y(0) = 1`, `y'(0) = 0`, one per line | a differential equation with conditions |
| `٢س + ٦ = ٠` | Arabic letters and digits work too |

## The code

`equation_solver.py` only starts the program. Each topic has its own file in the folder
`eqsolver`, and the window is in `eqsolver/gui`. [DEVELOPERS.md](DEVELOPERS.md) (in Arabic) says
which file has what and how to add a topic.

If something goes wrong, the program shows the file, the line and the function. After a change in
the code, this solves and draws every topic with its example and compares the results with the
saved ones:

```bash
python check.py
```

## Built with

[SymPy](https://www.sympy.org) for exact algebra, [NumPy](https://numpy.org) and
[SciPy](https://scipy.org) for numbers, [Matplotlib](https://matplotlib.org) for the
plots, and Tkinter for the window.

## License

All rights reserved, see [LICENSE](LICENSE). The program that is sold has its own agreement:
[EULA.txt](EULA.txt).
