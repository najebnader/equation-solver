# Developer guide: Equation Solver

## Running the program

```bash
pip install -r requirements.txt
```

```bash
python equation_solver.py
```

## Where is everything?

All the files are in the folder `eqsolver`, and the first line of each file says what it does.

**Files that solve** (one file for each topic):

| File | What it does |
|---|---|
| `equations.py` | One equation, several unknowns, and systems of equations |
| `differential.py` | Differential equations |
| `geometry.py` | Geometric shapes |
| `trigonometry.py` | Triangles and identities |
| `calculus.py` | Limits, derivatives, integrals and series |
| `physics.py` | The simple physics integrals |
| `integrals.py` | The thirty integrals: time, path, surface and volume |
| `matrix_types.py` | Types of matrices |
| `matrix_operations.py` | Operations with matrices |
| `stats.py` | Statistics and probability |
| `numerical.py` | Numerical analysis |
| `vectors.py` | Vectors |
| `fifty_formulas.py` | The page 50 Formulas: the table of formulas and one solver for all of them |
| `formula_sheets.py` | The page Formula Sheets: shows a sheet and searches in all the sheets |
| `any_problem.py` | The one box for any problem |

**Files with data only** (no solution steps): `calculus_formulas.py`, `physics_topics.py`, `integrals_topics.py` and `sheet_data.py`

**Shared files** (used by all the files that solve):

| File | What it does | Library |
|---|---|---|
| `reading.py` | Reads what the user types | sympy |
| `formatting.py` | Turns numbers and formulas into text | sympy |
| `numeric.py` | Fast calculation with numbers | numpy |
| `background.py` | Slow symbolic calculation in a separate process | sympy, multiprocessing |
| `plotting.py` | Colors, axes and arrows | matplotlib |
| `matrix_tools.py` | Reads, writes and draws matrices | numpy |
| `sheet_cards.py` | The cards of the formula sheets: their text, layout and drawing | matplotlib |
| `sheet_figures.py` | The figures on the cards of the sheets | numpy |
| `topics.py` | Collects the topics of statistics, numerical analysis and vectors | |
| `pdf.py` | Saves as PDF | matplotlib |
| `errors.py` | Finds the place of an error | |
| `licensing.py` | The trial period and the license key | cryptography |

**The window** is in the folder `gui`, the only one that uses tkinter:

| File | What it does |
|---|---|
| `window.py` | The window and the solve button |
| `pages.py` | The pages of the program, one class for each page |
| `plot_area.py` | The plot, and moving the arrows with the mouse |
| `menus.py` | The menus and saving |
| `settings.py` | The settings and the colors |
| `license_window.py` | The license window, only in the version for sale |

## How do I find an error?

**1. In the program itself:** when an error happens, its place is shown in the solution box, for example:

```
ZeroDivisionError: division by zero
Place:  calculus.py, line 64, in best_value
```

The full report is saved in the file `equation_solver_errors.txt` in the user's home folder.

**2. With one command after every change:** it solves and draws every topic, and compares the results with the correct ones that are saved.

```bash
python check.py
```

To check only one file:

```bash
python check.py calculus
```

- The sign `✗` means that the topic crashed. The file and the line number are next to it.
- The sign `≠` means that the result is not the same as before.
- The sign `-` means that a topic with a saved result is not in the program any more.
- The sign `+` means that the topic is new and has no saved result. Look at its result before you save it.
- If you made the change on purpose, save the new results with `python check.py --save`.

## How do I add something new?

| I want to add | What to do |
|---|---|
| A topic in statistics | A function `st_...` in `stats.py` and a line in the table `STATISTICS` |
| A topic in numerical analysis | A function `nu_...` in `numerical.py` and a line in `NUMERICAL` |
| A topic in vectors | A function `ve_...` in `vectors.py` and a line in `VECTORS` |
| An operation with matrices | A function `op_...` in `matrix_operations.py` and a line in `OPERATIONS` |
| A physics problem | Only lines in `physics_topics.py` |
| A formula on the page 50 Formulas | Two lines in the table `FORMULAS` in `fifty_formulas.py` |
| A formula on the page Formula Sheets | A line in the right card in `sheet_data.py` |
| A new sheet on the page Formula Sheets | Its name and its cards in `SHEETS` in `sheet_data.py` |
| A whole page | A class in `gui/pages.py` and its name in the list `PAGES` |

Every function that solves returns two things: `lines`, the lines of the solution, and `plot`, the function that draws (or `None`).

In a plot, write a color as `INK.BLUE`, because the user can change the colors.

## Selling the program

The tool `seller.py` makes two programs that do not need Python:

| Program | What it does |
|---|---|
| `EquationSolver_Trial.exe` | With a license: everything works for some days, then it stops solving until the buyer types a key |
| `EquationSolver_Full.exe` | Without a license: it always works for everyone who has the file |

Running the program from the code never asks for a license.

**1. Making the two programs (on Windows):** the first time, it asks how the buyer can contact you and how many days the trial lasts. Then it puts both programs in the folder `dist`.

```bash
python seller.py build
```

**2. Making a key for a buyer:** the buyer sends you the code of their computer from the menu Help, then License. Type it here with their name.

```bash
python seller.py key
```

- **The private key and the list of sales** are in the folder `EquationSolverSeller` in your home folder. Keep a copy of it and do not give it to anyone: whoever has it can make keys, and without it you cannot make keys for what you have sold.
- Each key works on one computer only.
- To change the contact or the number of days, edit `eqsolver/seller.json` and make the program again.
- The license agreement is in `EULA.txt`.
