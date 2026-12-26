"""What the pages with matrices share: reading, writing, drawing and exact calculation."""
import re

import numpy as np
import sympy as sp

from .formatting import trig_text
from .reading import normalize, parse_side, UserError
from .background import calc
from .plotting import INK

# A tested matrix m has:  m.a = the numbers (40 digits),  m.n = number of rows,
# m.square, m.real, m.diagonalizable (True, False or None = unknown)
MATRIX_DIGITS, MAX_SIZE = 40, 8


def read_matrix(text):
    """
    One row per line, with spaces or commas between the elements.
    Also accepts  1 2; 3 4  and  [[1, 2], [3, 4]]
    """
    text = text.replace("π", "pi").replace("\u060c", ",")
    text = re.sub(r"√\s*(\d+)", r"sqrt(\1)", text).replace("√", "sqrt")
    text = re.sub(r"\]\s*,?\s*\[|;", "\n", normalize(text))
    rows = []
    for line in re.sub(r"[\[\]{}]", " ", text).strip().split("\n"):
        line = line.strip().strip(",")
        if not line:
            continue
        depth, out = 0, ""                      # no split inside brackets
        for ch in line:
            depth += (ch == "(") - (ch == ")")
            out += "" if ch == " " and depth > 0 else ch
        parts = out.split(",") if "," in out else out.split()
        row = []
        for part in parts:
            if part.strip() in ("", "+", "-", "*", "/"):
                raise UserError("Put one space between two elements and no space inside "
                                "an element, such as 1+2i\nor use commas: 1 + 2i, 3")
            part = re.sub(r"^\s*([+-]?[\d.]+)[eE]([+-]?\d+)\s*$", r"\1*10^(\2)", part)  # 1e3
            value = parse_side(part)
            if value.free_symbols:
                raise UserError(f"'{part.strip()}' is not a number.")
            row.append(value)
        rows.append(row)
    if not rows:
        raise UserError("Type a matrix: one row per line, such as\n1 2\n3 4")
    if len({len(row) for row in rows}) > 1:
        raise UserError("Every row needs the same number of elements. Now the rows have:  "
                        + ", ".join(str(len(row)) for row in rows))
    if max(len(rows), len(rows[0])) > MAX_SIZE:
        raise UserError(f"The largest size is {MAX_SIZE} × {MAX_SIZE}.")
    return sp.ImmutableMatrix(rows)


def matrix_rows(M, width=40):
    """The matrix as lines of text, with straight columns."""
    exact = [[trig_text(e) for e in M.row(r)] for r in range(M.rows)]
    short = [[short_number(e) for e in M.row(r)] for r in range(M.rows)]
    for table in (short,) if M.has(sp.Float) else (exact, short):
        wide = [max(len(row[c]) for row in table) for c in range(M.cols)]
        lines = ["[ " + "  ".join(v.rjust(w) for v, w in zip(row, wide)) + " ]"
                 for row in table]
        if len(lines[0]) <= width and max(wide) <= 16:
            return lines
    out, start = [], 0                          # too wide: show a few columns at a time
    while len(lines[0]) > width and start < M.cols:
        end = start + 1
        while end < M.cols and sum(wide[start:end + 1]) + 2 * (end - start) + 4 <= width:
            end += 1
        out.append(f"columns {start + 1} to {end}:" if end - start > 1 else f"column {end}:")
        out += ["[ " + "  ".join(v.rjust(w) for v, w in zip(row[start:end], wide[start:end]))
                + " ]" for row in table]
        start = end
    return out or lines


def short_number(e):
    c = complex(sp.N(e))
    re_, im = (0.0 if abs(v) < 1e-12 else v for v in (c.real, c.imag))
    if im == 0:
        return f"{re_:.4g}"
    return (f"{re_:.3g}" if re_ else "") + (f"{im:+.3g}" if re_ else f"{im:.3g}") + "i"


def draw_cells(ax, M, real, title, scale=1):
    """The elements of one matrix as colored cells."""
    numbers = np.array(M.evalf(), complex)
    shown = numbers.real if real else np.abs(numbers)
    big = np.abs(shown).max() or 1
    ax.imshow(shown, cmap="RdBu", vmin=-big * 1.6, vmax=big * 1.6)
    most = max(M.shape)
    size = max(9 if scale == 1 else 6, (20 - 1.6 * most) * scale)
    for (r, c), _ in np.ndenumerate(shown):
        if most > 8 and scale < 1:
            break                                   # too small to read
        text = trig_text(M[r, c])
        text = text if len(text) < 9 and not M[r, c].has(sp.Float) else short_number(M[r, c])
        ax.text(c, r, text, ha="center", va="center", fontsize=size * min(1, 9 / len(text)),
                fontweight="bold" if r == c and M.rows == M.cols else "normal")
    full = scale == 1 and M.cols < 6
    ax.set_xticks(range(M.cols), [f"column {c + 1}" if full else c + 1 for c in range(M.cols)],
                  fontsize=10 * scale)
    ax.set_yticks(range(M.rows), [f"row {r + 1}" if scale == 1 else r + 1
                                  for r in range(M.rows)], fontsize=10 * scale)
    ax.set_xticks(np.arange(M.cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(M.rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=3 if most < 9 else 1)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=11)


def draw_matrix(fig, M, real, title):
    """The elements as colored cells; for a real 2×2 matrix also what it does."""
    numbers = np.array(M.evalf(), complex)
    moves = real and M.shape == (2, 2)
    axes = np.atleast_1d(fig.subplots(2 if moves else 1, 1))
    draw_cells(axes[0], M, real, title + "\n" + (
        "blue = positive, red = negative" if real else "color = size of the complex number"))
    if not moves:
        return
    ax = axes[1]
    square = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)
    image = numbers.real @ square
    ax.fill(*square, color=INK.BLUE, alpha=0.2)
    ax.plot(*square, color=INK.BLUE, lw=1.5, label="Unit square")
    ax.fill(*image, color=INK.ORANGE, alpha=0.25)
    ax.plot(*image, color=INK.ORANGE, lw=2, label="After A")
    for k, color, name in ((0, INK.RED, "A·(1, 0)"), (1, INK.GREEN, "A·(0, 1)")):
        ax.annotate("", numbers.real[:, k], (0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
        ax.plot([], [], color=color, label=name)
    area = abs(np.linalg.det(numbers.real))
    ax.set_title(f"What A does to the unit square: area = |det(A)| = {area:.6g}", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.12)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="#555", lw=0.8), ax.axvline(0, color="#555", lw=0.8)
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))


# ----- operations: helpers ----------------------------------------------------
def plain(M):
    """The matrix as a numpy array."""
    return np.array(M.evalf(20), complex)


def decimals(array):
    """A numpy array as a matrix of decimal numbers, without tiny rounding errors."""
    array = np.atleast_2d(np.asarray(array, complex))
    tiny = 1e-12 * max(1, np.abs(array).max())

    def clean(v):
        re_, im = (0 if abs(p) < tiny else sp.Float(float(p), 15) for p in (v.real, v.imag))
        return re_ + im * sp.I
    return sp.ImmutableMatrix(*array.shape, [clean(v) for v in array.ravel()])


def to_decimals(result):
    if isinstance(result, sp.MatrixBase):
        return decimals(plain(result)) if result.rows and result.cols else result
    if isinstance(result, sp.Tuple):
        return sp.Tuple(*[to_decimals(r) for r in result])
    return result if result.is_Integer or not result.is_number else sp.N(result, 15)


def exact(job, *args, seconds=12):
    """
    The exact result of one of the MATRIX_JOBS. If the roots make it too slow, the
    same work is done again with fractions very close to the elements.
    """
    result = calc((job, *args), seconds=seconds)[0]
    if result is not None:
        return result
    matrices = [a for a in args if isinstance(a, sp.MatrixBase)]
    for M in matrices:                              # close to singular: not safe
        sizes = np.linalg.svd(plain(M), compute_uv=False)
        if sizes[-1] < 1e-7 * sizes[0]:
            raise UserError("The exact calculation takes too long for this matrix.\n"
                            "Try simpler elements.")
    close = [a.applyfunc(lambda e: sum(
        sp.Rational(str(sp.N(p, 16))) * u for p, u in zip(e.as_real_imag(), (1, sp.I))))
        if isinstance(a, sp.MatrixBase) else a for a in args]
    result = calc((job, *close), seconds=seconds)[0]
    if result is None:
        raise UserError("This matrix takes too long to compute. Try simpler elements.")
    return to_decimals(result)


def same(X, Y):
    X, Y = (plain(M) if isinstance(M, sp.MatrixBase) else np.asarray(M) for M in (X, Y))
    return X.shape == Y.shape and np.allclose(X, Y, rtol=1e-7,
                                              atol=1e-8 * max(1, np.abs(Y).max(initial=0)))


def check(text, X, Y):
    return ["", f"Check:  {text} " + ("✓" if same(X, Y) else "✗")]


def matrix_size(M):
    return f"{M.rows}×{M.cols}"


def block(name, M):
    return ["", f"{name} ="] + matrix_rows(M)


def need_square(M, name="A", why="This operation"):
    if M.rows != M.cols:
        raise UserError(f"{why} needs a square matrix.\nNow {name} is {matrix_size(M)}.")
