"""
Matrix operations: + - · /, powers, systems, row reduction, decompositions.
A new operation is a function op_... and an entry in OPERATIONS.
"""
import numpy as np
import sympy as sp

from .formatting import matrix_value, number, term, trig_text
from .reading import UserError
from .numeric import floats
from .background import calc, tidy, tidy_all
from .plotting import INK, arrows, move_arrow
from .matrix_tools import (
    block, check, decimals, draw_cells, draw_matrix, exact, matrix_rows, matrix_size,
    need_square, plain, read_matrix, same)
from .matrix_types import MATRIX_TOPICS


def need_same_size(x, why):
    if x.A.shape != x.B.shape:
        raise UserError(f"{why} needs two matrices of the same size.\n"
                        f"Now A is {matrix_size(x.A)} and B is {matrix_size(x.B)}.")


def need_product(A, B, names):
    if A.cols != B.rows:
        raise UserError(f"{names[0]}·{names[1]} needs: columns of {names[0]} = rows of "
                        f"{names[1]}.\nNow {names[0]} has {A.cols} columns and "
                        f"{names[1]} has {B.rows} rows.")


def each_element(C, make):
    """How each element of a small result was found:  c11 = 1 + 5 = 6"""
    if C.rows * C.cols > 9:
        return []
    lines = ["", "Step by step:"]
    for i in range(C.rows):
        for j in range(C.cols):
            work, value = make(i, j), trig_text(C[i, j])
            lines.append(f"c{i + 1}{j + 1} = {work}" + (f" = {value}" if work != value else ""))
    return lines


def product_steps(A, B, C):
    return each_element(C, lambda i, j: " + ".join(
        f"{term(A[i, k])}·{term(B[k, j])}" for k in range(A.cols)))


# ----- operations with two matrices -------------------------------------------
# Each function gets x with x.A, x.B, x.k and x.m.
# It returns the lines of text, the matrices to draw, and maybe its own plot.
def op_add(x, sign=1):
    word, s = ("Addition", "+") if sign > 0 else ("Subtraction", "-")
    need_same_size(x, word)
    C = exact("m_combine", x.A, x.B, 1, sign)
    return ([f"Rule: c_ij = a_ij {s} b_ij"] + block(f"A {s} B", C)
            + each_element(C, lambda i, j: f"{trig_text(x.A[i, j])} {s} {term(x.B[i, j])}"),
            [("A", x.A), ("B", x.B), (f"A {s} B", C)])


def op_multiply(x, swap=False):
    (P, p), (Q, q) = ((x.B, "B"), (x.A, "A")) if swap else ((x.A, "A"), (x.B, "B"))
    need_product(P, Q, (p, q))
    C = exact("m_product", P, Q)
    lines = ["Rule: row of the first matrix times column of the second one, then add.",
             f"Size: ({matrix_size(P)})·({matrix_size(Q)}) = {matrix_size(C)}",
             *block(f"{p}·{q}", C)]
    return lines + product_steps(P, Q, C), [(p, P), (q, Q), (f"{p}·{q}", C)]


def op_divide(x, left=False):
    M, name = (x.A, "A") if left else (x.B, "B")
    need_square(M, name, f"Division by {name}")
    if left:
        need_product(x.A, x.B, ("A⁻¹", "B"))
    else:
        need_product(x.A, x.B, ("A", "B⁻¹"))
    found = exact("m_divide", x.A, x.B, int(left))
    if found == sp.nan:
        raise UserError(f"det({name}) = 0, so {name} has no inverse.\n"
                        f"Division by {name} is not possible.")
    inverse, C = found
    text = "A⁻¹·B" if left else "A·B⁻¹"
    lines = ["Matrices have no direct division.",
             f"Dividing by {name} means multiplying by {name}⁻¹:", f"C = {text}"]
    lines += block(f"{name}⁻¹", inverse) + block(f"C = {text}", C)
    lines += product_steps(inverse, x.B, C) if left else product_steps(x.A, inverse, C)
    lines += check("A·C = B", x.A * C, x.B) if left else check("C·B = A", C * x.B, x.A)
    return lines, [("A", x.A), ("B", x.B), (text, C)]


def op_combine(x):
    need_same_size(x, "k·A + m·B")
    C = exact("m_combine", x.A, x.B, x.k, x.m)
    k, m = term(x.k), term(x.m)
    return (["Rule: c_ij = k·a_ij + m·b_ij", f"k = {trig_text(x.k)},  m = {trig_text(x.m)}"]
            + block("k·A + m·B", C)
            + each_element(C, lambda i, j: f"{k}·{term(x.A[i, j])} + {m}·{term(x.B[i, j])}"),
            [("A", x.A), ("B", x.B), ("k·A + m·B", C)])


def op_each(x, divide=False):
    need_same_size(x, "This operation")
    if divide and any(tidy(e) == 0 for e in x.B):
        raise UserError("B has a zero element, and division by zero is not possible.")
    C = exact("m_each_divide" if divide else "m_each_product", x.A, x.B)
    s, name = (" / ", "A ⊘ B") if divide else ("·", "A ∘ B")
    return (["This is not the normal matrix " + ("division." if divide else "product."),
             f"Rule: c_ij = a_ij{s}b_ij"] + block(name, C)
            + each_element(C, lambda i, j: f"{term(x.A[i, j])}{s}{term(x.B[i, j])}"),
            [("A", x.A), ("B", x.B), (name, C)])


def op_dot(x):
    A, B = x.A, x.B
    vectors = 1 in A.shape and 1 in B.shape and len(A) == len(B)
    if not vectors:
        need_same_size(x, "The dot product")
    first, second = list(A), list(B)
    imaginary = any(tidy(e).has(sp.I) for e in first + second)
    left = [sp.conjugate(e) for e in first] if imaginary else first
    value = tidy(sum(a * b for a, b in zip(left, second)))
    lines = ["Rule: multiply matching elements, then add everything."]
    if imaginary:
        lines.append("Complex numbers: A is conjugated first.")
    if len(first) <= 9:
        lines += ["", "A • B = " + " + ".join(f"{term(a)}·{term(b)}"
                                              for a, b in zip(left, second))]
    lines += ["", f"A • B = {matrix_value(value)}"]
    a, b = (np.linalg.norm(plain(M)) for M in (A, B))
    lines += [f"Length of A = {number(a)}", f"Length of B = {number(b)}"]
    if not imaginary and a and b:
        angle = np.degrees(np.arccos(np.clip(float(sp.N(value)) / (a * b), -1, 1)))
        lines.append(f"Angle between A and B = {number(angle)}°")
        if value == 0:
            lines.append("They are perpendicular.")
    return lines, [("A", A), ("B", B)]


def op_cross(x):
    if 1 not in x.A.shape or 1 not in x.B.shape or len(x.A) != 3 or len(x.B) != 3:
        raise UserError("The cross product needs two vectors with 3 elements, such as\n1 2 3")
    a, b = list(x.A), list(x.B)
    C, work = [], []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        C.append(tidy(a[i] * b[j] - a[j] * b[i]))
        work.append(f"c{k + 1} = {term(a[i])}·{term(b[j])} - {term(a[j])}·{term(b[i])}"
                    f" = {trig_text(C[k])}")
    C = sp.ImmutableMatrix([C])
    lines = ["Rule: A × B is perpendicular to both A and B."] + block("A × B", C)
    lines += ["", "Step by step:"] + work
    lines += ["", "Length = area of the parallelogram:",
              f"|A × B| = {number(np.linalg.norm(plain(C)))}"]
    if any(np.abs(plain(M).imag).max() > 0 for M in (x.A, x.B)):
        return lines, [("A", x.A), ("B", x.B), ("A × B", C)]

    def more(ax):
        p, q = floats(a), floats(b)
        ax.plot(*np.array([p, p + q, q]).T, color="#777", ls="--", lw=1)
    # a column is typed with one number per line
    drag = [move_arrow(n, v, join=" " if M.rows == 1 else "\n")
            for n, v, M in (("A", a, x.A), ("B", b, x.B))]
    return lines, [], arrows([("A", None, a, INK.BLUE), ("B", None, b, INK.ORANGE),
                              ("A × B", None, list(C), INK.GREEN)],
                             "The cross product is perpendicular to both vectors", more, drag)


def op_kronecker(x):
    rows, cols = x.A.rows * x.B.rows, x.A.cols * x.B.cols
    if max(rows, cols) > 16:
        raise UserError(f"The result would be {rows}×{cols}. The largest size is 16×16.")
    C = exact("m_kronecker", x.A, x.B)
    return (["Rule: each element of A is multiplied by the whole matrix B.",
             f"Size: {rows}×{cols}"] + block("A ⊗ B", C),
            [("A", x.A), ("B", x.B), ("A ⊗ B", C)])


def op_direct_sum(x):
    C = sp.ImmutableMatrix(sp.diag(x.A, x.B))
    return (["Rule: A and B on the diagonal, and zeros elsewhere."] + block("A ⊕ B", C),
            [("A", x.A), ("B", x.B), ("A ⊕ B", C)])


def op_join(x, below=False):
    word = "columns" if below else "rows"
    if (x.A.cols != x.B.cols) if below else (x.A.rows != x.B.rows):
        raise UserError(f"A and B need the same number of {word}.\n"
                        f"Now A is {matrix_size(x.A)} and B is {matrix_size(x.B)}.")
    C = x.A.col_join(x.B) if below else x.A.row_join(x.B)
    name = "A above B" if below else "[A | B]"
    return ["Rule: " + ("B goes below A." if below else "B goes to the right of A.")] \
        + block(name, C), [("A", x.A), ("B", x.B), (name, C)]


def op_commutator(x):
    need_square(x.A)
    need_same_size(x, "A·B - B·A")
    AB, BA, C = exact("m_commutator", x.A, x.B)
    zero = same(C, sp.zeros(*C.shape))
    return (["It shows if the order of multiplication matters."] + block("A·B", AB)
            + block("B·A", BA) + block("A·B - B·A", C)
            + ["", "A and B commute: A·B = B·A ✓" if zero else "A·B and B·A are different."],
            [("A·B", AB), ("B·A", BA), ("A·B - B·A", C)])


def op_solve(x):
    if x.A.rows != x.B.rows:
        raise UserError("A·X = B needs the same number of rows in A and B.\n"
                        f"Now A has {x.A.rows} rows and B has {x.B.rows}.")
    R, solvable, *rest = exact("m_system", x.A, x.B)
    lines = ["Row reduction of [A | B] gives the answer."] + block("Reduced [A | B]", R)
    if not solvable:
        return lines + ["", "The last nonzero row says 0 = 1, so there is no solution."], \
            [("A", x.A), ("B", x.B), ("Reduced [A | B]", R)]
    X, free = rest
    if free:
        lines += ["", "There are infinitely many solutions."] + block("One solution X", X)
        lines += ["", "Add any multiple of these vectors to a column of X:"]
        for k, v in enumerate(free):
            lines += block(f"v{k + 1}", v)
    else:
        lines += ["", "There is exactly one solution."] + block("X", X)
    return lines + check("A·X = B", x.A * X, x.B), [("A", x.A), ("B", x.B), ("X", X)]


# ----- operations with one matrix ---------------------------------------------
def op_scale(x, divide=False):
    if divide and x.k == 0:
        raise UserError("Division by zero is not possible.")
    C = exact("m_scale", x.A, 1 / x.k if divide else x.k)
    name, k = ("A / k", term(x.k)) if divide else ("k·A", term(x.k))
    return ([f"Rule: every element is {'divided' if divide else 'multiplied'} by "
             f"k = {trig_text(x.k)}"] + block(name, C)
            + each_element(C, lambda i, j: f"{term(x.A[i, j])} / {k}" if divide
                           else f"{k}·{term(x.A[i, j])}"),
            [("A", x.A), (name, C)])


def op_power(x):
    need_square(x.A, why="A power")
    if not x.k.is_Integer or abs(x.k) > 50:
        raise UserError("k must be a whole number from -50 to 50.")
    C = exact("m_power", x.A, x.k)
    if C == sp.nan:
        raise UserError("det(A) = 0, so A has no inverse and no negative powers.")
    k = int(x.k)
    rule = "A^0 is the identity matrix." if k == 0 else \
        "Rule: multiply A by itself.  A^3 = A·A·A" if k > 0 else \
        f"Rule: A^({k}) = (A⁻¹)^{-k}"
    return [rule] + block(f"A^({k})" if k < 0 else f"A^{k}", C), [("A", x.A), (f"A^{k}", C)]


def op_flip(x, conjugate=False):
    C = sp.ImmutableMatrix((x.A.H if conjugate else x.A.T).applyfunc(tidy))
    name = "Aᴴ" if conjugate else "Aᵀ"
    return (["Rule: rows become columns" + (", and i becomes -i." if conjugate else "."),
             f"Size: {matrix_size(x.A)} becomes {matrix_size(C)}"] + block(name, C),
            [("A", x.A), (name, C)])


def op_determinant(x):
    A = x.A
    need_square(A, why="The determinant")
    found = calc(("det", A))[0]
    det = sp.N(sp.sympify(complex(np.linalg.det(plain(A)))), 12) if found is None else found
    lines = []
    if A.rows == 2:
        a, b, c, d = (term(e) for e in A)
        lines = ["Rule: det(A) = a·d - b·c", f"det(A) = {a}·{d} - {b}·{c}"]
    elif A.rows > 2 and found is not None:
        lines = ["Rule: go along row 1. Multiply each element by the determinant that is "
                 "left without its row and column. The signs are + - + - ..."]
        minors = calc(*[("det", A.minor_submatrix(0, j)) for j in range(A.cols)])
        if None not in minors:
            lines += [""] + [f"{'-' if j % 2 else '+'} {term(A[0, j])}·{term(minors[j])}"
                             for j in range(A.cols)]
    lines += ["", f"det(A) = {matrix_value(det)}", "",
              "det(A) = 0: A is singular, it has no inverse." if det == 0 else
              "det(A) is not 0: A has an inverse."]
    real = np.abs(plain(A).imag).max() == 0
    return lines, [], lambda fig: draw_matrix(fig, A, real, f"Matrix A ({matrix_size(A)})")


def op_inverse(x):
    A = x.A
    need_square(A, why="The inverse")
    found = exact("m_divide", sp.ImmutableMatrix(sp.eye(A.rows)), A, 0)
    if found == sp.nan:
        raise UserError("det(A) = 0, so A is singular.\nIt has no inverse.")
    C = found[0]
    lines = ["Rule: A⁻¹ = adj(A) / det(A)"]
    if A.rows < 4 and not C.has(sp.Float):
        det = tidy(A.det())
        lines += ["", f"det(A) = {matrix_value(det)}"] + block("adj(A)", tidy_all(C * det))
    return lines + block("A⁻¹", C) + check("A·A⁻¹ = I", A * C, sp.eye(A.rows)), \
        [("A", A), ("A⁻¹", C)]


def op_cofactors(x, adjugate=False):
    A = x.A
    need_square(A)
    minors = exact("m_minors", A)
    C = sp.ImmutableMatrix(A.rows, A.cols, lambda i, j: tidy((-1) ** (i + j) * minors[i, j]))
    lines = ["Minor M_ij: the determinant without row i and column j.",
             "Cofactor C_ij = (-1)^(i + j)·M_ij"] + block("Minors M", minors)
    lines += block("Cofactors C", C)
    if not adjugate:
        return lines, [("A", A), ("Minors", minors), ("Cofactors", C)]
    det = np.linalg.det(plain(A))
    return lines + block("adj(A) = Cᵀ", C.T) + check(
        "A·adj(A) = det(A)·I", A * C.T, det * np.eye(A.rows)), \
        [("A", A), ("Cofactors C", C), ("adj(A)", C.T)]


def op_trace(x):
    need_square(x.A, why="The trace")
    main = [x.A[k, k] for k in range(x.A.rows)]
    return ["Rule: add the elements of the main diagonal.", "",
            "tr(A) = " + " + ".join(term(e) for e in main),
            f"tr(A) = {matrix_value(tidy(sum(main)))}", "",
            "It is also the sum of the eigenvalues."], [("A", x.A)]


def op_sums(x):
    A = x.A
    rows = sp.ImmutableMatrix([tidy(sum(A.row(r))) for r in range(A.rows)])
    cols = sp.ImmutableMatrix([[tidy(sum(A.col(c))) for c in range(A.cols)]])
    total = tidy(sum(A))
    return (block("Sum of each row", rows)[1:] + block("Sum of each column", cols)
            + block("Average of each row", tidy_all(rows / A.cols))
            + block("Average of each column", tidy_all(cols / A.rows))
            + ["", f"Sum of all = {matrix_value(total)}",
               f"Average of all = {matrix_value(tidy(total / len(A)))}"],
            [("A", A), ("Sum of each row", rows), ("Sum of each column", cols)])


def op_norms(x):
    A = plain(x.A)
    sizes = np.linalg.svd(A, compute_uv=False)
    lines = ["A norm measures the size of a matrix.", "",
             "Frobenius: √(sum of |a_ij|²)", f"  = {number(np.linalg.norm(A))}",
             "1-norm: largest column sum of |a_ij|", f"  = {number(np.abs(A).sum(0).max())}",
             "∞-norm: largest row sum of |a_ij|", f"  = {number(np.abs(A).sum(1).max())}",
             "2-norm: largest singular value", f"  = {number(sizes[0])}",
             "Largest |a_ij|", f"  = {number(np.abs(A).max())}", ""]
    if sizes[-1] > 1e-12 * sizes[0]:
        lines += [f"Condition number = {number(sizes[0] / sizes[-1])}",
                  "A large number means that small errors grow a lot."]
    else:
        lines.append("Condition number = ∞")
    return lines, [("A", x.A)]


def op_parts(x):
    need_square(x.A)
    S, K = (tidy_all((x.A + s * x.A.T) / 2) for s in (1, -1))
    return (["Rule: S = (A + Aᵀ)/2  and  K = (A - Aᵀ)/2"] + block("Symmetric part S", S)
            + block("Skew-symmetric part K", K) + check("S + K = A", S + K, x.A),
            [("A", x.A), ("S", S), ("K", K)])


# ----- rows, eigenvalues and decompositions -----------------------------------
def op_reduce(x, full=False):
    R, rank, *steps = exact("m_rows", x.A, int(full))
    lines = ["Goal: each row starts farther to the right"
             + (", with a leading 1 that is alone in its column." if full else ".")]
    if steps and (x.A.rows < 5 or len(steps) < 9):
        lines += ["", "Step by step:"]
        for kind, i, j, factor, M in steps:
            a, b = f"R{i + 1}", f"R{j + 1}"
            text = term(factor)
            minus = trig_text(-factor)
            lines += ["", f"{a} ↔ {b}" if kind == 0 else f"{a} → {a} / {text}" if kind == 1
                      else f"{a} → {a} + {'' if minus == '1' else minus + '·'}{b}"
                      if factor.is_negative
                      else f"{a} → {a} - {'' if text == '1' else text + '·'}{b}"]
            lines += matrix_rows(M)
    if not steps:
        lines += ["", "A already has this form."]
    name = "Reduced form" if full else "Row echelon form"
    return lines + block(name, R) + ["", f"Rank = {rank}  (rows that are not zero)"], \
        [("A", x.A), (name, R)]


def op_rank(x):
    R, rank, *_ = exact("m_rows", x.A, 0)
    most = min(x.A.shape)
    return (["Rule: count the rows that are not zero after row reduction."]
            + block("Row echelon form", R)
            + ["", f"Rank = {rank}", f"The largest possible rank here is {most}."
               + (" A has full rank." if rank == most else ""),
               f"Nullity = columns - rank = {x.A.cols - rank}"],
            [("A", x.A), ("Row echelon form", R)])


def op_spaces(x):
    columns, rows, null = exact("m_spaces", x.A)
    lines = []
    for title, vectors in (("Column space", columns), ("Row space", rows),
                           ("Null space (A·v = 0)", null)):
        lines += [f"{title}: dimension {len(vectors)}"]
        if not vectors:
            lines += ["Only the zero vector", ""]
        for v in vectors:
            lines += matrix_rows(v) + [""]
    return lines + [f"Rank + nullity = {len(columns)} + {len(null)} = {x.A.cols} columns"], \
        [("A", x.A)]


def find_eigen(A):
    """[(eigenvalue, times, [vectors])], exact or with decimals, and if it is certain."""
    found = calc(("m_eigen", A), seconds=10)[0]
    if found not in (None, sp.nan):
        return [(v, int(n), list(vectors)) for v, n, *vectors in found], True
    values, vectors = np.linalg.eig(plain(A))
    gaps = [abs(p - q) for k, p in enumerate(values) for q in values[:k]]
    sure = min(gaps, default=1) > 1e-4 * max(np.abs(values))
    return [(decimals([v])[0], 1, [decimals(vectors[:, k:k + 1])])
            for k, v in enumerate(values)], sure


def op_polynomial(x):
    need_square(x.A, why="The characteristic polynomial")
    lam = sp.Symbol("λ")
    A = x.A
    c, M = [sp.Integer(1)], sp.eye(A.rows)          # the Faddeev-LeVerrier method
    for k in range(1, A.rows + 1):
        AM = (A * M).applyfunc(tidy)
        c.append(tidy(-AM.trace() / k))
        M = AM + c[-1] * sp.eye(A.rows)
    p = sum(v * lam ** (A.rows - k) for k, v in enumerate(c))
    factors = sp.factor(p)
    lines = ["Rule: p(λ) = det(λ·I - A)", "", f"p(λ) = {trig_text(p)}"]
    if factors != p and not factors.is_Add:
        lines.append(f"     = {trig_text(factors)}")
    values = np.linalg.eigvals(plain(A))
    lines += ["", "The zeros of p are the eigenvalues:"]
    lines += [f"  λ = {matrix_value(v)}" for v, n, _ in find_eigen(A)[0] for _ in range(n)]
    real = all(e.is_real for e in c)
    return lines, [("A", A)], (lambda fig: draw_polynomial(fig, c, values)) if real else None


def op_eigen(x):
    need_square(x.A, why="Finding eigenvalues")
    found, sure = find_eigen(x.A)
    lines = ["Rule: A·v = λ·v", "A only stretches the vector v by the factor λ."]
    for value, times, vectors in found:
        lines += ["", f"λ = {matrix_value(value)}" + (f"   ({times} times)" if times > 1 else "")]
        for v in vectors:
            lines += ["v ="] + matrix_rows(v)
    good = all(same(x.A * v, value * v) for value, _, vectors in found for v in vectors)
    lines += ["", "Check:  A·v = λ·v " + ("✓" if good else "✗")]
    if not sure:
        lines.append("Some eigenvalues are almost equal, so their vectors are not certain.")
    A = plain(x.A)
    flat = A.shape == (2, 2) and np.abs(A.imag).max() == 0
    return lines, [("A", x.A)], (lambda fig: draw_eigen(fig, A.real, found)) if flat else None


def op_diagonalize(x):
    need_square(x.A, why="Diagonalization")
    found, sure = find_eigen(x.A)
    vectors = [v for _, _, vs in found for v in vs]
    lines = ["Rule: A = P·D·P⁻¹", "P: eigenvectors as columns.  D: eigenvalues."]
    if len(vectors) < x.A.rows:
        return lines + ["", f"A has only {len(vectors)} independent eigenvectors, but it needs "
                        f"{x.A.rows}.", "A is not diagonalizable."], [("A", x.A)]
    if not sure:
        raise UserError("Some eigenvalues are almost equal.\nIt is not certain that "
                        "this matrix is diagonalizable.")
    P = sp.ImmutableMatrix(sp.Matrix.hstack(*vectors))
    D = sp.ImmutableMatrix(sp.diag(*[v for v, _, vs in found for _ in vs]))
    p = plain(P)
    return lines + block("P", P) + block("D", D) + check(
        "P·D·P⁻¹ = A", p @ plain(D) @ np.linalg.inv(p), x.A), [("A", x.A), ("P", P), ("D", D)]


def op_lu(x):
    P, L, U = exact("m_lu", x.A)
    lines = ["Rule: P·A = L·U", "L: lower triangular, with ones on the diagonal.",
             "U: upper triangular.  P: swaps of rows."]
    if P == sp.eye(P.rows):
        lines.append("Here P = I, so A = L·U.")
    else:
        lines += block("P", P)
    return lines + block("L", L) + block("U", U) + check("P·A = L·U", P * x.A, L * U), \
        [("A", x.A), ("L", L), ("U", U)]


def op_qr(x):
    if not any(tidy(e) != 0 for e in x.A):
        raise UserError("The zero matrix has no QR decomposition here.")
    Q, R = exact("m_qr", x.A)
    return (["Rule: A = Q·R", "Q: perpendicular columns of length 1 (Gram-Schmidt).",
             "R: upper triangular."] + block("Q", Q) + block("R", R)
            + check("Q·R = A", plain(Q) @ plain(R), x.A), [("A", x.A), ("Q", Q), ("R", R)])


def op_cholesky(x):
    need_square(x.A, why="The Cholesky decomposition")
    a = plain(x.A)
    if not same(a, a.conj().T):
        raise UserError("The Cholesky decomposition needs a symmetric matrix\n"
                        "(or a Hermitian one).")
    values = np.linalg.eigvalsh(a)
    if values[0] <= 1e-10 * abs(values).max():
        raise UserError("The Cholesky decomposition needs a positive definite matrix.\n"
                        f"The smallest eigenvalue here is {values[0]:.4g}")
    L = exact("m_cholesky", x.A)
    return (["Rule: A = L·Lᴴ", "L: lower triangular. For real numbers Lᴴ = Lᵀ."]
            + block("L", L) + check("L·Lᴴ = A", plain(L) @ plain(L).conj().T, x.A),
            [("A", x.A), ("L", L)])


def op_svd(x):
    a = plain(x.A)
    U, sizes, V = np.linalg.svd(a)
    S = np.zeros(a.shape)
    np.fill_diagonal(S, np.where(sizes < 1e-13 * max(sizes[0], 1e-300), 0, sizes))
    return (["Rule: A = U·Σ·Vᴴ", "U and V: orthogonal (unitary).",
             "Σ: the singular values on the diagonal."] + block("U", decimals(U))
            + block("Σ", decimals(S)) + block("Vᴴ", decimals(V))
            + check("U·Σ·Vᴴ = A", U @ S @ V, a),
            [("A", x.A), ("U", decimals(U)), ("Σ", decimals(S)), ("Vᴴ", decimals(V))])


def op_pinv(x):
    a, name = plain(x.A), "A⁺"
    found = calc(("m_pinv", x.A), seconds=10)[0]
    C = decimals(np.linalg.pinv(a)) if found is None else found
    return (["It works for every matrix, also if there is no inverse.",
             "If A has an inverse, then A⁺ = A⁻¹."] + block(name, C)
            + check("A·A⁺·A = A", a @ plain(C) @ a, a), [("A", x.A), (name, C)])


def op_root(x):
    from scipy.linalg import sqrtm
    need_square(x.A, why="The square root")
    a = plain(x.A)
    C = np.asarray(sqrtm(a))
    if not np.isfinite(C).all() or not same(C @ C, a):
        raise UserError("No square root was found for this matrix.")
    C = decimals(C)
    return ["Rule: X·X = A"] + block("X", C) + check("X·X = A", plain(C) @ plain(C), a), \
        [("A", x.A), ("X", C)]


def op_exponential(x):
    from scipy.linalg import expm
    need_square(x.A, why="The exponential")
    a = plain(x.A)
    if np.linalg.norm(a) > 300:
        raise UserError("The elements are too large for e^A.")
    value = decimals(expm(a))
    lines = ["Rule: e^A = I + A + A²/2! + A³/3! + ..."]
    found = calc(("m_exp", x.A), seconds=8)[0] if x.A.rows < 4 else None
    if found is not None and same(found, value) and \
            max(len(trig_text(e)) for e in found) <= 16:
        lines += block("e^A", found) + ["", "In decimals:"] + matrix_rows(value)
    else:
        lines += block("e^A", value)
    return lines, [("A", x.A), ("e^A", value)]


# name: (needed boxes, function, example for A, example for B)
OPERATIONS = {
    "Operations with two matrices": {
        "Addition:  A + B": ("AB", op_add),
        "Subtraction:  A - B": ("AB", lambda x: op_add(x, -1)),
        "Multiplication:  A·B": ("AB", op_multiply),
        "Multiplication:  B·A": ("AB", lambda x: op_multiply(x, True)),
        "Division:  A / B = A·B⁻¹": ("AB", op_divide),
        "Left division:  A \\ B = A⁻¹·B": ("AB", lambda x: op_divide(x, True)),
        "Linear combination:  k·A + m·B": ("ABkm", op_combine),
        "Element by element product:  A ∘ B": ("AB", op_each),
        "Element by element division:  A ⊘ B": ("AB", lambda x: op_each(x, True)),
        "Dot product:  A • B": ("AB", op_dot, "1 2 3", "4 -5 6"),
        "Cross product:  A × B": ("AB", op_cross, "1 2 3", "4 5 6"),
        "Kronecker product:  A ⊗ B": ("AB", op_kronecker),
        "Direct sum:  A ⊕ B": ("AB", op_direct_sum),
        "Join side by side:  [A | B]": ("AB", op_join),
        "Join top and bottom": ("AB", lambda x: op_join(x, True)),
        "Commutator:  A·B - B·A": ("AB", op_commutator),
        "Solve the system:  A·X = B": ("AB", op_solve, "1 1 1\n2 -1 1\n1 2 -1", "6\n3\n2"),
    },
    "Operations with one matrix": {
        "Multiply by a number:  k·A": ("Ak", op_scale),
        "Divide by a number:  A / k": ("Ak", lambda x: op_scale(x, True)),
        "Power:  A^k": ("Ak", op_power),
        "Transpose:  Aᵀ": ("A", op_flip, "1 2 3\n4 5 6"),
        "Conjugate transpose:  Aᴴ": ("A", lambda x: op_flip(x, True), "1+i 2\n3i 4-i"),
        "Determinant:  det(A)": ("A", op_determinant, "2 1 3\n0 4 1\n5 2 1"),
        "Inverse:  A⁻¹": ("A", op_inverse),
        "Minors and cofactors": ("A", op_cofactors, "2 1 3\n0 4 1\n5 2 1"),
        "Adjugate:  adj(A)": ("A", lambda x: op_cofactors(x, True), "2 1 3\n0 4 1\n5 2 1"),
        "Trace:  tr(A)": ("A", op_trace),
        "Rank": ("A", op_rank, "1 2 3\n4 5 6\n7 8 9"),
        "Sums and averages": ("A", op_sums, "1 2 3\n4 5 6"),
        "Norms and condition number": ("A", op_norms),
        "Symmetric and skew-symmetric parts": ("A", op_parts),
    },
    "Row reduction, eigenvalues, decompositions": {
        "Row echelon form (Gauss)": ("A", op_reduce, "1 2 -1 4\n2 1 1 7\n3 -1 2 5"),
        "Reduced row echelon form (Gauss-Jordan)": (
            "A", lambda x: op_reduce(x, True), "1 2 -1 4\n2 1 1 7\n3 -1 2 5"),
        "Column, row and null spaces": ("A", op_spaces, "1 2 3\n4 5 6\n7 8 9"),
        "Characteristic polynomial": ("A", op_polynomial, "2 1\n1 2"),
        "Eigenvalues and eigenvectors": ("A", op_eigen, "2 1\n1 2"),
        "Diagonalization:  A = P·D·P⁻¹": ("A", op_diagonalize, "4 1\n2 3"),
        "LU decomposition": ("A", op_lu, "2 1 1\n4 3 3\n8 7 9"),
        "QR decomposition": ("A", op_qr, "1 1\n1 0\n0 1"),
        "Cholesky decomposition": ("A", op_cholesky, "4 2\n2 3"),
        "Singular values:  A = U·Σ·Vᴴ": ("A", op_svd, "3 0\n4 5"),
        "Pseudoinverse:  A⁺": ("A", op_pinv, "1 2\n3 4\n5 6"),
        "Square root:  X·X = A": ("A", op_root, "5 4\n4 5"),
        "Exponential:  e^A": ("A", op_exponential, "0 1\n0 0"),
    },
}
ALL_OPERATIONS = {name: data for group in OPERATIONS.values() for name, data in group.items()}
MATRIX_GROUPS = {"Types of matrices": MATRIX_TOPICS,
                 **{name: list(group) for name, group in OPERATIONS.items()}}


def operation_example(name):
    """The example matrices A and B of one operation."""
    data = ALL_OPERATIONS[name]
    return (*data[2:], *("1 2\n3 4", "5 6\n7 8")[len(data) - 2:])


def solve_operation(name, texts):
    """texts: {"A": text, "B": text, "k": text, "m": text}"""
    from types import SimpleNamespace
    needs, function, *_ = ALL_OPERATIONS[name]
    x = SimpleNamespace()
    for s in needs:
        if s in "km":
            if not texts.get(s, "").strip():
                raise UserError(f"Enter the number {s}.")
            M = read_matrix(texts[s])
            if len(M) != 1:
                raise UserError(f"{s} must be one number.")
            setattr(x, s, tidy(M[0]))
        else:
            try:
                setattr(x, s, read_matrix(texts.get(s, "")))
            except UserError as err:
                raise UserError(f"Matrix {s}:\n{err}") from None
    lines, panels, *own = function(x)
    head = [name, ""]
    for s in needs:
        if s in "AB":
            M = getattr(x, s)
            head += [f"{s} ({matrix_size(M)}) ="] + matrix_rows(M) + [""]
    if own and own[0]:
        return head + lines, own[0]
    return head + lines, lambda fig: draw_panels(fig, panels)


# ----- operations: plots ------------------------------------------------------
def draw_panels(fig, panels):
    """One to four matrices as colored cells. The last one of three is the result."""
    layout = {1: "a", 2: "a;b", 3: "ab;cc", 4: "ab;cd"}[len(panels)]
    axes = fig.subplot_mosaic(layout)
    for ax, (name, M) in zip(axes.values(), panels):
        real = np.abs(plain(M).imag).max() == 0
        draw_cells(ax, M, real, f"{name}   ({matrix_size(M)})", 1 if len(panels) == 1 else 0.72)
    note = "blue = positive, red = negative"
    if any(np.abs(plain(M).imag).max() > 0 for _, M in panels):
        note += "  (complex: color = size)"
    fig.supxlabel(note, fontsize=9)


def draw_polynomial(fig, c, values):
    """The characteristic polynomial, with its real zeros."""
    c = [float(sp.N(e)) for e in c]
    real = np.sort(values.real[np.abs(values.imag) < 1e-6 * max(1, np.abs(values).max())])
    around = real if len(real) else values.real
    wide = max(np.ptp(around), 0.6 * np.abs(values).max(), 1) * 0.4
    t = np.linspace(around.min() - wide, around.max() + wide, 500)
    ax = fig.subplots()
    ax.plot(t, np.polyval(c, t), color=INK.BLUE, lw=2)
    ax.plot(real, 0 * real, "o", color=INK.RED, ms=8)
    for v in real:
        ax.annotate(f"{v:.4g}", (v, 0), (6, 8), textcoords="offset points", color=INK.RED)
    ax.axhline(0, color="#555", lw=0.8)
    ax.grid(True, alpha=0.3)
    ax.set(xlabel="λ", ylabel="p(λ)")
    ax.set_title("The zeros are the eigenvalues" if len(real) else
                 "No zeros: the eigenvalues are complex", fontsize=11)


def draw_eigen(fig, A, found):
    """What a real 2×2 matrix does to the unit circle, and the directions it keeps."""
    ax = fig.subplots()
    t = np.linspace(0, 2 * np.pi, 300)
    circle = np.array([np.cos(t), np.sin(t)])
    image = A @ circle
    ax.plot(*circle, color=INK.BLUE, lw=1.5, label="Unit circle")
    ax.plot(*image, color=INK.ORANGE, lw=2, label="After A")
    colors, kept = [INK.RED, INK.GREEN], 0
    for value, _, vectors in found:
        for v in vectors:
            v, number_ = plain(v).ravel(), complex(sp.N(value))
            if abs(number_.imag) > 1e-9 or np.abs(v.imag).max() > 1e-9:
                continue
            v = v.real / np.linalg.norm(v.real)
            color, kept = colors[kept % 2], kept + 1
            ax.annotate("", number_.real * v, (0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5))
            ax.plot(*np.array([-v, v]).T, color=color, ls=":", lw=1.5)
            ax.plot([], [], color=color, label=f"A·v = {number_.real:.4g}·v")
    ax.set_title("A keeps the direction of these vectors" if kept else
                 "A turns every direction: complex eigenvalues", fontsize=11)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.1)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="#555", lw=0.8), ax.axvline(0, color="#555", lw=0.8)
    ax.legend(fontsize=9)
