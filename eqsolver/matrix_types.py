"""The types of a matrix. A new type is a new entry in MATRIX_TYPES, with its test."""
import mpmath
import numpy as np
import sympy as sp

from .formatting import matrix_value
from .background import calc
from .matrix_tools import MATRIX_DIGITS, draw_matrix, matrix_rows, read_matrix


def near(X, Y):
    """True if two matrices (or a matrix and one number) are equal."""
    gap = np.abs(np.asarray(X - Y, dtype=object))
    size = 1 + max(abs(v) for v in np.asarray(X, dtype=object).ravel())
    return all(v < size * 1e-25 for v in gap.ravel())


def cells(m, keep):
    """The elements in the places (row, column) where keep is True."""
    return np.array([v for (r, c), v in np.ndenumerate(m.a) if keep(r, c)] or [0], object)


def eye(m):
    return np.array([[int(r == c) for c in range(m.n)] for r in range(m.n)], object)


def adjoint(m):
    """Aᴴ: transpose and change the sign of the imaginary parts."""
    return np.array([[v.conjugate() for v in row] for row in m.a.T], object)


def zeros_where(keep):
    """A test: all the elements in these places are zero."""
    return lambda m: m.square and near(cells(m, keep), 0)


def hermitian(m, sign=1):
    return m.square and near(m.a, sign * adjoint(m))


def eigen_signs(m):
    """The signs of the eigenvalues of a symmetric or Hermitian matrix."""
    values = mpmath.eighe(mpmath.matrix(m.a.tolist()), eigvals_only=True)
    limit = 1e-25 * (1 + max(abs(v) for v in values))
    return {0 if abs(v) < limit else 1 if v > 0 else -1 for v in values}


def invertible(m):
    values = mpmath.svd_c(mpmath.matrix(m.a.tolist()), compute_uv=False)
    return min(values) > 1e-25 * max(values)


def first_power(m, done, most):
    """The first k with done(Aᵏ), or 0."""
    power = m.a
    for k in range(1, most + 1):
        if done(power):
            return k
        power = power @ m.a
    return 0


def echelon(m, reduced=False):
    # the column of the first nonzero element in each row (or None)
    places = [next((c for c, v in enumerate(row) if abs(v) > 1e-25), None) for row in m.a]
    full = [p for p in places if p is not None]
    if places[:len(full)] != full or any(p >= q for p, q in zip(full, full[1:])):
        return False
    return not reduced or all(near(m.a[:, c], np.array(
        [int(r == k) for r in range(m.n)], object)) for k, c in enumerate(full))


def binary(m):
    return all(abs(v) < 1e-25 or abs(v - 1) < 1e-25 for v in m.a.ravel())


def stochastic(m):
    return m.square and m.real and all(v.real > -1e-25 for v in m.a.ravel()) \
        and near(m.a.sum(axis=1), 1)


def constant_lines(m, line):
    """True if the elements with the same line(row, column) are all equal."""
    first = {}
    return m.n > 1 and m.a.shape[1] > 1 and all(
        abs(first.setdefault(line(r, c), v) - v) < 1e-25 for (r, c), v in np.ndenumerate(m.a))


def dominant(m):
    size = np.abs(m.a)
    return m.square and m.n > 1 and all(
        2 * size[k, k] >= sum(size[k]) - 1e-25 for k in range(m.n))


def blocks(m):
    """True if the matrix splits into square blocks on the diagonal."""
    return m.square and any(
        near(m.a[:k, k:], 0) and near(m.a[k:, :k], 0) for k in range(1, m.n))


def orthogonal(m):
    return m.square and m.real and near(m.a @ m.a.T, eye(m))


# Each type: definition, condition, example, test, and the matrix that proves it
MATRIX_TYPES = {
    "Shape": {
        "Row": ("It has only one row.", "Size 1 × n", "1 2 3",
                lambda m: m.n == 1, None),
        "Column": ("It has only one column.", "Size m × 1", "1\n2\n3",
                   lambda m: m.a.shape[1] == 1, None),
        "Rectangular": ("The numbers of rows and columns are different.", "Size m × n, m ≠ n",
                        "1 2 3\n4 5 6", lambda m: not m.square, None),
        "Square": ("It has as many rows as columns.", "Size n × n", "1 2\n3 4",
                   lambda m: m.square, None)},
    "Zeros": {
        "Zero (null)": ("Every element is zero.", "a_ij = 0", "0 0\n0 0",
                        lambda m: near(m.a, 0), None),
        "Diagonal": ("Every element outside the main diagonal is zero.",
                     "a_ij = 0 for i ≠ j", "2 0 0\n0 5 0\n0 0 -1",
                     zeros_where(lambda r, c: r != c), None),
        "Scalar": ("A diagonal matrix with equal diagonal elements.", "A = k·I",
                   "3 0 0\n0 3 0\n0 0 3", lambda m: m.square and near(m.a, m.a[0, 0] * eye(m)),
                   None),
        "Identity": ("Ones on the diagonal and zeros elsewhere.", "A = I,  so A·B = B",
                     "1 0 0\n0 1 0\n0 0 1", lambda m: m.square and near(m.a, eye(m)), None),
        "Upper triangular": ("Every element below the diagonal is zero.",
                             "a_ij = 0 for i > j", "1 2 3\n0 4 5\n0 0 6",
                             zeros_where(lambda r, c: r > c), None),
        "Lower triangular": ("Every element above the diagonal is zero.",
                             "a_ij = 0 for i < j", "1 0 0\n2 3 0\n4 5 6",
                             zeros_where(lambda r, c: r < c), None),
        "Strictly triangular": (
            "A triangular matrix with zeros on the diagonal too.",
            "a_ij = 0 for i ≥ j  (or for i ≤ j)", "0 2 3\n0 0 4\n0 0 0",
            lambda m: zeros_where(lambda r, c: r >= c)(m) or
            zeros_where(lambda r, c: r <= c)(m), None),
        "Unit triangular": (
            "A triangular matrix with ones on the diagonal.", "a_ii = 1,  det(A) = 1",
            "1 2 3\n0 1 4\n0 0 1",
            lambda m: m.square and near(np.diag(m.a), 1) and (
                zeros_where(lambda r, c: r > c)(m) or zeros_where(lambda r, c: r < c)(m)),
            None),
        "Tridiagonal": ("Only the diagonal and its two neighbors may be nonzero.",
                        "a_ij = 0 for |i - j| > 1", "2 1 0 0\n1 2 1 0\n0 1 2 1\n0 0 1 2",
                        lambda m: m.n > 2 and zeros_where(lambda r, c: abs(r - c) > 1)(m), None),
        "Block diagonal": ("Square blocks on the diagonal and zeros elsewhere.",
                           "A = diag(A₁, A₂, ...)", "1 2 0\n3 4 0\n0 0 5", blocks, None),
        "Row echelon": ("Each row starts farther to the right than the row above. "
                        "Zero rows are at the bottom.", "The steps of Gaussian elimination",
                        "1 2 3 4\n0 5 6 7\n0 0 0 8", echelon, None),
        "Reduced row echelon": (
            "A row echelon matrix where each leading element is 1, alone in its column.",
            "The result of Gauss-Jordan elimination", "1 0 2 3\n0 1 4 5\n0 0 0 0",
            lambda m: echelon(m, True), None)},
    "Symmetry": {
        "Symmetric": ("It does not change when rows and columns are swapped.", "Aᵀ = A",
                      "1 2 3\n2 5 4\n3 4 6", lambda m: m.square and near(m.a, m.a.T), "Aᵀ"),
        "Skew-symmetric": ("The transpose has the opposite signs. The diagonal is zero.",
                           "Aᵀ = -A", "0 2 -1\n-2 0 4\n1 -4 0",
                           lambda m: m.square and near(m.a, -m.a.T), "Aᵀ"),
        "Hermitian": ("It is equal to its conjugate transpose Aᴴ.", "Aᴴ = A",
                      "2, 1+i\n1-i, 3", hermitian, "Aᴴ"),
        "Skew-Hermitian": ("The conjugate transpose has the opposite signs.", "Aᴴ = -A",
                           "i, 2+i\n-2+i, 3i", lambda m: hermitian(m, -1), "Aᴴ"),
        "Normal": ("It commutes with its conjugate transpose.", "A·Aᴴ = Aᴴ·A",
                   "1 -1\n1 1", lambda m: m.square and near(m.a @ adjoint(m), adjoint(m) @ m.a),
                   "A·Aᴴ"),
        "Toeplitz": ("Each diagonal from left to right has equal elements.",
                     "a_ij depends only on i - j", "1 2 3\n4 1 2\n5 4 1",
                     lambda m: constant_lines(m, lambda r, c: r - c), None),
        "Hankel": ("Each diagonal from right to left has equal elements.",
                   "a_ij depends only on i + j", "1 2 3\n2 3 4\n3 4 5",
                   lambda m: constant_lines(m, lambda r, c: r + c), None),
        "Circulant": ("Each row is the row above, moved one place to the right.",
                      "a_ij depends only on (j - i) mod n", "1 2 3\n3 1 2\n2 3 1",
                      lambda m: m.square and constant_lines(m, lambda r, c: (c - r) % m.n),
                      None)},
    "Determinant and eigenvalues": {
        "Singular": ("It has no inverse.", "det(A) = 0", "1 2\n2 4",
                     lambda m: m.square and not invertible(m), None),
        "Invertible (nonsingular)": ("It has an inverse.", "det(A) ≠ 0", "2 1\n5 3",
                                     lambda m: m.square and invertible(m), "A⁻¹"),
        "Positive definite": ("Hermitian, and all eigenvalues are positive.",
                              "xᴴ·A·x > 0 for x ≠ 0", "2 -1 0\n-1 2 -1\n0 -1 2",
                              lambda m: hermitian(m) and eigen_signs(m) == {1}, None),
        "Positive semidefinite": ("Hermitian, and no eigenvalue is negative.", "xᴴ·A·x ≥ 0",
                                  "1 1\n1 1",
                                  lambda m: hermitian(m) and -1 not in eigen_signs(m), None),
        "Negative definite": ("Hermitian, and all eigenvalues are negative.",
                              "xᴴ·A·x < 0 for x ≠ 0", "-2 1\n1 -3",
                              lambda m: hermitian(m) and eigen_signs(m) == {-1}, None),
        "Indefinite": ("Hermitian, with both positive and negative eigenvalues.",
                       "xᴴ·A·x can be positive or negative", "1 2\n2 1",
                       lambda m: hermitian(m) and {1, -1} <= eigen_signs(m), None),
        "Diagonalizable": ("It has n independent eigenvectors.", "A = P·D·P⁻¹", "4 1\n2 3",
                           lambda m: m.square and m.diagonalizable is True, None),
        "Defective": ("It has too few eigenvectors, so it is not diagonalizable.",
                      "Fewer than n independent eigenvectors", "2 1\n0 2",
                      lambda m: m.square and m.diagonalizable is False, None),
        "Diagonally dominant": (
            "In each row, the diagonal element is at least as large as the others together.",
            "|a_ii| ≥ Σ |a_ij|, j ≠ i", "4 1 -1\n2 5 1\n0 2 3", dominant, None)},
    "Products": {
        "Orthogonal": ("Its columns are perpendicular and have length 1.",
                       "A·Aᵀ = I,  A⁻¹ = Aᵀ", "3/5 -4/5\n4/5 3/5", orthogonal, "A·Aᵀ"),
        "Rotation": ("An orthogonal matrix that turns without mirroring.",
                     "A·Aᵀ = I and det(A) = 1", "cos(pi/6) -sin(pi/6)\nsin(pi/6) cos(pi/6)",
                     lambda m: orthogonal(m) and m.n > 1 and abs(
                         mpmath.det(mpmath.matrix(m.a.tolist())) - 1) < 1e-25,
                     "A·Aᵀ"),
        "Unitary": ("The complex form of an orthogonal matrix.", "A·Aᴴ = I,  A⁻¹ = Aᴴ",
                    "1/sqrt(2) i/sqrt(2)\ni/sqrt(2) 1/sqrt(2)",
                    lambda m: m.square and near(m.a @ adjoint(m), eye(m)), "A·Aᴴ"),
        "Idempotent": ("Multiplying it by itself changes nothing.", "A² = A",
                       "2 -2 -4\n-1 3 4\n1 -2 -3",
                       lambda m: m.square and near(m.a @ m.a, m.a), "A²"),
        "Involutory": ("It is its own inverse.", "A² = I", "3 -4\n2 -3",
                       lambda m: m.square and near(m.a @ m.a, eye(m)), "A²"),
        "Nilpotent": ("Some power of it is the zero matrix.", "Aᵏ = 0",
                      "5 -3 2\n15 -9 6\n10 -6 4",
                      lambda m: m.square and first_power(m, lambda p: near(p, 0), m.n), "A²"),
        "Periodic": ("Some power of it gives the matrix again.", "Aᵏ⁺¹ = A,  k is the period",
                     "0 -1\n1 0", lambda m: m.square and first_power(
                         m, lambda p: near(p @ m.a, m.a), 12), "A²")},
    "Special elements": {
        "Binary (Boolean)": ("Every element is 0 or 1.", "a_ij = 0 or 1", "1 0 1\n0 1 1",
                             binary, None),
        "Permutation": ("One 1 in each row and in each column. It reorders the rows.",
                        "P·Pᵀ = I", "0 1 0\n0 0 1\n1 0 0",
                        lambda m: m.square and binary(m) and near(m.a.sum(axis=0), 1)
                        and near(m.a.sum(axis=1), 1), "A·Aᵀ"),
        "Stochastic (Markov)": ("Probabilities: no negative elements, and each row adds to 1.",
                                "a_ij ≥ 0,  Σ a_ij = 1 in each row",
                                "0.9 0.1 0\n0.2 0.7 0.1\n0 0.3 0.7", stochastic, None),
        "Doubly stochastic": ("Each row and each column adds to 1.",
                              "a_ij ≥ 0,  rows and columns add to 1",
                              "1/2 1/4 1/4\n1/4 1/2 1/4\n1/4 1/4 1/2",
                              lambda m: stochastic(m) and near(m.a.sum(axis=0), 1), None),
        "Vandermonde": ("Each row has the powers of one number.", "a_ij = x_i^(j - 1)",
                        "1 2 4\n1 3 9\n1 5 25",
                        lambda m: m.a.shape[1] > 2 and all(
                            abs(row[k] - row[1] ** k) < 1e-20 * (1 + abs(row[k]))
                            for row in m.a for k in range(len(row))), None),
        "Hilbert": ("Unit fractions. Its inverse has very large elements.",
                    "a_ij = 1/(i + j - 1)", "1 1/2 1/3\n1/2 1/3 1/4\n1/3 1/4 1/5",
                    lambda m: m.square and m.n > 1 and all(
                        abs(v * (r + c + 1) - 1) < 1e-25 for (r, c), v in np.ndenumerate(m.a)),
                    None)},
}
ALL_TYPES = {name: data for group in MATRIX_TYPES.values() for name, data in group.items()}
ANY_MATRIX = "All types of my matrix"
MATRIX_TOPICS = [ANY_MATRIX, *ALL_TYPES]


class TestedMatrix:
    def __init__(self, M, diagonalizable):
        self.a = np.empty(M.shape, object)
        for r in range(M.rows):
            for c in range(M.cols):
                parts = sp.N(M[r, c], MATRIX_DIGITS).as_real_imag()
                self.a[r, c] = mpmath.mpc(*[mpmath.mpf(str(p)) for p in parts])
        self.n, self.square = M.rows, M.rows == M.cols
        self.real = all(abs(v.imag) < 1e-25 for v in self.a.ravel())
        self.diagonalizable = diagonalizable


def article(name):
    person = name.startswith(("Hermitian", "Toeplitz", "Hankel", "Hilbert", "Vandermonde"))
    return ("an " if name[0] in "AEIO" else "a ") + (
        name if person else name[0].lower() + name[1:])


def solve_matrix(topic, text):
    """Shows one type of matrix, or all the types of the typed matrix."""
    M = read_matrix(text)
    square = M.rows == M.cols
    tasks = [("rank", M)]
    if square:
        tasks += [("det", M), ("inverse", M), ("diagonalizable", M), ("eigenvalues", M)]
    done = calc(*tasks, seconds=12) + [None] * 4
    rank, det, inverse, diagonal, eigen = done[:5]
    if square and diagonal is None:             # different eigenvalues are enough
        values = np.linalg.eigvals(np.array(M.evalf(20), complex))
        gaps = [abs(p - q) for k, p in enumerate(values) for q in values[:k]]
        diagonal = True if not gaps or min(gaps) > 1e-4 * max(abs(values)) else None
    with mpmath.workdps(MATRIX_DIGITS):
        m = TestedMatrix(M, None if diagonal is None else bool(diagonal))
        found = {name: data[3](m) for name, data in ALL_TYPES.items()}
    size = f"{M.rows}×{M.cols}"
    lines = []
    if topic in ALL_TYPES:
        definition, condition, _, _, proof = ALL_TYPES[topic]
        lines = [f"{topic} matrix", "", definition, f"Condition: {condition}", ""]
    lines += [f"A ({size}) ="] + matrix_rows(M) + [""]
    if topic in ALL_TYPES:
        good = found[topic]
        if proof and (square or proof in ("Aᵀ", "Aᴴ")):
            P = {"Aᵀ": lambda: M.T, "Aᴴ": lambda: M.H, "A²": lambda: M * M,
                 "A·Aᵀ": lambda: M * M.T, "A·Aᴴ": lambda: M * M.H,
                 "A⁻¹": lambda: inverse}[proof]()
            if P is not None and P != sp.nan:
                lines += [f"{proof} ="] + matrix_rows(P.applyfunc(sp.expand)) + [""]
        if topic in ("Diagonalizable", "Defective") and square and diagonal is None:
            lines += ["There was no time to test this.", ""]
        else:
            lines += [f"This is {article(topic)} matrix ✓" if good
                      else f"This is not {article(topic)} matrix ✗"]
            if good and topic == "Nilpotent":
                lines.append(f"The first zero power is k = {good}.")
            if good and topic == "Periodic":
                lines.append(f"The period is k = {good}.")
            lines.append("")
    lines.append("All types of this matrix:")
    for group, names in MATRIX_TYPES.items():
        have = [name for name in names if found[name]]
        if have:
            lines.append(f"{group}:")
            lines += [f"  ✓ {name}" for name in have]
    lines += ["", "Properties:"]
    if rank is None:
        rank = np.linalg.matrix_rank(np.array(M.evalf(), complex))
    lines.append(f"Rank = {rank}")
    if square:
        plain = np.array(M.evalf(20), complex)
        lines.append(f"Trace = {matrix_value(sum(M[k, k] for k in range(M.rows)))}")
        lines.append("det(A) = " + matrix_value(sp.sympify(np.linalg.det(plain))
                                                if det is None else det))
        if eigen is None:
            eigen = [sp.sympify(complex(v)) for v in np.linalg.eigvals(plain)]
        lines.append("Eigenvalues:")
        lines += [f"  λ = {matrix_value(v)}" for v in eigen]
        if found["Singular"]:
            lines.append("There is no inverse, because det(A) = 0.")
        elif inverse is not None and inverse != sp.nan and topic != "Invertible (nonsingular)":
            lines += ["A⁻¹ ="] + matrix_rows(inverse)
    if topic not in ALL_TYPES or ALL_TYPES[topic][4] != "Aᵀ":
        lines += ["Aᵀ ="] + matrix_rows(M.T)
    title = f"{topic} matrix" if topic in ALL_TYPES and found[topic] else f"Matrix A ({size})"
    return lines, lambda fig: draw_matrix(fig, M, m.real, title)
