"""
The symbolic calculations of sympy. They run in a separate process, so that a slow one can
be stopped: calc((operation, value, value...)). The operations are in calc_task().
"""
import multiprocessing as mp
import pickle
import queue
import time

import sympy as sp

from .reading import RN, RX
from .numeric import without_abs


def apply_conditions(general, f, ics):
    """Finds the constants C1, C2... when dsolve cannot do it by itself."""
    var, out = f.args[0], []
    for s in general if isinstance(general, (list, tuple)) else [general]:
        if s.lhs != f:
            continue
        eqs = []
        for key, value in ics.items():
            if isinstance(key, sp.Subs):
                n = key.expr.derivative_count
                eqs.append(s.rhs.diff(var, n).subs(var, key.point[0]) - value)
            else:
                eqs.append(s.rhs.subs(var, key.args[0]) - value)
        consts = sorted(s.rhs.free_symbols - {var}, key=str)
        for c in sp.solve(eqs, consts, dict=True):
            out.append(sp.Eq(f, sp.simplify(s.rhs.subs(c))))
    if not out:
        raise ValueError("no constants found")
    return out


def _job(q, kind, data):
    """Runs in a separate process, so it can be stopped if it takes too long."""
    try:
        if kind == "solve":
            eqs, variables = [sp.sympify(s) for s in data[0]], sp.symbols(data[1])
            sols = sp.solve(eqs, list(variables), dict=True)
            q.put([{str(k): sp.srepr(v) for k, v in s.items()} for s in sols])
        else:
            eqs, funcs, ics = data
            eqs = [sp.sympify(s) for s in eqs]
            funcs = [sp.sympify(s) for s in funcs]
            ics = {sp.sympify(a): sp.sympify(b) for a, b in ics} or None
            one = len(eqs) == 1
            args = (eqs[0], funcs[0]) if one else (eqs, funcs)
            try:
                sols = sp.dsolve(*args, ics=ics)
            except Exception:
                if not (ics and one):
                    raise
                sols = apply_conditions(sp.dsolve(*args), funcs[0], ics)
            sols = sols if isinstance(sols, (list, tuple)) else [sols]
            q.put([sp.srepr(s) for s in sols])
    except Exception:
        q.put(None)


def symbolic(kind, data, seconds=15):
    """Returns the symbolic result, or None if it failed or timed out."""
    q = mp.Queue()
    p = mp.Process(target=_job, args=(q, kind, data), daemon=True)
    p.start()
    try:
        result = q.get(timeout=seconds)
    except queue.Empty:
        result = None
    if p.is_alive():
        p.terminate()
    p.join()
    return result


def solve_symbolic(eqs, variables):
    res = symbolic("solve", ([sp.srepr(e) for e in eqs],
                             [str(v) for v in variables]))
    if res is None:
        return None
    return [{sp.Symbol(k): sp.sympify(v) for k, v in s.items()} for s in res]


def calc_task(op, args):
    """One symbolic calculation. It runs inside a separate process."""
    f = args[0]
    if op in MATRIX_JOBS:                            # see Section 12
        return MATRIX_JOBS[op](*args)
    if op == "short":                               # the shortest equal form
        forms = [f]
        for change in (sp.simplify, sp.factor):
            try:
                forms.append(change(f))
            except Exception:
                pass
        return min(forms, key=sp.count_ops)
    if op == "integrate":
        limits = [sp.Tuple(*args[k:k + 3]) for k in range(1, len(args), 3)] or [RX]
        value = sp.integrate(f, *limits)
        if value.has(sp.Integral):
            value = sp.integrate(sp.simplify(f), *limits)
        return calc_task("short", [value])
    if op == "rank":
        return sp.Integer(f.rank(simplify=True))
    if op == "det":
        return calc_task("short", [f.det()])
    if op == "inverse":
        return sp.ImmutableMatrix(f.inv().applyfunc(sp.simplify)) \
            if sp.simplify(f.det()) != 0 else sp.nan
    if op == "diagonalizable":
        return sp.true if f.is_diagonalizable() else sp.false
    if op == "eigenvalues":
        return sp.Tuple(*[sp.simplify(v) for v, k in f.eigenvals().items()
                          for _ in range(k)])
    if op == "simple":
        return without_abs(calc_task("short", [f]), args[1:])
    if op == "region":                              # over a path, surface or volume
        limits = args[1:]
        short = without_abs(calc_task("short", [without_abs(f, limits)]), limits)
        try:
            value = calc_task("integrate", [short, *[a for lim in reversed(limits)
                                                     for a in lim]])
        except Exception:
            value = sp.nan
        if value.free_symbols or value.has(sp.Integral, sp.oo, sp.zoo, sp.AccumBounds):
            value = sp.nan
        return sp.Tuple(short, value)
    if op == "limit":
        return sp.limit(f, RX, args[1], str(args[2]))
    if op == "solve":
        return sp.Tuple(*[r for r in sp.solve(f, RX) if r.is_number])
    if op == "taylor":
        center, n = args[1], int(args[2])
        out, g = [], f
        for k in range(n + 1):
            out.append(sp.simplify(g.subs(RX, center) / sp.factorial(k)))
            g = sp.diff(g, RX)
        if any(c.has(sp.nan, sp.zoo, sp.oo) for c in out):   # such as sin(x)/x at 0
            short = sp.series(f.subs(RX, RX + center), RX, 0, n + 3).removeO()
            c = sp.Poly(short, RX).all_coeffs()[::-1]
            out = (c + [sp.Integer(0)] * (n + 1))[:n + 1]
        return sp.Tuple(*out)
    if op == "sum":
        return calc_task("short", [sp.Sum(f, (RN, args[1], args[2])).doit()])
    if op == "converges":
        return sp.true if sp.Sum(f, (RN, args[1], sp.oo)).is_convergent() else sp.false
    if op == "methods":
        return sp.Tuple(*[sp.Symbol(m) for m in integral_methods(f)])
    raise ValueError(op)


def _calc_worker(q, tasks):
    for op, args in tasks:
        try:
            q.put(pickle.dumps(calc_task(op, pickle.loads(args))))
        except Exception:
            q.put(None)


def calc(*tasks, seconds=20):
    """
    Runs (operation, value, value...) tasks in a separate process, one by one.
    Returns one result per task: None if it failed or there was no time left.
    """
    q = mp.Queue()
    data = [(op, pickle.dumps([sp.sympify(a) for a in args])) for op, *args in tasks]
    p = mp.Process(target=_calc_worker, args=(q, data), daemon=True)
    p.start()
    out, end = [], time.monotonic() + seconds
    for _ in tasks:
        try:
            result = q.get(timeout=max(0.01, end - time.monotonic()))
        except queue.Empty:
            break
        out.append(None if result is None else pickle.loads(result))
    if p.is_alive():
        p.terminate()
    p.join()
    return out + [None] * (len(tasks) - len(out))


METHODS = {
    "PartsRule": "Integration by parts", "CyclicPartsRule": "Integration by parts",
    "URule": "Substitution (u)", "TrigSubstitutionRule": "Trigonometric substitution",
    "PowerRule": "Power rule", "AddRule": "Sum rule",
    "ConstantTimesRule": "Constant multiple", "ReciprocalRule": "∫ 1/x dx = ln|x|",
    "ExpRule": "Exponential rule", "RewriteRule": "Rewriting the integrand"}


def integral_methods(f):
    """Names of the integration methods, in the order they are used."""
    from sympy.integrals.manualintegrate import Rule, integral_steps
    out = []

    def walk(rule):
        name = type(rule).__name__
        if name == "AlternativeRule":
            return walk(rule.alternatives[0])
        if name in METHODS and METHODS[name] not in out:
            out.append(METHODS[name])
        for part in vars(rule).values():
            for r in part if isinstance(part, (list, tuple)) else [part]:
                if isinstance(r, Rule):
                    walk(r)
    walk(integral_steps(f, RX))
    return out


# ----- operations: the exact work, done in the separate process ---------------
def tidy(e):
    """The simplest form of one element."""
    if e.is_Rational:
        return e
    e = sp.expand(e, complex=True) if e.has(sp.I) else sp.expand(e)
    return e if e.is_Rational or sp.count_ops(e) < 3 else calc_task("short", [sp.radsimp(e)])


def tidy_all(M):
    return sp.ImmutableMatrix(M.applyfunc(tidy))


def row_steps(M, full):
    """
    Gaussian elimination. With full=True: Gauss-Jordan, up to the reduced form.
    Each step: (kind, row, other row, factor, matrix after the step)
    """
    M, steps, r = sp.Matrix(M), [], 0

    def save(kind, i, j, factor):
        steps.append(sp.Tuple(kind, i, j, factor, sp.ImmutableMatrix(M)))

    for c in range(M.cols):
        pivot = next((i for i in range(r, M.rows) if M[i, c] != 0), None)
        if pivot is None:
            continue
        if pivot != r:
            M.row_swap(r, pivot)
            save(0, r, pivot, 1)
        if full and M[r, c] != 1:
            factor = M[r, c]
            M[r, :] = tidy_all(M[r, :] / factor)
            save(1, r, r, factor)
        for i in range(0 if full else r + 1, M.rows):
            if i != r and M[i, c] != 0:
                factor = tidy(M[i, c] / M[r, c])
                M[i, :] = tidy_all(M[i, :] - factor * M[r, :])
                save(2, i, r, factor)
        r += 1
        if r == M.rows:
            break
    return sp.Tuple(sp.ImmutableMatrix(M), sp.Integer(r), *steps)


def exact_eigen(M):
    """(eigenvalue, how many times, eigenvectors...) for each one, or nan if too long."""
    simple = all(p.is_Rational for e in M for p in e.as_real_imag())
    if M.rows > 2 and not (M.is_upper or M.is_lower):
        t = sp.Symbol("t")
        if not simple:
            return sp.nan
        parts = sp.factor_list(M.charpoly(t).as_expr(), t)[1]
        if max(sp.degree(f, t) for f, _ in parts) > 2:
            return sp.nan
    out = []
    for value, times, vectors in M.eigenvects(simplify=True):
        nice = []
        for v in vectors:
            v = tidy_all(v)
            if all(e.is_Rational for e in v):       # no fractions in the vector
                v = v * sp.ilcm(*[e.q for e in v], 1)
            nice.append(sp.ImmutableMatrix(v))
        out.append(sp.Tuple(tidy(value), sp.Integer(times), *nice))
    return sp.Tuple(*out)


def exact_divide(A, B, left):
    """A·B⁻¹, or with left=1  A⁻¹·B. Also gives the inverse that was used."""
    inverse = calc_task("inverse", [A if left else B])
    if inverse == sp.nan:
        return sp.nan
    return sp.Tuple(inverse, tidy_all(inverse * B if left else A * inverse))


def exact_power(A, k):
    if k < 0:
        A, k = calc_task("inverse", [A]), -k
    return sp.nan if A == sp.nan else tidy_all(A ** int(k))


def exact_lu(A):
    L, U, swaps = A.LUdecomposition()
    P = sp.eye(A.rows).permute_rows(swaps)
    return sp.Tuple(*[tidy_all(M) for M in (P, L, U)])


def exact_spaces(A):
    """Bases of the column space, the row space and the null space."""
    R, rank, *_ = row_steps(A, True)
    pivots = [next(c for c in range(R.cols) if R[r, c] != 0) for r in range(rank)]
    return sp.Tuple(sp.Tuple(*[A[:, c] for c in pivots]),
                    sp.Tuple(*[R[r, :] for r in range(rank)]),
                    sp.Tuple(*null_vectors(R, pivots, A.cols)))


def null_vectors(R, pivots, n):
    """The solutions of R·x = 0: one vector for each column without a pivot."""
    out = []
    for free in [c for c in range(n) if c not in pivots]:
        v = sp.zeros(n, 1)
        v[free] = 1
        for r, c in enumerate(pivots):
            v[c] = -R[r, free]
        out.append(sp.ImmutableMatrix(v))
    return out


def exact_system(A, B):
    """A·X = B:  (reduced form of [A | B], solvable or not, one solution, free vectors)"""
    R, rank, *_ = row_steps(A.row_join(B), True)
    pivots = [next(c for c in range(R.cols) if R[r, c] != 0) for r in range(rank)]
    if any(c >= A.cols for c in pivots):
        return sp.Tuple(R, sp.false)
    X = sp.zeros(A.cols, B.cols)
    for r, c in enumerate(pivots):
        X[c, :] = R[r, A.cols:]
    return sp.Tuple(R, sp.true, sp.ImmutableMatrix(X),
                    sp.Tuple(*null_vectors(R, pivots, A.cols)))


MATRIX_JOBS = {
    "m_combine": lambda A, B, k, m: tidy_all(k * A + m * B),
    "m_scale": lambda A, k: tidy_all(A * k),
    "m_product": lambda A, B: tidy_all(A * B),
    "m_commutator": lambda A, B: sp.Tuple(tidy_all(A * B), tidy_all(B * A),
                                          tidy_all(A * B - B * A)),
    "m_divide": exact_divide,
    "m_each_product": lambda A, B: tidy_all(A.multiply_elementwise(B)),
    "m_each_divide": lambda A, B: tidy_all(
        sp.Matrix(A.rows, A.cols, lambda i, j: A[i, j] / B[i, j])),
    "m_kronecker": lambda A, B: tidy_all(sp.kronecker_product(A, B)),
    "m_power": exact_power,
    "m_rows": lambda A, full: row_steps(A, bool(full)),
    "m_eigen": exact_eigen,
    "m_minors": lambda A: tidy_all(sp.Matrix(
        A.rows, A.cols, lambda i, j: A.minor(i, j) if A.rows > 1 else 1)),
    "m_lu": exact_lu,
    "m_qr": lambda A: sp.Tuple(*[tidy_all(M) for M in A.QRdecomposition()]),
    "m_cholesky": lambda A: tidy_all(A.cholesky()),
    "m_pinv": lambda A: tidy_all(A.pinv()),
    "m_exp": lambda A: tidy_all(A.exp()),
    "m_spaces": exact_spaces,
    "m_system": exact_system,
}
