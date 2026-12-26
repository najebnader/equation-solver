"""
Numerical analysis: roots, interpolation, integrals, differential equations.
A new topic is a function nu_... and an entry in NUMERICAL.
"""
import numpy as np
import sympy as sp

from .formatting import calc_text, digits_text, geo_text, number, signed, table
from .reading import (
    RX, RY, read_between, read_count, read_function, read_interval, read_list, read_num,
    same_length, UserError)
from .numeric import derive, real_f
from .plotting import COLORS, INK, break_jumps, nice_ylim, plain_axes
from .calculus import definite
from .matrix_tools import decimals, matrix_rows, need_square, plain, read_matrix


def real_value(e, *variables):
    """A function that gives a float, or a clear message where it is undefined."""
    f = real_f(e, *variables)

    def g(*args):
        v = float(f(*args))
        if not np.isfinite(v):
            place = ", ".join(number(a) for a in args)
            raise UserError(f"{calc_text(e)}\nhas no real value at {place}.")
        return v
    return g


MOST_STEPS = 200


def find_between(f, a, b, tol, line=False):
    """
    A root between a and b, where the signs are different. x is the middle (bisection), or
    with line=True the place where the line through both ends is zero (false position).
    """
    rows, fa, fb = [], f(a), f(b)
    if fa * fb > 0:
        raise UserError("f(a) and f(b) need opposite signs.\n"
                        f"Now f({number(a)}) = {number(fa)}\nand f({number(b)}) = {number(fb)}.")
    if fa == 0 or fb == 0:
        return [(1, a, b, a if fa == 0 else b)]
    while len(rows) < MOST_STEPS:
        c = b - fb * (b - a) / (fb - fa) if line else (a + b) / 2
        fc = f(c)
        rows.append((len(rows) + 1, a, b, c))
        near = len(rows) > 1 and abs(c - rows[-2][3]) < tol if line else (b - a) / 2 < tol
        if fc == 0 or near:
            break
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return rows


def find_newton(f, d, x0, tol):
    rows = []
    while len(rows) < MOST_STEPS:
        fx = f(x0)
        slope = 1 if fx == 0 else d(x0)
        if slope == 0:
            raise UserError(f"The slope is 0 at x = {number(x0)}, so Newton's method stops.\n"
                            "Try another start.")
        new = x0 - fx / slope
        rows.append((len(rows) + 1, x0, fx, new))
        if abs(new - x0) < tol:
            break
        if abs(new) > 1e12:
            raise UserError("Newton's method goes to infinity. Try another start.")
        x0 = new
    return rows


def find_secant(f, a, b, tol):
    rows, fa, fb = [], f(a), f(b)
    while len(rows) < MOST_STEPS and fb != 0:
        if fa == fb:
            raise UserError("The secant line is horizontal, so the method stops.\n"
                            "Try other start values.")
        c = b - fb * (b - a) / (fb - fa)
        if abs(c) > 1e12:
            raise UserError("The secant method goes to infinity. Try other start values.")
        rows.append((len(rows) + 1, a, b, c))
        a, fa, b, fb = b, fb, c, f(c)
        if abs(b - a) < tol:
            break
    return rows or [(1, a, b, b)]


def root_lines(e, rows, tol, f):
    """The result of a root method, tested in the equation."""
    if len(rows) >= MOST_STEPS:
        return ["", f"The method did not finish after {MOST_STEPS} steps.",
                "Try other start values or another method."], False
    r = rows[-1][-1]
    size = abs(f(r))
    near = [abs(float(v)) for v in real_f(e)(r + np.array([-1, 1]) * max(1e-3, 10 * tol))
            if np.isfinite(v)]
    good = size < 1e-9 or size <= max(near, default=0) * 0.5
    digits = min(10, max(3, int(-np.log10(tol)) + 1 + len(str(int(abs(r))))))
    out = ["", "Solution:" if good else "Last value:",
           f"x ≈ {digits_text(r, digits)}   ({len(rows)} step"
           + "s" * (len(rows) > 1) + ")", f"Check: f(x) = {f(r):.3g}"]
    if not good:
        out += ["This is not a solution: f jumps to infinity here."]
    return out, good


def plot_root(e, rows, title, lines_of=None):
    """The function near the root, and the steps of the method."""
    def plot(fig):
        a, b = fig.subplots(2, 1, height_ratios=(3, 2))
        r = rows[-1][-1]
        points = np.array([row[1:] for row in rows[:6]], float)
        near = points[:, [0, -1]] if lines_of else points
        wide = max(np.abs(near - r).max() * 1.2, 0.5)
        xs = np.linspace(r - wide, r + wide, 1500)
        ys = break_jumps(real_f(e)(xs))
        a.plot(xs, ys, color=INK.BLUE, lw=2, label="f(x)")
        a.axhline(0, color="#555", lw=0.8)
        if lines_of:
            for k, row in enumerate(rows[:4]):
                a.plot(*lines_of(row), color=INK.ORANGE, lw=1.3, marker=".",
                       label="Steps" if k == 0 else None)
        else:
            guesses = [row[-1] for row in rows[:8]]
            a.plot(guesses, np.zeros(len(guesses)), "|", color=INK.ORANGE, ms=18, mew=2,
                   label="Steps")
        a.plot(r, 0, "o", color=INK.RED, ms=8, label=f"x = {r:.6g}")
        a.grid(True, alpha=0.3), a.legend(fontsize=9)
        a.set_title(title, fontsize=11)
        nice_ylim(a, [ys])
        error_plot(b, {"": [row[-1] for row in rows]}, r)
    return plot


def error_plot(ax, runs, exact):
    """How fast the error gets smaller, with a logarithmic axis."""
    for (name, values), color in zip(runs.items(), COLORS * 2):
        errors = np.abs(np.array(values, float) - exact)
        k = np.arange(1, len(errors) + 1)
        keep = errors > 0
        ax.semilogy(k[keep], errors[keep], "o-", color=color, ms=4, label=name or None)
    ax.set(xlabel="Step", ylabel="Error")
    ax.grid(True, alpha=0.3)
    if any(runs):
        ax.legend(fontsize=9)


def nu_bracket(line, name, rule):
    def solve(t):
        e, tol = read_function(t["f"]), read_between(t["tol"], "Tolerance", 1e-15, 1)
        a, b = (float(v) for v in read_interval(t))
        f = real_value(e)
        rows = find_between(f, a, b, tol, line)
        lines = [f"Solve f(x) = 0:  {calc_text(e)} = 0", "", *rule, "",
                 f"f({number(a)}) = {number(f(a))}", f"f({number(b)}) = {number(f(b))}",
                 "The signs are different, so there is a root between." if f(a) * f(b) < 0 else
                 "One end is already a root.", ""]
        lines += table(["n", "a", "b", "x"], [list(r) for r in rows], 7)
        return lines + root_lines(e, rows, tol, f)[0], plot_root(e, rows, name)
    return solve


def nu_newton(t):
    e, x0, tol = read_function(t["f"]), read_num(t["x0"], "Start x₀"), read_between(t["tol"], "Tolerance", 1e-15, 1)
    d = derive(e)
    f = real_value(e)
    rows = find_newton(f, real_value(d), x0, tol)
    lines = [f"Solve f(x) = 0:  {calc_text(e)} = 0", "",
             "Rule: x_new = x - f(x)/f'(x)", f"f'(x) = {calc_text(d)}", "", "First step:",
             f"x₁ = {number(x0)} - {signed(rows[0][2])}/{signed(real_value(d)(x0))}"
             if rows[0][2] else "x₀ is already a root.", f"  = {number(rows[0][3])}", ""]
    lines += table(["n", "x", "f(x)", "x_new"], [list(r) for r in rows], 7)
    return lines + root_lines(e, rows, tol, f)[0], plot_root(
        e, rows, "Newton's method: follow the tangent to the axis",
        lambda r: ([r[1], r[1], r[3]], [0, r[2], 0]))


def nu_secant(t):
    e, tol = read_function(t["f"]), read_between(t["tol"], "Tolerance", 1e-15, 1)
    a, b = read_num(t["a"], "x₀"), read_num(t["b"], "x₁")
    if a == b:
        raise UserError("The two start values must be different.")
    f = real_value(e)
    rows = find_secant(f, a, b, tol)
    lines = [f"Solve f(x) = 0:  {calc_text(e)} = 0", "", "Rule: a line through the last two points",
             "x_new = x₁ - f(x₁)·(x₁ - x₀)/(f(x₁) - f(x₀))", ""]
    lines += table(["n", "x₀", "x₁", "x_new"], [list(r) for r in rows], 7)
    return lines + root_lines(e, rows, tol, f)[0], plot_root(
        e, rows, "Secant method", lambda r: ([r[1], r[2], r[3]], [f(r[1]), f(r[2]), 0]))


def nu_fixed(t):
    e, x0, tol = read_function(t["g"], "g(x)"), read_num(t["x0"], "Start x₀"), read_between(t["tol"], "Tolerance", 1e-15, 1)
    g, start, rows = real_value(e), x0, []
    while len(rows) < MOST_STEPS:
        new = g(x0)
        rows.append((len(rows) + 1, x0, new))
        if abs(new) > 1e12:
            raise UserError("The values go to infinity.\nWrite the equation as x = g(x) "
                            "in another way.")
        if abs(new - x0) < tol:
            break
        x0 = new
    r = rows[-1][-1]
    lines = [f"Solve x = g(x):  x = {calc_text(e)}", "", "Rule: x_new = g(x)",
             "It works when |g'(x)| < 1 near the solution.", ""]
    lines += table(["n", "x", "g(x)"], [list(q) for q in rows], 8)
    if len(rows) >= MOST_STEPS:
        lines += ["", f"No solution after {MOST_STEPS} steps.",
                  "Write the equation as x = g(x) in another way."]
    else:
        slope = float(real_f(derive(e))(r))
        lines += ["", "Solution:", f"x ≈ {number(r)}   ({len(rows)} steps)",
                  f"Check: g(x) - x = {g(r) - r:.3g}", f"g'(x) = {number(slope)}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "y", "Cobweb: go up to g(x), then across to the line y = x")
        path = np.array([start] + [q[2] for q in rows[:40]])
        low, high = path.min(), path.max()
        pad = max(0.25 * (high - low), 0.3)
        xs = np.linspace(low - pad, high + pad, 1000)
        ax.plot(xs, real_f(e)(xs), color=INK.BLUE, lw=2, label="g(x)")
        ax.plot(xs, xs, color=INK.GREEN, lw=1.5, label="y = x")
        wx = np.repeat(path, 2)[:-1]
        wy = np.concatenate([[path[0]], np.repeat(path[1:], 2)])
        ax.plot(wx, wy, color=INK.ORANGE, lw=1.2, label="Steps")
        ax.plot(r, r, "o", color=INK.RED)
        ax.set_ylim(low - pad, high + pad), ax.legend(fontsize=9)
    return lines, plot


def nu_compare(t):
    from scipy.optimize import brentq
    e, tol = read_function(t["f"]), read_between(t["tol"], "Tolerance", 1e-15, 1)
    a, b = (float(v) for v in read_interval(t))
    f, d = real_value(e), real_value(derive(e))
    runs, rows, notes = {}, [], []
    for name, find in (("Bisection", lambda: find_between(f, a, b, tol)),
                       ("False position", lambda: find_between(f, a, b, tol, line=True)),
                       ("Secant", lambda: find_secant(f, a, b, tol)),
                       ("Newton", lambda: find_newton(f, d, (a + b) / 2, tol))):
        try:
            steps = find()
        except UserError as err:
            if name == "Bisection":
                raise
            notes.append(f"{name}: {str(err).splitlines()[0]}")
            continue
        done = len(steps) < MOST_STEPS
        rows.append([name, len(steps) if done else "too many", steps[-1][-1]])
        runs[name] = [s[-1] for s in steps]
    exact = a if f(a) == 0 else b if f(b) == 0 else brentq(f, a, b, xtol=1e-15, rtol=1e-14)
    lines = [f"Solve f(x) = 0:  {calc_text(e)} = 0", f"Tolerance = {tol:g}", ""]
    lines += table(["method", "steps", "x"], rows, 9) + notes
    lines += ["", f"Accurate root: x = {number(exact)}", f"Check: f(x) = {f(exact):.3g}", "",
              "Bisection is slow but always works. Newton starts from the middle and is the "
              "fastest near the root."]

    def plot(fig):
        error_plot(fig.add_subplot(111), runs, exact)
        fig.axes[0].set_title("The error after each step", fontsize=11)
    return lines, plot


def nu_system(t):
    f, g = (read_function(t[k], label, (RX, RY)) for k, label in (("f", "f(x, y)"),
                                                                  ("g", "g(x, y)")))
    p, tol = np.array([read_num(t["x0"], "x₀"), read_num(t["y0"], "y₀")]), read_between(t["tol"], "Tolerance", 1e-15, 1)
    J = [[derive(q, v) for v in (RX, RY)] for q in (f, g)]
    F, D = [real_value(q, RX, RY) for q in (f, g)], [[real_value(q, RX, RY) for q in r] for r in J]
    rows, path = [], [p]
    while len(rows) < 100:
        value = np.array([q(*p) for q in F])
        jac = np.array([[q(*p) for q in r] for r in D])
        if abs(np.linalg.det(jac)) < 1e-14 * max(1, np.abs(jac).max()) ** 2:
            if np.abs(value).max() < 1e-12:
                break
            raise UserError("det(J) = 0 at this point, so the method stops.\nTry another start.")
        new = p - np.linalg.solve(jac, value)
        rows.append([len(rows) + 1, *new, np.abs(value).max()])
        path.append(new)
        step, p = np.abs(new - p).max(), new
        if step < tol:
            break
        if np.abs(p).max() > 1e12:
            raise UserError("The method goes to infinity. Try another start.")
    good = np.abs([q(*p) for q in F]).max() < 1e-6
    lines = ["Solve both equations:", f"{calc_text(f)} = 0", f"{calc_text(g)} = 0", "",
             "Rule: (x, y)_new = (x, y) - J⁻¹·F", "J =",
             f"[ {calc_text(J[0][0])}   {calc_text(J[0][1])} ]",
             f"[ {calc_text(J[1][0])}   {calc_text(J[1][1])} ]", ""]
    lines += table(["n", "x", "y", "|F| before"], rows, 7)
    lines += ["", "Solution:", f"x ≈ {number(p[0])}", f"y ≈ {number(p[1])}",
              f"Check: f = {F[0](*p):.3g},  g = {F[1](*p):.3g}"] if good else \
        ["", "The method did not find a solution. Try another start."]

    def plot(fig):
        ax = plain_axes(fig, "x", "y", "A solution is where the two curves meet")
        way = np.array(path)
        mid, wide = way[-1], max(1.5, 1.3 * np.abs(way[-4:] - way[-1]).max(),
                                 min(10, 1.3 * np.abs(way - way[-1]).max()))
        X, Y = np.meshgrid(*[np.linspace(m - wide, m + wide, 300) for m in mid])
        for q, color, name in ((f, INK.BLUE, "f = 0"), (g, INK.ORANGE, "g = 0")):
            Z = real_f(q, RX, RY)(X, Y)
            if np.nanmin(Z) < 0 < np.nanmax(Z):
                ax.contour(X, Y, Z, [0], colors=color, linewidths=2)
            ax.plot([], [], color=color, label=name)
        ax.plot(*way.T, "o--", color=INK.GREEN, ms=4, lw=1, label="Steps")
        ax.plot(*mid, "o", color=INK.RED, ms=9, label="Solution" if good else "Last point")
        ax.set(xlim=(mid[0] - wide, mid[0] + wide), ylim=(mid[1] - wide, mid[1] + wide))
        ax.legend(fontsize=9)
    return lines, plot


# ----- interpolation -----------------------------------------------------------------
def read_points(t, least=2, most=12):
    """Points as exact numbers, sorted by x."""
    xs, ys = read_list(t["data"], "x", least), read_list(t["data2"], "y", least)
    same_length(xs, ys)
    if len(xs) > most:
        raise UserError(f"Use at most {most} points here.")
    if len(set(xs)) < len(xs):
        raise UserError("Two points have the same x. Every x must be different.")
    order = np.argsort(xs)
    return xs[order], ys[order]


def fraction(v):
    return sp.Rational(repr(float(v))).limit_denominator(10 ** 9)


def plot_points(xs, ys, f, at, value, title):
    def plot(fig):
        ax = plain_axes(fig, "x", "y", title)
        low, high = min(xs.min(), at), max(xs.max(), at)
        pad = 0.05 * (high - low)
        u = np.linspace(low - pad, high + pad, 800)
        ax.plot(u, f(u), color=INK.BLUE, lw=2, label="Curve")
        ax.plot(xs, ys, "o", color=INK.ORANGE, ms=8, label="Points")
        ax.plot(at, value, "D", color=INK.RED, ms=8, label=f"({at:.4g}, {value:.5g})")
        ax.legend(fontsize=9)
    return plot


def outside(xs, at):
    return ["", "Careful: this x is outside the points (extrapolation)."] \
        if at < xs.min() or at > xs.max() else []


def nu_lagrange(t):
    xs, ys = read_points(t)
    at = read_num(t["x"], "x")
    X, Y, u = [fraction(v) for v in xs], [fraction(v) for v in ys], fraction(at)
    lines, total = ["Rule: P(x) = Σ y_i·L_i(x)", "L_i(x) = product of (x - x_j)/(x_i - x_j)", "",
                    f"At x = {number(at)}:"], 0
    for i, xi in enumerate(X):
        weight = sp.prod([(u - xj) / (xi - xj) for j, xj in enumerate(X) if j != i])
        total += weight * Y[i]
        lines.append(f"L{i} = {number(weight)},   y{i}·L{i} = {number(weight * Y[i])}")
    p = sp.expand(sp.interpolate(list(zip(X, Y)), RX))
    lines += ["", f"P({number(at)}) = {number(total)}", "", "The polynomial:",
              f"P(x) = {poly_text(p)}"] + outside(xs, at)
    f = real_f(p)
    return lines, plot_points(xs, ys, f, at, float(total), "Lagrange interpolation")


def poly_text(p):
    """Short decimals if the fractions are long."""
    text = calc_text(p)
    return text if len(text) < 60 else calc_text(sp.N(p, 6))


def nu_divided(t):
    xs, ys = read_points(t)
    at = read_num(t["x"], "x")
    X, columns = [fraction(v) for v in xs], [[fraction(v) for v in ys]]
    n = len(X)
    for k in range(1, n):
        last = columns[-1]
        columns.append([(last[i + 1] - last[i]) / (X[i + k] - X[i]) for i in range(n - k)])
    lines = ["Rule: f[x_i ... x_j] = (right - left)/(x_j - x_i)", "", "Divided differences:"]
    lines += table(["x", "y"] + [f"D{k}" for k in range(1, min(n, 5))],
                   [[float(X[i])] + [float(columns[k][i]) if i < n - k else ""
                                     for k in range(min(n, 5))] for i in range(n)], 4)
    form = [number(columns[0][0])]
    p, product = sp.Integer(0), sp.Integer(1)
    for k in range(n):
        p += columns[k][0] * product
        product *= RX - X[k]
        if k:
            form.append(f"{signed(columns[k][0])}·" + "".join(
                f"(x - {signed(v)})" if v else "x" for v in X[:k]))
    p = sp.expand(p)
    value = float(p.subs(RX, fraction(at)))
    lines += ["", "Newton's form:", "P(x) = " + "\n  + ".join(form), "", "Expanded:",
              f"P(x) = {poly_text(p)}", "", f"P({number(at)}) = {number(value)}"]
    return "\n".join(lines + outside(xs, at)).split("\n"), plot_points(
        xs, ys, real_f(p), at, value, "Newton interpolation")


def nu_spline(t):
    from scipy.interpolate import CubicSpline
    xs, ys = read_points(t, 3, 50)
    at = read_num(t["x"], "x")
    s = CubicSpline(xs, ys, bc_type="natural")
    value = float(s(at))
    k = int(np.clip(np.searchsorted(xs, at, "right") - 1, 0, len(xs) - 2))
    lines = ["A cubic between each two points. The slope and the curvature have no jumps.",
             "Natural spline: S'' = 0 at both ends.", "",
             "S(x) = a + b·u + c·u² + d·u³,  u = x - x_i", ""]
    lines += table(["x_i", "a", "b", "c", "d"], [[x0, *c[::-1]] for x0, c in zip(xs, s.c.T)], 4)
    a, b, c, d = s.c[::-1, k]
    lines += ["", f"x = {number(at)} belongs to piece {k + 1}:", f"u = {number(at - xs[k])}",
              f"S = {number(a)} + {signed(b)}·u + {signed(c)}·u² + {signed(d)}·u³",
              f"S({number(at)}) = {number(value)}"]
    return lines + outside(xs, at), plot_points(xs, ys, s, at, value, "Natural cubic spline")


def nu_least(t):
    xs, ys = read_list(t["data"], "x", 2), read_list(t["data2"], "y", 2)
    same_length(xs, ys)
    n = read_count(t["n"], "Degree", 2, 1, 8)
    if len(set(xs)) <= n:
        raise UserError(f"Degree {n} needs at least {n + 1} different x values.")
    fit = np.polynomial.Polynomial.fit(xs, ys, n)
    c = fit.convert().coef
    c = np.where(np.abs(c) < 1e-12 * max(1, np.abs(ys).max()), 0, c)
    c = np.concatenate([c, np.zeros(n + 1 - len(c))])
    left, total = ((ys - fit(xs)) ** 2).sum(), ((ys - ys.mean()) ** 2).sum()
    lines = ["Rule: make Σ (y - P(x))² as small as possible.", "", "Normal equations: (Xᵀ·X)·c = Xᵀ·y"]
    if n < 4:
        V = np.vander(xs, n + 1, increasing=True)
        lines += table([f"c{k}" for k in range(n + 1)] + ["="],
                       [list(r) + [v] for r, v in zip(V.T @ V, V.T @ ys)], 6)
    terms = [f"{number(v)}" + ("" if k == 0 else "·x" if k == 1 else f"·x^{k}")
             for k, v in enumerate(c)]
    text = geo_text(" + ".join(terms).replace("+ -", "- "))
    lines += ["", "Result:", f"P(x) = {text}", "", f"Sum of squared errors = {number(left)}"]
    if total > 0:
        lines.append(f"R² = {number(1 - left / total)}")

    def plot(fig):
        ax = plain_axes(fig, "x", "y", f"Least squares, degree {n}")
        u = np.linspace(xs.min(), xs.max(), 500)
        ax.vlines(xs, ys, fit(xs), color="#999", lw=1, label="Errors")
        ax.plot(u, fit(u), color=INK.RED, lw=2, label="P(x)")
        ax.plot(xs, ys, "o", color=INK.BLUE, label="Data"), ax.legend(fontsize=9)
    return lines, plot


# ----- derivatives and integrals -------------------------------------------------------
def nu_derivative(t):
    e, x0, h = read_function(t["f"]), read_num(t["x"], "x"), read_between(t["h"], "h", 0, 1e6)
    f = real_value(e)
    exact = float(real_f(derive(e))(x0))
    a, b, c = f(x0 - h), f(x0), f(x0 + h)
    first = [("Forward", "(f(x+h) - f(x))/h", (c - b) / h),
             ("Backward", "(f(x) - f(x-h))/h", (b - a) / h),
             ("Central", "(f(x+h) - f(x-h))/(2h)", (c - a) / (2 * h)),
             ("Five points", "(f(x-2h) - 8f(x-h) + 8f(x+h) - f(x+2h))/(12h)",
              (f(x0 - 2 * h) - 8 * a + 8 * c - f(x0 + 2 * h)) / (12 * h))]
    lines = [f"f(x) = {calc_text(e)}", f"f(x - h) = f({number(x0 - h)}) = {number(a)}",
             f"f(x) = f({number(x0)}) = {number(b)}",
             f"f(x + h) = f({number(x0 + h)}) = {number(c)}", ""]
    for name, rule, value in first:
        lines += [f"{name}: {rule}", f"  = {number(value)}"
                  + (f"   error {abs(value - exact):.2g}" if np.isfinite(exact) else "")]
    lines += ["", f"Exact: f'({number(x0)}) = " + (number(exact) if np.isfinite(exact) else
                                                  "does not exist")]
    second = float(real_f(derive(derive(e)))(x0))
    lines += ["", "Second derivative:", "(f(x+h) - 2f(x) + f(x-h))/h²",
              f"  = {number((c - 2 * b + a) / h ** 2)}"]
    lines += [f"Exact: f''({number(x0)}) = {number(second)}"] if np.isfinite(second) else []

    def plot(fig):
        ax = plain_axes(fig, "x", "y", "The slope of the lines is close to f'(x)")
        xs = np.linspace(x0 - 3 * h, x0 + 3 * h, 800)
        ys = real_f(e)(xs)
        ax.plot(xs, ys, color=INK.BLUE, lw=2, label="f(x)")
        for (name, _, m), color in zip(first[:3], (INK.ORANGE, INK.GREEN, INK.RED)):
            ax.plot(xs, b + m * (xs - x0), color=color, lw=1.3, ls="--", label=name)
        ax.plot([x0 - h, x0, x0 + h], [a, b, c], "o", color=INK.RED)
        nice_ylim(ax, [ys], include_zero=False), ax.legend(fontsize=9)
    return lines, plot


def nu_integral(method):
    def solve(t):
        e = read_function(t["f"])
        a, b = (float(v) for v in read_interval(t))
        n = read_count(t["n"], "n", 6, 1, 10000)
        need = {"Simpson 1/3": 2, "Simpson 3/8": 3}.get(method, 1)
        if n % need:
            raise UserError(f"{method} needs n to be a multiple of {need}.")
        h = (b - a) / n
        xs = a + h * (np.arange(n) + 0.5) if method == "Midpoint" else np.linspace(a, b, n + 1)
        ys = real_f(e)(xs)
        if not np.isfinite(ys).all():
            raise UserError(f"f has no value at x = {number(xs[~np.isfinite(ys)][0])}.")
        k = np.arange(len(xs))
        ends = (k == 0) | (k == n)
        weights, front, rule = {
            "Trapezoid": (np.where(ends, 1, 2), h / 2, "h/2 · (y₀ + 2y₁ + 2y₂ + ... + y_n)"),
            "Simpson 1/3": (np.where(ends, 1, np.where(k % 2, 4, 2)), h / 3,
                            "h/3 · (y₀ + 4y₁ + 2y₂ + 4y₃ + ... + y_n)"),
            "Simpson 3/8": (np.where(ends, 1, np.where(k % 3, 3, 2)), 3 * h / 8,
                            "3h/8 · (y₀ + 3y₁ + 3y₂ + 2y₃ + ... + y_n)"),
            "Midpoint": (np.ones(len(xs)), h, "h · (sum of f at the middle of each strip)"),
        }[method]
        value = front * (weights * ys).sum()
        exact, _ = definite(e, a, b)
        lines = [f"∫ {calc_text(e)} dx", f"from {number(a)} to {number(b)}", "",
                 f"h = (b - a)/n = {number(h)}", f"Rule: {rule}", ""]
        lines += table(["i", "x", "f(x)", "weight"],
                       [[int(i), x0, y0, int(w)] for i, x0, y0, w in zip(k, xs, ys, weights)], 7)
        lines += ["", f"Sum of weight·f(x) = {number((weights * ys).sum())}",
                  f"Integral ≈ {number(front)}·{signed((weights * ys).sum())}",
                  f"  = {number(value)}"]
        if exact is not None:
            lines += ["", f"Accurate value = {number(exact)}", f"Error = {abs(value - exact):.3g}"]

        def plot(fig):
            ax = plain_axes(fig, "x", "y", f"{method} rule:  ≈ {value:.7g}")
            u = np.linspace(a, b, 1000)
            if method == "Midpoint":
                ax.bar(xs, ys, h, color=INK.ORANGE, alpha=0.3, edgecolor=INK.ORANGE)
            elif n <= 200:
                size = {"Simpson 1/3": 2, "Simpson 3/8": 3}.get(method, 1)
                for i in range(0, n, size):
                    part = slice(i, i + size + 1)
                    v = np.linspace(xs[i], xs[i + size], 2 if size == 1 else 30)
                    p = np.polyfit(xs[part] - xs[i], ys[part], size)
                    ax.fill_between(v, 0, np.polyval(p, v - xs[i]), color=INK.ORANGE, alpha=0.3,
                                    edgecolor=INK.ORANGE)
            ax.plot(u, real_f(e)(u), color=INK.BLUE, lw=2)
            if n <= 60:
                ax.plot(xs, ys, "o", color=INK.RED, ms=5)
            ax.axhline(0, color="#555", lw=0.8)
        return lines, plot
    return solve


def nu_romberg(t):
    e, m = read_function(t["f"]), read_count(t["n"], "Rows", 5, 2, 12)
    a, b = (float(v) for v in read_interval(t))
    f, R = real_value(e), []
    for i in range(m):
        xs = np.linspace(a, b, 2 ** i + 1)
        ys = np.array([f(v) for v in (xs if i == 0 else xs[1::2])])
        h = (b - a) / 2 ** i
        row = [h / 2 * ys.sum() if i == 0 else R[-1][0] / 2 + h * ys.sum()]
        for j in range(1, i + 1):
            row.append(row[-1] + (row[-1] - R[-1][j - 1]) / (4 ** j - 1))
        R.append(row)
    exact, _ = definite(e, a, b)
    value = R[-1][-1]
    lines = [f"∫ {calc_text(e)} dx", f"from {number(a)} to {number(b)}", "",
             "Column 1: trapezoid rule with 1, 2, 4, 8 ... strips.",
             "Next columns: R + (R - R above)/(4^j - 1)", ""]
    for i, row in enumerate(R):
        lines.append(f"{2 ** i} strips:")
        lines.append("  " + "  ".join(map(digits_text, row)))
    lines += ["", f"Integral ≈ {number(value)}"]
    if exact is not None:
        lines += [f"Accurate value = {number(exact)}", f"Error = {abs(value - exact):.3g}"]

    def plot(fig):
        ax = plain_axes(fig, "Row", "Error", "Romberg is much faster than the trapezoid rule")
        true = value if exact is None else exact
        for values, color, name in (([r[0] for r in R], INK.ORANGE, "Trapezoid"),
                                    ([r[-1] for r in R], INK.BLUE, "Romberg")):
            ax.semilogy(range(1, m + 1), np.maximum(np.abs(np.array(values) - true), 1e-17),
                        "o-", color=color, label=name)
        ax.legend(fontsize=9)
    return lines, plot


def nu_gauss(t):
    e, n = read_function(t["f"]), read_count(t["n"], "Points", 3, 1, 50)
    a, b = (float(v) for v in read_interval(t))
    u, w = np.polynomial.legendre.leggauss(n)
    xs, f = (a + b) / 2 + (b - a) / 2 * u, real_value(e)
    ys = np.array([f(v) for v in xs])
    value = (b - a) / 2 * (w * ys).sum()
    exact, _ = definite(e, a, b)
    lines = [f"∫ {calc_text(e)} dx", f"from {number(a)} to {number(b)}", "",
             "Rule: (b - a)/2 · Σ w·f(x)", "x = (a + b)/2 + (b - a)/2·u",
             f"Exact for polynomials up to degree {2 * n - 1}.", ""]
    lines += table(["u", "w", "x", "f(x)"], [list(r) for r in zip(u, w, xs, ys)], 6)
    lines += ["", f"Integral ≈ {number((b - a) / 2)}·{signed((w * ys).sum())}",
              f"  = {number(value)}"]
    if exact is not None:
        lines += ["", f"Accurate value = {number(exact)}", f"Error = {abs(value - exact):.3g}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "y", f"Gauss-Legendre with {n} points:  ≈ {value:.7g}")
        v = np.linspace(a, b, 1000)
        q = real_f(e)(v)
        ax.plot(v, q, color=INK.BLUE, lw=2)
        ax.fill_between(v, 0, q, color=INK.BLUE, alpha=0.15)
        ax.vlines(xs, 0, ys, color=INK.RED, lw=1), ax.plot(xs, ys, "o", color=INK.RED)
    return lines, plot


# ----- differential equations --------------------------------------------------------------
ODE_STEPS = {
    "Euler": (["y_new = y + h·f(x, y)"], lambda f, x0, y0, h: y0 + h * f(x0, y0)),
    "Heun": (["k₁ = f(x, y),  k₂ = f(x + h, y + h·k₁)", "y_new = y + h·(k₁ + k₂)/2"],
             lambda f, x0, y0, h: y0 + h / 2 * (f(x0, y0) + f(x0 + h, y0 + h * f(x0, y0)))),
    "Runge-Kutta 4": (["k₁ = f(x, y)", "k₂ = f(x + h/2, y + h·k₁/2)",
                       "k₃ = f(x + h/2, y + h·k₂/2)", "k₄ = f(x + h, y + h·k₃)",
                       "y_new = y + h·(k₁ + 2k₂ + 2k₃ + k₄)/6"], None),
}


def rk4_step(f, x0, y0, h):
    k1 = f(x0, y0)
    k2 = f(x0 + h / 2, y0 + h * k1 / 2)
    k3 = f(x0 + h / 2, y0 + h * k2 / 2)
    k4 = f(x0 + h, y0 + h * k3)
    return y0 + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def nu_ode(method):
    def solve(t):
        from scipy.integrate import solve_ivp
        e = read_function(t["f"], "f(x, y)", (RX, RY))
        x0, y0, end = (read_num(t[k], label) for k, label in (("x0", "x₀"), ("y0", "y₀"),
                                                              ("b", "End x")))
        n = read_count(t["n"], "Steps", 10, 1, 5000)
        if x0 == end:
            raise UserError("The end must be different from the start x₀.")
        f, h = real_value(e, RX, RY), (end - x0) / n
        rule, step = ODE_STEPS[method]
        step = step or rk4_step
        xs, ys = x0 + h * np.arange(n + 1), [y0]
        for v in xs[:-1]:
            ys.append(step(f, v, ys[-1], h))
            if abs(ys[-1]) > 1e15:
                raise UserError(f"The solution goes to infinity near x = {number(v + h)}.")
        g = real_f(e, RX, RY)
        try:
            run = solve_ivp(lambda u, v: np.atleast_1d(g(u, v[0])), (x0, end), [y0],
                            rtol=1e-10, atol=1e-12, dense_output=True, max_step=abs(end - x0) / 20)
            fine = run.sol if run.success and np.isfinite(run.y).all() else None
        except Exception:
            fine = None
        lines = [f"Solve y' = {calc_text(e)}", f"y({number(x0)}) = {number(y0)}", "",
                 f"h = {number(h)}", "Rule:", *rule, ""]
        if fine:
            true = fine(xs)[0]
            lines += table(["x", "y", "error"], [[a, b, f"{abs(b - c):.2g}"] for a, b, c in
                                                 zip(xs, ys, true)], 8)
        else:
            lines += table(["x", "y"], [[a, b] for a, b in zip(xs, ys)], 8)
        lines += ["", f"y({number(end)}) ≈ {number(ys[-1])}"]
        lines.append(f"Accurate value = {number(true[-1])}" if fine else
                     "Careful: no accurate solution reaches this x. It may go to infinity before.")

        def plot(fig):
            ax = plain_axes(fig, "x", "y", f"{method} method with {n} steps")
            if fine:
                u = np.linspace(x0, end, 500)
                ax.plot(u, fine(u)[0], color=INK.BLUE, lw=2, label="Accurate solution")
            ax.plot(xs, ys, "o-", color=INK.RED, lw=1.3, ms=4 if n < 60 else 0, label=method)
            ax.legend(fontsize=9)
        return lines, plot
    return solve


# ----- linear systems by iteration ------------------------------------------------------------
def nu_iterate(seidel):
    def solve(t):
        A, tol = read_matrix(t["data"]), read_between(t["tol"], "Tolerance", 1e-15, 1)
        b = read_list(t["data2"], "b")
        a = plain(A)
        if np.abs(a.imag).max() > 0:
            raise UserError("Use real numbers here.")
        a, n = a.real, A.rows
        need_square(A, why="This method")
        same_length(b, a)
        if (np.diag(a) == 0).any():
            raise UserError("A diagonal element is 0. Change the order of the equations.")
        v, rows, runs = np.zeros(n), [], []
        while len(rows) < MOST_STEPS:
            new = v.copy()
            for i in range(n):
                use = new if seidel else v
                new[i] = (b[i] - a[i] @ use + a[i, i] * use[i]) / a[i, i]
            step = np.abs(new - v).max()
            v = new
            rows.append([len(rows) + 1, *v])
            runs.append(v)
            if step < tol or not np.isfinite(v).all() or np.abs(v).max() > 1e12:
                break
        dominant_ = all(2 * abs(a[i, i]) > np.abs(a[i]).sum() for i in range(n))
        lines = ["Rule: solve equation i for x_i.",
                 "Use the new values at once." if seidel else
                 "Use only the values of the last step.", "Start: all zeros.", "",
                 "Each diagonal element is larger than the rest of its row: it must converge."
                 if dominant_ else "The diagonal is not dominant, so it may fail.", ""]
        show_ = min(n, 4)
        lines += table(["n"] + [f"x{k + 1}" for k in range(show_)],
                       [r[:show_ + 1] for r in rows], 6 if show_ < 4 else 5)
        good = np.isfinite(v).all() and step < tol and \
            np.abs(a @ v - b).max() < 1e-3 * max(1, np.abs(b).max())
        if good:
            lines += ["", f"Solution after {len(rows)} steps:"]
            lines += [f"x{k + 1} ≈ {number(q)}" for k, q in enumerate(v)]
            lines.append(f"Check: largest error of A·x - b = {np.abs(a @ v - b).max():.2g}")
        else:
            lines += ["", "The values do not settle: this method fails here.",
                      "Try another order of the equations, or Matrices > Solve A·X = B."]

        def plot(fig):
            ax = plain_axes(fig, "Step", "Value", "The values after each step")
            way = np.array([np.zeros(n)] + runs)[:60]
            for k in range(n):
                ax.plot(way[:, k], "o-", ms=3, color=(COLORS * 2)[k], label=f"x{k + 1}")
            if not good:
                ax.set_yscale("symlog")
            ax.legend(fontsize=9)
        return lines, plot
    return solve


def nu_power(t):
    A, tol = read_matrix(t["data"]), read_between(t["tol"], "Tolerance", 1e-15, 1)
    need_square(A, why="The power method")
    a = plain(A)
    if np.abs(a.imag).max() > 0:
        raise UserError("Use real numbers here.")
    a, rows = a.real, []
    v, last = np.ones(len(a)) + 0.01 * np.arange(len(a)), None      # not a special direction
    while len(rows) < MOST_STEPS:
        w = a @ v
        if np.abs(w).max() < 1e-14:
            raise UserError("A·v became 0, so the power method stops.")
        v = v / np.linalg.norm(v)
        value = v @ a @ v
        rows.append([len(rows) + 1, value])
        if last is not None and abs(value - last) < tol and \
                np.linalg.norm(a @ v - value * v) < 100 * np.sqrt(tol) * max(1, abs(value)):
            break
        last, v = value, w
    v = v / np.linalg.norm(v)
    lines = ["It finds the eigenvalue with the largest size.",
             "Rule: v_new = A·v, then make its length 1.", "λ ≈ v·(A·v)", ""]
    lines += table(["n", "λ"], rows, 9)
    if len(rows) >= MOST_STEPS:
        lines += ["", "The values do not settle: two eigenvalues have the same size, "
                      "or they are complex."]
    else:
        v = v * (1 if v[np.argmax(np.abs(v))] > 0 else -1)
        lines += ["", f"λ ≈ {number(value)}   ({len(rows)} steps)", "v ="]
        lines += matrix_rows(decimals(v.reshape(-1, 1)))
        lines.append(f"Check: |A·v - λ·v| = {np.linalg.norm(a @ v - value * v):.2g}")

    def plot(fig):
        ax = plain_axes(fig, "Step", "λ", "The estimate of λ after each step")
        ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", color=INK.BLUE, ms=4)
    return lines, plot


TOL = ("tol", "Tolerance", "1e-6")
CUBIC = ("f", "f(x),  to solve f(x) = 0", "x^3 - x - 2")
ENDS = [("a", "From", "1"), ("b", "To", "2")]
POINTS = [("data", "x values", "0 1 2 4"), ("data2", "y values", "1 3 2 5"),
          ("x", "Find y at x", "3")]
AREA = lambda f, a, b, n: [("f", "f(x)", f), ("a", "From", a), ("b", "To", b), n]
START = [("f", "y' = f(x, y)", "x + y"), ("x0", "Start x", "0"), ("y0", "Start y", "1"),
         ("b", "End x", "1"), ("n", "Steps", "10")]
SYSTEM = [("data", "Matrix A: rows with ; between them", "4 1 1; 1 5 2; 1 2 6"),
          ("data2", "Right side b", "6 8 9"), TOL]
NUMERICAL = {
    "Solve equations  f(x) = 0": {
        "Bisection method": ([CUBIC, *ENDS, TOL], nu_bracket(
            False, "Bisection: halve the interval",
            ["Rule: x = (a + b)/2, then keep the half where the sign changes."])),
        "False position method": ([CUBIC, *ENDS, TOL], nu_bracket(
            True, "False position",
            ["Rule: x = b - f(b)·(b - a)/(f(b) - f(a)),", "then keep the part where the "
             "sign changes."])),
        "Newton-Raphson method": ([CUBIC, ("x0", "Start", "1.5"), TOL], nu_newton),
        "Secant method": ([CUBIC, ("a", "First start x₀", "1"), ("b", "Second start x₁", "2"),
                           TOL], nu_secant),
        "Fixed point method  x = g(x)": ([("g", "g(x)", "cos(x)"), ("x0", "Start", "1"), TOL],
                                         nu_fixed),
        "Compare all the methods": ([CUBIC, *ENDS, TOL], nu_compare),
        "Newton for two equations": (
            [("f", "f(x, y),  first equation f = 0", "x^2 + y^2 - 4"),
             ("g", "g(x, y),  second equation g = 0", "x*y - 1"), ("x0", "Start x", "2"),
             ("y0", "Start y", "1"), TOL], nu_system)},
    "Interpolation and curve fitting": {
        "Lagrange interpolation": (POINTS, nu_lagrange),
        "Newton's divided differences": (POINTS, nu_divided),
        "Cubic spline": (POINTS, nu_spline),
        "Least squares polynomial": (
            [("data", "x values", "0 1 2 3 4 5"), ("data2", "y values", "1 1.8 3.3 6.1 10.8 16.2"),
             ("n", "Degree", "2")], nu_least)},
    "Derivatives and integrals": {
        "Numerical derivative": ([("f", "f(x)", "sin(x)"), ("x", "At x", "1"),
                                  ("h", "Step h", "0.1")], nu_derivative),
        **{f"{name} rule": (AREA("1/(1+x^2)", "0", "1", ("n", "Strips", "6")), nu_integral(name))
           for name in ("Midpoint", "Trapezoid", "Simpson 1/3", "Simpson 3/8")},
        "Romberg integration": (AREA("e^(-x^2)", "0", "1", ("n", "Rows", "5")), nu_romberg),
        "Gauss-Legendre integration": (AREA("e^(-x^2)", "0", "1", ("n", "Points", "3")),
                                       nu_gauss)},
    "Differential equations  y' = f(x, y)": {
        f"{name} method": (START, nu_ode(name)) for name in ODE_STEPS},
    "Linear systems and eigenvalues": {
        "Jacobi method": (SYSTEM, nu_iterate(False)),
        "Gauss-Seidel method": (SYSTEM, nu_iterate(True)),
        "Power method: largest eigenvalue": (
            [("data", "Matrix A: rows with ; between them", "4 1; 2 3"), TOL], nu_power)},
}
