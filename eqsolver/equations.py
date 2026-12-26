"""One equation, several unknowns and systems. solve_text() chooses the right method."""
import re

import numpy as np
import sympy as sp

from .formatting import is_real, long_number, number, rounded, show
from .reading import VARS, normalize, parse_equation, parse_side, t, UserError
from .numeric import numeric, scan_real
from .background import solve_symbolic
from .plotting import (
    COLORS, INK, axes_style, break_jumps, Handle, held, movable, nice_ylim, surface, window)
from .differential import is_ode, solve_ode

DEGREE = {1: "Linear equation (degree 1)", 2: "Quadratic equation (degree 2)",
          3: "Cubic equation (degree 3)"}


def poly_roots(poly):
    """All roots of a polynomial with their multiplicity: [(root, multiplicity)]."""
    try:
        parts = poly.sqf_list()[1]          # separates repeated roots first
    except Exception:
        parts = [(poly, 1)]
    out = []
    for part, mult in parts:
        if part.degree() > 0:
            out += [(complex(r), mult) for r in part.nroots(n=20, maxsteps=300)]
    return sorted(out, key=lambda r: (abs(r[0].imag) > 1e-9, r[0].real, r[0].imag))


def equation_text(lead, roots, name):
    """The equation that has these roots:  1, [2, 3], x  ->  x^2 - 5x + 6 = 0"""
    out = ""
    sizes = abs(lead) * np.poly(-np.abs(roots))
    for k, (c, size) in enumerate(zip(lead * np.poly(roots), sizes)):
        power = len(roots) - k
        step = 10.0 ** (np.floor(np.log10(max(size, 1e-300))) - 9)  # smaller: rounding error
        re_, im = (float(np.round(q / step) * step) for q in (c.real, c.imag))
        if re_ == im == 0:
            continue
        letter = "" if power == 0 else name if power == 1 else f"{name}^{power}"
        if im == 0:
            sign, text = "-" if re_ < 0 else "+", long_number(abs(re_))
            text = "" if text == "1" and letter else text
        else:
            sign, text = "+", f"{'-' if im < 0 else '+'} {long_number(abs(im))}i"
            text = f"({long_number(re_)} {text})" if re_ else f"({text.replace('+ ', '')})"
        out += f" {sign} {text}{letter}"
    return (out[3:] if out[1] == "+" else "-" + out[3:]) + " = 0"


def move_root(k, roots, lead, name, real_coefficients, flat):
    """
    Moves root number k and writes the equation again. flat: on the x axis of the curve,
    otherwise in the complex plane. With real coefficients, a complex root takes its
    conjugate along.
    """
    root, times_, _ = roots[k]
    pair = real_coefficients and not is_real(root)
    rest = [r for j, (r, m, _) in enumerate(roots) for _ in range(m) if j != k and not
            (pair and abs(r - root.conjugate()) < 1e-7 * max(1, abs(root)))]

    def write(place, digits, axis):
        new = [float(rounded(q, digits)) if axis in (None, j) else q
               for j, q in enumerate(place)]
        if pair and new[1] == 0:                    # stay complex
            new[1] = np.copysign(10.0 ** -digits, root.imag)
        c = new[0] if flat else complex(*new)
        moved = [c, c.conjugate()] if pair else [c]
        return {"equations": equation_text(lead, rest + moved * times_, name)}
    label = f"root {k + 1}" + (" on the curve" if flat else "")
    return Handle(label, (root.real, 0 if flat else root.imag), write,
                  None if flat else (0, 0), (name,) if flat else ("Re", "Im"))


def true_intervals(expr, v, low, high):
    """Intervals where the equation holds everywhere, e.g. sqrt(x^2) = x."""
    grid = np.linspace(low, high, 2001)
    zero = np.abs(numeric(expr, v)(grid)) < 1e-12
    out, start = [], None
    for k, flag in enumerate([*zero, False]):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            if k - start >= 5:
                # exact arithmetic separates a true zero from e^(-1000)
                mid = sp.Rational(str(round(float(grid[(start + k - 1) // 2]), 6)))
                if sp.simplify(expr.subs(v, mid)) == 0:
                    out.append((grid[start], grid[k - 1]))
            start = None
    return out


def scan_complex(expr, v):
    """Newton's method from many starting points in the complex plane."""
    f, df = (sp.lambdify(v, e, "numpy") for e in (expr, sp.diff(expr, v)))
    g = np.linspace(-6, 6, 25)
    p = (g[:, None] + 1j * g[None, :] + 0.0137 + 0.0071j).ravel()
    with np.errstate(all="ignore"):
        for _ in range(80):
            p = p - f(p) / df(p)
        value = f(p) * np.ones_like(p)
        step = np.abs(value / df(p))        # rejects e^x = 0: tiny f, large step
        good = p[np.isfinite(p) & (np.abs(value) < 1e-9)
                 & (step < 1e-8 * (1 + np.abs(p)))]
    out = []
    for r in sorted(good, key=abs):
        if all(abs(r - s) > 1e-6 for s in out):
            out.append(complex(r))
    return out[:10]


def kind_of(expr, v):
    if any(p.exp.has(v) for p in expr.atoms(sp.Pow)) or \
            any(p.args[0].has(v) for p in expr.atoms(sp.exp)):
        return "Exponential equation"
    if expr.has(sp.log):
        return "Logarithmic equation"
    if expr.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
        return "Trigonometric equation"
    return "Nonlinear equation"


def solve_one(expr, v, user_range, moves=True):
    """moves: the mouse may move the roots, which writes the equation again"""
    lines, name = [], str(v)
    top, bottom = sp.fraction(sp.together(expr))
    poly = None
    if top.is_polynomial(v):
        poly = sp.Poly(sp.expand(top), v)

    if poly is not None and poly.degree() <= 0:
        true = sp.simplify(top) == 0
        return (["Always true: every value is a solution." if true
                 else "No solution: the equation is contradictory."], None)

    coeff_complex = expr.has(sp.I)
    if poly is None and sp.simplify(expr) == 0:
        return ["Always true: every value is a solution."], None
    intervals = []
    roots = []                                  # (value, multiplicity, exact form)
    if poly is not None:
        n = poly.degree()
        kind = DEGREE.get(n, f"Equation of degree {n}")
        lines.append(f"Type: {kind}" + (" with complex coefficients" if coeff_complex else ""))
        # long decimal coefficients: whole ones, or exact roots, would be very long numbers
        long_ = bottom != 1 and not bottom.has(v) and re.search(r"\d{9}", show(poly.as_expr()))
        lines.append(f"{show(sp.N(sp.expand(expr), 10) if long_ else poly.as_expr())} = 0")
        if n == 2:
            d = sp.simplify(poly.discriminant())
            text = number(sp.N(d, 20)) if long_ else show(d)
            lines += ["", "Discriminant:", f"Δ = b^2 - 4ac = {text}"]
            if d.is_real:
                lines.append("Δ > 0 : two different real roots" if d > 0 else
                             "Δ = 0 : one repeated real root" if d == 0 else
                             "Δ < 0 : two complex (imaginary) roots")
        try:
            exact = list(sp.roots(poly)) if n <= 4 else []
        except Exception:
            exact = []
        exact_num = [(e, complex(sp.N(e, 20))) for e in exact]
        for r, m in poly_roots(poly):
            if bottom.has(v) and abs(complex(sp.N(bottom.subs(v, r)))) < 1e-9:
                lines.append(f"Rejected {number(r)}: it makes the denominator zero")
                continue
            close = [e for e, c in exact_num if abs(c - r) < 1e-7 * max(1, abs(r))]
            form = close[0] if close and sp.count_ops(close[0]) < 25 and \
                not (long_ and re.search(r"\d{9}", show(close[0]))) else None
            roots.append((r, m, form))
    else:
        kind = kind_of(expr, v)
        lines.append(f"Type: {kind}")
        lines.append(f"{show(expr)} = 0")
        for s in solve_symbolic([expr], [v]) or []:
            e = s.get(v)
            if e is None or e.free_symbols:
                continue
            try:
                r = complex(sp.N(e, 20))
                rest = abs(complex(sp.N(expr.subs(v, e), 20)))
            except Exception:
                continue
            if rest < 1e-8 * max(1, abs(r)):
                roots.append((r, 1, e if sp.count_ops(e) < 25 else None))
        low, high = user_range or (-20, 20)
        extra = [] if coeff_complex else scan_real(numeric(expr, v), low, high)
        if not coeff_complex:
            intervals = true_intervals(expr, v, low, high)
        if intervals:
            inside = lambda r: is_real(r) and any(
                a - 0.05 <= complex(r).real <= b + 0.05 for a, b in intervals)
            roots = [q for q in roots if not inside(q[0])]
            extra = [q for q in extra if not inside(q)]
        if not roots and not extra and not intervals:
            try:
                extra = scan_complex(expr, v)
            except Exception:
                extra = []
        for r in extra:
            if all(abs(r - q[0]) > 1e-5 for q in roots):
                roots.append((complex(r), 1, None))
        roots.sort(key=lambda r: (not is_real(r[0]), r[0].real, r[0].imag))
        if roots:
            lines += ["", f"Real roots were searched numerically from {low:g} to {high:g}.",
                      "There may be other solutions outside this range or in the complex numbers."]

    lines.append("")
    for a, b in intervals:
        lines.append(f"True for every {name} from {a:.6g} to {b:.6g} (within the search range).")
    if not roots and not intervals:
        lines.append("I found no solution." if poly is None else "There is no solution.")
    elif roots:
        lines.append(f"Solutions ({len(roots)}):")
    for k, (r, m, form) in enumerate(roots[:50], 1):
        label = f"{name}{k}" if len(roots) > 1 else name
        value = number(r) if form is None else number(sp.N(form, 20), 1e-300)
        if form is not None and show(form).replace("*", "") != value:
            lines.append(f"{label} = {show(form)}  ≈  {value}")
        else:
            lines.append(f"{label} = {value}")
        if m > 1:
            lines.append(f"    (repeated {m} times)")

    if len(roots) > 50:
        lines.append(f"... and {len(roots) - 50} more solutions")

    values = [r[0] for r in roots]
    real = [c.real for c in values if is_real(c)]
    has_complex = len(real) < len(values)
    # the roots of a polynomial can be moved, and then the polynomial changes
    lead = complex(sp.N(poly.LC() / bottom, 20)) if moves and poly is not None and \
        not bottom.has(v) and len(roots) <= 8 else None
    root_handle = lambda k, flat: move_root(k, roots, lead, name, not coeff_complex, flat)

    def plot(fig):
        both = has_complex and not coeff_complex
        if not coeff_complex:
            ax = fig.add_subplot(1, 2 if both else 1, 1)
            low, high = window(real or [c.real for c in values], user_range, (-5, 5))
            if len(real) > 8 and not user_range:
                low, high = min(real) - 1, max(real) + 1
            low, high = held(fig, name, (low, high))
            xs = np.linspace(low, high, 3000)
            ys = numeric(expr, v)(xs)
            ys = break_jumps(ys)
            axes_style(ax, name, f"f({name})")
            ax.plot(xs, ys, color=INK.BLUE, lw=2)
            for r in real:
                if low <= r <= high:
                    ax.plot(r, 0, "o", color=INK.RED, ms=8, zorder=5)
                    if len(real) <= 8:
                        ax.annotate(f"{r:.4g}", (r, 0), xytext=(6, 9),
                                    textcoords="offset points", color=INK.RED)
            near = (xs > min(real) - 1) & (xs < max(real) + 1) if real else None
            nice_ylim(ax, [ys], near=near)
            ax.set_xlim(low, high)
            ax.set_title(f"f({name}) = {show(expr)}"[:60], fontsize=10)
            if lead is not None:
                movable(ax, [root_handle(k, True) for k, c in enumerate(values) if is_real(c)])
        if has_complex or coeff_complex:
            ax = fig.add_subplot(1, 2 if both else 1, 2 if both else 1)
            axes_style(ax, "Real", "Imaginary")
            for c in values:
                ax.annotate("", (c.real, c.imag), (0, 0),
                            arrowprops=dict(arrowstyle="-", color=INK.BLUE, alpha=0.5))
                ax.plot(c.real, c.imag, "o", color=INK.RED, ms=8)
                if len(values) <= 8:
                    ax.annotate(f"{c.real:.3g}{c.imag:+.3g}i", (c.real, c.imag),
                                xytext=(6, 8), textcoords="offset points",
                                color=INK.RED, fontsize=9)
            if lead is not None:                    # the real ones move on the curve
                movable(ax, [root_handle(k, False) for k, c in enumerate(values)
                             if coeff_complex or not is_real(c)])
            size = 1.5 * max([abs(c) for c in values] + [0.5])
            ax.set_xlim(-size, size)
            ax.set_ylim(-size, size)
            ax.set_aspect("equal")
            ax.set_title("Roots in the complex plane", fontsize=10)
    return lines, plot


def numeric_system(eqs, variables, low, high):
    """Solves the system numerically from many starting points."""
    from scipy.optimize import fsolve
    fs = [numeric(e, *variables) for e in eqs]
    fun = lambda p: [float(np.nan_to_num(f(*p), nan=1e6)) for f in fs]
    rng, out = np.random.default_rng(0), []
    for _ in range(150):
        p, _, ok, _ = fsolve(fun, rng.uniform(low, high, len(variables)),
                             full_output=True)
        if ok == 1 and max(abs(q) for q in fun(p)) < 1e-8 and \
                all(np.linalg.norm(p - s) > 1e-5 for s in out):
            out.append(p)
    inside = [p for p in out if (p >= low).all() and (p <= high).all()]
    return sorted(inside or out, key=tuple)


def shift_constant(text, at):
    """Changes only the constant of the equation, so that the point at solves it."""
    left, right = parse_equation(text)
    gap = complex(sp.N((left - right).subs(at)))
    if not np.isfinite(gap) or abs(gap.imag) > 1e-9 * max(1, abs(gap)):
        raise UserError("The equation has no real value there.")
    if abs(gap) < 1e-10:
        return text
    if not left.free_symbols:                       # such as  6 = x + y
        return f"{long_number(float(left) - gap.real)} = {text.split('=')[1].strip()}"
    fixed, rest = right.as_independent(*at, as_Add=True)
    fixed = float(fixed) + gap.real
    right = re.sub(r"(?<![\w.^])(\d+)\*(?=[a-z])", r"\1", show(rest)) if rest != 0 else ""
    if not right:
        right = ("-" if fixed < 0 else "") + long_number(abs(fixed))
    elif abs(fixed) > 1e-10:
        right += f" {'-' if fixed < 0 else '+'} {long_number(abs(fixed))}"
    return f"{text.split('=')[0].strip()} = {right}"


def move_solution(k, points, texts, variables):
    """Moves solution number k. The constants of the equations change with it."""
    def write(place, digits, axis):
        new = [float(rounded(q, digits)) if axis in (None, j) else q
               for j, q in enumerate(place)]
        at = dict(zip(variables, new))
        return {"equations": "\n".join(shift_constant(text, at) for text in texts),
                "near": [new if j == k else p for j, p in enumerate(points)]}
    return Handle(f"solution {k + 1}", points[k], write, names=[str(v) for v in variables])


def follow(eqs, variables, near):
    """The solutions of slightly different equations, starting from the old ones. Fast."""
    from scipy.optimize import least_squares
    fs, out = [numeric(e, *variables) for e in eqs], []
    for start in near:
        fit = least_squares(lambda p: [float(np.nan_to_num(f(*p), nan=1e6)) for f in fs],
                            start, xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if np.abs(fit.fun).max() < 1e-7 and all(np.linalg.norm(fit.x - q) > 1e-5 for q in out):
            out.append(fit.x)
    return [list(p) for p in out]


def solve_many(eqs, variables, user_range, texts=None, near=None):
    """
    texts : the equations as the user wrote them, if the mouse may move the solutions
    near  : solutions of almost the same equations, while the mouse is moving one
    """
    names = [str(v) for v in variables]
    single = len(eqs) == 1
    lines = [f"Type: one equation with {len(variables)} unknowns" if single else
             f"Type: system of equations ({len(eqs)}), unknowns ({len(variables)})"]
    lines += [f"{show(e)} = 0" for e in eqs] + [""]

    # For a single equation, write the last variable in terms of the others
    wanted = [variables[-1]] if single else variables
    sols = None if near else solve_symbolic(eqs, wanted)
    if single and not sols:
        for v in reversed(variables[:-1]):
            sols = solve_symbolic(eqs, [v])
            if sols:
                break
    points = follow(eqs, variables, near) if near else []
    if near:
        for p in points:
            lines += [f"{n} = {number(q)}" for n, q in zip(names, p)] + [""]
    elif sols:
        lines.append("Solution:" if len(sols) == 1 else f"Solutions ({len(sols)}):")
        for k, s in enumerate(sols, 1):
            if len(sols) > 1:
                lines.append(f"-- {k} --")
            for v in variables:
                if v not in s:
                    continue
                e = s[v]
                if e.free_symbols:
                    lines.append(f"{v} = {show(e)}")
                    continue
                value = number(sp.N(e, 20))
                text = show(e)
                lines.append(f"{v} = {value}" if text.replace("*", "") == value or sp.count_ops(e) > 25
                             else f"{v} = {text}  ≈  {value}")
            free = [v for v in variables if v not in s]
            if free and not single:
                lines.append("Infinitely many solutions. Free variable: "
                             + ", ".join(map(str, free)))
            if len(s) == len(variables) and all(not e.free_symbols for e in s.values()):
                c = [complex(sp.N(s[v], 20)) for v in variables]
                if all(is_real(q) for q in c):
                    points.append([q.real for q in c])
        polynomial = all(e.is_polynomial(*variables) for e in eqs)
        if len(eqs) == len(variables) > 1 and points and not polynomial:
            found = numeric_system(eqs, variables, *(user_range or (-10, 10)))
            new = [list(p) for p in found
                   if all(np.linalg.norm(p - np.array(q)) > 1e-4 for q in points)]
            if new:
                lines.append(f"More solutions found numerically ({len(new)}):")
                for p in new[:20]:
                    lines.append("  ".join(f"{n} = {number(q)}"
                                           for n, q in zip(names, p)))
                points += new
            lines.append("There may be other solutions outside the search range.")
        if single:
            lines.append("Infinitely many solutions: every point on the plot is a solution.")
    else:
        found = []
        if len(eqs) == len(variables):
            found = numeric_system(eqs, variables, *(user_range or (-10, 10)))
        if found:
            lines.append(f"Numerical solutions ({len(found)}):")
            for p in found:
                lines.append("  ".join(f"{n} = {number(q)}" for n, q in zip(names, p)))
            points = [list(p) for p in found]
            lines.append("There may be other solutions outside the search range.")
        elif sols == []:
            lines.append("No solution: no point satisfies all the equations together.")
        else:
            lines.append("I could not find an algebraic solution. See the plot.")

    moves = [move_solution(k, points, texts, variables) for k in range(len(points))] \
        if texts and not single and 1 < len(variables) and len(points) <= 8 else []

    def plot(fig):
        from matplotlib.lines import Line2D
        handles = []
        if len(variables) == 1:
            ax = fig.add_subplot(111)
            low, high = window([p[0] for p in points], user_range)
            xs = np.linspace(low, high, 2000)
            curves = [numeric(e, variables[0])(xs) for e in eqs]
            axes_style(ax, names[0], "f")
            for k, ys in enumerate(curves):
                ax.plot(xs, ys, color=COLORS[k % 5], lw=2, label=show(eqs[k])[:40])
            for p in points:
                ax.plot(p[0], 0, "o", color=INK.RED, ms=8)
            nice_ylim(ax, curves)
            ax.legend(fontsize=8)
        elif len(variables) == 2:
            ax = fig.add_subplot(111)
            lx = held(fig, "x", window([p[0] for p in points], user_range))
            ly = held(fig, "y", window([p[1] for p in points], user_range))
            X, Y = np.meshgrid(np.linspace(*lx, 500), np.linspace(*ly, 500))
            axes_style(ax, *names)
            for k, e in enumerate(eqs):
                F = numeric(e, *variables)(X, Y)
                if np.isfinite(F).any() and np.nanmin(F) <= 0 <= np.nanmax(F):
                    ax.contour(X, Y, F, levels=[0], colors=[COLORS[k % 5]],
                               linewidths=2)
                handles.append(Line2D([], [], color=COLORS[k % 5], lw=2,
                                      label=f"{show(e)} = 0"[:45]))
            for p in points:
                ax.plot(*p, "o", color=INK.RED, ms=8, zorder=5)
                ax.annotate(f"({p[0]:.4g}, {p[1]:.4g})", p, xytext=(7, 8),
                            textcoords="offset points", color=INK.RED)
            ax.set(xlim=lx, ylim=ly)
            movable(ax, moves)
            ax.legend(handles=handles, fontsize=8, loc="upper right")
        else:
            from matplotlib.colors import to_rgb
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
            lim = held(fig, "xyz", [window([p[k] for p in points], user_range, (-5, 5))
                                    for k in range(3)])
            movable(ax, moves)
            ax.set_xlim(*lim[0]), ax.set_ylim(*lim[1])
            if not (single and len(sols or []) == 1):
                ax.set_zlim(*lim[2])
            for k, e in enumerate(eqs):
                handles.append(Line2D([], [], color=COLORS[k % 5], lw=5, alpha=0.6,
                                      label=f"{show(e)} = 0"[:45]))
                # z = f(x,y) is drawn directly; others (sphere, vertical plane...) as implicit surfaces
                direct = None
                if single and len(sols or []) == 1:
                    A, B = np.meshgrid(np.linspace(*lim[0], 80),
                                       np.linspace(*lim[1], 80))
                    rhs = sols[0].get(variables[2])
                    if rhs is not None:
                        direct = numeric(rhs, *variables[:2])(A, B)
                if direct is not None and np.isfinite(direct).all():
                    ax.plot_surface(A, B, direct, color=COLORS[k % 5], alpha=0.75,
                                    rcount=60, ccount=60, linewidth=0)
                    continue
                # a plane needs few triangles, and a moving surface must be drawn quickly
                degree = sp.Poly(e, *variables).total_degree() \
                    if e.is_polynomial(*variables) else 2
                tri = surface(numeric(e, *variables), lim,
                              8 if degree < 2 else 16 if near else 30)
                if len(tri):
                    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                    n /= np.linalg.norm(n, axis=1)[:, None]
                    light = 0.75 + 0.25 * (n @ np.array([0.4, -0.5, 0.77]))
                    faces = np.ones((len(tri), 4))
                    faces[:, :3] = light[:, None] * np.array(to_rgb(COLORS[k % 5]))
                    faces[:, 3] = 0.8 if single else 0.45
                    ax.add_collection3d(Poly3DCollection(
                        tri, facecolors=faces, linewidths=0))
            for p in points:
                ax.scatter(*p, color=INK.RED, s=70, depthshade=False, zorder=10)
                ax.text(*p, "\n(" + ", ".join(f"{q:.3g}" for q in p) + ")", color=INK.RED,
                        zorder=11, ha="center", va="top")
            ax.set_xlabel(names[0])
            ax.set_ylabel(names[1])
            ax.set_zlabel(names[2])
            ax.legend(handles=handles, fontsize=8, loc="upper left")
    return lines, plot


def solve_text(text, known=None, user_range=None, near=None):
    """
    text       : the equations, one per line or separated by commas
    known      : known values, such as {"y": "3"}
    user_range : plot range (from, to), or None for automatic
    near       : the solutions before the mouse moved one of them, see solve_many()
    Returns (result lines, plot function or None)
    """
    # \u060c and \u061b are the Arabic comma and semicolon
    parts = [p.strip() for p in re.split("[\n;,\u060c\u061b]", normalize(text)) if p.strip()]
    if not parts:
        raise UserError("Write an equation first.")
    known = {k: normalize(v).strip() for k, v in (known or {}).items() if v.strip()}

    if any(is_ode(p) for p in parts):
        if known:
            raise UserError("For differential equations, leave the known values empty\n"
                            "and write the conditions with the equation, such as y(0)=1")
        return solve_ode(parts, user_range)

    values = {}
    for name, val in known.items():
        v = parse_side(val)
        if v.free_symbols:
            raise UserError(f"The value of {name} must be a number.")
        values[VARS[name]] = v
    eqs = [left - right for left, right in map(parse_equation, parts)]
    if any(e.has(t) for e in eqs):
        raise UserError("The variables are x, y and z only.")
    head = []
    if values:
        eqs = [e.subs(values) for e in eqs]
        head = ["After substitution: " + " , ".join(f"{k} = {show(v)}"
                                            for k, v in values.items())]
    unknown = sorted(set().union(*(e.free_symbols for e in eqs)), key=str)
    if not unknown:
        ok = all(abs(complex(sp.N(e))) < 1e-9 for e in eqs)
        return head + ["There is no unknown. The equality is "
                       + ("true ✓" if ok else "false ✗")], None
    if len(eqs) == 1 and len(unknown) == 1:
        lines, plot = solve_one(eqs[0], unknown[0], user_range, not values)
    else:
        lines, plot = solve_many(eqs, unknown, user_range, None if values else parts, near)
    return head + lines, plot


EXAMPLES = {
    "Linear": "2x + 6 = 0",
    "Quadratic": "x^2 - 5x + 6 = 0",
    "Cubic": "x^3 - 6x^2 + 11x - 6 = 0",
    "Imaginary roots": "x^2 + 2x + 5 = 0",
    "Complex coefficients": "z^2 + (1+i)z + 5i = 0",
    "Exponential": "e^(2x) - 3e^x + 2 = 0",
    "Exponential without a simple solution": "2^x = x + 5",
    "First-order differential": "y' + 2y = e^x\ny(0) = 1",
    "Second-order differential": "y'' + 4y = 0\ny(0) = 1\ny'(0) = 0",
    "Differential without conditions": "dy/dx = x - y",
    "System in x, y": "x^2 + y^2 = 25\ny = x + 1",
    "System in x, y, z": "x + y + z = 6\n2x - y + z = 3\nx + 2y - z = 2",
    "3D surface": "z = x^2 - y^2",
}
