"""Calculus: limits, derivatives, integrals, series and their plots."""
import re
import warnings

import numpy as np
import sympy as sp

from .formatting import calc_text, calc_value, digits_text, is_real, number
from .reading import (
    INFINITE, RN, RX, RY, normalize, read_count, read_function, read_interval, read_point,
    UserError)
from .numeric import derive, real_f, scan_real
from .background import calc
from .plotting import INK, axes_style, curve, finish, window
from .calculus_formulas import CALCULUS


def find_poles(e, low, high):
    """Points between low and high where the function goes to infinity."""
    inverse = real_f(1 / sp.together(e)) if e != 0 else None
    if inverse is None:
        return []
    f = real_f(e)
    size = lambda p, h: np.nanmax([np.abs(f(p - h)), np.abs(f(p + h)), 0])
    return [p for p in scan_real(inverse, low, high)
            if size(p, 1e-9 * max(1, abs(p))) > 1.5 * size(p, 1e-6 * max(1, abs(p))) > 3]


def definite(e, a, b):
    """
    Numerical integral: (value, problem). The problem is "diverges",
    "undefined" or "unsure"; the value is None if there is a problem.
    """
    from scipy.integrate import quad
    f, low, high = real_f(e), float(a), float(b)
    flat_low, flat_high = max(low, -60), min(high, 60)
    if flat_low >= flat_high:
        flat_low, flat_high = (low, low + 60) if np.isfinite(low) else (high - 60, high)
    inside = f(np.linspace(flat_low, flat_high, 2003)[1:-1])
    gap = ~np.isfinite(inside)
    if (gap & np.roll(gap, 1)).any() and np.isfinite(low) and np.isfinite(high):
        return None, "undefined"
    cuts = find_poles(e, flat_low, flat_high)
    for p in cuts:                      # 1/|x|^k has a finite area only for k < 1
        for side in (-1, 1):
            if low < p + side * 1e-3 < high:
                near, far = (abs(float(f(p + side * h))) for h in (1e-7, 1e-4))
                if near > 0 and far > 0 and np.log(near / far) / np.log(1e3) > 0.985:
                    return None, "diverges"
    ends = [low, *[p for p in cuts if low < p < high], high]
    total = 0
    for p, q in zip(ends, ends[1:]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = quad(lambda u: float(f(u)), p, q, limit=300, full_output=1)
        if len(r) > 3 or not np.isfinite(r[0]) or r[1] > 1e-5 * max(1, abs(r[0])):
            return None, "unsure"
        total += r[0]
    return total, None


def best_value(exact, e, a, b):
    """Compares the exact integral with the numerical one: (value, problem)."""
    value, problem = definite(e, a, b)
    if problem in ("diverges", "undefined"):
        return None, problem
    good = exact is not None and not exact.free_symbols and not exact.has(sp.Integral)
    if good and exact.has(sp.oo, sp.zoo, sp.nan, sp.AccumBounds):
        return (None, "diverges") if value is None else (sp.Float(value), None)
    if good:
        c = complex(sp.N(exact, 20))
        if is_real(c) and (value is None or abs(c.real - value) < 1e-5 * max(1, abs(value))):
            return exact, None
    return (None, problem) if value is None else (sp.Float(value, 15), None)


PROBLEMS = {"diverges": "The integral diverges: it has no finite value.",
            "undefined": "The function is not defined on the whole interval.",
            "unsure": "I could not find a reliable value for this integral."}


# ----- the calculators -------------------------------------------------------
def rules_used(e):
    """The differentiation rules needed for this function."""
    out = []

    def add(name):
        if name not in out:
            out.append(name)

    def walk(u):
        if not u.has(RX) or u == RX:
            return
        if u.is_Add:
            add("Sum rule")
        elif u.is_Mul:
            top, bottom = u.as_numer_denom()
            if bottom.has(RX):
                add("Quotient rule" if top.has(RX) else "Reciprocal (power) rule")
                walk(top), walk(bottom)
                return
            if len([q for q in u.args if q.has(RX)]) > 1:
                add("Product rule")
            else:
                add("Constant multiple rule")
        elif u.is_Pow and not u.exp.has(RX):
            add("Power rule")
            if u.base != RX:
                add("Chain rule")
        elif u.is_Pow and u.base.has(RX):
            add("Logarithmic differentiation")
        elif u.args:
            add("Table of derivatives")
            if any(q.has(RX) and q != RX for q in u.args):
                add("Chain rule")
        for q in u.args:
            walk(q)
    walk(e)
    return out


def do_derivative(texts):
    f = read_function(texts.get("f", ""))
    n = read_count(texts.get("n"), "Order", 1, 1, 10)
    at = read_point(texts["a"], "At x =") if texts.get("a", "").strip() else None
    raw = [f]
    for _ in range(max(n, 1)):
        raw.append(derive(raw[-1]))
    nice = [r if s is None else s
            for r, s in zip(raw[1:], calc(*[("short", r) for r in raw[1:]]))]
    mark = lambda k: "f" + ("'" * k if k < 4 else f"^({k})") + "(x)"
    lines = [f"f(x) = {calc_text(f)}", "", "Rules: " + ", ".join(rules_used(f) or
                                                                ["Constant rule"]), ""]
    lines += [f"{mark(k)} = {calc_text(d)}" for k, d in enumerate(nice, 1)]
    tangent = None
    if at is not None:
        y0, slope = (complex(real_f(q)(float(at))).real for q in (f, raw[1]))
        lines += ["", f"At x = {calc_value(at)}:"]
        beside = real_f(raw[1])(float(at) + np.array([-1e-7, 1e-7]))
        if not np.isfinite(y0) or not np.isfinite(slope):
            lines.append("The function has no derivative at this point.")
        elif abs(beside[1] - beside[0]) > 1e-3 * max(1, abs(slope)):
            lines.append("No derivative here: the slope is different on the two sides.")
        else:
            exact = [q.subs(RX, at) for q in (f, *nice)]
            for k, q in enumerate(exact):
                lines.append(f"{mark(k).replace('(x)', '')}({calc_text(at)}) = "
                             + (calc_value(q) if q.is_finite else "undefined"))
            if exact[0].is_finite and exact[1].is_finite:
                tangent = sp.expand(exact[1] * (RX - at) + exact[0])
                lines += ["", "Tangent line:", f"y = {calc_text(tangent)}", "Normal line:"]
                lines.append(f"x = {calc_text(at)}" if exact[1] == 0 else "y = " + calc_text(
                    sp.expand(-(RX - at) / exact[1] + exact[0])))

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "y")
        mid = float(at) if at is not None else 0
        wide = 5 if at is None else 3
        xs = np.linspace(mid - wide, mid + wide, 3000)
        drawn = [curve(ax, f, xs, color=INK.BLUE, label="f(x)"),
                 curve(ax, raw[n], xs, color=INK.ORANGE, label=mark(n))]
        if tangent is not None:
            curve(ax, tangent, xs, color=INK.GREEN, ls="--", lw=1.5, label="Tangent line")
            ax.plot(mid, float(sp.N(f.subs(RX, at))), "o", color=INK.RED, ms=8, zorder=5)
        finish(fig, ax, drawn, np.abs(xs - mid) < 1.5)
        ax.set_title("Function and derivative", fontsize=11)
    return lines, plot


def real_logs(result, f):
    """Writes ln|u| instead of ln(u) where u can be negative, as in ∫ 1/x dx."""
    old, grid = f.atoms(sp.log), np.linspace(-9.7, 9.9, 500)

    def change(u):
        if sp.log(u) in old or not u.has(RX):
            return sp.log(u)
        vals = real_f(u)(grid)
        return sp.log(sp.Abs(u)) if (vals[np.isfinite(vals)] < 0).any() else sp.log(u)
    return result.replace(sp.log, change)


def is_antiderivative(F, f):
    """Differentiates the result and compares it with f at several points."""
    rest, good = sp.diff(F, RX) - f, 0
    for p in (-2.37, -0.61, 0.317, 0.731, 1.19, 2.83, 5.41):
        try:
            gap = abs(complex(sp.N(rest.subs(RX, p), 15)))
            here = complex(sp.N(f.subs(RX, p), 15))
        except Exception:
            continue
        if np.isfinite(gap) and is_real(here):
            if gap > 1e-6 * max(1, abs(here)):
                return False
            good += 1
    return good > 0


def piece_text(F):
    """A formula with several cases, written in words."""
    if not isinstance(F, sp.Piecewise):
        return calc_text(F)
    return "{ " + ";  ".join(
        calc_text(e) + (" otherwise" if c == sp.true else
                        " if " + calc_text(c).replace("<=", "≤").replace(">=", "≥"))
        for e, c in F.args) + " }"


def do_integral(texts):
    f = read_function(texts.get("f", ""))
    bounds = [texts.get(k, "").strip() for k in "ab"]
    if any(bounds) and not all(bounds):
        raise UserError("Enter both 'From' and 'To', or leave both empty.")
    a = b = None
    tasks = [("integrate", f), ("methods", f)]
    if all(bounds):
        a, b = (read_point(q, name, infinite=True)
                for q, name in zip(bounds, ("From", "To")))
        tasks.insert(0, ("integrate", f, RX, a, b))
    done = calc(*tasks)
    exact, F, methods = done if a is not None else (None, *done)
    if F is not None and (F.has(sp.Integral, sp.I, sp.hyper, sp.meijerg)
                          or not is_antiderivative(F, f)):
        F = None
    lines = [f"f(x) = {calc_text(f)}", ""]
    if F is not None:
        F = real_logs(F, f)
        lines += ["Antiderivative:", f"∫ f(x) dx = {piece_text(F)} + C",
                  "Verified by differentiation ✓"]
        if methods:
            lines += ["Methods: " + ", ".join(map(str, methods))]
        if F.has(sp.erf, sp.erfi, sp.Si, sp.Ci, sp.Ei, sp.li, sp.fresnels, sp.fresnelc,
                 sp.gamma, sp.uppergamma, sp.lowergamma, sp.polylog, sp.elliptic_e):
            lines.append("This integral needs a special function: it has no elementary form.")
    else:
        lines.append("I found no formula for the antiderivative.")
    if a is not None:
        sign = 1
        low, high = a, b
        if float(a) > float(b):
            low, high, sign = b, a, -1
        value, problem = (sp.Integer(0), None) if a == b else best_value(
            None if exact is None else sign * exact, f, low, high)
        lines += ["", f"Definite integral from {calc_text(a)} to {calc_text(b)}:"]
        if problem:
            lines.append(PROBLEMS[problem])
        else:
            value = sign * value
            lines.append(f"∫ f(x) dx = {calc_value(value)}")
            if a.is_finite and b.is_finite and a != b:
                lines.append(f"Average value of f = {calc_value(sp.simplify(value / (b - a)))}")

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "y")
        ends = [float(q) for q in (a, b) if q is not None and q.is_finite]
        low, high = window(ends, None, (-5, 5))
        if a is not None and len(ends) < 2:
            low, high = min(low, -5), max(high, 5)
        xs = np.linspace(low, high, 3000)
        drawn = [curve(ax, f, xs, color=INK.BLUE, label="f(x)")]
        if a is not None:
            part = (xs >= min(float(a), float(b))) & (xs <= max(float(a), float(b)))
            ax.fill_between(xs, 0, drawn[0], where=part, color=INK.BLUE, alpha=0.25,
                            label="Area (below the axis counts as negative)")
        elif F is not None:
            try:
                drawn.append(curve(ax, F, xs, color=INK.ORANGE, ls="--",
                                   label="Antiderivative (C = 0)"))
            except Exception:           # a special function that numpy cannot draw
                pass
        finish(fig, ax, drawn)
        ax.set_title("Integral", fontsize=11)
    return lines, plot


def do_limit(texts):
    f = read_function(texts.get("f", ""))
    text = normalize(texts.get("a", "")).strip()
    only = ""
    if re.search(r"[\d)ie][+-]$", text) and not INFINITE.match(text):   # such as 0+
        only, text = text[-1], text[:-1]
    a = read_point(text, "x approaches", infinite=True)
    g, sides = real_f(f), []
    if a.is_infinite:
        sides = [("-" if a == sp.oo else "+", 1 if a == sp.oo else -1)]
        steps = [10.0, 100.0, 1000.0, 10000.0]
        points = {sides[0][0]: [sides[0][1] * s for s in steps]}
    else:
        sides = [(s, q) for s, q in (("-", -1), ("+", 1)) if only in ("", s)]
        points = {s: [float(a) + q * h for h in (0.1, 0.01, 0.001, 0.0001)]
                  for s, q in sides}
    # a side where the function does not exist has no limit, such as ln(x) at 0-
    def exists(p):
        value = sp.N(f.subs(RX, sp.Rational(str(round(p, 12)))), 17)
        return value.is_finite and is_real(value)
    live = [s for s, _ in sides if any(exists(p) for p in points[s][-2:])]
    top, bottom = sp.fraction(sp.together(f))
    tasks = [("limit", f, a, sp.Symbol(s)) for s in live]
    if bottom.has(RX) and live:
        tasks += [("limit", q, a, sp.Symbol(live[-1])) for q in (top, bottom)]
    done = calc(*tasks) if tasks else []
    results = dict(zip(live, done))
    lines = [f"f(x) = {calc_text(f)}", f"x → {calc_text(a)}{only}", ""]
    ends = done[len(live):]
    if len(ends) == 2 and None not in ends:
        if ends[0] == 0 and ends[1] == 0:
            lines += ["Form 0/0: L'Hopital's rule can be used.", ""]
        elif all(q.is_infinite for q in ends):
            lines += ["Form ∞/∞: L'Hopital's rule can be used.", ""]

    def words(v):
        if v is None:
            return "not found"
        if v.has(sp.AccumBounds, sp.nan, sp.zoo) or v.has(sp.I):
            return "does not exist"
        return calc_value(v)
    names = {"-": "From the left", "+": "From the right"}
    if not a.is_infinite:
        for s, _ in sides:
            lines.append(f"{names[s]}: " + (words(results[s]) if s in live
                                            else "f is not defined on this side"))
    values = [results[s] for s in live]
    answer = None
    if not live:
        lines += ["", "The function is not defined near this point."]
    elif None in values:
        lines += ["", "No exact limit was found. See the table below."]
    elif any(words(v) == "does not exist" for v in values):
        lines += ["", "The limit does not exist: the function keeps oscillating."
                  if a.is_infinite or f.has(sp.sin, sp.cos) else "The limit does not exist."]
    elif len(values) == 2 and values[0] != values[1] and \
            (values[0].is_infinite or values[1].is_infinite
             or abs(float(sp.N(values[0] - values[1]))) > 1e-9):
        lines += ["", "The limit does not exist: the two sides are different."]
    else:
        answer = values[0]
        lines += ["", f"Limit = {calc_value(answer)}"]
    lines += ["", "Values near the point:"]
    for s in live:
        for p in points[s]:
            v = float(g(p))
            lines.append(f"x = {p:<10.6g} f(x) = "
                         + (digits_text(v) if np.isfinite(v) else "too large to compute"))

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "f(x)")
        if a.is_infinite:
            xs = np.linspace(0, 50, 4000) * (1 if a == sp.oo else -1)
        else:
            xs = float(a) + np.linspace(-4, 4, 4000)
        ys = curve(ax, f, xs, color=INK.BLUE, label="f(x)")
        if answer is not None and answer.is_finite:
            v = float(sp.N(answer))
            ax.axhline(v, color=INK.ORANGE, ls="--", lw=1.3, label=f"Limit = {v:.5g}")
            if not a.is_infinite:
                ax.plot(float(a), v, "o", color=INK.RED, ms=9, mfc="white", mew=2, zorder=5)
        if not a.is_infinite:
            ax.axvline(float(a), color=INK.RED, ls=":", lw=1.2, label=f"x = {float(a):.5g}")
        finish(fig, ax, [ys])
        ax.set_title("Limit", fontsize=11)
    return lines, plot


def taylor_text(coeffs, center):
    """1 - x²/2 + ...  written from the lowest power to the highest."""
    base = "x" if center == 0 else \
        "(" + calc_text(RX - center) + ")"
    out = ""
    for k, c in enumerate(coeffs):
        if c == 0:
            continue
        minus = float(sp.N(c)) < 0
        c = -c if minus else c
        top, bottom = sp.fraction(sp.together(c))
        power = "" if k == 0 else base if k == 1 else calc_text(f"{base}^{k}")
        head = calc_text(top)
        head = f"({head})" if top.is_Add else head
        word = power if power and top == 1 else head + ("·" + power if power else "")
        word += "" if bottom == 1 else f"/{calc_text(bottom)}"
        out += (" - " if minus else " + ") + word if out else ("-" if minus else "") + word
    return out or "0"


def do_taylor(texts):
    f = read_function(texts.get("f", ""))
    a = read_point(texts.get("a"), "Center", 0)
    n = read_count(texts.get("n"), "Degree", 5, 1, 15)
    coeffs, = calc(("taylor", f, a, n))
    if coeffs is None or any(not c.is_finite or not is_real(sp.N(c)) for c in coeffs):
        raise UserError("There is no Taylor series at this center:\n"
                        "the function or its derivatives do not exist there.")
    poly = lambda m: sum(c * (RX - a) ** k for k, c in enumerate(coeffs[:m + 1]))
    lines = [f"f(x) = {calc_text(f)}", f"Center: {calc_value(a)}    Degree: {n}", "",
             "Formula:", "f(x) ≈ Σ f^(k)(a)/k! · (x - a)^k", "", "Coefficients f^(k)(a)/k!:"]
    lines += [f"k = {k}:  {calc_value(c)}" for k, c in enumerate(coeffs)]
    lines += ["", "Taylor polynomial:" if a != 0 else "Maclaurin polynomial:",
              f"f(x) ≈ {taylor_text(coeffs, a)}", "", "Accuracy:"]
    F, P = real_f(f), real_f(poly(n))
    for h in (0.1, 0.5, 1):
        p = float(a) + h
        if np.isfinite(F(p)):
            lines.append(f"x = {p:.4g}:  f = {digits_text(float(F(p)))}, "
                         f"polynomial = {digits_text(float(P(p)))}")

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "y")
        xs = np.linspace(float(a) - 5, float(a) + 5, 2500)
        ys = curve(ax, f, xs, color=INK.BLUE, lw=3, label="f(x)")
        used = [k for k, c in enumerate(coeffs) if k and c != 0]
        for k, color in zip(used[:1] + used[1:-1][-1:] + used[1:][-1:],
                            (INK.ORANGE, INK.GREEN, INK.RED)):
            curve(ax, poly(k), xs, color=color, ls="--", lw=1.5, label=f"Degree {k}")
        ax.plot(float(a), float(sp.N(coeffs[0])), "o", color=INK.RED, ms=8, zorder=5)
        finish(fig, ax, [ys], np.abs(xs - float(a)) < 2)
        ax.set_title("Taylor polynomials", fontsize=11)
    return lines, plot


def exact_point(r, options):
    """Replaces 1.4142136 by √2 when the exact solution is known."""
    for e in options or ():
        try:
            if is_real(sp.N(e)) and abs(float(sp.N(e)) - r) < 1e-6 * max(1, abs(r)):
                return e
        except TypeError:
            continue
    turn = sp.Rational(r / np.pi).limit_denominator(12)
    if turn and abs(float(turn * sp.pi) - r) < 1e-9 * max(1, abs(r)):
        return turn * sp.pi
    near = sp.Rational(str(round(r, 6)))
    return near if abs(float(near) - r) < 1e-10 else sp.Float(r, 15)


def do_study(texts):
    f = read_function(texts.get("f", ""))
    chosen = any(texts.get(k, "").strip() for k in "ab")
    a, b = read_interval(texts) if chosen else (sp.Integer(-10), sp.Integer(10))
    low, high = float(a), float(b)
    d1 = derive(f)
    d2 = derive(d1)
    done = calc(("short", d1), ("short", d2), ("limit", f, -sp.oo, sp.Symbol("+")),
                ("limit", f, sp.oo, sp.Symbol("-")), ("solve", f), ("solve", d1),
                ("solve", d2))
    d1, d2 = (raw if short is None else short for raw, short in zip((d1, d2), done))
    F = real_f(f)
    # the derivatives count only where f itself exists
    F1, F2 = (lambda u, g=real_f(d): np.where(np.isfinite(F(u)), g(u), np.nan)
              for d in (d1, d2))
    if not np.isfinite(F(np.linspace(low, high, 999))).any():
        raise UserError("The function is not defined on this interval.")

    def roots(g):
        out = scan_real(g, low, high)
        for p, q in ((low, low + 1e-3), (high, high - 1e-3)):   # a root at an end
            if abs(g(p)) < 1e-12 and abs(g(q)) > 1e-7 and \
                    all(abs(p - r) > 1e-5 for r in out):
                out.append(p)
        return sorted(out)
    poles = find_poles(f, low, high)
    # where the function starts or stops to exist, such as 0 for ln(x)
    grid, edges = np.linspace(low, high, 4002), []
    ok = np.isfinite(F(grid))
    for k in np.flatnonzero(ok[1:] != ok[:-1]):
        p, q = grid[k], grid[k + 1]
        for _ in range(50):
            m = (p + q) / 2
            p, q = (m, q) if np.isfinite(F(m)) == ok[k] else (p, m)
        edges.append(p)
    zeros, turns = roots(F), [r for r in roots(F1) if np.isfinite(F(r))]
    cuts = sorted([low, high, *poles, *edges, *turns])

    def side_signs(g, r):
        others = [abs(r - q) for q in cuts if abs(r - q) > 1e-6]
        h = min([1e-2, *[q / 3 for q in others]])
        return float(np.sign(g(r - h))), float(np.sign(g(r + h)))
    lines = [f"f(x) = {calc_text(f)}", f"Interval: from {calc_text(a)} to {calc_text(b)}", "",
             f"f'(x) = {calc_text(d1)}", f"f''(x) = {calc_text(d2)}"]
    say = lambda title, items, none: lines.extend(
        ["", title] + (items[:12] + (["..."] if len(items) > 12 else []) or [none]))
    constant = f.is_number
    say("Zeros:", [] if constant else
        [f"x = {calc_value(exact_point(r, done[4]))}" for r in zeros], "none")
    marks, items = [], []
    for r in [] if constant else turns:
        kind = {(1, -1): "local maximum", (-1, 1): "local minimum"}.get(
            side_signs(F1, r), "neither maximum nor minimum")
        e = exact_point(r, done[5])
        items += [f"x = {calc_value(e)}", f"   f = {calc_value(f.subs(RX, e))}  ({kind})"]
        marks.append((r, float(F(r)), INK.RED))
    say("Critical points:", items, "none")
    items = []
    for r in roots(F2):
        s = side_signs(F2, r)
        if s[0] * s[1] < 0 and low < r < high and np.isfinite(F(r)):
            e = exact_point(r, done[6])
            items += [f"x = {calc_value(e)}", f"   f = {calc_value(f.subs(RX, e))}"]
            marks.append((r, float(F(r)), INK.GREEN))
    say("Inflection points:", items, "none")
    for title, want in (("Increasing on:", 1), ("Decreasing on:", -1)):
        parts = []
        for p, q in zip(cuts, cuts[1:]):
            if q - p > 1e-6 and np.sign(F1((p + q) / 2)) == want:
                if parts and abs(parts[-1][1] - p) < 1e-9 and np.isfinite(F(p)) \
                        and p not in poles:
                    parts[-1][1] = q
                else:
                    parts.append([p, q])
        say(title, [f"({round(p, 9) + 0:.6g}, {round(q, 9) + 0:.6g})" for p, q in parts], "nowhere")
    asymptotes = [f"x = {calc_value(exact_point(p, None))}  (vertical)" for p in poles]
    flat = []
    for v, where in ((done[2], -1e6), (done[3], 1e6)):
        if v is not None and not v.has(sp.AccumBounds) and v.is_finite \
                and v.is_real and not constant and \
                np.isfinite(F(where)) and v not in flat:
            flat.append(v)
    say("Asymptotes:", asymptotes + [f"y = {calc_value(v)}  (horizontal)" for v in flat],
        "none found")
    if chosen and not poles and ok.all():
        points = sorted({low, high, *turns}, key=lambda r: float(F(r)))
        lines += ["", "On this interval:"]
        for word, r in (("Largest value", points[-1]), ("Smallest value", points[0])):
            e = {low: a, high: b}.get(r, exact_point(r, done[5]))
            lines.append(f"{word}: {calc_value(f.subs(RX, e))}  at x = {calc_text(e)}")

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "f(x)")
        left, right = (low, high) if chosen else window(
            [m[0] for m in marks if abs(m[0]) < 9] + zeros + poles, None, (-5, 5))
        xs = np.linspace(max(left, low), min(right, high), 4000)
        ys = curve(ax, f, xs, color=INK.BLUE, label="f(x)")
        for color, name in ((INK.RED, "Critical points"), (INK.GREEN, "Inflection points")):
            some = [(p, q) for p, q, c in marks if c == color and xs[0] <= p <= xs[-1]]
            if some:
                ax.plot(*zip(*some), "o", color=color, ms=8, zorder=5, label=name)
        for k, p in enumerate(poles):
            ax.axvline(p, color=INK.ORANGE, ls="--", lw=1.2, label="" if k else "Asymptote")
        for v in flat:
            ax.axhline(float(sp.N(v)), color=INK.ORANGE, ls="--", lw=1.2,
                       label="" if poles else "Asymptote")
        here = [q for p, q, _ in marks if xs[0] <= p <= xs[-1]]
        near = np.zeros(len(xs), bool)
        for p, *_ in marks:
            near |= np.abs(xs - p) < 0.6
        finish(fig, ax, [ys, np.array(here * 100)] if here and not near.any() else [ys],
               near if near.any() else None)
        ax.set_title("Function study", fontsize=11)
    return lines, plot


def do_area(texts):
    f = read_function(texts.get("f", ""))
    g = read_function(texts.get("g", "") or "0", "g(x)")
    gap = f - g
    given = [texts.get(k, "").strip() for k in "ab"]
    if any(given) and not all(given):
        raise UserError("Enter both 'From' and 'To', or leave both empty.")
    if all(given):
        a, b = read_interval(texts)
        meet = scan_real(real_f(gap), float(a), float(b))
    else:
        meet = scan_real(real_f(gap), -20, 20)
        if len(meet) < 2:
            raise UserError("The curves do not meet at two points. Enter From and To.")
        many = len(meet) > 4
        if many:                                # such as sin and cos: take one part
            k = min(max(int(np.searchsorted(meet, 0.0)), 1), len(meet) - 1)
            meet = meet[k - 1:k + 1]
    options, = calc(("solve", gap))
    points = [exact_point(r, options) for r in meet]
    if all(given):
        points = [a, *[p for p in points
                       if float(a) + 1e-9 < float(p) < float(b) - 1e-9], b]
    a, b = points[0], points[-1]
    if not all(given) and many:
        note = ["The curves meet many times. This is the part near x = 0.",
                "Enter From and To for another part.", ""]
    else:
        note = []
    done = calc(*[("integrate", gap, RX, p, q) for p, q in zip(points, points[1:])])
    lines = [f"f(x) = {calc_text(f)}", f"g(x) = {calc_text(g)}", "", "Formula:",
             "Area = ∫ |f(x) - g(x)| dx", "", *note]
    lines += [f"The curves meet at x = {calc_value(exact_point(r, options))}" for r in meet[:10]]
    total = sp.Integer(0)
    for p, q, exact in zip(points, points[1:], done):
        value, problem = best_value(exact, gap, p, q)
        if problem:
            raise UserError(PROBLEMS[problem].replace("integral", "area"))
        value = sp.Abs(value)
        total += value
        if len(points) > 2:
            lines.append(f"From {calc_text(p)} to {calc_text(q)}: {calc_value(value)}")
    lines += ["", f"Area from {calc_text(a)} to {calc_text(b)} = "
                  f"{calc_value(sp.simplify(total))}"]

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "y")
        low, high = float(a), float(b)
        pad = 0.25 * (high - low)
        xs = np.linspace(low - pad, high + pad, 2500)
        one = curve(ax, f, xs, color=INK.BLUE, label="f(x)")
        two = curve(ax, g, xs, color=INK.ORANGE, label="g(x)")
        ax.fill_between(xs, one, two, where=(xs >= low) & (xs <= high), color=INK.GREEN,
                        alpha=0.3, label="Area")
        finish(fig, ax, [one, two])
        ax.set_title("Area between curves", fontsize=11)
    return lines, plot


def do_length(texts):
    f = read_function(texts.get("f", ""))
    a, b = read_interval(texts)
    d = sp.diff(f, RX)
    inside = sp.sqrt(sp.expand(1 + d ** 2))
    exact, slope = calc(("integrate", inside, RX, a, b), ("short", d))
    value, problem = best_value(exact, inside, a, b)
    lines = [f"f(x) = {calc_text(f)}", f"f'(x) = {calc_text(slope or d)}", "",
             "Formula:", "L = ∫ √(1 + f'(x)²) dx", ""]
    lines.append(PROBLEMS[problem].replace("integral", "arc length") if problem else
                 f"L from {calc_text(a)} to {calc_text(b)} = {calc_value(value)}")

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "y")
        low, high = float(a), float(b)
        pad = 0.25 * (high - low)
        ys = curve(ax, f, np.linspace(low - pad, high + pad, 2000), color="#999", lw=1.2)
        curve(ax, f, np.linspace(low, high, 2000), color=INK.RED, lw=3.5, label="Arc")
        finish(fig, ax, [ys])
        ax.set_title("Arc length", fontsize=11)
    return lines, plot


def do_solid(texts):
    f = read_function(texts.get("f", ""))
    a, b = read_interval(texts)
    d = sp.diff(f, RX)
    jobs = [("Around the x axis (disks):", "V = π ∫ f(x)² dx", "V", sp.pi * f ** 2)]
    if float(a) >= 0:
        jobs.append(("Around the y axis (shells):", "V = 2π ∫ x·|f(x)| dx", "V",
                     2 * sp.pi * RX * sp.Abs(f)))
    jobs.append(("Surface around the x axis:", "S = 2π ∫ |f(x)|·√(1 + f'(x)²) dx", "S",
                 2 * sp.pi * sp.Abs(f) * sp.sqrt(1 + d ** 2)))
    # without a change of sign |f| is f or -f, which is easier to integrate
    vals = real_f(f)(np.linspace(float(a), float(b), 801))
    vals = vals[np.isfinite(vals)]
    if (vals >= 0).all() or (vals <= 0).all():
        jobs = [(p, q, r, e.subs(sp.Abs(f), f if (vals >= 0).all() else -f))
                for p, q, r, e in jobs]
    done = calc(*[("integrate", e, RX, a, b) for *_, e in jobs])
    lines = [f"f(x) = {calc_text(f)}", f"x from {calc_text(a)} to {calc_text(b)}"]
    for (title, formula, name, e), exact in zip(jobs, done):
        value, problem = best_value(exact, e, a, b)
        lines += ["", title, "   " + formula,
                  PROBLEMS[problem] if problem else f"{name} = {calc_value(value)}"]
    if float(a) < 0:
        lines += ["", "For the volume around the y axis, start from x = 0 or more."]

    def plot(fig):
        ax = fig.add_subplot(111, projection="3d")
        xs, u = np.linspace(float(a), float(b), 120), np.linspace(0, 2 * np.pi, 60)
        r = np.abs(real_f(f)(xs))
        r[~np.isfinite(r)] = 0
        X, U = np.meshgrid(xs, u)
        ax.plot_surface(X, r * np.cos(U), r * np.sin(U), color=INK.BLUE, alpha=0.45,
                        linewidth=0, rcount=60, ccount=120)
        ax.plot(xs, 0 * xs, r, color=INK.RED, lw=3, label="f(x)")
        ax.plot([xs[0], xs[-1]], [0, 0], [0, 0], color="#333", lw=1.5, label="x axis")
        ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
        ax.set_title("Solid of revolution around the x axis", fontsize=11)
        ax.legend(fontsize=9)
    return lines, plot


def draw_surface(ax, f, xs, ys):
    X, Y = np.meshgrid(xs, ys)
    Z = real_f(f, RX, RY)(X, Y)
    good = Z[np.isfinite(Z)]
    if good.size:
        low, high = np.percentile(good, [2, 98])
        pad = 0.3 * (high - low) or 1
        Z = np.where((Z < low - pad) | (Z > high + pad), np.nan, Z)
    ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.75, linewidth=0, rcount=60, ccount=60)
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")


def do_partial(texts):
    f = read_function(texts.get("f", ""), "f(x, y)", (RX, RY))
    typed = [texts.get(k, "").strip() for k in "ab"]
    if any(typed) and not all(typed):
        raise UserError("Enter both x and y of the point, or leave both empty.")
    raw = {"fx": sp.diff(f, RX), "fy": sp.diff(f, RY), "fxx": sp.diff(f, RX, 2),
           "fyy": sp.diff(f, RY, 2), "fxy": sp.diff(f, RX, RY)}
    nice = {k: raw[k] if v is None else v
            for k, v in zip(raw, calc(*[("short", e) for e in raw.values()]))}
    lines = [f"f(x, y) = {calc_text(f)}", "", "Partial derivatives:"]
    lines += [f"{k} = {calc_text(e)}" for k, e in nice.items()]
    lines += ["", "Gradient:", f"∇f = ({calc_text(nice['fx'])}, {calc_text(nice['fy'])})"]
    point = None
    if all(typed):
        p, q = (read_point(t, n) for t, n in zip(typed, ("Point x", "Point y")))
        at = {RX: p, RY: q}
        v = {k: e.subs(at) for k, e in {"f": f, **nice}.items()}
        lines += ["", f"At ({calc_text(p)}, {calc_text(q)}):"]
        if not all(e.is_finite and is_real(sp.N(e)) for e in v.values()):
            lines.append("The function or a derivative does not exist at this point.")
        else:
            lines += [f"{k} = {calc_value(e)}" for k, e in v.items()]
            plane = sp.expand(v["f"] + v["fx"] * (RX - p) + v["fy"] * (RY - q))
            lines += ["", "Tangent plane:", f"z = {calc_text(plane)}",
                      f"Steepest slope |∇f| = "
                      f"{calc_value(sp.sqrt(v['fx'] ** 2 + v['fy'] ** 2))}"]
            if v["fx"] == 0 and v["fy"] == 0:
                D = sp.simplify(v["fxx"] * v["fyy"] - v["fxy"] ** 2)
                size = float(sp.N(D))
                kind = "saddle point" if size < 0 else "the test gives no answer" \
                    if size == 0 else "local minimum" if float(sp.N(v["fxx"])) > 0 \
                    else "local maximum"
                lines += ["", "Critical point, D = fxx·fyy - fxy²",
                          f"D = {calc_value(D)}: {kind}"]
            point = (float(p), float(q), float(sp.N(v["f"])), plane)

    def plot(fig):
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
        cx, cy = point[:2] if point else (0, 0)
        draw_surface(ax, f, np.linspace(cx - 3, cx + 3, 90), np.linspace(cy - 3, cy + 3, 90))
        if point:
            X, Y = np.meshgrid(np.linspace(cx - 1, cx + 1, 5), np.linspace(cy - 1, cy + 1, 5))
            ax.plot_surface(X, Y, real_f(point[3], RX, RY)(X, Y), color=INK.ORANGE, alpha=0.6,
                            zorder=5)
            ax.scatter(*point[:3], color=INK.RED, s=60, depthshade=False, zorder=10)
        ax.set_title("Surface" + (" and tangent plane" if point else ""), fontsize=11)
    return lines, plot


def do_double(texts):
    from scipy.integrate import dblquad
    f = read_function(texts.get("f", ""), "f(x, y)", (RX, RY))
    a, b = read_interval(texts)
    c, d = (read_function(texts.get(k, ""), name) for k, name in
            (("c", "y from"), ("d", "y to")))
    low, high = real_f(c), real_f(d)
    xs = np.linspace(float(a), float(b), 401)
    if not (low(xs) <= high(xs) + 1e-9).all():
        raise UserError("'y from' must be smaller than 'y to' on the whole interval.")
    F = real_f(f, RX, RY)
    # a sample of the region, to find points where f does not exist
    part = np.linspace(0, 1, 42)[1:-1, None]
    Y = low(xs)[1:-1] * (1 - part) + high(xs)[1:-1] * part
    if not np.isfinite(F(np.broadcast_to(xs[1:-1], Y.shape), Y)).all():
        raise UserError("The function is not defined on the whole region.")
    exact, = calc(("integrate", f, RY, c, d, RX, a, b))
    with warnings.catch_warnings(record=True) as problems:
        warnings.simplefilter("always")
        value, error = dblquad(lambda v, u: float(F(u, v)), float(a), float(b),
                               lambda u: float(low(u)), lambda u: float(high(u)),
                               epsabs=1e-7, epsrel=1e-7)
    if problems or not np.isfinite(value) or error > 1e-4 * max(1, abs(value)):
        value = None
    if exact is not None and (exact.has(sp.Integral, sp.oo, sp.nan, sp.zoo)
                              or not is_real(sp.N(exact)) or value is None
                              or abs(float(sp.N(exact)) - value) > 1e-4 * max(1, abs(value))):
        exact = None
    lines = [f"f(x, y) = {calc_text(f)}",
             f"x from {calc_text(a)} to {calc_text(b)}",
             f"y from {calc_text(c)} to {calc_text(d)}", "", "Formula:",
             "V = ∫ ( ∫ f(x, y) dy ) dx", ""]
    lines.append(PROBLEMS["unsure"] if value is None else
                 f"V = {calc_value(exact if exact is not None else sp.Float(value, 10))}")

    def plot(fig):
        ax = fig.add_subplot(111, projection="3d")
        u = np.linspace(float(a), float(b), 60)
        w = np.linspace(0, 1, 60)[:, None]
        X = np.broadcast_to(u, (60, 60))
        Y = low(u) * (1 - w) + high(u) * w
        ax.plot_surface(X, Y, F(X, Y), cmap="viridis", alpha=0.75, linewidth=0)
        ax.plot_surface(X, Y, 0 * Y, color=INK.ORANGE, alpha=0.35)
        ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
        ax.set_title("Volume between the surface and the flat region", fontsize=11)
    return lines, plot


def do_series(texts):
    text = re.sub(r"(\d+|\bn|\([^()]*\))\s*!", r" factorial(\1) ", texts.get("f", ""))
    term = read_function(text, "the term a(n)", (RN,),
                         {"n": RN, "factorial": sp.factorial})
    start = read_count(texts.get("a"), "Start n", 1, 0, 1000)
    end = read_point(texts.get("b"), "End n", sp.oo, infinite=True)
    if end != sp.oo and (not end.is_integer or not start <= end <= 100000):
        raise UserError("End n must be inf, or a whole number from the start to 100000.")
    terms, last = [], int(min(float(end), start + 99))
    for k in range(start, last + 1):
        v = sp.N(term.subs(RN, k), 17)
        if not v.is_finite or not is_real(v):
            raise UserError(f"The term does not exist for n = {k}. Change the start.")
        terms.append(float(sp.re(v)))
    sums = np.cumsum(terms)
    lines = [f"a(n) = {calc_text(term)}", f"n from {start} to {calc_text(end)}", "",
             "First terms: " + ", ".join(calc_text(sp.nsimplify(term.subs(RN, start + k)))
                                         for k in range(min(5, len(terms)))), ""]
    total = None
    if end == sp.oo:
        total, ok, size = calc(("sum", term, start, end), ("converges", term, start),
                               ("limit", term.subs(RN, sp.Symbol("x", real=True)), sp.oo,
                                sp.Symbol("-")))
        if size is not None and (size.is_infinite or (size.is_finite and size != 0)):
            lines.append(f"The terms go to {calc_text(size)}, not to 0.")
            ok = sp.false
        if ok == sp.false:
            total = None
            lines.append("The series diverges: it has no finite sum.")
        elif ok == sp.true:
            lines.append("The series converges.")
        else:
            lines.append("I could not decide if the series converges.")
            total = None
    else:
        total, = calc(("sum", term, start, end))
    if total is not None and (total.has(sp.Sum, sp.oo, sp.nan, sp.zoo)
                              or total.free_symbols or not is_real(sp.N(total))):
        total = None
    if total is not None:
        lines.append(f"Sum = {calc_value(total)}")
    elif end != sp.oo:
        lines.append(f"Sum = {number(float(sp.N(sp.Sum(term, (RN, start, end)))))}")
    lines += ["", "Partial sums:"]
    lines += [f"up to n = {start + k - 1}:  {digits_text(sums[k - 1])}"
              for k in (1, 2, 3, 5, 10, 20, 50, 100) if k <= len(sums)]

    def plot(fig):
        ax = fig.add_subplot(111)
        axes_style(ax, "n", "")
        count = min(len(sums), 40)
        ns = start + np.arange(count)
        ax.bar(ns, terms[:count], color=INK.ORANGE, alpha=0.6, label="Terms a(n)")
        ax.plot(ns, sums[:count], "o-", color=INK.BLUE, ms=4, label="Partial sums")
        if total is not None:
            ax.axhline(float(sp.N(total)), color=INK.RED, ls="--", lw=1.3, label="Sum")
        fig.legend(fontsize=9, loc="outside lower center", ncols=3)
        ax.set_title("Series", fontsize=11)
    return lines, plot


# Every calculator: its function and its boxes (symbol, name, example value).
# Boxes for functions take the whole width.
WIDE = ("f", "g")
CALCULATORS = {
    "Derivative": (do_derivative, [
        ("f", "f(x)", "x^3 - 3x"), ("n", "Order", "1"), ("a", "At x = (optional)", "2")]),
    "Integral": (do_integral, [
        ("f", "f(x)", "x^2"), ("a", "From (optional)", "0"), ("b", "To (optional)", "3")]),
    "Limit": (do_limit, [
        ("f", "f(x)", "sin(x)/x"), ("a", "x → (0, 0+, inf)", "0")]),
    "Function study (max, min, inflection)": (do_study, [
        ("f", "f(x)", "x^3 - 3x"), ("a", "From (optional)", ""),
        ("b", "To (optional)", "")]),
    "Taylor series": (do_taylor, [
        ("f", "f(x)", "e^x"), ("a", "Center", "0"), ("n", "Degree", "4")]),
    "Area between curves": (do_area, [
        ("f", "f(x)", "x + 2"), ("g", "g(x)", "x^2"), ("a", "From (optional)", ""),
        ("b", "To (optional)", "")]),
    "Arc length": (do_length, [
        ("f", "f(x)", "x^2"), ("a", "From", "0"), ("b", "To", "1")]),
    "Solid of revolution": (do_solid, [
        ("f", "f(x)", "sqrt(x)"), ("a", "From", "0"), ("b", "To", "4")]),
    "Infinite series": (do_series, [
        ("f", "Term a(n)", "1/n^2"), ("a", "Start n", "1"), ("b", "End n (or inf)", "inf")]),
    "Partial derivatives": (do_partial, [
        ("f", "f(x, y)", "x^2 + x*y + y^2"), ("a", "Point x (optional)", "1"),
        ("b", "Point y (optional)", "1")]),
    "Double integral": (do_double, [
        ("f", "f(x, y)", "x*y"), ("a", "x from", "0"), ("b", "x to", "1"),
        ("c", "y from", "0"), ("d", "y to", "x")]),
}
CALC_TOPICS = [*CALCULATORS, *CALCULUS]


def formula_text(s):
    """The text of a formula:  abs(x) becomes |x|  and  sqrt(x) becomes √x."""
    return calc_text(s.replace("abs(", "Abs("))


def calc_fields(topic, index):
    """The calculator behind a topic, and its boxes: [(symbol, name, value)]."""
    if topic in CALCULATORS:
        return topic, CALCULATORS[topic][1]
    _, name, example = CALCULUS[topic][index][:3]
    if name is None:
        return None, []
    return name, [(s, text, example.get(s, "")) for s, text, _ in CALCULATORS[name][1]]


def solve_calc(topic, index, texts):
    """
    topic : one of CALC_TOPICS
    index : the number of the chosen formula (for topics from CALCULUS)
    texts : what the user typed, such as {"f": "x^2", "a": "0", "b": "3"}
    Returns (result lines, plot function or None)
    """
    name, _ = calc_fields(topic, index)
    if topic in CALCULATORS:
        return CALCULATORS[name][0](texts)
    chosen, _, _, *note = CALCULUS[topic][index]
    head = [formula_text(chosen), *note, ""]
    every = ["", f"{topic}"] + [("> " if k == index else "  ") + formula_text(q)
                                for k, (q, *_) in enumerate(CALCULUS[topic])]
    if name is None:
        return head + ["This formula is for reference: it has no calculator."] + every, None
    lines, plot = CALCULATORS[name][0](texts)
    return head + [f"Worked example ({name}):", ""] + lines + every, plot
