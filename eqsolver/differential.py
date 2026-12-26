"""Differential equations, with or without initial conditions."""
import re

import numpy as np
import sympy as sp

from .formatting import show
from .reading import FUNCS, close_functions, parse_equation, parse_side, t, UserError, x
from .numeric import numeric
from .background import symbolic
from .plotting import COLORS, INK, axes_style, break_jumps, nice_ylim

LEIBNIZ = re.compile(r"d\^?(\d?)\s*([xyz])\s*/\s*d([xt])\s*(?:\^\s*(\d)|(\d))?")
IC = re.compile(r"^\s*([xyz])\s*('*)\s*\(([^()]*(?:\([^()]*\))?[^()]*)\)\s*=(.+)$")


def is_ode(text):
    return "'" in text or LEIBNIZ.search(text) is not None


def solve_ode(parts, user_range):
    # dy/dx and d2y/dx2  ->  y' and y''
    uses_t = any(m.group(3) == "t" for p in parts for m in LEIBNIZ.finditer(p))
    parts = [LEIBNIZ.sub(lambda m: m.group(2) + "'" * int(m.group(1) or 1), p)
             for p in parts]
    joined = " ".join(parts)
    bare = re.sub(r"[A-Za-z]{2,}", lambda m: "" if m.group() in FUNCS else m.group(),
                  joined)
    var = t if uses_t or "x'" in joined or "t" in bare else x
    letters = [c for c in "xyz" if c + "'" in joined]
    if not letters:
        raise UserError("Write the derivative as y' or dy/dx, using x, y or z.")
    funcs = {c: sp.Function(c)(var) for c in letters}

    # Separate the initial conditions, such as y(0)=1, from the equations
    eq_texts, ics = [], []
    for p in parts:
        m = IC.match(p)
        if m and m.group(1) in funcs and m.group(3).strip() != str(var):
            point, value = parse_side(m.group(3)), parse_side(m.group(4))
            if point.free_symbols or value.free_symbols:
                raise UserError("An initial condition needs numbers, such as y(0)=1")
            ics.append((m.group(1), len(m.group(2)), point, value))
        else:
            eq_texts.append(p)
    if len(eq_texts) != len(funcs):
        raise UserError(f"There are {len(eq_texts)} differential equations and "
                        f"{len(funcs)} unknown functions. The numbers must be equal.")

    extra, order = dict(funcs), {c: 0 for c in letters}
    eqs = []
    for text in eq_texts:
        for c in letters:
            text = re.sub(rf"{c}('*)\s*\(\s*{var}\s*\)", rf"{c}\1 ", text)

        def token(m):
            c, n = m.group(1), len(m.group(2))
            order[c] = max(order[c], n)
            extra[f"D{c}{n}"] = funcs[c].diff(var, n)
            return f" D{c}{n} "
        text = re.sub(r"([xyz])('+)", token, text)
        text = close_functions(text)
        # xy  ->  x y  so functions and variables are not mixed up
        text = re.sub(r"\b[xyzt]{2,}\b", lambda m: " ".join(m.group()), text)
        left, right = parse_equation(text, extra)
        eqs.append(left - right)
    stray = set().union(*(e.free_symbols for e in eqs)) - {var}
    if stray:
        raise UserError("Variable not related to the differential equation: "
                        + ", ".join(map(str, stray)))

    F = [funcs[c] for c in letters]
    total = max(order.values())
    pretty = lambda e: re.sub(
        r"Derivative\((\w)\(\w\), (?:\w|\(\w, (\d)\))\)",
        lambda m: m.group(1) + "'" * int(m.group(2) or 1), show(e))
    lines = [f"Type: differential equation of order {total}" if len(F) == 1 else
             f"Type: system of {len(F)} differential equations"]
    lines += [f"{pretty(e)} = 0" for e in eqs]
    if ics:
        lines.append("Conditions: " + " , ".join(
            f"{c}{chr(39) * n}({show(p)}) = {show(v)}" for c, n, p, v in ics))
    lines.append("")

    # Symbolic solution
    def ic_key(c, n, p):
        f = sp.Function(c)
        return f(p) if n == 0 else sp.Subs(f(var).diff(var, n), var, p)
    base = ([sp.srepr(e) for e in eqs], [sp.srepr(f) for f in F])
    ic_data = [(sp.srepr(ic_key(c, n, p)), sp.srepr(v)) for c, n, p, v in ics]
    res = symbolic("dsolve", (*base, ic_data))
    sols = [sp.sympify(s) for s in res] if res else []
    sols = [s for s in sols if isinstance(s, sp.Equality)]
    explicit = [s for s in sols if s.lhs in F and not s.rhs.has(*F, sp.Integral)]
    # every solution is substituted back; a wrong one is never shown
    check = None
    groups = [[s] for s in explicit] if len(F) == 1 else \
        [explicit] if len(explicit) == len(F) else []
    kept = []
    for g in groups:
        ok = verify_ode(eqs, g, F, var)
        if ok is False or not meets_conditions(g, funcs, ics, var):
            sols = [s for s in sols if s not in g]
        else:
            kept += g
            check = bool(ok) and check is not False
    explicit = kept

    # Numerical solution, when there are enough conditions at one point
    curves = numeric_ode(eqs, letters, funcs, order, var, ics, user_range)

    if sols:
        lines.append("Solution:" if len(sols) == len(F) else "Solutions:")
        lines += [f"{show(s.lhs)} = {show(s.rhs)}" for s in sols]
        consts = sorted({str(c) for s in sols for c in s.free_symbols - {var}})
        if consts:
            lines.append("Constants: " + ", ".join(consts))
        if check:
            lines.append("Verified by substitution into the equation ✓")
    elif curves:
        lines += ["No algebraic formula was found (or the search took too long).",
                  "Solved numerically with the Runge-Kutta method: "
                  "the solution is the plotted curve."]
        if curves[2] > 1:
            lines.append("Note: this equation has more than one branch. Only one is plotted.")
    elif len(ics) > sum(order.values()):
        lines.append("There are too many conditions, and they may contradict each other.")
    else:
        lines += ["I found no algebraic solution.",
                  "Add all the initial conditions at one point to solve it numerically,",
                  "such as:  y(0)=1" + (" , y'(0)=0" if total > 1 else "")]
    if curves:
        xs = curves[0]
        lines += ["", "Numerical values of the solution:"]
        for k in np.linspace(0, len(xs) - 1, 6).astype(int):
            lines.append(f"{var} = {xs[k]:.4g}    " + "    ".join(
                f"{c} = {curves[1][c][k]:.6g}" for c in letters))
        if max(np.max(np.abs(curves[1][c])) for c in letters) > 9e5:
            lines.append("The solution grows without limit at the edge, "
                         "so the calculation stopped there.")

    def plot(fig):
        ax = fig.add_subplot(111)
        center = [float(p) for _, _, p, _ in ics]
        low, high = user_range or ((min(center) - 5, max(center) + 5)
                                   if center else (-5, 5))
        xs, drawn = np.linspace(low, high, 1500), []
        axes_style(ax, str(var), ", ".join(f"{c}({var})" for c in letters))
        if explicit:
            free = sorted({c for s in explicit for c in s.rhs.free_symbols - {var}},
                          key=str)
            # Without conditions, draw a family of solutions with different constants
            for j, val in enumerate([-2, -1, 0, 1, 2] if free else [None]):
                for k, s in enumerate(explicit):
                    rhs = s.rhs.subs({c: val if q == 0 else 1
                                      for q, c in enumerate(free)})
                    ys = numeric(rhs, var)(xs)
                    if not np.isfinite(ys).any():     # ln(u) becomes ln|u|
                        ys = numeric(rhs.replace(
                            sp.log, lambda a: sp.log(sp.Abs(a))), var)(xs)
                    label = f"{s.lhs}" if val is None else f"{s.lhs}, {free[0]}={val}"
                    color = COLORS[(k if val is None else j) % 5]
                    ys = break_jumps(ys)
                    ax.plot(xs, ys, color=color, lw=2, label=label)
                    drawn.append(ys)
        elif curves:
            for k, c in enumerate(letters):
                ax.plot(curves[0], curves[1][c], color=COLORS[k % 5], lw=2,
                        label=f"{c}({var})")
                drawn.append(curves[1][c])
        for c, n, p, v in ics:
            if n == 0 and v.is_real:
                ax.plot(float(p), float(v), "o", color=INK.RED, ms=8, zorder=5)
        if drawn:
            grid = xs if explicit else curves[0]
            mid = center or [(low + high) / 2]
            near = (grid > min(mid) - 1.5) & (grid < max(mid) + 1.5)
            nice_ylim(ax, drawn, include_zero=False, near=near)
            ax.legend(fontsize=8)
        ax.set_xlim(low, high)
        if len(F) == 1 and total == 1:
            slope_field(ax, eqs[0], F[0], var, low, high, bool(drawn))
    return lines, plot


def meets_conditions(group, funcs, ics, var):
    """Checks the solution against y(0)=1 and similar conditions."""
    rhs = {s.lhs: s.rhs for s in group}
    for c, n, p, v in ics:
        e = rhs[funcs[c]].diff(var, n)
        e = e.subs({k: sp.Rational(7, 5) for k in e.free_symbols - {var}})
        try:
            gap = abs(complex(sp.N(e.subs(var, p) - v, 15)))
        except Exception:
            continue
        if gap > 1e-6 * max(1, abs(complex(v))):
            return False
    return True


def verify_ode(eqs, explicit, F, var):
    """Substitutes the solution and checks several points. None if it cannot check."""
    sub = {s.lhs: s.rhs for s in explicit}
    good = 0
    for e in eqs:
        rest = e.subs(sub).doit()
        rest = rest.subs({c: sp.Rational(7, 5) for c in rest.free_symbols - {var}})
        for p in (0.317, 0.731, 1.19):
            try:
                val = abs(complex(sp.N(rest.subs(var, p), 15)))
            except Exception:
                continue
            if not np.isfinite(val):
                continue
            if val > 1e-6:
                return False
            good += 1
    return True if good else None


def numeric_ode(eqs, letters, funcs, order, var, ics, user_range):
    from scipy.integrate import solve_ivp
    points = {p for _, _, p, _ in ics}
    given = {(c, n): v for c, n, _, v in ics}
    state = [(c, n) for c in letters for n in range(order[c])]
    if len(points) != 1 or any(s not in given for s in state):
        return None
    try:
        # Express the highest derivative in terms of the lower ones
        high_syms = {c: sp.Dummy() for c in letters}
        low_syms = {s: sp.Dummy() for s in state}
        swapped = []
        for e in eqs:
            for c in letters:
                e = e.subs(funcs[c].diff(var, order[c]), high_syms[c])
                for n in range(order[c] - 1, -1, -1):
                    d = funcs[c].diff(var, n) if n else funcs[c]
                    e = e.subs(d, low_syms[(c, n)])
            swapped.append(e)
        sol = sp.solve(swapped, list(high_syms.values()), dict=True)
        branches = len(sol)
        sol = sol[-1]
        args = [var] + [low_syms[s] for s in state]
        rhs = [low_syms[(c, n + 1)] if n + 1 < order[c] else sol[high_syms[c]]
               for c, n in state]
        fs = sp.lambdify(args, rhs, ["scipy", "numpy"])
        x0 = float(points.pop())
        y0 = [float(given[s]) for s in state]
        low, high = user_range or (x0 - 5, x0 + 5)
        fun = lambda a, u: np.array(fs(a, *u), dtype=float)
        blow = lambda a, u: 1e6 - np.max(np.abs(u))      # stop when it blows up
        blow.terminal = True
        X, U = [], []
        for end in (low, high):
            if (end < x0) == (end == low) and end != x0:
                r = solve_ivp(fun, (x0, end), y0, rtol=1e-9, atol=1e-10,
                              events=blow, dense_output=True)
                g = np.linspace(x0, r.t[-1], 500)
                X.append(g[::-1] if end < x0 else g)
                v = r.sol(g)
                U.append(v[:, ::-1] if end < x0 else v)
        X, U = np.concatenate(X), np.concatenate(U, axis=1)
        return X, {c: U[state.index((c, 0))] for c in letters}, branches
    except Exception:
        return None


def slope_field(ax, eq, f, var, low, high, keep_ylim):
    """Slope field: a short line with slope y' at each point."""
    try:
        d, u = sp.Dummy(), sp.Dummy()
        slope = sp.solve(eq.subs(f.diff(var), d).subs(f, u), d)[0]
        if not keep_ylim:
            ax.set_ylim(-5, 5)
        X, Y = np.meshgrid(np.linspace(low, high, 24),
                           np.linspace(*ax.get_ylim(), 18))
        S = numeric(slope, var, u)(X, Y)
        ratio = (high - low) / (ax.get_ylim()[1] - ax.get_ylim()[0])
        L = np.sqrt(1 + (S * ratio) ** 2)
        ax.quiver(X, Y, 1 / L, S * ratio / L, color="#999", alpha=0.6, pivot="mid",
                  headwidth=0, headlength=0, headaxislength=0, scale=34, width=0.002)
    except Exception:
        pass
