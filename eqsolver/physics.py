"""Solves the topics of physics_topics.py: integrals of one variable, with units."""
import re

import numpy as np
import sympy as sp

from .formatting import calc_text, digits_text, times, unit_text
from .reading import RX, normalize, parse_side, read_point, UserError, x
from .numeric import real_f
from .background import calc
from .plotting import INK, nice_ylim
from .calculus import PROBLEMS, best_value, is_antiderivative, real_logs
from .physics_topics import PHYSICS


def read_physics(topic, texts):
    """Checks the inputs and returns them as {symbol: value}."""
    data, q = PHYSICS[topic], {}
    letter = data["letter"]
    for s, name, _ in data["boxes"]:
        text = normalize(texts.get(s, "")).strip()
        label = name.split(" (")[0]
        if not text:
            raise UserError(f"Enter a value for: {label}.")
        if s != "f":
            # 5.97e24 means 5.97·10^24
            text = re.sub(r"(\d\.?)[eE]([+-]?\d+)$", r"\1*10^(\2)", text)
            q[s] = read_point(text, label, infinite=data.get("endless", False) and s == "b")
            if s in data.get("positive", "") and not q[s] > 0:
                raise UserError(f"{label} must be greater than 0.")
            if s in data.get("not_less", "") and q[s] < 0:
                raise UserError(f"{label} must not be negative.")
            continue
        # inside the program every function is a function of x
        text = re.sub(rf"(?<![A-Za-z]){letter}(?![A-Za-z])", "x", text)
        value = parse_side(re.sub(r"^[^=]*=", "", text)).subs(x, RX)
        if value.free_symbols - {RX} or value.has(sp.I):
            raise UserError(f"The function may only contain the variable {letter}.")
        q[s] = value
    problem = data["test"](q) if "test" in data else ""
    if problem:
        raise UserError(problem)
    return q


def solve_physics(topic, texts):
    """Solves one topic of PHYSICS. Returns (result lines, plot function)."""
    data, q = PHYSICS[topic], read_physics(topic, texts)
    letter = data["letter"]
    a, b = data["limits"](q) if "limits" in data else (q["a"], q["b"])
    if a == b or (a > b and not data.get("swap")):
        raise UserError("The end must be greater than the start." if a != b else
                        "The start and the end are the same.")
    low, high, sign = (a, b, 1) if a < b else (b, a, -1)
    if "f" in q and data.get("zero_up"):
        inside = real_f(q["f"])(np.linspace(float(low), float(high), 1001))
        if np.nanmin(np.append(inside, 0)) < -1e-9:
            raise UserError("The function must not be negative between the two ends.")
    items = data["integrals"](q)
    parts = [sp.sympify(e) for *_, e, _ in items]   # 5·π·x²  ->  5·π and x²
    parts = [e.as_independent(RX, as_Add=False) if e.has(RX) else (e, sp.Integer(1))
             for e in parts]
    done = calc(*[task for _, g in parts for task in
                  (("integrate", g, RX, low, high), ("integrate", g))])
    named = lambda e: calc_text(e.subs(RX, sp.Symbol(letter)))
    lines = [topic, "", data["idea"], ""]
    if "f" in q:
        name = re.search(r"\w\(\w\)", data["boxes"][0][1])
        lines += [f"{name.group() if name else 'f'} = {named(q['f'])}", ""]
    values = {}
    for k, ((name, symbol, formula, _, unit), (c, g)) in enumerate(zip(items, parts)):
        exact, F = done[2 * k], done[2 * k + 1]
        value, problem = best_value(exact, g, low, high)
        if problem:
            raise UserError(PROBLEMS[problem])
        values[symbol] = sign * float(sp.N(c)) * float(sp.N(value))
        factor = "" if c == 1 else f"{float(sp.N(c)):.6g}"
        if not factor:
            body = f"({named(g)})" if g.is_Add else named(g)
        else:
            body = factor if g == 1 else times(factor, named(g))
        lines += [f"{name}:", f"{symbol} = {formula}",
                  f"   = ∫ {body} d{letter}",
                  f"   from {unit_ends(a)} to {unit_ends(b)}"]
        if F is not None and c != 0 and not F.has(sp.Integral, sp.I, sp.hyper, sp.meijerg,
                                       sp.Piecewise) and is_antiderivative(F, g):
            text = named(real_logs(F, g))
            lines.append("   Antiderivative: " + (times(factor, text) if factor else text))
        lines += [f"{symbol} = {unit_text(values[symbol], unit)}", ""]
    if all(np.isfinite(v) for v in values.values()):
        with np.errstate(all="ignore"):
            try:
                extra = data["more"](q, values)
            except ZeroDivisionError:
                extra = []
        lines += ["Also:"]
        for name, symbol, formula, value, unit in extra:
            if value is not None and np.isfinite(value):
                lines += [f"{name}:", f"{symbol} = {formula} = {unit_text(value, unit)}"]
                values[symbol] = value
    if lines[-1] == "Also:":
        lines.pop()

    def plot(fig):
        draw_physics(fig, data, q, a, b, items[0], parts[0], values)
    return lines, plot


def unit_ends(p):
    return calc_text(p) if p.is_infinite else digits_text(float(p), 6)


def draw_physics(fig, data, q, a, b, item, part, values):
    """Above: the quantity and its area. Below: how the integral adds up."""
    name, symbol, _, whole, unit = item
    c, g = float(sp.N(part[0])), real_f(part[1])
    start, end = float(a), float(b)
    if np.isinf(end):                       # go on until 95 % is reached
        wide = max(1.0, abs(start))
        for _ in range(30):
            end = start + wide
            u = np.linspace(start, end, 4001)
            total = np.nansum((g(u)[1:] + g(u)[:-1]) / 2) * (u[1] - u[0]) * c
            if abs(total) > 0.95 * abs(values[symbol]):
                break
            wide *= 1.5
    # the shown quantity: the given function, or else what is integrated
    shown = data["shown"](q) if "shown" in data else q.get("f", whole)
    top, bottom = fig.subplots(2, 1, sharex=True)
    xs = np.linspace(start, end, 4001)
    ys = real_f(sp.sympify(shown))(xs)
    top.plot(xs, ys, color=INK.BLUE, lw=2)
    top.fill_between(xs, 0, ys, color=INK.BLUE, alpha=0.2)
    top.set_ylabel(data["axis"][1])
    top.set_title(name + f" = {unit_text(values[symbol], unit)}", fontsize=11)
    if "mark" in data and all(k in values for k in data["mark"]):
        spot = [values[k] for k in data["mark"]]
        top.plot(*spot, "o", color=INK.RED, ms=9, zorder=5)
        top.annotate(f"({spot[0]:.4g}, {spot[1]:.4g})", spot, xytext=(9, 7),
                     textcoords="offset points", color=INK.RED)
    sizes = np.abs(ys[np.isfinite(ys)])
    if sizes.size and sizes.max() > 1000 * np.median(sizes) > 0:
        nice_ylim(top, [ys])                # a very high peak hides the rest
    # the ends may be infinitely high, so the sum uses the middle of each step
    middle = np.nan_to_num(g((xs[1:] + xs[:-1]) / 2)) * c
    total = np.append(0, np.cumsum(middle * np.diff(xs)))
    first = float(data["start"](q)) if "start" in data else 0
    bottom.plot(xs, first + total, color=INK.ORANGE, lw=2.5)
    bottom.plot(xs[-1], first + total[-1], "o", color=INK.RED, ms=8, zorder=5)
    word = symbol.lstrip("Δ") if "start" in data else symbol
    bottom.set_ylabel(f"{word} so far" + (f" ({unit})" if unit else ""))
    bottom.set_xlabel(data["axis"][0])
    bottom.set_title("The integral adds up step by step", fontsize=10)
    for ax in (top, bottom):
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="#555", lw=0.9)
