"""Trigonometry: identities, inverse functions, standard values, any triangle."""
import re

import numpy as np
import sympy as sp

from .formatting import angle_text, is_real, number, trig_text
from .reading import RN, RX, RY, normalize, parse_side, read_point, UserError
from .numeric import numeric
from .plotting import INK, axes_style

ANGLE_A, ANGLE_B = sp.symbols("A B", real=True)
# In inverse functions x and y are numbers, not angles. n is a whole number.
TRIG = {
    "x": RX, "y": RY, "n": RN,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "acot": lambda u: sp.pi / 2 - sp.atan(u),           # from 0 to 180 degrees
    "asec": lambda u: sp.acos(1 / u), "acsc": lambda u: sp.asin(1 / u),
    "A": ANGLE_A, "B": ANGLE_B, "pi": sp.pi, "sqrt": sp.sqrt, "abs": sp.Abs,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "cot": lambda u: sp.cos(u) / sp.sin(u),
    "sec": lambda u: 1 / sp.cos(u), "csc": lambda u: 1 / sp.sin(u),
}
SIX = ["sin", "cos", "tan", "cot", "sec", "csc"]
STANDARD = [0, 30, 45, 60, 90, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315,
            330, 360]
# Every identity is one string: left side = right side
IDENTITIES = {
    "Reciprocal identities": [
        "csc(A) = 1/sin(A)", "sec(A) = 1/cos(A)", "cot(A) = 1/tan(A)",
        "sin(A) = 1/csc(A)", "cos(A) = 1/sec(A)", "tan(A) = 1/cot(A)",
        "sin(A)*csc(A) = 1", "cos(A)*sec(A) = 1", "tan(A)*cot(A) = 1"],
    "Quotient identities": [
        "tan(A) = sin(A)/cos(A)", "cot(A) = cos(A)/sin(A)"],
    "Pythagorean identities": [
        "sin(A)^2 + cos(A)^2 = 1", "1 + tan(A)^2 = sec(A)^2",
        "1 + cot(A)^2 = csc(A)^2"],
    "Even and odd identities": [
        "sin(-A) = -sin(A)", "cos(-A) = cos(A)", "tan(-A) = -tan(A)",
        "cot(-A) = -cot(A)", "sec(-A) = sec(A)", "csc(-A) = -csc(A)"],
    "Cofunction identities": [
        "sin(pi/2 - A) = cos(A)", "cos(pi/2 - A) = sin(A)",
        "tan(pi/2 - A) = cot(A)", "cot(pi/2 - A) = tan(A)",
        "sec(pi/2 - A) = csc(A)", "csc(pi/2 - A) = sec(A)"],
    "Shift identities": [
        "sin(pi - A) = sin(A)", "cos(pi - A) = -cos(A)", "tan(pi - A) = -tan(A)",
        "sin(pi + A) = -sin(A)", "cos(pi + A) = -cos(A)", "tan(pi + A) = tan(A)",
        "sin(2*pi + A) = sin(A)", "cos(2*pi + A) = cos(A)"],
    "Sum and difference": [
        "sin(A + B) = sin(A)*cos(B) + cos(A)*sin(B)",
        "sin(A - B) = sin(A)*cos(B) - cos(A)*sin(B)",
        "cos(A + B) = cos(A)*cos(B) - sin(A)*sin(B)",
        "cos(A - B) = cos(A)*cos(B) + sin(A)*sin(B)",
        "tan(A + B) = (tan(A) + tan(B))/(1 - tan(A)*tan(B))",
        "tan(A - B) = (tan(A) - tan(B))/(1 + tan(A)*tan(B))"],
    "Double angle": [
        "sin(2*A) = 2*sin(A)*cos(A)", "cos(2*A) = cos(A)^2 - sin(A)^2",
        "cos(2*A) = 2*cos(A)^2 - 1", "cos(2*A) = 1 - 2*sin(A)^2",
        "tan(2*A) = 2*tan(A)/(1 - tan(A)^2)"],
    "Triple angle": [
        "sin(3*A) = 3*sin(A) - 4*sin(A)^3", "cos(3*A) = 4*cos(A)^3 - 3*cos(A)",
        "tan(3*A) = (3*tan(A) - tan(A)^3)/(1 - 3*tan(A)^2)"],
    "Multiple angle": [
        "sin(4*A) = 4*sin(A)*cos(A)*(1 - 2*sin(A)^2)",
        "cos(4*A) = 8*cos(A)^4 - 8*cos(A)^2 + 1",
        "tan(4*A) = (4*tan(A) - 4*tan(A)^3)/(1 - 6*tan(A)^2 + tan(A)^4)",
        "sin(5*A) = 16*sin(A)^5 - 20*sin(A)^3 + 5*sin(A)",
        "cos(5*A) = 16*cos(A)^5 - 20*cos(A)^3 + 5*cos(A)",
        "tan(5*A) = (5*tan(A) - 10*tan(A)^3 + tan(A)^5)/(1 - 10*tan(A)^2 + 5*tan(A)^4)",
        "sin(6*A) = 2*sin(A)*cos(A)*(16*cos(A)^4 - 16*cos(A)^2 + 3)",
        "cos(6*A) = 32*cos(A)^6 - 48*cos(A)^4 + 18*cos(A)^2 - 1",
        "sin(n*A) = 2*cos(A)*sin((n - 1)*A) - sin((n - 2)*A)",
        "cos(n*A) = 2*cos(A)*cos((n - 1)*A) - cos((n - 2)*A)",
        "tan(n*A) = (tan((n - 1)*A) + tan(A))/(1 - tan((n - 1)*A)*tan(A))"],
    "Half angle": [
        "abs(sin(A/2)) = sqrt((1 - cos(A))/2)", "abs(cos(A/2)) = sqrt((1 + cos(A))/2)",
        "tan(A/2) = sin(A)/(1 + cos(A))", "tan(A/2) = (1 - cos(A))/sin(A)"],
    "Power reducing": [
        "sin(A)^2 = (1 - cos(2*A))/2", "cos(A)^2 = (1 + cos(2*A))/2",
        "tan(A)^2 = (1 - cos(2*A))/(1 + cos(2*A))"],
    "Product to sum": [
        "sin(A)*sin(B) = (cos(A - B) - cos(A + B))/2",
        "cos(A)*cos(B) = (cos(A - B) + cos(A + B))/2",
        "sin(A)*cos(B) = (sin(A + B) + sin(A - B))/2",
        "cos(A)*sin(B) = (sin(A + B) - sin(A - B))/2"],
    "Sum to product": [
        "sin(A) + sin(B) = 2*sin((A + B)/2)*cos((A - B)/2)",
        "sin(A) - sin(B) = 2*cos((A + B)/2)*sin((A - B)/2)",
        "cos(A) + cos(B) = 2*cos((A + B)/2)*cos((A - B)/2)",
        "cos(A) - cos(B) = -2*sin((A + B)/2)*sin((A - B)/2)"],
    "Inverse function identities": [
        "asin(-x) = -asin(x)", "acos(-x) = pi - acos(x)", "atan(-x) = -atan(x)",
        "acot(-x) = pi - acot(x)", "asec(-x) = pi - asec(x)", "acsc(-x) = -acsc(x)",
        "asin(x) + acos(x) = pi/2", "atan(x) + acot(x) = pi/2",
        "asec(x) + acsc(x) = pi/2",
        "acsc(x) = asin(1/x)", "asec(x) = acos(1/x)", "acot(x) = atan(1/x)",
        "atan(x) + atan(1/x) = pi/2",
        "atan(x) + atan(y) = atan((x + y)/(1 - x*y))",
        "atan(x) - atan(y) = atan((x - y)/(1 + x*y))",
        "2*atan(x) = atan(2*x/(1 - x^2))",
        "2*asin(x) = asin(2*x*sqrt(1 - x^2))", "2*acos(x) = acos(2*x^2 - 1)",
        "asin(x) = atan(x/sqrt(1 - x^2))", "atan(x) = asin(x/sqrt(1 + x^2))"],
    "Composition identities": [
        "sin(asin(x)) = x", "cos(acos(x)) = x", "tan(atan(x)) = x",
        "sin(acos(x)) = sqrt(1 - x^2)", "cos(asin(x)) = sqrt(1 - x^2)",
        "tan(asin(x)) = x/sqrt(1 - x^2)", "tan(acos(x)) = sqrt(1 - x^2)/x",
        "sin(atan(x)) = x/sqrt(1 + x^2)", "cos(atan(x)) = 1/sqrt(1 + x^2)",
        "sec(atan(x)) = sqrt(1 + x^2)", "csc(atan(x)) = sqrt(1 + x^2)/x",
        "sec(asin(x)) = 1/sqrt(1 - x^2)", "cot(asin(x)) = sqrt(1 - x^2)/x",
        "sin(2*asin(x)) = 2*x*sqrt(1 - x^2)", "cos(2*asin(x)) = 1 - 2*x^2",
        "sin(2*acos(x)) = 2*x*sqrt(1 - x^2)", "cos(2*acos(x)) = 2*x^2 - 1",
        "sin(2*atan(x)) = 2*x/(1 + x^2)", "cos(2*atan(x)) = (1 - x^2)/(1 + x^2)",
        "sin(asin(x) + asin(y)) = x*sqrt(1 - y^2) + y*sqrt(1 - x^2)",
        "cos(acos(x) + acos(y)) = x*y - sqrt((1 - x^2)*(1 - y^2))",
        "asin(sin(A)) = A", "acos(cos(A)) = A", "atan(tan(A)) = A"],
}
# Formulas that hold only for some values: the condition as text, and its test
ONLY_FOR = {
    "acot(x) = atan(1/x)": ("x > 0", lambda q: q["x"] > 0),
    "atan(x) + atan(1/x) = pi/2": ("x > 0", lambda q: q["x"] > 0),
    "atan(x) + atan(y) = atan((x + y)/(1 - x*y))":
        ("x·y < 1", lambda q: q["x"] * q["y"] < 1),
    "atan(x) - atan(y) = atan((x - y)/(1 + x*y))":
        ("x·y > -1", lambda q: q["x"] * q["y"] > -1),
    "2*atan(x) = atan(2*x/(1 - x^2))": ("-1 < x < 1", lambda q: abs(q["x"]) < 1),
    "2*asin(x) = asin(2*x*sqrt(1 - x^2))":
        ("-√2/2 ≤ x ≤ √2/2", lambda q: abs(q["x"]) <= 0.5 ** 0.5 + 1e-12),
    "2*acos(x) = acos(2*x^2 - 1)": ("0 ≤ x ≤ 1", lambda q: q["x"] >= 0),
    "asin(sin(A)) = A": ("-90° ≤ A ≤ 90°", lambda q: abs(q["A"]) <= np.pi / 2 + 1e-12),
    "acos(cos(A)) = A": ("0° ≤ A ≤ 180°", lambda q: -1e-12 <= q["A"] <= np.pi + 1e-12),
    "atan(tan(A)) = A": ("-90° < A < 90°", lambda q: abs(q["A"]) < np.pi / 2),
}
# The inverse functions: allowed x, and the range of the result
INVERSES = {
    "asin": ("-1 ≤ x ≤ 1", "-90° to 90°"), "acos": ("-1 ≤ x ≤ 1", "0° to 180°"),
    "atan": ("any x", "-90° to 90°"), "acot": ("any x", "0° to 180°"),
    "asec": ("x ≤ -1 or x ≥ 1", "0° to 180°, not 90°"),
    "acsc": ("x ≤ -1 or x ≥ 1", "-90° to 90°, not 0°"),
}
# Values for the plot while the boxes are empty
EXAMPLES_FOR = {"B": sp.pi / 6, "y": sp.Rational(1, 2), "n": sp.Integer(4)}
TRIANGLE_LAWS = [
    "Right triangle (C = 90°):",
    "sin(A) = opposite / hypotenuse = a/c",
    "cos(A) = adjacent / hypotenuse = b/c",
    "tan(A) = opposite / adjacent = a/b",
    "", "Law of sines:", "a/sin(A) = b/sin(B) = c/sin(C)",
    "", "Law of cosines:", "a² = b² + c² - 2·b·c·cos(A)",
    "b² = a² + c² - 2·a·c·cos(B)", "c² = a² + b² - 2·a·b·cos(C)",
    "", "Angle sum and area:", "A + B + C = 180°", "Area = a·b·sin(C)/2"]
VALUES, TABLE, SOLVE_TRIANGLE = ("Values of an angle", "Standard values table",
                                 "Triangle (laws of sines and cosines)")
INVERSE = "Inverse trigonometric functions"
TRIG_TOPICS = [VALUES, INVERSE, TABLE, SOLVE_TRIANGLE, *IDENTITIES]


def trig_fields(topic, formula):
    """The input boxes that a topic needs: [(symbol, name)]."""
    if topic == TABLE:
        return []
    if topic == SOLVE_TRIANGLE:
        return [(s, f"Side {s}") for s in "abc"] + [(s, f"Angle {s}") for s in "ABC"]
    if topic == INVERSE:
        return [("x", "Number x")]
    names = {"A": "Angle A", "B": "Angle B", "x": "Number x", "y": "Number y",
             "n": "Whole number n"}
    found = [(s, name) for s, name in names.items() if re.search(rf"\b{s}\b", formula)]
    return found or [("A", "Angle A")]


def read_angle(text, degrees, name):
    """
    Reads an angle and returns it in radians. The ° sign always means degrees,
    and a value with pi, such as pi/6, is always in radians.
    """
    text = normalize(text).strip()
    marked = "°" in text
    value = parse_side(text.replace("°", ""))
    if value.free_symbols or not is_real(sp.N(value)):
        raise UserError(f"{name} must be a number, such as 30 or pi/6")
    if marked or (degrees and not value.has(sp.pi)):
        value = value * sp.pi / 180
    return value


def trig_value(expr):
    """Exact value and decimal value, or None where it is undefined."""
    if expr.has(sp.zoo, sp.nan, sp.oo, sp.AccumBounds) or not is_real(sp.N(expr, 20)):
        return None
    if expr.has(sp.sin, sp.cos, sp.tan):            # no simple exact form
        return number(sp.N(expr, 20))
    expr = sp.radsimp(sp.sqrtdenest(expr))
    value = number(sp.N(expr, 20))
    text = trig_text(expr)
    return value if text == value or len(text) > 30 else f"{text}  ≈  {value}"


def solve_trig(topic, formula, texts, degrees=True):
    """
    topic   : one of TRIG_TOPICS
    formula : the chosen identity ("" for the other topics)
    texts   : what the user typed, such as {"A": "30"}
    degrees : True if angles are typed in degrees, False for radians
    Returns (result lines, plot function)
    """
    texts = {k: v for k, v in texts.items() if v.strip()}
    if topic == TABLE:
        return trig_table(), draw_standard
    if topic == SOLVE_TRIANGLE:
        return solve_triangle(texts, degrees)
    angles = {k: read_angle(v, degrees, f"Angle {k}") if k in "AB" else
              read_point(v, f"Number {k}") for k, v in texts.items()}
    if "n" in angles and not (angles["n"].is_Integer and 1 <= angles["n"] <= 50):
        raise UserError("n must be a whole number from 1 to 50.")
    if topic == INVERSE:
        return inverse_values(angles.get("x"), degrees)
    if topic == VALUES:
        return angle_values(angles.get("A"), degrees)
    return check_identity(topic, formula, angles, degrees)


def trig_table():
    """All six functions at the standard angles, as two text tables."""
    lines = []
    for names in (SIX[:3], SIX[3:]):
        lines.append(f"{'deg':<6}{'rad':<8}" + "".join(f"{n:<9}" for n in names))
        lines.append("-" * 38)
        for d in STANDARD:
            u = sp.pi * d / 180
            cells = [TRIG[n](u) for n in names]
            cells = ["-" if c.has(sp.zoo, sp.nan) else trig_text(sp.radsimp(c))
                     for c in cells]
            lines.append(f"{str(d) + '°':<6}{trig_text(u):<8}"
                         + "".join(f"{c:<9}" for c in cells).rstrip())
        lines.append("")
    return lines + ["-  means undefined (division by zero)."]


def angle_values(angle, degrees):
    if angle is None:
        return (["Definitions on the unit circle, point (x, y):", "",
                 "sin(A) = y", "cos(A) = x", "tan(A) = y/x", "cot(A) = x/y",
                 "sec(A) = 1/x", "csc(A) = 1/y", "",
                 "Enter an angle, then press Solve and Plot."],
                lambda fig: draw_angle(fig, np.pi / 6, degrees, False))
    turn = sp.Mod(angle, 2 * sp.pi)
    a = float(turn) % (2 * np.pi)
    lines = [f"A = {angle_text(angle)}"]
    if not -1e-9 < float(angle) < 2 * np.pi:
        lines.append(f"Same position as {number(np.degrees(a))}°")
    quarter = a / (np.pi / 2)
    if abs(quarter - round(quarter)) < 1e-9:
        lines.append("Position: on an axis")
    else:
        near = min(a % np.pi, np.pi - a % np.pi)
        lines += [f"Position: quadrant {int(quarter) + 1}",
                  f"Reference angle: {number(np.degrees(near))}°"]
    lines += ["", "Values:"]
    for n in SIX:
        value = trig_value(TRIG[n](angle))
        lines.append(f"{n}(A) = {value or 'undefined (division by zero)'}")
    return lines, lambda fig: draw_angle(fig, float(angle), degrees, True)


def allowed(side, places):
    """
    Where every function in the text of one side is defined (True or False for each
    place). sympy itself shortens sin(asin(x)) to x, also where asin(x) is undefined.
    places: {"A": numbers, "x": numbers, ...}
    """
    good = np.ones(np.shape(next(iter(places.values()))), bool)
    for match in re.finditer(r"\b(a?(?:sin|cos|tan|cot|sec|csc))\(", side):
        name, start = match.group(1), match.end()
        end, depth = start, 1
        while depth:                                # find the matching bracket
            depth += {"(": 1, ")": -1}.get(side[end], 0)
            end += 1
        inside = sp.sympify(side[start:end - 1], locals=TRIG)
        u = numeric(inside, *[TRIG[n] for n in places])(*places.values())
        with np.errstate(all="ignore"):
            good &= {"asin": abs(u) <= 1 + 1e-12, "acos": abs(u) <= 1 + 1e-12,
                     "asec": abs(u) >= 1 - 1e-12, "acsc": abs(u) >= 1 - 1e-12,
                     "tan": abs(np.cos(u)) > 1e-12, "sec": abs(np.cos(u)) > 1e-12,
                     "cot": abs(np.sin(u)) > 1e-12, "csc": abs(np.sin(u)) > 1e-12,
                     }.get(name, np.isfinite(u))
    return good


def inverse_values(x_value, degrees):
    """The six inverse functions of one number."""
    lines = ["An inverse function finds the angle from the ratio:",
             "asin(x) = the angle whose sine is x", ""]
    if x_value is None:
        lines += ["Function   allowed x,", "           then the range of the result"]
        lines += [f"{n + '(x)':<11}{allowed:<18}\n           {result}"
                  for n, (allowed, result) in INVERSES.items()]
        lines += ["", "asin is also written sin⁻¹ or arcsin.",
                  "It is not 1/sin(x), which is csc(x).", "",
                  "Enter a number x, then press Solve and Plot."]
    else:
        lines += [f"x = {trig_value(x_value)}", "", "Values:"]
        for n, (allowed, _) in INVERSES.items():
            angle = None if x_value == 0 and n in ("asec", "acsc") else TRIG[n](x_value)
            if angle is None or trig_value(angle) is None:
                lines.append(f"{n}(x): not defined, it needs {allowed}")
            else:
                lines.append(f"{n}(x) = {angle_text(angle)}")
    return lines, lambda fig: draw_inverse(fig, x_value, degrees)


def draw_inverse(fig, x_value, degrees):
    """The six curves in two plots, with the point of the chosen x."""
    here = None if x_value is None else float(x_value)
    wide = 4 if here is None else max(4, 1.3 * abs(here))
    xs = np.unique(np.append(np.linspace(-wide, wide, 4001), [-1, 1]))
    scale = 180 / np.pi if degrees else 1
    for ax, names in zip(fig.subplots(2, 1, sharex=True), (("asin", "acos", "atan"),
                                                          ("acsc", "asec", "acot"))):
        for n, color in zip(names, (INK.BLUE, INK.ORANGE, INK.GREEN)):
            with np.errstate(all="ignore"):
                f = numeric(TRIG[n](RX), RX)
                ax.plot(xs, f(xs) * scale, color=color, lw=2, label=f"{n}(x)")
                y0 = np.nan if here is None else float(f(here)) * scale
            if np.isfinite(y0):
                ax.plot(here, y0, "o", color=color, ms=8, zorder=5)
                ax.annotate(f"{y0:.4g}", (here, y0), xytext=(8, 6),
                            textcoords="offset points", color=color)
        if here is not None:
            ax.axvline(here, color=INK.RED, ls=":", lw=1.2)
        steps = np.arange(-90, 181, 45)
        ax.set_yticks(steps * scale * np.pi / 180, [
            f"{d}°" if degrees else trig_text(sp.pi * int(d) / 180) for d in steps])
        ax.set_ylabel("Angle")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="#555", lw=0.8), ax.axvline(0, color="#555", lw=0.8)
        ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_xlabel("x")
    fig.suptitle("Inverse trigonometric functions", fontsize=11)


def check_identity(topic, formula, angles, degrees):
    """Computes both sides of an identity at the given angles and plots them."""
    if not formula:
        raise UserError("Choose a formula first.")
    left, right = (sp.sympify(side, locals=TRIG) for side in formula.split("="))
    names = [s for s, _ in trig_fields(topic, formula)]
    lines = [f"{topic}:"] + [("> " if q == formula else "  ") + trig_text(q)
                             for q in IDENTITIES[topic]] + [""]
    if topic == "Half angle":
        lines += ["The sign of sin(A/2) and cos(A/2) depends on the quadrant of A/2.",
                  ""]
    limit, holds = ONLY_FOR.get(formula, (None, None))
    if limit:
        lines += [f"This formula holds only for {limit}", ""]
    if topic == "Inverse function identities":
        lines += ["The results are angles in radians.", ""]
    if angles and len(angles) < len(names):
        raise UserError("This formula needs " + " and ".join(names) + ".")
    if angles:
        lines += [f"{n} = {angle_text(angles[n]) if n in 'AB' else trig_value(angles[n])}"
                  for n in names]
        sub = {TRIG[n]: angles[n] for n in names}
        ends = [side.subs(sub) for side in (left, right)]
        here = {n: np.array(float(v)) for n, v in angles.items()}
        shown = [trig_value(e) if allowed(side, here) else None
                 for side, e in zip(formula.split("="), ends)]
        lines += ["", "Result:"]
        for side, value in zip(formula.split("="), shown):
            lines.append(f"{trig_text(side.strip())} = {value or 'undefined'}")
        if None in shown:
            lines.append("The formula cannot be used at this value: a function is not "
                         "defined there.")
        elif abs(complex(sp.N(ends[0] - ends[1], 20))) < 1e-9:
            lines.append("Both sides are equal ✓")
        elif limit and not holds({n: float(v) for n, v in angles.items()}):
            lines.append(f"The sides are different, because {limit} is not true here.")
        else:
            lines.append("The two sides are different ✗")
    else:
        lines.append(f"Enter {' and '.join(names)} to get the result.")
    fixed = {n: angles.get(n, EXAMPLES_FOR[n]) for n in names if n in EXAMPLES_FOR}
    fixed_text = ", ".join(f"{n} = " + (f"{np.degrees(float(v)):.4g}°" if n == "B" else
                                        f"{float(v):.4g}") for n, v in fixed.items())
    if fixed and not angles:
        lines.append(f"The plot uses {fixed_text} as an example.")
    main = "A" if "A" in names else "x"                 # the variable of the plot

    def plot(fig):
        ax = fig.add_subplot(111)
        here = float(angles[main]) if angles else None
        scale = 180 / np.pi if degrees and main == "A" else 1
        parts = [numeric(side.subs({TRIG[n]: v for n, v in fixed.items()}), TRIG[main])
                 for side in (left, right)]
        if main == "A":
            xs = angle_axis(ax, here, degrees)
        else:
            wide = max(3, 1.3 * abs(here or 0))
            xs = np.linspace(-wide, wide, 6001)
            places = {main: xs, **{n: np.full_like(xs, float(v)) for n, v in fixed.items()}}
            used = xs[allowed(formula.split("=")[0], places)]
            if used.size and used[-1] < 1.01:           # defined only from -1 to 1
                xs = np.linspace(-1, 1, 4001)
            ax.set_xlabel("x")
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color="#555", lw=0.8), ax.axvline(0, color="#555", lw=0.8)
        places = {main: xs, **{n: np.full_like(xs, float(v)) for n, v in fixed.items()}}
        curves = [cut_poles(np.where(allowed(side, places), f(xs), np.nan))
                  for f, side in zip(parts, formula.split("="))]
        for ys, side, style in zip(curves, formula.split("="), (
                dict(color=INK.BLUE, lw=6, alpha=0.35), dict(color=INK.RED, lw=1.8, ls="--"))):
            ax.plot(xs * scale, ys, label=trig_text(side.strip()), **style)
        if angles and None not in shown:
            y0 = float(sp.N(ends[0]))
            ax.plot(here * scale, y0, "o", color=INK.RED, ms=9, zorder=5)
            ax.annotate(f"{y0:.4g}", (here * scale, y0), xytext=(8, 9),
                        textcoords="offset points", color=INK.RED)
            curves.append(np.array([y0]))
        # the whole curve, but at most from -5 to 5 unless a point is higher
        big = max([np.nanmax(np.abs(c)) for c in curves[:2] if np.isfinite(c).any()], default=1)
        big = max(min(big, 5), *(1.2 * np.nanmax(np.abs(c)) for c in curves[2:]), 0.5)
        ax.set_ylim(-1.35 * big, 1.35 * big)
        ax.set_title((f"The same curve for {limit}" if limit else
                      "Both sides give the same curve")
                     + (f"  ({fixed_text})" if fixed else ""), fontsize=11)
        fig.legend(fontsize=9, loc="outside lower center")
    return lines, plot


def angle_axis(ax, here, degrees):
    """Prepares an angle axis marked every quarter turn; returns the x values."""
    start = -360 if here is None or abs(here) <= 2 * np.pi else \
        360 * np.floor(np.degrees(here) / 360) - 360
    marks = np.arange(start, start + 721, 90)
    scale = 1 if degrees else np.pi / 180
    axes_style(ax, "A (degrees)" if degrees else "A (radians)", "")
    if len(marks) < 12:
        ax.set_xticks(marks * scale)
        if not degrees and abs(start) < 3600:
            ax.set_xticklabels([trig_text(sp.pi * int(m) / 180) for m in marks])
    ax.set_xlim(marks[0] * scale, marks[-1] * scale)
    return np.radians(np.linspace(marks[0], marks[-1], 7201))


def cut_poles(ys):
    """Leaves a gap where the function goes to infinity, as tan does at 90°."""
    return np.where(np.abs(ys) > 25, np.nan, ys)


def unit_circle(ax):
    u = np.linspace(0, 2 * np.pi, 300)
    axes_style(ax, "x = cos(A)", "y = sin(A)")
    ax.plot(np.cos(u), np.sin(u), color=INK.BLUE, lw=2)
    ax.set_aspect("equal")


def draw_angle(fig, a, degrees, known):
    """The angle on the unit circle, and on the curves of sin, cos and tan."""
    top, bottom = fig.subplots(2, 1, height_ratios=[1.7, 1])
    unit_circle(top)
    px, py = np.cos(a), np.sin(a)
    u = np.linspace(0, a if abs(a) < 2 * np.pi else a % (2 * np.pi), 200)
    top.plot(0.25 * np.cos(u), 0.25 * np.sin(u), color="#7a4fa3", lw=2)
    top.plot([0, px], [0, py], color="#333", lw=2)
    value = lambda n, v: f"{n} = {v:.4g}" if known else n
    px, py = (0 if abs(q) < 1e-12 else q for q in (px, py))
    top.plot([0, px], [0, 0], color=INK.GREEN, lw=4, label=value("cos", px))
    top.plot([px, px], [0, py], color=INK.RED, lw=4, label=value("sin", py))
    limit = 1.3
    if abs(px) > 1e-9:
        tan = py / px
        if abs(tan) < 4:                    # the tangent line at x = 1
            top.plot([1, 1], [0, tan], color=INK.ORANGE, lw=4, label=value("tan", tan))
            top.plot([0, 1], [0, tan], ":", color="#777")
            limit = max(limit, abs(tan) + 0.2)
    top.plot(px, py, "o", color="#333", ms=8, zorder=5)
    top.set_xlim(-limit, limit), top.set_ylim(-limit, limit)
    top.set_title(f"Unit circle, A = {np.degrees(a):.6g}°", fontsize=11)
    top.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5))

    xs, scale = angle_axis(bottom, a, degrees), 180 / np.pi if degrees else 1
    for f, name, color in ((np.sin, "sin", INK.RED), (np.cos, "cos", INK.GREEN),
                           (np.tan, "tan", INK.ORANGE)):
        bottom.plot(xs * scale, cut_poles(f(xs)), color=color, lw=1.8, label=name)
        if abs(f(a)) < 25:
            bottom.plot(a * scale, f(a), "o", color=color, ms=7, zorder=5)
    bottom.axvline(a * scale, color="#7a4fa3", ls="--", lw=1)
    bottom.set_ylim(-3, 3)
    bottom.legend(fontsize=8, loc="upper right", ncols=3)


def draw_standard(fig):
    """The unit circle with every standard angle and its (cos, sin) values."""
    ax = fig.add_subplot(111)
    unit_circle(ax)
    for d in STANDARD[:-1]:
        u = sp.pi * d / 180
        px, py = float(sp.cos(u)), float(sp.sin(u))
        ax.plot([0, px], [0, py], color="#999", lw=0.8)
        ax.plot(px, py, "o", color=INK.RED, ms=6)
        side = "center" if abs(px) < 0.1 else "left" if px > 0 else "right"
        ax.text(1.08 * px, 1.1 * py, f"({trig_text(sp.cos(u))}, {trig_text(sp.sin(u))})",
                ha=side, va="center", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.text(0.72 * px, 0.72 * py, f"{d}°\n{trig_text(u)}", ha="center",
                va="center", fontsize=8, color=INK.BLUE,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(-1.75, 1.75), ax.set_ylim(-1.35, 1.35)
    ax.set_title("Standard angles: (cos, sin)", fontsize=11)


def triangle_cases(side, angle):
    """
    Finds every triangle with the known sides and angles (radians).
    side and angle map 0, 1, 2 to values; side k is opposite angle k.
    Returns [(sides, angles)] and the name of the method.
    """
    def from_sides(s):
        cosines = [(s[1] ** 2 + s[2] ** 2 - s[0] ** 2) / (2 * s[1] * s[2]),
                   (s[0] ** 2 + s[2] ** 2 - s[1] ** 2) / (2 * s[0] * s[2]),
                   (s[0] ** 2 + s[1] ** 2 - s[2] ** 2) / (2 * s[0] * s[1])]
        if any(abs(c) >= 1 - 1e-12 for c in cosines):
            return []
        return [(list(s), [float(np.arccos(c)) for c in cosines])]

    def from_angles(g, k):
        """All angles and side k are known: law of sines."""
        ratio = side[k] / np.sin(g[k])
        return ([ratio * float(np.sin(q)) for q in g], g)

    if len(side) == 3:
        return from_sides([side[k] for k in range(3)]), "Law of cosines"
    if len(angle) >= 2:
        g = dict(angle)
        for k in range(3):
            if k not in g:
                g[k] = np.pi - sum(g.values())
        g = [g[k] for k in range(3)]
        good = min(g) > 1e-9 and abs(sum(g) - np.pi) < 1e-6
        return [from_angles(g, min(side))] if good else [], \
            "Angle sum, then law of sines"
    (k, g), = angle.items()
    if k not in side:                       # the angle is between the two sides
        p, q = side.values()
        side = {**side, k: np.sqrt(p * p + q * q - 2 * p * q * np.cos(g))}
        return from_sides([side[j] for j in range(3)]), "Law of cosines"
    j, = set(side) - {k}                    # there may be two triangles
    ratio = side[j] * np.sin(g) / side[k]
    out = []
    if ratio <= 1 + 1e-12:
        first = float(np.arcsin(min(ratio, 1)))
        for other in {first, np.pi - first}:
            third = np.pi - g - other
            if third > 1e-9 and (not out or abs(other - out[0][1][j]) > 1e-6):
                full = {k: g, j: other, 3 - k - j: third}
                out.append(from_angles([full[m] for m in range(3)], k))
    return sorted(out, key=lambda r: r[1][j]), "Law of sines"


def solve_triangle(texts, degrees):
    if not texts:
        return (TRIANGLE_LAWS + ["", "Enter three values, at least one of them a side."],
                lambda fig: draw_triangle(fig, [([6, 5, 4], None)]))
    side, angle = {}, {}
    for name, text in texts.items():
        k = "abc".index(name.lower())
        if name in "abc":
            value = parse_side(normalize(text).strip())
            if value.free_symbols or not is_real(sp.N(value)):
                raise UserError(f"Side {name} must be a positive number.")
            side[k] = float(value)
        else:
            angle[k] = float(read_angle(text, degrees, f"Angle {name}"))
            if angle[k] >= np.pi:
                raise UserError(f"Angle {name} must be less than 180°.")
        if (side if name in "abc" else angle)[k] <= 0:
            raise UserError(f"{name} must be a positive number.")
    if not side or len(side) + len(angle) < 3:
        raise UserError("Enter three values, at least one of them a side.")
    found, method = triangle_cases(side, angle)
    # when more than three values were typed, the extra ones must agree too
    found = [(s, g) for s, g in found
             if all(abs(s[k] - v) < 1e-4 * v for k, v in side.items())
             and all(abs(g[k] - v) < 1e-4 for k, v in angle.items())]
    if not found:
        raise UserError("No such triangle exists with these values.")
    lines = [f"Method: {method}"]
    if len(found) > 1:
        lines.append("Two different triangles have these values.")
    for n, (s, g) in enumerate(found, 1):
        lines += ["", f"Solution {n}:" if len(found) > 1 else "Result:"]
        lines += [f"{c} = {number(v)}" for c, v in zip("abc", s)]
        lines += [f"{c} = {number(np.degrees(v))}°  =  {number(v)} rad"
                  for c, v in zip("ABC", g)]
        lines += [f"Perimeter = {number(sum(s))}",
                  f"Area = a·b·sin(C)/2 = {number(s[0] * s[1] * np.sin(g[2]) / 2)}"]
    return lines, lambda fig: draw_triangle(fig, found)


def draw_triangle(fig, found):
    for n, (s, g) in enumerate(found, 1):
        ax = fig.add_subplot(1, len(found), n)
        a, b, c = s
        px = (a * a + c * c - b * b) / (2 * a)
        py = np.sqrt(max(c * c - px * px, 0))
        corner = {"B": np.array([0, 0]), "C": np.array([a, 0]), "A": np.array([px, py])}
        ax.fill(*zip(*corner.values()), facecolor=INK.BLUE, alpha=0.15)
        ax.plot(*zip(*[*corner.values(), corner["B"]]), color=INK.BLUE, lw=2)
        middle = sum(corner.values()) / 3
        for name, p, q, value in (("a", "B", "C", a), ("b", "C", "A", b),
                                  ("c", "A", "B", c)):
            m = (corner[p] + corner[q]) / 2
            d = corner[q] - corner[p]           # push the text outwards
            out = np.array([d[1], -d[0]]) / np.linalg.norm(d)
            ax.annotate(f"{name} = {value:.5g}" if g else name, m, xytext=11 * out,
                        textcoords="offset points", va="center",
                        ha="left" if out[0] > 0.3 else "right" if out[0] < -0.3
                        else "center")
        for k, name in enumerate("ABC"):
            d = corner[name] - middle
            ax.annotate(f"{name} = {np.degrees(g[k]):.4g}°" if g else name,
                        corner[name], xytext=22 * d / np.linalg.norm(d),
                        textcoords="offset points", ha="center", va="center", color=INK.RED)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.3)
        ax.grid(True, alpha=0.3)
        ax.set_title("Triangle" + (f" ({n})" if len(found) > 1 else ""), fontsize=11)
