"""
The page 50 Formulas: areas, solids, lines, sums, money and physics. The user leaves one
value empty, any of them, and the program turns the formula round and finds it.

To add a formula, write one entry in FORMULAS. Nothing else is needed.
"""
import re

import numpy as np
import sympy as sp

from .formatting import geo_text, geo_value, is_real, number, rounded, show, typed_text
from .geometry import draw_shapes
from .plotting import INK, Handle, axes_style, break_jumps, movable, nice_ylim, plain_axes
from .reading import UserError, normalize, read_point
from .trigonometry import draw_angle


# ----- pictures: each one gets (fig, values, typed values) --------------------
def shape(name, **parts):
    """
    A shape of the page Geometry. parts says what its sizes are here: the letter of a value,
    or a function of the values for a size that the formula does not use.
    """
    def picture(fig, q, _typed):
        sizes = {s: q[p] if isinstance(p, str) else p(q) for s, p in parts.items()} if q else {}
        draw_shapes(fig, name, [sizes],
                    {s: p if isinstance(p, str) else "" for s, p in parts.items()})
        a, b, c = (sizes.get(s, 0) for s in "abc")
        if name == "Triangle" and abs(a * a + b * b - c * c) < 1e-6 * c * c:
            k = 0.08 * min(a, b)                    # the sign of a right angle
            fig.axes[0].plot([a - k, a - k, a], [0, k, k], color=INK.BLUE, lw=1.5)
    return picture


def kite(fig, q, _typed):
    high, wide = (q["d₁"], q["d₂"]) if q else (8, 6)
    ax = fig.add_subplot(111)
    points = np.array([(0, 0), (wide / 2, 0.65 * high), (0, high), (-wide / 2, 0.65 * high)])
    ax.fill(*points.T, color=INK.BLUE, alpha=0.15)
    ax.plot(*np.vstack([points, points[:1]]).T, color=INK.BLUE, lw=2)
    for name, line, place, up in (("d₁", points[[0, 2]], (0, 0.3 * high), 6),
                                  ("d₂", points[[1, 3]], (0, 0.65 * high), -14)):
        ax.plot(*line.T, "--", color=INK.RED, lw=2)
        ax.annotate(f"{name} = {q[name]:.5g}" if q else name, place, (6, up),
                    textcoords="offset points", color=INK.RED, fontsize=11)
    ax.set_aspect("equal", adjustable="datalim"), ax.margins(0.25), ax.grid(True, alpha=0.3)


def points(middle=False, line=False, second="₂"):
    """Two points: the way between them, the point in the middle, or the line through them."""
    names = [("x₁", "y₁"), ("x" + second, "y" + second)]

    def picture(fig, q, typed):
        ax = fig.add_subplot(111)
        axes_style(ax, "x", "y")
        (a, b), (c, d) = ends = [(q[s], q[t]) for s, t in names]
        if line and a != c:
            ax.axline((a, b), slope=(d - b) / (c - a), color=INK.BLUE, lw=2)
        else:
            ax.plot([a, c], [b, d], color=INK.BLUE, lw=2)
        if not middle:                              # the way along x, and then along y
            ax.plot([a, c, c], [b, b, d], "--", color=INK.ORANGE, lw=1.5)
            for size, place, move in ((c - a, ((a + c) / 2, b), (0, -14 if d >= b else 7)),
                                      (d - b, (c, (b + d) / 2), (6, 0))):
                ax.annotate(f"{size:.5g}", place, move, textcoords="offset points",
                            ha="left" if move[0] else "center")
        for k, (x, y) in enumerate(ends):
            ax.plot(x, y, "o", color=INK.RED, ms=8)
            if not {*names[k]} <= typed.keys():
                ax.annotate(f"({x:.5g}, {y:.5g})", (x, y), (8, 8), textcoords="offset points")
        if middle:
            ax.plot(q["x"], q["y"], "o", color=INK.GREEN, ms=10)
            ax.annotate(f"({q['x']:.5g}, {q['y']:.5g})", (q["x"], q["y"]), (10, -14),
                        textcoords="offset points")
        ax.margins(0.35)
        ax.set_aspect("equal", adjustable="datalim")
        # the mouse can move the points whose numbers the user has typed
        movable(ax, [Handle(f"P{k}", ends[k], lambda place, digits, axis, pair=names[k]: {
            s: rounded(v, digits) for n, (s, v) in enumerate(zip(pair, place))
            if axis in (None, n)}, label="P" + "₁₂"[k])
            for k in range(2) if {*names[k]} <= typed.keys()])
    return picture


def parabola(fig, q, _typed):
    a, b, c = q["a"], q["b"], q["c"]
    top, d = -b / (2 * a), b * b - 4 * a * c
    wide = max(1.6 * np.sqrt(abs(d)) / abs(2 * a), 1)
    xs = np.linspace(top - wide, top + wide, 400)
    ax = fig.add_subplot(111)
    axes_style(ax, "x", "y")
    ax.plot(xs, a * xs ** 2 + b * xs + c, color=INK.BLUE, lw=2)
    for side in ((-1, 1) if d > 0 else (1,) if d == 0 else ()):
        x = top + side * np.sqrt(d) / abs(2 * a)
        ax.plot(x, 0, "o", color=INK.RED, ms=9)
        ax.annotate(f"x = {x:.5g}", (x, 0), (8 * side, -16 if a > 0 else 8),
                    textcoords="offset points", ha="left" if side > 0 else "right")


def terms(rule, last=False):
    """One column for each term of a sum or a sequence."""
    def picture(fig, q, _typed):
        n, most = round(q["n"]), 40
        ks = np.arange(1, min(n, most) + 1)
        ax = plain_axes(fig, "Term", "Its value")
        bars = ax.bar(ks, [rule(k, q) for k in ks], width=0.8 if len(ks) > 1 else 0.3,
                      color=INK.BLUE)
        if last and n <= most:                      # the term that the question is about
            bars[-1].set_color(INK.ORANGE)
        if n <= 12:
            ax.bar_label(bars, fmt="%.5g", padding=2)
            ax.set_xticks(ks)
        elif n > most:
            ax.set_xlabel(f"Term (the first {most} of {n})")
        ax.axhline(0, color="#555", lw=0.9), ax.margins(y=0.1)
    return picture


def columns(*names):
    """Amounts of the same kind next to each other. The last one is what they are about."""
    def picture(fig, q, _typed):
        ax = plain_axes(fig)
        bars = ax.bar([LABELS.get(s, s) for s in names], [q[s] for s in names], width=0.5,
                      color=[INK.BLUE] * (len(names) - 1) + [INK.ORANGE])
        ax.bar_label(bars, fmt="%.7g", padding=2)
        ax.axhline(0, color="#555", lw=0.9), ax.margins(y=0.1)
    return picture


def graph(name, end=None):
    """How the left side of the formula changes with one of its values."""
    def picture(fig, q, _typed):
        law, here = picture.law, q[name]
        v = next(s for s in law.free_symbols if str(s) == name)
        f = sp.lambdify(v, law.rhs.subs({s: q[str(s)] for s in law.free_symbols - {v}}), "numpy")
        xs = np.linspace(0, end or 2 * here or 1, 401)
        with np.errstate(all="ignore"):
            ys = break_jumps(np.broadcast_to(f(xs), xs.shape))
        ax = plain_axes(fig, picture.titles[name], picture.titles[str(law.lhs)])
        ax.plot(xs, ys, color=INK.BLUE, lw=2)
        value = q[str(law.lhs)]
        ax.plot([here, here, 0], [0, value, value], "--", color="#777", lw=1)
        ax.plot(here, value, "o", color=INK.RED, ms=9)
        up = ys[-1] > value if here > 0 else value > ys[0]      # then the curve is above the text
        ax.annotate(f"({here:.5g}, {value:.7g})", (here, value), (8, -14 if up else 8),
                    textcoords="offset points")
        if np.isfinite(ys[0]):
            nice_ylim(ax, [ys, [value]])
        else:                                       # 1/t starts at infinity
            ax.set_ylim(0, 4 * value)
    return picture


def circle(fig, q, _typed):
    draw_angle(fig, np.radians(q["θ"]), True, True)
    top, bottom = fig.axes
    top.set(xlabel="cos θ", ylabel="sin θ"), bottom.set_xlabel("θ (degrees)")


# ----- the formulas -----------------------------------------------------------
# "number. name": (formula, boxes, picture)
#   formula : as a book writes it. Two formulas have ", " between them
#   boxes   : "symbol=example Name (unit)" with ", " between them. The box without an example
#             is what the topic finds at first. A sign before the symbol says what it can be:
#             nothing: more than 0    ±: any number    #: a whole number from 1
#   A fourth part has the formulas to solve, if they are not the one that the book shows
LABELS = {"CP": "Cost price", "SP": "Selling price", "part": "Part", "whole": "Whole"}
LINE = "±x₁=1 Point 1: x, ±y₁=2 Point 1: y, ±x₂=5 Point 2: x, ±y₂=5 Point 2: y"
FORMULAS = {
    "Flat shapes": {
        "1. Area of a rectangle": (
            "A = l·b", "l=6 Length, b=4 Width, A= Area", shape("Rectangle", a="l", b="b")),
        "2. Perimeter of a rectangle": (
            "P = 2·(l + b)", "l=6 Length, b=4 Width, P= Perimeter",
            shape("Rectangle", a="l", b="b")),
        "3. Area of a square": ("A = a²", "a=5 Side, A= Area", shape("Square", a="a")),
        "4. Perimeter of a square": (
            "P = 4·a", "a=5 Side, P= Perimeter", shape("Square", a="a")),
        "5. Area of a triangle": (
            "A = ½·b·h", "b=8 Base, h=5 Height, A= Area",
            shape("Triangle", a="b", h="h", b=lambda q: np.hypot(0.65 * q["b"], q["h"]),
                  c=lambda q: np.hypot(0.35 * q["b"], q["h"]))),
        "6. Perimeter of a triangle": (
            "P = a + b + c", "a=6 Side a, b=5 Side b, c=4 Side c, P= Perimeter",
            shape("Triangle", a="a", b="b", c="c")),
        "7. Area of a circle": ("A = π·r²", "r=3 Radius, A= Area", shape("Circle", r="r")),
        "8. Circumference of a circle": (
            "C = 2·π·r", "r=3 Radius, C= Circumference", shape("Circle", r="r")),
        "9. Area of a parallelogram": (
            "A = b·h", "b=7 Base, h=4 Height, A= Area",
            shape("Parallelogram", a="b", h="h", b=lambda q: 1.1 * q["h"])),
        "10. Area of a trapezium": (
            "A = ½·(a + b)·h", "a=9 Base a, b=5 Base b, h=4 Height, A= Area",
            shape("Trapezoid", a="a", b="b", h="h", **dict.fromkeys(
                "cd", lambda q: np.hypot((q["a"] - q["b"]) / 2, q["h"])))),
        "11. Area of a rhombus": (
            "A = ½·d₁·d₂", "d₁=8 Diagonal 1, d₂=6 Diagonal 2, A= Area",
            shape("Rhombus", p="d₁", q="d₂")),
        "12. Area of a kite": (
            "A = ½·d₁·d₂", "d₁=8 Diagonal 1, d₂=6 Diagonal 2, A= Area", kite),
        "50. Area of an equilateral triangle": (
            "A = √(3)/4·a²", "a=6 Side, A= Area", shape("Triangle", a="a", b="a", c="a"))},
    "Solids": {
        "13. Volume of a cube": ("V = a³", "a=4 Side, V= Volume", shape("Cube", a="a")),
        "14. Volume of a cuboid": (
            "V = l·b·h", "l=6 Length, b=4 Width, h=3 Height, V= Volume",
            shape("Cuboid", a="l", b="b", c="h")),
        "15. Volume of a cylinder": (
            "V = π·r²·h", "r=3 Radius, h=6 Height, V= Volume", shape("Cylinder", r="r", h="h")),
        "16. Volume of a cone": (
            "V = 1/3·π·r²·h", "r=3 Radius, h=5 Height, V= Volume", shape("Cone", r="r", h="h")),
        "17. Volume of a sphere": (
            "V = 4/3·π·r³", "r=3 Radius, V= Volume", shape("Sphere", r="r")),
        "18. Curved surface area of a cylinder": (
            "CSA = 2·π·r·h", "r=3 Radius, h=6 Height, CSA= Curved area",
            shape("Cylinder", r="r", h="h")),
        "19. Total surface area of a cylinder": (
            "TSA = 2·π·r·(h + r)", "r=3 Radius, h=6 Height, TSA= Total area",
            shape("Cylinder", r="r", h="h")),
        "20. Curved surface area of a cone": (
            "CSA = π·r·l", "r=3 Radius, l=5 Slant height, CSA= Curved area",
            shape("Cone", r="r", s="l", h=lambda q: np.sqrt(q["l"] ** 2 - q["r"] ** 2))),
        "21. Total surface area of a cone": (
            "TSA = π·r·(l + r)", "r=3 Radius, l=5 Slant height, TSA= Total area",
            shape("Cone", r="r", s="l", h=lambda q: np.sqrt(q["l"] ** 2 - q["r"] ** 2))),
        "22. Surface area of a sphere": (
            "SA = 4·π·r²", "r=3 Radius, SA= Surface area", shape("Sphere", r="r"))},
    "Points, lines and angles": {
        "23. Pythagoras theorem": (
            "c² = a² + b²", "a=3 Leg a, b=4 Leg b, c= Hypotenuse",
            shape("Triangle", a="a", b="b", c="c")),
        "24. Distance formula": (
            "d = √((x₂ - x₁)² + (y₂ - y₁)²)", LINE + ", ±d= Distance", points()),
        "25. Midpoint formula": (
            "x = (x₁ + x₂)/2, y = (y₁ + y₂)/2", LINE + ", ±x= Middle: x, ±y= Middle: y",
            points(middle=True)),
        "26. Slope of a line": (
            "m = (y₂ - y₁)/(x₂ - x₁)", LINE + ", ±m= Slope", points(line=True)),
        "27. Equation of a line": (
            "y - y₁ = m·(x - x₁)", "±m=2 Slope, ±x₁=1 Point: x, ±y₁=3 Point: y, "
            "±x=4 Other point: x, ±y= Other point: y", points(line=True, second="")),
        "49. Trigonometric identity": (
            "sin²θ + cos²θ = 1", "±θ=30 Angle (°), ±s= sin θ, ±c= cos θ", circle,
            "s² + c² = 1, s = sin θ, c = cos θ")},
    "Equations and sums": {
        "28. Quadratic formula": (
            "x = (-b ± √(b² - 4·a·c))/(2·a)", "±a=1 Number a, ±b=-5 Number b, ±c=6 Number c, "
            "±x= Solution", parabola, "a·x² + b·x + c = 0"),
        "29. Sum of the first n natural numbers": (
            "S = n·(n + 1)/2", "#n=10 How many, S= Sum", terms(lambda k, q: k)),
        "30. Sum of the squares of the first n": (
            "S = n·(n + 1)·(2·n + 1)/6", "#n=10 How many, S= Sum", terms(lambda k, q: k * k)),
        "31. Arithmetic progression: term n": (
            "aₙ = a + (n - 1)·d", "±a=3 First term, ±d=4 Step, #n=10 Which term, ±aₙ= Term n",
            terms(lambda k, q: q["a"] + (k - 1) * q["d"], last=True)),
        "32. Arithmetic progression: sum": (
            "Sₙ = n/2·(2·a + (n - 1)·d)",
            "±a=3 First term, ±d=4 Step, #n=10 How many, ±Sₙ= Sum of n",
            terms(lambda k, q: q["a"] + (k - 1) * q["d"]))},
    "Money and percent": {
        "33. Compound interest": (
            "A = P·(1 + R/100)ⁿ", "P=1000 Start amount, R=5 Rate (%), n=10 Years, A= End amount",
            graph("n")),
        "34. Simple interest": (
            "SI = P·R·T/100", "P=1000 Start amount, R=5 Rate (%), T=10 Years, SI= Interest",
            graph("T")),
        "35. Percentage": (
            "p = part/whole·100", "part=45 Part, whole=60 Whole, p= Percent (%)",
            columns("whole", "part")),
        "36. Profit": ("Profit = SP - CP", "SP=120 Selling price, CP=100 Cost price, "
                       "±Profit= Profit", columns("CP", "SP", "Profit")),
        "37. Loss": ("Loss = CP - SP", "CP=100 Cost price, SP=80 Selling price, ±Loss= Loss",
                     columns("CP", "SP", "Loss")),
        "38. Profit percentage": (
            "p = Profit/CP·100", "Profit=20 Profit, CP=100 Cost price, p= Percent (%)",
            columns("CP", "Profit")),
        "39. Loss percentage": (
            "p = Loss/CP·100", "Loss=20 Loss, CP=100 Cost price, p= Percent (%)",
            columns("CP", "Loss"))},
    "Physics": {
        "40. Speed": ("v = d/t", "d=100 Distance (m), t=8 Time (s), v= Speed (m/s)", graph("t")),
        "41. Density": (
            "ρ = m/V", "m=500 Mass (kg), V=0.25 Volume (m³), ρ= Density (kg/m³)", graph("V")),
        "42. Pressure": (
            "P = F/A", "F=200 Force (N), A=0.5 Area (m²), P= Pressure (Pa)", graph("A")),
        "43. Work": ("W = F·s·cos θ", "F=50 Force (N), s=10 Distance (m), ±θ=60 Angle (°), "
                     "±W= Work (J)", graph("θ", 180)),
        "44. Kinetic energy": (
            "KE = ½·m·v²", "m=2 Mass (kg), v=10 Speed (m/s), KE= Energy (J)", graph("v")),
        "45. Potential energy": (
            "PE = m·g·h", "m=2 Mass (kg), g=9.81 Gravity (m/s²), ±h=10 Height (m), "
            "±PE= Energy (J)", graph("h")),
        "46. Newton's second law": (
            "F = m·a", "m=5 Mass (kg), ±a=3 Acceleration (m/s²), ±F= Force (N)", graph("a")),
        "47. Ohm's law": ("V = I·R", "I=2 Current (A), R=6 Resistance (Ω), V= Voltage (V)",
                          graph("I")),
        "48. Power": ("P = W/t", "W=600 Work (J), t=20 Time (s), P= Power (W)", graph("t"))},
}
ALL_FORMULAS = {name: data for group in FORMULAS.values() for name, data in group.items()}

# What is impossible although each number alone is fine:  number: (letters, test, message)
WRONG = {
    6: ("abc", lambda a, b, c: 2 * max(a, b, c) >= a + b + c,
        "No such triangle: each side must be shorter than the other two together."),
    20: ("rl", lambda r, l: l <= r, "The slant height must be longer than the radius."),
    21: ("rl", lambda r, l: l <= r, "The slant height must be longer than the radius."),
    26: (("x₁", "x₂"), lambda a, b: a == b, "The line is vertical (x₁ = x₂), so it has no slope."),
    28: ("a", lambda a: a == 0, "a must not be 0, or the equation is not quadratic."),
    33: ("n", lambda n: n > 1000, "Use at most 1000 years."),
    43: ("θ", lambda θ: not 0 <= θ <= 180, "The angle must be from 0 to 180 degrees."),
    49: ("θ", lambda θ: abs(θ) > 3600, "The angle must be from -3600 to 3600 degrees."),
}
# More to say about the result:  number: (letters, line about these values or "")
NOTES = {
    27: (("m", "x₁", "y₁"), lambda m, a, b: "The line:  " + geo_text(show(
        m * sp.Symbol("x") + b - m * a).join(["y = ", ""]))),
    31: ("adn", lambda a, d, n: "The sequence:  " + ", ".join(
        number(a + k * d) for k in range(min(int(n), 6))) + (", ..." if n > 6 else "")),
    32: ("adn", lambda a, d, n: f"The last term:  {number(a + (n - 1) * d)}"),
    33: ("PA", lambda P, A: f"The interest:  A - P = {number(A - P)}"),
    34: (("P", "SI"), lambda P, SI: f"Together:  P + SI = {number(P + SI)}"),
    36: (("Profit",), lambda p: f"A negative profit is a loss of {number(-p)}." * bool(p < 0)),
    49: ("sc", lambda s, c: f"Check:  sin²θ + cos²θ = {number(s ** 2)} + {number(c ** 2)} = "
         f"{number(s ** 2 + c ** 2)} ✓"),
    37: (("Loss",), lambda p: f"A negative loss is a profit of {number(-p)}." * bool(p < 0)),
}


# ----- reading the table ------------------------------------------------------
SIGNS = {"·": "*", "½": "1/2", "²": "**2", "³": "**3", "ⁿ": "**n", "√": "sqrt", "π": "pi",
         "sin θ": "sin(pi*θ/180)", "cos θ": "cos(pi*θ/180)", "₁": "1", "₂": "2", "ₙ": "n"}


def plain(text):
    """The signs of a book as Python writes them."""
    for sign, code in SIGNS.items():
        text = text.replace(sign, code)
    return text


def formula_boxes(topic):
    """The boxes of a topic: (symbol, name, example)"""
    parts = [re.match(r"[±#]?(\w+[₁₂ₙ]?)=(\S*) (.+)", q).groups()
             for q in ALL_FORMULAS[topic][1].split(", ")]
    return [(s, name, example) for s, example, name in parts]


def read_topic(topic):
    """The formulas of a topic: [(as the book writes it, equation)]"""
    names = {plain(s): sp.Symbol(s) for s, *_ in formula_boxes(topic)}
    return [(text, sp.Eq(*(sp.sympify(side, locals=names) for side in plain(text).split(" = ")),
                         evaluate=False))
            for text in ALL_FORMULAS[topic][-1 if len(ALL_FORMULAS[topic]) > 3 else 0].split(", ")]


# ----- text -------------------------------------------------------------------
def nice(e):
    """An expression as a book writes it:  (-y₁ + y₂)/m  becomes  (y₂ - y₁)/m"""
    text = re.sub(r"\b(sin|cos)\(π·θ/180\)", r"\1 θ", geo_text(e))
    return re.sub(r"(^|\()-([^\s()]+) \+ ([^\s()]+)(?=\)|$)", r"\1\3 - \2", text)


def put_numbers(text, known):
    """The same formula with the known numbers in place of the letters."""
    def value(m):
        v = next((v for s, v in known.items() if str(s) == m[0]), None)
        if v is None:
            return m[0]
        new = geo_text(typed_text(v))
        new = new if len(new) < 13 else number(sp.N(v, 20))
        return (new if re.fullmatch(r"[\d.]+", new) else f"({new})") + "°" * (m[0] == "θ")
    return re.sub(r"[A-Za-zρθ]+[₁₂ₙ]?", value, text.replace("ⁿ", "^n"))


def result(e, unit=""):
    """The number, and its exact form if that says more:  9·π  ≈  28.274334"""
    e = sp.nsimplify(e) if e.is_Integer else e
    value = number(sp.N(e, 20), 0)
    if not e.is_Rational or (e.q < 1000 and sp.Rational(1, e.q) != sp.Rational(str(1 / e.q))):
        value = geo_value(e)
    value = re.sub(r"√\((\d+)\)", r"√\1", value)
    return f"{value} {unit}".strip().replace(" °", "°")


# ----- solving ----------------------------------------------------------------
def turn_round(text, law, v):
    """
    The formula solved for v, one step after another from the outside to the inside. Gives
    [(as text, as expression)], or [] if v stands in it more than once.
    """
    if law.lhs == v:
        return [(text.split(" = ")[1], law.rhs)]
    e, other = law.args if law.lhs.has(v) else law.args[::-1]
    if e.count(v) + other.count(v) > 1:
        return []
    ways, word = [(other, other)], sp.Symbol        # a root is one word in the text
    while e != v:
        if e.is_Add:
            c, e = e.as_independent(v, as_Add=True)
            ways = [(p - c, q - c) for p, q in ways]
        elif e.is_Mul:
            c, e = e.as_independent(v, as_Add=False)
            ways = [(p / c, q / c) for p, q in ways]
        elif e.is_Pow and e.exp.has(v):             # the years of the compound interest
            ways = [(word(f"ln({nice(p)})/ln({nice(e.base)})"), sp.log(q) / sp.log(e.base))
                    for p, q in ways]
            e = e.exp
        elif e.is_Pow and e.exp in (-1, sp.S.Half):
            ways, e = [(p ** (1 / e.exp), q ** (1 / e.exp)) for p, q in ways], e.base
        elif e.is_Pow:
            k = e.exp
            name = (lambda p: f"√({nice(p)})") if k == 2 else (lambda p: f"({nice(p)})^(1/{k})")
            ways = [(sign * word(name(p)), sign * q ** (1 / k)) for p, q in ways
                    for sign in ((1, -1) if k == 2 else (1,))]
            e = e.base
        else:                                       # sin θ or cos θ has two angles
            arc, name, turn = (sp.acos, "arccos", 360) if e.func == sp.cos else \
                (sp.asin, "arcsin", 180)
            ways = [pair for p, q in ways for a in [arc(q) * 180 / sp.pi] for pair in (
                (word(f"{name}({nice(p)})"), a), (word(f"{turn}° - {name}({nice(p)})"), turn - a))]
            e = v
    return [(nice(p), q) for p, q in ways]


def short(e, digits):
    """An exact fraction with endless digits becomes a decimal number."""
    long_ = any(max(abs(w.p), w.q) > 10 ** digits for w in e.atoms(sp.Rational))
    return sp.N(e, 30) if long_ else e


def values_of(text, law, v, known):
    """The possible values of the only unknown v: [(formula as text or "", value)]"""
    ways = turn_round(text, law, v)
    if ways:
        found = [(p, sp.zoo if any(w.exp.is_negative and w.base.subs(known) == 0
                                   for w in q.atoms(sp.Pow)) else q.subs(known)) for p, q in ways]
    else:
        e = sp.expand((law.lhs - law.rhs).subs(known))
        poly = sp.Poly(e, v)
        exact = poly.degree() == 3 and all(c.is_Rational for c in poly.all_coeffs())
        found = [("", r) for r in (sp.real_roots(poly) if exact else sp.solve(e, v))]
    out = []
    for p, q in found:
        q = short(q, 60)
        if str(v) == "θ" and is_real(sp.N(q)) and sp.N(q) < 0:
            q += 360
        if all(q != old for _, old in out):
            out.append((p, q))
    return out


def complete(laws, known, wrong, steps=()):
    """
    Finds one value after another. wrong(symbol, value) says why a value is not possible.
    Returns ([(values, steps)], reasons against the others)
    """
    for text, law in laws:
        missing = law.free_symbols - known.keys()
        if len(missing) == 1:
            v, out, reasons = missing.pop(), [], []
            for way, value in values_of(text, law, v, known):
                reason = wrong(v, value)
                if reason:
                    reasons.append(reason)
                    continue
                more = complete(laws, {**known, v: value}, wrong,
                                (*steps, (v, text, way, value, known)))
                out += more[0]
                reasons += more[1]
            return out, reasons
        if not missing and not holds(law, known):
            return [], []
    return [(known, steps)], []


def holds(law, known):
    left, right = (complex(sp.N(side.subs(known), 20)) for side in law.args)
    return abs(left - right) <= 1e-9 * max(abs(left), abs(right), 1e-9)


def quadratic(known):
    """The steps of the quadratic formula, with the two solutions."""
    a, b, c = (known[sp.Symbol(s)] for s in "abc")
    d = sp.expand(b * b - 4 * a * c)
    lines = ["The number under the root:", "D = b² - 4·a·c",
             put_numbers("D = b² - 4·a·c", known), f"D = {result(d)}", ""]
    if d == 0:
        return [*lines, "D is 0, so there is one solution:", "x = -b/(2·a)",
                f"x = {result(-b / (2 * a))}"]
    lines += ["x = (-b ± √D)/(2·a)", put_numbers("x = (-b ± √(D))/(2·a)", {**known, "D": d}), ""]
    if d < 0:
        lines += ["D is negative, so no real number solves it.", "The complex solutions:"]
    roots = [sp.radsimp((-b + s * sp.sqrt(d)) / (2 * a)) for s in (1, -1)]
    return lines + [f"{s} = {result(r) if d > 0 else number(sp.N(r, 20))}"
                    for s, r in zip(("x₁", "x₂"), roots)]


def solve_formula(topic, texts):
    """
    topic : a name from FORMULAS
    texts : the typed values, such as {"l": "6", "b": "4", "A": ""}; an empty one is computed
    Returns (result lines, plot function)
    """
    key, boxes, laws = int(topic.split(".")[0]), formula_boxes(topic), read_topic(topic)
    formula, marks, picture = ALL_FORMULAS[topic][:3]
    title = {s: name for s, name, _ in boxes}
    unit = {s: "".join(re.findall(r"\((.+)\)", name)) for s, name in title.items()}
    name = {s: text.split(" (")[0] for s, text in title.items()}
    head = [topic, "", "Formula:", *("   " + q for q in formula.split(", "))]
    known = {}
    for s in title:
        text = normalize(texts.get(s, "")).strip()
        if text:                                    # 5.97e24 means 5.97·10^24
            text = re.sub(r"(\d\.?)[eE]([+-]?\d+)$", r"\1*10^(\2)", text)
            known[sp.Symbol(s)] = short(read_point(text, name[s]), 15)

    def wrong(v, value, typed=False):
        """Why this value is impossible, or "" if it is fine."""
        s = str(v)
        if value.has(sp.zoo, sp.nan, sp.oo):
            return f"These numbers do not give a value for {name[s]}: it would need a " \
                   "division by zero."
        if not is_real(sp.N(value, 20)):
            return f"No real value of {name[s]} fits these numbers."
        value = sp.re(sp.N(value, 20))
        if abs(value) > 1e100:
            return f"{name[s]} is too large."
        text = f"{name[s]} " + ("must be" if typed else f"would be {number(value, 0)}, but it must be")
        whole = f"#{s}=" in marks
        if whole and (abs(value - round(value)) > 1e-9 or not 1 <= value <= 1e6):
            return f"{text} a whole number from 1 to 1000000."
        if not whole and f"±{s}=" not in marks and not value > 0:
            return f"{text} greater than 0."
        return ""

    def impossible(q):
        letters, test, message = WRONG.get(key, ((), None, ""))
        values = [q.get(sp.Symbol(s)) for s in letters]
        return message if letters and None not in values and test(*values) else ""

    if not known:
        draw = picture if picture is kite or picture.__qualname__.startswith("shape") else None
        return ([*head, "", "Symbols:", *(f"{s} : {text}" for s, text in title.items()), "",
                 "Enter the values you know, then press Solve and Plot."],
                draw and (lambda fig: draw(fig, {}, {})))
    problem = next(filter(None, (wrong(v, q, True) for v, q in known.items())), "") or \
        impossible(known)
    if problem:
        raise UserError(problem)

    lines = [*head, "", "Given:"] + [
        f"{s} = {result(known[sp.Symbol(s)], unit[s])}" for s in title if sp.Symbol(s) in known]
    if len(known) == len(title):
        return check_values(lines, laws, known), None
    solving = key == 28 and sp.Symbol("x") not in known and len(known) == 3
    if solving:
        found, lines = [(known, ())], [*lines, "", *quadratic(known)]
    else:
        found, reasons = complete(laws, known, wrong)
        if not found:
            raise UserError(reasons[0] if reasons else "These values do not fit together.")
    found = [q for q in found if not impossible(q[0])] or [found[0]]
    if impossible(found[0][0]):
        raise UserError(impossible(found[0][0]))
    letters, note = NOTES.get(key, ((), None))
    left = [name[s] for s in title if sp.Symbol(s) not in found[0][0]]
    noted = letters and all(sp.Symbol(s) in found[0][0] for s in letters)
    if left and not found[0][1] and not solving and not noted:
        raise UserError("Too many empty boxes. Enter one more of these:\n" + ", ".join(left))
    for k, (values, steps) in enumerate(found, 1):
        if len(found) > 1:
            lines += ["", f"Solution {k}:"]
        for v, text, way, value, before in steps:
            s, answer = str(v), result(value, unit[str(v)])
            if way:
                rows = [f"{s} = {way}", f"{s} = {put_numbers(way, before)}"]
            else:                                   # it stands in the formula more than once
                rows = [text, put_numbers(text, before)]
            rows += [f"{s} = {answer}"] * (rows[-1] != f"{s} = {answer}")
            lines += ["", f"{name[s]}:", *rows]
    values, steps = found[0]
    if noted:
        text = note(*(values[sp.Symbol(s)] for s in letters))
        lines += ["", text] if text else []
    if left and not solving:
        lines += ["", "Not enough values to compute: " + ", ".join(left)]
    numbers = {str(v): float(sp.N(q)) for v, q in values.items()}

    def plot(fig):
        if picture.__qualname__.startswith("graph"):
            picture.law, picture.titles = laws[0][1], {
                s: f"{s}  -  {text}" for s, text in title.items()}
        picture(fig, numbers, {str(v): q for v, q in known.items()})
        answer = ",  ".join(f"{v} = {float(sp.N(q)):.7g} {unit[str(v)]}".strip()
                            for v, _, _, q, _ in steps)
        fig.axes[0].set_title(topic.split(". ")[1] + (f":  {answer}" if answer else ""),
                              fontsize=11)
    missing = {s for s in title if s not in numbers} - ({"x"} if solving else set())
    return lines, None if missing else plot


def check_values(lines, laws, known):
    """All the boxes are full: is it true?"""
    lines = [*lines, "", "All the values are given, so this only checks them:"]
    for text, law in laws:
        left, right = (result(side.subs(known)) for side in law.args)
        good = holds(law, known)
        lines += ["", text, put_numbers(text, known), f"{left} {'=' if good else '≠'} {right}  "
                  + ("true ✓" if good else "false ✗")]
    return lines
