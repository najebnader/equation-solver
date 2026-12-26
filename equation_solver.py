# -*- coding: utf-8 -*-
"""
Equation Solver
=================================
Solves and plots:
  1) Linear, quadratic, cubic and higher-degree equations
  2) Exponential, logarithmic and trigonometric equations
  3) Equations with imaginary (complex) roots or coefficients
  4) Differential equations, with or without initial conditions
  5) Systems of equations in x, y and z
  6) Geometric formulas (16 shapes): perimeter, area and volume from any known values
  7) Trigonometry: identities, inverse functions, standard values, any triangle
  8) Calculus: limits, derivatives, integrals, series, and their formulas
  9) Integrals in the physical world: motion, work, pressure, electricity, gravity...
 10) The 30 integrals of physics: over time, paths, surfaces and volumes
 11) Matrices: the types of a matrix, determinant, inverse and eigenvalues
 12) Matrix operations: + - · /, powers, systems, row reduction, decompositions
 13) Statistics and probability: data, distributions, confidence and tests
 14) Numerical analysis: roots, interpolation, integrals, differential equations
 15) Vectors: products, lines and planes, gradient, divergence and curl
 16) Any problem: one box that reads equations, integrals, derivatives, limits, sums and
     matrices as a book writes them, such as  ∫ 0 to 3 (3 - x) dx
 17) Save as PDF: the problem, the solution with its steps, and the plot in one file

Moving with the mouse: drag a circle or its arrow, and the numbers and the solution
change with it. The small arrows x, y and z change only one number. This works with
  - all the vectors and points of the Vectors page, in the plane and in space
  - the cross product of the Matrices page
  - the roots of a polynomial, and the solutions of a system in x, y or x, y, z:
    the equation in the box changes, so that its solution is where you put it
In space, drag an empty place to turn the plot.

The menus: File, Edit, Problems (the ten pages, and the topics of each page behind its
arrow), Settings and Help. The settings are kept in the file .equation_solver.json in
your home folder. The button Colors changes the colors: a correct result is green, and red
means that it is wrong or that there is no solution.

Install (once):   pip install sympy numpy scipy matplotlib
Run:              python equation_solver.py

File sections:
  Section 1: Read the user's text and turn it into an equation
  Section 2: Helper tools
  Section 3: One equation with one unknown
  Section 4: Several unknowns and systems of equations
  Section 5: Differential equations
  Section 6: Choose the right solving method
  Section 7: Geometric formulas
  Section 8: Trigonometry
  Section 9: Calculus
  Section 10: Integrals in the physical world
  Section 11: The 30 integrals: time, paths, surfaces and volumes
  Section 12: Matrices
  Section 13: Statistics and probability
  Section 14: Numerical analysis
  Section 15: Vectors
  Section 16: One box for any problem
  Section 17: Saving a solution as a PDF file
  Section 18: Graphical interface
"""
import os
import sys

# A file of yours next to this one, such as numbers.py or queue.py, would hide the
# Python library of the same name and break numpy. So do not import from this folder.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]

import io
import json
import multiprocessing as mp
import pickle
import queue
import re
import subprocess
import textwrap
import threading
import time
import warnings
import webbrowser

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr,
    rationalize, standard_transformations)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Section 1: Reading the equation
# ---------------------------------------------------------------------------
x, y, z, t = sp.symbols("x y z t")
VARS = {"x": x, "y": y, "z": z}

# Allowed functions. log is base 10 and ln is the natural logarithm
FUNCS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot,
    "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "acot": sp.acot, "asec": sp.asec, "acsc": sp.acsc,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "coth": sp.coth, "sech": sp.sech, "csch": sp.csch,
    "exp": sp.exp, "sqrt": sp.sqrt, "cbrt": sp.cbrt, "abs": sp.Abs,
    "ln": sp.log, "log": lambda a: sp.log(a, 10),
    "log10": lambda a: sp.log(a, 10),
}
LETTERS = {"x": x, "y": y, "z": z, "t": t, "e": sp.E, "i": sp.I, "j": sp.I}
TRANSFORMS = standard_transformations + (
    convert_xor, implicit_multiplication_application, rationalize)

# Alternative symbols, converted to what Python understands.
REPLACE = {
    "\u0633": "x", "\u0635": "y", "\u0639": "z",    # Arabic letters for x, y, z
    "×": "*", "·": "*", "÷": "/", "−": "-",
    "–": "-", "²": "^2", "³": "^3", "π": " pi ", "√": " sqrt ",
    "’": "'", "‘": "'", "′": "'", "″": "''", '"': "''", "\u066b": ".",
}
# Arabic digits (U+0660 to U+0669) become 0 to 9
REPLACE.update({chr(0x660 + n): str(n) for n in range(10)})


class UserError(Exception):
    """An input error, shown to the user as a clear message."""


class MissingValues(UserError):
    """An exercise gives values that the user has not typed. The lines ask for them."""

    def __init__(self, message, lines):
        super().__init__(message)
        self.lines = lines


def normalize(text):
    for old, new in REPLACE.items():
        text = text.replace(old, new)
    return re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text)


# What a function without brackets takes, as in  sin 2x cos x  or  ln x^2  or  sin pi/6
NAMES = r"log_\d+(?!\d)|" + "|".join(rf"{f}(?!\d)" if "log" in f else f
                                     for f in sorted(FUNCS, key=len, reverse=True))
NUMBER = r"\d+(?:\.\d+)?(?![\d.])"
GROUP = r"\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)"
WORD = rf"(?!(?:{NAMES})(?![A-Za-z]))[A-Za-z]+(?:\0[A-Za-z]+)*\d*(?![\w\0'])"
POWER = rf"(?:\s*\^\s*(?:-?{NUMBER}|{GROUP}|{WORD}))?"
TERM = rf"(?:pi(?![A-Za-z])\s*\*?\s*)?{WORD}(?!\(){POWER}"
BARE = re.compile(
    rf"(?<![A-Za-z])({NAMES})(?![A-Za-z])({POWER})\s*(?!\()("
    rf"-?(?:(?:{NUMBER}\s*\*?\s*)?(?:{TERM}|{GROUP})|{NUMBER}{POWER}(?!\s*\*?\s*\())"
    rf"|\|[^|]+\||(?:{NAMES})(?![A-Za-z]){POWER}\s*{GROUP})(\s*/\s*{NUMBER}(?!\s*\())?", re.I)
ROOT = re.compile(rf"(?<![A-Za-z])(sqrt|cbrt)\s*({NUMBER})(?=\s*[*(]|\s+[^\s^]|\s*$)",
                  re.I)
ANGLES = "sin|cos|tan|cot|sec|csc"


def close_functions(text):
    """
    Writes the brackets that books leave out:  sin 2x cos x  ->  sin(2x) cos(x).
    Without them sympy would read  sin(2x·cos x).  Also  sin^-1 x  ->  asin(x)
    """
    text = re.sub(rf"(?<![A-Za-z])({ANGLES})\s*\^\s*(?:-1(?![\d.])|\(\s*-1\s*\))", r"a\1 ", text,
                  flags=re.I)
    text = ROOT.sub(r"\1(\2)", text)                # √2 x  is  √2 times x

    def bracket(m):
        name, power, inside, part = m.groups("")
        if part and re.search("pi", inside, re.I) and re.fullmatch(ANGLES, name, re.I):
            inside, part = inside + part, ""        # sin pi/6, but  sin x/2  is  sin(x)/2
        return f"{name}{power}({inside}){part}"
    for _ in range(9):                              # ln sin x  ->  ln sin(x)  ->  ln(sin(x))
        old, text = text, BARE.sub(bracket, text)
        if old == text:
            break
    return text


def parse_side(text, extra=None):
    """Turns text such as 2x^2 + e^x into a mathematical expression."""
    names = {**FUNCS, **LETTERS, "pi": sp.pi, **(extra or {})}
    text = re.sub(r"\|([^|]+)\|", r" abs(\1) ", text).strip()
    if not text:
        raise UserError("One side of the equation is empty.")
    bad = re.search(r"[^A-Za-z0-9\s+\-*/^().]", text)
    if bad:
        raise UserError(f"Unknown symbol:  {bad.group()}")
    if re.search(r"(?<!\d)\.(?!\d)", text):
        raise UserError("The point is only for decimal numbers, such as 0.5")
    # e^2x means e^(2x), and e^-3x^2 means e^(-3x^2)
    text = re.sub(r"(?<![A-Za-z])([eE])\s*\^\s*(-?\d+(?:\.\d+)?\s*[xyzt](?:\^\d+)?)"
                  r"(?![A-Za-z^(])", r"\1^(\2)", text)
    text = close_functions(text)
    text = re.sub(r"(\d)([A-Za-z])", r"\1 * \2", text)      # 2x  ->  2 * x

    def word(match):
        w = match.group()
        if w in names:
            return w
        if w.lower() in names:
            return w.lower()
        if all(c in LETTERS for c in w.lower()):            # xy  ->  x*y
            return "*".join(w.lower())
        raise UserError(
            f"I did not understand '{w}'. The variables are x, y and z, and powers use ^ as in x^2")

    text = re.sub(r"[A-Za-z]+\d*", word, text)
    try:
        value = parse_expr(text, local_dict=names, transformations=TRANSFORMS)
    except UserError:
        raise
    except Exception:
        raise UserError(f"Could not read:  {text}\nCheck the brackets and signs.")
    if not isinstance(value, sp.Expr):
        raise UserError(f"Could not read:  {text}")
    if value.has(sp.zoo, sp.nan, sp.oo):
        raise UserError("The equation contains a division by zero.")
    return value


def parse_equation(text, extra=None):
    """Returns both sides. Without an = sign, the right side is zero."""
    parts = text.split("=")
    if len(parts) > 2:
        raise UserError("Write only one = sign in each equation.")
    left = parse_side(parts[0], extra)
    right = parse_side(parts[1], extra) if len(parts) == 2 else sp.Integer(0)
    return left, right


# ---------------------------------------------------------------------------
# Section 2: Helper tools
# ---------------------------------------------------------------------------
BLUE, RED, GREEN, ORANGE = "#1f5fa8", "#c8372d", "#2b8a5a", "#c77700"
COLORS = [BLUE, ORANGE, GREEN, "#7a4fa3", RED]


def set_plot_colors(first, second, third, points):
    """The colors that the user chose for all the plots."""
    global BLUE, ORANGE, GREEN, RED
    BLUE, ORANGE, GREEN, RED = first, second, third, points
    COLORS[:] = [BLUE, ORANGE, GREEN, "#7a4fa3", RED]


def set_plot_style(fig, grid=True, names=True, width=1):
    """The grid, the names of the curves and their thickness, on a finished plot."""
    from matplotlib.collections import LineCollection
    from matplotlib.contour import ContourSet
    for ax in fig.axes:
        if not grid:
            ax.grid(False)
        for line in ax.lines:
            if line.get_linewidth() > 1:            # the thin ones are axes and helping lines
                line.set_linewidth(width * line.get_linewidth())
        for curve in ax.collections:
            if isinstance(curve, (LineCollection, ContourSet)):
                curve.set_linewidth([width * w for w in np.atleast_1d(curve.get_linewidth())])
    if not names:
        for legend in [*fig.legends, *(ax.get_legend() for ax in fig.axes)]:
            if legend:
                legend.remove()


def show(expr):
    """Readable text for an expression:  ** becomes ^  and I becomes i."""
    s = str(expr).replace("**", "^")
    s = re.sub(r"\bexp\(", "e^(", s)
    s = re.sub(r"\bI\b", "i", s)
    s = re.sub(r"\bE\b", "e", s)
    return re.sub(r"\blog\(", "ln(", s)


DIGITS = 8                                          # from the menu Settings


def digits_text(v, most=8):
    """
    A real number with most digits, or with fewer if the menu Settings says so. The part
    before the point stays whole: with 3 digits 1234.5 is 1234 and not 1.23e+03
    """
    if DIGITS < 8:
        whole = 0
        if abs(v) < 1e8:
            whole = most if v == int(v) else len(str(int(abs(v))))
        most = min(most, max(DIGITS, whole))
    return f"{v:.{most}g}"


def number(value, tiny=1e-13):
    """A real or complex number, with 8 significant digits if Settings has no other number."""
    c = complex(value)
    if abs(c) < tiny:
        return "0"
    size = abs(c)
    re_, im = c.real, c.imag
    re_ = 0.0 if abs(re_) < 1e-10 * size else re_
    im = 0.0 if abs(im) < 1e-10 * size else im
    if im == 0:
        return digits_text(re_)
    sign = "-" if im < 0 else "+"
    size_i = digits_text(abs(im))
    size_i = "i" if size_i == "1" else size_i + "i"
    if re_ == 0:
        return ("-" if im < 0 else "") + size_i
    return f"{digits_text(re_)} {sign} {size_i}"


def is_real(value):
    c = complex(value)
    return abs(c.imag) < 1e-9 * max(1.0, abs(c))


def numeric(expr, *variables):
    """Turns an expression into a fast numpy function (NaN outside its domain)."""
    f = sp.lambdify(variables, expr, ["scipy", "numpy"])

    def g(*args):
        args = [np.asarray(a, dtype=complex) for a in args]
        with np.errstate(all="ignore"):
            out = np.asarray(f(*args), dtype=complex)
            out = np.broadcast_to(out, np.broadcast(*args).shape)
            ok = np.abs(out.imag) <= 1e-9 * np.maximum(1, np.abs(out))
            return np.where(ok & np.isfinite(out), out.real, np.nan)
    return g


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


def window(points, user, default=(-10, 10)):
    """Plot range: the user's choice, or a suitable range around the solutions."""
    if user:
        return user
    points = [float(p) for p in points if np.isfinite(float(p))]
    if not points:
        return default
    low, high = min(points), max(points)
    pad = max(2.0, 0.6 * (high - low))
    return low - pad, high + pad


def nice_ylim(ax, arrays, include_zero=True, near=None):
    """
    Stops huge values from spoiling the plot. near is a mask of the points close
    to the solutions; if the curve grows very fast, they set the scale.
    """
    def limits(parts):
        vals = np.concatenate([np.ravel(a) for a in parts])
        vals = vals[np.isfinite(vals)]
        return np.percentile(vals, [4, 96]) if vals.size else None
    lim = limits(arrays)
    if lim is None:
        return
    if near is not None:
        close = limits([a[near] for a in arrays])
        if close is not None and 0 < 8 * np.ptp(close) < np.ptp(lim):
            lim = close[0] - np.ptp(close) / 2, close[1] + np.ptp(close) / 2
    low, high = lim
    if include_zero:
        low, high = min(low, 0), max(high, 0)
    pad = 0.15 * (high - low) or 1
    ax.set_ylim(low - pad, high + pad)


def break_jumps(ys):
    """Cuts the curve at discontinuities, so no false vertical line appears."""
    ys = np.array(ys, dtype=float)
    if np.isfinite(ys).any():
        size = max(np.nanpercentile(np.abs(ys), 90), 1e-9)
        jump = np.abs(np.diff(ys, prepend=ys[0])) > 5 * size
        flip = np.sign(ys) != np.sign(np.roll(ys, 1))
        ys[jump & flip] = np.nan
    return ys


def surface(f, lim, n=30):
    """
    Triangles of the surface f(x,y,z)=0 by Marching Tetrahedra: split the space
    into small tetrahedra and join the points where f changes sign.
    """
    axes = [np.linspace(a, b, n) for a, b in lim]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    V = f(P[..., 0], P[..., 1], P[..., 2]) + 1e-12
    corner = lambda A, c: A[tuple(slice(q, n - 1 + q) for q in c)]
    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    out = []
    for path in paths:
        c, corners = [0, 0, 0], [(0, 0, 0)]
        for q in path:
            c[q] = 1
            corners.append(tuple(c))
        p = np.stack([corner(P, c).reshape(-1, 3) for c in corners], axis=1)
        v = np.stack([corner(V, c).ravel() for c in corners], axis=1)
        ok = np.isfinite(v).all(axis=1)
        p, v = p[ok], v[ok]
        code = (v > 0) @ np.array([1, 2, 4, 8])

        def cut(rows, a, b):
            w = (v[rows, a] / (v[rows, a] - v[rows, b]))[:, None]
            return p[rows, a] * (1 - w) + p[rows, b] * w
        for a in range(4):                       # one corner on one side: triangle
            rows = np.isin(code, [1 << a, 15 - (1 << a)])
            others = [b for b in range(4) if b != a]
            out.append(np.stack([cut(rows, a, b) for b in others], axis=1))
        for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
            m = (1 << a) | (1 << b)              # two corners on each side: quad
            rows = np.isin(code, [m, 15 - m])
            q = [cut(rows, a, c), cut(rows, a, d), cut(rows, b, d), cut(rows, b, c)]
            out.append(np.stack([q[0], q[1], q[2]], axis=1))
            out.append(np.stack([q[0], q[2], q[3]], axis=1))
    tri = np.concatenate(out)
    # Turn all triangles the same way (negative to positive) for correct shading
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(normal, axis=1)
    tri, normal = tri[size > 1e-12], (normal / np.maximum(size, 1e-300)[:, None])[size > 1e-12]
    step = 0.02 * min(b - a for a, b in lim) * normal
    mid = tri.mean(axis=1)
    back = f(*(mid + step).T) < f(*(mid - step).T)
    tri[back] = tri[back][:, ::-1]
    return tri


def axes_style(ax, xlabel, ylabel):
    ax.axhline(0, color="#555", lw=0.9)
    ax.axvline(0, color="#555", lw=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


# ----- points of a plot that the mouse can move --------------------------------
class Handle:
    """
    A point of the plot that the mouse can move. Its new place gives new numbers.
    point : its place, with 2 numbers in the plane and 3 in space
    write : write(place, digits, axis) returns the new texts: {box: text}. axis is the
            only number that changes (0 for x, 1 for y, 2 for z), or None for all of them
    start : where its arrow begins, or None if it has no arrow
    names : the axes along which it can move alone. Each one gets a small arrow
    """
    def __init__(self, name, point, write, start=None, names="xyz", label=None):
        self.name, self.write, self.label = name, write, label
        self.point = np.array(point, dtype=float)
        self.start = None if start is None else np.array(start, dtype=float)
        self.names = tuple(names)[:len(self.point)]
        self.ax = None                              # the axes that show it, see movable()


def rounded(value, digits):
    """The text of a rounded number, without zeros at the end: 2.50 becomes 2.5"""
    text = f"{round(float(value), digits) + 0.0:.{max(digits, 0)}f}"
    return re.sub(r"\.?0+$", "", text) if digits > 0 else text


def typed_text(e):
    """An exact number as the user would type it: 5/2 becomes 2.5 and 1/3 stays 1/3."""
    text = f"{float(e):.10g}" if e.is_Rational else ""
    return text if text and "e" not in text and sp.Rational(text) == e else \
        show(e).replace(" ", "")


def move_arrow(name, v, start=None, factor=1, join=", "):
    """The end of the arrow  start + factor·v. Moving it changes the vector v in its box."""
    v, factor = list(v), float(factor)
    begin = np.zeros(len(v)) if start is None else np.array([float(e) for e in start])
    if factor == 0:                                 # the arrow does not depend on v
        return None

    def write(place, digits, axis):
        new = (place - begin) / factor
        return {name: join.join(rounded(q, digits) if axis in (None, k) else typed_text(e)
                                for k, (e, q) in enumerate(zip(v, new)))}
    return Handle(name, begin + factor * np.array([float(e) for e in v]), write, begin)


def move_point(name, p):
    """A point without an arrow. Moving it changes its numbers in the box."""
    h = move_arrow(name, p)
    h.start, h.label = None, name
    return h


def movable(ax, handles):
    """Tells the window which points of these axes the mouse can move."""
    fig = ax.figure
    fig.handles = dict(getattr(fig, "handles", {}))
    for h in handles:
        if h is not None:
            h.ax = ax
            fig.handles[h.name] = h


def held(fig, name, value):
    """While the mouse moves a point, the plot keeps the window that it had before."""
    if not hasattr(fig, "kept"):
        fig.kept = {}
    return fig.kept.setdefault(name, value)


class Screen:
    """Where the points of a plot are on the screen, and back. It keeps the present view."""
    def __init__(self, ax):
        self.data, self.back = ax.transData.frozen(), ax.transData.inverted().frozen()
        self.view = np.array(ax.get_proj()) if ax.name == "3d" else None
        if self.view is not None:
            self.size = np.ptp([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()], axis=1)
        self.unit = ax.figure.dpi / 72              # pixels in one point of text size

    def place(self, p):
        """The pixels of a point."""
        if self.view is None:
            return self.data.transform(p)
        q = self.view @ [*p, 1]
        return self.data.transform(q[:2] / q[3])

    def point(self, mouse, at, axis=None):
        """
        The point under the mouse. A screen has only two directions, so in space it is the
        point as far away as the point at. With axis, only that number of at changes.
        """
        spot_ = self.back.transform(mouse)
        if self.view is None:
            new = np.array(at, dtype=float)
            keep = slice(None) if axis is None else axis
            new[keep] = spot_[keep]
            return new
        q = self.view @ [*at, 1]
        far = q[2] / q[3]

        def deep(depth):
            r = np.linalg.solve(self.view, [*spot_, depth, 1])
            return r[:3] / r[3]
        if axis is None:
            return deep(far)
        # the place on the line of this axis that is nearest to the line of sight
        eye = (deep(far + 0.01) - deep(far)) / self.size
        eye /= np.linalg.norm(eye)
        gap = (deep(far) - at) / self.size
        new = np.array(at, dtype=float)
        if 1 - eye[axis] ** 2 > 0.01:               # otherwise the axis points at the user
            new[axis] += self.size[axis] * (gap[axis] - gap @ eye * eye[axis]) \
                / (1 - eye[axis] ** 2)
        return new

    def axis_end(self, h, k):
        """The pixels where the small arrow of one axis ends."""
        if self.view is None:
            return self.place(h.point) + AXIS_ARROW * self.unit * np.eye(2)[k]
        return self.place(h.point + AXIS_PART * self.size * np.eye(3)[k])


AXIS_ARROW, AXIS_PART = 42, 0.17                    # its size: points, or a part of the axis


def draw_handles(fig, chosen, axis=None):
    """A circle on each point that can move, and the arrows x, y, z on the chosen one."""
    for mark in getattr(fig, "marks", []):
        mark.remove()
    fig.marks = marks = []
    for h in fig.handles.values():
        ax, flat = h.ax, h.ax.name != "3d"
        mine = h.name == chosen
        marks += ax.plot(*h.point[:, None], "o", ms=15, mfc="none", mec="#333",
                         mew=2.5 if mine else 1.2, zorder=20)
        if h.label:
            marks.append(ax.annotate(h.label, h.point, (-12, 10), fontsize=12,
                                     textcoords="offset points") if flat else
                         ax.text(*h.point, f"{h.label}   ", fontsize=12, ha="right"))
            marks[-1].on_paper = True               # see plot_picture()
        if not mine:
            continue
        alone = len(h.names) > 0
        text = "Drag a circle" + (" or its arrow" if h.start is not None else "") + (
            f".  {', '.join(h.names)}: only this number changes" if alone else "")
        look = dict(color="#555", fontsize=9, zorder=22,
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
        if ax.get_position().width < 0.45:          # two plots: this one is too narrow
            marks.append(fig.text(0.99, 0.01, text, ha="right", **look))
        elif flat:
            marks.append(ax.text(0.01, 0.01, text, transform=ax.transAxes, **look))
        else:                                       # systems have their legend on the left
            left = bool(ax.get_title())
            marks.append(ax.text2D(0.01 if left else 0.99, 0.99, text, va="top", **look,
                                   ha="left" if left else "right", transform=ax.transAxes))
        lims = np.array([ax.get_xlim(), ax.get_ylim()] + ([] if flat else [ax.get_zlim()]))
        begin = np.zeros(len(h.point)) if h.start is None else h.start
        if len(h.names) == len(h.point) and ((begin >= lims[:, 0]) & (begin <= lims[:, 1])).all():
            # the way from the start to the point: first along x, then y, then z
            way = [np.where(np.arange(len(begin)) < k, h.point, begin)
                   for k in range(len(begin) + 1)]
            marks += ax.plot(*np.array(way).T, color="#777", lw=1.2, ls=":")
        for k, name in enumerate(h.names):
            color = RED if k == axis else "#333"
            if flat:
                marks.append(ax.annotate(
                    name, h.point, AXIS_ARROW * np.eye(2)[k], textcoords="offset points",
                    color=color, fontsize=11, fontweight="bold", ha="center", va="center",
                    annotation_clip=False, zorder=21,
                    arrowprops=dict(arrowstyle="<|-", color=color, lw=1.8, shrinkA=0,
                                    shrinkB=8)))
                marks[-1].set_in_layout(False)
            else:
                way = AXIS_PART * np.ptp(lims[k]) * np.eye(3)[k]
                marks.append(ax.quiver(*h.point, *way, color=color, lw=1.8,
                                       arrow_length_ratio=0.3))
                marks.append(ax.text(*(h.point + 1.2 * way), name, color=color, fontsize=11,
                                     fontweight="bold", ha="center", va="center"))


# ---------------------------------------------------------------------------
# Section 3: One equation with one unknown
# ---------------------------------------------------------------------------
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


def long_number(v):
    """10 significant digits without e, because 1e-05x cannot be read again."""
    return np.format_float_positional(v, precision=10, unique=False, fractional=False, trim="-")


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


def scan_real(f, low, high):
    """Finds the real roots between low and high: sign changes and touching points."""
    from scipy.optimize import brentq, minimize_scalar
    grid = np.linspace(low, high, 6001)
    vals = f(grid)
    one = lambda a: float(f(a))
    zero = vals == 0
    # neighbouring exact zeros are an interval or underflow, not single roots
    alone = zero & ~np.roll(zero, 1) & ~np.roll(zero, -1)
    found = list(grid[alone])
    for k in range(len(grid) - 1):
        a, b = vals[k], vals[k + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            try:
                r = brentq(one, grid[k], grid[k + 1], xtol=1e-14)
            except Exception:
                continue
            # At an asymptote the sign also changes, but the function is not near zero
            if abs(one(r)) <= 1e-6 * max(1, min(abs(a), abs(b))):
                found.append(r)
    size = np.abs(vals)
    for k in range(1, len(grid) - 1):
        if size[k] < size[k - 1] and size[k] <= size[k + 1] and size[k] < 1e-2:
            m = minimize_scalar(lambda a: abs(one(a)), method="bounded",
                                bounds=(grid[k - 1], grid[k + 1]),
                                options={"xatol": 1e-12})
            if m.fun < 1e-10:
                found.append(m.x)
    out = []
    for r in sorted(found):
        if not out or abs(r - out[-1]) > 1e-5:
            out.append(float(r))
    return out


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
            ax.plot(xs, ys, color=BLUE, lw=2)
            for r in real:
                if low <= r <= high:
                    ax.plot(r, 0, "o", color=RED, ms=8, zorder=5)
                    if len(real) <= 8:
                        ax.annotate(f"{r:.4g}", (r, 0), xytext=(6, 9),
                                    textcoords="offset points", color=RED)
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
                            arrowprops=dict(arrowstyle="-", color=BLUE, alpha=0.5))
                ax.plot(c.real, c.imag, "o", color=RED, ms=8)
                if len(values) <= 8:
                    ax.annotate(f"{c.real:.3g}{c.imag:+.3g}i", (c.real, c.imag),
                                xytext=(6, 8), textcoords="offset points",
                                color=RED, fontsize=9)
            if lead is not None:                    # the real ones move on the curve
                movable(ax, [root_handle(k, False) for k, c in enumerate(values)
                             if coeff_complex or not is_real(c)])
            size = 1.5 * max([abs(c) for c in values] + [0.5])
            ax.set_xlim(-size, size)
            ax.set_ylim(-size, size)
            ax.set_aspect("equal")
            ax.set_title("Roots in the complex plane", fontsize=10)
    return lines, plot


# ---------------------------------------------------------------------------
# Section 4: Several unknowns and systems of equations
# ---------------------------------------------------------------------------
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
                ax.plot(p[0], 0, "o", color=RED, ms=8)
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
                ax.plot(*p, "o", color=RED, ms=8, zorder=5)
                ax.annotate(f"({p[0]:.4g}, {p[1]:.4g})", p, xytext=(7, 8),
                            textcoords="offset points", color=RED)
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
                ax.scatter(*p, color=RED, s=70, depthshade=False, zorder=10)
                ax.text(*p, "\n(" + ", ".join(f"{q:.3g}" for q in p) + ")", color=RED,
                        zorder=11, ha="center", va="top")
            ax.set_xlabel(names[0])
            ax.set_ylabel(names[1])
            ax.set_zlabel(names[2])
            ax.legend(handles=handles, fontsize=8, loc="upper left")
    return lines, plot


# ---------------------------------------------------------------------------
# Section 5: Differential equations
# ---------------------------------------------------------------------------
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
                  "Solved numerically with the Runge-Kutta method: the solution is the plotted curve."]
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
            lines.append("The solution grows without limit at the edge, so the calculation stopped there.")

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
                ax.plot(float(p), float(v), "o", color=RED, ms=8, zorder=5)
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


# ---------------------------------------------------------------------------
# Section 6: Choosing the solving method
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Section 7: Geometric formulas
# ---------------------------------------------------------------------------
# Each shape has:
#   items : its quantities: (symbol, name, dimension).
#           Dimension: 1 length, 2 area, 3 volume, 0 angle
#   laws  : its formulas, solved in any direction: sizes to volume, or back
#   size  : default sizes for the drawing, used when the real ones are unknown
#   limits: expressions that must be >= 0 for the shape to be possible
SHAPES = {
    "Square": dict(
        size=dict(a=4),
        items=[("a", "Side", 1), ("d", "Diagonal", 1), ("P", "Perimeter", 1),
               ("A", "Area", 2)],
        laws=["P = 4*a", "A = a^2", "d^2 = 2*a^2"]),
    "Rectangle": dict(
        size=dict(a=6, b=4),
        items=[("a", "Length", 1), ("b", "Width", 1), ("d", "Diagonal", 1),
               ("P", "Perimeter", 1), ("A", "Area", 2)],
        laws=["P = 2*(a + b)", "A = a*b", "d^2 = a^2 + b^2"]),
    "Triangle": dict(
        size=dict(a=6, b=5, c=4),
        items=[("a", "Base", 1), ("b", "Side 2", 1), ("c", "Side 3", 1),
               ("h", "Height on a", 1), ("P", "Perimeter", 1), ("A", "Area", 2)],
        laws=["P = a + b + c", "A = a*h/2",
              "16*A^2 = (a+b+c)*(a+b-c)*(a-b+c)*(b+c-a)"]),
    "Circle": dict(
        size=dict(r=3),
        items=[("r", "Radius", 1), ("d", "Diameter", 1), ("P", "Circumference", 1),
               ("A", "Area", 2)],
        laws=["d = 2*r", "P = 2*pi*r", "A = pi*r^2"]),
    "Parallelogram": dict(
        size=dict(a=6, b=4, h=3.4),
        items=[("a", "Base", 1), ("b", "Slanted side", 1), ("h", "Height", 1),
               ("P", "Perimeter", 1), ("A", "Area", 2)],
        laws=["P = 2*(a + b)", "A = a*h"], limits=["b - h"]),
    "Rhombus": dict(
        size=dict(p=8, q=6),
        items=[("a", "Side", 1), ("p", "Diagonal 1", 1), ("q", "Diagonal 2", 1),
               ("P", "Perimeter", 1), ("A", "Area", 2)],
        laws=["P = 4*a", "A = p*q/2", "4*a^2 = p^2 + q^2"]),
    "Trapezoid": dict(
        size=dict(a=9, b=4, c=5, d=4.4721359549995),
        items=[("a", "Base 1", 1), ("b", "Base 2", 1), ("c", "Leg 1", 1),
               ("d", "Leg 2", 1), ("h", "Height", 1), ("P", "Perimeter", 1),
               ("A", "Area", 2)],
        laws=["P = a + b + c + d", "A = (a + b)*h/2",
              "4*(a-b)^2*h^2 = 4*(a-b)^2*c^2 - ((a-b)^2 + c^2 - d^2)^2"],
        limits=["c - h", "d - h"]),
    "Circular sector": dict(
        size=dict(r=4, θ=70),
        items=[("r", "Radius", 1), ("θ", "Angle (degrees)", 0),
               ("s", "Arc length", 1), ("P", "Perimeter", 1), ("A", "Area", 2)],
        laws=["s = pi*r*θ/180", "P = 2*r + s", "A = pi*r^2*θ/360"],
        limits=["360 - θ"]),
    "Cube": dict(
        size=dict(a=4),
        items=[("a", "Side", 1), ("d", "Space diagonal", 1), ("P", "Total edges", 1),
               ("L", "Lateral area", 2), ("S", "Total area", 2),
               ("V", "Volume", 3)],
        laws=["P = 12*a", "L = 4*a^2", "S = 6*a^2", "V = a^3", "d^2 = 3*a^2"]),
    "Cuboid": dict(
        size=dict(a=6, b=4, c=3),
        items=[("a", "Length", 1), ("b", "Width", 1), ("c", "Height", 1),
               ("d", "Diagonal", 1), ("P", "Total edges", 1),
               ("L", "Lateral area", 2), ("S", "Total area", 2),
               ("V", "Volume", 3)],
        laws=["P = 4*(a + b + c)", "L = 2*c*(a + b)", "S = 2*(a*b + b*c + a*c)",
              "V = a*b*c", "d^2 = a^2 + b^2 + c^2"]),
    "Cylinder": dict(
        size=dict(r=3, h=6),
        items=[("r", "Radius", 1), ("h", "Height", 1), ("P", "Base perimeter", 1),
               ("L", "Lateral area", 2), ("S", "Total area", 2),
               ("V", "Volume", 3)],
        laws=["P = 2*pi*r", "L = 2*pi*r*h", "S = 2*pi*r*(r + h)", "V = pi*r^2*h"]),
    "Cone": dict(
        size=dict(r=3, h=5),
        items=[("r", "Radius", 1), ("h", "Height", 1), ("s", "Slant height", 1),
               ("P", "Base perimeter", 1), ("L", "Lateral area", 2),
               ("S", "Total area", 2), ("V", "Volume", 3)],
        laws=["s^2 = r^2 + h^2", "P = 2*pi*r", "L = pi*r*s", "S = pi*r*(r + s)",
              "V = pi*r^2*h/3"]),
    "Sphere": dict(
        size=dict(r=3),
        items=[("r", "Radius", 1), ("d", "Diameter", 1),
               ("P", "Great circle", 1), ("S", "Surface area", 2),
               ("V", "Volume", 3)],
        laws=["d = 2*r", "P = 2*pi*r", "S = 4*pi*r^2", "V = 4*pi*r^3/3"]),
    "Hemisphere": dict(
        size=dict(r=3),
        items=[("r", "Radius", 1), ("d", "Diameter", 1), ("P", "Base perimeter", 1),
               ("L", "Curved area", 2), ("S", "Total area", 2),
               ("V", "Volume", 3)],
        laws=["d = 2*r", "P = 2*pi*r", "L = 2*pi*r^2", "S = 3*pi*r^2",
              "V = 2*pi*r^3/3"]),
    "Square pyramid": dict(
        size=dict(a=5, h=6),
        items=[("a", "Base side", 1), ("h", "Height", 1),
               ("s", "Slant height", 1), ("P", "Base perimeter", 1),
               ("L", "Lateral area", 2), ("S", "Total area", 2),
               ("V", "Volume", 3)],
        laws=["s^2 = h^2 + a^2/4", "P = 4*a", "L = 2*a*s", "S = a^2 + 2*a*s",
              "V = a^2*h/3"]),
    "Conical frustum": dict(
        size=dict(R=4, r=2, h=5),
        items=[("R", "Large radius", 1), ("r", "Small radius", 1),
               ("h", "Height", 1), ("s", "Slant height", 1),
               ("P", "Both perimeters", 1), ("L", "Lateral area", 2),
               ("S", "Total area", 2), ("V", "Volume", 3)],
        laws=["s^2 = h^2 + (R - r)^2", "P = 2*pi*(R + r)", "L = pi*(R + r)*s",
              "S = pi*(R^2 + r^2) + pi*(R + r)*s", "V = pi*h*(R^2 + R*r + r^2)/3"],
        limits=["R - r"]),
}
GEO = {c: sp.Symbol(c, positive=True) for c in "abcdhpqrsPALSVRθ"}


def geo_text(s):
    """Nicer text:  pi becomes π  and  ^2 becomes ²."""
    s = s if isinstance(s, str) else show(s)
    s = re.sub(r"\bpi\b", "π", s).replace("sqrt", "√")
    return s.replace("^2", "²").replace("^3", "³").replace("^4", "⁴").replace("*", "·")


def geo_value(e):
    """The exact form, then the decimal value:  45·π  ≈  141.37167"""
    text, value = show(e), number(sp.N(e, 20), 0)
    if text == value or e.has(sp.Float) or sp.count_ops(e) > 12 or len(text) > 30:
        return value
    return f"{geo_text(text)}  ≈  {value}"


def solve_law(law, v):
    """The positive values of one unknown in one formula."""
    expr = sp.expand(law.lhs - law.rhs)
    poly = sp.Poly(expr, v)
    if poly.degree() == 0:
        return []
    if poly.degree() <= 2 or len(poly.terms()) == 1 or \
            (len(poly.terms()) == 2 and poly.nth(0) != 0):
        found = sp.solve(expr, v)
    else:
        found = [sp.Float(r.real, 17) for r, _ in poly_roots(poly) if is_real(r)]
    out = []
    for r in found:
        c = complex(sp.N(r, 20))
        if is_real(c) and c.real > 1e-12 and \
                all(abs(c.real - float(q)) > 1e-7 * c.real for q in out):
            out.append(r if sp.count_ops(r) <= 25 else sp.Float(c.real, 17))
    return out


def solve_laws(laws, unknown, dims, scale):
    """Several formulas, several unknowns: numerical search for positive values."""
    from scipy.optimize import fsolve
    fs = [sp.lambdify(unknown, sp.N((q.lhs - q.rhs)
                                    / (sp.Abs(q.lhs) + sp.Abs(q.rhs)), 17), "numpy")
          for q in laws]
    # Solve for the logarithm of each quantity, so it always stays positive
    fun = lambda u: [float(f(*np.exp(np.clip(u, -60, 60)))) for f in fs]
    mid = np.array([np.log(scale) * dims[v] if dims[v] else np.log(60)
                    for v in unknown])
    rng, out = np.random.default_rng(0), []
    for _ in range(80):
        with np.errstate(all="ignore"):
            u = fsolve(fun, mid + rng.uniform(-2.5, 2.5, len(unknown)), xtol=1e-13)
            if not np.isfinite(u).all() or np.abs(u - mid).max() > 25 or \
                    max(abs(q) for q in fun(u)) > 1e-11:
                continue
        vals = np.exp(u)
        # 3.0000000001 becomes 3 if 3 satisfies the formulas exactly
        near = [sp.Rational(str(round(float(q), 4))) for q in vals]
        sub = dict(zip(unknown, near))
        if all(q > 0 for q in near) and np.allclose([float(q) for q in near], vals,
                                                    rtol=1e-4) and \
                all(sp.simplify((q.lhs - q.rhs).subs(sub)) == 0 for q in laws):
            row = near
        else:
            row = [sp.Float(q, 17) for q in vals]
        if all(max(abs(float(p) / float(q) - 1) for p, q in zip(row, old)) > 1e-5
               for old in out):
            out.append(row)
    return out


def complete(laws, dims, known, steps):
    """
    Fills in every quantity it can. It first takes a formula with one unknown; if
    there is none, two formulas with two unknowns, up to four.
    Returns a list of (values, steps).
    """
    from itertools import combinations
    left = []
    for text, law in laws:
        now = sp.Eq(law.lhs.subs(known), law.rhs.subs(known), evaluate=False)
        if (now.lhs - now.rhs).free_symbols:
            left.append((text, now))
            continue
        a, b = float(now.lhs), float(now.rhs)
        big = max(float(sum(abs(sp.N(q)) for q in sp.Add.make_args(side)))
                  for side in (now.lhs, now.rhs))
        if abs(a - b) > 1e-6 * big:
            return []                               # contradictory values
    scale = np.exp(np.mean([np.log(float(q)) / dims[v] for v, q in known.items()
                            if dims[v]] or [1.0]))
    for k in (1, 2, 3, 4):
        for group in combinations(left, k):
            unknown = sorted(set().union(*((q.lhs - q.rhs).free_symbols
                                           for _, q in group)), key=str)
            if len(unknown) != k:
                continue
            if k == 1:
                rows = [[r] for r in solve_law(group[0][1], unknown[0])]
            else:
                rows = solve_laws([q for _, q in group], unknown, dims, scale)
                if len(rows) > 8:       # dependent formulas: endless solutions
                    continue
            out = []
            for row in rows:
                more = dict(zip(unknown, row))
                used = [text for text, _ in group]
                out += complete(laws, dims, {**known, **more},
                                {**steps, **{v: used for v in more}})
            return out
    return [(known, steps)]


def geometry_laws(shape):
    lines = ["Formulas:"] + [geo_text(q) for q in shape["laws"]] + ["", "Symbols:"]
    return lines + [f"{s} : {name}" for s, name, _ in shape["items"]]


def solve_geometry(name, texts):
    """
    name  : a shape name from SHAPES
    texts : known values, such as {"r": "3", "V": "45pi"}; the rest is computed
    Returns (result lines, plot function)
    """
    shape = SHAPES[name]
    label = {s: text for s, text, _ in shape["items"]}
    dims = {GEO[s]: d for s, _, d in shape["items"]}
    flat = not any(d == 3 for d in dims.values())
    head = [f"Shape: {name}"] + (["Flat shape: it has a perimeter and an area, but no volume."]
                                 if flat else []) + [""]
    known = {}
    for s, text in texts.items():
        text = normalize(text).strip()
        if not text:
            continue
        value = parse_side(text)
        if value.free_symbols or not is_real(sp.N(value)) or \
                complex(sp.N(value)).real <= 0:
            raise UserError(f"The value of '{label[s]}' must be a positive number.")
        known[GEO[s]] = value
    if not known:
        return (head + geometry_laws(shape)
                + ["", "Enter the values you know, then press Solve and Plot."],
                lambda fig: draw_shapes(fig, name, [{}]))

    laws = [(q, sp.Eq(*(sp.sympify(side, locals=GEO) for side in q.split("=")),
                      evaluate=False)) for q in shape["laws"]]
    found, seen = [], set()
    for values, steps in complete(laws, dims, known, {}):
        limits = [sp.sympify(q, locals=GEO).subs(values)
                  for q in shape.get("limits", [])]
        if any(not q.free_symbols and float(q) < -1e-7 for q in limits):
            continue
        # Swapping length and width gives the same shape, so show it once
        key = tuple(sorted(f"{float(q):.5g}" for q in values.values()))
        if key not in seen:
            seen.add(key)
            found.append((values, steps))
    if not found:
        raise UserError("No such shape exists: the values are contradictory\n"
                        "or geometrically impossible.")

    lines = head + ["Given:"] + [
        f"{s} = {geo_value(known[GEO[s]])}" for s in label if GEO[s] in known]
    if len(found) > 1:
        lines += ["", f"Different shapes with these values: {len(found)}"]
    for k, (values, steps) in enumerate(found, 1):
        if len(found) > 1:
            lines += ["", f"Solution {k}:"]
        last = None
        for s, text in label.items():
            v = GEO[s]
            if v in values and v not in known:
                lines += ["", f"{text}:"]
                if steps[v] is not last or len(steps[v]) == 1:
                    lines += ["   " + geo_text(q) for q in steps[v]]
                last = steps[v]
                lines.append(f"{s} = {geo_value(values[v])}")
    missing = [text for s, text in label.items() if GEO[s] not in found[0][0]]
    if missing:
        lines += ["", "Not enough values to compute: " + ", ".join(missing),
                  "Add another value that you know."]
    values = [{str(v): float(q) for v, q in f[0].items()} for f in found[:3]]
    return lines, lambda fig: draw_shapes(fig, name, values)


def draw_shapes(fig, name, solutions):
    """Draws the shape (or shapes) with real proportions and labelled sizes."""
    shape = SHAPES[name]
    solid = any(d == 3 for _, _, d in shape["items"])
    for k, known in enumerate(solutions, 1):
        ax = fig.add_subplot(1, len(solutions), k,
                             **({"projection": "3d"} if solid else {}))
        exact = all(s in known for s in shape["size"])
        g = known if exact else shape["size"]

        def tag(s):
            return f"{s} = {known[s]:.5g}" if s in known else s
        (draw_solid if solid else draw_flat)(ax, name, g, tag)
        title = name + (f" ({k})" if len(solutions) > 1 else "")
        ax.set_title(title + ("" if exact else " - not to scale"), fontsize=11)


def draw_flat(ax, name, g, tag):
    """Flat shapes."""
    def side(p, q, text, away, style="-"):
        """A side from p to q, with its text on the side away from the point away."""
        p, q = np.array(p, float), np.array(q, float)
        ax.plot(*zip(p, q), color=RED if style == "--" else BLUE, ls=style, lw=2)
        n = np.array([q[1] - p[1], p[0] - q[0]])
        n = n / (np.linalg.norm(n) or 1)
        if n @ (np.array(away) - (p + q) / 2) > 0:
            n = -n
        ax.annotate(text, (p + q) / 2, xytext=14 * n, textcoords="offset points",
                    color=RED if style == "--" else "black", fontsize=11,
                    ha="right" if n[0] < -0.3 else "left" if n[0] > 0.3 else "center",
                    va="center")

    def polygon(points, texts):
        ax.fill(*zip(*points), color=BLUE, alpha=0.15)
        center = np.mean(points, axis=0)
        for k, text in enumerate(texts):
            side(points[k], points[(k + 1) % len(points)], text, center)

    def height(px, top, base):
        """Dashed height from (px, top); extends the base if it falls outside."""
        end = min(max(px, 0), base)
        if end != px:
            ax.plot([end, px], [0, 0], ":", color="#777")
        side((px, 0), (px, top), tag("h"), (px - 1, top / 2), "--")

    if name in ("Square", "Rectangle"):
        a, b = g["a"], g.get("b", g["a"])
        polygon([(0, 0), (a, 0), (a, b), (0, b)],
                [tag("a"), tag("b" if name == "Rectangle" else "a"), "", ""])
        side((0, 0), (a, b), tag("d"), (a, 0), "--")
    elif name == "Triangle":
        a, b, c = g["a"], g["b"], g["c"]
        px = (a * a + c * c - b * b) / (2 * a)
        top = np.sqrt(max(c * c - px * px, 0))
        polygon([(0, 0), (a, 0), (px, top)], [tag("a"), tag("b"), tag("c")])
        height(px, top, a)
    elif name == "Parallelogram":
        a, h = g["a"], g["h"]
        px = np.sqrt(max(g["b"] ** 2 - h * h, 0))
        polygon([(0, 0), (a, 0), (a + px, h), (px, h)], [tag("a"), tag("b"), "", ""])
        height(px, h, a)
    elif name == "Rhombus":
        p, q = g["p"] / 2, g["q"] / 2
        polygon([(-p, 0), (0, -q), (p, 0), (0, q)], ["", tag("a"), "", ""])
        side((-p, 0), (p, 0), "", (0, -1), "--")
        side((0, -q), (0, q), "", (-1, 0), "--")
        ax.annotate(tag("p"), (-p / 2, 0), xytext=(0, 5), color=RED, ha="center",
                    textcoords="offset points")
        ax.annotate(tag("q"), (0, q / 3), xytext=(5, 0), color=RED,
                    textcoords="offset points")
    elif name == "Trapezoid":
        a, b, c, d = g["a"], g["b"], g["c"], g["d"]
        k = a - b
        if abs(k) < 1e-9 * a:                       # a parallelogram
            top = min(g.get("h", c), c)
            px = np.sqrt(max(c * c - top * top, 0))
        else:
            px = (k * k + c * c - d * d) / (2 * k)
            top = np.sqrt(max(c * c - px * px, 0))
        polygon([(0, 0), (a, 0), (px + b, top), (px, top)],
                [tag("a"), tag("d"), tag("b"), tag("c")])
        height(px, top, a)
    else:                                           # circle and sector
        r, angle = g["r"], np.radians(g.get("θ", 360))
        u = np.linspace(0, angle, 300)
        px, py = r * np.cos(u), r * np.sin(u)
        if name == "Circular sector":
            px, py = np.r_[0, px, 0], np.r_[0, py, 0]
            m = angle / 2
            ax.annotate(tag("s"), (r * np.cos(m), r * np.sin(m)), ha="center",
                        xytext=(28 * np.cos(m), 14 * np.sin(m)),
                        textcoords="offset points")
            ax.plot(0.2 * r * np.cos(u), 0.2 * r * np.sin(u), color=ORANGE, lw=2)
            ax.annotate(tag("θ") + "°", (0.24 * r * np.cos(m), 0.24 * r * np.sin(m)),
                        color=ORANGE, va="center",
                        ha="left" if np.cos(m) >= 0 else "right")
        ax.fill(px, py, color=BLUE, alpha=0.15)
        ax.plot(px, py, color=BLUE, lw=2)
        side((0, 0), (r, 0), tag("r"), (0, 1), "--")
        ax.plot(0, 0, "o", color=RED, ms=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.25)
    ax.grid(True, alpha=0.3)


def draw_solid(ax, name, g, tag):
    """Solid shapes."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def line(p, q, text, color=RED):
        ax.plot(*zip(p, q), color=color, lw=2.2, zorder=10)
        ax.text(*(np.array(p, float) + np.array(q, float)) / 2, text,
                color=color, fontsize=11, zorder=11, ha="center", va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5))

    def turn(radii, heights):
        """Solid of revolution: turns the curve (radius, height) around the z axis."""
        u = np.linspace(0, 2 * np.pi, 60)
        R, H = (np.array(q, float)[:, None] * np.ones(60) for q in (radii, heights))
        ax.plot_surface(R * np.cos(u), R * np.sin(u), H, color=BLUE, alpha=0.3,
                        linewidth=0, rcount=60, ccount=60)

    def ring(r, h):
        u = np.linspace(0, 2 * np.pi, 100)
        ax.plot(r * np.cos(u), r * np.sin(u), 0 * u + h, color=BLUE, lw=1.5)

    if name in ("Cube", "Cuboid"):
        a, b, c = g["a"], g.get("b", g["a"]), g.get("c", g["a"])
        low = [(0, 0, 0), (a, 0, 0), (a, b, 0), (0, b, 0)]
        up = [(p, q, c) for p, q, _ in low]
        faces = [low, up] + [[low[k], low[(k + 1) % 4], up[(k + 1) % 4], up[k]]
                             for k in range(4)]
        box = ((0, a), (0, b), (0, c))
        cube = name == "Cube"
        line(low[0], low[1], tag("a"))
        line(low[1], low[2], tag("a" if cube else "b"), GREEN)
        line(low[2], up[2], tag("a" if cube else "c"), ORANGE)
    elif name == "Square pyramid":
        m, h = g["a"] / 2, g["h"]
        low = [(-m, -m, 0), (m, -m, 0), (m, m, 0), (-m, m, 0)]
        faces = [low] + [[low[k], low[(k + 1) % 4], (0, 0, h)] for k in range(4)]
        box = ((-m, m), (-m, m), (0, h))
        line(low[0], low[1], tag("a"))
        line((0, 0, 0), (0, 0, h), tag("h"), GREEN)
        line((m, 0, 0), (0, 0, h), tag("s"), ORANGE)
    else:
        faces, r = [], g["r"]
        if name in ("Sphere", "Hemisphere"):
            u = np.linspace(-np.pi / 2 if name == "Sphere" else 0, np.pi / 2, 40)
            turn(r * np.cos(u), r * np.sin(u))
            ring(r, 0)
            line((0, 0, 0), (r, 0, 0), tag("r"))
            box = ((-r, r), (-r, r), (-r if name == "Sphere" else 0, r))
        else:
            h = g["h"]
            bottom = g.get("R", r)
            top = {"Cylinder": r, "Cone": 0}.get(name, r)
            turn([0, bottom, top, 0], [0, 0, h, h])
            ring(bottom, 0)
            ring(top, h)
            line((0, 0, 0), (bottom, 0, 0), tag("R" if "R" in g else "r"))
            line((0, 0, 0), (0, 0, h), tag("h"), GREEN)
            if name != "Cylinder":
                line((bottom, 0, 0), (top, 0, h), tag("s"), ORANGE)
            if "R" in g:
                line((0, 0, h), (-top, 0, h), tag("r"))
            box = ((-bottom, bottom), (-bottom, bottom), (0, h))
    if faces:
        ax.add_collection3d(Poly3DCollection(faces, facecolors=BLUE, alpha=0.2,
                                             edgecolors=BLUE, linewidths=1.5))
    # Same scale on all three axes, so a sphere is not distorted
    size = np.array([b - a for a, b in box])
    ax.set_xlim(*box[0]), ax.set_ylim(*box[1]), ax.set_zlim(*box[2])
    ax.set_box_aspect(np.maximum(size, 0.02 * size.max()))
    ax.set_axis_off()            # sizes are written on the shape, no axes needed


# ---------------------------------------------------------------------------
# Section 8: Trigonometry
# ---------------------------------------------------------------------------
ANGLE_A, ANGLE_B = sp.symbols("A B", real=True)
# In inverse functions x and y are numbers, not angles. n is a whole number.
NUMBER_X, NUMBER_Y = sp.symbols("x y", real=True)
TIMES_N = sp.Symbol("n", integer=True)
TRIG = {
    "x": NUMBER_X, "y": NUMBER_Y, "n": TIMES_N,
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


def trig_text(s):
    """Nicer text:  sin(A)^2 becomes sin²(A)  and  sqrt(3)/2 becomes √3/2."""
    s = s if isinstance(s, str) else show(s)
    s = re.sub(r"\b(sin|cos|tan|cot|sec|csc)\((\w+)\)\^([2-6])\b", r"\1^\3(\2)", s)
    s = re.sub(r"\babs\((\w+\([^()]*\))\)", r"|\1|", s)
    s = re.sub(r"√\((\d+)\)", r"√\1", geo_text(s))
    return re.sub(r"(\d)·(?=[√π]|i\b)", r"\1", s)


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


def angle_text(rad):
    """The angle in degrees and in radians:  30° = π/6 rad"""
    value = geo_value(rad) if sp.count_ops(rad) > 4 else trig_text(rad)
    return f"{number(sp.N(rad * 180 / sp.pi, 20))}° = {value} rad"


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
        for n, color in zip(names, (BLUE, ORANGE, GREEN)):
            with np.errstate(all="ignore"):
                f = numeric(TRIG[n](NUMBER_X), NUMBER_X)
                ax.plot(xs, f(xs) * scale, color=color, lw=2, label=f"{n}(x)")
                y0 = np.nan if here is None else float(f(here)) * scale
            if np.isfinite(y0):
                ax.plot(here, y0, "o", color=color, ms=8, zorder=5)
                ax.annotate(f"{y0:.4g}", (here, y0), xytext=(8, 6),
                            textcoords="offset points", color=color)
        if here is not None:
            ax.axvline(here, color=RED, ls=":", lw=1.2)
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
                dict(color=BLUE, lw=6, alpha=0.35), dict(color=RED, lw=1.8, ls="--"))):
            ax.plot(xs * scale, ys, label=trig_text(side.strip()), **style)
        if angles and None not in shown:
            y0 = float(sp.N(ends[0]))
            ax.plot(here * scale, y0, "o", color=RED, ms=9, zorder=5)
            ax.annotate(f"{y0:.4g}", (here * scale, y0), xytext=(8, 9),
                        textcoords="offset points", color=RED)
            curves.append(np.array([y0]))
        trig_ylim(ax, curves)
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


def trig_ylim(ax, curves):
    """Shows the whole curve, but at most from -5 to 5 unless a point is higher."""
    big = max([np.nanmax(np.abs(c)) for c in curves[:2] if np.isfinite(c).any()], default=1)
    big = max(min(big, 5), *(1.2 * np.nanmax(np.abs(c)) for c in curves[2:]), 0.5)
    ax.set_ylim(-1.35 * big, 1.35 * big)


def unit_circle(ax):
    u = np.linspace(0, 2 * np.pi, 300)
    axes_style(ax, "x = cos(A)", "y = sin(A)")
    ax.plot(np.cos(u), np.sin(u), color=BLUE, lw=2)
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
    top.plot([0, px], [0, 0], color=GREEN, lw=4, label=value("cos", px))
    top.plot([px, px], [0, py], color=RED, lw=4, label=value("sin", py))
    limit = 1.3
    if abs(px) > 1e-9:
        tan = py / px
        if abs(tan) < 4:                    # the tangent line at x = 1
            top.plot([1, 1], [0, tan], color=ORANGE, lw=4, label=value("tan", tan))
            top.plot([0, 1], [0, tan], ":", color="#777")
            limit = max(limit, abs(tan) + 0.2)
    top.plot(px, py, "o", color="#333", ms=8, zorder=5)
    top.set_xlim(-limit, limit), top.set_ylim(-limit, limit)
    top.set_title(f"Unit circle, A = {np.degrees(a):.6g}°", fontsize=11)
    top.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5))

    xs, scale = angle_axis(bottom, a, degrees), 180 / np.pi if degrees else 1
    for f, name, color in ((np.sin, "sin", RED), (np.cos, "cos", GREEN),
                           (np.tan, "tan", ORANGE)):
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
        ax.plot(px, py, "o", color=RED, ms=6)
        side = "center" if abs(px) < 0.1 else "left" if px > 0 else "right"
        ax.text(1.08 * px, 1.1 * py, f"({trig_text(sp.cos(u))}, {trig_text(sp.sin(u))})",
                ha=side, va="center", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.text(0.72 * px, 0.72 * py, f"{d}°\n{trig_text(u)}", ha="center",
                va="center", fontsize=8, color=BLUE,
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
        ax.fill(*zip(*corner.values()), facecolor=BLUE, alpha=0.15)
        ax.plot(*zip(*[*corner.values(), corner["B"]]), color=BLUE, lw=2)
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
                        textcoords="offset points", ha="center", va="center", color=RED)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.3)
        ax.grid(True, alpha=0.3)
        ax.set_title("Triangle" + (f" ({n})" if len(found) > 1 else ""), fontsize=11)


# ---------------------------------------------------------------------------
# Section 9: Calculus
# ---------------------------------------------------------------------------
# Real symbols: calculus here works with real numbers only
RX, RY = sp.symbols("x y", real=True)
RN = sp.Symbol("n", integer=True)
INFINITE = re.compile(r"^([+-]?)\s*(?:inf|infinity|oo|∞)$", re.I)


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


# ----- reading and writing ---------------------------------------------------
def calc_text(e):
    """Nicer text for a calculus result:  Abs(x) becomes |x|  and  oo becomes ∞."""
    if isinstance(e, sp.Float):
        return number(e)
    s = e if isinstance(e, str) else show(e)
    while "Abs(" in s:
        a = s.index("Abs(")
        b, depth = a + 4, 1
        while depth:                                # find the matching bracket
            depth += {"(": 1, ")": -1}.get(s[b], 0)
            b += 1
        s = s[:a] + "|" + s[a + 4:b - 1] + "|" + s[b:]
    s = re.sub(r"\be\^\((\w+)\)", r"e^\1", s)
    s = re.sub(r"\bfactorial\((\w+)\)", r"\1!", s)
    s = re.sub(r"\bfactorial(\([^()]*\))", r"\1!", s)
    # x^(-2)  ->  1/x^2
    s = re.sub(r"((?:\b(?!e\b)\w+)?\([^()]*\)|\b(?!e\b)[a-z])\^\(-(\d+)(/\d+)?\)",
               lambda m: f"1/{m[1]}^" + (f"({m[2]}{m[3]})" if m[3] else m[2]), s)
    s = re.sub(r"\boo\b", "∞", s)
    s = re.sub(r"\^(?=[234]\d)", "^\u2060", s)      # keeps x^20 as it is
    s = trig_text(s).replace("\u2060", "")
    return re.sub(r"√\((\w)\)", r"√\1", s)


def calc_value(e):
    """Exact value, then decimal value."""
    if e.is_infinite:
        return calc_text(e)
    value, text = number(sp.N(e, 20)), calc_text(e)
    return value if text == value or len(text) > 40 or e.has(sp.Float, sp.hyper) \
        else f"{text}  ≈  {value}"


def read_function(text, label="f(x)", allowed=(RX,), extra=None):
    text = re.sub(r"^[^=]*=", "", normalize(text)).strip()      # "y = x^2" -> "x^2"
    if not text:
        raise UserError(f"Enter {label}.")
    e = parse_side(text, extra).subs({x: RX, y: RY})
    if e.free_symbols - set(allowed):
        names = " and ".join(str(v) for v in allowed)
        raise UserError(f"{label} may only contain the variable {names}.")
    if e.has(sp.I):
        raise UserError("Calculus here works with real numbers only.")
    return e


def read_point(text, label, default=None, infinite=False):
    """A real number, or infinity (typed inf) where that is allowed."""
    text = normalize(text or "").strip()
    if not text:
        if default is None:
            raise UserError(f"Enter a value for: {label}.")
        return sp.sympify(default)
    match = INFINITE.match(text)
    if match:
        if not infinite:
            raise UserError(f"{label} must be a finite number.")
        return -sp.oo if match.group(1) == "-" else sp.oo
    value = parse_side(text)
    if value.free_symbols or not is_real(sp.N(value)):
        raise UserError(f"{label} must be a number.")
    return value


def read_count(text, label, default, low, high):
    value = read_point(text, label, default)
    if not value.is_integer or not low <= value <= high:
        raise UserError(f"{label} must be a whole number from {low} to {high}.")
    return int(value)


def read_interval(texts, infinite=False):
    a = read_point(texts.get("a"), "From", infinite=infinite)
    b = read_point(texts.get("b"), "To", infinite=infinite)
    if float(a) >= float(b):
        raise UserError("'From' must be smaller than 'To'.")
    return a, b


# ----- numerical helpers -----------------------------------------------------
def derive(e, v=RX):
    """The derivative, where it exists (at a corner, as in |x|, it does not)."""
    return sp.diff(e, v).replace(sp.DiracDelta, lambda *_: sp.Integer(0))


def real_f(e, *variables):
    """A fast numpy function of x (or of x and y)."""
    for f, change in ((sp.sec, lambda u: 1 / sp.cos(u)), (sp.csc, lambda u: 1 / sp.sin(u)),
                      (sp.cot, lambda u: sp.cos(u) / sp.sin(u)),
                      (sp.sech, lambda u: 1 / sp.cosh(u)),
                      (sp.csch, lambda u: 1 / sp.sinh(u)),
                      (sp.coth, lambda u: sp.cosh(u) / sp.sinh(u)),
                      (sp.asec, lambda u: sp.acos(1 / u)),
                      (sp.acsc, lambda u: sp.asin(1 / u)),
                      (sp.acot, lambda u: sp.pi / 2 - sp.atan(u))):
        e = e.replace(f, change)
    return numeric(e, *(variables or (RX,)))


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


def curve(ax, e, xs, **style):
    ys = break_jumps(real_f(e)(xs))
    ax.plot(xs, ys, **{"lw": 2, **style})
    return ys


def finish(fig, ax, arrays, near=None):
    if any(np.isfinite(a).any() for a in arrays):
        nice_ylim(ax, arrays, near=near)
    fig.legend(fontsize=9, loc="outside lower center", ncols=2)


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
        drawn = [curve(ax, f, xs, color=BLUE, label="f(x)"),
                 curve(ax, raw[n], xs, color=ORANGE, label=mark(n))]
        if tangent is not None:
            curve(ax, tangent, xs, color=GREEN, ls="--", lw=1.5, label="Tangent line")
            ax.plot(mid, float(sp.N(f.subs(RX, at))), "o", color=RED, ms=8, zorder=5)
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
        drawn = [curve(ax, f, xs, color=BLUE, label="f(x)")]
        if a is not None:
            part = (xs >= min(float(a), float(b))) & (xs <= max(float(a), float(b)))
            ax.fill_between(xs, 0, drawn[0], where=part, color=BLUE, alpha=0.25,
                            label="Area (below the axis counts as negative)")
        elif F is not None:
            try:
                drawn.append(curve(ax, F, xs, color=ORANGE, ls="--",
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
        ys = curve(ax, f, xs, color=BLUE, label="f(x)")
        if answer is not None and answer.is_finite:
            v = float(sp.N(answer))
            ax.axhline(v, color=ORANGE, ls="--", lw=1.3, label=f"Limit = {v:.5g}")
            if not a.is_infinite:
                ax.plot(float(a), v, "o", color=RED, ms=9, mfc="white", mew=2, zorder=5)
        if not a.is_infinite:
            ax.axvline(float(a), color=RED, ls=":", lw=1.2, label=f"x = {float(a):.5g}")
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
        ys = curve(ax, f, xs, color=BLUE, lw=3, label="f(x)")
        used = [k for k, c in enumerate(coeffs) if k and c != 0]
        for k, color in zip(used[:1] + used[1:-1][-1:] + used[1:][-1:],
                            (ORANGE, GREEN, RED)):
            curve(ax, poly(k), xs, color=color, ls="--", lw=1.5, label=f"Degree {k}")
        ax.plot(float(a), float(sp.N(coeffs[0])), "o", color=RED, ms=8, zorder=5)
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
        marks.append((r, float(F(r)), RED))
    say("Critical points:", items, "none")
    items = []
    for r in roots(F2):
        s = side_signs(F2, r)
        if s[0] * s[1] < 0 and low < r < high and np.isfinite(F(r)):
            e = exact_point(r, done[6])
            items += [f"x = {calc_value(e)}", f"   f = {calc_value(f.subs(RX, e))}"]
            marks.append((r, float(F(r)), GREEN))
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
        ys = curve(ax, f, xs, color=BLUE, label="f(x)")
        for color, name in ((RED, "Critical points"), (GREEN, "Inflection points")):
            some = [(p, q) for p, q, c in marks if c == color and xs[0] <= p <= xs[-1]]
            if some:
                ax.plot(*zip(*some), "o", color=color, ms=8, zorder=5, label=name)
        for k, p in enumerate(poles):
            ax.axvline(p, color=ORANGE, ls="--", lw=1.2, label="" if k else "Asymptote")
        for v in flat:
            ax.axhline(float(sp.N(v)), color=ORANGE, ls="--", lw=1.2,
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
        one = curve(ax, f, xs, color=BLUE, label="f(x)")
        two = curve(ax, g, xs, color=ORANGE, label="g(x)")
        ax.fill_between(xs, one, two, where=(xs >= low) & (xs <= high), color=GREEN,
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
        curve(ax, f, np.linspace(low, high, 2000), color=RED, lw=3.5, label="Arc")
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
        ax.plot_surface(X, r * np.cos(U), r * np.sin(U), color=BLUE, alpha=0.45,
                        linewidth=0, rcount=60, ccount=120)
        ax.plot(xs, 0 * xs, r, color=RED, lw=3, label="f(x)")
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
            ax.plot_surface(X, Y, real_f(point[3], RX, RY)(X, Y), color=ORANGE, alpha=0.6,
                            zorder=5)
            ax.scatter(*point[:3], color=RED, s=60, depthshade=False, zorder=10)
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
        ax.plot_surface(X, Y, 0 * Y, color=ORANGE, alpha=0.35)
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
        ax.bar(ns, terms[:count], color=ORANGE, alpha=0.6, label="Terms a(n)")
        ax.plot(ns, sums[:count], "o-", color=BLUE, ms=4, label="Partial sums")
        if total is not None:
            ax.axhline(float(sp.N(total)), color=RED, ls="--", lw=1.3, label="Sum")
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

# Every formula: its text, the calculator for the worked example, the example,
# and sometimes a note.
# a, k, n and C are constants; u and v are functions of x.
CALCULUS = {
    "Formulas: limits": [
        ("lim (u + v) = lim u + lim v", "Limit", dict(f="x^2 + cos(x)", a="0")),
        ("lim (u·v) = lim u · lim v", "Limit", dict(f="x*e^x", a="1")),
        ("lim u/v = lim u / lim v   (lim v ≠ 0)", "Limit", dict(f="(x+1)/(x+2)", a="2")),
        ("L'Hopital (0/0, ∞/∞):  lim u/v = lim u'/v'", "Limit",
         dict(f="(e^x - 1)/x", a="0")),
        ("lim sin(x)/x = 1,  x → 0", "Limit", dict(f="sin(x)/x", a="0")),
        ("lim (1 - cos(x))/x = 0,  x → 0", "Limit", dict(f="(1 - cos(x))/x", a="0")),
        ("lim (1 + 1/x)^x = e,  x → ∞", "Limit", dict(f="(1 + 1/x)^x", a="inf")),
        ("lim (a^x - 1)/x = ln(a),  x → 0", "Limit", dict(f="(2^x - 1)/x", a="0")),
        ("lim ln(1 + x)/x = 1,  x → 0", "Limit", dict(f="ln(1 + x)/x", a="0")),
        ("lim 1/x^n = 0,  x → ∞,  n > 0", "Limit", dict(f="1/x^2", a="inf")),
        ("lim x^n/e^x = 0,  x → ∞", "Limit", dict(f="x^3/e^x", a="inf")),
        ("Limit exists only if left limit = right limit", "Limit", dict(f="|x|/x", a="0"))],
    "Formulas: differentiation rules": [
        ("f'(x) = lim (f(x+h) - f(x))/h,  h → 0", "Limit", dict(f="((3+x)^2 - 9)/x", a="0")),
        ("(k)' = 0", "Derivative", dict(f="7")),
        ("(k·u)' = k·u'", "Derivative", dict(f="5sin(x)")),
        ("(u + v)' = u' + v'", "Derivative", dict(f="x^2 + sin(x)")),
        ("(u - v)' = u' - v'", "Derivative", dict(f="x^3 - e^x")),
        ("(u·v)' = u'·v + u·v'", "Derivative", dict(f="x^2*sin(x)")),
        ("(u/v)' = (u'·v - u·v')/v²", "Derivative", dict(f="x/(x^2 + 1)")),
        ("Chain rule:  (f(g(x)))' = f'(g(x))·g'(x)", "Derivative", dict(f="sin(x^2)")),
        ("(u^n)' = n·u^(n-1)·u'", "Derivative", dict(f="(x^2 + 1)^3")),
        ("(u^v)' = u^v·(v'·ln(u) + v·u'/u)", "Derivative", dict(f="x^x"))],
    "Formulas: derivatives of powers, e and ln": [
        ("d/dx x^n = n·x^(n-1)", "Derivative", dict(f="x^5")),
        ("d/dx 1/x = -1/x^2", "Derivative", dict(f="1/x")),
        ("d/dx sqrt(x) = 1/(2·sqrt(x))", "Derivative", dict(f="sqrt(x)")),
        ("d/dx abs(x) = x/abs(x)", "Derivative", dict(f="|x|")),
        ("d/dx e^x = e^x", "Derivative", dict(f="e^x")),
        ("d/dx a^x = a^x·ln(a)", "Derivative", dict(f="2^x")),
        ("d/dx ln(x) = 1/x", "Derivative", dict(f="ln(x)")),
        ("d/dx ln(x)/ln(a) = 1/(x·ln(a))", "Derivative", dict(f="log(x)"))],
    "Formulas: derivatives of trig functions": [
        ("d/dx sin(x) = cos(x)", "Derivative", dict(f="sin(x)")),
        ("d/dx cos(x) = -sin(x)", "Derivative", dict(f="cos(x)")),
        ("d/dx tan(x) = sec(x)^2", "Derivative", dict(f="tan(x)")),
        ("d/dx cot(x) = -csc(x)^2", "Derivative", dict(f="cot(x)")),
        ("d/dx sec(x) = sec(x)·tan(x)", "Derivative", dict(f="sec(x)")),
        ("d/dx csc(x) = -csc(x)·cot(x)", "Derivative", dict(f="csc(x)"))],
    "Formulas: derivatives of inverse trig": [
        ("d/dx asin(x) = 1/sqrt(1 - x^2)", "Derivative", dict(f="asin(x)")),
        ("d/dx acos(x) = -1/sqrt(1 - x^2)", "Derivative", dict(f="acos(x)")),
        ("d/dx atan(x) = 1/(1 + x^2)", "Derivative", dict(f="atan(x)")),
        ("d/dx acot(x) = -1/(1 + x^2)", "Derivative", dict(f="acot(x)")),
        ("d/dx asec(x) = 1/(abs(x)·sqrt(x^2 - 1))", "Derivative", dict(f="asec(x)")),
        ("d/dx acsc(x) = -1/(abs(x)·sqrt(x^2 - 1))", "Derivative", dict(f="acsc(x)"))],
    "Formulas: derivatives of hyperbolic functions": [
        ("d/dx sinh(x) = cosh(x)", "Derivative", dict(f="sinh(x)")),
        ("d/dx cosh(x) = sinh(x)", "Derivative", dict(f="cosh(x)")),
        ("d/dx tanh(x) = sech(x)^2", "Derivative", dict(f="tanh(x)")),
        ("d/dx coth(x) = -csch(x)^2", "Derivative", dict(f="coth(x)")),
        ("d/dx sech(x) = -sech(x)·tanh(x)", "Derivative", dict(f="sech(x)")),
        ("d/dx csch(x) = -csch(x)·coth(x)", "Derivative", dict(f="csch(x)"))],
    "Formulas: applications of derivatives": [
        ("Tangent line:  y = f(a) + f'(a)·(x - a)", "Derivative", dict(f="x^2", a="1")),
        ("Normal line:  y = f(a) - (x - a)/f'(a)", "Derivative", dict(f="sqrt(x)", a="4")),
        ("Critical point:  f'(x) = 0 or f'(x) does not exist",
         "Function study (max, min, inflection)", dict(f="x^4 - 2x^2")),
        ("Minimum if f'(c) = 0 and f''(c) > 0",
         "Function study (max, min, inflection)", dict(f="x^2 - 4x + 1")),
        ("Maximum if f'(c) = 0 and f''(c) < 0",
         "Function study (max, min, inflection)", dict(f="4x - x^2")),
        ("Inflection point:  f'' changes its sign",
         "Function study (max, min, inflection)", dict(f="x^3 - 6x^2 + 9x")),
        ("Increasing if f' > 0, decreasing if f' < 0",
         "Function study (max, min, inflection)", dict(f="x*e^(-x)")),
        ("Largest and smallest value: compare critical points and ends",
         "Function study (max, min, inflection)", dict(f="x^3 - 3x", a="0", b="3")),
        ("Mean value theorem:  f'(c) = (f(b) - f(a))/(b - a)", "Derivative",
         dict(f="x^2", a="1"),
         "For x² from 0 to 2:  (f(2) - f(0))/(2 - 0) = 2 = f'(1),  so c = 1."),
        ("Newton's method:  x₂ = x₁ - f(x₁)/f'(x₁)", "Derivative",
         dict(f="x^2 - 2", a="1.5"),
         "For x² - 2 and x₁ = 1.5:  x₂ = 1.5 - 0.25/3 = 1.4166667,  near √2.")],
    "Formulas: integration rules": [
        ("∫ k·u dx = k·∫ u dx", "Integral", dict(f="5cos(x)")),
        ("∫ (u + v) dx = ∫ u dx + ∫ v dx", "Integral", dict(f="x^2 + e^x")),
        ("Substitution:  ∫ f(g(x))·g'(x) dx = ∫ f(u) du", "Integral", dict(f="2x*cos(x^2)")),
        ("By parts:  ∫ u dv = u·v - ∫ v du", "Integral", dict(f="x*e^x")),
        ("∫ u'/u dx = ln|u| + C", "Integral", dict(f="2x/(x^2 - 4)")),
        ("Partial fractions:  1/((x-a)(x-b)) = (1/(x-a) - 1/(x-b))/(a-b)", "Integral",
         dict(f="1/((x-1)(x-2))")),
        ("Fundamental theorem:  ∫ from a to b = F(b) - F(a)", "Integral",
         dict(f="x^2", a="1", b="2")),
        ("Swap the ends:  ∫ from a to b = -∫ from b to a", "Integral",
         dict(f="x^2", a="2", b="1")),
        ("Improper:  ∫ from a to ∞ = lim ∫ from a to t,  t → ∞", "Integral",
         dict(f="1/x^2", a="1", b="inf")),
        ("Even function:  ∫ from -a to a = 2·∫ from 0 to a", "Integral",
         dict(f="cos(x)", a="-1", b="1")),
        ("Odd function:  ∫ from -a to a = 0", "Integral", dict(f="x^3", a="-2", b="2"))],
    "Formulas: basic integrals": [
        ("∫ x^n dx = x^(n+1)/(n+1) + C", "Integral", dict(f="x^4")),
        ("∫ 1/x dx = ln(abs(x)) + C", "Integral", dict(f="1/x")),
        ("∫ e^(a·x) dx = e^(a·x)/a + C", "Integral", dict(f="e^(3x)")),
        ("∫ a^x dx = a^x/ln(a) + C", "Integral", dict(f="2^x")),
        ("∫ ln(x) dx = x·ln(x) - x + C", "Integral", dict(f="ln(x)")),
        ("∫ x·e^x dx = (x - 1)·e^x + C", "Integral", dict(f="x*e^x")),
        ("∫ sqrt(x) dx = 2·x^(3/2)/3 + C", "Integral", dict(f="sqrt(x)")),
        ("∫ sinh(x) dx = cosh(x) + C", "Integral", dict(f="sinh(x)")),
        ("∫ cosh(x) dx = sinh(x) + C", "Integral", dict(f="cosh(x)")),
        ("∫ tanh(x) dx = ln(cosh(x)) + C", "Integral", dict(f="tanh(x)"))],
    "Formulas: trigonometric integrals": [
        ("∫ sin(x) dx = -cos(x) + C", "Integral", dict(f="sin(x)")),
        ("∫ cos(x) dx = sin(x) + C", "Integral", dict(f="cos(x)")),
        ("∫ tan(x) dx = -ln(abs(cos(x))) + C", "Integral", dict(f="tan(x)")),
        ("∫ cot(x) dx = ln(abs(sin(x))) + C", "Integral", dict(f="cot(x)")),
        ("∫ sec(x) dx = ln(abs(sec(x) + tan(x))) + C", "Integral", dict(f="sec(x)")),
        ("∫ csc(x) dx = -ln(abs(csc(x) + cot(x))) + C", "Integral", dict(f="csc(x)")),
        ("∫ sec(x)^2 dx = tan(x) + C", "Integral", dict(f="1/cos(x)^2")),
        ("∫ csc(x)^2 dx = -cot(x) + C", "Integral", dict(f="1/sin(x)^2")),
        ("∫ sec(x)·tan(x) dx = sec(x) + C", "Integral", dict(f="sin(x)/cos(x)^2")),
        ("∫ sin(x)^2 dx = x/2 - sin(2·x)/4 + C", "Integral", dict(f="sin(x)^2")),
        ("∫ cos(x)^2 dx = x/2 + sin(2·x)/4 + C", "Integral", dict(f="cos(x)^2")),
        ("∫ tan(x)^2 dx = tan(x) - x + C", "Integral", dict(f="tan(x)^2")),
        ("∫ e^(a·x)·sin(b·x) dx = e^(a·x)·(a·sin(b·x) - b·cos(b·x))/(a^2+b^2) + C",
         "Integral", dict(f="e^x*sin(2x)")),
        ("∫ e^(a·x)·cos(b·x) dx = e^(a·x)·(a·cos(b·x) + b·sin(b·x))/(a^2+b^2) + C",
         "Integral", dict(f="e^x*cos(2x)")),
        ("∫ asin(x) dx = x·asin(x) + sqrt(1 - x^2) + C", "Integral", dict(f="asin(x)")),
        ("∫ atan(x) dx = x·atan(x) - ln(1 + x^2)/2 + C", "Integral", dict(f="atan(x)"))],
    "Formulas: integrals with fractions and roots": [
        ("∫ 1/(x^2 + a^2) dx = atan(x/a)/a + C", "Integral", dict(f="1/(x^2 + 4)")),
        ("∫ 1/(x^2 - a^2) dx = ln(abs((x-a)/(x+a)))/(2·a) + C", "Integral",
         dict(f="1/(x^2 - 4)")),
        ("∫ 1/sqrt(a^2 - x^2) dx = asin(x/a) + C", "Integral", dict(f="1/sqrt(4 - x^2)")),
        ("∫ 1/sqrt(x^2 + a^2) dx = ln(x + sqrt(x^2 + a^2)) + C", "Integral",
         dict(f="1/sqrt(x^2 + 4)")),
        ("∫ 1/sqrt(x^2 - a^2) dx = ln(abs(x + sqrt(x^2 - a^2))) + C", "Integral",
         dict(f="1/sqrt(x^2 - 4)", a="3", b="5")),
        ("∫ sqrt(a^2 - x^2) dx = x·sqrt(a^2 - x^2)/2 + a^2·asin(x/a)/2 + C", "Integral",
         dict(f="sqrt(4 - x^2)", a="0", b="2")),
        ("∫ sqrt(x^2 + a^2) dx = x·sqrt(x^2+a^2)/2 + a^2·ln(x + sqrt(x^2+a^2))/2 + C",
         "Integral", dict(f="sqrt(x^2 + 4)"))],
    "Formulas: applications of integrals": [
        ("Average value = (1/(b-a))·∫ f(x) dx", "Integral", dict(f="sin(x)", a="0", b="pi")),
        ("Area between curves = ∫ |f(x) - g(x)| dx", "Area between curves",
         dict(f="x", g="x^3", a="-1", b="1")),
        ("Arc length:  L = ∫ √(1 + f'(x)²) dx", "Arc length",
         dict(f="cosh(x)", a="0", b="1")),
        ("Volume (disks):  V = π·∫ f(x)² dx", "Solid of revolution",
         dict(f="x^2", a="0", b="1")),
        ("Volume (shells):  V = 2π·∫ x·f(x) dx", "Solid of revolution",
         dict(f="4 - x^2", a="0", b="2")),
        ("Surface:  S = 2π·∫ f(x)·√(1 + f'(x)²) dx", "Solid of revolution",
         dict(f="x", a="0", b="3")),
        ("Gaussian:  ∫ e^(-x²) dx = √π,  from -∞ to ∞", "Integral",
         dict(f="e^(-x^2)", a="-inf", b="inf"))],
    "Formulas: Taylor and Maclaurin series": [
        ("f(x) = Σ f^(k)(a)/k!·(x - a)^k", "Taylor series", dict(f="sqrt(x)", a="1", n="4")),
        ("e^x = 1 + x + x²/2! + x³/3! + ...", "Taylor series", dict(f="e^x", a="0", n="5")),
        ("sin(x) = x - x³/3! + x^5/5! - ...", "Taylor series", dict(f="sin(x)", a="0", n="7")),
        ("cos(x) = 1 - x²/2! + x^4/4! - ...", "Taylor series", dict(f="cos(x)", a="0", n="6")),
        ("1/(1 - x) = 1 + x + x² + x³ + ...,  |x| < 1", "Taylor series",
         dict(f="1/(1 - x)", a="0", n="5")),
        ("ln(1 + x) = x - x²/2 + x³/3 - ...,  -1 < x ≤ 1", "Taylor series",
         dict(f="ln(1 + x)", a="0", n="5")),
        ("atan(x) = x - x³/3 + x^5/5 - ...,  |x| ≤ 1", "Taylor series",
         dict(f="atan(x)", a="0", n="7")),
        ("(1 + x)^k = 1 + k·x + k(k-1)·x²/2! + ...,  |x| < 1", "Taylor series",
         dict(f="sqrt(1 + x)", a="0", n="4")),
        ("sinh(x) = x + x³/3! + x^5/5! + ...", "Taylor series",
         dict(f="sinh(x)", a="0", n="7")),
        ("cosh(x) = 1 + x²/2! + x^4/4! + ...", "Taylor series",
         dict(f="cosh(x)", a="0", n="6"))],
    "Formulas: infinite series and tests": [
        ("Geometric:  Σ a·r^n = a/(1 - r),  n from 0,  |r| < 1", "Infinite series",
         dict(f="(1/2)^n", a="0", b="inf")),
        ("p-series:  Σ 1/n^p converges only if p > 1", "Infinite series",
         dict(f="1/n^2", a="1", b="inf")),
        ("Harmonic series:  Σ 1/n diverges", "Infinite series", dict(f="1/n", a="1", b="inf")),
        ("Divergence test:  if lim a(n) ≠ 0, the series diverges", "Infinite series",
         dict(f="n/(n+1)", a="1", b="inf")),
        ("Ratio test:  lim |a(n+1)/a(n)| < 1 converges, > 1 diverges", "Infinite series",
         dict(f="n/2^n", a="1", b="inf")),
        ("Root test:  lim |a(n)|^(1/n) < 1 converges, > 1 diverges", "Infinite series",
         dict(f="1/n!", a="0", b="inf")),
        ("Alternating:  Σ (-1)^n·b(n) converges if b(n) decreases to 0", "Infinite series",
         dict(f="(-1)^(n+1)/n", a="1", b="inf")),
        ("Integral test:  Σ f(n) and ∫ f(x) dx converge together", "Integral",
         dict(f="1/x^2", a="1", b="inf")),
        ("1 + 2 + ... + n = n(n+1)/2", "Infinite series", dict(f="n", a="1", b="100")),
        ("1² + 2² + ... + n² = n(n+1)(2n+1)/6", "Infinite series",
         dict(f="n^2", a="1", b="10")),
        ("1³ + 2³ + ... + n³ = (n(n+1)/2)²", "Infinite series",
         dict(f="n^3", a="1", b="10"))],
    "Formulas: functions of two variables": [
        ("fx: differentiate by x, y is constant", "Partial derivatives", dict(f="x^2*y + y^3")),
        ("Mixed derivatives:  fxy = fyx", "Partial derivatives", dict(f="sin(x*y)")),
        ("Gradient:  ∇f = (fx, fy)", "Partial derivatives", dict(f="x^2 + y^2", a="1", b="2")),
        ("Tangent plane:  z = f + fx·(x - a) + fy·(y - b)", "Partial derivatives",
         dict(f="x^2 - y^2", a="1", b="1")),
        ("Second derivative test:  D = fxx·fyy - fxy²", "Partial derivatives",
         dict(f="x^2 - y^2", a="0", b="0")),
        ("Volume:  V = ∫ ( ∫ f(x, y) dy ) dx", "Double integral",
         dict(f="4 - x^2 - y^2", a="0", b="1", c="0", d="1")),
        ("Area of a region = ∫ ( ∫ 1 dy ) dx", "Double integral",
         dict(f="1", a="0", b="1", c="x^2", d="sqrt(x)")),
        ("Directional derivative:  Dᵤf = ∇f · u,  |u| = 1", None, {}),
        ("Chain rule:  dz/dt = fx·dx/dt + fy·dy/dt", None, {}),
        ("Implicit:  F(x, y) = 0 gives dy/dx = -Fx/Fy", None, {}),
        ("Lagrange multipliers:  ∇f = λ·∇g,  g(x, y) = 0", None, {}),
        ("Polar:  ∫∫ f dA = ∫∫ f(r·cos(θ), r·sin(θ))·r dr dθ", None, {})],
    "Formulas: vector calculus": [
        ("Divergence:  div F = ∂P/∂x + ∂Q/∂y + ∂R/∂z", None, {}),
        ("Curl:  curl F = (Ry - Qz, Pz - Rx, Qx - Py)", None, {}),
        ("Laplacian:  ∇²f = fxx + fyy + fzz", None, {}),
        ("curl(∇f) = 0   and   div(curl F) = 0", None, {}),
        ("Line integral:  ∫ F·dr = ∫ F(r(t))·r'(t) dt", None, {}),
        ("Conservative field:  ∫ ∇f·dr = f(end) - f(start)", None, {}),
        ("Green:  ∮ P dx + Q dy = ∫∫ (∂Q/∂x - ∂P/∂y) dA", None, {}),
        ("Stokes:  ∮ F·dr = ∫∫ curl F · n dS", None, {}),
        ("Divergence theorem:  ∯ F·n dS = ∫∫∫ div F dV", None, {})],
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


# ---------------------------------------------------------------------------
# Section 10: Integrals in the physical world
# ---------------------------------------------------------------------------
# Each topic has:
#   idea     : why the integral appears, in one sentence
#   letter   : the variable of the integral (t, x, y, r, V, T or q)
#   boxes    : the inputs (symbol, name with unit, example value).
#              "f" is a function of the letter; the others are numbers
#   limits   : gives the two ends of the integral from the inputs
#   integrals: gives [(name, symbol, formula, what is integrated, unit)]
#   more     : results computed from the integrals (name, symbol, formula, value, unit)
#   axis     : names of the axes of the plot
# Optional: positive (inputs that must be > 0), swap (the ends may be reversed),
#   zero_up (f must not be negative), start (starting value of the running total)
GRAVITY, LIGHT_G = sp.Rational("6.6743e-11"), "9.81"
COULOMB, MU0 = sp.Rational("8.9875e9"), 4 * sp.pi * sp.Rational("1e-7")


def average(q, total):
    """The mean value over the interval, or nothing if the interval is endless."""
    return total / float(q["b"] - q["a"]) if q["a"] != q["b"] and \
        (q["b"] - q["a"]).is_finite else None


def speed_from(q):
    """v(t) = v₀ + ∫ a dt, as a formula, for the second integral."""
    inner, = calc(("integrate", q["f"], RX, 0, RX))
    if inner is None or inner.has(sp.Integral, sp.nan, sp.oo, sp.zoo, sp.I):
        raise UserError("I could not integrate a(t) from t = 0. Try a simpler function.")
    return q["v"] + inner


PHYSICS = {
    "Motion: distance from velocity": dict(
        idea="In a short time dt a body moves v·dt. The integral adds all these steps.",
        letter="t", axis=("Time t (s)", "Velocity v (m/s)"),
        boxes=[("f", "Velocity v(t) in m/s", "3t^2 - 12t + 9"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "4")],
        integrals=lambda q: [("Displacement", "Δx", "∫ v(t) dt", q["f"], "m"),
                             ("Distance travelled", "d", "∫ |v(t)| dt", sp.Abs(q["f"]), "m")],
        more=lambda q, v: [
            ("Average velocity", "v_avg", "Δx/(b - a)", average(q, v["Δx"]), "m/s"),
            ("Average speed", "s_avg", "d/(b - a)", average(q, v["d"]), "m/s")]),
    "Motion: velocity and position from acceleration": dict(
        idea="Acceleration adds up to velocity, and velocity adds up to position.",
        letter="t", axis=("Time t (s)", "Acceleration a (m/s²)"), positive="T",
        boxes=[("f", "Acceleration a(t) in m/s²", "6 - 2t"), ("v", "Start speed (m/s)", "0"),
               ("x", "Start position (m)", "0"), ("T", "Time (s)", "5")],
        limits=lambda q: (sp.Integer(0), q["T"]), start=lambda q: q["v"],
        integrals=lambda q: [("Change of velocity", "Δv", "∫ a(t) dt", q["f"], "m/s"),
                             ("Change of position", "Δx", "∫ v(t) dt,  v(t) = v₀ + ∫ a dt",
                              speed_from(q), "m")],
        more=lambda q, v: [
            ("Final velocity", "v", "v₀ + Δv", float(q["v"]) + v["Δv"], "m/s"),
            ("Final position", "x", "x₀ + Δx", float(q["x"]) + v["Δx"], "m")]),
    "Work of a variable force": dict(
        idea="Over a short step dx the work is F·dx. The work is the area under the force.",
        letter="x", axis=("Position x (m)", "Force F (N)"), swap=True,
        boxes=[("f", "Force F(x) in N", "3x^2 + 2x"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "4")],
        integrals=lambda q: [("Work", "W", "∫ F(x) dx", q["f"], "J")],
        more=lambda q, v: [
            ("Average force", "F_avg", "W/(b - a)", average(q, v["W"]), "N")]),
    "Work to stretch a spring": dict(
        idea="Hooke's law: the force k·x grows while the spring is stretched.",
        letter="x", axis=("Stretch x (m)", "Force F (N)"), positive="k", swap=True,
        boxes=[("k", "Stiffness (N/m)", "200"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "0.3")],
        integrals=lambda q: [("Work", "W", "∫ k·x dx", q["k"] * RX, "J")],
        more=lambda q, v: [("Force at the end", "F", "k·b", float(q["k"] * q["b"]), "N")]),
    "Work to lift a rope and a load": dict(
        idea="The higher the rope is pulled, the less of it still hangs down.",
        letter="y", axis=("Height pulled y (m)", "Force F (N)"), positive="Lg", not_less="λm",
        boxes=[("λ", "Rope (kg/m)", "0.5"), ("L", "Rope length (m)", "20"),
               ("m", "Load (kg)", "10"), ("g", "Gravity (m/s²)", LIGHT_G)],
        limits=lambda q: (sp.Integer(0), q["L"]),
        integrals=lambda q: [("Work", "W", "∫ g·(m + λ·(L - y)) dy",
                              q["g"] * (q["m"] + q["λ"] * (q["L"] - RX)), "J")],
        more=lambda q, v: [("Total mass", "M", "m + λ·L",
                            float(q["m"] + q["λ"] * q["L"]), "kg")]),
    "Work to pump water out of a tank": dict(
        idea="A thin layer at height y has the mass ρ·A(y)·dy and is lifted H - y.",
        letter="y", axis=("Height y (m)", "Area A (m²)"), positive="dHρg", zero_up=True,
        boxes=[("f", "Cross-section area A(y) in m²,  y = 0 is the bottom", "4pi"),
               ("d", "Water depth (m)", "3"), ("H", "Outlet height (m)", "5"),
               ("ρ", "Density (kg/m³)", "1000"), ("g", "Gravity (m/s²)", LIGHT_G)],
        limits=lambda q: (sp.Integer(0), q["d"]),
        test=lambda q: "The outlet must not be lower than the water surface."
        if q["H"] < q["d"] else "",
        integrals=lambda q: [("Work", "W", "∫ ρ·g·A(y)·(H - y) dy",
                              q["ρ"] * q["g"] * q["f"] * (q["H"] - RX), "J"),
                             ("Volume of water", "V", "∫ A(y) dy", q["f"], "m³")],
        more=lambda q, v: [("Mass of water", "m", "ρ·V", float(q["ρ"]) * v["V"], "kg"),
                           ("Energy", "W_kWh", "W/3.6e6", v["W"] / 3.6e6, "kWh")]),
    "Water force on a dam or a window": dict(
        idea="Pressure ρ·g·y grows with the depth y, so each strip carries another force.",
        letter="y", axis=("Depth y (m)", "Width w (m)"), positive="ρg", not_less="a",
        zero_up=True,
        boxes=[("f", "Width w(y) in m,  y is the depth under water", "20 - y/2"),
               ("a", "From depth (m)", "0"), ("b", "To depth (m)", "10"),
               ("ρ", "Density (kg/m³)", "1000"), ("g", "Gravity (m/s²)", LIGHT_G)],
        integrals=lambda q: [
            ("Force", "F", "∫ ρ·g·y·w(y) dy", q["ρ"] * q["g"] * RX * q["f"], "N"),
            ("Moment about the surface", "M", "∫ ρ·g·y²·w(y) dy",
             q["ρ"] * q["g"] * RX ** 2 * q["f"], "N·m"),
            ("Area", "A", "∫ w(y) dy", q["f"], "m²")],
        more=lambda q, v: [("Depth where the force acts", "y_F", "M/F", v["M"] / v["F"], "m"),
                           ("Average pressure", "p", "F/A", v["F"] / v["A"], "Pa")]),
    "Rod: mass, center of mass, inertia": dict(
        idea="A short piece dx has the mass λ(x)·dx. The integral adds all the pieces.",
        letter="x", axis=("Position x (m)", "Density λ (kg/m)"), zero_up=True,
        boxes=[("f", "Mass per meter λ(x) in kg/m", "2 + x"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "3")],
        integrals=lambda q: [("Mass", "M", "∫ λ(x) dx", q["f"], "kg"),
                             ("First moment", "S", "∫ x·λ(x) dx", RX * q["f"], "kg·m"),
                             ("Inertia about x = 0", "I₀", "∫ x²·λ(x) dx",
                              RX ** 2 * q["f"], "kg·m²")],
        more=lambda q, v: [
            ("Center of mass", "x_c", "S/M", v["S"] / v["M"], "m"),
            ("Inertia about the center of mass", "I_c", "I₀ - M·x_c²",
             v["I₀"] - v["S"] ** 2 / v["M"], "kg·m²")]),
    "Flat plate: centroid": dict(
        idea="The centroid is the balance point of a plate under the curve f(x).",
        letter="x", axis=("x (m)", "Height f (m)"), zero_up=True, mark=("x_c", "y_c"),
        boxes=[("f", "Upper edge f(x) in m", "4 - x^2"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "2")],
        integrals=lambda q: [("Area", "A", "∫ f(x) dx", q["f"], "m²"),
                             ("Moment about the y axis", "My", "∫ x·f(x) dx",
                              RX * q["f"], "m³"),
                             ("Moment about the x axis", "Mx", "∫ f(x)²/2 dx",
                              q["f"] ** 2 / 2, "m³")],
        more=lambda q, v: [("Centroid, x", "x_c", "My/A", v["My"] / v["A"], "m"),
                           ("Centroid, y", "y_c", "Mx/A", v["Mx"] / v["A"], "m")]),
    "Spinning disk: inertia and energy": dict(
        idea="A thin ring of radius r has the area 2π·r·dr and the inertia r²·dm.",
        letter="r", axis=("Radius r (m)", "Density σ (kg/m²)"), positive="R", zero_up=True,
        boxes=[("f", "Mass per area σ(r) in kg/m²", "40"), ("R", "Radius (m)", "0.5"),
               ("ω", "Spin (rad/s)", "10")],
        limits=lambda q: (sp.Integer(0), q["R"]),
        integrals=lambda q: [
            ("Moment of inertia", "I", "∫ r²·σ(r)·2π·r dr", 2 * sp.pi * RX ** 3 * q["f"],
             "kg·m²"),
            ("Mass", "M", "∫ σ(r)·2π·r dr", 2 * sp.pi * RX * q["f"], "kg")],
        more=lambda q, v: [("Energy of rotation", "E", "I·ω²/2",
                            v["I"] * float(q["ω"]) ** 2 / 2, "J")]),
    "Impulse and momentum": dict(
        idea="A force acting for a time dt changes the momentum by F·dt.",
        letter="t", axis=("Time t (s)", "Force F (N)"), positive="m",
        boxes=[("f", "Force F(t) in N", "4000sin(50pi*t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "0.02"), ("m", "Mass (kg)", "0.45"),
               ("v", "Start speed (m/s)", "0")],
        integrals=lambda q: [("Impulse", "J", "∫ F(t) dt", q["f"], "N·s")],
        more=lambda q, v: [
            ("Final velocity", "v", "v₀ + J/m", float(q["v"]) + v["J"] / float(q["m"]), "m/s"),
            ("Average force", "F_avg", "J/(b - a)", average(q, v["J"]), "N")]),
    "Electric charge from current": dict(
        idea="Current is charge per second, so I·dt is the charge that passes in dt.",
        letter="t", axis=("Time t (s)", "Current I (A)"), endless=True,
        boxes=[("f", "Current I(t) in A", "5e^(-2t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s) or inf", "inf")],
        integrals=lambda q: [("Charge", "Q", "∫ I(t) dt", q["f"], "C")],
        more=lambda q, v: [
            ("Number of electrons", "N", "|Q|/1.602e-19", abs(v["Q"]) / 1.602176634e-19, ""),
            ("Average current", "I_avg", "Q/(b - a)", average(q, v["Q"]), "A")]),
    "Heat in a resistor and RMS current": dict(
        idea="The power I²·R changes with the current. The integral adds the energy.",
        letter="t", axis=("Time t (s)", "Current I (A)"), positive="R",
        boxes=[("f", "Current I(t) in A", "10sin(100pi*t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "0.02"), ("R", "Resistance (Ω)", "20")],
        integrals=lambda q: [("Heat", "E", "∫ R·I(t)² dt", q["R"] * q["f"] ** 2, "J")],
        more=lambda q, v: [
            ("RMS current", "I_rms", "√(E/(R·(b - a)))",
             np.sqrt(average(q, v["E"]) / float(q["R"])), "A"),
            ("Average power", "P_avg", "E/(b - a)", average(q, v["E"]), "W")]),
    "Energy from power": dict(
        idea="Power is energy per second. The energy is the area under the power curve.",
        letter="t", axis=("Time t (h)", "Power P (kW)"),
        boxes=[("f", "Power P(t) in kW,  t in hours", "5sin(pi*t/12)"),
               ("a", "From t (h)", "0"), ("b", "To t (h)", "12")],
        integrals=lambda q: [("Energy", "E", "∫ P(t) dt", q["f"], "kWh")],
        more=lambda q, v: [("In joules", "E_J", "3.6e6·E", v["E"] * 3.6e6, "J"),
                           ("Average power", "P_avg", "E/(b - a)", average(q, v["E"]), "kW")]),
    "Energy stored in a capacitor": dict(
        idea="Each new charge dq must be pushed against the voltage q/C that is already there.",
        letter="q", axis=("Charge q (C)", "Voltage U (V)"), positive="CU",
        boxes=[("C", "Capacity (μF)", "100"), ("U", "Voltage (V)", "12")],
        limits=lambda q: (sp.Integer(0), q["C"] * q["U"] / 10 ** 6),
        integrals=lambda q: [("Energy", "E", "∫ (q/C) dq", RX * 10 ** 6 / q["C"], "J")],
        more=lambda q, v: [("Charge", "Q", "C·U", float(q["C"] * q["U"]) / 1e6, "C")]),
    "Work between two charges": dict(
        idea="Coulomb's force k·q₁·q₂/r² gets weaker with the distance r.",
        letter="r", axis=("Distance r (m)", "Force F (N)"), positive="ab", swap=True,
        endless=True,
        boxes=[("p", "Charge q₁ (μC)", "2"), ("q", "Charge q₂ (μC)", "3"),
               ("a", "From r (m)", "0.1"), ("b", "To r (m) or inf", "0.5")],
        integrals=lambda q: [("Work done by the electric force", "W", "∫ k·q₁·q₂/r² dr",
                              COULOMB * q["p"] * q["q"] / 10 ** 12 / RX ** 2, "J")],
        more=lambda q, v: [("Force at the start", "F", "k·q₁·q₂/a²", float(
            COULOMB * q["p"] * q["q"] / 10 ** 12 / q["a"] ** 2), "N")]),
    "Magnetic flux beside a wire": dict(
        idea="The field μ₀·I/(2π·r) of a long wire is weaker farther from the wire.",
        letter="r", axis=("Distance r (m)", "Field B (T)"), positive="abL",
        boxes=[("I", "Current (A)", "10"), ("L", "Loop length (m)", "0.2"),
               ("a", "Near side r (m)", "0.01"), ("b", "Far side r (m)", "0.11")],
        integrals=lambda q: [("Magnetic flux through the loop", "Φ", "∫ μ₀·I·L/(2π·r) dr",
                              MU0 * q["I"] * q["L"] / (2 * sp.pi * RX), "Wb")],
        shown=lambda q: MU0 * q["I"] / (2 * sp.pi * RX),
        more=lambda q, v: [("Average field", "B_avg", "Φ/(L·(b - a))",
                            average(q, v["Φ"]) / float(q["L"]), "T")]),
    "Gravity: lifting to space, escape speed": dict(
        idea="Gravity G·M·m/r² gets weaker with the distance r from the center.",
        letter="r", axis=("Distance r from the center (m)", "Force F (N)"), positive="Mmab",
        endless=True,
        boxes=[("M", "Planet mass (kg)", "5.972e24"), ("m", "Body mass (kg)", "1000"),
               ("a", "From r (m)", "6.371e6"), ("b", "To r (m) or inf", "inf")],
        integrals=lambda q: [("Work against gravity", "W", "∫ G·M·m/r² dr",
                              GRAVITY * q["M"] * q["m"] / RX ** 2, "J")],
        more=lambda q, v: [
            ("Launch speed needed, without air", "v", "√(2W/m)",
             np.sqrt(2 * v["W"] / float(q["m"])), "m/s")]),
    "Work of a gas": dict(
        idea="When a gas grows by dV it does the work P·dV.",
        letter="V", axis=("Volume V (m³)", "Pressure P (Pa)"), positive="ab", swap=True,
        boxes=[("f", "Pressure P(V) in Pa  (isothermal: nRT/V)", "2494/V"),
               ("a", "From V (m³)", "0.01"), ("b", "To V (m³)", "0.02")],
        integrals=lambda q: [("Work done by the gas", "W", "∫ P(V) dV", q["f"], "J")],
        more=lambda q, v: [
            ("Average pressure", "P_avg", "W/(b - a)", average(q, v["W"]), "Pa")]),
    "Heat with changing heat capacity": dict(
        idea="The heat for one degree changes with the temperature T.",
        letter="T", axis=("Temperature T (°C)", "Heat capacity c (J/(kg·K))"),
        positive="m", swap=True,
        boxes=[("f", "Heat capacity c(T) in J/(kg·K)", "450 + 0.4T"), ("m", "Mass (kg)", "2"),
               ("a", "From T (°C)", "20"), ("b", "To T (°C)", "300")],
        integrals=lambda q: [("Heat", "Q", "∫ m·c(T) dT", q["m"] * q["f"], "J")],
        more=lambda q, v: [("Average heat capacity", "c_avg", "Q/(m·(b - a))",
                            None if q["a"] == q["b"] else
                            average(q, v["Q"]) / float(q["m"]), "J/(kg·K)")]),
    "Filling a tank": dict(
        idea="The flow rate is volume per minute, so rate·dt is the new volume.",
        letter="t", axis=("Time t (min)", "Rate (L/min)"), start=lambda q: q["V"],
        boxes=[("f", "Flow rate r(t) in L/min  (negative = out)", "20 - 2t"),
               ("a", "From t (min)", "0"), ("b", "To t (min)", "8"),
               ("V", "Volume at start (L)", "50")],
        integrals=lambda q: [("Change of volume", "ΔV", "∫ r(t) dt", q["f"], "L")],
        more=lambda q, v: [("Final volume", "V", "V₀ + ΔV", float(q["V"]) + v["ΔV"], "L")]),
    "Flow through a pipe": dict(
        idea="The water is fastest in the middle. A ring of radius r carries v·2π·r·dr.",
        letter="r", axis=("Radius r (m)", "Speed v (m/s)"), positive="R", zero_up=True,
        boxes=[("f", "Speed v(r) in m/s", "2(1 - (r/0.05)^2)"), ("R", "Pipe radius (m)", "0.05")],
        limits=lambda q: (sp.Integer(0), q["R"]),
        integrals=lambda q: [("Flow", "Q", "∫ v(r)·2π·r dr", 2 * sp.pi * RX * q["f"], "m³/s")],
        more=lambda q, v: [
            ("In liters per minute", "Q_L", "60000·Q", v["Q"] * 60000, "L/min"),
            ("Average speed", "v_avg", "Q/(π·R²)",
             v["Q"] / (np.pi * float(q["R"]) ** 2), "m/s")]),
}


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


def split_constant(e):
    """5·π·x²  ->  5·π and x²"""
    c, g = e.as_independent(RX, as_Add=False)
    return (e, sp.Integer(1)) if not e.has(RX) else (c, g)


def times(factor, text):
    """factor · text, with parentheses only where they are needed"""
    simple = re.fullmatch(r"\w[²³⁴]?|\w+[²³]?\([^()]*\)[²³]?|e\^\([^()]*\)", text)
    return f"{factor}·{text}" if simple else f"{factor}·({text})"


def unit_text(value, unit):
    return f"{number(value, 1e-300) if value == 0 else digits_text(value, 6)} {unit}".strip()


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
    parts = [split_constant(sp.sympify(e)) for *_, e, _ in items]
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
    top.plot(xs, ys, color=BLUE, lw=2)
    top.fill_between(xs, 0, ys, color=BLUE, alpha=0.2)
    top.set_ylabel(data["axis"][1])
    top.set_title(name + f" = {unit_text(values[symbol], unit)}", fontsize=11)
    if "mark" in data and all(k in values for k in data["mark"]):
        spot = [values[k] for k in data["mark"]]
        top.plot(*spot, "o", color=RED, ms=9, zorder=5)
        top.annotate(f"({spot[0]:.4g}, {spot[1]:.4g})", spot, xytext=(9, 7),
                     textcoords="offset points", color=RED)
    sizes = np.abs(ys[np.isfinite(ys)])
    if sizes.size and sizes.max() > 1000 * np.median(sizes) > 0:
        nice_ylim(top, [ys])                # a very high peak hides the rest
    # the ends may be infinitely high, so the sum uses the middle of each step
    middle = np.nan_to_num(g((xs[1:] + xs[:-1]) / 2)) * c
    total = np.append(0, np.cumsum(middle * np.diff(xs)))
    first = float(data["start"](q)) if "start" in data else 0
    bottom.plot(xs, first + total, color=ORANGE, lw=2.5)
    bottom.plot(xs[-1], first + total[-1], "o", color=RED, ms=8, zorder=5)
    word = symbol.lstrip("Δ") if "start" in data else symbol
    bottom.set_ylabel(f"{word} so far" + (f" ({unit})" if unit else ""))
    bottom.set_xlabel(data["axis"][0])
    bottom.set_title("The integral adds up step by step", fontsize=10)
    for ax in (top, bottom):
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="#555", lw=0.9)


# ---------------------------------------------------------------------------
# Section 11: The 30 integrals: time, paths, surfaces and volumes
# ---------------------------------------------------------------------------
# Time integrals (1 to 7) have the same form as the topics of Section 10.
# In the others the region has parameters:
#   path   : r(t) = (x(t), y(t), z(t))              one parameter,    dr = r'(t) dt
#   surface: r(u, v) = (x(u, v), y(u, v), z(u, v))  two parameters,   dS = (ru × rv) du dv
#   volume : x, y, z  or  r, θ, z  or  r, θ, φ      three parameters, dV = (Jacobian) ...
# Each of these topics has:
#   kind     : "path", "surface" or "volume"
#   curve    : the example path or surface, and the example ranges
#   field    : (letter, name with unit, three examples) of a vector field, or nothing
#   scalar   : (letter, name with unit, example) of a scalar function, or nothing
#   more_in  : other number boxes (symbol, name with unit, example)
#   integrals: gives [(name, symbol, formula, what is integrated, unit)] from g, where
#              g.F, g.f = field and function on the region,  g.dr, g.ds, g.dS, g.dA, g.dV
#   more     : results computed from the integrals, as in Section 10
RZ = sp.Symbol("z", real=True)                  # the third parameter, after RX and RY
EPS0 = sp.Rational("8.8541878128e-12")
Vec = lambda *parts: sp.Matrix(3, 1, list(parts))


def size_of(*symbols):
    """The length of a vector whose components are results."""
    return lambda v: float(np.sqrt(sum(v[s] ** 2 for s in symbols)))


def three(name, symbol, formula, vector, unit):
    """The three components of a vector integral."""
    return [(f"{name}, {axis} component", f"{symbol}{axis}", formula, part, unit)
            for axis, part in zip("xyz", vector)]


TIME = {
    "1. Displacement  ∫ v dt": dict(
        idea="In a short time dt a body moves v·dt. Steps backward count as negative.",
        letter="t", axis=("Time t (s)", "Velocity v (m/s)"),
        boxes=[("f", "Velocity v(t) in m/s", "4 - 2t"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "5")],
        integrals=lambda q: [("Displacement", "Δx", "∫ v(t) dt", q["f"], "m")],
        more=lambda q, v: [
            ("Average velocity", "v_avg", "Δx/(b - a)", average(q, v["Δx"]), "m/s")]),
    "2. Distance  ∫ |v| dt": dict(
        idea="The distance counts every step as positive, also the steps backward.",
        letter="t", axis=("Time t (s)", "Speed |v| (m/s)"),
        boxes=[("f", "Velocity v(t) in m/s", "4 - 2t"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "5")],
        integrals=lambda q: [("Distance", "d", "∫ |v(t)| dt", sp.Abs(q["f"]), "m")],
        shown=lambda q: sp.Abs(q["f"]),
        more=lambda q, v: [
            ("Average speed", "s_avg", "d/(b - a)", average(q, v["d"]), "m/s")]),
    "3. Impulse  ∫ F dt": dict(
        idea="A force acting for a time dt changes the momentum by F·dt.",
        letter="t", axis=("Time t (s)", "Force F (N)"), positive="m",
        boxes=[("f", "Force F(t) in N", "600t(1 - t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "1"), ("m", "Mass (kg)", "20")],
        integrals=lambda q: [("Impulse", "J", "∫ F(t) dt", q["f"], "N·s")],
        more=lambda q, v: [
            ("Change of velocity", "Δv", "J/m", v["J"] / float(q["m"]), "m/s"),
            ("Average force", "F_avg", "J/(b - a)", average(q, v["J"]), "N")]),
    "4. Energy transfer  ∫ P dt": dict(
        idea="Power is energy per second, so P·dt is the energy that passes in dt.",
        letter="t", axis=("Time t (s)", "Power P (W)"), endless=True,
        boxes=[("f", "Power P(t) in W", "200 + 30t"), ("a", "From t (s)", "0"),
               ("b", "To t (s) or inf", "10")],
        integrals=lambda q: [("Energy", "E", "∫ P(t) dt", q["f"], "J")],
        more=lambda q, v: [("Average power", "P_avg", "E/(b - a)", average(q, v["E"]), "W")]),
    "5. Electric charge  ∫ I dt": dict(
        idea="Current is charge per second, so I·dt is the charge that passes in dt.",
        letter="t", axis=("Time t (s)", "Current I (A)"), endless=True,
        boxes=[("f", "Current I(t) in A", "2e^(-t/3)"), ("a", "From t (s)", "0"),
               ("b", "To t (s) or inf", "inf")],
        integrals=lambda q: [("Charge", "Q", "∫ I(t) dt", q["f"], "C")],
        more=lambda q, v: [
            ("Average current", "I_avg", "Q/(b - a)", average(q, v["Q"]), "A")]),
    "6. Change of velocity  ∫ a dt": dict(
        idea="Acceleration is the change of velocity per second.",
        letter="t", axis=("Time t (s)", "Acceleration a (m/s²)"), start=lambda q: q["v"],
        boxes=[("f", "Acceleration a(t) in m/s²", "3sqrt(t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "4"), ("v", "Start speed (m/s)", "2")],
        integrals=lambda q: [("Change of velocity", "Δv", "∫ a(t) dt", q["f"], "m/s")],
        more=lambda q, v: [("Final velocity", "v", "v₀ + Δv",
                            float(q["v"]) + v["Δv"], "m/s")]),
    "7. Angular impulse  ∫ τ dt": dict(
        idea="A torque acting for a time dt changes the angular momentum by τ·dt.",
        letter="t", axis=("Time t (s)", "Torque τ (N·m)"), positive="I",
        boxes=[("f", "Torque τ(t) in N·m", "6sin(pi*t/2)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "2"), ("I", "Inertia (kg·m²)", "0.5")],
        integrals=lambda q: [("Angular impulse", "ΔL", "∫ τ(t) dt", q["f"], "N·m·s")],
        more=lambda q, v: [("Change of spin", "Δω", "ΔL/I",
                            v["ΔL"] / float(q["I"]), "rad/s")]),
}

PATHS = {
    "8. Arc length  ∫ ds": dict(
        kind="path", idea="A short piece of the path has the length ds = |r'(t)| dt.",
        curve=("3cos(t)", "3sin(t)", "4t", "0", "2pi"),
        integrals=lambda g: [("Length", "L", "∫ ds", g.ds, "m")]),
    "9. Mass of a wire  ∫ λ ds": dict(
        kind="path", idea="A short piece ds of the wire has the mass λ·ds.",
        curve=("cos(t)", "sin(t)", "0", "0", "pi"),
        scalar=("λ", "Mass per meter λ(x, y, z) in kg/m", "2 + y"),
        integrals=lambda g: [("Mass", "M", "∫ λ ds", g.f * g.ds, "kg"),
                             ("Length", "L", "∫ ds", g.ds, "m")],
        more=lambda q, v: [("Average density", "λ_avg", "M/L", v["M"] / v["L"], "kg/m")]),
    "10. Work  ∫ F · dr": dict(
        kind="path", idea="Only the part of the force along the path does work.", curl=True,
        curve=("t", "t^2", "0", "0", "2"), field=("F", "Force", "N", "2x*y", "x^2", "0"),
        integrals=lambda g: [("Work", "W", "∫ F · dr", g.F.dot(g.dr), "J")]),
    "11. Electric potential  -∫ E · dr": dict(
        kind="path", idea="The voltage falls along the direction of the electric field.",
        curl=True, curve=("t", "0", "0", "1", "3"),
        field=("E", "Field", "V/m", "9x/r^3", "9y/r^3", "9z/r^3"),
        integrals=lambda g: [("Potential, end minus start", "ΔV", "-∫ E · dr",
                              -g.F.dot(g.dr), "V")]),
    "12. Circulation  ∮ v · dr": dict(
        kind="path", idea="Circulation shows how much a flow turns around a closed path.",
        curl=True, closed=True, curve=("2cos(t)", "2sin(t)", "0", "0", "2pi"),
        field=("v", "Velocity", "m/s", "-y", "x", "0"),
        integrals=lambda g: [("Circulation", "Γ", "∮ v · dr", g.F.dot(g.dr), "m²/s")]),
    "13. Ampere's law  ∮ B · dr = μ₀·I": dict(
        kind="path", idea="The magnetic field around a closed path gives the current inside.",
        closed=True, curve=("0.1cos(t)", "0.1sin(t)", "0", "0", "2pi"),
        field=("B", "Field", "T", "-2e-6*y/(x^2+y^2)", "2e-6*x/(x^2+y^2)", "0"),
        integrals=lambda g: [("Line integral", "∮B·dr", "∮ B · dr", g.F.dot(g.dr), "T·m")],
        more=lambda q, v: [("Current through the path", "I", "(∮ B · dr)/μ₀",
                            v["∮B·dr"] / float(MU0), "A")]),
    "14. Magnetic force on a wire  I ∫ dr × B": dict(
        kind="path", idea="Each short piece dr of a current feels the force I·dr × B.",
        curve=("0.2cos(t)", "0.2sin(t)", "0", "0", "pi"),
        field=("B", "Field", "T", "0", "0", "0.2"), more_in=[("I", "Current (A)", "5")],
        integrals=lambda g: three("Force", "F", "I ∫ dr × B",
                                  g["I"] * g.dr.cross(g.F), "N"),
        more=lambda q, v: [("Size of the force", "|F|", "√(Fx² + Fy² + Fz²)",
                            size_of("Fx", "Fy", "Fz")(v), "N")]),
    "15. Biot-Savart law  (μ₀I/4π) ∫ dr × R/R³": dict(
        kind="path", idea="Each piece of the wire adds to the field at the point P. "
        "R goes from the wire to P.",
        curve=("0.1cos(t)", "0.1sin(t)", "0", "0", "2pi"), point=True,
        more_in=[("I", "Current (A)", "10"), ("px", "Point P, x (m)", "0"),
                 ("py", "Point P, y (m)", "0"), ("pz", "Point P, z (m)", "0.1")],
        integrals=lambda g: three(
            "Magnetic field", "B", "(μ₀·I/4π) ∫ dr × R/R³", MU0 * g["I"] / (4 * sp.pi) *
            g.dr.cross(g.to_point) / sp.sqrt(g.to_point.dot(g.to_point)) ** 3, "T"),
        more=lambda q, v: [("Size of the field", "|B|", "√(Bx² + By² + Bz²)",
                            size_of("Bx", "By", "Bz")(v), "T")]),
}

SPHERE = lambda r: (f"{r}sin(u)cos(v)", f"{r}sin(u)sin(v)", f"{r}cos(u)")
DISK = ("u*cos(v)", "u*sin(v)", "0")
SURFACES = {
    "16. Surface area  ∬ dS": dict(
        kind="surface", idea="A small patch of the surface has the area |ru × rv| du dv.",
        curve=("u*cos(v)", "u*sin(v)", "u^2", "0, 2", "0, 2pi"),
        integrals=lambda g: [("Area", "A", "∬ dS", g.dA, "m²")]),
    "17. Mass of a shell  ∬ σ dS": dict(
        kind="surface", idea="A small patch dS of the shell has the mass σ·dS.",
        curve=(*SPHERE(1), "0, pi/2", "0, 2pi"),
        scalar=("σ", "Mass per area σ(x, y, z) in kg/m²", "2 + z"),
        integrals=lambda g: [("Mass", "M", "∬ σ dS", g.f * g.dA, "kg"),
                             ("Area", "A", "∬ dS", g.dA, "m²")],
        more=lambda q, v: [("Average density", "σ_avg", "M/A", v["M"] / v["A"], "kg/m²")]),
    "18. Electric flux  ∬ E · dS": dict(
        kind="surface", idea="Flux counts how much of the field passes through the surface.",
        curve=(*SPHERE(1), "0, pi/2", "0, 2pi"),
        field=("E", "Field", "V/m", "0", "0", "100"),
        integrals=lambda g: [("Electric flux", "Φ", "∬ E · dS", g.F.dot(g.dS), "V·m")]),
    "19. Gauss's law  ∯ E · dS = Q/ε₀": dict(
        kind="surface", idea="The flux out of a closed surface gives the charge inside.",
        curve=(*SPHERE("0.5"), "0, pi", "0, 2pi"),
        field=("E", "Field", "V/m", "9x/r^3", "9y/r^3", "9z/r^3"),
        integrals=lambda g: [("Flux", "Φ", "∯ E · dS", g.F.dot(g.dS), "V·m")],
        more=lambda q, v: [("Charge inside", "Q", "ε₀·Φ", float(EPS0) * v["Φ"], "C")]),
    "20. Magnetic flux  ∬ B · dS": dict(
        kind="surface", idea="A change of the magnetic flux through a loop makes a voltage.",
        curve=("u", "v", "0", "0, 0.2", "0, 0.3"),
        field=("B", "Field", "T", "0", "0", "0.5 + x"),
        integrals=lambda g: [("Magnetic flux", "Φ", "∬ B · dS", g.F.dot(g.dS), "Wb"),
                             ("Area", "A", "∬ dS", g.dA, "m²")],
        more=lambda q, v: [("Average field through the surface", "B_avg", "Φ/A",
                            v["Φ"] / v["A"], "T")]),
    "21. Volume flow rate  ∬ v · dS": dict(
        kind="surface", idea="In one second the volume v·dS flows through a small patch.",
        curve=(*DISK, "0, 0.1", "0, 2pi"),
        field=("v", "Velocity", "m/s", "0", "0", "2 - 200(x^2+y^2)"),
        integrals=lambda g: [("Flow rate", "Q", "∬ v · dS", g.F.dot(g.dS), "m³/s")],
        more=lambda q, v: [("In liters per second", "Q_L", "1000·Q", 1000 * v["Q"], "L/s")]),
    "22. Electric current  ∬ J · dS": dict(
        kind="surface", idea="The current through a small patch is J·dS.",
        curve=(*DISK, "0, 0.001", "0, 2pi"),
        field=("J", "Density", "A/m²", "0", "0", "2e6"),
        integrals=lambda g: [("Current", "I", "∬ J · dS", g.F.dot(g.dS), "A")]),
    "23. Pressure force  ∬ p dS": dict(
        kind="surface", idea="Pressure pushes each patch along its normal with the force p·dS.",
        curve=("0", "u", "v", "0, 3", "0, 2"),
        scalar=("p", "Pressure p(x, y, z) in Pa", "9810(2 - z)"),
        integrals=lambda g: three("Force", "F", "∬ p dS", g.f * g.dS, "N"),
        more=lambda q, v: [("Size of the force", "|F|", "√(Fx² + Fy² + Fz²)",
                            size_of("Fx", "Fy", "Fz")(v), "N")]),
}

BOX, CYL, SPH = "Box: x, y, z", "Cylinder: r, θ, z", "Sphere: r, θ, φ"
# System: (names of the parameters, position, Jacobian, example ranges)
SYSTEMS = {
    BOX: ("xyz", lambda a, b, c: Vec(a, b, c), lambda a, b, c: sp.Integer(1),
          ("0, 1", "0, 2", "0, 3")),
    CYL: ("rθz", lambda a, b, c: Vec(a * sp.cos(b), a * sp.sin(b), c), lambda a, b, c: a,
          ("0, 1", "0, 2pi", "0, 2")),
    SPH: ("rθφ", lambda a, b, c: Vec(a * sp.sin(b) * sp.cos(c), a * sp.sin(b) * sp.sin(c),
                                     a * sp.cos(b)),
          lambda a, b, c: a ** 2 * sp.sin(b), ("0, 1", "0, pi", "0, 2pi")),
}
VOLUMES = {
    "24. Volume  ∭ dV": dict(
        kind="volume", idea="The body is a sum of tiny blocks dV.",
        curve=(CYL, "0, 2", "0, 2pi", "0, 4 - r^2"),
        integrals=lambda g: [("Volume", "V", "∭ dV", g.dV, "m³")]),
    "25. Mass of a body  ∭ ρ dV": dict(
        kind="volume", idea="A tiny block dV has the mass ρ·dV.",
        curve=(BOX, "0, 1", "0, 2", "0, 3"),
        scalar=("ρ", "Density ρ in kg/m³", "1000 + 100z"),
        integrals=lambda g: [("Mass", "M", "∭ ρ dV", g.f * g.dV, "kg"),
                             ("Volume", "V", "∭ dV", g.dV, "m³")],
        more=lambda q, v: [("Average density", "ρ_avg", "M/V", v["M"] / v["V"], "kg/m³")]),
    "26. Charge in a volume  ∭ ρ dV": dict(
        kind="volume", idea="A tiny block dV holds the charge ρ·dV.",
        curve=(SPH, "0, 0.1", "0, pi", "0, 2pi"),
        scalar=("ρ", "Charge density ρ in C/m³", "2e-6(1 - r/0.1)"),
        integrals=lambda g: [("Charge", "Q", "∭ ρ dV", g.f * g.dV, "C")]),
    "27. Center of mass  (1/M) ∭ r ρ dV": dict(
        kind="volume", idea="The center of mass is the average position of the mass.",
        curve=(SPH, "0, 1", "0, pi/2", "0, 2pi"),
        scalar=("ρ", "Density ρ in kg/m³", "1000"), mark=("x_c", "y_c", "z_c"),
        integrals=lambda g: [("Mass", "M", "∭ ρ dV", g.f * g.dV, "kg")] + [
            (f"Moment for {s}", f"S{s}", f"∭ {s}·ρ dV", part * g.f * g.dV, "kg·m")
            for s, part in zip("xyz", g.r)],
        more=lambda q, v: [(f"Center of mass, {s}", f"{s}_c", f"S{s}/M",
                            v[f"S{s}"] / v["M"], "m") for s in "xyz"]),
    "28. Moment of inertia  ∭ ρ d² dV": dict(
        kind="volume", idea="Mass far from the axis is harder to turn: d² = x² + y² "
        "is the squared distance from the z axis.",
        curve=(CYL, "0, 0.2", "0, 2pi", "0, 0.05"),
        scalar=("ρ", "Density ρ in kg/m³", "7800"),
        integrals=lambda g: [
            ("Inertia about the z axis", "Iz", "∭ ρ·(x² + y²) dV",
             g.f * (g.r[0] ** 2 + g.r[1] ** 2) * g.dV, "kg·m²"),
            ("Mass", "M", "∭ ρ dV", g.f * g.dV, "kg")],
        more=lambda q, v: [("Radius of gyration", "k", "√(Iz/M)",
                            np.sqrt(v["Iz"] / v["M"]), "m")]),
    "29. Energy of an electric field  ½ε₀ ∭ E² dV": dict(
        kind="volume", idea="An electric field stores the energy ½·ε₀·E² in each cubic meter.",
        curve=(SPH, "0.1, inf", "0, pi", "0, 2pi"),
        scalar=("E", "Field strength E in V/m", "9/r^2"),
        integrals=lambda g: [("Energy", "U", "½·ε₀ ∭ E² dV",
                              EPS0 / 2 * g.f ** 2 * g.dV, "J")]),
    "30. Energy of a magnetic field  1/(2μ₀) ∭ B² dV": dict(
        kind="volume", idea="A magnetic field stores the energy B²/(2·μ₀) in each cubic meter.",
        curve=(CYL, "0, 0.05", "0, 2pi", "0, 0.2"),
        scalar=("B", "Field strength B in T", "0.5"),
        integrals=lambda g: [("Energy", "U", "1/(2·μ₀) ∭ B² dV",
                              g.f ** 2 * g.dV / (2 * MU0), "J")]),
}
THIRTY = {**TIME, **PATHS, **SURFACES, **VOLUMES}
EVERYDAY = f"Everyday problems ({len(PHYSICS)})"
PHYSICS_GROUPS = {
    "30 integrals:  time  (1 to 7)": TIME, "30 integrals:  paths  (8 to 15)": PATHS,
    "30 integrals:  surfaces  (16 to 23)": SURFACES,
    "30 integrals:  volumes  (24 to 30)": VOLUMES, EVERYDAY: dict(PHYSICS)}
PHYSICS.update(TIME)                            # solve_physics solves these too


def field_boxes(data):
    """The input boxes of a path, surface or volume: (symbol, name, example)."""
    kind, start, boxes = data["kind"], data["curve"], []
    if kind == "volume":
        boxes.append(("system", "Coordinates", start[0]))
    if "scalar" in data:
        boxes.append(("f", *data["scalar"][1:]))
    if kind == "volume":
        names = SYSTEMS[start[0]][0]
        return boxes + [(f"range{k}", f"{names[k]} from, to", start[k + 1])
                        for k in range(3)]
    letters = "t" if kind == "path" else "u, v"
    boxes += [(s, f"{s}({letters}) in m", start[k]) for k, s in enumerate("xyz")]
    if "field" in data:
        s, name, unit, *parts = data["field"]
        boxes += [(s + axis, f"{name} {s}{axis} ({unit})", part)
                  for axis, part in zip("xyz", parts)]
    boxes += [("a", "From t", start[3]), ("b", "To t", start[4])] if kind == "path" else \
        [("range0", "u from, to", start[3]), ("range1", "v from, to", start[4])]
    return boxes + data.get("more_in", [])


def read_part(text, label, names, infinite=False):
    """Reads a formula that may contain the given letters: {letter: expression}."""
    text = re.sub(r"^[^=]*=", "", normalize(text or "")).strip()
    if not text:
        raise UserError(f"Enter a value for: {label}.")
    if INFINITE.match(text):
        if infinite:
            return sp.oo
        raise UserError(f"{label} must be finite.")
    text = text.replace("θ", " theta ").replace("φ", " phi ").replace("ϕ", " phi ")
    text = re.sub(r"(?<![A-Za-z\d.])(\d+\.?\d*|\.\d+)[eE]([+-]?\d+)(?![\d.])",
                  r"(\1*10^(\2))", text)                              # 2e-6
    words = "|".join(sorted(names, key=len, reverse=True)) or "x"
    text = re.sub(rf"(?<![A-Za-z])([eE])\s*\^\s*(-?\d+(?:\.\d+)?\s*(?:{words})(?:\^\d+)?)"
                  r"(?![A-Za-z^(])", r"\1^(\2)", text)                # e^-2r
    may = ", ".join({"theta": "θ", "phi": "φ"}.get(s, s) for s in names)
    for word in re.findall(r"[A-Za-z]+", text):
        if word.lower() not in {*FUNCS, *names, "e", "i", "j", "pi"} and \
                set(word.lower()) - {*names, "e"}:
            raise UserError(f"{label}: I did not understand '{word}'. " + (
                f"The letters here are {may}." if may else "Enter a number."))
    value = parse_side(text, {s: sp.Symbol(s) for s in names})
    if value.has(sp.I):
        raise UserError(f"{label}: only real numbers are allowed here.")
    if {str(s) for s in value.free_symbols} - set(names):
        raise UserError(f"{label} may only contain " + (f"the letters {may}." if may
                                                        else "numbers."))
    return value.subs({sp.Symbol(s): e for s, e in names.items()}, simultaneous=True)


def read_range(text, label, names, infinite=False):
    """Reads two ends, such as 0, 2pi"""
    ends = re.split(r"\s*(?:,|;|\bto\b)\s*", normalize(text or "").strip())
    if len(ends) != 2:
        raise UserError(f"{label}: enter two values with a comma, such as 0, 2pi")
    return (read_part(ends[0], label, names),
            read_part(ends[1], label, names, infinite))


class Region:
    """The path, surface or body, with everything that the formulas need."""

    def __init__(self, data, texts):
        kind = self.kind = data["kind"]
        self.numbers = {}
        params = {"path": [RX], "surface": [RX, RY], "volume": [RX, RY, RZ]}[kind]
        if kind == "volume":
            letters, place, jacobian, _ = SYSTEMS[texts["system"]]
            self.r, self.dV = place(*params), jacobian(*params)
        else:
            letters = {"path": "t", "surface": "uv"}[kind]
            self.r = Vec(*[read_part(texts[s], f"{s}({', '.join(letters)})",
                                     dict(zip(letters, params))) for s in "xyz"])
        self.letters = letters
        typed = [{"θ": "theta", "φ": "phi"}.get(s, s) for s in letters]
        if kind == "path":
            ends = [tuple(read_part(texts[s], label, {}) for s, label in
                          (("a", "From t"), ("b", "To t")))]
        else:
            # a range may depend on the parameters before it
            free = kind == "volume"
            ends = [read_range(texts[f"range{k}"], f"Range of {letters[k]}",
                               dict(zip(typed[:k], params)) if free or k else {},
                               infinite=free and k == 0 and letters[0] == "r")
                    for k in range(len(params))]
        self.limits = [(p, *e) for p, e in zip(params, ends)]
        self.check_limits()
        # letters allowed in fields: x, y, z, r and the parameters
        here = dict(zip("xyz", self.r))
        here["r"] = sp.sqrt(self.r.dot(self.r))
        here.update(zip(typed, params))
        self.f = read_part(texts["f"], data["scalar"][1].split(" in ")[0], here) \
            if "scalar" in data else None
        self.F = self.F_text = None
        if "field" in data:
            s = data["field"][0]
            self.F = Vec(*[read_part(texts[s + k], s + k, here) for k in "xyz"])
            plain = {k: sp.Symbol(k, real=True) for k in "xyz"}
            plain["r"] = sp.sqrt(sum(p ** 2 for p in plain.values()))
            try:                                # the field in space, for its curl
                self.F_text = [read_part(texts[s + k], s + k, plain) for k in "xyz"]
            except UserError:
                pass
        for s, name, _ in data.get("more_in", []):
            self.numbers[s] = read_part(texts[s], name.split(" (")[0], {})
        if data.get("point"):
            self.to_point = Vec(*[self["p" + k] for k in "xyz"]) - self.r
        if kind == "path":
            self.dr = self.r.diff(RX)
            self.ds = sp.sqrt(self.dr.dot(self.dr))
        elif kind == "surface":
            self.dS = self.r.diff(RX).cross(self.r.diff(RY))
            self.dA = sp.sqrt(self.dS.dot(self.dS))

    def __getitem__(self, s):
        return self.numbers[s]

    def check_limits(self):
        """Every range must go from a smaller to a larger value."""
        nodes, _ = gauss_grid(self.limits, 4)
        for k, (_, a, b) in enumerate(self.limits):
            name = self.letters[k]
            if b == sp.oo:
                continue
            low, high = (real_f(e, *PARAMS)(*fill(nodes)) for e in (a, b))
            if not (np.isfinite(low).all() and np.isfinite(high).all()):
                raise UserError(f"The range of {name} is not defined everywhere.")
            if (low > high + 1e-12).any() or not (high > low).any():
                raise UserError(f"The range of {name} must go from a smaller to a larger value.")
            if name == "r" and self.kind == "volume" and (low < 0).any():
                raise UserError("The radius r must not be negative.")
            polar = self.letters == "rθφ" and name == "θ"
            if polar and ((low < 0).any() or (high > np.pi + 1e-9).any()):
                raise UserError("In a sphere θ goes down from the z axis: use 0 to pi.")
            turn = (name == "φ" or self.letters == "rθz" and name == "θ")
            if turn and (high - low > 2 * np.pi + 1e-9).any():
                raise UserError(f"The angle {name} must not cover more than 2π.")

    def point(self, *params):
        return [real_f(e, *PARAMS)(*fill(params)) for e in self.r]


PARAMS = (RX, RY, RZ)


def fill(values):
    """Always three parameters, so that every function has the same inputs."""
    values = [np.asarray(v, float) for v in values]
    return values + [np.zeros_like(values[0])] * (3 - len(values))


def gauss_grid(limits, panels, nodes=8):
    """Points and weights that cover the region, also when a range is curved."""
    u, w = np.polynomial.legendre.leggauss(nodes)
    cells = np.arange(panels)[:, None]
    u, w = ((cells + (u + 1) / 2) / panels).ravel(), np.tile(w / 2 / panels, panels)
    dim = len(limits)
    values, weight = [], np.ones((len(u),) * dim)
    for k, (_, a, b) in enumerate(limits):
        shape = [1] * dim
        shape[k] = len(u)
        s, ws = u.reshape(shape), w.reshape(shape)
        before = fill(values) if values else [np.zeros([1] * dim)] * 3
        low = real_f(a, *PARAMS)(*before)
        if b == sp.oo:                                  # u = a + s/(1 - s)
            values.append(low + s / (1 - s))
            weight = weight * ws / (1 - s) ** 2
        else:
            wide = real_f(b, *PARAMS)(*before) - low
            values.append(low + wide * s)
            weight = weight * ws * wide
    return np.broadcast_arrays(*values), weight


def region_integral(e, limits):
    """Numerical integral over the region: (value, possible error)."""
    found = []
    for panels in {1: (300, 200), 2: (24, 16), 3: (7, 5)}[len(limits)]:
        points, weight = gauss_grid(limits, panels)
        ys = real_f(e, *PARAMS)(*fill(points))
        if not np.isfinite(ys).all():
            raise UserError("The function is not defined everywhere in this region.")
        found.append((np.sum(ys * weight), np.sum(np.abs(ys * weight))))
    (value, size), (value2, size2) = found
    if max(abs(value - value2), abs(size - size2)) > 0.01 * size:
        raise UserError("The integral diverges, or the function changes too fast to compute.")
    return (0.0 if abs(value) < 1e-10 * size else value), abs(value - value2) + 1e-9 * size


def without_abs(e, limits):
    """Replaces |sin(u)| by sin(u) where sin(u) keeps one sign in the region."""
    points, _ = gauss_grid(limits, 3)
    for part in e.atoms(sp.Abs):
        ys = real_f(part.args[0], *PARAMS)(*fill(points))
        if (ys >= 0).all() or (ys <= 0).all():
            e = e.subs(part, part.args[0] if (ys >= 0).all() else -part.args[0])
    return e


def region_text(region):
    """Turns the internal parameters into the letters that the user sees."""
    change = {p: sp.Symbol(s) for p, s in zip(PARAMS, region.letters)}
    return lambda e: calc_text(sp.sympify(e).subs(change, simultaneous=True))


def vector_text(v, text):
    return "(" + ", ".join(text(e) for e in v) + ")"


def solve_region(topic, texts):
    """Solves one of the integrals 8 to 30. Returns (result lines, plot function)."""
    data = THIRTY[topic]
    g = Region(data, texts)
    text, kind = region_text(g), g.kind
    items = data["integrals"](g)
    split = []
    for *_, e, _ in items:                      # 5·π·u²  ->  5·π and u²
        c, rest = sp.sympify(e).as_independent(*PARAMS, as_Add=False)
        split.append((c, rest) if e != 0 else (sp.Integer(1), sp.Integer(0)))
    numeric_values = [region_integral(e, g.limits) for _, e in split]
    curl = None
    if data.get("curl") and g.F_text:
        X, Y, Z = sp.symbols("x y z", real=True)
        P, Q, R = g.F_text
        curl = [R.diff(Y) - Q.diff(Z), P.diff(Z) - R.diff(X), Q.diff(X) - P.diff(Y)]
    inner = [sp.Tuple(*limit) for limit in g.limits]
    # first the shorter forms of the vectors, then the integrals, which may be slow
    long = [*(g.F if g.F is not None else []), *(g.dS if kind == "surface" and g.F is not None else [])]
    done = calc(*[("simple", e, *inner) for e in long],
                *[("short", c) for c in curl or []],
                *[("region", e, *inner) for _, e in split], seconds=15)
    plain = [new if new is not None else old for new, old in zip(done, long)]
    done = done[len(long):]
    curl = curl and [new if new is not None else old for new, old in zip(done, curl)]
    done = done[len(curl or []):]

    lines = [topic, "", data["idea"], ""]
    if kind == "volume":
        lines += [f"dV = {text(g.dV)} · " + " ".join(f"d{s}" for s in g.letters)]
    else:
        lines += [f"r({', '.join(g.letters)}) = {vector_text(g.r, text)}"]
    lines += [f"{s} from {text(a)} to {text(b)}" for s, (_, a, b) in zip(g.letters, g.limits)]
    if g.f is not None:
        lines += [f"{data['scalar'][0]} = {text(g.f)}"]
    if g.F is not None:
        s = data["field"][0]
        where = {"path": "path", "surface": "surface"}[kind]
        shown_F = vector_text(plain[:3], text)
        lines += [f"{s} on the {where} = {shown_F}"] if len(shown_F) < 200 else []
    if kind == "path" and (g.F is not None or data.get("point")):
        lines += [f"dr = {vector_text(g.dr, text)} dt"]
    if kind == "surface" and g.F is not None:
        lines += [f"dS = {vector_text(plain[3:], text)} du dv"]
    lines.append("")

    signs, steps = {1: "∫", 2: "∬", 3: "∭"}[len(g.limits)], " ".join(
        f"d{s}" for s in reversed(g.letters))
    values = {}
    for k, ((name, symbol, formula, _, unit), (c, e)) in enumerate(zip(items, split)):
        value, error = numeric_values[k]
        scale = float(sp.N(c))
        exact, short = None, e
        if done[k] is not None:
            short, exact = done[k]
        if exact is not None and exact != sp.nan:
            number_ = complex(sp.N(exact, 20))
            if is_real(number_) and abs(number_.real - value) <= 10 * error + 1e-300:
                value, error = number_.real, 0
            else:
                exact = None
        else:
            exact = None
        values[symbol] = scale * value
        lines.append(f"{name}:")
        lines.append(f"{symbol} = {formula}")
        if e != 0:
            factor = "" if c == 1 else "-" if c == -1 else f"{scale:.6g}"
            body = text(short)
            if factor not in ("", "-"):
                body = factor if short == 1 else times(factor, body)
            elif short.is_Add or factor and body.startswith("-"):
                body = f"{factor}({body})"
            else:
                body = factor + body
            if len(body) < 160:
                lines.append(f"   = {signs} {body} {steps}")
        nice = ""
        if exact is not None:
            total = c * exact
            nice = text(total)
            plain = len(nice) > 24 or re.search(r"\d{5}", nice) or total.is_Integer or \
                total.is_Rational and nice == f"{float(total):.6g}"
            nice = "" if plain else nice + "  ≈  "
        lines.append(f"{symbol} = {nice}{unit_text(values[symbol], unit)}")
        if error * abs(scale) > 1e-6 * abs(values[symbol]) > 0:
            lines.append(f"   (possible error about {error * abs(scale):.1g})")
        lines.append("")
    if data.get("closed"):
        a, b = (np.array([float(real_f(p)(float(end))) for p in g.r])
                for end in g.limits[0][1:])
        if np.linalg.norm(a - b) > 1e-6 * max(1, np.linalg.norm(a)):
            lines += ["Note: this path is not closed, so it does not end where it starts.", ""]
    if curl:
        parts = [calc_text(p) for p in curl]
        if all(p == 0 for p in curl):
            lines += ["curl = (0, 0, 0) where the field is defined.",
                      "Without holes in that region, only the two ends of the path count.", ""]
        elif max(map(len, parts)) < 40:
            lines += [f"curl = ({', '.join(parts)}) is not zero:",
                      "the result depends on the path.", ""]
    extra = []
    if "more" in data:
        try:
            with np.errstate(all="ignore"):
                extra = data["more"](g.numbers, values)
        except ZeroDivisionError:
            pass
    extra = [row for row in extra if np.isfinite(row[3])]
    if extra:
        lines.append("Also:")
    for name, symbol, formula, value, unit in extra:
        lines += [f"{name}:", f"{symbol} = {formula} = {unit_text(value, unit)}"]
        values[symbol] = value
    title = f"{items[0][0]} = {unit_text(values[items[0][1]], items[0][4])}" \
        if not (extra and symbol.startswith("|")) else \
        f"{name} = {unit_text(value, unit)}"
    if "mark" in data and extra:
        title = "Center of mass (" + ", ".join(
            f"{0.0 + values[k]:.4g}" for k in data["mark"]) + ") m"
    if kind == "surface" and g.F is not None:
        lines += ["", "dS points along ru × rv. The opposite side changes the sign."]
    draw = {"path": draw_path, "surface": draw_patch, "volume": draw_body}[kind]
    return lines, lambda fig: draw(fig, data, g, items, split, values, title)


def draw_path(fig, data, g, items, split, values, title):
    """Above: the path and the field. Below: how the integral adds up."""
    a, b = (float(e) for e in g.limits[0][1:])
    ts = np.linspace(a, b, 2001)
    X, Y, Z = g.point(ts)
    F = None if g.F is None else [real_f(e, *PARAMS) for e in g.F]
    some = np.linspace(a, b, 17)[:-1] + (b - a) / 32
    here = g.point(some)
    arrows = None if F is None else np.array([f(*fill([some])) for f in F])
    flat = np.nanmax(np.abs(Z)) == 0 and not data.get("point") and (
        arrows is None or np.nanmax(np.abs(np.nan_to_num(arrows[2]))) == 0)
    rows = fig.add_gridspec(2, 1, height_ratios=(2.2, 1))
    ax = fig.add_subplot(rows[0], projection=None if flat else "3d")
    size = max(np.ptp(X), np.ptp(Y), np.ptp(Z)) or 1
    line = (X, Y) if flat else (X, Y, Z)
    ax.plot(*line, color=BLUE, lw=2.5, label="Path")
    for k, color, name in ((0, GREEN, "Start"), (-1, RED, "End")):
        ax.plot(*[[p[k]] for p in line], "o", color=color, ms=7, label=name, zorder=5)
    if arrows is not None:
        letter = data["field"][0]
        long = np.sqrt(np.sum(arrows ** 2, axis=0))
        scale = 0.22 * size / (np.nanmax(long) or 1)
        tips = np.nan_to_num(arrows * scale)
        if flat:
            ax.quiver(*here[:2], *tips[:2], angles="xy", scale_units="xy", scale=1,
                      color=ORANGE, width=0.005, zorder=4, label=f"Field {letter}")
            ends = [np.append(p, p + d) for p, d in zip(here[:2], tips[:2])]
            ax.plot(*ends, alpha=0)             # so that the arrows fit in the plot
        else:
            ax.quiver(*here, *tips, color=ORANGE, lw=1.3, label=f"Field {letter}")
    if data.get("point"):
        P = [float(g["p" + s]) for s in "xyz"]
        ax.plot(*[[p] for p in P], "o", color=ORANGE, ms=7, label="Point P")
        B = np.array([values["B" + s] for s in "xyz"])
        if np.linalg.norm(B):
            ax.quiver(*P, *(B / np.linalg.norm(B) * 0.4 * size), color=ORANGE, lw=2)
    if flat:
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="#555", lw=0.8), ax.axvline(0, color="#555", lw=0.8)
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    else:
        points = [X, Y, Z]
        if data.get("point"):
            points = [np.append(p, q) for p, q in zip(points, P)]
        same_scale(ax, points)
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.08, 0.5))
    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=11)

    low = fig.add_subplot(rows[1])
    best = max(range(len(items)), key=lambda k: (abs(values[items[k][1]]) if
                                                 items[k][4] == items[0][4] else -1))
    c, e = split[best]
    middle = np.nan_to_num(real_f(e, *PARAMS)(*fill([(ts[1:] + ts[:-1]) / 2]))) * float(sp.N(c))
    total = np.append(0, np.cumsum(middle * np.diff(ts)))
    low.plot(ts, total, color=ORANGE, lw=2.5)
    low.plot(b, total[-1], "o", color=RED, ms=7)
    low.set_title("The integral adds up along the path", fontsize=10)
    low.set_xlabel("t"), low.set_ylabel(f"{items[best][1]} so far ({items[best][4]})")
    low.axhline(0, color="#555", lw=0.8)
    low.grid(True, alpha=0.3)


def same_scale(ax, points):
    """One scale for the three axes, so that a sphere looks like a sphere."""
    mid = [(np.nanmax(p) + np.nanmin(p)) / 2 for p in points]
    half = max(np.nanmax(p) - np.nanmin(p) for p in points) / 2 or 1
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_zlabel("z (m)")
    ax.tick_params(labelsize=8)


def color_scale(fig, ax, arrays, label):
    """Colors for the values, with a scale beside the plot."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    vals = np.concatenate([np.ravel(v) for v in arrays])
    vals = vals[np.isfinite(vals)]
    low, high = np.percentile(vals, [1, 99]) if vals.size else (0, 1)
    same = high - low < 1e-9 * max(abs(low), abs(high), 1e-300)     # one value everywhere
    if same:
        pad = abs(high) * 0.5 or 1
        low, high = low - pad, high + pad
    shade = ScalarMappable(Normalize(low, high), colormaps["viridis"])
    if same:
        ax.text2D(0.5, -0.1, f"{label}:  {high - pad:.6g} everywhere",
                  transform=ax.transAxes, ha="center", fontsize=9)
    else:
        fig.colorbar(shade, ax=ax, shrink=0.6, pad=0.12, label=label)
    return shade, same


def draw_patch(fig, data, g, items, split, values, title):
    """The surface, colored by what is integrated, and the field through it."""
    s, w = np.meshgrid(np.linspace(0, 1, 49), np.linspace(0, 1, 49), indexing="ij")

    def place(s, w):
        _, a, b = g.limits[0]
        u = float(a) + s * (float(b) - float(a))
        low, high = (real_f(e, *PARAMS)(*fill([u])) for e in g.limits[1][1:])
        return u, low + w * (high - low)
    u, v = place(s, w)
    ax = fig.add_subplot(projection="3d")
    points = g.point(u, v)
    normal = [real_f(e, *PARAMS) for e in g.dS]
    if g.F is not None:                             # the part of the field along the normal
        near = place(np.clip(s, 1e-4, 1 - 1e-4), w)
        N = np.array([n(*fill(near)) for n in normal])
        F = np.array([real_f(e, *PARAMS)(*fill(near)) for e in g.F])
        with np.errstate(all="ignore"):
            color = np.sum(N * F, axis=0) / np.sqrt(np.sum(N ** 2, axis=0))
        label = f"{data['field'][0]} through the surface ({data['field'][2]})"
    elif g.f is not None:
        color = real_f(g.f, *PARAMS)(*fill([u, v]))
        label = data["scalar"][1]
    else:
        color, label = points[2], "Height z (m)"
    shade, same = color_scale(fig, ax, [color], label)
    ax.plot_surface(*points, facecolors=shade.to_rgba(color), rcount=49, ccount=49,
                    linewidth=0, alpha=0.85, shade=bool(same))
    size = max(np.ptp(p) for p in points)
    s, w = np.meshgrid((np.arange(6) + 0.5) / 6, (np.arange(8) + 0.5) / 8, indexing="ij")
    spots = place(s, w)
    push = g.F if g.F is not None else g.f * g.dS / g.dA if items[0][1] == "Fx" else None
    if push is not None:
        arrows = np.nan_to_num([real_f(e, *PARAMS)(*fill(spots)) for e in push])
        longest = np.sqrt(np.sum(arrows ** 2, axis=0)).max() or 1
        ax.quiver(*[p.ravel() for p in g.point(*spots)],
                  *[(p * 0.25 * size / longest).ravel() for p in arrows], color=RED, lw=1.1)
        ax.plot([], [], color=RED, label="Field " + data["field"][0] if g.F is not None
                else "Push of the pressure")
        ax.legend(loc="upper right", fontsize=9)
    same_scale(ax, points)
    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)")
    ax.set_title(title, fontsize=11)


def draw_body(fig, data, g, items, split, values, title):
    """The faces of the body. A round body is cut open to show the inside."""
    turn = {"rθz": 1, "rθφ": 2}.get(g.letters)
    _, a, b = g.limits[0]
    a = float(a)
    b = 4 * a or 3.0 if b == sp.oo else float(b)

    def place(s):
        """Three numbers from 0 to 1 become the parameters."""
        out = [a + s[0] * (b - a)]
        for _, low, high in g.limits[1:]:
            low, high = (real_f(e, *PARAMS)(*fill(out)) for e in (low, high))
            out.append(low + s[len(out)] * (high - low))
        return out
    whole = False
    if turn:
        middle = [np.full((1, 1), 0.5)] * 3
        ends = [place([np.full((1, 1), end) if k == turn else m
                       for k, m in enumerate(middle)])[turn] for end in (0.0, 1.0)]
        whole = (ends[1] - ends[0]).item() > 2 * np.pi - 1e-6
    n, faces = 33, []
    p, q = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    for fixed in range(3):
        for end in (0.0, 1.0):
            s = [p, q]
            s.insert(fixed, np.full_like(p, end))
            if whole:
                s[turn] = s[turn] * 0.75                # leave out one quarter
            params = place(s)
            points = np.array(g.point(*params))
            sides = (np.ptp(points.reshape(3, -1), axis=1)).max()
            if sides == 0:
                continue
            shown = g.f if g.f is not None else g.r[2]
            faces.append((points, real_f(shown, *PARAMS)(*fill(params))))
    ax = fig.add_subplot(projection="3d")
    shade, same = color_scale(fig, ax, [c for _, c in faces],
                        data["scalar"][1] if "scalar" in data else "Height z (m)")
    # all faces in one collection, so that the near ones hide the far ones
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    patches, colors = [], []
    for points, color in faces:
        X = np.moveaxis(points, 0, -1)
        cells = np.stack([X[:-1, :-1], X[1:, :-1], X[1:, 1:], X[:-1, 1:]], axis=2)
        with np.errstate(all="ignore"):
            mean = np.nanmean([color[:-1, :-1], color[1:, 1:]], axis=0)
        patches.append(cells.reshape(-1, 4, 3))
        colors.append(shade.to_rgba(mean).reshape(-1, 4))
    patches, colors = np.concatenate(patches), np.concatenate(colors)
    good = np.isfinite(patches).all(axis=(1, 2))
    # light from one side, so that the edges can be seen
    normal = np.cross(patches[:, 2] - patches[:, 0], patches[:, 3] - patches[:, 1])
    size = np.linalg.norm(normal, axis=1)
    good &= size > 0
    light = np.abs(normal @ np.array([0.25, 0.45, 0.86])) / np.where(size > 0, size, 1)
    colors[:, :3] *= (0.68 + 0.32 * light)[:, None]
    ax.add_collection3d(Poly3DCollection(patches[good], facecolors=colors[good],
                                         edgecolors=colors[good], linewidths=0.3))
    if whole:
        ax.view_init(elev=28, azim=-45)
    points = [np.concatenate([f[k].ravel() for f, _ in faces]) for k in range(3)]
    if "mark" in data and all(k in values for k in data["mark"]):
        spot = [values[k] for k in data["mark"]]
        ax.plot(*[[c] for c in spot], "o", color=RED, ms=9, zorder=10,
                label="Center of mass")
        ax.legend(loc="upper right", fontsize=9)
        ax.computed_zorder = False
    same_scale(ax, points)
    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)")
    note = "\n(drawn with one quarter cut away)" if whole else ""
    ax.set_title(title + note, fontsize=11)


def solve_physical(topic, texts):
    """Sends a topic of the Physics tab to the right solver."""
    return (solve_region if topic in THIRTY and "kind" in THIRTY[topic]
            else solve_physics)(topic, texts)


def physical_boxes(topic):
    data = THIRTY.get(topic) or PHYSICS[topic]
    return field_boxes(data) if "kind" in data else data["boxes"]


# ---------------------------------------------------------------------------
# Section 12: Matrices
# ---------------------------------------------------------------------------
# A tested matrix m has:  m.a = the numbers (40 digits),  m.n = number of rows,
# m.square, m.real, m.diagonalizable (True, False or None = unknown)
MATRIX_DIGITS, MAX_SIZE = 40, 8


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
    import mpmath
    values = mpmath.eighe(mpmath.matrix(m.a.tolist()), eigvals_only=True)
    limit = 1e-25 * (1 + max(abs(v) for v in values))
    return {0 if abs(v) < limit else 1 if v > 0 else -1 for v in values}


def determinant(m):
    import mpmath
    return mpmath.det(mpmath.matrix(m.a.tolist()))


def invertible(m):
    import mpmath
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


def leading(m):
    """The column of the first nonzero element in each row (or None)."""
    return [next((c for c, v in enumerate(row) if abs(v) > 1e-25), None) for row in m.a]


def echelon(m, reduced=False):
    places = leading(m)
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
                     lambda m: orthogonal(m) and m.n > 1 and abs(determinant(m) - 1) < 1e-25,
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


def read_matrix(text):
    """
    One row per line, with spaces or commas between the elements.
    Also accepts  1 2; 3 4  and  [[1, 2], [3, 4]]
    """
    text = text.replace("π", "pi").replace("\u060c", ",")
    text = re.sub(r"√\s*(\d+)", r"sqrt(\1)", text).replace("√", "sqrt")
    text = re.sub(r"\]\s*,?\s*\[|;", "\n", normalize(text))
    rows = []
    for line in re.sub(r"[\[\]{}]", " ", text).strip().split("\n"):
        line = line.strip().strip(",")
        if not line:
            continue
        depth, out = 0, ""                      # no split inside brackets
        for ch in line:
            depth += (ch == "(") - (ch == ")")
            out += "" if ch == " " and depth > 0 else ch
        parts = out.split(",") if "," in out else out.split()
        row = []
        for part in parts:
            if part.strip() in ("", "+", "-", "*", "/"):
                raise UserError("Put one space between two elements and no space inside "
                                "an element, such as 1+2i\nor use commas: 1 + 2i, 3")
            part = re.sub(r"^\s*([+-]?[\d.]+)[eE]([+-]?\d+)\s*$", r"\1*10^(\2)", part)  # 1e3
            value = parse_side(part)
            if value.free_symbols:
                raise UserError(f"'{part.strip()}' is not a number.")
            row.append(value)
        rows.append(row)
    if not rows:
        raise UserError("Type a matrix: one row per line, such as\n1 2\n3 4")
    if len({len(row) for row in rows}) > 1:
        raise UserError("Every row needs the same number of elements. Now the rows have:  "
                        + ", ".join(str(len(row)) for row in rows))
    if max(len(rows), len(rows[0])) > MAX_SIZE:
        raise UserError(f"The largest size is {MAX_SIZE} × {MAX_SIZE}.")
    return sp.ImmutableMatrix(rows)


def matrix_rows(M, width=40):
    """The matrix as lines of text, with straight columns."""
    exact = [[trig_text(e) for e in M.row(r)] for r in range(M.rows)]
    short = [[short_number(e) for e in M.row(r)] for r in range(M.rows)]
    for table in (short,) if M.has(sp.Float) else (exact, short):
        wide = [max(len(row[c]) for row in table) for c in range(M.cols)]
        lines = ["[ " + "  ".join(v.rjust(w) for v, w in zip(row, wide)) + " ]"
                 for row in table]
        if len(lines[0]) <= width and max(wide) <= 16:
            return lines
    out, start = [], 0                          # too wide: show a few columns at a time
    while len(lines[0]) > width and start < M.cols:
        end = start + 1
        while end < M.cols and sum(wide[start:end + 1]) + 2 * (end - start) + 4 <= width:
            end += 1
        out.append(f"columns {start + 1} to {end}:" if end - start > 1 else f"column {end}:")
        out += ["[ " + "  ".join(v.rjust(w) for v, w in zip(row[start:end], wide[start:end]))
                + " ]" for row in table]
        start = end
    return out or lines


def short_number(e):
    c = complex(sp.N(e))
    re_, im = (0.0 if abs(v) < 1e-12 else v for v in (c.real, c.imag))
    if im == 0:
        return f"{re_:.4g}"
    return (f"{re_:.3g}" if re_ else "") + (f"{im:+.3g}" if re_ else f"{im:.3g}") + "i"


class TestedMatrix:
    def __init__(self, M, diagonalizable):
        import mpmath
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
    import mpmath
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


def matrix_value(e):
    """Exact and decimal value; only the decimal one if the exact one is long."""
    e = sp.sympify(e)
    value = number(sp.N(e, 20))
    text = trig_text(e)
    return value if text == value or len(text) > 22 or e.has(sp.Float) else \
        f"{text}  ≈  {value}"


def draw_cells(ax, M, real, title, scale=1):
    """The elements of one matrix as colored cells."""
    numbers = np.array(M.evalf(), complex)
    shown = numbers.real if real else np.abs(numbers)
    big = np.abs(shown).max() or 1
    ax.imshow(shown, cmap="RdBu", vmin=-big * 1.6, vmax=big * 1.6)
    most = max(M.shape)
    size = max(9 if scale == 1 else 6, (20 - 1.6 * most) * scale)
    for (r, c), _ in np.ndenumerate(shown):
        if most > 8 and scale < 1:
            break                                   # too small to read
        text = trig_text(M[r, c])
        text = text if len(text) < 9 and not M[r, c].has(sp.Float) else short_number(M[r, c])
        ax.text(c, r, text, ha="center", va="center", fontsize=size * min(1, 9 / len(text)),
                fontweight="bold" if r == c and M.rows == M.cols else "normal")
    full = scale == 1 and M.cols < 6
    ax.set_xticks(range(M.cols), [f"column {c + 1}" if full else c + 1 for c in range(M.cols)],
                  fontsize=10 * scale)
    ax.set_yticks(range(M.rows), [f"row {r + 1}" if scale == 1 else r + 1
                                  for r in range(M.rows)], fontsize=10 * scale)
    ax.set_xticks(np.arange(M.cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(M.rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=3 if most < 9 else 1)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=11)


def draw_matrix(fig, M, real, title):
    """The elements as colored cells; for a real 2×2 matrix also what it does."""
    numbers = np.array(M.evalf(), complex)
    moves = real and M.shape == (2, 2)
    axes = np.atleast_1d(fig.subplots(2 if moves else 1, 1))
    draw_cells(axes[0], M, real, title + "\n" + (
        "blue = positive, red = negative" if real else "color = size of the complex number"))
    if not moves:
        return
    ax = axes[1]
    square = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)
    image = numbers.real @ square
    ax.fill(*square, color=BLUE, alpha=0.2)
    ax.plot(*square, color=BLUE, lw=1.5, label="Unit square")
    ax.fill(*image, color=ORANGE, alpha=0.25)
    ax.plot(*image, color=ORANGE, lw=2, label="After A")
    for k, color, name in ((0, RED, "A·(1, 0)"), (1, GREEN, "A·(0, 1)")):
        ax.annotate("", numbers.real[:, k], (0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
        ax.plot([], [], color=color, label=name)
    area = abs(np.linalg.det(numbers.real))
    ax.set_title(f"What A does to the unit square: area = |det(A)| = {area:.6g}", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.12)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="#555", lw=0.8), ax.axvline(0, color="#555", lw=0.8)
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))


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


def exact_minors(A):
    minors = sp.Matrix(A.rows, A.cols, lambda i, j: A.minor(i, j) if A.rows > 1 else 1)
    return tidy_all(minors)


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
    "m_minors": exact_minors,
    "m_lu": exact_lu,
    "m_qr": lambda A: sp.Tuple(*[tidy_all(M) for M in A.QRdecomposition()]),
    "m_cholesky": lambda A: tidy_all(A.cholesky()),
    "m_pinv": lambda A: tidy_all(A.pinv()),
    "m_exp": lambda A: tidy_all(A.exp()),
    "m_spaces": exact_spaces,
    "m_system": exact_system,
}


# ----- operations: helpers ----------------------------------------------------
def plain(M):
    """The matrix as a numpy array."""
    return np.array(M.evalf(20), complex)


def decimals(array):
    """A numpy array as a matrix of decimal numbers, without tiny rounding errors."""
    array = np.atleast_2d(np.asarray(array, complex))
    tiny = 1e-12 * max(1, np.abs(array).max())

    def clean(v):
        re_, im = (0 if abs(p) < tiny else sp.Float(float(p), 15) for p in (v.real, v.imag))
        return re_ + im * sp.I
    return sp.ImmutableMatrix(*array.shape, [clean(v) for v in array.ravel()])


def to_decimals(result):
    if isinstance(result, sp.MatrixBase):
        return decimals(plain(result)) if result.rows and result.cols else result
    if isinstance(result, sp.Tuple):
        return sp.Tuple(*[to_decimals(r) for r in result])
    return result if result.is_Integer or not result.is_number else sp.N(result, 15)


def exact(job, *args, seconds=12):
    """
    The exact result of one of the MATRIX_JOBS. If the roots make it too slow, the
    same work is done again with fractions very close to the elements.
    """
    result = calc((job, *args), seconds=seconds)[0]
    if result is not None:
        return result
    matrices = [a for a in args if isinstance(a, sp.MatrixBase)]
    for M in matrices:                              # close to singular: not safe
        sizes = np.linalg.svd(plain(M), compute_uv=False)
        if sizes[-1] < 1e-7 * sizes[0]:
            raise UserError("The exact calculation takes too long for this matrix.\n"
                            "Try simpler elements.")
    close = [a.applyfunc(lambda e: sum(
        sp.Rational(str(sp.N(p, 16))) * u for p, u in zip(e.as_real_imag(), (1, sp.I))))
        if isinstance(a, sp.MatrixBase) else a for a in args]
    result = calc((job, *close), seconds=seconds)[0]
    if result is None:
        raise UserError("This matrix takes too long to compute. Try simpler elements.")
    return to_decimals(result)


def same(X, Y):
    X, Y = (plain(M) if isinstance(M, sp.MatrixBase) else np.asarray(M) for M in (X, Y))
    return X.shape == Y.shape and np.allclose(X, Y, rtol=1e-7,
                                              atol=1e-8 * max(1, np.abs(Y).max(initial=0)))


def check(text, X, Y):
    return ["", f"Check:  {text} " + ("✓" if same(X, Y) else "✗")]


def matrix_size(M):
    return f"{M.rows}×{M.cols}"


def block(name, M):
    return ["", f"{name} ="] + matrix_rows(M)


def term(e):
    """An element inside a longer line, in brackets if it needs them."""
    text = trig_text(e)
    return f"({text})" if text.startswith("-") or " " in text else text


def need_square(M, name="A", why="This operation"):
    if M.rows != M.cols:
        raise UserError(f"{why} needs a square matrix.\nNow {name} is {matrix_size(M)}.")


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
             f"Size: ({matrix_size(P)})·({matrix_size(Q)}) = {matrix_size(C)}"] + block(f"{p}·{q}", C)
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
    return lines, [], arrows([("A", None, a, BLUE), ("B", None, b, ORANGE),
                              ("A × B", None, list(C), GREEN)],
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
    ax.plot(t, np.polyval(c, t), color=BLUE, lw=2)
    ax.plot(real, 0 * real, "o", color=RED, ms=8)
    for v in real:
        ax.annotate(f"{v:.4g}", (v, 0), (6, 8), textcoords="offset points", color=RED)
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
    ax.plot(*circle, color=BLUE, lw=1.5, label="Unit circle")
    ax.plot(*image, color=ORANGE, lw=2, label="After A")
    colors, kept = [RED, GREEN], 0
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


# ---------------------------------------------------------------------------
# Section 13: Statistics and probability
# ---------------------------------------------------------------------------
# The topics of Sections 13 to 15 all work in the same way. Each function gets
# the typed texts, such as {"n": "10"}, and returns the lines and a plot.
def read_num(text, label, default=None):
    """A real number. Also accepts 1e-6."""
    text = re.sub(r"^\s*([+-]?[\d.]+)[eE]([+-]?\d+)\s*$", r"\1*10^(\2)", normalize(text or ""))
    return float(read_point(text, label, default))


def read_between(text, label, low, high, default=None):
    """A number between low and high, without the ends."""
    value = read_num(text, label, default)
    if not low < value < high:
        raise UserError(f"{label} must be greater than {number(low)}" + (
            "." if high == np.inf else f" and smaller than {number(high)}."))
    return value


def read_list(text, label="The data", least=1):
    """Numbers with spaces or commas between them."""
    parts = re.split(r"[\s,;]+", normalize(text or "").replace("\u060c", ",").strip(" ,;[]()"))
    out = []
    for part in parts:
        if part:
            try:
                out.append(float(part))
            except ValueError:
                out.append(read_num(part, f"'{part}'"))
    if len(out) < least or not np.isfinite(out).all():
        raise UserError(f"{label} needs at least {least} number" + "s" * (least > 1)
                        + ", such as\n4 8 6 5 3")
    return np.array(out)


def read_groups(text, least=2):
    """Lists with ; between them."""
    groups = [g for g in normalize(text or "").split(";") if g.strip()]
    if len(groups) < 2:
        raise UserError("Put ; between the groups, such as\n4 5 6; 7 8 9")
    return [read_list(g, f"Group {k}", least) for k, g in enumerate(groups, 1)]


def same_length(xs, ys):
    if len(xs) != len(ys):
        raise UserError("Both lists need the same number of values.\n"
                        f"Now they have {len(xs)} and {len(ys)}.")


def signed(v):
    """A number for the middle of a formula: negative ones in brackets."""
    return f"({number(v)})" if number(v).startswith("-") else number(v)


def sum_text(values, write=signed):
    """a + b + c, or a + b + ... + z if there are many."""
    values = list(values)
    if len(values) > 7:
        return " + ".join([write(v) for v in values[:3]] + ["..."] + [write(values[-1])])
    return " + ".join(write(v) for v in values)


def table(heads, rows, most=6):
    """Straight columns. A long table shows its first and last rows."""
    if len(rows) > 24:
        rows = rows[:18] + [["..."] * len(heads)] + rows[-4:]

    def cell(v):
        if isinstance(v, str):
            return v
        return str(v) if isinstance(v, (int, np.integer)) else digits_text(v + 0.0, most)
    text = [list(heads)] + [[cell(v) for v in row] for row in rows]
    wide = [max(len(row[c]) for row in text) for c in range(len(heads))]
    return ["  ".join(v.rjust(w) for v, w in zip(row, wide)) for row in text]


def plain_axes(fig, xlabel="", ylabel="", title=""):
    ax = fig.add_subplot(111)
    ax.grid(True, alpha=0.3)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, fontsize=11)
    return ax


# ----- data --------------------------------------------------------------------
def st_describe(t):
    v = np.sort(read_list(t["data"]))
    n, mean = len(v), v.mean()
    squares = ((v - mean) ** 2).sum()
    values, counts = np.unique(v, return_counts=True)
    top = values[counts == counts.max()]
    q1, median, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    far = v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)]
    lines = [f"Sorted: {', '.join(number(a) for a in v[:30])}" + (" ..." if n > 30 else ""),
             f"n = {n}", "", "Mean = sum / n", f"  = ({sum_text(v)}) / {n}",
             f"  = {number(v.sum())} / {n} = {number(mean)}", "",
             "Median = the middle value" if n % 2 else "Median = average of the two middle values",
             f"  = {number(median)}",
             "Mode = " + ("none, every value appears equally often" if counts.max() == 1 or
                          (len(top) == len(values) and len(top) > 1) else
                          f"{', '.join(number(a) for a in top)}  ({counts.max()} times)"), "",
             "Sum of (x - mean)²", f"  = {number(squares)}",
             f"Population variance = {number(squares)}/{n}", f"  σ² = {number(squares / n)}",
             f"  σ = {number(np.sqrt(squares / n))}"]
    if n > 1:
        s = np.sqrt(squares / (n - 1))
        lines += [f"Sample variance = {number(squares)}/{n - 1}", f"  s² = {number(s * s)}",
                  f"  s = {number(s)}", f"Standard error s/√n = {number(s / np.sqrt(n))}"]
        if n > 2 and s > 1e-12 * max(1, abs(mean)):
            skew = n / ((n - 1) * (n - 2)) * (((v - mean) / s) ** 3).sum()
            lines.append(f"Skewness = {number(skew)}")
        if mean:
            lines.append(f"Coefficient of variation = {number(100 * s / abs(mean))}%")
    lines += ["", f"Minimum = {number(v[0])}", f"Q1 = {number(q1)}", f"Q2 = {number(median)}",
              f"Q3 = {number(q3)}", f"Maximum = {number(v[-1])}",
              f"Range = {number(v[-1] - v[0])}", f"IQR = Q3 - Q1 = {number(iqr)}",
              "Outliers (more than 1.5·IQR away): " + (", ".join(map(number, far)) or "none")]

    def plot(fig):
        a, b = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
        a.hist(v, bins=min(30, max(5, int(np.ceil(np.log2(n) + 1)))), color=BLUE, alpha=0.6,
               edgecolor="white")
        a.axvline(mean, color=RED, lw=2, label=f"Mean = {mean:.5g}")
        a.axvline(median, color=GREEN, lw=2, ls="--", label=f"Median = {median:.5g}")
        a.set(ylabel="How many values")
        a.legend(fontsize=9)
        a.set_title("Histogram and box plot", fontsize=11)
        b.boxplot(v, orientation="horizontal", widths=0.5, patch_artist=True,
                  boxprops=dict(facecolor="#cfe0f2"), medianprops=dict(color=GREEN, lw=2))
        b.set(yticks=[], xlabel="Value")
        a.grid(True, alpha=0.3), b.grid(True, alpha=0.3)
    return lines, plot


def st_frequency(t):
    v = read_list(t["data"])
    values, counts = np.unique(v, return_counts=True)
    if len(values) > 40:
        raise UserError("There are more than 40 different values. Use 'Describe data'.")
    share = counts / len(v)
    lines = [f"n = {len(v)}", "Relative = count / n", ""]
    lines += table(["value", "count", "relative", "cumulative"],
                   [[a, int(c), p, q] for a, c, p, q in
                    zip(values, counts, share, np.cumsum(share))], 4)

    def plot(fig):
        ax = plain_axes(fig, "Value", "Count", "Frequency of each value")
        ax.bar([number(a) for a in values], counts, color=BLUE, alpha=0.75)
    return lines, plot


def st_regression(t):
    from scipy import stats
    xs, ys = read_list(t["data"], "x", 2), read_list(t["data2"], "y", 2)
    same_length(xs, ys)
    n, mx, my = len(xs), xs.mean(), ys.mean()
    sxx, syy = ((xs - mx) ** 2).sum(), ((ys - my) ** 2).sum()
    sxy = ((xs - mx) * (ys - my)).sum()
    if sxx == 0:
        raise UserError("All the x values are equal, so there is no line y = a + b·x.")
    b = sxy / sxx
    a = my - b * mx
    lines = [f"n = {n}", f"Mean of x = {number(mx)}", f"Mean of y = {number(my)}", "",
             f"Sxx = Σ(x - mean x)² = {number(sxx)}", f"Syy = Σ(y - mean y)² = {number(syy)}",
             "Sxy = Σ(x - mean x)·(y - mean y)", f"  = {number(sxy)}", "",
             "Slope: b = Sxy / Sxx", f"  = {number(sxy)} / {number(sxx)} = {number(b)}",
             "Intercept: a = mean y - b·mean x", f"  = {number(my)} - {signed(b)}·{signed(mx)}"
             f" = {number(a)}", "", "Regression line:", f"y = {line_text(a, b)}", ""]
    if syy > 0:
        r = sxy / np.sqrt(sxx * syy)
        strong = "strong" if abs(r) > 0.7 else "medium" if abs(r) > 0.4 else "weak"
        lines += ["Correlation: r = Sxy / √(Sxx·Syy)", f"  = {number(r)}",
                  f"  ({strong}{', positive' if r > 0 else ', negative' if r < 0 else ''})",
                  f"r² = {number(r * r)}",
                  f"The line explains {100 * r * r:.4g}% of the changes in y."]
        if n > 2 and abs(r) < 1 - 1e-12:
            lines.append(f"p-value of the slope = {stats.linregress(xs, ys).pvalue:.4g}")
    if t.get("x", "").strip():
        at = read_num(t["x"], "x")
        lines += ["", f"Prediction for x = {number(at)}:", f"y = {number(a + b * at)}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "y", f"y = {line_text(a, b, 4)}")
        u = np.array([xs.min(), xs.max()])
        ax.vlines(xs, ys, a + b * xs, color="#999", lw=1, label="Errors")
        ax.plot(u, a + b * u, color=RED, lw=2, label="Regression line")
        ax.plot(xs, ys, "o", color=BLUE, label="Data")
        if t.get("x", "").strip():
            ax.plot(at, a + b * at, "D", color=GREEN, ms=8, label="Prediction")
        ax.legend(fontsize=9)
    return lines, plot


def line_text(a, b, digits=8):
    a, size = digits_text(a, digits), digits_text(abs(b), digits)
    return f"{a} {'-' if b < 0 else '+'} {size}·x"


# ----- probability ---------------------------------------------------------------
def st_counting(t):
    n, r = read_count(t["n"], "n", None, 0, 500), read_count(t["r"], "r", None, 0, 500)
    f = sp.factorial

    def big(v):
        return str(v) if v < 10 ** 24 else f"{float(v):.6e}" if v < 10 ** 300 else \
            f"a number with {len(str(v))} digits"
    lines = [f"n = {n} things,  choose r = {r}", "", "Factorial: n! = 1·2·3·...·n",
             f"{n}! = {big(f(n))}", ""]
    if r <= n:
        P, C = f(n) / f(n - r), sp.binomial(n, r)
        lines += ["Permutations (order matters):", "nPr = n! / (n - r)!",
                  f"  = {n}! / {n - r}!", f"  = {big(P)}", "",
                  "Combinations (order does not matter):", "nCr = n! / (r!·(n - r)!)",
                  f"  = {n}! / ({r}!·{n - r}!)", f"  = {big(C)}", ""]
    else:
        lines += ["r is larger than n: without repetition there are 0 ways.", ""]
    lines += ["With repetition, order matters:", f"n^r = {n}^{r} = {big(sp.Integer(n) ** r)}", "",
              "With repetition, order does not matter:", "(n + r - 1)C(r)",
              f"  = {big(sp.binomial(n + r - 1, r) if n + r else sp.Integer(1))}"]

    def plot(fig):
        ax = plain_axes(fig, "r", f"{n}Cr", f"Combinations of {n} things")
        k = np.arange(min(n, 60) + 1)
        heights = np.array([float(sp.log(sp.binomial(n, int(j)), 10)) for j in k])
        small = heights.max() < 15
        ax.bar(k, 10 ** heights if small else heights,
               color=[RED if j == r else BLUE for j in k], alpha=0.75)
        if not small:
            ax.set_ylabel(f"Digits of {n}Cr (log₁₀)")
    return lines, plot


def read_probability(text, label):
    p = read_num(text, label)
    if not 0 <= p <= 1:
        raise UserError(f"{label} is a probability: it must be from 0 to 1.")
    return p


def st_events(t):
    a, b = read_probability(t["A"], "P(A)"), read_probability(t["B"], "P(B)")
    both = read_probability(t["AB"], "P(A and B)")
    if both > min(a, b) + 1e-12 or a + b - both > 1 + 1e-12:
        raise UserError("These probabilities are not possible together.\n"
                        f"P(A and B) must be from {number(max(0, a + b - 1))} "
                        f"to {number(min(a, b))}.")
    lines = ["P(not A) = 1 - P(A)", f"  = {number(1 - a)}", "P(not B) = 1 - P(B)",
             f"  = {number(1 - b)}", "", "P(A or B) = P(A) + P(B) - P(A and B)",
             f"  = {number(a)} + {number(b)} - {number(both)}", f"  = {number(a + b - both)}", "",
             f"P(only A) = {number(a - both)}", f"P(only B) = {number(b - both)}",
             f"P(neither) = {number(1 - a - b + both)}", ""]
    if b:
        lines += ["P(A given B) = P(A and B) / P(B)", f"  = {number(both / b)}"]
    if a:
        lines += ["P(B given A) = P(A and B) / P(A)", f"  = {number(both / a)}"]
    free = abs(both - a * b) < 1e-9
    lines += ["", f"P(A)·P(B) = {number(a * b)}",
              "This equals P(A and B): A and B are independent." if free else
              "This is not P(A and B): A and B are dependent."]
    if both == 0:
        lines.append("They never happen together (mutually exclusive).")

    def plot(fig):
        from matplotlib.patches import Circle
        ax = fig.add_subplot(111)
        for x0, color, name in ((-0.55, BLUE, "A"), (0.55, ORANGE, "B")):
            ax.add_patch(Circle((x0, 0), 1, color=color, alpha=0.35))
            ax.text(1.7 * x0, 1.05, name, fontsize=16, ha="center", color=color)
        for x0, v in ((-1, a - both), (0, both), (1, b - both)):
            ax.text(x0, 0, f"{v:.4g}", ha="center", va="center", fontsize=13)
        ax.text(1.7, -1.25, f"neither: {1 - a - b + both:.4g}", ha="right", fontsize=11)
        ax.set(xlim=(-1.8, 1.8), ylim=(-1.4, 1.4), aspect="equal")
        ax.set_title("Venn diagram (areas are not to scale)", fontsize=11)
        ax.axis("off")
    return lines, plot


def st_bayes(t):
    a = read_probability(t["A"], "P(A)")
    yes, no = read_probability(t["p"], "P(B given A)"), read_probability(t["q"],
                                                                        "P(B given not A)")
    total = a * yes + (1 - a) * no
    lines = ["Total probability:", "P(B) = P(A)·P(B|A) + P(not A)·P(B|not A)",
             f"  = {number(a)}·{number(yes)} + {number(1 - a)}·{number(no)}",
             f"  = {number(total)}", "", "Bayes: P(A|B) = P(A)·P(B|A) / P(B)"]
    if total:
        lines += [f"  = {number(a * yes)} / {number(total)}", f"  = {number(a * yes / total)}"]
    else:
        lines.append("  is undefined, because P(B) = 0")
    if total < 1:
        lines += ["", "P(A|not B) = P(A)·P(not B|A) / P(not B)",
                  f"  = {number(a * (1 - yes) / (1 - total))}"]
    lines += ["", "Read P(A|B) as: the probability of A, if B happened."]

    def plot(fig):
        ax = plain_axes(fig, "", "Probability", "Before and after we know that B happened")
        after = a * yes / total if total else 0
        bars = ax.bar(["P(A)", "P(A|B)"], [a, after], color=[BLUE, RED], alpha=0.75)
        ax.bar_label(bars, fmt="%.4g")
        ax.set_ylim(0, 1.05)
    return lines, plot


def st_expected(t):
    xs, ps = read_list(t["data"], "x"), read_list(t["data2"], "The probabilities")
    same_length(xs, ps)
    if (ps < 0).any() or abs(ps.sum() - 1) > 1e-6:
        raise UserError("The probabilities must be 0 or more and add up to 1.\n"
                        f"Now the sum is {number(ps.sum())}.")
    mean, square = (xs * ps).sum(), (xs ** 2 * ps).sum()
    pairs = list(zip(xs, ps))
    var = max(square - mean ** 2, 0)
    lines = ["Expected value: E(X) = Σ x·p",
             "  = " + sum_text(pairs, lambda q: f"{signed(q[0])}·{number(q[1])}"),
             f"  = {number(mean)}", "", "E(X²) = Σ x²·p", f"  = {number(square)}", "",
             "Variance = E(X²) - E(X)²", f"  = {number(square)} - {number(mean ** 2)}",
             f"  = {number(var)}", f"Standard deviation = {number(np.sqrt(var))}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "Probability", "The distribution and its expected value")
        ax.vlines(xs, 0, ps, color=BLUE, lw=5, alpha=0.75)
        ax.axvline(mean, color=RED, ls="--", lw=2, label=f"E(X) = {mean:.5g}")
        ax.set_ylim(0), ax.legend(fontsize=9)
    return lines, plot


# ----- distributions ---------------------------------------------------------------
# name: (discrete, formula, how to read the boxes, scipy distribution)
def make_distribution(name, t):
    from scipy import stats
    if name == "Binomial":
        n, p = read_count(t["n"], "n", None, 1, 100000), read_probability(t["p"], "p")
        return True, stats.binom(n, p), ["P(X = k) = nCk·p^k·(1 - p)^(n - k)",
                                         "Mean = n·p", "Variance = n·p·(1 - p)"]
    if name == "Poisson":
        m = read_between(t["λ"], "λ", 0, 1e6)
        return True, stats.poisson(m), ["P(X = k) = λ^k·e^(-λ) / k!", "Mean = λ", "Variance = λ"]
    if name == "Geometric":
        p = read_num(t["p"], "p")
        if not 0 < p <= 1:
            raise UserError("p must be greater than 0 and not greater than 1.")
        return True, stats.geom(p), ["P(X = k) = (1 - p)^(k - 1)·p", "Mean = 1/p",
                                     "Variance = (1 - p)/p²"]
    if name == "Hypergeometric":
        N = read_count(t["N"], "N", None, 1, 100000)
        K, n = read_count(t["K"], "K", None, 0, N), read_count(t["n"], "n", None, 0, N)
        return True, stats.hypergeom(N, K, n), ["P(X = k) = KCk·(N-K)C(n-k) / NCn",
                                                "Mean = n·K/N"]
    if name == "Uniform":
        c, d = read_num(t["c"], "c"), read_num(t["d"], "d")
        if c >= d:
            raise UserError("c must be smaller than d.")
        return False, stats.uniform(c, d - c), ["f(x) = 1/(d - c) from c to d",
                                                "Mean = (c + d)/2", "Variance = (d - c)²/12"]
    if name == "Normal":
        m, s = read_num(t["μ"], "μ"), read_between(t["σ"], "σ", 0, np.inf)
        return False, stats.norm(m, s), ["f(x) = e^(-(x - μ)²/(2σ²)) / (σ·√(2π))",
                                         "Mean = μ", "Variance = σ²"]
    if name == "Exponential":
        m = read_between(t["λ"], "λ", 0, np.inf)
        return False, stats.expon(0, 1 / m), ["f(x) = λ·e^(-λ·x),  x ≥ 0", "Mean = 1/λ",
                                              "Variance = 1/λ²"]
    if name == "Student t":
        return False, stats.t(read_between(t["df"], "Degrees of freedom", 0, 1e9)), [
            "A normal curve with wider tails, for small samples"]
    if name == "Chi-square":
        return False, stats.chi2(read_between(t["df"], "Degrees of freedom", 0, 1e9)), [
            "The sum of squares of standard normal values", "Mean = df", "Variance = 2·df"]
    return False, stats.f(read_between(t["d1"], "d1", 0, 1e9),
                          read_between(t["d2"], "d2", 0, 1e9)), [
        "The ratio of two variances"]


def st_distribution(name):
    def solve(t):
        discrete, X, lines = make_distribution(name, t)
        a = read_num(t["a"], "a") if t["a"].strip() else -np.inf
        b = read_num(t["b"], "b") if t["b"].strip() else np.inf
        if a > b:
            raise UserError("'From a' must not be greater than 'to b'.")
        mean, var = (float(v) for v in X.stats())
        known = lambda v: number(v) if np.isfinite(v) else "does not exist"
        lines = lines + ["", f"Mean = {known(mean)}", f"Variance = {known(var)}",
                         f"Standard deviation = {known(np.sqrt(var))}", ""]
        if a == b and discrete:
            p, text = float(X.pmf(a)), f"P(X = {number(a)})"
        else:
            first = np.ceil(a) - 1 if discrete and np.isfinite(a) else a
            last = np.floor(b) if discrete and np.isfinite(b) else b
            # in the right tail 1 - cdf loses digits, so sf is used there
            p = float(X.sf(first) - X.sf(last)) if X.cdf(first) > 0.5 else \
                float(X.cdf(last) - X.cdf(first))
            text = f"P({number(a)} ≤ X ≤ {number(b)})" if np.isfinite([a, b]).all() else \
                f"P(X ≤ {number(b)})" if np.isfinite(b) else \
                f"P(X ≥ {number(a)})" if np.isfinite(a) else "P(any value)"
        if name == "Normal":
            m, s = mean, np.sqrt(var)
            for v, tag in ((a, "a"), (b, "b")):
                if np.isfinite(v):
                    lines += [f"z = ({tag} - μ)/σ = ({number(v)} - {signed(m)})/{number(s)}",
                              f"  = {number((v - m) / s)},   Φ(z) = {number(X.cdf(v))}"]
            lines.append("")
        low, high = (float(v) for v in X.support())
        if discrete:
            k0, k1 = max(low, np.ceil(a)), min(high, np.floor(b))
            if 1 < k1 - k0 + 1 <= 12:
                ks = np.arange(k0, k1 + 1)
                lines += table(["k", "P(X = k)"], [[int(k), float(X.pmf(k))] for k in ks]) + [""]
        lines += [f"{text} = {number(p, 0) if p else '0'}", f"  = {100 * p:.5g}%"]
        if 0 < p < 1:
            lines.append(f"The opposite probability = {number(1 - p)}")

        def plot(fig):
            ax = plain_axes(fig, "k" if discrete else "x",
                            "P(X = k)" if discrete else "Density f(x)",
                            f"{name} distribution:  {text} = {p:.5g}")
            u, v = (float(q) for q in X.ppf([0.0005, 0.9995]))
            if name == "F":
                v = float(X.ppf(0.99))
            u, v = (max(u, low), min(v, high))
            for q in (a, b):                    # keep the limits inside the picture
                if np.isfinite(q) and np.isfinite(mean) and abs(q - mean) < 3 * max(v - u, 1):
                    u, v = min(u, q), max(v, q)
            if discrete:
                ks = np.unique(np.round(np.linspace(np.floor(u), np.ceil(v),
                                                    int(min(400, np.ceil(v) - np.floor(u) + 1)))))
                inside = (ks >= a) & (ks <= b)
                ax.bar(ks, X.pmf(ks), color=[RED if q else BLUE for q in inside], alpha=0.75,
                       width=0.85 * (ks[1] - ks[0] if len(ks) > 1 else 1))
            else:
                pad = 0.05 * (v - u)
                xs = np.linspace(u - pad, v + pad, 1500)
                ys = X.pdf(xs)
                ax.plot(xs, ys, color=BLUE, lw=2)
                ax.fill_between(xs, 0, np.where(np.isfinite(ys), ys, 0),
                                where=(xs >= a) & (xs <= b), color=RED, alpha=0.35)
                top = np.nanmax(ys[np.isfinite(ys)])
                ax.set_ylim(0, 1.08 * min(top, 4 * np.nanmedian(ys) + 1 if top > 20 else top))
        return lines, plot
    return solve


def st_normal_value(t):
    from scipy.stats import norm
    m, s = read_num(t["μ"], "μ"), read_between(t["σ"], "σ", 0, np.inf)
    p = read_between(t["p"], "p", 0, 1)
    z = float(norm.ppf(p))
    x0, tail = m + z * s, float(norm.ppf((1 + p) / 2))
    lines = [f"Find x so that P(X ≤ x) = {number(p)}", "", "From the normal table:",
             f"z = {number(z)}", "x = μ + z·σ",
             f"  = {number(m)} + {signed(z)}·{number(s)}", f"  = {number(x0)}", "",
             f"The middle {100 * p:.5g}% of the values:", f"μ ± {number(tail)}·σ",
             f"from {number(m - tail * s)} to {number(m + tail * s)}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "Density", f"P(X ≤ {x0:.5g}) = {p:.5g}")
        xs = np.linspace(min(m - 4 * s, x0), max(m + 4 * s, x0), 800)
        ax.plot(xs, norm.pdf(xs, m, s), color=BLUE, lw=2)
        ax.fill_between(xs, 0, norm.pdf(xs, m, s), where=xs <= x0, color=RED, alpha=0.35)
        ax.axvline(x0, color=RED, ls="--"), ax.set_ylim(0)
    return lines, plot


# ----- samples and tests --------------------------------------------------------------
def read_level(t):
    c = read_num(t["C"], "Confidence")
    c = c / 100 if c > 1 else c
    if not 0 < c < 1:
        raise UserError("The confidence must be between 0 and 100 (%), such as 95.")
    return c


def read_alpha(t):
    return read_between(t["α"], "α", 0, 1)


def decision(p, alpha):
    return ["", f"p-value = {p:.6g}", f"Compare with α = {number(alpha)}:"] + (
        ["p < α: reject H₀. The difference is significant."] if p < alpha else
        ["p ≥ α: do not reject H₀. There is not enough evidence."])


def spread(v, name="The data"):
    s = v.std(ddof=1)
    if s <= 1e-13 * max(1, np.abs(v).max()):
        raise UserError(f"{name}: all values are equal, so this method cannot be used.")
    return s


def tail_plot(X, value, alpha, two_sided, name):
    """The distribution under H₀, the rejection area and the computed value."""
    def plot(fig):
        ax = plain_axes(fig, name, "Density",
                        "Red area = α. H₀ is rejected if the line is inside it")
        cut = float(X.ppf(1 - alpha / 2 if two_sided else 1 - alpha))
        high = max(float(X.ppf(0.999)), abs(value) * 1.1, cut * 1.2)
        if not two_sided and high > 4 * cut and value < 2 * cut:
            high = 3 * cut
        xs = np.linspace(-high if two_sided else 1e-3 * high, high, 1200)
        ys = X.pdf(xs)
        ax.plot(xs, ys, color=BLUE, lw=2)
        ax.fill_between(xs, 0, ys, where=xs >= cut, color=RED, alpha=0.4)
        if two_sided:
            ax.fill_between(xs, 0, ys, where=xs <= -cut, color=RED, alpha=0.4)
        ax.axvline(value, color=GREEN, lw=2.5, label=f"{name} = {value:.5g}")
        ax.set_ylim(0, 1.08 * min(ys.max(), 3)), ax.legend(fontsize=9)
    return plot


def st_interval(t):
    from scipy import stats
    v, c = read_list(t["data"], "The data", 2), read_level(t)
    n, mean, s = len(v), v.mean(), spread(v)
    k = float(stats.t.ppf((1 + c) / 2, n - 1))
    e = k * s / np.sqrt(n)
    lines = [f"n = {n}", f"Mean = {number(mean)}", f"s = {number(s)}", "",
             "Rule: mean ± t·s/√n", f"t for {n - 1} degrees of freedom = {number(k)}",
             f"Margin of error = {number(k)}·{number(s)}/√{n}", f"  = {number(e)}", "",
             f"{100 * c:.5g}% confidence interval:", f"from {number(mean - e)}",
             f"to   {number(mean + e)}"]

    def plot(fig):
        ax = plain_axes(fig, "Value", "", "The data, the mean and its confidence interval")
        ax.plot(v, np.zeros(n), "o", color=BLUE, alpha=0.6, label="Data")
        ax.errorbar(mean, 1, xerr=e, fmt="D", color=RED, capsize=8, lw=2.5,
                    label=f"Mean ± {e:.4g}")
        ax.set(ylim=(-1, 2), yticks=[]), ax.legend(fontsize=9)
    return lines, plot


def st_t_one(t):
    from scipy import stats
    v, m0, alpha = read_list(t["data"], "The data", 2), read_num(t["μ"], "μ"), read_alpha(t)
    n, mean, s = len(v), v.mean(), spread(v)
    value = (mean - m0) / (s / np.sqrt(n))
    p = 2 * float(stats.t.sf(abs(value), n - 1))
    return [f"H₀: the real mean is {number(m0)}", f"H₁: the real mean is not {number(m0)}", "",
            f"n = {n}", f"Mean = {number(mean)}", f"s = {number(s)}", "",
            "t = (mean - μ) / (s/√n)",
            f"  = ({number(mean)} - {signed(m0)}) / ({number(s)}/√{n})", f"  = {number(value)}",
            f"Degrees of freedom = {n - 1}"] + decision(p, alpha), \
        tail_plot(stats.t(n - 1), value, alpha, True, "t")


def st_t_two(t):
    from scipy import stats
    a, b = read_list(t["data"], "Data 1", 2), read_list(t["data2"], "Data 2", 2)
    alpha = read_alpha(t)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb == 0:
        raise UserError("All values are equal inside both groups, so this test cannot be used.")
    value = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = 2 * float(stats.t.sf(abs(value), df))
    return ["H₀: both groups have the same mean", "(Welch test: the variances may differ)", ""] \
        + table(["", "n", "mean", "s"], [["Data 1", len(a), a.mean(), a.std(ddof=1)],
                                         ["Data 2", len(b), b.mean(), b.std(ddof=1)]]) \
        + ["", "t = (mean₁ - mean₂) / √(s₁²/n₁ + s₂²/n₂)",
           f"  = {number(a.mean() - b.mean())} / {number(np.sqrt(va + vb))}",
           f"  = {number(value)}", f"Degrees of freedom = {number(df)}"] + decision(p, alpha), \
        tail_plot(stats.t(df), value, alpha, True, "t")


def st_proportion(t):
    from scipy import stats
    n = read_count(t["n"], "n", None, 1, 10 ** 9)
    k, p0, alpha = read_count(t["k"], "k", None, 0, n), read_between(t["p"], "p₀", 0, 1), \
        read_alpha(t)
    ph, z = k / n, float(stats.norm.ppf(1 - alpha / 2))
    e = z * np.sqrt(ph * (1 - ph) / n)
    value = (ph - p0) / np.sqrt(p0 * (1 - p0) / n)
    lines = [f"Sample proportion = {k}/{n} = {number(ph)}", "",
             f"{100 * (1 - alpha):.5g}% confidence interval:", "p ± z·√(p·(1 - p)/n)",
             f"from {number(max(0, ph - e))}", f"to   {number(min(1, ph + e))}", "",
             f"H₀: the real proportion is {number(p0)}", "z = (p - p₀) / √(p₀·(1 - p₀)/n)",
             f"  = {number(value)}"]
    if n * p0 < 5 or n * (1 - p0) < 5:
        lines += ["", "Careful: n is small, so the normal curve is not exact here."]
    return lines + decision(2 * float(stats.norm.sf(abs(value))), alpha), \
        tail_plot(stats.norm(), value, alpha, True, "z")


def st_fit(t):
    from scipy import stats
    seen, alpha = read_list(t["data"], "Observed", 2), read_alpha(t)
    wanted = read_list(t["data2"], "Expected", 2) if t["data2"].strip() else \
        np.full(len(seen), seen.mean())
    same_length(seen, wanted)
    if (wanted <= 0).any() or (seen < 0).any():
        raise UserError("Counts must not be negative, and expected counts must be positive.")
    lines = ["H₀: the observed counts follow the expected ones", ""]
    if abs(wanted.sum() - seen.sum()) > 1e-6 * seen.sum():
        wanted = wanted * seen.sum() / wanted.sum()
        lines += ["The expected numbers were scaled to the same total.", ""]
    parts = (seen - wanted) ** 2 / wanted
    value, df = parts.sum(), len(seen) - 1
    lines += table(["observed", "expected", "(O-E)²/E"], [list(r) for r in
                                                          zip(seen, wanted, parts)])
    lines += ["", "χ² = Σ (O - E)²/E", f"  = {number(value)}", f"Degrees of freedom = {df}"]
    return lines + decision(float(stats.chi2.sf(value, df)), alpha), \
        tail_plot(stats.chi2(df), value, alpha, False, "χ²")


def st_independent(t):
    from scipy import stats
    alpha, rows = read_alpha(t), read_groups(t["data"])
    if len({len(r) for r in rows}) > 1:
        raise UserError("Every row of the table needs the same number of values.")
    seen = np.array(rows)
    if (seen < 0).any() or (seen.sum(0) == 0).any() or (seen.sum(1) == 0).any():
        raise UserError("Counts must not be negative, and no row or column may be all zero.")
    wanted = np.outer(seen.sum(1), seen.sum(0)) / seen.sum()
    value, df = ((seen - wanted) ** 2 / wanted).sum(), (seen.shape[0] - 1) * (seen.shape[1] - 1)
    lines = ["H₀: the rows and the columns are independent", "", "Observed:"]
    lines += table([f"c{k + 1}" for k in range(seen.shape[1])], [list(r) for r in seen])
    lines += ["", "Expected = row total · column total / total:"]
    lines += table([f"c{k + 1}" for k in range(seen.shape[1])], [list(r) for r in wanted], 5)
    lines += ["", "χ² = Σ (O - E)²/E", f"  = {number(value)}",
              f"Degrees of freedom = ({seen.shape[0]} - 1)·({seen.shape[1]} - 1) = {df}"]
    if (wanted < 5).any():
        lines.append("Careful: some expected counts are below 5.")
    return lines + decision(float(stats.chi2.sf(value, df)), alpha), \
        tail_plot(stats.chi2(df), value, alpha, False, "χ²")


def st_anova(t):
    from scipy import stats
    alpha, groups = read_alpha(t), read_groups(t["data"])
    every = np.concatenate(groups)
    between = sum(len(g) * (g.mean() - every.mean()) ** 2 for g in groups)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    d1, d2 = len(groups) - 1, len(every) - len(groups)
    if within <= 1e-24 * max(1, (every ** 2).sum()):
        raise UserError("All values are equal inside every group, so this test cannot be used.")
    value = between / d1 / (within / d2)
    lines = ["H₀: all the groups have the same mean", ""]
    lines += table(["group", "n", "mean", "s"], [[k, len(g), g.mean(), g.std(ddof=1)]
                                                 for k, g in enumerate(groups, 1)])
    lines += ["", f"Between groups: SSB = {number(between)}", f"  MSB = SSB/{d1}"
              f" = {number(between / d1)}", f"Within groups: SSW = {number(within)}",
              f"  MSW = SSW/{d2} = {number(within / d2)}", "", "F = MSB / MSW",
              f"  = {number(value)}"]

    def plot(fig):
        ax = plain_axes(fig, "Group", "Value", "The groups. The short line is the mean of each one")
        for k, g in enumerate(groups, 1):
            ax.plot(np.full(len(g), k), g, "o", color=BLUE, alpha=0.6)
            ax.plot([k - 0.25, k + 0.25], [g.mean()] * 2, color=RED, lw=3)
        ax.set_xticks(range(1, len(groups) + 1))
    return lines + decision(float(stats.f.sf(value, d1, d2)), alpha), plot


DATA = ("data", "Data (spaces between the numbers)", "4 8 6 5 3 7 8 9 5 8")
ALPHA = ("α", "Significance level", "0.05")
RANGE = lambda a, b: [("a", "From a (or empty)", a), ("b", "To b (or empty)", b)]
STATISTICS = {
    "Data": {
        "Describe data: mean, median, deviation": ([DATA], st_describe),
        "Frequency table": ([DATA], st_frequency),
        "Linear regression and correlation": (
            [("data", "x values", "1 2 3 4 5 6"), ("data2", "y values", "2.1 3.9 6.2 7.8 10.1 12"),
             ("x", "Predict y at (or empty)", "8")], st_regression)},
    "Probability": {
        "Permutations and combinations": ([("n", "All things", "10"), ("r", "Chosen", "3")],
                                          st_counting),
        "Two events: and, or, given": (
            [("A", "P(A)", "0.5"), ("B", "P(B)", "0.4"), ("AB", "P(A and B)", "0.2")], st_events),
        "Bayes' theorem": ([("A", "P(A)", "0.01"), ("p", "P(B given A)", "0.95"),
                            ("q", "P(B given not A)", "0.05")], st_bayes),
        "Expected value and variance": (
            [("data", "Values x", "1 2 3 4 5 6"),
             ("data2", "Their probabilities", "1/6 1/6 1/6 1/6 1/6 1/6")], st_expected)},
    "Distributions": {
        "Binomial distribution": ([("n", "Trials", "10"), ("p", "Success chance", "0.5"),
                                   *RANGE("4", "6")], st_distribution("Binomial")),
        "Poisson distribution": ([("λ", "Mean rate", "3"), *RANGE("", "2")],
                                 st_distribution("Poisson")),
        "Geometric distribution": ([("p", "Success chance", "0.2"), *RANGE("", "3")],
                                   st_distribution("Geometric")),
        "Hypergeometric distribution": (
            [("N", "All items", "52"), ("K", "Good items", "13"), ("n", "Drawn", "5"),
             *RANGE("2", "")], st_distribution("Hypergeometric")),
        "Uniform distribution": ([("c", "Smallest value", "0"), ("d", "Largest value", "10"),
                                  *RANGE("2", "5")], st_distribution("Uniform")),
        "Normal distribution": ([("μ", "Mean", "100"), ("σ", "Standard deviation", "15"),
                                 *RANGE("85", "115")], st_distribution("Normal")),
        "Normal: the value for a probability": (
            [("μ", "Mean", "0"), ("σ", "Standard deviation", "1"), ("p", "P(X ≤ x)", "0.95")],
            st_normal_value),
        "Exponential distribution": ([("λ", "Rate", "0.5"), *RANGE("", "2")],
                                     st_distribution("Exponential")),
        "Student t distribution": ([("df", "Degrees of freedom", "9"),
                                    *RANGE("-2.262", "2.262")], st_distribution("Student t")),
        "Chi-square distribution": ([("df", "Degrees of freedom", "4"), *RANGE("9.488", "")],
                                    st_distribution("Chi-square")),
        "F distribution": ([("d1", "Upper df", "3"), ("d2", "Lower df", "20"),
                            *RANGE("3.098", "")], st_distribution("F"))},
    "Samples and tests": {
        "Confidence interval of a mean": ([DATA, ("C", "Confidence (%)", "95")], st_interval),
        "t-test: one sample": ([DATA, ("μ", "Mean to test", "5"), ALPHA], st_t_one),
        "t-test: two samples": (
            [("data", "Data 1", "5.1 4.9 6.2 5.8 6.0"), ("data2", "Data 2", "6.8 7.1 6.5 7.4 6.9"),
             ALPHA], st_t_two),
        "Proportion: interval and z-test": (
            [("n", "Sample size", "200"), ("k", "Successes", "118"),
             ("p", "p₀ to test", "0.5"), ALPHA], st_proportion),
        "Chi-square test: expected counts": (
            [("data", "Observed counts", "18 22 16 25 12 27"),
             ("data2", "Expected (empty = all equal)", ""), ALPHA], st_fit),
        "Chi-square test: independence": (
            [("data", "Table: rows with ; between them", "30 10; 20 40"), ALPHA],
            st_independent),
        "ANOVA: several groups": (
            [("data", "Groups with ; between them", "4 5 6 5; 7 8 6 7; 5 9 8 10"), ALPHA],
            st_anova)},
}


# ---------------------------------------------------------------------------
# Section 14: Numerical analysis
# ---------------------------------------------------------------------------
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


def read_tolerance(t):
    return read_between(t["tol"], "Tolerance", 1e-15, 1)


MOST_STEPS = 200


def find_bisection(f, a, b, tol):
    rows, fa, fb = [], f(a), f(b)
    if fa * fb > 0:
        raise UserError("f(a) and f(b) need opposite signs.\n"
                        f"Now f({number(a)}) = {number(fa)}\nand f({number(b)}) = {number(fb)}.")
    if fa == 0 or fb == 0:
        return [(1, a, b, a if fa == 0 else b)]
    while len(rows) < MOST_STEPS:
        c = (a + b) / 2
        fc = f(c)
        rows.append((len(rows) + 1, a, b, c))
        if fc == 0 or (b - a) / 2 < tol:
            break
        if fa * fc < 0:
            b = c
        else:
            a, fa = c, fc
    return rows


def find_false_position(f, a, b, tol):
    rows, fa, fb = [], f(a), f(b)
    if fa * fb > 0:
        raise UserError("f(a) and f(b) need opposite signs.\n"
                        f"Now f({number(a)}) = {number(fa)}\nand f({number(b)}) = {number(fb)}.")
    if fa == 0 or fb == 0:
        return [(1, a, b, a if fa == 0 else b)]
    while len(rows) < MOST_STEPS:
        c = b - fb * (b - a) / (fb - fa)
        fc = f(c)
        rows.append((len(rows) + 1, a, b, c))
        if fc == 0 or len(rows) > 1 and abs(c - rows[-2][3]) < tol:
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
        a.plot(xs, ys, color=BLUE, lw=2, label="f(x)")
        a.axhline(0, color="#555", lw=0.8)
        if lines_of:
            for k, row in enumerate(rows[:4]):
                a.plot(*lines_of(row), color=ORANGE, lw=1.3, marker=".",
                       label="Steps" if k == 0 else None)
        else:
            guesses = [row[-1] for row in rows[:8]]
            a.plot(guesses, np.zeros(len(guesses)), "|", color=ORANGE, ms=18, mew=2, label="Steps")
        a.plot(r, 0, "o", color=RED, ms=8, label=f"x = {r:.6g}")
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


def nu_bracket(find, name, rule):
    def solve(t):
        e, tol = read_function(t["f"]), read_tolerance(t)
        a, b = (float(v) for v in read_interval(t))
        f = real_value(e)
        rows = find(f, a, b, tol)
        lines = [f"Solve f(x) = 0:  {calc_text(e)} = 0", "", *rule, "",
                 f"f({number(a)}) = {number(f(a))}", f"f({number(b)}) = {number(f(b))}",
                 "The signs are different, so there is a root between." if f(a) * f(b) < 0 else
                 "One end is already a root.", ""]
        lines += table(["n", "a", "b", "x"], [list(r) for r in rows], 7)
        return lines + root_lines(e, rows, tol, f)[0], plot_root(e, rows, name)
    return solve


def nu_newton(t):
    e, x0, tol = read_function(t["f"]), read_num(t["x0"], "Start x₀"), read_tolerance(t)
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
    e, tol = read_function(t["f"]), read_tolerance(t)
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
    e, x0, tol = read_function(t["g"], "g(x)"), read_num(t["x0"], "Start x₀"), read_tolerance(t)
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
        ax.plot(xs, real_f(e)(xs), color=BLUE, lw=2, label="g(x)")
        ax.plot(xs, xs, color=GREEN, lw=1.5, label="y = x")
        wx = np.repeat(path, 2)[:-1]
        wy = np.concatenate([[path[0]], np.repeat(path[1:], 2)])
        ax.plot(wx, wy, color=ORANGE, lw=1.2, label="Steps")
        ax.plot(r, r, "o", color=RED)
        ax.set_ylim(low - pad, high + pad), ax.legend(fontsize=9)
    return lines, plot


def nu_compare(t):
    from scipy.optimize import brentq
    e, tol = read_function(t["f"]), read_tolerance(t)
    a, b = (float(v) for v in read_interval(t))
    f, d = real_value(e), real_value(derive(e))
    runs, rows, notes = {}, [], []
    for name, find in (("Bisection", lambda: find_bisection(f, a, b, tol)),
                       ("False position", lambda: find_false_position(f, a, b, tol)),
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
    p, tol = np.array([read_num(t["x0"], "x₀"), read_num(t["y0"], "y₀")]), read_tolerance(t)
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
        for q, color, name in ((f, BLUE, "f = 0"), (g, ORANGE, "g = 0")):
            Z = real_f(q, RX, RY)(X, Y)
            if np.nanmin(Z) < 0 < np.nanmax(Z):
                ax.contour(X, Y, Z, [0], colors=color, linewidths=2)
            ax.plot([], [], color=color, label=name)
        ax.plot(*way.T, "o--", color=GREEN, ms=4, lw=1, label="Steps")
        ax.plot(*mid, "o", color=RED, ms=9, label="Solution" if good else "Last point")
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
        ax.plot(u, f(u), color=BLUE, lw=2, label="Curve")
        ax.plot(xs, ys, "o", color=ORANGE, ms=8, label="Points")
        ax.plot(at, value, "D", color=RED, ms=8, label=f"({at:.4g}, {value:.5g})")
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
        ax.plot(u, fit(u), color=RED, lw=2, label="P(x)")
        ax.plot(xs, ys, "o", color=BLUE, label="Data"), ax.legend(fontsize=9)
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
        ax.plot(xs, ys, color=BLUE, lw=2, label="f(x)")
        for (name, _, m), color in zip(first[:3], (ORANGE, GREEN, RED)):
            ax.plot(xs, b + m * (xs - x0), color=color, lw=1.3, ls="--", label=name)
        ax.plot([x0 - h, x0, x0 + h], [a, b, c], "o", color=RED)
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
                ax.bar(xs, ys, h, color=ORANGE, alpha=0.3, edgecolor=ORANGE)
            elif n <= 200:
                size = {"Simpson 1/3": 2, "Simpson 3/8": 3}.get(method, 1)
                for i in range(0, n, size):
                    part = slice(i, i + size + 1)
                    v = np.linspace(xs[i], xs[i + size], 2 if size == 1 else 30)
                    p = np.polyfit(xs[part] - xs[i], ys[part], size)
                    ax.fill_between(v, 0, np.polyval(p, v - xs[i]), color=ORANGE, alpha=0.3,
                                    edgecolor=ORANGE)
            ax.plot(u, real_f(e)(u), color=BLUE, lw=2)
            if n <= 60:
                ax.plot(xs, ys, "o", color=RED, ms=5)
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
        for values, color, name in (([r[0] for r in R], ORANGE, "Trapezoid"),
                                    ([r[-1] for r in R], BLUE, "Romberg")):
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
        ax.plot(v, q, color=BLUE, lw=2)
        ax.fill_between(v, 0, q, color=BLUE, alpha=0.15)
        ax.vlines(xs, 0, ys, color=RED, lw=1), ax.plot(xs, ys, "o", color=RED)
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
                ax.plot(u, fine(u)[0], color=BLUE, lw=2, label="Accurate solution")
            ax.plot(xs, ys, "o-", color=RED, lw=1.3, ms=4 if n < 60 else 0, label=method)
            ax.legend(fontsize=9)
        return lines, plot
    return solve


# ----- linear systems by iteration ------------------------------------------------------------
def nu_iterate(seidel):
    def solve(t):
        A, tol = read_matrix(t["data"]), read_tolerance(t)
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
    A, tol = read_matrix(t["data"]), read_tolerance(t)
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
        ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", color=BLUE, ms=4)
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
            find_bisection, "Bisection: halve the interval",
            ["Rule: x = (a + b)/2, then keep the half where the sign changes."])),
        "False position method": ([CUBIC, *ENDS, TOL], nu_bracket(
            find_false_position, "False position",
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


# ---------------------------------------------------------------------------
# Section 15: Vectors
# ---------------------------------------------------------------------------
def read_vector(text, label, sizes=(2, 3)):
    """Accepts  1 2 3   (1, 2, 3)   <1, 2, 3>   and   i + 2j + 3k"""
    text = normalize(text or "").replace("\u060c", ",").strip()
    if not text:
        raise UserError(f"Enter {label}, such as  1, 2, 3")
    if "," not in text and re.search(r"(?<![A-Za-z])[ijk](?![A-Za-z])", text):
        units = sp.symbols("i_ j_ k_")
        e = sp.expand(parse_side(text, dict(zip("ijk", units))))
        v = [e.coeff(u) for u in units]
        if sp.expand(e - sum(a * u for a, u in zip(v, units))) != 0:
            raise UserError(f"Could not read {label}. Write it as  1, 2, 3  or  i + 2j + 3k")
        v = v if v[2] != 0 or 2 not in sizes else v[:2]
    else:
        text = text.strip("<>[] ")
        if text.startswith("(") and text.endswith(")") and "," in text and \
                text.count("(") == text.count(")") and "(" not in text[1:text.find(",")]:
            text = text[1:-1]
        try:
            M = read_matrix(text)
        except UserError as err:
            raise UserError(f"{label}:\n{err}") from None
        if 1 not in M.shape:
            raise UserError(f"{label} must be one row of numbers, such as  1, 2, 3")
        v = list(M)
    v = [tidy(e) for e in v]
    if any(e.free_symbols or e.has(sp.I) for e in v):
        raise UserError(f"{label} needs real numbers.")
    if len(v) not in sizes:
        raise UserError(f"{label} needs {' or '.join(map(str, sizes))} numbers. "
                        f"Now it has {len(v)}.")
    return sp.Matrix(v)


def read_vectors(t, names, label="Vector", three=False):
    """Several vectors with the same size: a 2D one gets z = 0 next to a 3D one."""
    out = [read_vector(t[s], f"{label} {s}") for s in names]
    if three or len({len(v) for v in out}) > 1:
        out = [v if len(v) == 3 else sp.Matrix([*v, 0]) for v in out]
    return out


def vec(v):
    return "(" + ", ".join(calc_text(e) for e in v) + ")"


def length(v):
    return tidy(sp.sqrt(sum(e ** 2 for e in v)))


def length_steps(v, name):
    parts = [term(e) for e in v]                    # (3/2)² and not 3/2²
    parts = [f"({p})" if re.search(r"[^\d.]", p) and p[0] != "(" else p for p in parts]
    return [f"|{name}| = √({' + '.join(p + '²' for p in parts)})", f"  = {calc_value(length(v))}"]


def dot(a, b):
    return tidy(sum(p * q for p, q in zip(a, b)))


def dot_steps(a, b, names):
    return [f"{names} = {' + '.join(f'{term(p)}·{term(q)}' for p, q in zip(a, b))}",
            f"  = {calc_value(dot(a, b))}"]


def cross(a, b):
    return sp.Matrix([tidy(e) for e in a.cross(b)])


def cross_steps(a, b, names):
    out = []
    for k, s in enumerate("xyz"):
        i, j = (k + 1) % 3, (k + 2) % 3
        out.append(f"{s}: {term(a[i])}·{term(b[j])} - {term(a[j])}·{term(b[i])}"
                   f" = {calc_text(cross(a, b)[k])}")
    return out + [f"{names} = {vec(cross(a, b))}"]


def floats(v):
    return np.array([float(sp.N(e)) for e in v])


def degrees(cosine):
    return number(np.degrees(np.arccos(np.clip(float(sp.N(cosine)), -1, 1)))) + "°"


def not_zero(v, name):
    if all(e == 0 for e in v):
        raise UserError(f"{name} is the zero vector, so it has no direction.")


def arrows(items, title, more=None, drag=None):
    """
    Arrows in the plane or in space: (name, start or None, end, color).
    more(ax) can add other parts to the plot. A name in brackets gives a dashed arrow.
    drag has the points that the mouse can move: move_arrow(...), move_point(...).
    """
    items = [(n, np.zeros(len(e)) if s is None else floats(s), floats(e), c)
             for n, s, e, c in items]

    def plot(fig):
        flat = len(items[0][2]) == 2
        ax = fig.add_subplot(111, **({} if flat else {"projection": "3d"}))
        ends = np.array([p for _, s, e, _ in items for p in (s, e)])
        for name, start, end, color in items:
            if flat:
                dashed = name.startswith("(")
                # an arrow that leaves the axes is cut at the edge and does not disappear
                ax.annotate("", end, start, annotation_clip=False, arrowprops=dict(
                    arrowstyle="-|>", color=color, lw=2.5, shrinkA=0, shrinkB=0,
                    ls="--" if dashed else "-", clip_on=True, clip_box=ax.bbox))
                ax.plot(*np.array([start, end]).T, alpha=0)
                size = np.hypot(*(end - start))
                if size and not dashed:             # the name, next to the middle of the arrow
                    side = np.array([start[1] - end[1], end[0] - start[0]]) / size
                    ax.annotate(name, (start + end) / 2, xytext=8 * side, color=color,
                                textcoords="offset points",
                                ha="center" if abs(side[0]) < 0.3 else
                                "left" if side[0] > 0 else "right",
                                va="center" if abs(side[1]) < 0.3 else
                                "bottom" if side[1] > 0 else "top",
                                fontsize=11, fontweight="bold", annotation_clip=True,
                                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1)
                                ).set_in_layout(False)
            else:
                ax.quiver(*start, *(end - start), color=color, lw=2.5, arrow_length_ratio=0.1)
            ax.plot([], [], color=color, lw=2.5, label=name.strip("()"),
                    ls="--" if flat and name.startswith("(") else "-")
        movable(ax, drag or [])
        fig.ends = ends                             # the window checks that they stay visible
        if more:
            more(ax)
        if flat:
            ax.set_aspect("equal", adjustable="datalim"), ax.margins(0.12)
            if drag:                                # room to move without a new scale
                low, high = ends.min(0), ends.max(0)
                room = 0.2 * (high - low).max()
                ax.plot(*np.array([low - room, high + room]).T, alpha=0)
                ax.margins(0.03)
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color="#555", lw=0.8), ax.axvline(0, color="#555", lw=0.8)
        else:
            ax.plot(*ends.T, alpha=0)               # the same scale on the three axes
            spans = np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])
            wide = max((spans[:, 1] - spans[:, 0]).max() / 2, 0.5)
            low, high = spans.mean(1) - wide, spans.mean(1) + wide
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
                   zlabel="z")
            ax.set_box_aspect((1, 1, 1))
        ax.set(xlabel="x", ylabel="y")
        ax.set_title(title, fontsize=11), ax.legend(fontsize=9)
    return plot


def ve_size(t):
    a, = read_vectors(t, "A")
    not_zero(a, "A")
    size = length(a)
    unit = sp.Matrix([tidy(e / size) for e in a])
    lines = [f"A = {vec(a)}", "", "Length:", *length_steps(a, "A"), "",
             "Unit vector: A / |A|", f"u = {vec(unit)}",
             f"  ≈ ({', '.join(number(sp.N(e)) for e in unit)})", ""]
    if len(a) == 2:
        angle = np.degrees(np.arctan2(*floats(a)[::-1])) % 360
        lines += ["Direction, from the x axis:", f"θ = {number(angle)}°"]
    else:
        lines += ["Angles with the axes: cos = component/|A|"]
        lines += [f"{s} axis: {degrees(u)}" for s, u in zip("xyz", unit)]
    return lines, arrows([("A", None, a, BLUE), ("Unit vector", None, unit, RED)],
                         "The vector and its direction", drag=[move_arrow("A", a)])


def ve_add(sign):
    def solve(t):
        a, b = read_vectors(t, "AB")
        s = "+" if sign > 0 else "-"
        c = sp.Matrix([tidy(p + sign * q) for p, q in zip(a, b)])
        lines = [f"Rule: {'add' if sign > 0 else 'subtract'} the components.", ""]
        lines += [f"{n}: {calc_text(p)} {s} {term(q)} = {calc_text(r)}"
                  for n, p, q, r in zip("xyz", a, b, c)]
        lines += ["", f"A {s} B = {vec(c)}", "", *length_steps(c, f"A {s} B")]
        items = [("A", None, a, BLUE), ("B", a, c, ORANGE)] if sign > 0 else \
            [("A", None, a, BLUE), ("B", None, b, ORANGE), ("(From B to A)", b, a, GREEN)]
        return lines, arrows(items + [(f"A {s} B", None, c, GREEN)],
                             "Put B at the end of A" if sign > 0 else
                             "A - B is the arrow from B to A",
                             drag=[move_arrow("A", a),
                                   move_arrow("B", b, a if sign > 0 else None)])
    return solve


def ve_combine(t):
    a, b = read_vectors(t, "AB")
    k, m = (tidy(read_point(t[s], s)) for s in "km")
    c = sp.Matrix([tidy(k * p + m * q) for p, q in zip(a, b)])
    lines = ["Rule: multiply, then add the components.", ""]
    lines += [f"{n}: {term(k)}·{term(p)} + {term(m)}·{term(q)} = {calc_text(r)}"
              for n, p, q, r in zip("xyz", a, b, c)]
    return lines + ["", f"k·A + m·B = {vec(c)}", "", *length_steps(c, "k·A + m·B")], arrows(
        [("k·A", None, k * a, BLUE), ("m·B", k * a, c, ORANGE), ("k·A + m·B", None, c, GREEN)],
        "Linear combination", drag=[move_arrow("A", a, None, k), move_arrow("B", b, k * a, m)])


def ve_dot(t):
    a, b = read_vectors(t, "AB")
    d = dot(a, b)
    lines = ["Rule: multiply the components, then add.", *dot_steps(a, b, "A·B"), "",
             *length_steps(a, "A"), *length_steps(b, "B")]
    if length(a) != 0 and length(b) != 0:
        c = tidy(d / (length(a) * length(b)))
        lines += ["", "Angle: cos θ = A·B / (|A|·|B|)", f"  = {calc_value(c)}",
                  f"θ = {degrees(c)}", "",
                  "A·B = 0: the vectors are perpendicular." if d == 0 else
                  "The vectors are parallel." if c == 1 else
                  "The vectors are opposite." if c == -1 else
                  "A·B > 0: the angle is less than 90°." if d > 0 else
                  "A·B < 0: the angle is more than 90°."]
    return lines, arrows([("A", None, a, BLUE), ("B", None, b, ORANGE)], "The angle between A and B",
                         drag=[move_arrow("A", a), move_arrow("B", b)])


def ve_cross(t):
    a, b = read_vectors(t, "AB", three=True)
    c = cross(a, b)
    lines = ["Rule: A × B is perpendicular to A and B.", "", *cross_steps(a, b, "A × B"), "",
             *length_steps(c, "A × B"), "",
             f"Area of the parallelogram = {calc_value(length(c))}",
             f"Area of the triangle = {calc_value(tidy(length(c) / 2))}", "",
             "A × B = 0: the vectors are parallel." if length(c) == 0 else
             f"Check: A·(A×B) = {calc_text(dot(a, c))},  B·(A×B) = {calc_text(dot(b, c))} ✓"]

    def more(ax):
        p, q = floats(a), floats(b)
        ax.plot(*np.array([p, p + q, q]).T, color="#777", ls="--", lw=1)
    return lines, arrows([("A", None, a, BLUE), ("B", None, b, ORANGE), ("A × B", None, c, GREEN)],
                         "The cross product is perpendicular to both", more,
                         drag=[move_arrow("A", a), move_arrow("B", b)])


def ve_project(t):
    a, b = read_vectors(t, "AB")
    not_zero(b, "B")
    k = tidy(dot(a, b) / dot(b, b))
    p = sp.Matrix([tidy(k * e) for e in b])
    r = sp.Matrix([tidy(e) for e in a - p])
    lines = ["Rule: proj = (A·B / B·B)·B", "", *dot_steps(a, b, "A·B"), *dot_steps(b, b, "B·B"),
             "", "Projection of A on B:", f"  = {term(k)}·{vec(b)}", f"  = {vec(p)}",
             "Its signed length: A·B/|B|", f"  = {calc_value(tidy(dot(a, b) / length(b)))}", "",
             "The rest, perpendicular to B:", f"A - proj = {vec(r)}",
             f"Check: rest·B = {calc_text(dot(r, b))} ✓"]
    return lines, arrows([("B", None, b, ORANGE), ("A", None, a, BLUE), ("Projection", None, p, RED),
                          ("Perpendicular part", p, a, GREEN)], "The shadow of A on B",
                         drag=[move_arrow("A", a), move_arrow("B", b)])


def ve_triple(t):
    a, b, c = read_vectors(t, "ABC", three=True)
    n = cross(b, c)
    v = dot(a, n)
    lines = ["Volume = |A·(B × C)|", "", "First B × C:", *cross_steps(b, c, "B × C"), "",
             *dot_steps(a, n, "A·(B × C)"), "",
             f"Volume of the box (parallelepiped) = {calc_value(abs(v))}",
             f"Volume of the pyramid (tetrahedron) = {calc_value(abs(v) / 6)}", "",
             "The volume is 0: A, B and C lie in one plane." if v == 0 else
             "The volume is not 0: A, B and C are independent.", "",
             "Vector triple product:", "A × (B × C) = B·(A·C) - C·(A·B)",
             f"  = {vec(cross(a, n))}"]

    def more(ax):
        p, q, r = (floats(v) for v in (a, b, c))
        for u, v, w in ((p, q, r), (q, r, p), (r, p, q)):
            for start in (v, w, v + w):
                ax.plot(*np.array([start, start + u]).T, color="#777", lw=1, ls="--")
    return lines, arrows([("A", None, a, BLUE), ("B", None, b, ORANGE), ("C", None, c, GREEN)],
                         "The box made by A, B and C", more,
                         drag=[move_arrow(n, v) for n, v in zip("ABC", (a, b, c))])


def ve_independent(t):
    vs = read_vectors(t, "ABC", three=False)
    M = sp.ImmutableMatrix(sp.Matrix.hstack(*vs))
    # fractions are quick, so an arrow can move without a new process for each step
    R, rank, *_ = row_steps(M, True) if all(e.is_Rational for e in M) else exact("m_rows", M, 1)
    lines = ["Rule: put the vectors in the columns of a matrix. They are independent if the "
             "rank equals the number of vectors.", "", "M ="] + matrix_rows(M)
    lines += ["", "Reduced form ="] + matrix_rows(R) + ["", f"Rank = {rank}, vectors = 3", ""]
    if rank == 3:
        lines += ["The vectors are linearly independent.", "They are a basis of 3D space."]
    else:
        pivots = [next(c for c in range(3) if R[r, c] != 0) for r in range(rank)]
        lines.append("The vectors are linearly dependent.")
        for c in [c for c in range(3) if c not in pivots]:
            parts = [f"{term(R[r, c])}·{'ABC'[p]}" for r, p in enumerate(pivots) if R[r, c] != 0]
            lines.append(f"{'ABC'[c]} = {' + '.join(parts) or 'the zero vector'}")
    return lines, arrows([(n, None, v, c) for n, v, c in zip("ABC", vs, COLORS)],
                         "Independent vectors do not lie in one plane",
                         drag=[move_arrow(n, v) for n, v in zip("ABC", vs)])


def move_force(name, tip, start, box):
    """The end of a force. box(length, angle) puts its new length and angle in the boxes."""
    def write(place, digits, axis):
        v = np.array(place) - start
        if axis is not None:                        # Fx or Fy stays the same: more digits
            v[axis] = float(rounded(v[axis], digits))
        size, angle = np.hypot(*v), np.degrees(np.arctan2(v[1], v[0])) % 360
        small = (digits, 0) if axis is None else (digits + 4, 4)
        angle = rounded(angle, small[1])
        return box(rounded(size, small[0]), "0" if angle == "360" else angle)
    return Handle(name, tip, write, start)


def ve_components(t):
    size, angle = read_num(t["F"], "Length"), read_num(t["θ"], "Angle")
    exact_ = [tidy(sp.nsimplify(size, rational=True) * g(sp.nsimplify(angle, rational=True)
                                                        * sp.pi / 180)) for g in (sp.cos, sp.sin)]
    nice = [calc_value(e) if len(calc_text(e)) < 14 else number(sp.N(e)) for e in exact_]
    lines = ["Rule: Fx = F·cos θ,  Fy = F·sin θ", "",
             f"Fx = {number(size)}·cos({number(angle)}°)", f"  = {nice[0]}",
             f"Fy = {number(size)}·sin({number(angle)}°)", f"  = {nice[1]}"]
    x0, y0 = exact_
    return lines, arrows([("Fx", None, sp.Matrix([x0, 0]), ORANGE),
                          ("Fy", sp.Matrix([x0, 0]), sp.Matrix([x0, y0]), GREEN),
                          ("F", None, sp.Matrix([x0, y0]), BLUE)], "The components of F",
                         drag=[move_force("F", floats(exact_), np.zeros(2),
                                          lambda size, angle: {"F": size, "θ": angle})])


def ve_forces(t):
    pairs = read_groups(t["data"], 2)
    if any(len(p) != 2 for p in pairs):
        raise UserError("Each force needs two numbers: length and angle, such as\n10 0; 8 60")
    parts = [(s * np.cos(np.radians(a)), s * np.sin(np.radians(a))) for s, a in pairs]
    total = np.sum(parts, 0)
    biggest = max(abs(p[0]) for p in pairs)
    total = np.where(np.abs(total) < 1e-12 * max(biggest, 1), 0, total)
    size = np.hypot(*total)
    lines = ["Rule: add all Fx and all Fy.", "Fx = F·cos θ,  Fy = F·sin θ", ""]
    lines += table(["F", "θ", "Fx", "Fy"], [[*p, *(np.where(np.abs(q) < 1e-12 * biggest, 0, q))]
                                            for p, q in zip(pairs, parts)])
    lines += ["", f"Rx = {number(total[0])}", f"Ry = {number(total[1])}", "",
              "R = √(Rx² + Ry²)", f"  = {number(size)}"]
    lines += [f"Angle = {number(np.degrees(np.arctan2(*total[::-1])) % 360)}°"] if size else \
        ["The forces are in balance."]
    items, drag, at = [], [], np.zeros(2)
    for k, q in enumerate(parts):
        def box(size, angle, k=k):                  # only force k gets new numbers
            return {"data": "; ".join(f"{size} {angle}" if j == k else f"{s:.10g} {a:.10g}"
                                      for j, (s, a) in enumerate(pairs))}
        items.append((f"F{k + 1}", at, at + q, (COLORS * 9)[k]))
        drag.append(move_force(f"F{k + 1}", at + q, at, box))
        at = at + q
    return lines, arrows(items + [("Resultant R", np.zeros(2), total, "#111")],
                         "Head to tail: R goes from the start to the end", drag=drag)


# ----- points, lines and planes ----------------------------------------------------------------
def ve_points(t):
    a, b = read_vectors(t, "AB", "Point")
    v = sp.Matrix([tidy(e) for e in b - a])
    mid = [tidy(e / 2) for e in a + b]
    lines = ["Vector AB = B - A", f"  = {vec(v)}", "", "Distance:", *length_steps(v, "AB"), "",
             "Midpoint: (A + B)/2", f"  = {vec(mid)}"]
    if any(e != 0 for e in v):
        lines += ["", "Line through A and B:"]
        lines += [f"{s} = {calc_text(p)} + {term(q)}·t" for s, p, q in zip("xyz", a, v)]

    def more(ax):
        ax.plot(*[[p] for p in floats(mid)], "o", color=RED, label="Midpoint")
    return lines, arrows([("A to B", a, b, BLUE)], "Distance and midpoint", more,
                         drag=[move_point("A", a), move_point("B", b)])


def ve_triangle(t):
    a, b, c = read_vectors(t, "ABC", "Point")
    flat = len(a) == 2
    p, q, r = (v if not flat else sp.Matrix([*v, 0]) for v in (a, b, c))
    u, v = q - p, r - p
    n = cross(u, v)
    sides = [length(r - q), length(r - p), length(q - p)]
    area = tidy(length(n) / 2)
    lines = [f"AB = {vec(u[:2] if flat else u)}", f"AC = {vec(v[:2] if flat else v)}", "",
             "Area = |AB × AC| / 2", f"AB × AC = {vec(n)}", f"Area = {calc_value(area)}", "",
             "Sides:", f"BC = {calc_value(sides[0])}", f"AC = {calc_value(sides[1])}",
             f"AB = {calc_value(sides[2])}",
             f"Perimeter = {number(sum(sp.N(s, 20) for s in sides))}"]
    if area != 0:
        lines += ["", "Angles:"]
        for name, x0, y0, z0 in (("A", p, q, r), ("B", q, p, r), ("C", r, p, q)):
            d, e = y0 - x0, z0 - x0
            lines.append(f"{name} = {degrees(dot(d, e) / (length(d) * length(e)))}")
    else:
        lines += ["", "The three points lie on one line."]
    return lines, arrows([("AB", a, b, BLUE), ("BC", b, c, ORANGE), ("CA", c, a, GREEN)],
                         "The triangle ABC",
                         drag=[move_point(s, v) for s, v in zip("ABC", (a, b, c))])


def plane_text(n, d):
    e = sum(k * s for k, s in zip(n, sp.symbols("x y z")))
    return f"{calc_text(e)} = {calc_text(d)}"


def short_normal(n):
    """The same direction with small whole numbers, if that is possible."""
    if all(e.is_Rational for e in n):
        n = n * sp.ilcm(*[e.q for e in n], 1)
        n = n / sp.igcd(*n)
        if next(e for e in n if e != 0) < 0:
            n = -n
    return n


def draw_plane(ax, n, p, wide):
    """A square piece of the plane around the point p."""
    n = n / np.linalg.norm(n)
    u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    s = np.array([[-wide, wide], [-wide, wide]])
    X = [p[k] + s * u[k] + s.T * v[k] for k in range(3)]
    ax.plot_surface(*X, color=BLUE, alpha=0.25)


def ve_plane(t):
    a, b, c = read_vectors(t, "ABC", "Point", three=True)
    u, v = b - a, c - a
    n = cross(u, v)
    if length(n) == 0:
        raise UserError("The three points lie on one line, so there are many planes.")
    m = sp.Matrix(short_normal(n))
    d = dot(m, a)
    lines = [f"AB = {vec(u)}", f"AC = {vec(v)}", "", "Normal vector: n = AB × AC",
             *cross_steps(u, v, "n"), "", "Plane: n·(r - A) = 0", plane_text(m, d), "",
             "Check: each point gives " + ", ".join(calc_text(dot(m, p)) for p in (a, b, c))
             + " ✓", "", "Distance from the origin:",
             f"  = {calc_value(tidy(abs(d) / length(m)))}"]
    points = np.array([floats(p) for p in (a, b, c)])
    mid = points.mean(0)
    wide = np.abs(points - mid).max() * 1.3
    tip = mid + floats(m) / np.linalg.norm(floats(m)) * wide

    def more(ax):
        draw_plane(ax, floats(m), mid, wide)
        ax.plot(*points.T, "o", color=RED)
    return lines, arrows([("AB", a, b, ORANGE), ("AC", a, c, GREEN), ("Normal n", mid, tip, BLUE)],
                         "The plane through A, B and C", more,
                         drag=[move_point(s, v) for s, v in zip("ABC", (a, b, c))])


def ve_point_line(t):
    p, a, d = (read_vector(t[s], label) for s, label in
               (("P", "Point P"), ("A", "Point A"), ("v", "Direction v")))
    p, a, d = (w if len(w) == 3 else sp.Matrix([*w, 0]) for w in (p, a, d))
    not_zero(d, "v")
    w = p - a
    k = tidy(dot(w, d) / dot(d, d))
    foot = sp.Matrix([tidy(e) for e in a + k * d])
    c = cross(w, d)
    far = tidy(length(c) / length(d))
    lines = ["Distance = |AP × v| / |v|", "", f"AP = {vec(w)}", f"AP × v = {vec(c)}",
             f"|AP × v| = {calc_value(length(c))}", f"|v| = {calc_value(length(d))}", "",
             f"Distance = {calc_value(far)}", "", "Nearest point on the line:",
             f"A + t·v with t = {calc_text(k)}", f"  = {vec(foot)}"]
    x0, x1 = floats(a), floats(foot)

    def more(ax):
        v = floats(d)
        ks = [min(0, float(k), 1) - 0.3, max(1, float(k)) + 0.3]
        ax.plot(*np.array([x0 + q * v for q in ks]).T, color=BLUE, lw=1.5)
        ax.plot(*floats(p)[:, None], "o", color=RED)
    return lines, arrows([("v", a, a + d, BLUE), ("Distance", foot, p, RED)],
                         "From the point to the line", more,
                         drag=[move_point("P", p), move_point("A", a), move_arrow("v", d, a)])


def ve_point_plane(t):
    p, n = (read_vector(t[s], label, (3,)) for s, label in (("P", "Point P"), ("n", "Normal n")))
    d = tidy(read_point(t["d"], "d"))
    not_zero(n, "n")
    k = tidy((dot(n, p) - d) / dot(n, n))
    foot = sp.Matrix([tidy(e) for e in p - k * n])
    lines = ["Plane:", plane_text(n, d), "", "Distance = |n·P - d| / |n|",
             *dot_steps(n, p, "n·P"), f"|n| = {calc_value(length(n))}", "",
             f"Distance = |{calc_text(dot(n, p))} - {term(d)}| / {calc_text(length(n))}",
             f"  = {calc_value(tidy(abs(dot(n, p) - d) / length(n)))}", "",
             "Nearest point on the plane:", f"  = {vec(foot)}"]
    if k == 0:
        lines.append("P lies on the plane.")
    wide = max(1.0, 1.2 * np.abs(floats(p - foot)).max())

    def more(ax):
        draw_plane(ax, floats(n), floats(foot), wide)
        ax.plot(*floats(p)[:, None], "o", color=RED)
    return lines, arrows([("Normal n", p, p + n, BLUE), ("Distance", foot, p, RED)],
                         "From the point to the plane", more,
                         drag=[move_point("P", p), move_arrow("n", n, p)])


def ve_two_lines(t):
    a, u, b, v = (read_vector(t[s], label, (3,)) for s, label in
                  (("A", "Point A"), ("u", "Direction u"), ("B", "Point B"), ("v", "Direction v")))
    not_zero(u, "u"), not_zero(v, "v")
    w, n = b - a, cross(u, v)
    lines = [f"AB = {vec(w)}", f"u × v = {vec(n)}", ""]
    if length(n) == 0:
        far = tidy(length(cross(w, u)) / length(u))
        lines += ["u × v = 0: the lines are parallel.", "Distance = |AB × u| / |u|",
                  f"  = {calc_value(far)}"] + (["It is the same line."] if far == 0 else [])
        s, r = sp.Integer(0), tidy(-dot(w, v) / dot(v, v))
    else:
        far = tidy(abs(dot(w, n)) / length(n))
        s, r = (tidy(dot(cross(w, q), n) / dot(n, n)) for q in (v, u))
        lines += ["Distance = |AB·(u × v)| / |u × v|", f"  = {calc_value(far)}", "",
                  "The lines meet at:" if far == 0 else "The lines are skew. Nearest points:",
                  vec([tidy(e) for e in a + s * u])]
        lines += [] if far == 0 else [vec([tidy(e) for e in b + r * v])]
        lines += ["", f"Angle between the lines = "
                  f"{degrees(abs(dot(u, v)) / (length(u) * length(v)))}"]
    p, q = a + s * u, b + r * v

    def more(ax):
        for start, way, k, color in ((a, u, s, BLUE), (b, v, r, ORANGE)):
            ks = [min(0, float(k)) - 0.5, max(1, float(k)) + 0.5]
            ax.plot(*np.array([floats(start) + j * floats(way) for j in ks]).T, color=color, lw=1.5)
    items = [("u", a, a + u, BLUE), ("v", b, b + v, ORANGE)]
    return lines, arrows(items + ([("Shortest distance", p, q, RED)] if far != 0 else []),
                         "Two lines in space", more,
                         drag=[move_point("A", a), move_arrow("u", u, a),
                               move_point("B", b), move_arrow("v", v, b)])


# ----- vector calculus -----------------------------------------------------------------------------
FZ, RT = sp.symbols("z t", real=True)
SPACE = (RX, RY, FZ)


def read_field(text, label, letters=SPACE):
    e = re.sub(r"^[^=]*=", "", normalize(text or "")).strip()
    if not e:
        raise UserError(f"Enter {label}.")
    e = parse_side(e).subs({x: RX, y: RY, z: FZ, t: RT})
    if e.free_symbols - set(letters) or e.has(sp.I):
        raise UserError(f"{label} may only contain {', '.join(map(str, letters))}.")
    return e


SHORTER = {}


def shorter(*parts):
    """
    Simplifies several expressions in the separate process. The results are kept, because
    the same ones come back for each step while the mouse moves a point.
    """
    if parts not in SHORTER:
        SHORTER[parts] = [p if s is None else s for p, s in
                          zip(parts, calc(*[("short", p) for p in parts]))]
    return SHORTER[parts]


def move_in_plane(name, p, start=None, factor=1, label=None):
    """Like move_arrow, for a plot of the x-y plane: the number z stays the same."""
    p = list(p)
    h = move_arrow(name, p[:2], start, factor)
    if h is None:
        return None
    flat_write, z = h.write, f", {typed_text(p[2])}" if len(p) > 2 and p[2] != 0 else ""
    h.write = lambda *new: {name: flat_write(*new)[name] + z}
    h.start, h.label = (h.start, None) if start is not None else (None, name)
    return h


def at_point(e, p, letters=SPACE):
    v = e.subs(dict(zip(letters, p)), simultaneous=True)
    if v.has(sp.nan, sp.zoo, sp.oo) or not is_real(sp.N(v)):
        raise UserError(f"{calc_text(e)}\nhas no real value at {vec(p)}.")
    return tidy(v)


def ve_gradient(t):
    f = read_field(t["f"], "f(x, y, z)")
    flat = not f.has(FZ)
    p = read_vector(t["P"], "Point P")
    p = sp.Matrix([*p, 0]) if len(p) == 2 else p
    grad = shorter(*[derive(f, v) for v in SPACE])
    here = sp.Matrix([at_point(g, p) for g in grad])
    lines = [f"f = {calc_text(f)}", "", "∇f = (∂f/∂x, ∂f/∂y, ∂f/∂z)"]
    lines += [f"∂f/∂{s} = {calc_text(g)}" for s, g in zip("xyz", grad)]
    lines += ["", f"At P = {vec(p)}:", f"f = {calc_value(at_point(f, p))}", f"∇f = {vec(here)}",
              "", f"Steepest climb: |∇f| = {calc_value(length(here))}"]
    u, turn = None, 0
    if t["u"].strip():
        u = read_vector(t["u"], "Direction u")
        u = sp.Matrix([*u, 0]) if len(u) == 2 else u
        not_zero(u, "u")
        lines += ["", "Directional derivative: ∇f·u/|u|", f"u = {vec(u)}",
                  f"  = {calc_value(tidy(dot(here, u) / length(u)))}"]
        turn = np.hypot(*floats(u)[:2])             # 0 if u goes straight up

    def plot(fig):
        g, slope = real_f(f, RX, RY, FZ), floats(here)
        c = floats(p)
        wide, mid = 2, held(fig, "mid", c)
        X, Y = np.meshgrid(*[np.linspace(mid[k] - wide, mid[k] + wide, 200) for k in (0, 1)])
        Z = g(X, Y, c[2])
        ax = plain_axes(fig, "x", "y", "Level curves of f. The arrow is the direction of ∇f"
                        + ("" if flat else f"  (z = {c[2]:.4g})"))
        if np.isfinite(Z).any() and np.nanmax(Z) > np.nanmin(Z):
            shown = np.clip(Z, *np.nanpercentile(Z, [2, 98]))
            fig.colorbar(ax.contourf(X, Y, shown, 20, cmap="viridis", alpha=0.8), ax=ax, label="f")
        size = np.hypot(*slope[:2])
        if size > 0:
            ax.annotate("", c[:2] + slope[:2] / size, c[:2],
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=3))
        ax.plot(*c[:2], "o", color=RED), ax.set_aspect("equal")
        ax.set(xlim=X[0, [0, -1]], ylim=Y[[0, -1], 0])
        ax.plot([], [], color=RED, lw=3, label="∇f, its direction")
        movable(ax, [move_in_plane("P", p)])
        if turn:
            ax.annotate("", c[:2] + floats(u)[:2] / turn, c[:2],
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=3))
            ax.plot([], [], color=ORANGE, lw=3, label="u, its direction")
            movable(ax, [move_in_plane("u", u, c[:2], 1 / turn)])
        ax.legend(fontsize=9, loc="upper right")
    return lines, plot


def ve_curl(t):
    F = [read_field(t[k], label) for k, label in (("f", "Fx"), ("g", "Fy"), ("h", "Fz"))]
    P, Q, R = F
    d = lambda e, v: derive(e, v)
    parts = shorter(d(P, RX), d(Q, RY), d(R, FZ), d(P, RX) + d(Q, RY) + d(R, FZ),
                    d(R, RY) - d(Q, FZ), d(P, FZ) - d(R, RX), d(Q, RX) - d(P, RY))
    div, curl = parts[3], parts[4:]
    lines = [f"F = {vec(F)}", "", "Divergence: ∂Fx/∂x + ∂Fy/∂y + ∂Fz/∂z",
             f"  = {term(parts[0])} + {term(parts[1])} + {term(parts[2])}", f"  = {calc_text(div)}",
             "", "Curl: ∇ × F", f"x: ∂Fz/∂y - ∂Fy/∂z = {calc_text(curl[0])}",
             f"y: ∂Fx/∂z - ∂Fz/∂x = {calc_text(curl[1])}",
             f"z: ∂Fy/∂x - ∂Fx/∂y = {calc_text(curl[2])}", ""]
    lines.append("The divergence is 0: no sources (solenoidal field)." if div == 0 else
                 "The divergence is not 0: the field has sources or sinks.")
    lines.append("The curl is 0: no rotation (conservative on a region without holes)."
                 if all(c == 0 for c in curl) else "The curl is not 0: the field rotates.")
    p = None
    if t["P"].strip():
        p = read_vector(t["P"], "Point P")
        p = sp.Matrix([*p, 0]) if len(p) == 2 else p
        lines += ["", f"At P = {vec(p)}:", f"F = {vec([at_point(e, p) for e in F])}",
                  f"div F = {calc_value(at_point(div, p))}",
                  f"curl F = {vec([at_point(e, p) for e in curl])}"]

    def plot(fig):
        c = floats(p) if p is not None else np.zeros(3)
        mid = held(fig, "mid", c)
        X, Y = np.meshgrid(*[np.linspace(mid[k] - 2, mid[k] + 2, 17) for k in (0, 1)])
        U, V = (np.nan_to_num(real_f(e, *SPACE)(X, Y, c[2])) for e in (P, Q))
        size = np.hypot(U, V)
        safe = np.where(size > 0, size, 1)
        ax = plain_axes(fig, "x", "y", f"The field (Fx, Fy) at z = {c[2]:.4g}")
        q = ax.quiver(X, Y, U / safe, V / safe, np.minimum(size, np.percentile(size, 95)),
                      cmap="viridis", pivot="mid")
        fig.colorbar(q, ax=ax, label="Size of the field")
        if p is not None:
            ax.plot(*c[:2], "o", color=RED)
            movable(ax, [move_in_plane("P", p)])
        ax.set_aspect("equal")
    return lines, plot


def ve_motion(t):
    r = [read_field(t[k], label, (RT,)) for k, label in (("f", "x(t)"), ("g", "y(t)"),
                                                        ("h", "z(t)"))]
    at = read_point(t["t"], "t")
    v = shorter(*[derive(e, RT) for e in r])
    a = shorter(*[derive(e, RT) for e in v])
    p, v0, a0 = (sp.Matrix([at_point(e, [at], (RT,)) for e in q]) for q in (r, v, a))
    speed, n = length(v0), cross(v0, a0)
    lines = [f"r(t) = {vec(r)}", f"v(t) = r'(t) = {vec(v)}", f"a(t) = r''(t) = {vec(a)}", "",
             f"At t = {calc_text(at)}:", f"r = {vec(p)}", f"v = {vec(v0)}", f"a = {vec(a0)}",
             f"Speed |v| = {calc_value(speed)}"]
    if speed != 0:
        bend = tidy(length(n) / speed ** 3)
        lines += ["", "Unit tangent: T = v/|v|", f"  = {vec([tidy(e / speed) for e in v0])}", "",
                  "Along the path: a_T = v·a/|v|", f"  = {calc_value(tidy(dot(v0, a0) / speed))}",
                  "To the center: a_N = |v × a|/|v|", f"  = {calc_value(tidy(length(n) / speed))}",
                  "", "Curvature: κ = |v × a|/|v|³", f"  = {calc_value(bend)}"]
        if bend != 0:
            lines.append(f"Radius of the bend = {calc_value(tidy(1 / bend))}")
    flat = r[2] == 0
    keep = 2 if flat else 3

    def path(mid):
        ts = np.linspace(mid - 3, mid + 3, 800)
        return ts, np.array([real_f(e, RT)(ts) for e in r[:keep]])

    def more(ax):
        ax.plot(*path(held(ax.figure, "t", float(at)))[1], color="#777", lw=1.5, label="Path")

    def write(place, digits, axis):                 # t at the nearest point of the path
        ts, points = path(float(at))
        far = np.linalg.norm(points - np.array(place)[:, None], axis=0)
        return {"t": rounded(ts[np.nanargmin(far)], 2)}
    p, v0, a0 = (sp.Matrix(q[:keep]) for q in (p, v0, a0))
    plot = arrows([("Velocity v", p, p + v0, BLUE), ("Acceleration a", p, p + a0, RED)],
                  "The path, the velocity and the acceleration", more,
                  drag=[Handle("t", floats(p), write, names="")])
    return lines, plot


V = lambda s, value, label="Vector": (s, f"{label} {s}", value)
VECTORS = {
    "Basic operations": {
        "Length, unit vector and direction": ([V("A", "3, 4, 12")], ve_size),
        "Vector addition:  A + B": ([V("A", "3, 1"), V("B", "1, 4")], ve_add(1)),
        "Vector subtraction:  A - B": ([V("A", "3, 1"), V("B", "1, 4")], ve_add(-1)),
        "Combination of vectors:  k·A + m·B": (
            [V("A", "2, 1"), V("B", "-1, 2"), ("k", "Number k", "2"), ("m", "Number m", "3")],
            ve_combine),
        "Components from length and angle": ([("F", "Length", "10"), ("θ", "Angle in degrees",
                                                                      "30")], ve_components),
        "Resultant of several forces": (
            [("data", "Length and angle of each force, with ; between", "10 0; 8 60; 5 135")],
            ve_forces)},
    "Products": {
        "Dot product and angle": ([V("A", "1, 2, 3"), V("B", "4, -5, 6")], ve_dot),
        "Cross product and area": ([V("A", "2, 0, 1"), V("B", "0, 3, 1")], ve_cross),
        "Projection of A on B": ([V("A", "3, 4"), V("B", "5, 1")], ve_project),
        "Triple product and volume": ([V("A", "1, 0, 1"), V("B", "2, 1, 0"), V("C", "0, 1, 3")],
                                      ve_triple),
        "Linear independence": ([V("A", "1, 2, 3"), V("B", "4, 5, 6"), V("C", "7, 8, 9")],
                                ve_independent)},
    "Points, lines and planes": {
        "Distance and midpoint of two points": (
            [V("A", "1, 2, 3", "Point"), V("B", "4, 6, 3", "Point")], ve_points),
        "Triangle from three points": (
            [V("A", "0, 0", "Point"), V("B", "4, 0", "Point"), V("C", "1, 3", "Point")],
            ve_triangle),
        "Plane through three points": (
            [V("A", "1, 0, 0", "Point"), V("B", "0, 2, 0", "Point"), V("C", "0, 0, 3", "Point")],
            ve_plane),
        "Distance: point to line": (
            [V("P", "1, 2, 3", "Point"), V("A", "0, 0, 0", "Line point"),
             ("v", "Line direction", "1, 1, 0")], ve_point_line),
        "Distance: point to plane": (
            [V("P", "1, 2, 3", "Point"), ("n", "Plane normal", "2, -1, 2"),
             ("d", "n·r = d", "3")], ve_point_plane),
        "Two lines: distance and angle": (
            [V("A", "0, 0, 0", "Line 1 point"), ("u", "Line 1 direction", "1, 0, 0"),
             V("B", "0, 1, 2", "Line 2 point"), ("v", "Line 2 direction", "0, 1, 1")],
            ve_two_lines)},
    "Vector calculus": {
        "Gradient and directional derivative": (
            [("f", "f(x, y, z)", "x^2*y + y^2"), V("P", "1, 2", "Point"),
             ("u", "Direction (or empty)", "3, 4")], ve_gradient),
        "Divergence and curl": (
            [("f", "Fx", "-y"), ("g", "Fy", "x"), ("h", "Fz", "z^2"),
             ("P", "Point (or empty)", "1, 1, 1")], ve_curl),
        "Curve r(t): velocity, acceleration, bend": (
            [("f", "x(t)", "2cos(t)"), ("g", "y(t)", "2sin(t)"), ("h", "z(t)", "t/2"),
             ("t", "At t", "1")], ve_motion)},
}

TOOLS = {"Statistics and Probability": STATISTICS, "Numerical Analysis": NUMERICAL,
         "Vectors": VECTORS}
ALL_TOOLS = {name: data for page in TOOLS.values() for group in page.values()
             for name, data in group.items()}
TOOLS_WIDE = ("data", "data2", "f", "g", "h")


def solve_tool(name, texts):
    fields, function = ALL_TOOLS[name]
    lines, plot = function({s: texts.get(s, "") for s, _, _ in fields})
    return [name, "", *lines], plot


# ---------------------------------------------------------------------------
# Section 16: One box for any problem
# ---------------------------------------------------------------------------
# The box reads a problem as it is written in a book, finds out what it is, and gives
# it to the calculators of the other sections. They work with the letter x (or n).
BLANK = "□"                                         # an empty place, to be filled in
RAISED = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-"))
LOWERED = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-"))
GLUED = re.compile("([a-z]*?)(" + "|".join(sorted(FUNCS, key=len, reverse=True)) + ")([a-z]?)")
VERBS = re.compile(r"^(?:(?:please|solve|find|compute|calculate|evaluate|what is|the|value of)"
                   r"\b[\s:]*|(?:integral|limit|sum)\s+(?=∫|lim|[∑Σσ]))+")


def whole(word):
    """A pattern for a whole word. A digit or _ may stand next to it, as in int_0^3."""
    return rf"(?<![a-z])(?:{word})(?![a-z])"


INTEGRAL = re.compile("∫|" + whole("integral|integrate|int"))
LIMIT = re.compile(r"(?<![a-z])lim(?:it)?(?=[^a-z]|[a-z]\s*->)")
SUM = re.compile("[∑Σσ]|" + whole("sum|summation"))
DERIVE = whole("derivative|differentiate|diff")
DERIVATIVE = re.compile(r"(?<![a-z])d\s*(?:\^\s*\d+)?\s*/\s*d\s*[a-z]|" + DERIVE
                        + r"|^\(.*\)\s*'+$", re.M)
MATRIX = re.compile(r"\[\s*\[|\[[^\]xyz=]*[\s,;][^\]xyz=]*\]")
UNKNOWN = re.compile(whole("[fgh]"))                # a function without a formula


def split_problem(text):
    """The parts of a problem: one per line, or with commas outside the brackets."""
    text = re.sub(r"(\d)?\s*π\s*(?=([a-zA-Z0-9(√])?)",
                  lambda m: f"{m[1] or ' '}pi" + " " * bool(m[2]), text)
    text = re.sub(r"√\s*(\d+)(?=\s|$)", r"sqrt(\1)", text)
    text = re.sub(r"∛|(?<![\w)\]|])³\s*√", " cbrt ", text)
    if re.search(r"(?<![\w)\]|])[⁴⁵⁶⁷⁸⁹]\s*√|∜", text):
        raise UserError("Write a fourth root as  x^(1/4)  and a fifth root as  x^(1/5)")
    text = re.sub(r"∫\s*\n\s*(\S+)\s*\n\s*(\S+)\s*\n", r"∫ \1 \2 ", text)      # from a PDF
    for small, mark in ((RAISED, "^"), (LOWERED, "_")):
        text = re.sub(f"[{''.join(small)}]+", lambda m: mark + (
            "{%s}" if mark == "_" or len(m[0]) > 1 else "%s")
            % "".join(small[c] for c in m[0]), text)
    text = normalize(text).lower().replace("{", "(").replace("}", ")")
    for old, new in (("→", "->"), ("θ", "t"), ("∞", " inf "), ("\u060c", ","),
                     ("\u061b", ";"), ("⋅", "*"), ("∙", "*")):
        text = text.replace(old, new)
    parts, depth, matrix = [""], 0, 0
    for ch in re.sub(whole("and"), ",", text):
        depth = max(0, depth + (ch in "([") - (ch in ")]"))
        matrix = max(0, matrix + (ch == "[") - (ch == "]"))
        if ch in ";," and depth == 0 or ch == "\n" and matrix == 0:
            parts.append("")
            depth = 0
        else:
            parts[-1] += ";" if ch == "\n" else ch
    # "76. " in front of an exercise is its number in the book
    parts = [re.sub(r"^\s*\d+\s*[.)]\s+(?=\S)", "", p).strip() for p in parts]
    parts = [re.sub(r"\s*=?\s*[?.]?$", "", VERBS.sub("", p)) for p in parts]
    return [p for p in parts if p]


def group(text):
    """Text that begins with a bracket:  (2 + x) dx  ->  ("2 + x", " dx")"""
    depth = 0
    for k, ch in enumerate(text):
        depth += (ch in "([") - (ch in ")]")
        if depth == 0:
            return text[1:k], text[k + 1:]
    raise UserError("A bracket is open, but not closed.")


def is_value(text, letters=False):
    """Is it a number or infinity? With letters, a function such as x^2 is also good."""
    try:
        parse_side(normalize(text)) if letters else read_point(text, "", infinite=True)
        return True
    except UserError:
        return False


def first_value(text, side=False, letters=False):
    """
    Cuts the first number off a text:  3(3 - x) dx  ->  ("3", "(3 - x) dx").
    With side it may be the place of a limit, such as 0+ or 0-
    """
    text = text.strip()
    if text[:1] in ("(", "["):
        inside, rest = group(text)
        if is_value(inside, letters) and not rest.lstrip().startswith(("/", "*", "^")):
            return inside, rest
    depth, end = 0, len(text)
    for k, ch in enumerate(text):                   # up to a space, but not in  pi / 2
        depth += (ch in "([") - (ch in ")]")
        if ch.isspace() and depth == 0:
            before, after = text[:k].rstrip(), text[k:].lstrip()
            if before not in "+-" and before[-1] not in "*/^" and after[:1] not in "*/^":
                end = k
                break
    if letters and is_value(text[:end], letters):
        return text[:end], text[end:]
    if side and text[end - 1:end] in ("+", "-") and is_value(text[:end - 1]):
        return text[:end], text[end:]
    for k in range(end, 0, -1):                     # 2xdx  ->  2 and xdx
        if text[k:k + 1] not in ("^", "*", "/", ")", ".") and is_value(text[:k]) and not (
                text[k:k + 1].isdigit() and text[k - 1].isdigit()):
            return text[:k], text[k:]
    raise UserError(f"I need a number at the start of:  {text}" if text else
                    "A number is missing at the end.")


def read_limits(text, letters=False):
    """
    Finds from and to, in front of the function or after it: (rest, from, to).
    _0^3 x dx     0 to 3  x dx     [0, 3] x dx     from 0 to 3  x dx     x dx from 0 to 3
    """
    text = text.strip()
    to, start = whole("to|->"), whole("from")
    if text[:1] == "_":
        text = text[1:].strip()
        if text[:1] == "(":
            a, rest = group(text)
        else:
            a, rest = text.partition("^")[0], text[len(text.partition("^")[0]):]
        if rest.strip()[:1] != "^":
            raise UserError("Write both ends, such as  ∫_0^3  or  ∫ 0 to 3")
        b, rest = first_value(rest.strip()[1:], letters=letters)
        return rest, a, b
    if text[:1] in ("(", "["):
        inside, rest = group(text)
        ends = re.split(to + "|,", inside)
        if len(ends) == 2:
            return rest, *ends
    m = re.match(rf"^(.*\S)\s*{start}(.+){to}(.+)$", text) or \
        re.match(rf"^(.*d[a-z])\s+(\S.*?)\s*{to}(.+)$", text)
    if m:
        return m[1], m[2], m[3]
    m = re.match(rf"^(?:{start})?(.+?){to}(.+)$", text) or \
        re.match(r"^(-?(?:[\d.]+(?:pi)?|pi|inf))\s+((?:[\d.]+(?:pi)?|pi|inf)\s+[^\s+*/^=-].*)$",
                 text)                              # copied from a page:  -3 3 (3 - x) dx
    if m:
        b, rest = first_value(m[2], letters=letters)
        return rest, m[1], b
    return text, "", ""


def book_signs(text):
    """
    Opens what books write short:  sinx cosx -> sin(x) cos(x),  sin^-1 x -> asin(x),
    log_2 x -> (ln(x)/ln(2)).  A product of letters gets the mark \\0 for its * sign.
    """
    def word(m):
        w, glued = m[0], GLUED.fullmatch(m[0])
        if w in FUNCS or w in ("pi", "inf"):
            return w
        if not glued:
            pair = len(w) == 2 and set(w) & set("xyz") and w[0] != "d"         # such as ax
            return "\0".join(w) if pair or set(w) <= set(LETTERS) else w
        return " ".join(filter(None, (word(re.match(".*", q)) if q else "" for q in (
            glued[1], glued[2], glued[3]))))
    text = re.sub("[a-z]+", word, text)
    text = re.sub(r"(?<![a-z])log(?:_\s*\(?\s*(\d+)\s*\)?|(\d+)(?=\s*\(|\s+[a-z]))",
                  lambda m: f"log_{m[1] or m[2]} ", text).replace("log_10 ", "log ")
    text = close_functions(text)
    while m := re.search(r"log_(\d+)\s*(?=\()", text):
        inside, rest = group(text[m.end():])
        text = f"{text[:m.start()]}(ln({inside})/ln({m[1]})){rest}"
    return text


def rename(text, change):
    """Other letters for the variables:  change = {"t": "x"}  makes  3t^2  ->  3x^2"""
    def word(m):
        w = m[0]
        return w if w in FUNCS or w in ("pi", "inf") else change.get(w, w)
    return re.sub("[a-z]+", word, book_signs(text)).replace("\0", "*")


def variables_in(text, without="ei"):
    """The single letters of a text that are not constants."""
    return sorted({w for w in re.findall("[a-z]+", rename(text, {}))
                   if len(w) == 1 and w not in without})


def with_letters(result, change):
    """Shows the result of a calculator with the letters that the user typed."""
    change = {new: old for old, new in change.items() if new != old}
    if not change:
        return result
    lines, plot = result
    mark = "".join(change)
    write = lambda s: re.sub(rf"(?<![A-Za-z])(d?)([{mark}])(?![A-Za-z])",
                             lambda m: m[1] + change[m[2]], s)

    def draw(fig):
        from matplotlib.text import Text
        plot(fig)
        for q in fig.findobj(Text):
            q.set_text(write(q.get_text()))
        for h in getattr(fig, "handles", {}).values():      # moving a point writes the box
            h.names = tuple(map(write, h.names))
            h.write = lambda *new, old=h.write: {
                k: write(v) if isinstance(v, str) else v for k, v in old(*new).items()}
    return [write(line) for line in lines], plot and draw


def put_functions(text, known):
    """Writes the functions of the user:  with f(x) = x^2,  f(t + 1)  is  ((t + 1)^2)"""
    for name, (letter, body) in known.items():
        done = ""
        while m := re.search(whole(name) + r"\s*([('])?", text):
            if m[1] == "'":
                raise UserError(f"For the derivative of {name}, write  d/dx {name}(x)")
            arg, rest = group(text[m.end() - 1:]) if m[1] else (letter, text[m.end():])
            arg = arg.strip()
            arg = arg if re.fullmatch("[a-z]", arg) else f"({arg})"
            done += text[:m.start()] + f"({rename(body, {letter: arg})})"
            text = rest
        text = done + text
    return text


def only_one(parts):
    if len(parts) > 1:
        raise UserError("Write one problem at a time.")
    return parts[0]


def simple_function(text, letter, name="x"):
    """The function inside a problem, with the letter of the calculators."""
    if any(p.search(text) for p in (INTEGRAL, LIMIT, SUM, DERIVATIVE)):
        raise UserError("There is a problem inside another one.\nSolve the inner one first.")
    text = re.sub(r"^\s*(?:[a-z]\s*\(\s*[a-z]\s*\)|y)\s*=", "", text)      # y = x^2  ->  x^2
    if "=" in text:
        raise UserError("Write this problem without = and what comes after it.")
    others = [c for c in variables_in(text, "e" if letter == "i" else "ei") if c != letter]
    if others:
        raise UserError(f"The variable is {letter}, so I do not know what {others[0]} is.")
    return rename(text, {letter: name})


# ----- integrals ---------------------------------------------------------------
def split_letter(text):
    """Takes dt out:  sin(t) dt  ->  ("sin(t)", "t")   and   dx/(1 + x^2)  ->  1/(1 + x^2)"""
    text = re.sub("^" + whole("of"), "", text.strip()).strip()
    m = re.search(r"d([a-z])(?![a-z])", text)
    if m:
        before, after = text[:m.start()].strip(), text[m.end():].strip()
        if not before and (not after or after[0] == "/"):
            before = "1"
        return f"{before} {after}".strip(), m[1]
    letters = [c for c in variables_in(text) if c not in "fgh"]
    if not text:
        raise UserError("Write a function after ∫, such as  ∫ 0 to 3 (3 - x) dx")
    return text, letters[0] if len(letters) == 1 else "x"


def read_integral(text):
    """∫ 0 to 3 (3 - t) dt = 5   ->   ("(3 - t)", "t", "0", "3", "5")"""
    text, _, value = text.partition("=")
    before, body = INTEGRAL.split(text, maxsplit=1)
    if before.strip():
        raise UserError("Begin the line with ∫, and write only one integral in it.")
    body, a, b = read_limits(body)
    return *split_letter(body), a.strip(), b.strip(), value.strip()


def any_integral(parts):
    if not all(map(INTEGRAL.search, parts)):
        raise UserError("Every line needs its own ∫ here.")
    if len(parts) == 1 and len(INTEGRAL.findall(parts[0])) == 2:
        return any_double(parts[0])
    found = [read_integral(p) for p in parts]
    if any(UNKNOWN.search(f) for f, *_ in found):
        return known_integrals(found)
    f, letter, a, b, value = only_one(found)
    if value:
        raise UserError("Write the integral without = and what comes after it.")
    f = simple_function(f, letter)
    lines, plot = do_integral({"f": f, "a": a, "b": b})
    if a:                                           # the answer first, then the steps
        e, low, high = read_function(f), *(read_point(q, "", infinite=True) for q in (a, b))
        answer = [q for q in lines if q.startswith("∫ f(x) dx = ")][-1:]
        if any(p in lines for p in PROBLEMS.values()):
            answer = [next(p for p in PROBLEMS.values() if p in lines)]
        else:
            answer = ["= " + answer[0].partition(" = ")[2]]
            lines += symmetry(e, low, high)
        lines = [f"∫ {calc_text(low)} to {calc_text(high)}  {in_brackets(e, True)} dx",
                 *answer, "", "Steps", *lines]
    return with_letters((lines, plot), {letter: "x"})


def symmetry(f, a, b):
    """What a function gives between -A and A if it is odd or even."""
    if a + b != 0 or a == b:
        return []
    p = np.linspace(0, min(abs(float(b)), 10), 203)[1:-1]
    right, left = real_f(f)(p), real_f(f)(-p)
    if np.allclose(left, -right):
        return ["", "f is odd: f(-x) = -f(x)", "The part left of 0 and the part right of 0 "
                "cancel each other, so the integral is 0."]
    if np.allclose(left, right):
        return ["", "f is even: f(-x) = f(x)", "So the integral is twice its part from 0 to "
                f"{calc_text(max(a, b))}."]
    return []


def any_double(text):
    """∫ 0 to 1 ∫ 0 to x  x*y dy dx.  The inner integral is the first letter."""
    before, outer, inner = INTEGRAL.split(text)
    rest, a, b = read_limits(outer + " " + BLANK)
    f, c, d = read_limits(inner, letters=True)
    m = re.match(r"^(.*?)d([a-z])\s*d([a-z])$", f)
    if before.strip() or rest.strip() != BLANK or not (a and c and m):
        raise UserError("Write one integral at a time, or a double integral as:\n"
                        "∫ 0 to 1 ∫ 0 to x  x*y dy dx")
    change = {m[3]: "x", m[2]: "y"}
    f, a, b, c, d = (rename(q, change) for q in (m[1].strip() or "1", a, b, c, d))
    return with_letters(do_double({"f": f, "a": a, "b": b, "c": c, "d": d}), change)


def known_integrals(found):
    """
    Integrals of functions without a formula, from the values that the exercise gives:
    ∫ 0 to 4 f(x) dx = 5,  ∫ 0 to 2 f(x) dx = -3,  ∫ 2 to 4 (2f(x) + 1) dx
    """
    names = sp.symbols("f g h")
    rows, points = [], set()
    for text, letter, a, b, value in found:
        if not a:
            raise UserError("Write from and to for every integral, such as  ∫ 0 to 4 f(x) dx")
        plain = re.sub(whole("([fgh])") + rf"\s*\(\s*{letter}\s*\)", r" \1 ", text)
        if re.search(whole("[fgh]") + r"\s*['(]", plain):
            raise UserError(f"I can only use f({letter}), g({letter}) and h({letter}) here.")
        e = sp.expand(read_function(rename(plain, {letter: "x"}), "The function", (RX, *names),
                                    dict(zip("fgh", names))))
        parts = [e.coeff(s) for s in names]
        rest = sp.expand(e - sum(c * s for c, s in zip(parts, names)))
        if rest.has(*names) or any(c.free_symbols for c in parts):
            raise UserError("The given values are not enough here: f, g and h may only be "
                            "added, subtracted or multiplied by a number.")
        a, b = (read_point(q, "From and to", infinite=True) for q in (a, b))
        points |= {a, b}
        rows.append((parts, rest, a, b, read_point(value, "The value") if value else None, letter))
    points = sorted(points, key=float)

    def row(parts, a, b):
        """The integral as a sum over the pieces between two neighbouring points."""
        low, high, sign = (a, b, 1) if float(a) <= float(b) else (b, a, -1)
        return [sign * c if low <= p and q <= high else sp.Integer(0)
                for c in parts for p, q in zip(points, points[1:])]

    def extra(rest, a, b):
        """The part of the integral that has a formula."""
        if rest == 0 or a == b:
            return sp.Integer(0)
        low, high, sign = (a, b, 1) if float(a) < float(b) else (b, a, -1)
        exact, = calc(("integrate", rest, RX, low, high))
        value, problem = best_value(exact, rest, low, high)
        if problem:
            raise UserError(PROBLEMS[problem])
        return sign * value

    given = [r for r in rows if r[4] is not None]
    wanted = [r for r in rows if r[4] is None]
    if not wanted:
        raise UserError("Also write the integral that you want to know, without a value.")
    texts = "∫ {} to {}  {} dx".format
    say = lambda parts, rest, a, b: texts(calc_text(a), calc_text(b), (
        "({})" if sum(c != 0 for c in (*parts, rest)) > 1 else "{}").format(re.sub(
            r"\b([fgh])\b", r"\1(x)", calc_text(sum(c * s for c, s in zip(parts, names)) + rest))))
    A = sp.Matrix(len(given), 3 * (len(points) - 1),
                  [c for p, _, a, b, _, _ in given for c in row(p, a, b)])
    values = sp.Matrix(len(given), 1, [v - extra(r, a, b) for _, r, a, b, v, _ in given])

    def combine(parts, a, b):
        """How often each given integral is needed for this one, or None."""
        target = sp.Matrix(row(parts, a, b))
        if a == b or not any(target):
            return sp.zeros(len(given), 1)
        if not given:
            return None
        try:
            found, free = A.T.gauss_jordan_solve(target)
        except ValueError:
            return None
        return found.subs({s: 0 for s in free})
    if A.rank() != A.row_join(values).rank():
        raise UserError("The given values do not fit together. Check them again.")

    def missing():
        """A line with an empty place for each value that is needed, and its function."""
        lines = {}
        for parts, _, a, b, _, letter in wanted:
            low, high = sorted((a, b), key=float)
            for k, s in enumerate(names):
                alone = [int(s == q) for q in names]
                if parts[k] == 0 or combine(alone, a, b) is not None:
                    continue
                # books give the values from one common point, which is mostly 0
                start = min((min(q[2:4], key=float) for q in given if q[0][k] != 0),
                            key=float, default=sp.Integer(0))
                for p, q in ([(start, high), (start, low)] if float(start) < float(low)
                             else [(low, high)]):
                    if not {p, q} <= set(points) or combine(alone, p, q) is None:
                        lines[f"∫ {calc_text(p)} to {calc_text(q)} {s}({letter}) d{letter} = "
                              + BLANK] = f"{s}({letter})"
        return lines

    lines = ["Given:"] * bool(given) + [f"{say(p, r, a, b)} = {calc_text(v)}"
                                        for p, r, a, b, v, _ in given]
    answers = []
    for parts, rest, a, b, _, _ in wanted:
        whole_one = combine(parts, a, b)
        if whole_one is None:
            need = missing()
            raise MissingValues(
                f"To solve this I need values of {' and '.join(dict.fromkeys(need.values()))}.\n"
                "The exercise gives them before the question.\n\n"
                f"The box has lines for them now. Type each number in place of {BLANK}, "
                "and press Solve and Plot again.\n"
                f"The Tab key goes to the next {BLANK}.\n\n"
                "Are the limits different in your exercise? Change them in the line.\n"
                f"A line that keeps its {BLANK} is not used.\n\n"
                "Do you know a formula? Then write it in place of these lines, such as\n"
                "f(x) = x^2", list(need))
        lines += [""] * bool(lines) + ["Find:  " + say(parts, rest, a, b)]
        terms = []
        for c, s in zip(parts, names):
            if c == 0:
                continue
            alone = [sp.Integer(int(s == q)) for q in names]
            use = combine(alone, a, b)
            if use is None:                         # only the whole sum is known
                terms = []
                break
            value = (use.T * values)[0]
            used = [(k, q, v) for k, q, v in zip(use, given, values) if k != 0]
            text = say(alone, sp.Integer(0), a, b)
            if len(used) > 1 and all(q[0] == alone and q[1] == 0 for _, q, _ in used):
                text += "\n  = " + signed_sum((k, f"∫ {calc_text(q[2])} to {calc_text(q[3])}")
                                              for k, q, _ in used)
            if len(used) > 1:
                text += "\n  = " + signed_sum((k, in_brackets(v)) for k, _, v in used)
            lines += f"{text} = {calc_text(value)}".split("\n")
            terms.append((c, in_brackets(value)))
        more = extra(rest, a, b)
        if rest != 0:
            lines.append(f"{say([0] * 3, rest, a, b)} = {calc_text(more)}")
        answer = sp.simplify((whole_one.T * values)[0] + more)
        if len(terms) + (rest != 0) > 1 or terms and terms[0][0] != 1:
            lines.append("Together:  " + signed_sum(
                [*terms, *([(1, in_brackets(more))] if rest != 0 else [])]))
        lines.append(f"Answer = {calc_value(answer)}")
        answers.append((say(parts, rest, a, b), a, b, answer))

    def plot(fig):
        ax = fig.add_subplot(111)
        shown = [(say(p, r, a, b), a, b, v) for p, r, a, b, v, _ in given] + answers
        ends = [float(p) for p in points if p.is_finite] or [0.0]
        room = 0.25 * (max(ends) - min(ends) or 2)
        for k, (text, a, b, v) in enumerate(shown):
            low, high = sorted(np.clip([float(a), float(b)], min(ends) - room, max(ends) + room))
            color = ORANGE if k >= len(given) else BLUE
            ax.barh(-k, high - low, left=low, height=0.32, color=color, alpha=0.8)
            ax.text((low + high) / 2, -k + 0.22, f"{text} = {calc_text(v)}", ha="center",
                    va="bottom", fontsize=11)
        ax.set(xlim=(min(ends) - room, max(ends) + room), ylim=(-len(shown) + 0.4, 0.8), xlabel="x")
        ax.set_xticks(ends, [calc_text(p) for p in points if p.is_finite] or ["0"])
        ax.set_yticks([])
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_title("At the top what is given, below it the result", fontsize=11)
    first = [q for text, _, _, v in answers for q in (text, f"= {calc_value(v)}", "")]
    return with_letters((first + lines, plot), {found[0][1]: "x"})


def in_brackets(v, function=False):
    """A value inside a sum:  5 stays 5  and  -3 becomes (-3)."""
    text = calc_text(v)
    return f"({text})" if v.is_Add or text.startswith("-") and not function else text


def signed_sum(terms):
    """[(1, "5"), (-1, "(-3)")]  ->  5 - (-3)     and     [(4, "8")]  ->  4·8"""
    text = ""
    for k, v in terms:
        size = "" if abs(k) == 1 else f"{calc_text(abs(k))}·"
        text += (" - " if k < 0 else " + ") + size + v
    return text[3:] if text.startswith(" + ") else "-" + text[3:]


# ----- derivatives, limits, sums, matrices, equations ----------------------------
def any_derivative(parts):
    """d/dx x^3     d^2/dx^2 x^3     derivative of x^3 at x = 2     (x^3)'"""
    text, at, order, letter = only_one(parts), "", 1, ""
    m = re.search(whole("at") + r"\s*(?:[a-z]\s*=)?(.+)$", text)
    if m:
        text, at = text[:m.start()], m[1]
    m = re.match(r"^d\s*(?:\^\s*(\d+))?\s*/\s*d\s*([a-z])(?:\s*\^\s*\d+)?(.*)$", text)
    if m:
        order, letter, text = int(m[1] or 1), m[2], m[3]
    elif m := re.match(r"^\((.*)\)\s*('+)$", text.strip()):
        text, order = m[1], len(m[2])
    elif m := re.match(rf"^(?:(first|second|third|fourth)\s+)?{DERIVE}\s*(?:of\b)?(.*)$",
                       text.strip()):
        order = ("first", "second", "third", "fourth").index(m[1] or "first") + 1
        text = m[2]
    else:
        raise UserError("Write a derivative as:  d/dx x^3")
    if not text.strip():
        raise UserError("Write a function after d/dx, such as  d/dx x^3")
    letters = variables_in(text)
    letter = letter or (letters[0] if len(letters) == 1 else "x")
    return with_letters(do_derivative({"f": simple_function(text, letter), "n": str(order),
                                       "a": at}), {letter: "x"})


def any_limit(parts):
    """lim x->0 sin(x)/x     lim_(x->0) sin(x)/x     limit of sin(x)/x as x -> 0+"""
    before, text = LIMIT.split(only_one(parts), maxsplit=1)
    text = re.sub(whole("approaches|goes to|tends to|to"), "->", text)
    text = re.sub(r"\^\s*([+-])(?![\w(])", r"\1", text)      # 0^+  ->  0+
    m = re.match("^" + rf"\s*(?:{whole('of')})?(.+){whole('as|when')}\s*([a-z])\s*->(.+)$", text)
    if m:
        f, letter, a = m.groups()
    else:
        text = text.strip().lstrip("_").strip()
        if text[:1] == "(" and "->" in group(text)[0]:
            text = " ".join(group(text))
        m = re.match(r"^([a-z])\s*->(.+)$", text)
        if not m:
            raise UserError("Write a limit as:  lim x->0 sin(x)/x")
        letter, (a, f) = m[1], first_value(m[2], side=True)
    if before.strip() or not f.strip():
        raise UserError("Write a limit as:  lim x->0 sin(x)/x")
    f = re.sub(r"^\s*of\b", "", f)
    return with_letters(do_limit({"f": simple_function(f, letter), "a": a}), {letter: "x"})


def any_sum(parts):
    """Σ n=1 to 5 n^2     Σ_(n=1)^5 n^2     sum of n^2 from n=1 to 5"""
    before, text = SUM.split(" ".join(parts), maxsplit=1)
    text = re.sub("^" + whole("of"), "", text.strip())
    if not re.search(whole("from"), text) and not re.match(r"^[_(\[\s]*[a-z]\s*=", text):
        text = re.sub(r"(?:\s+for)?\s+(?=[a-z]\s*=)", " from ", text, count=1)
    f, a, b = read_limits(text)
    if before.strip() or not a or not f.strip():
        raise UserError("Write a sum as:  Σ n=1 to 5 n^2")
    m = re.match(r"^\s*([a-z])\s*=(.+)$", a)
    letters = variables_in(f, "e")
    letter, a = (m[1], m[2]) if m else (letters[0] if len(letters) == 1 else "n", a)
    f = re.sub(r"!", " ! ", f)
    f = simple_function(f, letter, "n").replace(" ! ", "!")
    return with_letters(do_series({"f": f, "a": a, "b": b}), {letter: "n"})


MATRIX_WORDS = {
    "determinant|det": "Determinant:  det(A)", "inverse|inv": "Inverse:  A⁻¹",
    "transpose": "Transpose:  Aᵀ", "trace": "Trace:  tr(A)", "rank": "Rank",
    "eigenvalues?|eigenvectors?|eigen": "Eigenvalues and eigenvectors",
    "rref|reduce": "Reduced row echelon form (Gauss-Jordan)",
    "dot": "Dot product:  A • B", "cross": "Cross product:  A × B"}
MATRIX_SIGNS = {
    "+": "Addition:  A + B", "-": "Subtraction:  A - B", "*": "Multiplication:  A·B",
    "": "Multiplication:  A·B", "/": "Division:  A / B = A·B⁻¹",
    "^-1": "Inverse:  A⁻¹", "^(-1)": "Inverse:  A⁻¹", "^t": "Transpose:  Aᵀ"}


def any_matrix(parts):
    """det [1 2; 3 4]     [1 2; 3 4]^-1     [1 2; 3 4] * [5 6; 7 8]     cross [1 2 3] [4 5 6]"""
    text = " ".join(parts)
    one = r"\[(?:[^\[\]]|\[[^\[\]]*\])*\]"
    found, rest = re.findall(one, text), re.split(one, text)
    words, sign = " ".join(rest), re.sub(r"\s", "", rest[1]) if len(rest) > 1 else ""
    named = [name for word, name in MATRIX_WORDS.items() if re.search(whole(word), words)]
    power = re.fullmatch(r"\^\(?(\d+)\)?", sign)
    name = None
    if named:
        name = named[0]
    elif len(found) == 1 and power:
        name = "Power:  A^k"
    elif sign in MATRIX_SIGNS and len(found) == 1 + (not sign.startswith("^")) \
            and not (rest[0] + "".join(rest[2:])).strip():
        name = MATRIX_SIGNS[sign]
    if name is None or len(found) != 1 + ("B" in ALL_OPERATIONS[name][0]):
        raise UserError("Say what to do with the matrix, such as\ndet [1 2; 3 4]\n"
                        "[1 2; 3 4]^-1\n[1 2; 3 4] * [5 6; 7 8]\nThe words are: det, inverse, "
                        "transpose, trace, rank, eigenvalues, rref, dot, cross.")
    return solve_operation(name, {**dict(zip("AB", found)), "k": power[1] if power else ""})


def solve_for(text, letter, others):
    """An equation with letters for its numbers, such as  a x^2 + b x + c = 0"""
    names = {c: sp.Symbol(c) for c in others}
    left, right = parse_equation(rename(text, {}), names)
    found = solve_symbolic([left - right], [VARS[letter]])
    lines = [f"Equation for {letter}, where {', '.join(others)} can be any numbers", "",
             f"{calc_text(left)} = {calc_text(right)}", ""]
    if not found:
        return lines + [f"I found no formula for {letter}."], None
    lines.append(f"Solutions ({len(found)}):")
    lines += [f"{letter}{k if len(found) > 1 else ''} = {calc_text(s[VARS[letter]])}"
              for k, s in enumerate(found, 1)]
    return lines + ["", "This holds where no number is divided by 0."], None


def any_equation(parts, near=None):
    """Equations, systems and differential equations in any letters, and plain numbers."""
    text = "\n".join(parts).replace("[", "(").replace("]", ")")
    if re.search("[<>≤≥≠]", text):
        raise UserError("This box solves equations with =, but not inequalities.")
    if any(is_ode(p) for p in parts):
        return solve_text(rename(text, {}), near=near)
    letters = variables_in(text)
    if not letters and "=" not in text:
        value = parse_side(rename(only_one(parts), {}))
        short, = calc(("short", value))
        typed = re.sub(r"\s*sqrt\s*", " √", only_one(parts)).replace("pi", "π").strip()
        return [f"{typed} =", "", calc_value(value if short is None else short)], None
    main = [c for c in letters if c in "xyz"]
    if len(parts) == 1 and len(main) == 1 and len(letters) > 1:
        return solve_for(text, main[0], [c for c in letters if c != main[0]])
    free = [c for c in "xyz" if c not in letters]
    others = [c for c in letters if c not in "xyz"]
    if len(others) > len(free):
        raise UserError("There are too many unknowns: " + ", ".join(letters)
                        + "\nThree is the most.")
    change = dict(zip(others, free))
    result = solve_text(rename(text, change), near=near)
    if len(parts) == 1 and "=" not in text:
        result = [f"There is no = sign, so I solve  {parts[0]} = 0", "", *result[0]], result[1]
    return with_letters(result, change)


def typed_values(text):
    """Leaves out the lines for given values that still have no number."""
    lines = []
    for line in text.split("\n"):
        m = BLANK in line and re.match(r"^(.*∫.*[fgh]\s*\(.*=)([^∫=]*)$", line, re.I)
        if m and BLANK not in m[1]:
            value = m[2].replace(BLANK, "").strip()             # also  5□  is  5
            line = f"{m[1]} {value}" if value else ""
        lines.append(line)
    return "\n".join(lines)


def solve_any(text, near=None):
    """
    text : a problem as it is written in a book, such as  ∫ 0 to 3 (3 - x) dx
    near : see solve_text()
    Returns (result lines, plot function or None)
    """
    blanks, text = BLANK in text, typed_values(text)
    if BLANK in text or blanks and not text.strip():
        raise UserError(f"Fill in the empty places {BLANK} first.\n"
                        "The Tab key goes to the next one.")
    known, parts = {}, []
    for p in split_problem(text):
        m = re.match(r"^([fgh])\s*\(\s*([a-z])\s*\)\s*=([^=']+)$", p)
        if m and m[1] not in known:                 # a function, such as f(x) = x^2
            known[m[1]] = m[2], put_functions(m[3], known)
        else:
            parts.append(put_functions(p, known))
    if not parts and not known:
        raise UserError("Write a problem first.")
    if not parts:                                   # only a function: study it
        letter, body = list(known.values())[-1]
        return with_letters(do_study({"f": simple_function(body, letter)}), {letter: "x"})
    every = "\n".join(parts)
    kinds = [(m.start(), solver) for sign, solver in (
        (INTEGRAL, any_integral), (LIMIT, any_limit), (SUM, any_sum),
        (DERIVATIVE, any_derivative), (MATRIX, any_matrix)) if (m := sign.search(every))]
    if kinds:                                       # the first sign tells what it is
        return min(kinds, key=lambda q: q[0])[1](parts)
    return any_equation(parts, near)


ANY_EXAMPLES = {
    "Integral from 0 to 3": "∫ 0 to 3 (3 - x) dx",
    "Integral with |x|": "∫ -3 to 3 (3 - |x|) dx",
    "Integral with a root": "∫ -2 to 2 √(4 - x^2) dx",
    "Integral of an odd function": "∫ -π to π sin(t)/(1 + t^2) dt",
    "Integral without limits": "∫ x e^x dx",
    "Integrals of f and g from given values":
        "∫ 0 to 4 f(x) dx = 6\n∫ 0 to 2 f(x) dx = -1\n∫ 2 to 4 g(x) dx = 3\n"
        "∫ 2 to 4 (2f(x) - 5g(x)) dx",
    "Double integral": "∫ 0 to 1 ∫ 0 to x  x*y dy dx",
    "Derivative": "d/dx x^2 sin(x)",
    "Limit": "lim x→0 sin(x)/x",
    "Sum": "Σ n=1 to 5 n^2",
    "Equation": "x^2 - 5x + 6 = 0",
    "Equation with letters for its numbers": "a x^2 + b x + c = 0",
    "System of equations": "2a + 3b = 12\na - b = 1",
    "Differential equation": "y' + 2y = e^x\ny(0) = 1",
    "Function with a formula": "f(x) = x^2 + 1\n∫ 0 to 2 f(x) dx",
    "Matrix": "det [2 1 3; 0 4 1; 5 2 1]",
    "Numbers only": "√(3^2 + 4^2) + 1/2",
}
# The buttons above the box: what they show and what they write
ANY_KEYS = [
    ("∫ a b", "∫ □ to □ (□) dx"), ("∫", "∫ (□) dx"), ("d/dx", "d/dx (□)"),
    ("lim", "lim x→□ (□)"), ("Σ", "Σ n=□ to □ (□)"), ("f(x)", "f(x)"), ("y'", "y'"),
    ("√", "√(□)"), ("|x|", "|□|"), ("x²", "^2"), ("xⁿ", "^(□)"), ("e^", "e^(□)"),
    ("π", "π"), ("∞", "∞")]


# ---------------------------------------------------------------------------
# Section 17: Saving a solution as a PDF file
# ---------------------------------------------------------------------------
PAPERS = {"A4": (595, 842), "Letter": (612, 792)}


def plot_picture(fig):
    """The plot as it is on the screen, but without the signs for the mouse."""
    signs = [m for m in getattr(fig, "marks", []) if not hasattr(m, "on_paper")]
    for m in signs:
        m.set_visible(False)
    data = io.BytesIO()
    try:
        fig.savefig(data, format="png", dpi=1700 / fig.get_figwidth(), facecolor="white")
    finally:
        for m in signs:
            m.set_visible(True)
    data.seek(0)
    return data


def write_pdf(path, page, problem, lines, picture=None, paper="A4", date=True):
    """
    Writes the problem, the solution and the plot on sheets of paper.
    page: the name of the page of the program;  picture: from plot_picture(), or None
    paper: a name from PAPERS;  date: with the date of today
    """
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    (width, height), margin, step = PAPERS[paper], 50, 14       # in points, 72 for each inch
    sheets, y = [], 0

    def put(text, x=margin, fonts=("DejaVu Sans",), **look):     # matplotlib brings its fonts
        sheets[-1].text(x / width, y / height, text, parse_math=False, family=list(fonts), **look)

    def need(room):
        """Starts a new sheet if this one has less room than that."""
        nonlocal y
        if not sheets or y - room < margin:
            sheets.append(Figure(figsize=(width / 72, height / 72)))
            y = height - margin

    def heading(text, room):
        nonlocal y
        need(room + 2.6 * step)
        y -= 2.2 * step
        put(text, fontsize=14, color="#1f5fa8", fontweight="bold")
        y -= 0.4 * step

    need(0)
    put(f"Equation Solver  -  {page}", fontsize=9, color="#555")
    if date:
        put(time.strftime("%Y-%m-%d"), x=width - margin, fontsize=9, color="#555", ha="right")
    for title, part in (("Problem", problem), ("Solution", lines)):
        heading(title, 2 * step)
        for line in "\n".join(part).strip("\n").split("\n"):
            for row in textwrap.wrap(line, 82, subsequent_indent="    ") or [""]:
                need(step)
                y -= step
                put(row, fontsize=10, fonts=("DejaVu Sans Mono", "DejaVu Sans"))
    if picture:
        pixels = imread(picture)[..., :3]
        wide = width - 2 * margin
        tall = min(wide * pixels.shape[0] / pixels.shape[1], height - 2 * margin - 3 * step)
        left = y - margin - 3 * step                    # a little smaller may still fit
        tall = left if 0.6 * tall < left < tall else tall
        heading("Plot", tall)
        wide = min(wide, tall * pixels.shape[1] / pixels.shape[0])
        ax = sheets[-1].add_axes([(width - wide) / 2 / width, (y - tall) / height,
                                  wide / width, tall / height])
        ax.imshow(pixels, interpolation="none", aspect="auto")
        ax.axis("off")
    data = io.BytesIO()                                 # so no half file is left behind
    with rc_context({"pdf.fonttype": 42}), PdfPages(
            data, metadata={"Title": f"Solution - {page}", "Creator": "Equation Solver"}) as pdf:
        for k, sheet in enumerate(sheets, 1):
            if len(sheets) > 1:
                sheet.text(0.5, 26 / height, f"{k} / {len(sheets)}", fontsize=9, color="#555",
                           ha="center", family="DejaVu Sans")
            pdf.savefig(sheet)
    with open(path, "wb") as file:
        file.write(data.getvalue())


def open_file(path):
    """Opens a file with the program that the computer uses for it."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


# ---------------------------------------------------------------------------
# Section 18: Graphical interface
# ---------------------------------------------------------------------------
VERSION, VERSION_DATE = "26", "December 2026"
PROJECT = "https://github.com/najebnader/equation-solver"
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".equation_solver.json")
TEXT_SIZES = {"Small": 0.85, "Normal": 1, "Large": 1.25, "Very large": 1.5}
CURVE_WIDTHS = {"Thin": 0.6, "Normal": 1, "Thick": 1.8}
DIGIT_NAMES = {"8 digits:  3.1415927": 8, "6 digits:  3.14159": 6, "5 digits:  3.1416": 5,
               "4 digits:  3.142": 4, "3 digits:  3.14": 3}
# The lists in the menu Settings: (title, what a new user has, all the choices)
CHOICES = {
    "size": ("Text size", "Normal", list(TEXT_SIZES)),
    "font": ("Font of the solution", "Consolas", [
        "Consolas", "Courier New", "Lucida Console", "Cascadia Mono", "DejaVu Sans Mono"]),
    "digits": ("Digits in the results", "8 digits:  3.1415927", list(DIGIT_NAMES)),
    "angles": ("Angles in Trigonometry", "Degrees", ["Degrees", "Radians"]),
    "width": ("Thickness of the curves", "Normal", list(CURVE_WIDTHS)),
    "paper": ("Paper of the PDF", "A4", list(PAPERS)),
    "saved": ("After saving a PDF", "Ask to open it", [
        "Ask to open it", "Always open it", "Never open it"]),
    "start": ("Start page", "Any Problem", [
        "Any Problem", "Equations", "Geometry", "Trigonometry", "Calculus", "Physics", "Matrices",
        "Statistics", "Numerical", "Vectors", "The last open page"]),
    "window": ("Window at the start", "Normal", ["Normal", "Whole screen", "As I left it"]),
}
# The choices that are only on or off: (title, what a new user has)
SWITCHES = {
    "colored": ("Color the result: correct or wrong", True),
    "grid": ("Grid in the plot", True),
    "names": ("Names of the curves in the plot", True),
    "pdf_plot": ("Plot in the PDF", True),
    "pdf_date": ("Date in the PDF", True),
    "top": ("Window always on top", False),
    "enter": ("Enter key solves (in the small boxes)", False),
}
# The menu Settings, with None for a line between two groups
SETTINGS_ORDER = ["size", "font", "digits", "angles", "colored", None, "width", "grid", "names",
                  None, "paper", "saved", "pdf_plot", "pdf_date", None,
                  "start", "window", "top", "enter"]
COLOR_PARTS = {
    "good": ("Correct result", "#1c7a43"), "bad": ("Wrong, or not solved", "#c8372d"),
    "paper": ("Background of the result", "#f7f7f4"), "typed": ("Text that you type", "#000000"),
    "first": ("Plot: first curve", BLUE), "second": ("Plot: second curve", ORANGE),
    "third": ("Plot: third curve", GREEN), "points": ("Plot: points and marks", RED)}
# Ready colors: only what is different from the normal ones
READY_COLORS = {
    "Normal": {},
    "Blue": {"good": "#1f4fa8", "paper": "#eef4fc", "typed": "#12315f"},
    "Dark result": {"good": "#7ee0a0", "bad": "#ff8a80", "paper": "#1e2227"},
    "Strong colors": {"good": "#006b2d", "bad": "#d00000", "paper": "#ffffff", "first": "#0033cc",
                      "second": "#e06000", "third": "#008a2e", "points": "#d00000"},
    "For color blindness": {"good": "#005a9c", "bad": "#b84a00", "first": "#0072b2",
                            "second": "#e69f00", "third": "#009e73", "points": "#d55e00"},
}
EDIT_KEYS = {"z": "<<Undo>>", "x": "<<Cut>>", "c": "<<Copy>>", "v": "<<Paste>>",
             "a": "<<SelectAll>>"}


def read_settings():
    """
    What the user chose in the menu Settings: {name: value} with all the names of CHOICES
    and SWITCHES, the colors, and also the last page and the last place of the window.
    """
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as file:
            saved = json.load(file)
    except (OSError, ValueError):
        saved = {}
    saved = saved if isinstance(saved, dict) else {}
    good = {name: saved.get(name) if saved.get(name) in values else normal
            for name, (_, normal, values) in CHOICES.items()}
    for name, (_, normal) in SWITCHES.items():
        good[name] = saved[name] if isinstance(saved.get(name), bool) else normal
    colors = saved.get("colors") if isinstance(saved.get("colors"), dict) else {}
    good["colors"] = {name: colors[name] if re.fullmatch("#[0-9a-fA-F]{6}", str(colors.get(name)))
                      else normal for name, (_, normal) in COLOR_PARTS.items()}
    good["page"], good["place"] = str(saved.get("page")), str(saved.get("place"))
    return good


def write_settings(settings):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as file:
        json.dump(settings, file)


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


def main():
    import tkinter as tk
    from tkinter import colorchooser, filedialog, messagebox, ttk
    from tkinter.font import Font, families, nametofont
    from matplotlib.backends.backend_tkagg import (
        FigureCanvasTkAgg, NavigationToolbar2Tk)
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("Equation Solver")
    root.geometry("1180x720")
    root.minsize(900, 600)
    saved = read_settings()
    colors = saved["colors"]
    options = {name: (tk.BooleanVar if name in SWITCHES else tk.StringVar)(value=saved[name])
               for name in (*CHOICES, *SWITCHES)}
    fonts = {}

    def scaled(size):
        return round(size * TEXT_SIZES[options["size"].get()])

    def font(size, family="Segoe UI", weight="normal"):
        """One font object for each kind of text, so that Settings can change its size."""
        key = size, family, weight
        if key not in fonts:
            fonts[key] = Font(root, family=family, size=scaled(size), weight=weight)
        return fonts[key]

    for name in ("TkTextFont", "TkDefaultFont"):        # the lists use these two
        fonts[nametofont(name, root).cget("size"), name] = nametofont(name, root)
    mono = font(13, "Consolas")
    ttk.Style().configure(".", font=font(11))
    ttk.Style().configure("Page.TMenubutton", font=font(12, weight="bold"))

    side = ttk.Frame(root, padding=12)
    side.pack(side="left", fill="y")
    right = ttk.Frame(root)
    right.pack(side="right", fill="both", expand=True)

    # Ten pages. The button with the name of the open page shows the list of all of them
    ttk.Style().layout("Pages.TNotebook.Tab", [])       # hides the normal tabs
    page_name = tk.StringVar()
    place = tk.StringVar()                              # the page and the topic: Calculus|Limit
    row = ttk.Frame(side)
    row.pack(fill="x", pady=(0, 6))
    ttk.Button(row, text="Colors", width=7, command=lambda: color_window()).pack(
        side="right", fill="y", padx=(4, 0))
    chooser = ttk.Menubutton(row, textvariable=page_name, style="Page.TMenubutton")
    chooser.pack(side="left", fill="x", expand=True)
    tabs = ttk.Notebook(side, style="Pages.TNotebook")
    tabs.pack(fill="x")
    page = ttk.Frame(tabs, padding=8)
    geo_page = ttk.Frame(tabs, padding=8)
    trig_page = ttk.Frame(tabs, padding=8)
    calc_page = ttk.Frame(tabs, padding=8)
    phys_page = ttk.Frame(tabs, padding=8)
    matrix_page = ttk.Frame(tabs, padding=8)
    tabs.add(page, text="Equations")
    tabs.add(geo_page, text="Geometry")
    tabs.add(trig_page, text="Trigonometry")
    tabs.add(calc_page, text="Calculus")
    tabs.add(phys_page, text="Physics")
    tabs.add(matrix_page, text="Matrices")
    tool_pages = [ttk.Frame(tabs, padding=8) for _ in TOOLS]
    for tool_page, name in zip(tool_pages, ("Statistics", "Numerical", "Vectors")):
        tabs.add(tool_page, text=name)
    any_page, ANY = ttk.Frame(tabs, padding=8), len(tabs.tabs())
    tabs.add(any_page, text="Any Problem")          # the last page, but the first in the list
    names = [tabs.tab(k, "text") for k in range(ANY + 1)]
    first_page = saved["page"] if saved["start"] == "The last open page" else saved["start"]
    tabs.select(names.index(first_page) if first_page in names else ANY)

    def topics_of(name):
        """The topics of a page: {group: [topics]}. The group "" has no arrow of its own."""
        groups = {"Physics": PHYSICS_GROUPS, "Matrices": MATRIX_GROUPS,
                  "Geometry": {"": SHAPES}, "Trigonometry": {"": TRIG_TOPICS},
                  "Calculus": {"": CALCULATORS, "Formulas": CALCULUS},
                  **dict(zip(names[6:ANY], TOOLS.values()))}
        return groups.get(name, {})

    def page_list(parent):
        """The menu with the ten pages. The arrow next to a page opens its topics."""
        def add(menu, label, name, group="", topic=""):
            menu.add_radiobutton(label=label, variable=place, value=f"{name}|{topic}",
                                 command=lambda: go(name, group, topic))
        menu = tk.Menu(parent, tearoff=False)
        for name in (names[ANY], *names[:ANY]):
            groups = topics_of(name)
            if not groups:
                add(menu, name, name)
                continue
            inner = tk.Menu(menu, tearoff=False)
            menu.add_cascade(label=name, menu=inner)
            for group, topics in groups.items():
                part = inner
                if group:
                    part = tk.Menu(inner, tearoff=False)
                    if "" in groups:
                        inner.add_separator()
                    inner.add_cascade(label=group, menu=part)
                for k, topic in enumerate(topics):
                    label = topic.replace("Formulas: ", "")
                    add(part, label[0].upper() + label[1:], name, group, topic)
                    if k and k % 24 == 0:           # a long list goes on in a new column
                        part.entryconfig("end", columnbreak=True)
        return menu
    chooser.config(menu=page_list(chooser))

    # Any Problem: one box for everything, and buttons for the signs of a book
    ttk.Label(any_page, text="Write the problem as in the book", anchor="w").pack(fill="x")
    keys = ttk.Frame(any_page)
    keys.pack(fill="x", pady=(6, 2))
    keys.columnconfigure(tuple(range(7)), weight=1, uniform="k")
    for k, (name, text) in enumerate(ANY_KEYS):
        tk.Button(keys, text=name, font=font(11), padx=0, pady=1, takefocus=False,
                  command=lambda text=text: type_sign(text)
                  ).grid(row=k // 7, column=k % 7, sticky="ew", padx=1, pady=1)
    any_box = tk.Text(any_page, height=5, width=42, font=mono, undo=True, wrap="word")
    any_box.pack(fill="x", pady=(2, 6))
    ttk.Label(any_page, text="Examples", anchor="w").pack(fill="x")
    any_list = ttk.Combobox(any_page, values=list(ANY_EXAMPLES), state="readonly",
                            height=len(ANY_EXAMPLES))
    any_list.pack(fill="x", pady=(4, 0))

    ttk.Label(page, text="Equations (one equation or condition per line)",
              anchor="w").pack(fill="x")
    entry = tk.Text(page, height=5, width=42, font=mono, undo=True)
    entry.pack(fill="x", pady=(4, 8))

    ttk.Label(page, text="Examples", anchor="w").pack(fill="x")
    combo = ttk.Combobox(page, values=list(EXAMPLES), state="readonly")
    combo.pack(fill="x", pady=(4, 8))

    ttk.Label(page, text="Known values (leave the unknown empty)",
              anchor="w").pack(fill="x")
    row = ttk.Frame(page)
    row.pack(fill="x", pady=(4, 8))
    known = {}
    for name in VARS:
        ttk.Label(row, text=f"{name} =").pack(side="left")
        known[name] = ttk.Entry(row, width=8, font=mono)
        known[name].pack(side="left", padx=(2, 10))

    ttk.Label(page, text="Plot range from / to (empty = automatic)",
              anchor="w").pack(fill="x")
    row = ttk.Frame(page)
    row.pack(fill="x", pady=(4, 8))
    limits = []
    for _ in range(2):
        box = ttk.Entry(row, width=8, font=mono)
        box.pack(side="left", padx=(0, 10))
        limits.append(box)

    # Geometry tab: the list of shapes, and one box per quantity of the chosen shape
    ttk.Label(geo_page, text="Geometric Formulas: choose a shape", anchor="w").pack(fill="x")
    shape_box = ttk.Combobox(geo_page, values=list(SHAPES), state="readonly",
                             height=len(SHAPES))
    shape_box.pack(fill="x", pady=(4, 8))
    ttk.Label(geo_page, text="Enter what you know, leave the rest empty",
              anchor="w").pack(fill="x")
    grid = ttk.Frame(geo_page)
    grid.pack(fill="x", pady=(4, 0))
    grid.columnconfigure((0, 1, 2), weight=1, uniform="q")
    geo_entries = {}

    # Trigonometry tab: topic, formula, unit of the angles, and the input boxes
    ttk.Label(trig_page, text="Choose a topic", anchor="w").pack(fill="x")
    topic_box = ttk.Combobox(trig_page, values=TRIG_TOPICS, state="readonly",
                             height=len(TRIG_TOPICS))
    topic_box.pack(fill="x", pady=(4, 6))
    ttk.Label(trig_page, text="Formula", anchor="w").pack(fill="x")
    formula_box = ttk.Combobox(trig_page, state="disabled", height=10)
    formula_box.pack(fill="x", pady=(4, 6))
    row = ttk.Frame(trig_page)
    row.pack(fill="x")
    ttk.Label(row, text="Angles in:").pack(side="left")
    unit = options["angles"]
    for text in ("Degrees", "Radians"):
        ttk.Radiobutton(row, text=text, value=text, variable=unit).pack(side="left", padx=8)
    trig_grid = ttk.Frame(trig_page)
    trig_grid.pack(fill="x", pady=(4, 0))
    trig_grid.columnconfigure((0, 1, 2), weight=1, uniform="q")
    trig_entries = {}

    # Calculus tab: topic, formula, and the boxes of the calculator
    ttk.Label(calc_page, text="Choose a calculator or a list of formulas",
              anchor="w").pack(fill="x")
    calc_box = ttk.Combobox(calc_page, values=CALC_TOPICS, state="readonly", height=26)
    calc_box.pack(fill="x", pady=(4, 6))
    ttk.Label(calc_page, text="Formula", anchor="w").pack(fill="x")
    rule_box = ttk.Combobox(calc_page, state="disabled", height=16)
    rule_box.pack(fill="x", pady=(4, 6))
    calc_grid = ttk.Frame(calc_page)
    calc_grid.pack(fill="x")
    calc_grid.columnconfigure((0, 1, 2), weight=1, uniform="q")
    calc_entries = {}

    # Physics tab: topic and its boxes
    group_box = ttk.Combobox(phys_page, values=list(PHYSICS_GROUPS), state="readonly")
    group_box.pack(fill="x", pady=(6, 0))
    phys_box = ttk.Combobox(phys_page, state="readonly", height=22)
    phys_box.pack(fill="x", pady=(6, 6))
    phys_grid = ttk.Frame(phys_page)
    phys_grid.pack(fill="x")
    phys_grid.columnconfigure((0, 1, 2), weight=1, uniform="q")
    phys_entries = {}

    # Matrices tab: types or operations, the matrices A and B as text, and k and m
    matrix_group = ttk.Combobox(matrix_page, values=list(MATRIX_GROUPS), state="readonly")
    matrix_group.pack(fill="x", pady=(6, 0))
    matrix_box = ttk.Combobox(matrix_page, state="readonly", height=24)
    matrix_box.pack(fill="x", pady=(6, 6))
    ttk.Label(matrix_page, text="One row per line, spaces between elements",
              anchor="w", font=font(9)).pack(fill="x")
    row = ttk.Frame(matrix_page)
    row.pack(fill="x")
    row.columnconfigure((0, 1), weight=1, uniform="m")
    matrix_cells, matrix_entries = {}, {}
    for k, name in enumerate("AB"):
        matrix_cells[name] = ttk.Frame(row)
        matrix_cells[name].grid(row=0, column=k, sticky="ew", padx=(0, 4 - 4 * k))
        ttk.Label(matrix_cells[name], text=f"Matrix {name}", anchor="w",
                  font=font(9)).pack(fill="x")
        matrix_entries[name] = tk.Text(matrix_cells[name], height=6, width=12, font=mono,
                                       undo=True, wrap="none")
        matrix_entries[name].pack(fill="x")
    matrix_grid = ttk.Frame(matrix_page)
    matrix_grid.pack(fill="x")
    matrix_grid.columnconfigure((0, 1, 2), weight=1, uniform="q")
    matrix_numbers = {}
    matrix_shown = {"A": "", "B": ""}               # the last example in each box

    # Statistics, Numerical and Vectors: each has a list of groups, topics and boxes
    tools = []
    for tool_page, groups in zip(tool_pages, TOOLS.values()):
        first = ttk.Combobox(tool_page, values=list(groups), state="readonly")
        first.pack(fill="x", pady=(6, 0))
        second = ttk.Combobox(tool_page, state="readonly", height=16)
        second.pack(fill="x", pady=(6, 6))
        boxes = ttk.Frame(tool_page)
        boxes.pack(fill="x")
        boxes.columnconfigure((0, 1, 2), weight=1, uniform="q")
        tools.append((groups, first, second, boxes, {}))

    row = ttk.Frame(side)
    row.pack(fill="x", pady=4)
    save = ttk.Button(row, text="Save as PDF", state="disabled")
    save.pack(side="right", ipady=5, padx=(4, 0))
    clear = ttk.Button(row, text="Clear", width=6)
    clear.pack(side="right", ipady=5, padx=(4, 0))
    button = ttk.Button(row, text="Solve and Plot  (Ctrl+Enter)")
    button.pack(side="left", fill="x", expand=True, ipady=5)
    frame = ttk.Frame(side)
    frame.pack(fill="both", expand=True, pady=(8, 0))
    bar = ttk.Scrollbar(frame)
    bar.pack(side="right", fill="y")
    output = tk.Text(frame, width=42, font=font(12, "Consolas"), wrap="word",
                     state="disabled", yscrollcommand=bar.set)
    output.pack(side="left", fill="both", expand=True)
    bar.config(command=output.yview)

    fig = Figure(figsize=(7, 6), layout="constrained")
    canvas = FigureCanvasTkAgg(fig, right)
    toolbar = NavigationToolbar2Tk(canvas, right)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    def write(lines, kind=""):
        """kind: "good" for a result, "bad" if there is none. set_colors() gives the colors."""
        output.config(state="normal")
        output.delete("1.0", "end")
        for line in "\n".join(lines).split("\n") if lines else ():
            output.insert("end", line + "\n", "bad" if "✗" in line else kind)
        output.config(state="disabled")

    # answer: the queue for the answer that we wait for;  args, plot: of the last answer
    job = {"answer": None, "hold": False, "args": None, "plot": None}
    skip = []                                       # go() has already opened this page
    waiting, opened = [], {0, ANY}
    shown = {}                                      # what the PDF file will say

    def work(args, answer):
        needed = None                   # the text, and the lines that are missing in it
        try:
            solver, *rest = args
            result = (*solver(*rest), True)
        except UserError as err:
            if isinstance(err, MissingValues):
                needed = rest[0], err.lines
            result = str(err).split("\n"), None, False
        except Exception as err:
            result = ["Could not solve this.", f"{type(err).__name__}: {err}"], None, False
        answer.put((*result, needed))

    def poll(answer):
        if answer is not job["answer"]:
            return                      # cleared in the meantime: nobody wants this answer
        try:
            lines, plot, solved, needed = answer.get_nowait()
        except queue.Empty:
            root.after(100, poll, answer)
            return
        # with empty boxes the text only says what to type, so nothing is wrong yet
        typed = any(get_text(q).strip() for q in page_inputs() if q.winfo_ismapped())
        write(lines, "good" if solved else "bad" if typed else "")
        moving.clear()
        fig.page, job["plot"] = tabs.index("current"), plot
        try:
            draw_plot(plot, view=after.pop("view", None))
        except Exception as err:
            fig.clear()
            fig.handles = {}
            job["plot"] = None
            write(lines + ["", "✗ Could not draw the plot.", str(err)], "good")
            canvas.draw()
        button.config(state="normal")
        shown["lines"] = lines
        save.config(state="normal" if solved else "disabled")
        if needed and not waiting and any_box.get("1.0", "end") == needed[0]:
            ask_values(needed[0].split("\n"), needed[1])
        if waiting:                     # the user chose something else in the meantime
            waiting.clear()
            run()

    # ----- moving the arrows and the points of a plot with the mouse -----
    fig.handles, fig.page = {}, ANY                 # filled by movable()
    moving = {}                                     # empty when nothing is being moved
    after = {}                                      # the view for the next plot
    chosen = {"name": None}                         # the point with the arrows x, y, z

    def get_view():
        """The limits of all the axes, and in space also the direction of the view."""
        return [(ax.name, ax.get_position(), [getattr(ax, f"get_{s}lim")() for s in (
            "xyz" if ax.name == "3d" else "xy")],
            (ax.elev, ax.azim, getattr(ax, "roll", 0)) if ax.name == "3d" else None)
            for ax in fig.axes]

    def draw_plot(plot, view=None, turn=None):
        """
        Draws a result. With view (from get_view) the axes stay as they were, and only the
        arrows, the points and the curves change. turn is only the direction of the view.
        """
        fig.clear()
        fig.handles, fig.marks, fig.ends = {}, [], None
        fig.set_layout_engine("none" if view else "constrained")
        if not view:
            fig.kept = {}
            # text size follows the size of the window, on any screen
            size = fig.get_size_inches() * fig.dpi
            fig.set_dpi(max(60, min(size) / 6.5))
            fig.set_size_inches(size / fig.dpi, forward=False)
        if plot:
            plot(fig)
            set_plot_style(fig, options["grid"].get(), options["names"].get(),
                           CURVE_WIDTHS[options["width"].get()])
        natural = [q[2] for q in get_view()]        # what the plot would like to show
        if view and [q[0] for q in view] != [ax.name for ax in fig.axes]:
            draw_plot(plot)                         # another kind of plot: start again
            return natural
        for ax, (_, place, lims, angles) in zip(fig.axes, view or []):
            ax.set_position(place)
            if hasattr(ax, "_colorbar"):            # a scale of colors has its own limits
                continue
            if ax.name != "3d":
                ax.set_aspect("auto")
            else:
                turn = angles
            ax.set(**{f"{s}lim": lim for s, lim in zip("xyz", lims)})
        if turn and fig.axes and fig.axes[0].name == "3d":
            fig.axes[0].view_init(*turn)
        if chosen["name"] not in fig.handles:
            chosen["name"] = next(iter(fig.handles), None)
        draw_handles(fig, chosen["name"], moving.get("axis"))
        canvas.draw()
        return natural

    def near(event):
        """(name, axis) of the point, the arrow or the axis x, y, z under the mouse."""
        if toolbar.mode or fig.page != tabs.index("current"):
            return None
        mouse, found = np.array([event.x, event.y]), []

        def far(p, q, first=0):                     # distance to the part of p-q after first
            way = q - p
            k = np.clip((mouse - p) @ way / max(way @ way, 1e-9), first, 1)
            return np.linalg.norm(p + k * way - mouse) / screen.unit
        for name, h in fig.handles.items():
            screen = Screen(h.ax)
            p = screen.place(h.point)
            for k in range(len(h.names) if name == chosen["name"] else 0):
                q = screen.axis_end(h, k)
                if np.linalg.norm(q - p) > 14 * screen.unit and far(p, q, 0.55) < 8:
                    found.append((0, far(p, q, 0.55), name, k))
            if far(p, p) < 14:
                found.append((1, far(p, p), name, None))
            elif h.start is not None and far(screen.place(h.start), p) < 6:
                found.append((2, far(screen.place(h.start), p), name, None))
        return min(found, key=lambda q: q[:2])[2:] if found else None

    def grab(event):
        found = near(event)
        if event.button != 1 or not found or str(button["state"]) == "disabled":
            return
        h, axis = fig.handles[found[0]], found[1]
        if h.ax.name == "3d":                       # move the arrow, do not turn the plot
            h.ax.disable_mouse_rotation()
        # the view stays still while the arrow moves. A plot 10 wide moves in steps of 0.1
        moving.update(handle=h, axis=axis, screen=Screen(h.ax), view=get_view(),
                      digits=1 - int(np.floor(np.log10(np.ptp(h.ax.get_xlim()) / 3))),
                      start=(event.x, event.y), mouse=None, planned=False)
        chosen["name"] = h.name
        draw_handles(fig, h.name, axis)
        canvas.draw_idle()

    def drag(event):
        if not moving:
            canvas.get_tk_widget().config(cursor="hand2" if near(event) else "")
            return
        if not moving["mouse"] and np.hypot(event.x - moving["start"][0], event.y -
                                            moving["start"][1]) < 3 * moving["screen"].unit:
            return                                  # a click may shake a little
        moving["mouse"] = event.x, event.y
        if not moving["planned"]:                   # many events, but one drawing at a time
            moving["planned"] = True
            root.after(15, redraw)

    def page_boxes():
        """The boxes of the open page that the mouse can fill: {name: box}"""
        k = tabs.index("current")
        return {"equations": any_box if k else entry} if k in (0, ANY) else \
            matrix_entries if k == 5 else tools[k - 6][4]

    def get_text(box):
        return box.get("1.0", "end-1c") if isinstance(box, tk.Text) else box.get()

    def set_text(box, text):
        box.delete("1.0" if isinstance(box, tk.Text) else 0, "end")
        box.insert("1.0" if isinstance(box, tk.Text) else 0, text)
        if not isinstance(box, tk.Text):            # smaller letters, to see x, y and z
            size = len(text)
            box.config(font=font(13 if size < 11 else 10 if size < 16 else 8, "Consolas"))

    def redraw():
        """Writes the new numbers in the boxes, solves again and draws again."""
        if not moving or not moving["mouse"]:
            return
        moving["planned"] = False
        h, axis, screen = moving["handle"], moving["axis"], moving["screen"]
        shift = screen.point(moving["mouse"], h.point, axis) - \
            screen.point(moving["start"], h.point, axis)
        digits = moving["digits"]
        boxes, old = page_boxes(), {}
        try:
            texts = h.write(h.point + shift, digits, axis)
            close = texts.pop("near", None)
            old = {s: get_text(boxes[s]) for s in texts}
            if old == texts:
                return
            for s, text in texts.items():
                set_text(boxes[s], text)
            solver, *rest = task()
            lines, plot = solver(*rest, close) if close else solver(*rest)
        except UserError:                           # such as the zero vector: stay where it was
            for s, text in old.items():
                set_text(boxes[s], text)
            return
        write(lines, "good")
        job.update(args=(solver, *rest), plot=plot)
        shown.update(problem(), lines=lines)
        moving.update(moved=True, plot=plot, close=close,
                      natural=draw_plot(plot, moving["view"]))
        if h.name not in fig.handles:               # another box was changed to 3D
            release()

    def release(_event=None):
        """The mouse button is up. The view changes only if the result left it."""
        if not moving:
            return
        if moving["planned"]:                       # the last place of the mouse
            redraw()
        if not moving:
            return
        now = dict(moving)
        moving.clear()
        for ax in fig.axes:
            if ax.name == "3d":
                ax.mouse_init()                     # the plot can turn again
        if not now.get("moved"):
            draw_handles(fig, chosen["name"])
            canvas.draw_idle()
            return
        fits = still_fits(now["view"], now["natural"])
        if now["close"]:                            # only a quick answer until now
            if fits:
                after["view"] = now["view"]
            run(quiet=True)
        elif fits:
            draw_handles(fig, chosen["name"])
            canvas.draw_idle()
        else:
            draw_plot(now["plot"], turn=now["view"][0][3])

    def still_fits(view, natural):
        """Is everything inside the axes, and not too small to see?"""
        if len(fig.axes) != len(view):
            return False
        for h in fig.handles.values():
            low, high = np.transpose(view[fig.axes.index(h.ax)][2])
            more = 0.15 * (high - low) if h.ax.name == "3d" else 0  # space has no sharp edge
            points = np.array([h.point] if fig.ends is None else [h.point, *fig.ends])
            if (points < low - more).any() or (points > high + more).any():
                return False
        if fig.ends is not None:
            return np.ptp(fig.ends, axis=0).max() > 0.15 * np.ptp(view[0][2], axis=1).max()
        for (_, _, lims, _), wish in zip(view, natural):
            (low, high), (a, b) = np.transpose(lims), np.transpose(wish)
            if (a < low - 0.3 * (high - low)).any() or (b > high + 0.3 * (high - low)).any() \
                    or (b - a).max() < 0.2 * (high - low).max():
                return False
        return True

    canvas.mpl_connect("button_press_event", grab)
    canvas.mpl_connect("motion_notify_event", drag)
    canvas.mpl_connect("button_release_event", release)

    def fit_page():
        """The page is only as high as it needs, so the result gets the rest."""
        root.update_idletasks()
        tabs.config(height=root.nametowidget(tabs.select()).winfo_reqheight())

    def task():
        """What the open page has to solve: (function, value, value...)"""
        k = tabs.index("current")
        if k == ANY:
            return solve_any, any_box.get("1.0", "end")
        if k == 1:
            return (solve_geometry, shape_box.get(),
                    {k: e.get() for k, e in geo_entries.items()})
        if k == 2:
            return (solve_trig, topic_box.get(), current_formula(),
                    {k: e.get() for k, e in trig_entries.items()}, unit.get() == "Degrees")
        if k == 3:
            return (solve_calc, calc_box.get(), max(rule_box.current(), 0),
                    {k: e.get() for k, e in calc_entries.items()})
        if k == 4:
            return solve_physical, phys_box.get(), {k: e.get() for k, e in phys_entries.items()}
        if k == 5:
            texts = {k: e.get("1.0", "end") for k, e in matrix_entries.items()}
            if matrix_box.get() in ALL_OPERATIONS:
                numbers = {k: e.get() for k, e in matrix_numbers.items()}
                return solve_operation, matrix_box.get(), {**texts, **numbers}
            return solve_matrix, matrix_box.get(), texts["A"]
        if k > 5:
            _, _, second, _, entries = tools[k - 6]
            return solve_tool, second.get(), {k: e.get() for k, e in entries.items()}
        user_range = None
        texts = [normalize(b.get()).strip() for b in limits]
        if any(texts):
            try:
                user_range = tuple(float(s) for s in texts)
                if user_range[0] >= user_range[1]:
                    raise ValueError
            except ValueError:
                raise UserError("The plot range needs two numbers, the first smaller "
                                "than the second.") from None
        return (solve_text, entry.get("1.0", "end"), {k: e.get() for k, e in known.items()},
                user_range)

    def problem():
        """The page, and what stands in its boxes, for the PDF file."""
        k = tabs.index("current")
        if k in (0, ANY):
            lines = get_text(any_box if k else entry).strip().split("\n")
            lines += [f"{s} = {e.get()}" for s, e in known.items() if not k and e.get().strip()]
            return {"page": tabs.tab(k, "text"), "problem": lines}
        lists, boxes = {1: ([shape_box], geo_entries), 2: ([topic_box, formula_box], trig_entries),
                        3: ([calc_box, rule_box], calc_entries), 4: ([phys_box], phys_entries),
                        5: ([matrix_box], matrix_numbers)}.get(k) or (
                            [tools[k - 6][2]], tools[k - 6][4])
        lines = [q.get() for q in lists if q.get()]
        for s, e in matrix_entries.items() if k == 5 else ():
            if matrix_cells[s].winfo_manager():         # B is hidden if it is not needed
                lines += [f"{s} =", *("    " + q for q in get_text(e).strip().split("\n"))]
        for e in boxes.values():
            if e.get().strip():                     # its name, and its letter if it has one
                name, *letter = [q["text"] for q in e.master.winfo_children()
                                 if q.winfo_class() == "TLabel"]
                lines.append(f"{name}:  " + " ".join([*letter, e.get()]))
        if k == 2 and boxes:
            lines.append("Angles in " + unit.get().lower())
        return {"page": tabs.tab(k, "text"), "problem": lines}

    def page_inputs():
        """The boxes of the open page that the user can write in."""
        k = tabs.index("current")
        if k == 0:
            return [entry, *known.values(), *limits]
        if k == ANY:
            return [any_box]
        if k == 5:
            return [*matrix_entries.values(), *matrix_numbers.values()]
        named = {1: geo_entries, 2: trig_entries, 3: calc_entries, 4: phys_entries}
        return [q for q in (named[k] if k in named else tools[k - 6][4]).values()
                if not isinstance(q, ttk.Combobox)]

    def clear_page():
        """Empties the boxes of the open page, the result and the plot."""
        boxes = page_inputs()
        for box in boxes:
            if isinstance(box, tk.Text):            # one Ctrl+Z brings the text back
                box.edit_separator()
            set_text(box, "")
        for examples in (combo, any_list):
            examples.set("")
        # if it is still solving: see poll()
        job.update(answer=None, args=None, plot=None)
        for q in (waiting, moving, after):
            q.clear()
        button.config(state="normal")
        save.config(state="disabled")
        write([])
        draw_plot(None)
        if boxes:
            boxes[0].focus_set()

    # ----- the menus -----
    def edit(sign):
        """Cut, copy and the like, in the box where the cursor is."""
        try:
            box = root.focus_get()
        except KeyError:                            # an open list
            return
        if not isinstance(box, (tk.Text, ttk.Entry)):
            box = next(iter(page_inputs()), output)
        marked = box.tag_ranges("sel") if isinstance(box, tk.Text) else box.selection_present()
        if sign == "<<Copy>>" and not marked:       # then a marked part of the solution
            box = output
        box.event_generate(sign)

    def copy_solution():
        root.clipboard_clear()
        root.clipboard_append(get_text(output).strip())

    def shortcut(event):
        """Ctrl+S and Ctrl+N. Also Ctrl+C and the like while the keyboard writes Arabic."""
        key = event.keysym.lower()
        if sys.platform == "win32" and event.state & 0x20000:
            return                                  # AltGr writes signs on some keyboards
        if not (len(key) == 1 and key.isascii()) and sys.platform == "win32" \
                and chr(event.keycode) in "ACNSVXZ":
            key = chr(event.keycode).lower()        # the place of the key, not its letter
            if key in EDIT_KEYS:
                edit(EDIT_KEYS[key])
        if key == "s":
            save.invoke()
        elif key == "n":
            clear_page()

    def set_fonts():
        for (size, family, *_), kind in fonts.items():
            kind.config(size=scaled(size))
            if family == "Consolas":
                kind.config(family=options["font"].get())
        root.after_idle(fit_page)

    def set_colors():
        """Shows the colors of the text. A dark paper gets light letters."""
        light = sum(k * v for k, v in zip((0.3, 0.6, 0.1), root.winfo_rgb(colors["paper"])))
        output.config(bg=colors["paper"], fg="black" if light > 0x8000 else "white")
        for kind in ("good", "bad"):
            output.tag_config(kind, foreground=colors[kind] if options["colored"].get() else "")
        for box in (any_box, entry, *matrix_entries.values()):
            box.config(fg=colors["typed"], insertbackground=colors["typed"])
        ttk.Style().configure("TEntry", foreground=colors["typed"])
        set_plot_colors(*(colors[q] for q in ("first", "second", "third", "points")))

    def set_digits():
        global DIGITS
        DIGITS = DIGIT_NAMES[options["digits"].get()]

    def set_top():
        root.attributes("-topmost", options["top"].get())

    def draw_again():
        """The same plot after a change in the settings."""
        if job["plot"] and str(button["state"]) != "disabled" and not moving:
            view = get_view()
            draw_plot(job["plot"], turn=view[0][3] if view else None)

    def solve_again():
        """The same problem again, not what the user has typed since then."""
        if str(button["state"]) == "disabled":
            waiting.append(True)
        elif job["args"]:
            if job["plot"]:
                after["view"] = get_view()
            start(job["args"], quiet=True, again=True)

    def save_settings(quiet=False):
        try:
            write_settings({**{name: q.get() for name, q in options.items()}, "colors": colors,
                            "page": saved["page"], "place": saved["place"]})
        except OSError as err:
            if not quiet:
                messagebox.showwarning(
                    "Settings", "The new settings work now, but they could not be "
                    f"saved for the next time:\n{err.strerror}", parent=root)

    # what to do at once after a change. The others are read when they are needed
    changes = {"size": (set_fonts,), "font": (set_fonts,), "digits": (set_digits, solve_again),
               "colored": (set_colors,), "width": (draw_again,), "grid": (draw_again,),
               "names": (draw_again,), "top": (set_top,)}

    def change(name):
        for action in changes.get(name, ()):
            action()
        save_settings()

    def change_colors(new):
        """new: {part: color}"""
        old = dict(colors)
        colors.update(new)
        set_colors()
        if any(old[q] != colors[q] for q in ("first", "second", "third", "points")):
            solve_again()                           # some results keep the colors of their arrows
        save_settings()

    def normal_colors():
        change_colors({name: normal for name, (_, normal) in COLOR_PARTS.items()})

    def normal_settings():
        for name, (_, normal, *_) in (*CHOICES.items(), *SWITCHES.items()):
            options[name].set(normal)
        for action in (set_fonts, set_digits, set_top, normal_colors, solve_again):
            action()

    def color_window():
        """A window with a button for each color. A change shows at once in the program."""
        if job.get("colors") and job["colors"].winfo_exists():
            job["colors"].lift()
            return
        window = job["colors"] = tk.Toplevel(root)
        window.title("Colors")
        window.transient(root)
        window.resizable(False, False)
        window.geometry(f"+{right.winfo_rootx() + 30}+{right.winfo_rooty() + 30}")
        body = ttk.Frame(window, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text="Press a color to change it").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        buttons = {}

        def show_colors():
            for name, q in buttons.items():
                q.config(bg=colors[name], activebackground=colors[name])

        def pick_color(name):
            color = colorchooser.askcolor(colors[name], parent=window,
                                          title=COLOR_PARTS[name][0])[1]
            if color:
                ready.set("")
                change_colors({name: str(color)})
                show_colors()

        def pick_ready(_event=None):
            normal = {name: color for name, (_, color) in COLOR_PARTS.items()}
            change_colors({**normal, **READY_COLORS[ready.get()]})
            show_colors()
        for k, (name, (title, _)) in enumerate(COLOR_PARTS.items(), 1):
            ttk.Label(body, text=title).grid(row=k, column=0, sticky="w", pady=3, padx=(0, 24))
            buttons[name] = tk.Button(body, width=10, relief="solid", bd=1, cursor="hand2",
                                      command=lambda name=name: pick_color(name))
            buttons[name].grid(row=k, column=1, sticky="ew", pady=3)
        ttk.Label(body, text="Ready colors").grid(row=20, column=0, sticky="w", pady=(14, 0))
        ready = ttk.Combobox(body, values=list(READY_COLORS), state="readonly", width=20)
        ready.grid(row=20, column=1, sticky="ew", pady=(14, 0))
        ready.bind("<<ComboboxSelected>>", pick_ready)
        ttk.Button(body, text="Normal colors",
                   command=lambda: (ready.set("Normal"), pick_ready())).grid(
            row=21, column=0, sticky="w", pady=(14, 0))
        ttk.Button(body, text="Close", command=window.destroy).grid(
            row=21, column=1, sticky="e", pady=(14, 0))
        window.bind("<Escape>", lambda _event: window.destroy())
        show_colors()

    def whole_screen(new=None):
        """Is the window as large as the screen? With new=True it becomes so."""
        try:                                        # Windows and macOS
            return root.state("zoomed") if new else root.state() == "zoomed"
        except tk.TclError:                         # Linux
            return root.attributes("-zoomed", True) if new else False

    def place_window():
        """The size and the place of the window at the start."""
        if options["window"].get() == "Normal":
            return
        found = re.fullmatch(r"(\d+)x(\d+)\+(\d+)\+(\d+)", saved["place"])
        if options["window"].get() == "Whole screen" or saved["place"] == "whole":
            whole_screen(True)
        elif found:
            wide, high, left, top = map(int, found.groups())
            seen = left < root.winfo_screenwidth() - 100 and top < root.winfo_screenheight() - 100
            root.geometry(f"{wide}x{high}" + (f"+{left}+{top}" if seen else ""))

    def leave():
        """Closes the program, and remembers the page and the window if Settings says so."""
        if options["window"].get() == "As I left it" or \
                options["start"].get() == "The last open page":
            saved["page"] = page_name.get()
            saved["place"] = "whole" if whole_screen() else root.geometry()
            save_settings(quiet=True)
        root.destroy()

    def enter_key(event):
        if options["enter"].get() and event.widget in page_inputs():
            run()

    def show_about():
        messagebox.showinfo("About", f"Equation Solver\nVersion {VERSION}\n\nSolves math problems, "
                            "shows the steps and draws the result.\n\nMade by najebnader\n"
                            f"License: MIT\n{PROJECT}", parent=root)

    def show_version():
        from importlib.metadata import version
        parts = [f"{q}  {version(q)}" for q in ("sympy", "numpy", "scipy", "matplotlib")]
        messagebox.showinfo("Version", f"Equation Solver\nVersion {VERSION}  ({VERSION_DATE})\n\n"
                            f"Python  {sys.version.split()[0]}\n"
                            f"Tk  {root.tk.call('info', 'patchlevel')}\n" + "\n".join(parts),
                            parent=root)

    def make_menus():
        bar = tk.Menu(root, tearoff=False)

        def add(name, items, **more):
            """items: (text, keys, function), or None for a line between two groups"""
            menu = tk.Menu(bar, tearoff=False, **more)
            for item in items:
                if item is None:
                    menu.add_separator()
                else:
                    menu.add_command(label=item[0], accelerator=item[1], command=item[2])
            bar.add_cascade(label=name, menu=menu, underline=0)
            return menu

        def choices(parent, name):
            title, _, values = CHOICES[name]
            menu = tk.Menu(parent, tearoff=False)
            for value in values:
                if name != "font" or value in families(root) or value == "Consolas":
                    menu.add_radiobutton(label=value, variable=options[name], value=value,
                                         command=lambda: change(name))
            parent.add_cascade(label=title, menu=menu)
        file = add("File", [
            ("New problem", "Ctrl+N", clear_page), ("Save as PDF...", "Ctrl+S", save_as), None,
            ("Exit", "", leave)],
            postcommand=lambda: file.entryconfig(1, state=str(save["state"])))
        add("Edit", [
            ("Undo", "Ctrl+Z", lambda: edit("<<Undo>>")), None,
            ("Cut", "Ctrl+X", lambda: edit("<<Cut>>")),
            ("Copy", "Ctrl+C", lambda: edit("<<Copy>>")),
            ("Paste", "Ctrl+V", lambda: edit("<<Paste>>")),
            ("Select all", "Ctrl+A", lambda: edit("<<SelectAll>>")), None,
            ("Copy the solution", "", copy_solution)])
        bar.add_cascade(label="Problems", menu=page_list(bar), underline=0)
        more = add("Settings", [("Colors...", "", color_window), None])
        for name in SETTINGS_ORDER:
            if name is None:
                more.add_separator()
            elif name in CHOICES:
                choices(more, name)
            else:
                more.add_checkbutton(label=SWITCHES[name][0], variable=options[name],
                                     command=lambda name=name: change(name))
        more.add_separator()
        more.add_command(label="Normal settings", command=normal_settings)
        add("Help", [("About", "", show_about), ("Version", "", show_version), None,
                     ("Project page on GitHub", "", lambda: webbrowser.open(PROJECT))])
        root.config(menu=bar)

    def save_as():
        """Asks for a name, and writes the solution that is on the screen."""
        now = dict(shown)
        picture = plot_picture(fig) if fig.axes and options["pdf_plot"].get() else None
        path = filedialog.asksaveasfilename(
            parent=root, title="Save the solution as PDF", initialfile="solution.pdf",
            defaultextension=".pdf", filetypes=[("PDF file", "*.pdf")])
        if not path:
            return
        try:
            write_pdf(path, now["page"], now["problem"], now["lines"], picture,
                      options["paper"].get(), options["pdf_date"].get())
        except OSError as err:
            messagebox.showerror("Save as PDF", f"Could not save this file:\n{path}\n\n"
                                 f"{err.strerror}\n\nIf it is open in another program, close it "
                                 "there, or choose another name.", parent=root)
            return
        wish = options["saved"].get()
        if wish == "Never open it":
            messagebox.showinfo("Save as PDF", f"The solution is saved in:\n{path}", parent=root)
        elif wish == "Always open it" or messagebox.askyesno(
                "Save as PDF", f"The solution is saved in:\n{path}\n\n"
                "Do you want to open it now?", parent=root):
            try:
                open_file(path)
            except OSError as err:
                messagebox.showerror("Save as PDF", f"Could not open it: {err.strerror}\n"
                                     f"The file is here:\n{path}", parent=root)

    def topic_list(k):
        """The list on page k that holds its topics, or None."""
        return tools[k - 6][2] if 5 < k < ANY else {
            1: shape_box, 2: topic_box, 3: calc_box, 4: phys_box, 5: matrix_box}.get(k)

    def go(name, group="", topic=""):
        """Opens a page, and one of its topics: what the menu Problems does."""
        k, topics = names.index(name), topic_list(names.index(name))
        if not topic or k in opened and topic == topics.get():
            tabs.select(k)                          # what the user typed there stays
            return
        opened.add(k)
        if tabs.index("current") != k:
            skip.append(True)
            tabs.select(k)
        pick_first, box = {4: (pick_group, group_box), 5: (pick_matrix_group, matrix_group)}.get(
            k, (pick_tool_group, tools[k - 6][1]) if k > 5 else (None, None))
        if pick_first:
            job["hold"] = True                      # do not solve the first topic of the group
            box.set(group)
            pick_first()
            job["hold"] = False
        topics.set(topic)
        {1: pick_shape, 2: pick_topic, 3: pick_calc, 4: pick_physics, 5: pick_matrix}.get(
            k, pick_tool)()

    def run(_event=None, quiet=False):
        if job["hold"]:
            return "break"
        k = tabs.index("current")
        place.set(f"{names[k]}|{topic_list(k).get() if topic_list(k) else ''}")
        root.after_idle(fit_page)
        if str(button["state"]) == "disabled":
            waiting.append(True)
            return "break"
        try:
            start(task(), quiet)
        except UserError as err:
            after.clear()
            save.config(state="disabled")
            job.update(args=None, plot=None)
            write([str(err)], "bad")
        return "break"

    def start(args, quiet=False, again=False):
        button.config(state="disabled")
        save.config(state="disabled")
        job["args"] = args
        if not again:
            shown.update(problem())
        if not quiet:
            write(["Solving..."])
        job["answer"] = queue.Queue()
        threading.Thread(target=work, args=(args, job["answer"]), daemon=True).start()
        root.after(100, poll, job["answer"])

    def make_boxes(parent, entries, fields, wide=(), choices={}):
        """One input box for each (symbol, name); wide ones take a whole row.
        A symbol in choices gets a list to choose from."""
        for child in parent.winfo_children():
            child.destroy()
        entries.clear()
        place = 0                                   # three places in each row
        for s, name in fields:
            size = 3 if s in wide else 1
            cell = ttk.Frame(parent)
            cell.grid(row=place // 3, column=place % 3, columnspan=size, sticky="ew",
                      padx=3, pady=3)
            place += size
            ttk.Label(cell, text=name, anchor="w", font=font(9)).pack(fill="x")
            if s in choices:
                entries[s] = ttk.Combobox(cell, values=choices[s], state="readonly")
            else:
                if size == 1 and not s.startswith("range"):
                    ttk.Label(cell, text=f"{s} =").pack(side="left")
                entries[s] = ttk.Entry(cell, width=7, font=mono)
            entries[s].pack(side="left", fill="x", expand=True)

    def pick_shape(_event=None):
        """Builds the boxes for the chosen shape and shows its formulas."""
        make_boxes(grid, geo_entries,
                   [(s, name) for s, name, _ in SHAPES[shape_box.get()]["items"]])
        run()

    def current_formula():
        group = IDENTITIES.get(topic_box.get())
        return group[formula_box.current()] if group else ""

    def pick_topic(_event=None):
        """Fills the formula list of the chosen topic, then shows it."""
        group = IDENTITIES.get(topic_box.get(), [])
        formula_box.config(state="readonly" if group else "disabled",
                           values=[trig_text(q) for q in group])
        formula_box.set(trig_text(group[0]) if group else "")
        pick_formula()

    def pick_formula(_event=None):
        """Shows the boxes that the formula needs and keeps the typed values."""
        typed = {k: e.get() for k, e in trig_entries.items()}
        make_boxes(trig_grid, trig_entries,
                   trig_fields(topic_box.get(), current_formula()))
        if topic_box.get() in IDENTITIES:
            for k, e in trig_entries.items():
                e.insert(0, typed.get(k, ""))
            if len({bool(e.get()) for e in trig_entries.values()}) > 1:
                write(["Fill in all the boxes, then press Solve and Plot."])
                return
        run()

    def pick_calc(_event=None):
        """Fills the formula list of the chosen calculus topic, then shows it."""
        group = [formula_text(q) for q, *_ in CALCULUS.get(calc_box.get(), [])]
        rule_box.config(state="readonly" if group else "disabled", values=group)
        rule_box.set(group[0] if group else "")
        pick_rule()

    def pick_rule(_event=None):
        """Builds the boxes, filled with an example that the user can change."""
        _, fields = calc_fields(calc_box.get(), max(rule_box.current(), 0))
        make_boxes(calc_grid, calc_entries, [(s, name) for s, name, _ in fields], WIDE)
        for s, _, value in fields:
            calc_entries[s].insert(0, value)
        run()

    def pick_group(_event=None):
        """Fills the list of topics, then shows the first one."""
        topics = list(PHYSICS_GROUPS[group_box.get()])
        phys_box.config(values=topics)
        phys_box.set(topics[0])
        pick_physics()

    def pick_physics(_event=None):
        """Builds the boxes of the topic, filled with an example to change."""
        boxes = physical_boxes(phys_box.get())
        make_boxes(phys_grid, phys_entries, [(s, name) for s, name, _ in boxes],
                   ("f", "system"), {"system": list(SYSTEMS)})
        for s, _, value in boxes:
            phys_entries[s].insert(0, value)
        if "system" in phys_entries:
            phys_entries["system"].set(boxes[0][2])
            phys_entries["system"].bind("<<ComboboxSelected>>", pick_system)
        run()

    def pick_system(_event=None):
        """Other coordinates: new names and example ranges for the three boxes."""
        names, _, _, ranges = SYSTEMS[phys_entries["system"].get()]
        for k in range(3):
            box = phys_entries[f"range{k}"]
            box.master.winfo_children()[0].config(text=f"{names[k]} from, to")
            box.delete(0, "end")
            box.insert(0, ranges[k])
        run()

    def pick_matrix_group(_event=None):
        """Fills the list of types or operations, then shows the first one."""
        names = MATRIX_GROUPS[matrix_group.get()]
        matrix_box.config(values=names)
        matrix_box.set(names[0])
        pick_matrix()

    def set_matrix(name, text):
        matrix_shown[name] = text
        matrix_entries[name].delete("1.0", "end")
        matrix_entries[name].insert("1.0", text)

    def pick_matrix(_event=None):
        """
        Shows the boxes that the choice needs. A type brings its example. An operation
        keeps the matrices that the user typed and only replaces an old example.
        """
        name = matrix_box.get()
        needs = ALL_OPERATIONS[name][0] if name in ALL_OPERATIONS else "A"
        matrix_cells["A"].grid_configure(columnspan=1 if "B" in needs else 2)
        if "B" in needs:
            matrix_cells["B"].grid()
        else:
            matrix_cells["B"].grid_remove()
        typed = {k: e.get() for k, e in matrix_numbers.items()}
        make_boxes(matrix_grid, matrix_numbers,
                   [(s, f"Number {s}") for s in "km" if s in needs])
        for s, box in matrix_numbers.items():
            box.insert(0, typed.get(s) or {"k": "2", "m": "3"}[s])
        if name in ALL_TYPES:
            set_matrix("A", ALL_TYPES[name][2])
        elif name in ALL_OPERATIONS:
            for s, text in zip("AB", operation_example(name)):
                now = matrix_entries[s].get("1.0", "end").strip()
                if now in ("", matrix_shown[s].strip()):
                    set_matrix(s, text)
        run()

    def pick_tool_group(_event=None):
        """Fills the list of topics of the open page, then shows the first one."""
        groups, first, second, _, _ = tools[tabs.index("current") - 6]
        topics = list(groups[first.get()])
        second.config(values=topics)
        second.set(topics[0])
        pick_tool()

    def pick_tool(_event=None):
        """Builds the boxes of the topic, filled with an example to change."""
        _, _, second, boxes, entries = tools[tabs.index("current") - 6]
        fields = ALL_TOOLS[second.get()][0]
        make_boxes(boxes, entries, [(s, name) for s, name, _ in fields], TOOLS_WIDE)
        for s, _, value in fields:
            entries[s].insert(0, value)
        run()

    def open_tab(_event=None):
        """The first time a tab opens, show its first item."""
        page_name.set(tabs.tab("current", "text"))
        root.title(f"Equation Solver - {page_name.get()}")
        if skip:
            skip.clear()
            return
        if tabs.index("current") in opened:         # show its own result again
            run()
            return
        opened.add(tabs.index("current"))
        if tabs.index("current") > 5:
            groups, first, *_ = tools[tabs.index("current") - 6]
            if not first.get():
                first.set(next(iter(groups)))
                pick_tool_group()
        if tabs.index("current") == 1 and not geo_entries:
            pick_shape()
        elif tabs.index("current") == 2 and not topic_box.get():
            topic_box.set(VALUES)
            pick_topic()
        elif tabs.index("current") == 3 and not calc_box.get():
            calc_box.set(CALC_TOPICS[0])
            pick_calc()
        elif tabs.index("current") == 4 and not phys_box.get():
            group_box.set(next(iter(PHYSICS_GROUPS)))
            pick_group()
        elif tabs.index("current") == 5 and not matrix_box.get():
            matrix_group.set(next(iter(MATRIX_GROUPS)))
            set_matrix("A", "2 1\n1 2")
            pick_matrix_group()

    def type_sign(text):
        """Writes a sign in the box, and goes to its first empty place."""
        if any_box.tag_ranges("sel"):               # a marked part goes into the sign
            old = any_box.get("sel.first", "sel.last")
            any_box.delete("sel.first", "sel.last")
            if text.count(BLANK) == 1 and old != BLANK:
                text = text.replace(BLANK, old)
        place = any_box.index("insert")
        any_box.insert(place, text)
        any_box.focus_set()
        if BLANK in text:
            any_box.mark_set("insert", place)
            next_blank()

    def next_blank(_event=None):
        """The Tab key marks the next empty place, so that typing fills it."""
        found = any_box.search(BLANK, "insert")     # goes on from the start at the end
        if found:
            any_box.tag_remove("sel", "1.0", "end")
            any_box.tag_add("sel", found, f"{found}+1c")
            any_box.mark_set("insert", f"{found}+1c")
            any_box.see("insert")
        return "break"

    def ask_values(lines, needed):
        """Writes a line for each missing value above the question, to be filled in."""
        empty = [q for q in lines if re.search(rf"=\s*{BLANK}\s*$", q)]
        new = [q for q in needed                    # not twice for the same function
               if not any(q[q.index("(") - 1:q.index("(") + 1] in old for old in empty)]
        place = next((k for k, q in enumerate(lines, 1) if q.strip() and "=" not in q), 1)
        any_box.insert(f"{place}.0", "".join(q + "\n" for q in new))
        any_box.focus_set()
        any_box.mark_set("insert", "1.0")
        next_blank()

    def pick_any(_event):
        set_text(any_box, ANY_EXAMPLES[any_list.get()])
        run()

    def pick(_event):
        entry.delete("1.0", "end")
        entry.insert("1.0", EXAMPLES[combo.get()])
        for box in [*known.values(), *limits]:
            box.delete(0, "end")
        run()

    button.config(command=run)
    save.config(command=save_as)
    clear.config(command=clear_page)
    make_menus()
    root.bind_all("<Control-KeyPress>", shortcut)
    root.bind_class("TEntry", "<Return>", enter_key)
    root.protocol("WM_DELETE_WINDOW", leave)
    combo.bind("<<ComboboxSelected>>", pick)
    shape_box.bind("<<ComboboxSelected>>", pick_shape)
    shape_box.set(next(iter(SHAPES)))
    topic_box.bind("<<ComboboxSelected>>", pick_topic)
    formula_box.bind("<<ComboboxSelected>>", pick_formula)
    group_box.bind("<<ComboboxSelected>>", pick_group)
    phys_box.bind("<<ComboboxSelected>>", pick_physics)
    calc_box.bind("<<ComboboxSelected>>", pick_calc)
    rule_box.bind("<<ComboboxSelected>>", pick_rule)
    tabs.bind("<<NotebookTabChanged>>", open_tab)
    root.bind_all("<Control-Return>", run)
    entry.bind("<Control-Return>", run)
    matrix_box.bind("<<ComboboxSelected>>", pick_matrix)
    for _, first, second, _, _ in tools:
        first.bind("<<ComboboxSelected>>", pick_tool_group)
        second.bind("<<ComboboxSelected>>", pick_tool)
    matrix_group.bind("<<ComboboxSelected>>", pick_matrix_group)
    for box in matrix_entries.values():
        box.bind("<Control-Return>", run)
    any_list.bind("<<ComboboxSelected>>", pick_any)
    any_box.bind("<Control-Return>", run)
    any_box.bind("<Tab>", next_blank)
    entry.insert("1.0", EXAMPLES["Quadratic"])
    any_box.insert("1.0", next(iter(ANY_EXAMPLES.values())))
    any_box.focus_set()
    for action in (set_fonts, set_colors, set_digits, set_top, place_window, open_tab):
        action()
    root.mainloop()


if __name__ == "__main__":
    mp.freeze_support()          # needed when building an exe
    main()
