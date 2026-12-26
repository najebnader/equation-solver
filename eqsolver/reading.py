"""
Reads what the user types: equations, numbers, lists and functions. A mistake of the user
is a UserError with a clear message.
"""
import re

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr,
    rationalize, standard_transformations)

from .formatting import is_real, number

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


# Real symbols: calculus here works with real numbers only
RX, RY = sp.symbols("x y", real=True)
RN = sp.Symbol("n", integer=True)
INFINITE = re.compile(r"^([+-]?)\s*(?:inf|infinity|oo|∞)$", re.I)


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


# The topics of Sections 13 to 15 all work in the same way. Each function gets
# the typed texts, such as {"n": "10"}, and returns the lines and a plot.
def read_num(text, label, default=None):
    """A real number. Also accepts 1e-6."""
    text = re.sub(r"^\s*([+-]?[\d.]+)[eE]([+-]?\d+)\s*$", r"\1*10^(\2)", normalize(text or ""))
    value = float(read_point(text, label, default))
    if not np.isfinite(value):
        raise UserError(f"{label} is too large.")
    return value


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
