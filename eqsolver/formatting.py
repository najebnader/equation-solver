"""
Numbers and formulas as text: number(), show(), calc_text() and tables. It uses no other file.
"""
import re

import numpy as np
import sympy as sp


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
    try:
        c = complex(value)
    except TypeError:                               # not a number, as |x|' at the corner
        return False
    return abs(c.imag) < 1e-9 * max(1.0, abs(c))


def rounded(value, digits):
    """The text of a rounded number, without zeros at the end: 2.50 becomes 2.5"""
    text = f"{round(float(value), digits) + 0.0:.{max(digits, 0)}f}"
    return re.sub(r"\.?0+$", "", text) if digits > 0 else text


def typed_text(e):
    """An exact number as the user would type it: 5/2 becomes 2.5 and 1/3 stays 1/3."""
    text = f"{float(e):.10g}" if e.is_Rational else ""
    return text if text and "e" not in text and sp.Rational(text) == e else \
        show(e).replace(" ", "")


def long_number(v):
    """10 significant digits without e, because 1e-05x cannot be read again."""
    return np.format_float_positional(v, precision=10, unique=False, fractional=False, trim="-")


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


def trig_text(s):
    """Nicer text:  sin(A)^2 becomes sin²(A)  and  sqrt(3)/2 becomes √3/2."""
    s = s if isinstance(s, str) else show(s)
    s = re.sub(r"\b(sin|cos|tan|cot|sec|csc)\((\w+)\)\^([2-6])\b", r"\1^\3(\2)", s)
    s = re.sub(r"\babs\((\w+\([^()]*\))\)", r"|\1|", s)
    s = re.sub(r"√\((\d+)\)", r"√\1", geo_text(s))
    return re.sub(r"(\d)·(?=[√π]|i\b)", r"\1", s)


def angle_text(rad):
    """The angle in degrees and in radians:  30° = π/6 rad"""
    value = geo_value(rad) if sp.count_ops(rad) > 4 else trig_text(rad)
    return f"{number(sp.N(rad * 180 / sp.pi, 20))}° = {value} rad"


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


def times(factor, text):
    """factor · text, with parentheses only where they are needed"""
    simple = re.fullmatch(r"\w[²³⁴]?|\w+[²³]?\([^()]*\)[²³]?|e\^\([^()]*\)", text)
    return f"{factor}·{text}" if simple else f"{factor}·({text})"


def unit_text(value, unit):
    return f"{number(value, 1e-300) if value == 0 else digits_text(value, 6)} {unit}".strip()


def matrix_value(e):
    """Exact and decimal value; only the decimal one if the exact one is long."""
    e = sp.sympify(e)
    value = number(sp.N(e, 20))
    text = trig_text(e)
    return value if text == value or len(text) > 22 or e.has(sp.Float) else \
        f"{text}  ≈  {value}"


def term(e):
    """An element inside a longer line, in brackets if it needs them."""
    text = trig_text(e)
    return f"({text})" if text.startswith("-") or " " in text else text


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


def vec(v, text=calc_text):
    return "(" + ", ".join(text(e) for e in v) + ")"
