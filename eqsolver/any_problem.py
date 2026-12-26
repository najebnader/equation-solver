"""One box for any problem: finds out what it is, and gives it to the right file."""
import re

import numpy as np
import sympy as sp

from .formatting import calc_text, calc_value
from .reading import (
    FUNCS, LETTERS, RX, VARS, close_functions, MissingValues, normalize, parse_equation,
    parse_side, read_function, read_point, UserError)
from .numeric import real_f
from .background import calc, solve_symbolic
from .plotting import INK
from .differential import is_ode
from .equations import solve_text
from .calculus import (
    PROBLEMS, best_value, do_derivative, do_double, do_integral, do_limit, do_series, do_study)
from .matrix_operations import ALL_OPERATIONS, solve_operation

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
            color = INK.ORANGE if k >= len(given) else INK.BLUE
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
