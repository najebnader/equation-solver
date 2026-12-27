"""
The cards of the page Formula Sheets: their text, their places on the paper, and the drawing.

A sheet is a list of cards. A card has a title and any of these:
  laws  : its formulas: "tex", or (name, "tex"), or (name, "tex", opens)
  notes : lines of plain text; $...$ inside them is a formula
  table : rows of text, the first one is the heading
  draw  : a function that draws the figure of the card with a Pen;  size: its room
  opens : what solves it: a text for the page Any Problem, or (page, topic),
          or (page, topic, formula) for Trigonometry
Everything is drawn as outlines on one large paper, so the zoom of the plot enlarges
the letters too.
"""
import re
from functools import lru_cache

import numpy as np

from .plotting import COLORS, INK

GRAY, LIGHT, YELLOW = "#6b7280", "#d5dae1", "#fff3bf"
TEX_SIGNS = {
    "cdot": "·", "times": "×", "pm": "±", "neq": "≠", "leq": "≤", "geq": "≥", "to": "→",
    "infty": "∞", "partial": "∂", "nabla": "∇", "in": "∈", "wedge": "∧", "circ": "°",
    "int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮", "oiint": "∯", "sum": "Σ",
    "prod": "Π", "dots": "...", "cdots": "...", "Rightarrow": "⇒", "quad": "  ", "mid": "|",
    "approx": "≈",
    "pi": "π", "theta": "θ", "phi": "φ", "rho": "ρ", "lambda": "λ", "sigma": "σ", "mu": "μ",
    "varepsilon": "ε", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Phi": "Φ", "Delta": "Δ"}
FUNCTION = re.compile("(?:sin|cos|tan|cot|sec|csc|ln|log)[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]*$")


def flat(tex):
    r"""A formula as plain text, for the list and the search:  \frac{a+b}{2}  is  (a+b)/2"""
    raised = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    lowered = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

    def bracket(s, below=False):
        """Brackets around a part of a fraction or of a root, if it needs them."""
        rest = s = s.strip()
        while rest != (new := re.sub(r"\([^()]*\)", "+" if below else "", rest)):
            rest = new
        alone = re.fullmatch(r"√?\w*\([^()]*\)|\|[^|]*\||√?(?:\d+|\w_?\w*|.)", s)
        return s if alone or not below and re.fullmatch(r"[^\s+\-=/·]*", rest) else f"({s})"

    def fraction(m):
        text = f"{bracket(m[1])}/{bracket(m[2], True)}"
        before, after = m.string[:m.start()].rstrip(), m.string[m.end():]
        if FUNCTION.search(before):                 # sin (x/2)
            return f"({text})"
        dot = m[1][0] not in "d∂" and re.match(
            r" ?(?!d[A-Za-zθφρ]\b)[^\W\d]| ?[(∫∬∭]", after)
        return text + (" ·" + " " * (after[0] != " ") if dot else "")

    def small(m):
        s = m[1].replace(" ", "")
        return s.translate(lowered) if s.isdigit() else \
            "_" + (s if re.fullmatch(r"\w+[+-]?|[+-]", s) else f"({s})")

    def power(m):
        s = m[1].replace(" ", "")
        return s if s == "°" else s.translate(raised) if re.fullmatch(r"-?\d+", s) else \
            "^" + (s if re.fullmatch(r"\w", s) else f"({s})")
    s = re.sub(r" ?\\[,!;:] ?", " ", tex).replace(r"\left", "").replace(r"\right", "")
    s = re.sub(r"\\([A-Za-z]+)", lambda m: m[0] if m[1] in (
        "frac", "sqrt", "mathrm", "vec", "hat", "bar") else TEX_SIGNS.get(m[1], m[1]), s)
    s = re.sub(r"([_^])([^{\s])", r"\1{\2}", s)

    def join(text):                                 # no spaces in the limits:  x=1
        return re.sub(r"\s*([=→∈])\s*", r"\1", text).replace("=", "\x01")
    s = re.sub(r"([∫Σ∏Π])_\{([^{}]*(?:\{[^{}]*\})?)\}\^\{([^{}]*(?:\{[^{}]*\})?)\} ?",
               lambda m: f"{m[1]} {join(m[2])} to {m[3]}  ", s)
    s = re.sub(r"[∬∭∮∯]_\{[^{}]*\} ?", lambda m: m[0][0] + " ", s)
    s = re.sub(r"∫_\{[^{}]*\} ?", "∫ ", s)
    s = re.sub(r"(lim|Σ)_\{([^{}]*(?:\{[^{}]*\})?)\} ?", lambda m: f"{m[1]} {join(m[2])}  ", s)
    while "{" in s:                                 # from the inside to the outside
        old = s
        for sign, change in ((r"\\(?:mathrm|vec|hat)\{([^{}]*)\}", r"\1"),
                             (r"\\bar\{([^{}]*)\}", "\\1\u0304"),
                             (r"\^\{([^{}]*)\}", power), (r"_\{([^{}]*)\}", small),
                             (r"\\sqrt\[3\]\{([^{}]*)\}", lambda m: "∛" + bracket(m[1], True)),
                             (r"\\sqrt\{([^{}]*)\}", lambda m: "√" + bracket(m[1], True)),
                             (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", fraction)):
            s = re.sub(sign, change, s)
        if s == old:
            break
    s = re.sub(r"\s*([=≤≥≠≈⇒])\s*", r" \1 ", s)
    s = re.sub(r"([Δ∂]) (?=\w)", r"\1", s).replace("\x01", "=")
    return re.sub(r" {3,}", "  ", re.sub(r"(?<=\S) +(?=[,)])|(?<=\() +", "", s)).strip()


def note_text(note):
    """A line of text without the signs of a formula in it."""
    return re.sub(r"\$([^$]*)\$", lambda m: flat(m[1]), note)


class Card:
    def __init__(self, title, *laws, notes=(), table=(), draw=None, size=(130, 80), opens=None):
        self.title, self.table, self.draw, self.size = title, table, draw, size
        self.notes = [notes] if isinstance(notes, str) else list(notes)
        self.opens, self.laws = opens, []
        for law in laws:
            name, tex, *more = ("", law) if isinstance(law, str) else law
            self.laws.append((name, tex, more[0] if more else opens))

    def names(self):
        """What stands before each formula: its name, or a number in a long list."""
        if len(self.laws) > 3 and not any(name for name, *_ in self.laws):
            return [str(k) for k in range(1, len(self.laws) + 1)]
        return [name for name, *_ in self.laws]

    def lines(self, k):
        """The text of one formula:  Volume:  V = π·r²·h"""
        name, tex, _ = self.laws[k]
        return (f"{name}:  " if name else "") + flat(tex)

    def text(self):
        """The whole card as lines of text."""
        out = [self.title] + ["  " + self.lines(k) for k in range(len(self.laws))]
        wide = [max(len(note_text(row[c])) for row in self.table) for c in
                range(len(self.table[0]) if self.table else 0)]
        out += ["  " + "  ".join(note_text(v).ljust(w) for v, w in zip(row, wide)).rstrip()
                for row in self.table]
        return out + ["  " + note_text(q) for q in self.notes]


@lru_cache(maxsize=5000)
def outline(text, bold=False):
    """The outlines of a text in size 10, and the room that it takes: (left, low, right, high)"""
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath
    look = FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal",
                          math_fontfamily="cm")
    text = text.replace(r"\frac", r"\dfrac")
    # a little room after an integral sign, and between the factors in  sin x cos x
    text = re.sub(r"(\\i+nt(?:_\{[^{}]*\})?) ", r"\1\\, ", text)
    text = re.sub(r"(?<=[\w})]) (?=\\(?:sin|cos|tan|cot|sec|csc|ln|det)\b)", r" \\, ", text)
    path = TextPath((0, 0), text, size=10, prop=look)
    path = Path(path.vertices, path.codes)          # a plain path is faster to move
    if not len(path.vertices):
        return path, (0, 0, 0, 0)
    return path, (*path.vertices.min(axis=0), *path.vertices.max(axis=0))


class Pen:
    """
    Writes and draws on the paper of a sheet. Each card and each figure gets a pen of its
    own, with its left low corner at (0, 0) or with the coordinates from view().
    """
    def __init__(self, ax, left, low, wide, high, unit, words=None):
        self.ax, self.unit, self.words = ax, unit, {} if words is None else words
        self.box = left, low, wide, high
        self.view(0, wide, 0, high)

    def view(self, x0, x1, y0, y1):
        self.limits = x0, x1, y0, y1

    def inside(self, left, low, wide, high):
        return Pen(self.ax, self.box[0] + left, self.box[1] + low, wide, high, self.unit,
                   self.words)

    def place(self, xs, ys):
        (left, low, wide, high), (x0, x1, y0, y1) = self.box, self.limits
        return (left + (np.asarray(xs, float) - x0) * wide / (x1 - x0),
                low + (np.asarray(ys, float) - y0) * high / (y1 - y0))

    def line(self, xs, ys, color=None, width=1.1, style="-", order=2):
        from matplotlib.lines import Line2D
        self.ax.add_line(Line2D(*self.place(xs, ys), color=color or INK.BLUE, ls=style,
                                lw=width * self.unit, zorder=order, solid_capstyle="round"))

    def fill(self, xs, ys, color=None, alpha=0.15, order=1):
        from matplotlib.patches import Polygon
        self.ax.add_patch(Polygon(np.transpose(self.place(xs, ys)), facecolor=color or INK.BLUE,
                                  alpha=alpha, lw=0, zorder=order))

    def oval(self, x, y, a, b=None, color=None, start=0, end=360, fill=0, **look):
        """A circle or an ellipse, or a part of it. fill is the strength of its color."""
        u = np.radians(np.linspace(start, end, 80))
        xs, ys = x + a * np.cos(u), y + (a if b is None else b) * np.sin(u)
        if fill:
            self.fill(xs, ys, color, fill)
        self.line(xs, ys, color, **look)

    def dot(self, x, y, color=None, size=2, empty=False):
        """size is on the paper, so a dot is always round."""
        (px, py), u = self.place(x, y), np.linspace(0, 2 * np.pi, 30)
        whole_paper = Pen(self.ax, 0, 0, 1, 1, self.unit, self.words)
        whole_paper.fill(px + size * np.cos(u), py + size * np.sin(u),
                         "white" if empty else color or INK.RED, 1, 4)
        if empty:
            whole_paper.line(px + size * np.cos(u), py + size * np.sin(u), color or INK.RED, 0.8,
                             order=5)

    def arrow(self, x0, y0, x1, y1, color=None, width=1.1, tip=5, both=False, **look):
        self.line([x0, x1], [y0, y1], color, width, **look)
        (px, qx), (py, qy) = self.place([x0, x1], [y0, y1])
        paper = Pen(self.ax, 0, 0, 1, 1, self.unit, self.words)
        for p, q in [((px, py), (qx, qy))] + [((qx, qy), (px, py))] * both:
            way = np.subtract(q, p) / (np.hypot(*np.subtract(q, p)) or 1)
            back, side = np.array(q) - tip * way, 0.38 * tip * np.array([-way[1], way[0]])
            paper.fill(*np.transpose([np.add(q, 0.2 * tip * way), back + side, back - side]),
                       color or INK.BLUE, 1, 3)

    def text(self, x, y, text, size=8, color="black", ha="center", va="center", bold=False,
             dx=0, dy=0):
        """dx and dy move the text on the paper. va="line" puts its line at y."""
        from matplotlib.transforms import Affine2D
        path, (left, low, right, high) = outline(text, bold)
        (px, py), k = self.place(x, y), size / 10
        px += dx - k * {"left": left, "center": (left + right) / 2, "right": right}[ha]
        py += dy - k * {"line": 0, "center": (low + high) / 2, "top": high, "bottom": low}[va]
        self.words.setdefault(color, []).append(path.transformed(Affine2D().scale(k).translate(
            px, py)))

    def finish(self):
        """Puts all the letters of one color on the paper at once, which is much faster."""
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path
        for color, paths in self.words.items():
            self.ax.add_patch(PathPatch(Path.make_compound_path(*paths), facecolor=color,
                                        edgecolor=color, lw=0.12 * self.unit, zorder=6))


def card_rows(card, room=0):
    """
    The rows of a card below its figure: [(high, low, pieces, number of the law or None)]
    with pieces (x, text, size, color, bold), and the width that they need.
    """
    rows, need = [], 0
    names = card.names()
    column = max([0.8 * outline(q)[1][2] + 7 for q in names if q], default=0)
    for k, ((_, tex, _), name) in enumerate(zip(card.laws, names)):
        _, low, right, high = outline(f"${tex}$")[1]
        pieces = [(column, f"${tex}$", 10, "black", False)]
        if name:
            pieces.append((0, name, 8, GRAY, False))
        rows.append((max(high, 6) + 3, max(-low, 1) + 3, pieces, k))
        need = max(need, column + right)
    if card.table:
        wide = [max(0.8 * outline(row[c], r == 0)[1][2] for r, row in enumerate(card.table)) + 12
                for c in range(len(card.table[0]))]
        for r, row in enumerate(card.table):
            rows.append((9.5, 4, [(sum(wide[:c]), text, 8, GRAY if r == 0 else "black", r == 0)
                                  for c, text in enumerate(row)], None))
        need = max(need, sum(wide) - 12)
    need = max(need, room, card.size[0] if card.draw else 0, outline(card.title, True)[1][2])
    if card.notes:
        need = max(need, min(195, max(0.8 * outline(q)[1][2] for q in card.notes)))
    for note in card.notes:
        line, words = "", note.split(" ")
        while words:                                # as many words as fit in the row
            more = f"{line} {words[0]}".strip()
            if line and 0.8 * outline(more)[1][2] > need + 1:
                rows.append((8.5, 2.5, [(0, line, 8, "#374151", False)], None))
                line = ""
            else:
                line = more
                words.pop(0)
        rows.append((8.5, 4, [(0, line, 8, "#374151", False)], None))
    return rows, need


def card_size(card, room=0):
    rows, wide = card_rows(card, room)
    return wide + 16, sum(q[0] + q[1] for q in rows) + 27 + (card.size[1] + 6 if card.draw else 0)


def arrange(sizes, ratio, gap=8):
    """
    Places the cards on a paper of about the wanted ratio, so that they become as large as
    possible: in rows, or below each other in columns.
    Returns (left and top of each card, their sizes, the size of the paper)
    """
    best = None
    for count in range(1, min(len(sizes), 7) + 1):
        lines = [sizes[k:k + count] for k in range(0, len(sizes), count)]
        wide = [max(line[c][0] for line in lines if c < len(line)) for c in range(count)]
        high = [max(q[1] for q in line) for line in lines]
        places = [(sum(wide[:k % count]) + k % count * gap,
                   sum(high[:k // count]) + k // count * gap)
                  for k in range(len(sizes))]
        new = [(wide[k % count], high[k // count]) for k in range(len(sizes))]
        options = [(1.12, places, new)]             # rows are easier to read, so they come first
        most = max(q[1] for q in sizes)
        while True:                                 # the lowest columns that hold all the cards
            columns, y = [[]], 0
            for q in sizes:
                if columns[-1] and y + q[1] > most:
                    columns, y = [*columns, []], 0
                columns[-1].append(q)
                y += q[1] + gap
            if len(columns) <= count:
                break
            most += 4
        places, new, x = [], [], 0
        for column in columns:
            room, y = max(q[0] for q in column), 0
            for q in column:
                places.append((x, y))
                new.append((room, q[1]))
                y += q[1] + gap
            x += room + gap
        for bonus, places, new in options + [(1, places, new)]:
            paper = [max(p[d] + q[d] for p, q in zip(places, new)) for d in (0, 1)]
            score = bonus * min(ratio / paper[0], 1 / paper[1])
            if best is None or score > best[0]:
                best = score, places, new, paper
    return best[1:]


def draw_sheet(fig, title, cards, law=None):
    """Draws the cards of a sheet. law is the number of the formula to mark, in one card."""
    from matplotlib.patches import FancyBboxPatch
    size = fig.get_size_inches() * 72
    ratio, top = size[0] / size[1], 24
    places, sizes, (wide, high) = arrange([card_size(q) for q in cards], ratio)
    # a small card does not fill the paper, or its letters would be too large
    room = max(wide + 20, 300), max(high + top + 14, 230)
    unit = min(size / room)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set(xlim=(wide / 2 - size[0] / unit / 2, wide / 2 + size[0] / unit / 2),
           ylim=((-high + top) / 2 - size[1] / unit / 2, (-high + top) / 2 + size[1] / unit / 2))
    ax.set_aspect("equal")                          # fits the window again at a new size
    paper = Pen(ax, 0, 0, 1, 1, unit)
    paper.text(wide / 2, 9, title, 12, "#1f2937", va="line", bold=True)
    for k, (card, (x, y), (w, h)) in enumerate(zip(cards, places, sizes)):
        color = COLORS[k % len(COLORS)]
        ax.add_patch(FancyBboxPatch((x + 3, -y - h + 3), w - 6, h - 6, zorder=0, lw=0.9 * unit,
                                    boxstyle="round,pad=3,rounding_size=5", edgecolor=color,
                                    facecolor="#fcfcfb"))
        pen = Pen(ax, x + 8, -y - h, w - 16, h, unit, paper.words)
        y = h - 15
        pen.text(0, y, card.title, 10, color, "left", "line", True)
        y -= 6
        if card.draw:
            y -= card.size[1]
            card.draw(pen.inside((w - 16 - card.size[0]) / 2, y, *card.size))
            y -= 6
        for above, below, pieces, number in card_rows(card, w - 16)[0]:
            y -= above
            if law is not None and number == law:
                pen.fill([-4, w - 12, w - 12, -4], [y - below, y - below, y + above, y + above],
                         YELLOW, 1)
            for x, text, big, ink, bold in pieces:
                pen.text(x, y, text, big, ink, "left", "line", bold)
            y -= below
    paper.finish()
