"""
The figures on the cards of the page Formula Sheets. Each function draws one figure with a Pen
of sheet_cards.py. Functions that need more, such as graph(), return the drawing function.
"""
import numpy as np

from .plotting import COLORS, INK
from .sheet_cards import GRAY, LIGHT


# ----- the figures of the cards: electronic circuits --------------------------
def circuit(p, x0, y0, x1, y1, name, kind="R", away=9):
    """A resistor or a capacitor between two points, with its wires and its name."""
    way = np.array([x1 - x0, y1 - y0], float)
    long = np.hypot(*way)
    way, side = way / long, np.array([-way[1], way[0]]) / long
    mid, half = np.array([x0 + x1, y0 + y1]) / 2, 2 if kind == "C" else 10

    def spot(a, b):
        return mid + a * way + b * side
    for end, start in (((x0, y0), -half), ((x1, y1), half)):
        p.line(*np.transpose([end, spot(start, 0)]), color="#374151")
    if kind == "C":
        for a in (-half, half):
            p.line(*np.transpose([spot(a, -7), spot(a, 7)]), width=1.5)
    else:
        steps = np.linspace(-half, half, 13)
        p.line(*np.transpose([spot(a, b) for a, b in zip(
            steps, [0, *(3.2 * (-1) ** k for k in range(11)), 0])]))
    p.text(*spot(0, away), name, 7.5)


def ground(p, x, y):
    for k, half in enumerate((6, 4, 2)):
        p.line([x - half, x + half], [y - 2.2 * k] * 2, "#374151")


def wire(p, *points):
    p.line(*np.transpose(points), color="#374151")


def amplifier(p, signs="-+", out=True):
    """The triangle. Its inputs are at (75, 52) and (75, 28), its output is at (115, 40)."""
    p.fill([75, 115, 75], [64, 40, 16], alpha=0.25)
    p.line([75, 115, 75, 75], [64, 40, 16, 64])
    for sign, y in zip(signs, (52, 28)):
        p.text(81, y, "−" if sign == "-" else "+", 9)
    if out:
        wire(p, (115, 40), (138, 40))
        p.dot(140, 40, empty=True)
        p.text(141, 49, "Vout", 7.5)


def terminal(p, x, y, name):
    p.dot(x, y, empty=True)
    p.text(x - 5, y, name, 7.5, ha="right")


def op_comparator(p):
    amplifier(p, "+-")
    for y, name in ((52, "V1"), (28, "V2")):
        wire(p, (47, y), (75, y))
        terminal(p, 45, y, name)
    for y, name, k in ((78, "Vs+", 1), (2, "Vs−", -1)):
        wire(p, (95, 40 + 12 * k), (95, y - 2 * k))
        p.dot(95, y, empty=True)
        p.text(101, y, name, 7.5, ha="left")


def op_noninverting(p):
    amplifier(p, "+-")
    wire(p, (47, 52), (75, 52))
    terminal(p, 45, 52, "Vin")
    wire(p, (75, 28), (62, 28), (62, 8))
    circuit(p, 24, 8, 62, 8, "R1")
    circuit(p, 62, 8, 126, 8, "R2")
    wire(p, (126, 8), (126, 40))
    wire(p, (24, 8), (18, 8), (18, 4))
    ground(p, 18, 4)


def op_inverting(first="R", second="R", names=("R1", "R2")):
    def draw(p):
        amplifier(p)
        circuit(p, 22, 52, 62, 52, names[0], first, 11)
        terminal(p, 20, 52, "Vin")
        wire(p, (75, 52), (62, 52), (62, 76))
        circuit(p, 62, 76, 126, 76, names[1], second, 11)
        wire(p, (126, 76), (126, 40))
        wire(p, (75, 28), (66, 28), (66, 14))
        ground(p, 66, 14)
    return draw


def op_follower(p):
    amplifier(p, "+-")
    wire(p, (47, 52), (75, 52))
    terminal(p, 45, 52, "Vin")
    wire(p, (75, 28), (66, 28), (66, 8), (126, 8), (126, 40))


def op_summing(p):
    amplifier(p)
    circuit(p, 16, 72, 50, 72, "R1", away=8)
    circuit(p, 16, 40, 50, 40, "Rn", away=-8)
    terminal(p, 14, 72, "V1")
    terminal(p, 14, 40, "Vn")
    for k in (-5, 0, 5):
        p.dot(16, 56 + k, "#374151", 0.7)
    wire(p, (50, 72), (50, 40))
    wire(p, (50, 52), (75, 52))
    wire(p, (62, 52), (62, 80))
    circuit(p, 62, 80, 126, 80, "Rf", away=8)
    wire(p, (126, 80), (126, 40))
    wire(p, (75, 28), (66, 28), (66, 14))
    ground(p, 66, 14)


def op_difference(p):
    amplifier(p)
    for y, name, part in ((52, "V1", "R1"), (28, "V2", "R3")):
        circuit(p, 18, y, 60, y, part, away=9 if y > 40 else -9)
        terminal(p, 16, y, name)
        wire(p, (60, y), (75, y))
    wire(p, (62, 52), (62, 78))
    circuit(p, 62, 78, 126, 78, "R2")
    wire(p, (126, 78), (126, 40))
    wire(p, (62, 28), (62, 6))
    circuit(p, 62, 6, 112, 6, "R4", away=-8)
    wire(p, (112, 6), (118, 6), (118, 2))
    ground(p, 118, 2)


# ----- the figures of the cards: coordinates and graphs ------------------------
def cross_axes(p, x0, x1, y0, y1, x="x", y="y"):
    """Axes with arrows, and the coordinates for the rest of the figure."""
    p.view(x0, x1, y0, y1)
    p.arrow(x0, 0, x1, 0, "#4b5563", 0.8, 4)
    p.arrow(0, y0, 0, y1, "#4b5563", 0.8, 4)
    p.text(x1, 0, x, 7, dy=-6, dx=-2)
    p.text(0, y1, y, 7, dx=6, dy=-2)


def two_points(*texts, slope=False, middle=None):
    """The line between two points, with the given names."""
    def draw(p):
        cross_axes(p, -0.8, 12, -0.8, 7)
        a, b = np.array([2, 1.6]), np.array([9, 5.6])
        p.line(*zip(a, b))
        if slope:
            p.line([a[0], b[0], b[0]], [a[1], a[1], b[1]], INK.RED, 0.9, "--")
            p.text(6, a[1], "$x_2-x_1$", 7.5, dy=-6)
            p.text(b[0], 3.4, "$y_2-y_1$", 7.5, ha="left", dx=4)
        if texts:
            p.text(4.6, 4, texts[0], 8, INK.BLUE, dy=5, dx=-5)
        if middle:
            m = a + middle * (b - a)
            p.dot(*m, INK.ORANGE, 2.8)
            p.text(*m, "$(x, y)$", 8, INK.ORANGE, dx=8, dy=-7)
            if middle != 0.5:
                p.text(*(a + m) / 2, "m", 8, dx=-5, dy=6)
                p.text(*(b + m) / 2, "n", 8, dx=-5, dy=6)
        for q, name, dx, dy in ((a, "$(x_1, y_1)$", -8 if slope else 4, 9 if slope else -8),
                                (b, "$(x_2, y_2)$", 6, 8)):
            p.dot(*q)
            p.text(*q, name, 8, dx=dx, dy=dy)
    return draw


def line_figure(point):
    def draw(p):
        cross_axes(p, -2, 9, -1.5, 7)
        p.line([-1.8, 6.5], [0.2, 6.2])
        p.line([3, 5.2, 5.2], [3.67, 3.67, 5.26], INK.RED, 0.9, "--")
        p.text(5.2, 4.4, "m", 8, INK.RED, dx=6)
        if point:
            p.dot(3, 3.67)
            p.text(3, 3.67, "$(x_1, y_1)$", 8, dx=-20, dy=6)
        else:
            p.dot(0, 1.5)
            p.text(0, 1.5, "c", 8, dx=6, dy=-4)
    return draw


def angle_figure(p):
    cross_axes(p, -5, 5, -1.2, 4.5)
    p.line([-3.4, 3.6], [-0.8, 4], INK.BLUE)
    p.line([-3.6, 3.4], [4, -0.8], INK.ORANGE)
    p.text(3.6, 4, "$m_2$", 8, INK.BLUE, dx=9)
    p.text(-3.6, 4, "$m_1$", 8, INK.ORANGE, dx=-9)
    p.oval(0, 1.55, 1.2, 0.95, INK.RED, -38, 38)
    p.text(1.2, 1.55, "$\\theta$", 9, INK.RED, dx=7)


def parallel_figure(p):
    p.view(0, 12, 0, 7)
    p.arrow(0.6, 1.6, 3.6, 5.2, INK.GREEN)
    p.arrow(2, 1.6, 5, 5.2, INK.GREEN)
    p.arrow(6.8, 2.2, 11.4, 4.6, INK.BLUE)
    p.arrow(9.9, 1, 7.6, 6, INK.RED)
    p.text(2.8, 0.7, "parallel", 7)
    p.text(9.2, 0.3, "perpendicular", 7)


def far_figure(p):
    cross_axes(p, -0.8, 12, -0.8, 7)
    p.line([1, 11], [0.6, 3.6])
    p.text(9.8, 1.8, "$Ax+By+C=0$", 7.5, dx=-6)
    foot, top = np.array([5, 1.8]), np.array([3.92, 5.4])
    p.line(*zip(foot, top), color=INK.RED, width=0.9, style="--")
    p.dot(*top)
    p.text(*top, "$(x_1, y_1)$", 8, dx=20)
    p.text(*(foot + top) / 2, "d", 8, INK.RED, dx=7)


def corners_figure(p):
    cross_axes(p, -0.8, 12, -0.8, 7)
    points = np.array([[4.5, 5.6], [10, 2.6], [1.6, 1.4]])
    p.fill(*points.T)
    p.line(*points[[0, 1, 2, 0]].T)
    for k, (q, dx, dy) in enumerate(zip(points, (0, 6, 14), (8, -8, -8)), 1):
        p.dot(*q)
        p.text(*q, f"$(x_{k}, y_{k})$", 8, dx=dx, dy=dy)


def graph(f, x0, x1, y0, y1, *more, area=None, step=1):
    """A curve with a grid. more: functions that draw something else on it."""
    def draw(p):
        p.view(x0, x1, y0, y1)
        for v in np.arange(np.ceil(x0 / step) * step, x1, step):
            p.line([v, v], [y0, y1], LIGHT, 0.4, order=0)
        for v in np.arange(np.ceil(y0), y1):
            p.line([x0, x1], [v, v], LIGHT, 0.4, order=0)
        cross_axes(p, x0, x1, y0, y1)
        xs = np.linspace(x0, x1, 700)
        with np.errstate(all="ignore"):
            ys = f(xs) + 0 * xs
        ys[(ys < y0) | (ys > y1)] = np.nan          # also cuts the curve at a jump
        if area:
            part = (xs >= area[0]) & (xs <= area[1])
            p.fill([*xs[part], area[1], area[0]], [*ys[part], 0, 0], INK.RED, 0.18)
        p.line(xs, ys, width=1.4)
        for q in more:
            q(p)
    return draw


def mark(x, y, text, dx=0, dy=0, empty=False):
    def draw(p):
        p.dot(x, y, empty=empty)
        p.text(x, y, text, 7, dx=dx, dy=dy)
    return draw


def dashes(xs, ys, text="", dx=0, dy=0):
    """A dashed line, such as an asymptote, with its name at the second end."""
    def draw(p):
        p.line(xs, ys, INK.ORANGE, 0.9, "--")
        if text:
            p.text(xs[1], ys[1], text, 7, INK.ORANGE, dx=dx, dy=dy)
    return draw


# ----- the figures of the cards: shapes ----------------------------------------
def right_corner(p, x, y, size=5, left=False):
    k = -size if left else size
    p.line([x + k, x + k, x], [y, y + size, y + size], "#4b5563", 0.7)


def polygon(points, *names, height=None):
    """names: (x, y, text). height: (x, top) of a dashed height that stands on the base."""
    def draw(p):
        xs, ys = np.transpose([*points, points[0]])
        p.fill(xs, ys)
        p.line(xs, ys, width=1.3)
        if height:
            p.line([height[0]] * 2, [points[0][1], height[1]], INK.RED, 0.9, "--")
            right_corner(p, height[0], points[0][1])
        for x, y, text in names:
            p.text(x, y, text, 9, INK.RED if text == "h" else "black")
    return draw


def angles_figure(p):
    polygon([(12, 12), (118, 12), (48, 66)], (50, 53, "A"), (28, 18, "B"), (98, 17, "C"))(p)


def equal_figure(three):
    def draw(p):
        top = 72 if not three else 68
        half = 33 if not three else 36
        polygon([(65 - half, 8), (65 + half, 8), (65, top)], (65 - half / 2 - 7, 42, "a"),
                (65 + half / 2 + 7, 42, "a"), (65, 2, "a" if three else "b"))(p)
        slope = np.degrees(np.arctan2(top - 8, half))
        p.oval(65 - half, 8, 12, color=INK.RED, start=0, end=slope, width=0.8)
        p.oval(65 + half, 8, 12, color=INK.RED, start=180 - slope, end=180, width=0.8)
        if three:
            p.oval(65, top, 12, color=INK.RED, start=180 + slope, end=360 - slope, width=0.8)
    return draw


def circle_figure(p):
    p.oval(65, 40, 34, fill=0.15, width=1.3)
    p.line([31, 99], [40, 40], INK.RED, 0.9, "--")
    p.line([65, 89], [40, 64], INK.ORANGE)
    p.dot(65, 40)
    p.text(73, 56, "r", 9)
    p.text(65, 33, "d", 9)


def box_figure(a, b, c, *names):
    """A box in slanted view. a, b, c: its width, height and depth on the paper."""
    def draw(p):
        x, y, d = (130 - a - c) / 2, (80 - b - 0.6 * c) / 2, np.array([c, 0.6 * c])
        low = np.array([[x, y], [x + a, y], [x + a, y + b], [x, y + b]])
        for face in (low, [low[1], low[1] + d, low[2] + d, low[2]],
                     [low[3], low[2], low[2] + d, low[3] + d]):
            p.fill(*np.transpose(face), alpha=0.13)
            p.line(*np.transpose([*face, face[0]]), width=1.2)
        back = low[0] + d
        for q in (low[0], low[1] + d, low[3] + d):
            p.line(*zip(back, q), width=0.7, style="--")
        for name, q in zip(names, ((x + a / 2, y - 5), (x + a + c + 5, y + b / 2 + 0.6 * c),
                                   (x + a + c / 2 + 5, y + 0.3 * c - 4))):
            p.text(*q, name, 9)
    return draw


def round_figure(top):
    """A cylinder (top = 1) or a cone (top = 0)."""
    def draw(p):
        r, y0, y1 = 30, 14, 68
        p.fill([65 - r, 65 + r, 65 + top * r, 65 - top * r], [y0, y0, y1, y1])
        p.oval(65, y0, r, 8, start=180, end=360)
        p.oval(65, y0, r, 8, start=0, end=180, style="--", width=0.7)
        for k in (-1, 1):
            p.line([65 + k * r, 65 + k * top * r], [y0, y1])
        if top:
            p.oval(65, y1, r, 8, fill=0.12)
        p.line([65, 65], [y0, y1], INK.RED, 0.9, "--")
        p.line([65, 65 + r], [y0, y0], INK.ORANGE)
        p.text(60, 40, "h", 9, INK.RED)
        p.text(79, y0 + 5, "r", 9, INK.ORANGE)
        if not top:
            p.text(87, 44, "s", 9)
    return draw


def ball(p, x, y, r):
    p.oval(x, y, r, fill=0.15, width=1.3)
    p.oval(x, y, r, 0.27 * r, start=180, end=360, width=0.8)
    p.oval(x, y, r, 0.27 * r, start=0, end=180, style="--", width=0.7)


def ball_figure(p):
    ball(p, 65, 40, 36)
    p.line([65, 101], [40, 40], INK.RED, 0.9)
    p.dot(65, 40)
    p.text(82, 46, "r", 9, INK.RED)


def space_axes(p, x, y, size, names="xyz"):
    for (a, b), name in zip(((-0.62, -0.5), (1, -0.08), (0, 1)), names):
        p.arrow(x, y, x + a * size, y + b * size, "#4b5563", 0.8, 4)
        p.text(x + a * size, y + b * size, name, 8, dx=-6 if a < 0 else 6 if a else 0,
               dy=5 if not a else 0)


def spherical_figure(p):
    ball(p, 65, 48, 36)
    space_axes(p, 65, 48, 50)
    q, foot = (87, 72), (87, 40)
    p.line([65, q[0]], [48, q[1]], INK.RED, 1.4)
    p.line([65, foot[0], foot[0]], [48, foot[1], q[1]], INK.RED, 0.8, "--")
    p.dot(*q)
    p.text(80, 57, r"$\rho$", 10, INK.RED)
    p.oval(65, 48, 14, color=INK.ORANGE, start=48, end=90)
    p.text(72, 68, r"$\phi$", 9, INK.ORANGE)
    p.oval(65, 48, 15, 9, INK.GREEN, 222, 322)
    p.text(66, 34, r"$\theta$", 9, INK.GREEN)


# ----- the figures of the cards: data -------------------------------------------
def middle_figure(p):
    p.view(1, 9, -0.6, 3)
    p.arrow(1.2, 0, 8.9, 0, "#4b5563", 0.8, 4)
    for v, k in ((2, 0), (4, 0), (4, 1), (6, 0), (8, 0)):
        p.dot(v, 0.35 + 0.55 * k, INK.BLUE, 3)
    for v in (2, 4, 6, 8):
        p.text(v, -0.35, str(v), 7)
    p.line([4, 4], [1.25, 1.9], INK.GREEN)
    p.text(3.9, 2.2, "median = mode = 4", 7, INK.GREEN)
    p.line([4.8, 4.8], [0, 1.4], INK.RED, style="--")
    p.text(4.95, 1.4, "mean = 4.8", 7, INK.RED, ha="left")


def spread_figure(p):
    p.view(1, 9, -0.6, 3)
    p.arrow(1.2, 0, 8.9, 0, "#4b5563", 0.8, 4)
    for v, k in ((2, 0), (4, 0), (4, 1), (6, 0), (8, 0)):
        p.dot(v, 0.35 + 0.55 * k, INK.BLUE, 3)
    p.line([4.8, 4.8], [0, 1.5], INK.RED, style="--")
    p.arrow(4.8 - 2.28, 1.5, 4.8 + 2.28, 1.5, INK.ORANGE, both=True)
    p.text(4.8, 1.85, "mean ± s", 7, INK.ORANGE)
    p.arrow(2, 2.4, 8, 2.4, INK.GREEN, both=True)
    p.text(4.8, 2.75, "range = 6", 7, INK.GREEN)


def quartile_figure(p):
    p.view(0, 12, 0, 7)
    p.line([1, 3.6], [4, 4])
    p.line([8.4, 11], [4, 4])
    p.fill([3.6, 8.4, 8.4, 3.6], [3, 3, 5, 5], INK.ORANGE, 0.3)
    p.line([3.6, 8.4, 8.4, 3.6, 3.6], [3, 3, 5, 5, 3])
    p.line([6, 6], [3, 5], INK.RED, 1.6)
    for v, name, part in ((1, "Min", "0%"), (3.6, "Q1", "25%"), (6, "Median", "50%"),
                          (8.4, "Q3", "75%"), (11, "Max", "100%")):
        p.text(v, 6, name, 7.5)
        p.text(v, 2, part, 7, GRAY)
    for v in (1, 11):
        p.dot(v, 4)


def bars(heights, names, colors, touching):
    def draw(p):
        p.view(-0.4, len(heights) + 0.1, -0.2 * max(heights), 1.1 * max(heights))
        gap = 0 if touching else 0.12
        for k, (h, name) in enumerate(zip(heights, names)):
            box = [k + gap, k + 1 - gap, k + 1 - gap, k + gap, k + gap], [0, 0, h, h, 0]
            p.fill(*box, COLORS[k] if colors else INK.ORANGE, 0.75)
            p.line(*box, color="white" if colors else "#9a5b00", width=0.6)
            p.text(k + 0.5, 0, name, 6.5 if len(name) < 4 else 6, dy=-6)
            p.text(k + 0.5, h, str(h), 6.5, GRAY, dy=5)
        p.line([0, len(heights)], [0, 0], "#4b5563", 0.8)
    return draw


def pie_figure(p):
    start = 90
    for k, part in enumerate((40, 25, 20, 15)):
        end = start - 3.6 * part
        u = np.radians(np.linspace(start, end, 40))
        p.fill([65, *(65 + 36 * np.cos(u))], [40, *(40 + 36 * np.sin(u))], COLORS[k], 0.85)
        m = np.radians((start + end) / 2)
        p.text(65 + 22 * np.cos(m), 40 + 22 * np.sin(m), f"{'ABCD'[k]} {part}%", 6.5, "white")
        start = end


def humps(kind):
    """Three small curves: skewness or kurtosis."""
    def draw(p):
        xs = np.linspace(0, 3.6, 160)
        for k, name in enumerate(("Positive\n(right tail)", "Zero", "Negative\n(left tail)")
                                 if kind == "skew" else
                                 ("Lepto-\nkurtic", "Meso-\nkurtic", "Platy-\nkurtic")):
            pen = p.inside(p.box[2] / 3 * k + 3, 20, p.box[2] / 3 - 6, p.box[3] - 24)
            pen.view(0, 3.6, 0, 1.05)
            ys = xs * np.exp(1 - xs / 0.7) / 0.7 if kind == "skew" else np.exp(
                -((xs - 1.8) / (0.45, 0.75, 1.15)[k]) ** 2) * (1, 0.75, 0.45)[k]
            if kind == "skew" and k:
                ys = ys[::-1] if k == 2 else np.exp(-((xs - 1.8) / 0.75) ** 2)
            pen.fill([0, *xs, 3.6], [0, *ys, 0], INK.ORANGE, 0.25)
            pen.line(xs, ys, INK.ORANGE)
            pen.line([xs[ys.argmax()]] * 2, [0, ys.max()], "#4b5563", 0.6, "--")
            for n, line in enumerate(name.split("\n")):
                pen.text(1.8, 0, line, 6.5, dy=-6 - 8 * n)
    return draw


# ----- the figures of the cards: calculus, matrices, networks and others ----------
def dome_figure(p):
    space_axes(p, 60, 19, 52)
    for h in (0, 0.25, 0.5, 0.75):
        r = 40 * np.sqrt(1 - h)
        p.oval(60, 19 + 43 * h, r, 0.3 * r, INK.RED, 180, 360, width=0.8)
        p.oval(60, 19 + 43 * h, r, 0.3 * r, INK.RED, 0, 180, width=0.5)
    u = np.linspace(-1, 1, 60)
    for k in (-1, -0.5, 0.5, 1):
        p.line(60 + 40 * k * u, 19 + 43 * (1 - u ** 2) - 10 * np.sqrt(1 - k * k) * u, INK.RED, 0.6)
    p.fill(60 + 40 * u, 19 + 43 * (1 - u ** 2), INK.RED, 0.12)


def unit_ball_figure(p):
    ball(p, 62, 36, 28)
    space_axes(p, 62, 36, 40)
    p.line([62, 81.8], [36, 55.8], INK.RED)
    p.text(68, 50, "1", 8, INK.RED)


def loop_figure(p):
    p.view(-2.1, 2.1, -1.3, 1.3)
    p.arrow(-2, 0, 2, 0, "#4b5563", 0.8, 4)
    p.arrow(0, -1.3, 0, 1.3, "#4b5563", 0.8, 4)
    p.text(1.9, 0, "Re", 7, dy=-6)
    p.text(0, 1.2, "Im", 7, dx=8)
    p.oval(0, 0, 1, color=INK.RED, fill=0.1, width=1.4)
    p.arrow(0.77, 0.64, 0.66, 0.75, INK.RED)
    p.arrow(-0.77, -0.64, -0.66, -0.75, INK.RED)
    p.text(0, 0, "×", 10)
    p.text(1.35, -0.85, "|z| = 1", 7, INK.RED)


def saddle_figure(p):
    u = np.linspace(-1, 1, 40)

    def spot(a, b):
        return 65 + 38 * a + 16 * b, 38 + 20 * (a * a - b * b) + 12 * b
    for k in np.linspace(-1, 1, 9):
        p.line(*spot(u, k), color=INK.GREEN, width=0.6)
        p.line(*spot(k, u), color=INK.GREEN, width=0.6)
    p.line(*spot(u, 0), color=INK.RED, width=1.6)
    p.text(108, 62, "y = 0", 7, INK.RED, dx=2, dy=6)


def levels_figure(p):
    for k in (0.4, 0.7, 1):
        p.oval(65, 40, 46 * k, 46 * k / 2 ** 0.5, INK.GREEN, width=0.9)
    p.dot(65, 40, "black")
    for u in np.radians(np.arange(0, 360, 30)):
        x, y = 46 * np.cos(u), 46 / 2 ** 0.5 * np.sin(u)
        way = np.array([x, 2 * y])
        way = way / np.hypot(*way) * 9
        p.arrow(65 + x, 40 + y, 65 + x + way[0], 40 + y + way[1], INK.RED, 0.8, 3.5)


def matrix_figure(rows, color=None, brackets=True):
    """The elements of a matrix. color(r, c) tells which cells get a color."""
    def draw(p):
        table = [row.split() for row in rows.split(";")]
        high, wide = len(table), len(table[0])
        step = min(p.box[2] / wide, 26), min(p.box[3] / high, 15)
        x, y = (p.box[2] - wide * step[0]) / 2, (p.box[3] + high * step[1]) / 2
        for r, row in enumerate(table):
            for c, text in enumerate(row):
                left, top = x + c * step[0], y - r * step[1]
                if color:
                    xs = [left + 0.6, left + step[0] - 0.6]
                    ys = [top - 0.6, top - step[1] + 0.6]
                    p.fill([xs[0], xs[1], xs[1], xs[0]], [ys[0], ys[0], ys[1], ys[1]],
                           INK.BLUE if color(r, c) else GRAY, 0.3 if color(r, c) else 0.07)
                p.text(left + step[0] / 2, top - step[1] / 2,
                       text if color else f"${text}$", 8.5)
        for k, side in ((-1, x - 3), (1, x + wide * step[0] + 3)) if brackets else ():
            p.line([side - 4 * k, side, side, side - 4 * k],
                   [y + 1, y + 1, y - high * step[1] - 1, y - high * step[1] - 1], "#374151", 0.9)
    return draw


def area_figure(sum_):
    """The vectors u and v, with their parallelogram or with their sum."""
    def draw(p):
        o, u, v = np.array([22, 12]), np.array([58, 6]), np.array([26, 44])
        if sum_:
            p.arrow(*o, *(o + u + v), INK.GREEN)
            p.text(*(o + u + v), "u + v", 8, INK.GREEN, dx=2, dy=7)
            for q, w in ((u, v), (v, u)):
                p.line(*zip(o + q, o + q + w), color=GRAY, width=0.7, style="--")
        else:
            p.fill(*np.transpose([o, o + u, o + u + v, o + v]), alpha=0.2)
        p.arrow(*o, *(o + u), INK.RED)
        p.arrow(*o, *(o + v), INK.BLUE)
        p.text(*(o + u), "u", 8, INK.RED, dx=7)
        p.text(*(o + v), "v", 8, INK.BLUE, dx=-6, dy=5)
    return draw


def rocket_figure(p):
    x = 60
    p.fill([x - 9, x + 9, x + 9, x + 5, x, x - 5, x - 9], [44, 44, 90, 104, 113, 104, 90], INK.BLUE,
           0.35)
    p.line([x - 9, x + 9, x + 9, x + 5, x, x - 5, x - 9, x - 9],
           [44, 44, 90, 104, 113, 104, 90, 44])
    for k in (-1, 1):
        p.fill([x + 9 * k, x + 20 * k, x + 9 * k], [44, 40, 62], INK.RED, 0.6)
    p.oval(x, 88, 4, fill=0.3)
    p.fill([x - 7, x, x + 7], [43, 12, 43], INK.ORANGE, 0.8)
    p.fill([x - 3.5, x, x + 3.5], [43, 25, 43], "#ffd84d", 1, 2)
    p.arrow(x + 30, 72, x + 30, 104, INK.GREEN, 1.4)
    p.text(x + 30, 104, "$v$", 10, INK.GREEN, dx=8)
    p.arrow(x + 30, 42, x + 30, 14, INK.RED, 1.4)
    p.text(x + 30, 14, "$u_r$", 10, INK.RED, dx=9, dy=3)
    p.text(x - 32, 75, "$m$", 10, dx=-2)
    p.text(x - 32, 24, "$dm$", 10, INK.ORANGE, dx=-2)


def hand_figure(sine):
    """An open hand. Each finger is an angle; its number goes under the root."""
    def draw(p):
        k = 1 if sine else -1
        x, y = 65 - 22 * k, 44
        ends = [(28, -30), (46, -12), (50, 6), (44, 24), (14, 40)]
        for color, more in (("#b45309", 1.4), ("#fbd3a5", 0)):
            for dx, dy in ends:
                p.line([x, x + k * dx], [y, y + dy], color, 11 + more, order=3)
            p.oval(x, y, 9, color=color, fill=1, width=11 + more, order=3)
        for n, ((dx, dy), angle) in enumerate(zip(ends, (0, 30, 45, 60, 90))):
            p.text(x + k * dx * 0.93, y + dy * 0.93, str(n if sine else 4 - n), 9,
                   INK.RED, bold=True)
            p.text(x + k * dx, y + dy, f"{angle}°", 7.5, dx=14 * k if n < 4 else -k * 14)
    return draw


def triangle_figure(p):
    polygon([(30, 10), (104, 10), (30, 70)], (66, 3, "opposite"), (97, 48, "hypotenuse"))(p)
    right_corner(p, 30, 10)
    p.text(8, 40, "adjacent", 9)
    p.oval(30, 70, 14, color=INK.RED, start=270, end=321)
    p.text(38, 50, r"$\theta$", 10, INK.RED)


def home_figure(p):
    """Internet - modem - router - switch, and what is connected to them."""
    def device(x, y, name, color):
        w, h = 23, 8
        p.fill([x - w, x + w, x + w, x - w], [y - h, y - h, y + h, y + h], color, 0.2)
        p.line([x - w, x + w, x + w, x - w, x - w], [y - h, y - h, y + h, y + h, y - h], color)
        p.text(x, y, name, 7.5)
    for x, name in ((30, "Internet"), (100, "Modem"), (170, "Router"), (240, "Switch")):
        device(x, 72, name, GRAY if x == 30 else INK.BLUE)
        if x > 30:
            p.arrow(x - 45, 72, x - 25, 72, "#374151", 1, 4)
    for x, name in ((100, "Phone"), (160, "Laptop"), (220, "Tablet")):
        p.arrow(170, 62, x, 30, INK.ORANGE, 0.9, 4, style="--")
        device(x, 20, name, INK.ORANGE)
    for y, name in ((90, "PC 1"), (54, "PC 2")):
        p.arrow(265, 72, 283, y, "#374151", 1, 4)
        device(308, y, name, INK.GREEN)
    p.text(130, 48, "Wi-Fi", 7.5, INK.ORANGE, dx=-16)
    p.text(268, 92, "cable", 7.5, GRAY)
