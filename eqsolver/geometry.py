"""Geometric formulas: 16 shapes. A new shape needs an entry in SHAPES and its drawing."""
import numpy as np
import sympy as sp

from .formatting import geo_text, geo_value, is_real
from .reading import normalize, parse_side, UserError
from .plotting import INK
from .equations import poly_roots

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
        return ([*head, "Formulas:", *map(geo_text, shape["laws"]), "", "Symbols:",
                 *(f"{s} : {text}" for s, text, _ in shape["items"]), "",
                 "Enter the values you know, then press Solve and Plot."],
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


def draw_shapes(fig, name, solutions, letters=None):
    """
    Draws the shape (or shapes) with real proportions and labelled sizes. letters has other
    letters for the sizes, see fifty_formulas.py. A size without a letter gets no text.
    """
    shape = SHAPES[name]
    solid = any(d == 3 for _, _, d in shape["items"])
    for k, known in enumerate(solutions, 1):
        ax = fig.add_subplot(1, len(solutions), k,
                             **({"projection": "3d"} if solid else {}))
        exact = all(s in known for s in shape["size"])
        g = known if exact else shape["size"]

        def tag(s):
            text = s if letters is None else letters.get(s, "")
            return f"{text} = {known[s]:.5g}" if text and s in known else text
        (draw_solid if solid else draw_flat)(ax, name, g, tag)
        title = name + (f" ({k})" if len(solutions) > 1 else "")
        ax.set_title(title + ("" if exact else " - not to scale"), fontsize=11)


def draw_flat(ax, name, g, tag):
    """Flat shapes."""
    def side(p, q, text, away, style="-"):
        """A side from p to q, with its text on the side away from the point away."""
        p, q = np.array(p, float), np.array(q, float)
        ax.plot(*zip(p, q), color=INK.RED if style == "--" else INK.BLUE, ls=style, lw=2)
        n = np.array([q[1] - p[1], p[0] - q[0]])
        n = n / (np.linalg.norm(n) or 1)
        if n @ (np.array(away) - (p + q) / 2) > 0:
            n = -n
        ax.annotate(text, (p + q) / 2, xytext=14 * n, textcoords="offset points",
                    color=INK.RED if style == "--" else "black", fontsize=11,
                    ha="right" if n[0] < -0.3 else "left" if n[0] > 0.3 else "center",
                    va="center")

    def polygon(points, texts):
        ax.fill(*zip(*points), color=INK.BLUE, alpha=0.15)
        center = np.mean(points, axis=0)
        for k, text in enumerate(texts):
            side(points[k], points[(k + 1) % len(points)], text, center)

    def height(px, top, base):
        """Dashed height from (px, top); extends the base if it falls outside."""
        if not tag("h"):
            return
        end = min(max(px, 0), base)
        if end != px:
            ax.plot([end, px], [0, 0], ":", color="#777")
        side((px, 0), (px, top), tag("h"), (px - 1, top / 2), "--")

    if name in ("Square", "Rectangle"):
        a, b = g["a"], g.get("b", g["a"])
        polygon([(0, 0), (a, 0), (a, b), (0, b)],
                [tag("a"), tag("b" if name == "Rectangle" else "a"), "", ""])
        if tag("d"):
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
        ax.annotate(tag("p"), (-p / 2, 0), xytext=(0, 5), color=INK.RED, ha="center",
                    textcoords="offset points")
        ax.annotate(tag("q"), (0, q / 3), xytext=(5, 0), color=INK.RED,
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
            ax.plot(0.2 * r * np.cos(u), 0.2 * r * np.sin(u), color=INK.ORANGE, lw=2)
            ax.annotate(tag("θ") + "°", (0.24 * r * np.cos(m), 0.24 * r * np.sin(m)),
                        color=INK.ORANGE, va="center",
                        ha="left" if np.cos(m) >= 0 else "right")
        ax.fill(px, py, color=INK.BLUE, alpha=0.15)
        ax.plot(px, py, color=INK.BLUE, lw=2)
        side((0, 0), (r, 0), tag("r"), (0, 1), "--")
        ax.plot(0, 0, "o", color=INK.RED, ms=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.25)
    ax.grid(True, alpha=0.3)


def draw_solid(ax, name, g, tag):
    """Solid shapes."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def line(p, q, text, color=INK.RED):
        ax.plot(*zip(p, q), color=color, lw=2.2, zorder=10)
        ax.text(*(np.array(p, float) + np.array(q, float)) / 2, text,
                color=color, fontsize=11, zorder=11, ha="center", va="center",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5))

    def turn(radii, heights):
        """Solid of revolution: turns the curve (radius, height) around the z axis."""
        u = np.linspace(0, 2 * np.pi, 60)
        R, H = (np.array(q, float)[:, None] * np.ones(60) for q in (radii, heights))
        ax.plot_surface(R * np.cos(u), R * np.sin(u), H, color=INK.BLUE, alpha=0.3,
                        linewidth=0, rcount=60, ccount=60)

    def ring(r, h):
        u = np.linspace(0, 2 * np.pi, 100)
        ax.plot(r * np.cos(u), r * np.sin(u), 0 * u + h, color=INK.BLUE, lw=1.5)

    if name in ("Cube", "Cuboid"):
        a, b, c = g["a"], g.get("b", g["a"]), g.get("c", g["a"])
        low = [(0, 0, 0), (a, 0, 0), (a, b, 0), (0, b, 0)]
        up = [(p, q, c) for p, q, _ in low]
        faces = [low, up] + [[low[k], low[(k + 1) % 4], up[(k + 1) % 4], up[k]]
                             for k in range(4)]
        box = ((0, a), (0, b), (0, c))
        cube = name == "Cube"
        line(low[0], low[1], tag("a"))
        line(low[1], low[2], tag("a" if cube else "b"), INK.GREEN)
        line(low[2], up[2], tag("a" if cube else "c"), INK.ORANGE)
    elif name == "Square pyramid":
        m, h = g["a"] / 2, g["h"]
        low = [(-m, -m, 0), (m, -m, 0), (m, m, 0), (-m, m, 0)]
        faces = [low] + [[low[k], low[(k + 1) % 4], (0, 0, h)] for k in range(4)]
        box = ((-m, m), (-m, m), (0, h))
        line(low[0], low[1], tag("a"))
        line((0, 0, 0), (0, 0, h), tag("h"), INK.GREEN)
        line((m, 0, 0), (0, 0, h), tag("s"), INK.ORANGE)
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
            line((0, 0, 0), (0, 0, h), tag("h"), INK.GREEN)
            if name != "Cylinder":
                line((bottom, 0, 0), (top, 0, h), tag("s"), INK.ORANGE)
            if "R" in g:
                line((0, 0, h), (-top, 0, h), tag("r"))
            box = ((-bottom, bottom), (-bottom, bottom), (0, h))
    if faces:
        ax.add_collection3d(Poly3DCollection(faces, facecolors=INK.BLUE, alpha=0.2,
                                             edgecolors=INK.BLUE, linewidths=1.5))
    # Same scale on all three axes, so a sphere is not distorted
    size = np.array([b - a for a, b in box])
    ax.set_xlim(*box[0]), ax.set_ylim(*box[1]), ax.set_zlim(*box[2])
    ax.set_box_aspect(np.maximum(size, 0.02 * size.max()))
    ax.set_axis_off()            # sizes are written on the shape, no axes needed
