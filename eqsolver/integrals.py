"""Solves the topics of integrals_topics.py over a path, a surface or a body."""
import re

import numpy as np
import sympy as sp

from .formatting import calc_text, is_real, times, unit_text, vec
from .reading import FUNCS, INFINITE, RX, RY, normalize, parse_side, UserError
from .numeric import PARAMS, RZ, fill, gauss_grid, real_f
from .background import calc
from .plotting import INK
from .physics_topics import PHYSICS
from .physics import solve_physics
from .integrals_topics import PATHS, SURFACES, SYSTEMS, TIME, VOLUMES, Vec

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


def solve_region(topic, texts):
    """Solves one of the integrals 8 to 30. Returns (result lines, plot function)."""
    data = THIRTY[topic]
    g = Region(data, texts)
    kind, letters = g.kind, {p: sp.Symbol(s) for p, s in zip(PARAMS, g.letters)}
    text = lambda e: calc_text(sp.sympify(e).subs(letters, simultaneous=True))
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
        lines += [f"r({', '.join(g.letters)}) = {vec(g.r, text)}"]
    lines += [f"{s} from {text(a)} to {text(b)}" for s, (_, a, b) in zip(g.letters, g.limits)]
    if g.f is not None:
        lines += [f"{data['scalar'][0]} = {text(g.f)}"]
    if g.F is not None:
        s = data["field"][0]
        where = {"path": "path", "surface": "surface"}[kind]
        shown_F = vec(plain[:3], text)
        lines += [f"{s} on the {where} = {shown_F}"] if len(shown_F) < 200 else []
    if kind == "path" and (g.F is not None or data.get("point")):
        lines += [f"dr = {vec(g.dr, text)} dt"]
    if kind == "surface" and g.F is not None:
        lines += [f"dS = {vec(plain[3:], text)} du dv"]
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
    ax.plot(*line, color=INK.BLUE, lw=2.5, label="Path")
    for k, color, name in ((0, INK.GREEN, "Start"), (-1, INK.RED, "End")):
        ax.plot(*[[p[k]] for p in line], "o", color=color, ms=7, label=name, zorder=5)
    if arrows is not None:
        letter = data["field"][0]
        long = np.sqrt(np.sum(arrows ** 2, axis=0))
        scale = 0.22 * size / (np.nanmax(long) or 1)
        tips = np.nan_to_num(arrows * scale)
        if flat:
            ax.quiver(*here[:2], *tips[:2], angles="xy", scale_units="xy", scale=1,
                      color=INK.ORANGE, width=0.005, zorder=4, label=f"Field {letter}")
            ends = [np.append(p, p + d) for p, d in zip(here[:2], tips[:2])]
            ax.plot(*ends, alpha=0)             # so that the arrows fit in the plot
        else:
            ax.quiver(*here, *tips, color=INK.ORANGE, lw=1.3, label=f"Field {letter}")
    if data.get("point"):
        P = [float(g["p" + s]) for s in "xyz"]
        ax.plot(*[[p] for p in P], "o", color=INK.ORANGE, ms=7, label="Point P")
        B = np.array([values["B" + s] for s in "xyz"])
        if np.linalg.norm(B):
            ax.quiver(*P, *(B / np.linalg.norm(B) * 0.4 * size), color=INK.ORANGE, lw=2)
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
    low.plot(ts, total, color=INK.ORANGE, lw=2.5)
    low.plot(b, total[-1], "o", color=INK.RED, ms=7)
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
                  *[(p * 0.25 * size / longest).ravel() for p in arrows], color=INK.RED, lw=1.1)
        ax.plot([], [], color=INK.RED, label="Field " + data["field"][0] if g.F is not None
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
        ax.plot(*[[c] for c in spot], "o", color=INK.RED, ms=9, zorder=10,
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
