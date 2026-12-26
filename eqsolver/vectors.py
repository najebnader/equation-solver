"""
Vectors: products, lines and planes, gradient, divergence and curl.
A new topic is a function ve_... and an entry in VECTORS.
"""
import re

import numpy as np
import sympy as sp

from .formatting import (
    calc_text, calc_value, is_real, number, rounded, table, term, typed_text, vec)
from .reading import (
    RX, RY, normalize, parse_side, read_groups, read_num, read_point, t, UserError, x, y, z)
from .numeric import RZ, derive, floats, real_f
from .background import calc, row_steps, tidy
from .plotting import (
    COLORS, INK, arrows, Handle, held, movable, move_arrow, move_point, plain_axes)
from .matrix_tools import exact, matrix_rows, read_matrix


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


def degrees(cosine):
    return number(np.degrees(np.arccos(np.clip(float(sp.N(cosine)), -1, 1)))) + "°"


def not_zero(v, name):
    if all(e == 0 for e in v):
        raise UserError(f"{name} is the zero vector, so it has no direction.")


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
    return lines, arrows([("A", None, a, INK.BLUE), ("Unit vector", None, unit, INK.RED)],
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
        items = [("A", None, a, INK.BLUE), ("B", a, c, INK.ORANGE)] if sign > 0 else \
            [("A", None, a, INK.BLUE), ("B", None, b, INK.ORANGE),
             ("(From B to A)", b, a, INK.GREEN)]
        return lines, arrows(items + [(f"A {s} B", None, c, INK.GREEN)],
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
        [("k·A", None, k * a, INK.BLUE), ("m·B", k * a, c, INK.ORANGE),
         ("k·A + m·B", None, c, INK.GREEN)],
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
    return lines, arrows([
        ("A", None, a, INK.BLUE), ("B", None, b, INK.ORANGE)], "The angle between A and B",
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
    return lines, arrows([
        ("A", None, a, INK.BLUE), ("B", None, b, INK.ORANGE), ("A × B", None, c, INK.GREEN)],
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
    return lines, arrows([
        ("B", None, b, INK.ORANGE), ("A", None, a, INK.BLUE), ("Projection", None, p, INK.RED),
                          ("Perpendicular part", p, a, INK.GREEN)], "The shadow of A on B",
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
    return lines, arrows([
        ("A", None, a, INK.BLUE), ("B", None, b, INK.ORANGE), ("C", None, c, INK.GREEN)],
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
    return lines, arrows([("Fx", None, sp.Matrix([x0, 0]), INK.ORANGE),
                          ("Fy", sp.Matrix([x0, 0]), sp.Matrix([x0, y0]), INK.GREEN),
                          ("F", None, sp.Matrix([x0, y0]), INK.BLUE)], "The components of F",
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
        ax.plot(*[[p] for p in floats(mid)], "o", color=INK.RED, label="Midpoint")
    return lines, arrows([("A to B", a, b, INK.BLUE)], "Distance and midpoint", more,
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
    return lines, arrows([
        ("AB", a, b, INK.BLUE), ("BC", b, c, INK.ORANGE), ("CA", c, a, INK.GREEN)],
                         "The triangle ABC",
                         drag=[move_point(s, v) for s, v in zip("ABC", (a, b, c))])


def plane_text(n, d):
    e = sum(k * s for k, s in zip(n, sp.symbols("x y z")))
    return f"{calc_text(e)} = {calc_text(d)}"


def draw_plane(ax, n, p, wide):
    """A square piece of the plane around the point p."""
    n = n / np.linalg.norm(n)
    u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    s = np.array([[-wide, wide], [-wide, wide]])
    X = [p[k] + s * u[k] + s.T * v[k] for k in range(3)]
    ax.plot_surface(*X, color=INK.BLUE, alpha=0.25)


def ve_plane(t):
    a, b, c = read_vectors(t, "ABC", "Point", three=True)
    u, v = b - a, c - a
    n = cross(u, v)
    if length(n) == 0:
        raise UserError("The three points lie on one line, so there are many planes.")
    m = n                                           # shorter: with small whole numbers
    if all(e.is_Rational for e in n):
        m = n * sp.ilcm(*[e.q for e in n], 1)
        m = m / sp.igcd(*m)
        m = -m if next(e for e in m if e != 0) < 0 else m
    m = sp.Matrix(m)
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
        ax.plot(*points.T, "o", color=INK.RED)
    return lines, arrows([
        ("AB", a, b, INK.ORANGE), ("AC", a, c, INK.GREEN), ("Normal n", mid, tip, INK.BLUE)],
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
    x0 = floats(a)

    def more(ax):
        v = floats(d)
        ks = [min(0, float(k), 1) - 0.3, max(1, float(k)) + 0.3]
        ax.plot(*np.array([x0 + q * v for q in ks]).T, color=INK.BLUE, lw=1.5)
        ax.plot(*floats(p)[:, None], "o", color=INK.RED)
    return lines, arrows([("v", a, a + d, INK.BLUE), ("Distance", foot, p, INK.RED)],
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
        ax.plot(*floats(p)[:, None], "o", color=INK.RED)
    return lines, arrows([("Normal n", p, p + n, INK.BLUE), ("Distance", foot, p, INK.RED)],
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
        for start, way, k, color in ((a, u, s, INK.BLUE), (b, v, r, INK.ORANGE)):
            ks = [min(0, float(k)) - 0.5, max(1, float(k)) + 0.5]
            ax.plot(*np.array([floats(start) + j * floats(way) for j in ks]).T, color=color, lw=1.5)
    items = [("u", a, a + u, INK.BLUE), ("v", b, b + v, INK.ORANGE)]
    return lines, arrows(items + ([("Shortest distance", p, q, INK.RED)] if far != 0 else []),
                         "Two lines in space", more,
                         drag=[move_point("A", a), move_arrow("u", u, a),
                               move_point("B", b), move_arrow("v", v, b)])


# ----- vector calculus --------------------------------------------------------
RT = sp.Symbol("t", real=True)
SPACE = (RX, RY, RZ)


def read_field(text, label, letters=SPACE):
    e = re.sub(r"^[^=]*=", "", normalize(text or "")).strip()
    if not e:
        raise UserError(f"Enter {label}.")
    e = parse_side(e).subs({x: RX, y: RY, z: RZ, t: RT})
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
    flat = not f.has(RZ)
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
        g, slope = real_f(f, RX, RY, RZ), floats(here)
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
                        arrowprops=dict(arrowstyle="-|>", color=INK.RED, lw=3))
        ax.plot(*c[:2], "o", color=INK.RED), ax.set_aspect("equal")
        ax.set(xlim=X[0, [0, -1]], ylim=Y[[0, -1], 0])
        ax.plot([], [], color=INK.RED, lw=3, label="∇f, its direction")
        movable(ax, [move_in_plane("P", p)])
        if turn:
            ax.annotate("", c[:2] + floats(u)[:2] / turn, c[:2],
                        arrowprops=dict(arrowstyle="-|>", color=INK.ORANGE, lw=3))
            ax.plot([], [], color=INK.ORANGE, lw=3, label="u, its direction")
            movable(ax, [move_in_plane("u", u, c[:2], 1 / turn)])
        ax.legend(fontsize=9, loc="upper right")
    return lines, plot


def ve_curl(t):
    F = [read_field(t[k], label) for k, label in (("f", "Fx"), ("g", "Fy"), ("h", "Fz"))]
    P, Q, R = F
    d = lambda e, v: derive(e, v)
    parts = shorter(d(P, RX), d(Q, RY), d(R, RZ), d(P, RX) + d(Q, RY) + d(R, RZ),
                    d(R, RY) - d(Q, RZ), d(P, RZ) - d(R, RX), d(Q, RX) - d(P, RY))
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
            ax.plot(*c[:2], "o", color=INK.RED)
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
    plot = arrows([("Velocity v", p, p + v0, INK.BLUE), ("Acceleration a", p, p + a0, INK.RED)],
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
