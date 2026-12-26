"""What all the plots share: colors, axes, arrows, and the points that the mouse can move."""
from types import SimpleNamespace

import numpy as np

from .formatting import rounded, typed_text
from .numeric import floats, real_f

# The colors of all the plots. The user can change them, so always write INK.BLUE and
# never copy the color into a name of your own
INK = SimpleNamespace(BLUE="#1f5fa8", RED="#c8372d", GREEN="#2b8a5a", ORANGE="#c77700")
COLORS = [INK.BLUE, INK.ORANGE, INK.GREEN, "#7a4fa3", INK.RED]


def set_plot_colors(first, second, third, points):
    """The colors that the user chose for all the plots."""
    INK.BLUE, INK.ORANGE, INK.GREEN, INK.RED = first, second, third, points
    COLORS[:] = [first, second, third, "#7a4fa3", points]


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
            color = INK.RED if k == axis else "#333"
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


def curve(ax, e, xs, **style):
    ys = break_jumps(real_f(e)(xs))
    ax.plot(xs, ys, **{"lw": 2, **style})
    return ys


def finish(fig, ax, arrays, near=None):
    if any(np.isfinite(a).any() for a in arrays):
        nice_ylim(ax, arrays, near=near)
    fig.legend(fontsize=9, loc="outside lower center", ncols=2)


def plain_axes(fig, xlabel="", ylabel="", title=""):
    ax = fig.add_subplot(111)
    ax.grid(True, alpha=0.3)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, fontsize=11)
    return ax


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
