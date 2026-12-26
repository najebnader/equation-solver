"""
The plot on the right side of the window, and moving its arrows and points with the mouse.
A result brings a function plot(fig). The points that can move are in fig.handles, where
movable() of plotting.py puts them.
"""
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from ..plotting import Screen, draw_handles, set_plot_style
from ..reading import UserError
from .pages import get_text
from .settings import CURVE_WIDTHS


class PlotArea:
    def __init__(self, app, parent):
        self.app = app
        self.fig = Figure(figsize=(7, 6), layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.fig.handles = {}
        self.page = None                            # the page of the present plot
        self.moving = {}                            # empty when nothing is being moved
        self.next_view = None                       # the view for the next plot
        self.chosen = None                          # the point with the arrows x, y, z
        for event, action in (("button_press_event", self.grab),
                              ("motion_notify_event", self.drag),
                              ("button_release_event", self.release)):
            self.canvas.mpl_connect(event, action)

    # ----- drawing -----
    def view(self):
        """The limits of all the axes, and in space also the direction of the view."""
        return [(ax.name, ax.get_position(), [getattr(ax, f"get_{s}lim")() for s in (
            "xyz" if ax.name == "3d" else "xy")],
            (ax.elev, ax.azim, getattr(ax, "roll", 0)) if ax.name == "3d" else None)
            for ax in self.fig.axes]

    def draw(self, plot, view=None, turn=None):
        """
        Draws a result. With view (from view()) the axes stay as they were, and only the
        arrows, the points and the curves change. turn is only the direction of the view.
        """
        fig, option = self.fig, self.app.settings.get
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
            set_plot_style(fig, option("grid"), option("names"), CURVE_WIDTHS[option("width")])
        natural = [q[2] for q in self.view()]       # what the plot would like to show
        if view and [q[0] for q in view] != [ax.name for ax in fig.axes]:
            self.draw(plot)                         # another kind of plot: start again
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
        if self.chosen not in fig.handles:
            self.chosen = next(iter(fig.handles), None)
        draw_handles(fig, self.chosen, self.moving.get("axis"))
        self.canvas.draw()
        return natural

    def draw_marks(self, axis=None):
        """Only the signs for the mouse, on the plot that is already there."""
        draw_handles(self.fig, self.chosen, axis)
        self.canvas.draw_idle()

    # ----- the mouse -----
    def near(self, event):
        """(name, axis) of the point, the arrow or the axis x, y, z under the mouse."""
        if self.toolbar.mode or self.page is not self.app.page:
            return None
        mouse, found = np.array([event.x, event.y]), []

        def far(p, q, first=0):                     # distance to the part of p-q after first
            way = q - p
            k = np.clip((mouse - p) @ way / max(way @ way, 1e-9), first, 1)
            return np.linalg.norm(p + k * way - mouse) / screen.unit
        for name, h in self.fig.handles.items():
            screen = Screen(h.ax)
            p = screen.place(h.point)
            for k in range(len(h.names) if name == self.chosen else 0):
                q = screen.axis_end(h, k)
                if np.linalg.norm(q - p) > 14 * screen.unit and far(p, q, 0.55) < 8:
                    found.append((0, far(p, q, 0.55), name, k))
            if far(p, p) < 14:
                found.append((1, far(p, p), name, None))
            elif h.start is not None and far(screen.place(h.start), p) < 6:
                found.append((2, far(screen.place(h.start), p), name, None))
        return min(found, key=lambda q: q[:2])[2:] if found else None

    def grab(self, event):
        """The mouse button goes down on a point."""
        found = self.near(event)
        if event.button != 1 or not found or self.app.busy:
            return
        h, axis = self.fig.handles[found[0]], found[1]
        if h.ax.name == "3d":                       # move the arrow, do not turn the plot
            h.ax.disable_mouse_rotation()
        # the view stays still while the arrow moves. A plot 10 wide moves in steps of 0.1
        self.moving.update(
            handle=h, axis=axis, screen=Screen(h.ax), view=self.view(),
            digits=1 - int(np.floor(np.log10(np.ptp(h.ax.get_xlim()) / 3))),
            start=(event.x, event.y), mouse=None, planned=False)
        self.chosen = h.name
        self.draw_marks(axis)

    def drag(self, event):
        now = self.moving
        if not now:
            self.canvas.get_tk_widget().config(cursor="hand2" if self.near(event) else "")
            return
        if not now["mouse"] and np.hypot(event.x - now["start"][0], event.y -
                                         now["start"][1]) < 3 * now["screen"].unit:
            return                                  # a click may shake a little
        now["mouse"] = event.x, event.y
        if not now["planned"]:                      # many events, but one drawing at a time
            now["planned"] = True
            self.app.root.after(15, self.redraw)

    def redraw(self):
        """Writes the new numbers in the boxes, solves again and draws again."""
        now, app = self.moving, self.app
        if not now or not now["mouse"]:
            return
        now["planned"] = False
        h, axis, screen, page = now["handle"], now["axis"], now["screen"], app.page
        shift = screen.point(now["mouse"], h.point, axis) - \
            screen.point(now["start"], h.point, axis)
        boxes, old = page.mouse_boxes, {}
        try:
            texts = h.write(h.point + shift, now["digits"], axis)
            close = texts.pop("near", None)
            old = {s: get_text(boxes[s]) for s in texts}
            if old == texts:
                return
            for s, text in texts.items():
                page.set_text(boxes[s], text)
            solver, *rest = page.task()
            lines, plot = solver(*rest, close) if close else solver(*rest)
        except UserError:                           # such as the zero vector: stay where it was
            for s, text in old.items():
                page.set_text(boxes[s], text)
            return
        app.write(lines, "good")
        app.solved, app.plot = (solver, *rest), plot
        app.shown = {"page": page.name, "problem": page.problem(), "lines": lines}
        now.update(moved=True, plot=plot, close=close, natural=self.draw(plot, now["view"]))
        if h.name not in self.fig.handles:          # another box was changed to 3D
            self.release()

    def release(self, _event=None):
        """The mouse button is up. The view changes only if the result left it."""
        if self.moving and self.moving["planned"]:  # the last place of the mouse
            self.redraw()
        if not self.moving:
            return
        now = dict(self.moving)
        self.moving.clear()
        for ax in self.fig.axes:
            if ax.name == "3d":
                ax.mouse_init()                     # the plot can turn again
        fits = not now.get("moved") or self.still_fits(now["view"], now["natural"])
        if now.get("close"):                        # only a quick answer until now
            if fits:
                self.next_view = now["view"]
            self.app.run(quiet=True)
        elif fits:
            self.draw_marks()
        else:
            self.draw(now["plot"], turn=now["view"][0][3])

    def still_fits(self, view, natural):
        """Is everything inside the axes, and not too small to see?"""
        fig = self.fig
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
