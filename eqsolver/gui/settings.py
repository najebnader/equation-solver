"""
The menu Settings: all its choices, the file that keeps them, and the window with the colors.

To add a setting: one line in CHOICES (a list) or SWITCHES (on or off), its name in
SETTINGS_ORDER, and settings.get(name) where it is needed. If the window must do something at
once after a change, add that to Settings.apply() or change().
"""
import json
import os
import re
import tkinter as tk
from tkinter import colorchooser, messagebox, ttk

from .. import formatting
from ..pdf import PAPERS
from ..plotting import INK, set_plot_colors

SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".equation_solver.json")
TEXT_SIZES = {"Small": 0.85, "Normal": 1, "Large": 1.25, "Very large": 1.5}
CURVE_WIDTHS = {"Thin": 0.6, "Normal": 1, "Thick": 1.8}
DIGIT_NAMES = {"8 digits:  3.1415927": 8, "6 digits:  3.14159": 6, "5 digits:  3.1416": 5,
               "4 digits:  3.142": 4, "3 digits:  3.14": 3}
# The lists in the menu Settings: (title, what a new user has, all the choices)
CHOICES = {
    "size": ("Text size", "Normal", list(TEXT_SIZES)),
    "font": ("Font of the solution", "Consolas", [
        "Consolas", "Courier New", "Lucida Console", "Cascadia Mono", "DejaVu Sans Mono"]),
    "digits": ("Digits in the results", "8 digits:  3.1415927", list(DIGIT_NAMES)),
    "angles": ("Angles in Trigonometry", "Degrees", ["Degrees", "Radians"]),
    "width": ("Thickness of the curves", "Normal", list(CURVE_WIDTHS)),
    "paper": ("Paper of the PDF", "A4", list(PAPERS)),
    "saved": ("After saving a PDF", "Ask to open it", [
        "Ask to open it", "Always open it", "Never open it"]),
    "start": ("Start page", "Any Problem", [
        "Any Problem", "Equations", "Geometry", "Trigonometry", "Calculus", "Physics", "Matrices",
        "Statistics", "Numerical", "Vectors", "50 Formulas", "Formula Sheets",
        "The last open page"]),
    "window": ("Window at the start", "Normal", ["Normal", "Whole screen", "As I left it"]),
}
# The choices that are only on or off: (title, what a new user has)
SWITCHES = {
    "colored": ("Color the result: correct or wrong", True),
    "grid": ("Grid in the plot", True),
    "names": ("Names of the curves in the plot", True),
    "pdf_plot": ("Plot in the PDF", True),
    "pdf_date": ("Date in the PDF", True),
    "top": ("Window always on top", False),
    "enter": ("Enter key solves (in the small boxes)", False),
}
# The menu Settings, with None for a line between two groups
SETTINGS_ORDER = ["size", "font", "digits", "angles", "colored", None, "width", "grid", "names",
                  None, "paper", "saved", "pdf_plot", "pdf_date", None,
                  "start", "window", "top", "enter"]
COLOR_PARTS = {
    "good": ("Correct result", "#1c7a43"), "bad": ("Wrong, or not solved", "#c8372d"),
    "paper": ("Background of the result", "#f7f7f4"), "typed": ("Text that you type", "#000000"),
    "first": ("Plot: first curve", INK.BLUE), "second": ("Plot: second curve", INK.ORANGE),
    "third": ("Plot: third curve", INK.GREEN), "points": ("Plot: points and marks", INK.RED)}
PLOT_COLORS = "first", "second", "third", "points"
# Ready colors: only what is different from the normal ones
READY_COLORS = {
    "Normal": {},
    "Blue": {"good": "#1f4fa8", "paper": "#eef4fc", "typed": "#12315f"},
    "Dark result": {"good": "#7ee0a0", "bad": "#ff8a80", "paper": "#1e2227"},
    "Strong colors": {"good": "#006b2d", "bad": "#d00000", "paper": "#ffffff", "first": "#0033cc",
                      "second": "#e06000", "third": "#008a2e", "points": "#d00000"},
    "For color blindness": {"good": "#005a9c", "bad": "#b84a00", "first": "#0072b2",
                            "second": "#e69f00", "third": "#009e73", "points": "#d55e00"},
}


def read_settings():
    """
    What the user chose in the menu Settings: {name: value} with all the names of CHOICES
    and SWITCHES, the colors, and also the last page and the last place of the window.
    """
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as file:
            saved = json.load(file)
    except (OSError, ValueError):
        saved = {}
    saved = saved if isinstance(saved, dict) else {}
    good = {name: saved.get(name) if saved.get(name) in values else normal
            for name, (_, normal, values) in CHOICES.items()}
    for name, (_, normal) in SWITCHES.items():
        good[name] = saved[name] if isinstance(saved.get(name), bool) else normal
    colors = saved.get("colors") if isinstance(saved.get("colors"), dict) else {}
    good["colors"] = {name: colors[name] if re.fullmatch("#[0-9a-fA-F]{6}", str(colors.get(name)))
                      else normal for name, (_, normal) in COLOR_PARTS.items()}
    good["page"], good["place"] = str(saved.get("page")), str(saved.get("place"))
    return good


class Settings:
    def __init__(self, app):
        self.app = app
        self.saved = read_settings()
        self.colors = self.saved["colors"]
        self.options = {name: (tk.BooleanVar if name in SWITCHES else tk.StringVar)(
            value=self.saved[name]) for name in (*CHOICES, *SWITCHES)}
        self.window = None                          # the window with the colors

    def get(self, name):
        return self.options[name].get()

    def save(self, quiet=False):
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as file:
                json.dump({**{name: q.get() for name, q in self.options.items()},
                           "colors": self.colors, "page": self.saved["page"],
                           "place": self.saved["place"]}, file)
        except OSError as err:
            if not quiet:
                messagebox.showwarning(
                    "Settings", "The new settings work now, but they could not be "
                    f"saved for the next time:\n{err.strerror}", parent=self.app.root)

    # ----- what happens at once after a change -----
    def apply(self):
        """Fonts, colors, digits and the place on top. The rest is read when it is needed."""
        app, colors, output = self.app, self.colors, self.app.output
        for (size, family, *_), kind in app.fonts.items():
            kind.config(size=round(size * TEXT_SIZES[self.get("size")]))
            if family == "Consolas":
                kind.config(family=self.get("font"))
        app.root.after_idle(app.fit_page)
        # a dark paper gets light letters
        light = sum(k * v for k, v in zip((0.3, 0.6, 0.1), app.root.winfo_rgb(colors["paper"])))
        output.config(bg=colors["paper"], fg="black" if light > 0x8000 else "white")
        for kind in ("good", "bad"):
            output.tag_config(kind, foreground=colors[kind] if self.get("colored") else "")
        for box in app.text_boxes:
            box.config(fg=colors["typed"], insertbackground=colors["typed"])
        ttk.Style().configure("TEntry", foreground=colors["typed"])
        set_plot_colors(*(colors[q] for q in PLOT_COLORS))
        formatting.DIGITS = DIGIT_NAMES[self.get("digits")]
        app.root.attributes("-topmost", self.get("top"))

    def change(self, name):
        """The user has changed one choice."""
        app, area = self.app, self.app.area
        self.apply()
        if name == "digits":
            app.solve_again()
        elif name in ("width", "grid", "names") and app.plot and not app.busy and not area.moving:
            view = area.view()                      # the same plot, with the new look
            area.draw(app.plot, turn=view[0][3] if view else None)
        self.save()

    def normal(self):
        """Everything as a new user has it."""
        for name, (_, normal, *_) in (*CHOICES.items(), *SWITCHES.items()):
            self.options[name].set(normal)
        self.change_colors({name: color for name, (_, color) in COLOR_PARTS.items()})
        self.app.solve_again()

    # ----- the place of the window -----
    def whole_screen(self, new=None):
        """Is the window as large as the screen? With new=True it becomes so."""
        root = self.app.root
        try:                                        # Windows and macOS
            return root.state("zoomed") if new else root.state() == "zoomed"
        except tk.TclError:                         # Linux
            return root.attributes("-zoomed", True) if new else False

    def place_window(self):
        """The size and the place of the window at the start."""
        root, place = self.app.root, self.saved["place"]
        if self.get("window") == "Normal":
            return
        found = re.fullmatch(r"(\d+)x(\d+)\+(\d+)\+(\d+)", place)
        if self.get("window") == "Whole screen" or place == "whole":
            self.whole_screen(True)
        elif found:
            wide, high, left, top = map(int, found.groups())
            seen = left < root.winfo_screenwidth() - 100 and top < root.winfo_screenheight() - 100
            root.geometry(f"{wide}x{high}" + (f"+{left}+{top}" if seen else ""))

    def remember_window(self):
        """Keeps the page and the window for the next time, if Settings says so."""
        if self.get("window") == "As I left it" or self.get("start") == "The last open page":
            self.saved["page"] = self.app.page.name
            self.saved["place"] = "whole" if self.whole_screen() else self.app.root.geometry()
            self.save(quiet=True)

    # ----- the colors -----
    def change_colors(self, new):
        """new: {part: color}"""
        old = dict(self.colors)
        self.colors.update(new)
        self.apply()
        if any(old[q] != self.colors[q] for q in PLOT_COLORS):
            self.app.solve_again()                  # some results keep the colors of their arrows
        self.save()

    def color_window(self):
        """A window with a button for each color. A change shows at once in the program."""
        if self.window and self.window.winfo_exists():
            self.window.lift()
            return
        colors, buttons = self.colors, {}
        window = self.window = tk.Toplevel(self.app.root)
        window.title("Colors")
        window.transient(self.app.root)
        window.resizable(False, False)
        plot = self.app.area.canvas.get_tk_widget()
        window.geometry(f"+{plot.winfo_rootx() + 30}+{plot.winfo_rooty() + 30}")
        body = ttk.Frame(window, padding=14)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text="Press a color to change it").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        def use(new):
            self.change_colors(new)
            for name, q in buttons.items():
                q.config(bg=colors[name], activebackground=colors[name])

        def pick_color(name):
            color = colorchooser.askcolor(colors[name], parent=window,
                                          title=COLOR_PARTS[name][0])[1]
            if color:
                ready.set("")
                use({name: str(color)})

        def pick_ready(_event=None):
            use({**{name: color for name, (_, color) in COLOR_PARTS.items()},
                 **READY_COLORS[ready.get()]})
        for k, (name, (title, _)) in enumerate(COLOR_PARTS.items(), 1):
            ttk.Label(body, text=title).grid(row=k, column=0, sticky="w", pady=3, padx=(0, 24))
            buttons[name] = tk.Button(body, width=10, relief="solid", bd=1, cursor="hand2",
                                      bg=colors[name], activebackground=colors[name],
                                      command=lambda name=name: pick_color(name))
            buttons[name].grid(row=k, column=1, sticky="ew", pady=3)
        ttk.Label(body, text="Ready colors").grid(row=20, column=0, sticky="w", pady=(14, 0))
        ready = ttk.Combobox(body, values=list(READY_COLORS), state="readonly", width=20)
        ready.grid(row=20, column=1, sticky="ew", pady=(14, 0))
        ready.bind("<<ComboboxSelected>>", pick_ready)
        ttk.Button(body, text="Normal colors",
                   command=lambda: (ready.set("Normal"), pick_ready())).grid(
            row=21, column=0, sticky="w", pady=(14, 0))
        ttk.Button(body, text="Close", command=window.destroy).grid(
            row=21, column=1, sticky="e", pady=(14, 0))
        window.bind("<Escape>", lambda _event: window.destroy())
