"""
The pages on the left side of the window. Each page is one class.

To add a page: write a class here that says which boxes it has (build) and what it solves
(task), and add it to the list PAGES at the end of this file. The menus find it there.
"""
import re
import tkinter as tk
from tkinter import ttk

from ..any_problem import ANY_EXAMPLES, ANY_KEYS, BLANK, solve_any
from ..calculus import CALCULATORS, WIDE, calc_fields, formula_text, solve_calc
from ..calculus_formulas import CALCULUS
from ..equations import EXAMPLES, solve_text
from ..fifty_formulas import ALL_FORMULAS, FORMULAS, formula_boxes, solve_formula
from ..formula_sheets import find_laws, sheet_items, show_sheet
from ..geometry import SHAPES, solve_geometry
from ..integrals import PHYSICS_GROUPS, physical_boxes, solve_physical
from ..integrals_topics import SYSTEMS
from ..matrix_operations import (
    ALL_OPERATIONS, MATRIX_GROUPS, operation_example, solve_operation)
from ..matrix_types import ALL_TYPES, solve_matrix
from ..reading import VARS, UserError, normalize
from ..sheet_data import SHEETS
from ..topics import ALL_TOOLS, TOOLS, TOOLS_WIDE, solve_tool
from ..trigonometry import IDENTITIES, TRIG_TOPICS, solve_trig, trig_fields
from ..formatting import trig_text


def get_text(box):
    return box.get("1.0", "end-1c") if isinstance(box, tk.Text) else box.get()


class Page:
    """
    What the pages have in common: a list of topics, and under it one small box for each
    value that the chosen topic needs.
    name    : the name in the menus
    groups  : the topics {group: topics}. The group "" has no arrow of its own in the menu
    solve   : the function that solves a topic:  solve(topic, {symbol: text})
    colored : False for a page where one looks something up: nothing there is right or wrong
    """
    name, groups, solve, colored = "", {}, None, True

    def __init__(self, app):
        self.app = app
        self.frame = ttk.Frame(app.tabs, padding=8)
        app.tabs.add(self.frame, text=self.name)
        self.opened = False                         # has the user already seen this page?
        self.group = self.topics = self.formulas = self.examples = None     # the lists
        self.entries = {}                           # the small boxes {symbol: box}
        self.mouse_boxes = self.entries             # those that the mouse can fill
        self.build()

    # ----- parts of a page -----
    def label(self, text, parent=None, **more):
        ttk.Label(parent or self.frame, text=text, anchor="w", **more).pack(fill="x")

    def choice(self, picked, values=(), pady=(4, 6), **more):
        """A list to choose from. picked is called after each choice."""
        box = ttk.Combobox(self.frame, values=list(values), state="readonly", **more)
        box.pack(fill="x", pady=pady)
        box.bind("<<ComboboxSelected>>", picked)
        return box

    def text_box(self, parent=None, pady=0, **more):
        """A large box. Ctrl+Enter in it solves the problem."""
        box = tk.Text(parent or self.frame, font=self.app.mono, undo=True, **more)
        box.pack(fill="x", pady=pady)
        box.bind("<Control-Return>", self.app.run)
        self.app.text_boxes.append(box)
        return box

    def two_lists(self):
        """The groups, and under them the topics of the chosen group."""
        self.group = self.choice(self.pick_group, self.groups, (6, 0))
        self.topics = self.choice(self.pick_topic, (), (6, 6), height=24)

    def three_columns(self, pady=0):
        """The place of the small boxes, see make_boxes()."""
        self.grid = ttk.Frame(self.frame)
        self.grid.pack(fill="x", pady=pady)
        self.grid.columnconfigure((0, 1, 2), weight=1, uniform="q")

    def set_text(self, box, text):
        large = isinstance(box, tk.Text)
        box.delete("1.0" if large else 0, "end")
        box.insert("1.0" if large else 0, text)
        if not large:                               # smaller letters, to see x, y and z
            size = len(text)
            box.config(font=self.app.font(13 if size < 11 else 10 if size < 16 else 8,
                                          "Consolas"))

    def make_boxes(self, fields, wide=(), choices={}):
        """
        One input box for each (symbol, name, example). Those in wide take a whole row,
        and a symbol in choices gets a list to choose from.
        """
        for child in self.grid.winfo_children():
            child.destroy()
        self.entries.clear()
        place = 0                                   # three places in each row
        for s, name, *example in fields:
            size = 3 if s in wide else 1
            cell = ttk.Frame(self.grid)
            cell.grid(row=place // 3, column=place % 3, columnspan=size, sticky="ew",
                      padx=3, pady=3)
            place += size
            self.label(name, cell, font=self.app.font(9))
            if s in choices:
                box = ttk.Combobox(cell, values=choices[s], state="readonly")
                box.set(example[0])
            else:
                if size == 1 and not s.startswith("range"):
                    ttk.Label(cell, text=f"{s} =").pack(side="left")
                box = ttk.Entry(cell, width=7, font=self.app.mono)
                box.insert(0, example[0] if example else "")
            box.pack(side="left", fill="x", expand=True)
            self.entries[s] = box

    # ----- what a topic page does. Other pages have their own -----
    def build(self):
        self.two_lists()
        self.three_columns()

    def first_time(self):
        """The page opens for the first time: show its first topic."""
        if self.group:
            self.group.set(next(iter(self.groups)))
            self.pick_group()
        elif self.topics:
            self.topics.set(next(iter(self.groups[""])))
            self.pick_topic()

    def show(self, group, topic):
        """Opens one topic, chosen in the menu Problems."""
        if self.group:
            self.app.hold = True                    # do not solve the first topic of the group
            self.group.set(group)
            self.pick_group()
            self.app.hold = False
        self.topics.set(topic)
        self.pick_topic()

    def pick_group(self, _event=None):
        """Fills the list of topics, then shows the first one."""
        topics = list(self.groups[self.group.get()])
        self.topics.config(values=topics)
        self.topics.set(topics[0])
        self.pick_topic()

    def pick_topic(self, _event=None):
        """Builds the boxes of the topic."""
        raise NotImplementedError

    def fill_formulas(self, texts):
        """Fills the list of the formulas of a topic, then shows the first one."""
        self.formulas.config(state="readonly" if texts else "disabled", values=texts)
        self.formulas.set(texts[0] if texts else "")
        self.pick_formula()

    def pick_example(self, _event=None):
        """Writes an example in the large box, which is the first one of the page."""
        box, *others = self.inputs()
        self.set_text(box, self.all_examples[self.examples.get()])
        for other in others:
            self.set_text(other, "")
        self.app.run()

    # ----- what the window asks a page -----
    def values(self):
        return {s: box.get() for s, box in self.entries.items()}

    def task(self):
        """What the page has to solve: (function, value, value...)"""
        return type(self).solve, self.topics.get(), self.values()

    def inputs(self):
        """The boxes that the user can write in."""
        return [q for q in self.entries.values() if not isinstance(q, ttk.Combobox)]

    def cleared(self):
        """The button Clear has emptied the boxes, the result and the plot."""

    def problem(self):
        """What stands in the boxes, for the PDF file."""
        lines = [q.get() for q in (self.topics, self.formulas) if q and q.get()]
        for box in self.entries.values():
            if box.get().strip():                   # its name, and its letter if it has one
                name, *letter = [q["text"] for q in box.master.winfo_children()
                                 if q.winfo_class() == "TLabel"]
                lines.append(f"{name}:  " + " ".join([*letter, box.get()]))
        return lines


class Equations(Page):
    name, all_examples = "Equations", EXAMPLES

    def build(self):
        self.label("Equations (one equation or condition per line)")
        self.box = self.text_box(pady=(4, 8), height=5, width=42)
        self.mouse_boxes = {"equations": self.box}
        self.label("Examples")
        self.examples = self.choice(self.pick_example, EXAMPLES, (4, 8))
        self.known = self.small_boxes("Known values (leave the unknown empty)",
                                      [f"{s} =" for s in VARS])
        self.limits = self.small_boxes("Plot range from / to (empty = automatic)", ["", ""])

    def small_boxes(self, title, names):
        """A title, and under it a row with one box for each name."""
        self.label(title)
        row, out = ttk.Frame(self.frame), []
        row.pack(fill="x", pady=(4, 8))
        for name in names:
            if name:
                ttk.Label(row, text=name).pack(side="left")
            out.append(ttk.Entry(row, width=8, font=self.app.mono))
            out[-1].pack(side="left", padx=(2 if name else 0, 10))
        return out

    def inputs(self):
        return [self.box, *self.known, *self.limits]

    def problem(self):
        return get_text(self.box).strip().split("\n") + [
            f"{s} = {e.get()}" for s, e in zip(VARS, self.known) if e.get().strip()]

    def task(self):
        user_range, texts = None, [normalize(b.get()).strip() for b in self.limits]
        if any(texts):
            try:
                user_range = tuple(float(s) for s in texts)
                if user_range[0] >= user_range[1]:
                    raise ValueError
            except ValueError:
                raise UserError("The plot range needs two numbers, the first smaller "
                                "than the second.") from None
        return (solve_text, self.box.get("1.0", "end"),
                {s: e.get() for s, e in zip(VARS, self.known)}, user_range)


class Geometry(Page):
    name, groups, solve = "Geometry", {"": SHAPES}, solve_geometry

    def build(self):
        self.label("Geometric Formulas: choose a shape")
        self.topics = self.choice(self.pick_topic, SHAPES, (4, 8), height=len(SHAPES))
        self.label("Enter what you know, leave the rest empty")
        self.three_columns((4, 0))

    def pick_topic(self, _event=None):
        self.make_boxes([(s, name) for s, name, _ in SHAPES[self.topics.get()]["items"]])
        self.app.run()


class Trigonometry(Page):
    name, groups = "Trigonometry", {"": TRIG_TOPICS}

    def build(self):
        self.label("Choose a topic")
        self.topics = self.choice(self.pick_topic, TRIG_TOPICS, height=len(TRIG_TOPICS))
        self.label("Formula")
        self.formulas = self.choice(self.pick_formula, height=10)
        row = ttk.Frame(self.frame)
        row.pack(fill="x")
        ttk.Label(row, text="Angles in:").pack(side="left")
        self.unit = self.app.settings.options["angles"]
        for text in ("Degrees", "Radians"):
            ttk.Radiobutton(row, text=text, value=text, variable=self.unit).pack(
                side="left", padx=8)
        self.three_columns((4, 0))

    def pick_topic(self, _event=None):
        self.fill_formulas([trig_text(q) for q in IDENTITIES.get(self.topics.get(), [])])

    def pick_formula(self, _event=None):
        """Shows the boxes that the formula needs and keeps the typed values."""
        typed = self.values() if self.topics.get() in IDENTITIES else {}
        self.make_boxes([(s, name, typed.get(s, "")) for s, name in trig_fields(
            *self.task()[1:3])])
        if typed and len({bool(text) for text in self.values().values()}) > 1:
            self.app.write(["Fill in all the boxes, then press Solve and Plot."])
        else:
            self.app.run()

    def task(self):
        group = IDENTITIES.get(self.topics.get())
        return (solve_trig, self.topics.get(), group[self.formulas.current()] if group else "",
                self.values(), self.unit.get() == "Degrees")

    def problem(self):
        return super().problem() + ["Angles in " + self.unit.get().lower()] * bool(self.entries)


class Calculus(Page):
    name, groups = "Calculus", {"": CALCULATORS, "Formulas": CALCULUS}

    def build(self):
        self.label("Choose a calculator or a list of formulas")
        self.topics = self.choice(self.pick_topic, [*CALCULATORS, *CALCULUS], height=26)
        self.label("Formula")
        self.formulas = self.choice(self.pick_formula, height=16)
        self.three_columns()

    def pick_topic(self, _event=None):
        self.fill_formulas([formula_text(q) for q, *_ in CALCULUS.get(self.topics.get(), [])])

    def pick_formula(self, _event=None):
        """Builds the boxes, filled with an example that the user can change."""
        self.make_boxes(calc_fields(*self.task()[1:3])[1], WIDE)
        self.app.run()

    def task(self):
        return solve_calc, self.topics.get(), max(self.formulas.current(), 0), self.values()


class Physics(Page):
    name, groups, solve = "Physics", PHYSICS_GROUPS, solve_physical

    def pick_topic(self, _event=None):
        self.make_boxes(physical_boxes(self.topics.get()), ("f", "system"),
                        {"system": list(SYSTEMS)})
        if "system" in self.entries:
            self.entries["system"].bind("<<ComboboxSelected>>", self.pick_system)
        self.app.run()

    def pick_system(self, _event=None):
        """Other coordinates: new names and example ranges for the three boxes."""
        names, _, _, ranges = SYSTEMS[self.entries["system"].get()]
        for k in range(3):
            box = self.entries[f"range{k}"]
            box.master.winfo_children()[0].config(text=f"{names[k]} from, to")
            box.delete(0, "end")
            box.insert(0, ranges[k])
        self.app.run()


class Matrices(Page):
    """Types or operations, the matrices A and B as text, and the numbers k and m."""
    name, groups = "Matrices", MATRIX_GROUPS

    def build(self):
        self.two_lists()
        self.label("One row per line, spaces between elements", font=self.app.font(9))
        row = ttk.Frame(self.frame)
        row.pack(fill="x")
        row.columnconfigure((0, 1), weight=1, uniform="m")
        self.cells, self.boxes = {}, {}
        self.mouse_boxes = self.boxes
        self.shown = {"A": "", "B": ""}             # the last example in each box
        for k, name in enumerate("AB"):
            self.cells[name] = ttk.Frame(row)
            self.cells[name].grid(row=0, column=k, sticky="ew", padx=(0, 4 - 4 * k))
            self.label(f"Matrix {name}", self.cells[name], font=self.app.font(9))
            self.boxes[name] = self.text_box(self.cells[name], height=6, width=12, wrap="none")
        self.three_columns()

    def first_time(self):
        self.set_matrix("A", "2 1\n1 2")
        super().first_time()

    def set_matrix(self, name, text):
        self.shown[name] = text
        self.set_text(self.boxes[name], text)

    def pick_topic(self, _event=None):
        """
        Shows the boxes that the choice needs. A type brings its example. An operation
        keeps the matrices that the user typed and only replaces an old example.
        """
        name = self.topics.get()
        needs = ALL_OPERATIONS[name][0] if name in ALL_OPERATIONS else "A"
        self.cells["A"].grid_configure(columnspan=1 if "B" in needs else 2)
        if "B" in needs:
            self.cells["B"].grid()
        else:
            self.cells["B"].grid_remove()
        typed = self.values()
        self.make_boxes([(s, f"Number {s}", typed.get(s) or {"k": "2", "m": "3"}[s])
                         for s in "km" if s in needs])
        if name in ALL_TYPES:
            self.set_matrix("A", ALL_TYPES[name][2])
        elif name in ALL_OPERATIONS:
            for s, text in zip("AB", operation_example(name)):
                if get_text(self.boxes[s]).strip() in ("", self.shown[s].strip()):
                    self.set_matrix(s, text)
        self.app.run()

    def task(self):
        texts = {s: box.get("1.0", "end") for s, box in self.boxes.items()}
        if self.topics.get() in ALL_OPERATIONS:
            return solve_operation, self.topics.get(), {**texts, **self.values()}
        return solve_matrix, self.topics.get(), texts["A"]

    def inputs(self):
        return [*self.boxes.values(), *self.entries.values()]

    def problem(self):
        first, *numbers = super().problem()
        lines = [first]
        for s, box in self.boxes.items():
            if self.cells[s].winfo_manager():       # B is hidden if it is not needed
                lines += [f"{s} =", *("    " + q for q in get_text(box).strip().split("\n"))]
        return lines + numbers


class Tools(Page):
    """The three pages whose topics are in the tables of topics.py."""
    solve = solve_tool

    def pick_topic(self, _event=None):
        self.make_boxes(ALL_TOOLS[self.topics.get()][0], TOOLS_WIDE)
        self.app.run()


class Statistics(Tools):
    name, groups = "Statistics", TOOLS["Statistics and Probability"]


class Numerical(Tools):
    name, groups = "Numerical", TOOLS["Numerical Analysis"]


class Vectors(Tools):
    name, groups = "Vectors", TOOLS["Vectors"]


class FiftyFormulas(Page):
    """The formula in large letters, and a box for each of its values. One stays empty."""
    name, groups, solve = "50 Formulas", FORMULAS, solve_formula

    def build(self):
        self.two_lists()
        self.formula = ttk.Label(self.frame, font=self.app.font(15), anchor="center")
        self.formula.pack(fill="x", pady=(0, 4))
        self.label("Leave the value that you want to find empty", font=self.app.font(9))
        self.three_columns()

    def pick_topic(self, _event=None):
        self.formula.config(text=ALL_FORMULAS[self.topics.get()][0].replace(", ", "\n"))
        self.make_boxes(formula_boxes(self.topics.get()))
        self.app.run()


class FormulaSheets(Page):
    """Sheets to look up a formula: a list of them, a search in all of them, their formulas."""
    name, groups, colored = "Formula Sheets", {"": SHEETS}, False

    def build(self):
        self.label("Choose a sheet")
        self.topics = self.choice(self.pick_topic, SHEETS, height=len(SHEETS))
        self.label("Search in all the sheets, such as  volume  or  tan 2x")
        self.words = tk.StringVar()
        self.words.trace_add("write", self.find)
        self.box = ttk.Entry(self.frame, textvariable=self.words, font=self.app.mono)
        self.box.pack(fill="x", pady=(4, 6))
        for key, step in (("<Down>", 1), ("<Up>", -1), ("<Return>", 0)):
            self.box.bind(key, lambda _event, step=step: self.move(step))
        row = ttk.Frame(self.frame)
        row.pack(fill="x")
        bar = ttk.Scrollbar(row)
        bar.pack(side="right", fill="y")
        self.list = tk.Listbox(row, height=9, font=self.app.font(11), activestyle="none",
                               exportselection=False, yscrollcommand=bar.set)
        self.list.pack(side="left", fill="both", expand=True)
        bar.config(command=self.list.yview)
        self.list.bind("<<ListboxSelect>>", self.pick_law)
        for key in ("<Double-Button-1>", "<Return>"):
            self.list.bind(key, self.use)
        self.button = ttk.Button(self.frame, text="Open in the calculator  (double click)",
                                 command=self.use)
        self.button.pack(fill="x", pady=(6, 0))
        self.laws = []                              # of each line: (sheet, card, law)

    # ----- the list of the formulas -----
    def fill_list(self, items):
        """items: [(text, sheet, card, law)]"""
        self.laws = [q[1:] for q in items]
        self.list.delete(0, "end")
        for k, (text, _, card, law) in enumerate(items):
            self.list.insert("end", text)
            if card is None or law is None:         # a title
                self.list.itemconfig(k, foreground="#1f5fa8")
        self.list.selection_set(0)
        if not items:
            self.list.insert("end", "Nothing found")
        self.show_button()

    def list_sheet(self):
        sheet = self.topics.get()
        self.fill_list([(text, sheet, card, law) for text, card, law in sheet_items(sheet)])

    def find(self, *_):
        """Lists what fits the typed words, in all the sheets."""
        if self.words.get().strip():
            self.fill_list(find_laws(self.words.get()))
        elif self.topics.get():
            self.list_sheet()

    def chosen(self):
        """The chosen line: (sheet, card, law). Without one it is the whole sheet."""
        line = self.list.curselection()
        return self.laws[line[0]] if line and self.laws else (self.topics.get(), None, None)

    def move(self, step):
        """The arrow keys in the search box choose a line of the list."""
        if self.laws:
            now = self.list.curselection()
            line = min(max((now[0] if now else 0) + step, 0), len(self.laws) - 1)
            self.list.selection_clear(0, "end")
            self.list.selection_set(line)
            self.list.see(line)
            self.pick_law()
        return "break"

    # ----- what the user chooses -----
    def pick_topic(self, _event=None):
        """Shows a whole sheet, and lists its formulas."""
        self.words.set("")                          # find() lists them
        self.app.run()

    cleared = pick_topic

    def pick_law(self, _event=None):
        self.topics.set(self.chosen()[0])
        self.show_button()
        self.app.run()

    def show_button(self):
        """The button is only for a formula that another page can solve."""
        self.button.config(state="normal" if self.opens() else "disabled")

    def opens(self):
        """What solves the chosen formula, or None. The text in sheet_cards.py explains it."""
        sheet, card, law = self.chosen()
        if card is None:
            return None
        card = SHEETS[sheet][card]
        return card.laws[law][2] if law is not None else card.opens or next(
            (q[2] for q in card.laws if q[2]), None)

    def use(self, _event=None):
        """Opens the page that calculates with the chosen formula."""
        app, opens = self.app, self.opens()
        if isinstance(opens, str):
            app.any_page.set_text(app.any_page.box, opens)
            app.go(app.any_page)
        elif opens:
            name, topic, *formula = opens
            page = app.named(name)
            if formula:                             # so that go() lists its formulas anew
                page.topics.set("")
                app.hold = True                     # and solves only the wanted one
            app.go(page, next(q for q, topics in page.groups.items() if topic in topics), topic)
            if formula:
                app.hold = False
                page.formulas.current(IDENTITIES[topic].index(formula[0]))
                page.pick_formula()
        return "break"

    # ----- what the window asks -----
    def inputs(self):
        return [self.box]

    def problem(self):
        sheet, card, _ = self.chosen()
        return [sheet] if card is None else [sheet, SHEETS[sheet][card].title]

    def task(self):
        return show_sheet, *self.chosen()


class AnyProblem(Page):
    """One box for everything, and buttons for the signs of a book."""
    name, all_examples = "Any Problem", ANY_EXAMPLES

    def build(self):
        self.label("Write the problem as in the book")
        keys = ttk.Frame(self.frame)
        keys.pack(fill="x", pady=(6, 2))
        keys.columnconfigure(tuple(range(7)), weight=1, uniform="k")
        for k, (name, text) in enumerate(ANY_KEYS):
            tk.Button(keys, text=name, font=self.app.font(11), padx=0, pady=1, takefocus=False,
                      command=lambda text=text: self.type_sign(text)
                      ).grid(row=k // 7, column=k % 7, sticky="ew", padx=1, pady=1)
        self.box = self.text_box(pady=(2, 6), height=5, width=42, wrap="word")
        self.box.bind("<Tab>", self.next_blank)
        self.mouse_boxes = {"equations": self.box}
        self.label("Examples")
        self.examples = self.choice(self.pick_example, ANY_EXAMPLES, (4, 0),
                                    height=len(ANY_EXAMPLES))

    def inputs(self):
        return [self.box]

    def problem(self):
        return get_text(self.box).strip().split("\n")

    def task(self):
        return solve_any, self.box.get("1.0", "end")

    def type_sign(self, text):
        """Writes a sign in the box, and goes to its first empty place."""
        box = self.box
        if box.tag_ranges("sel"):                   # a marked part goes into the sign
            old = box.get("sel.first", "sel.last")
            box.delete("sel.first", "sel.last")
            if text.count(BLANK) == 1 and old != BLANK:
                text = text.replace(BLANK, old)
        place = box.index("insert")
        box.insert(place, text)
        box.focus_set()
        if BLANK in text:
            box.mark_set("insert", place)
            self.next_blank()

    def next_blank(self, _event=None):
        """The Tab key marks the next empty place, so that typing fills it."""
        found = self.box.search(BLANK, "insert")    # goes on from the start at the end
        if found:
            self.box.tag_remove("sel", "1.0", "end")
            self.box.tag_add("sel", found, f"{found}+1c")
            self.box.mark_set("insert", f"{found}+1c")
            self.box.see("insert")
        return "break"

    def ask_values(self, text, needed):
        """Writes a line for each missing value above the question, to be filled in."""
        if self.box.get("1.0", "end") != text:      # the user has changed it since then
            return
        lines = text.split("\n")
        empty = [q for q in lines if re.search(rf"=\s*{BLANK}\s*$", q)]
        new = [q for q in needed                    # not twice for the same function
               if not any(q[q.index("(") - 1:q.index("(") + 1] in old for old in empty)]
        place = next((k for k, q in enumerate(lines, 1) if q.strip() and "=" not in q), 1)
        self.box.insert(f"{place}.0", "".join(q + "\n" for q in new))
        self.box.focus_set()
        self.box.mark_set("insert", "1.0")
        self.next_blank()


# The order of the pages. The last one stands first in the menus
PAGES = [Equations, Geometry, Trigonometry, Calculus, Physics, Matrices, Statistics, Numerical,
         Vectors, FiftyFormulas, FormulaSheets, AnyProblem]
