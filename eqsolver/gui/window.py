"""
The window: the page on the left, the result under it, and the plot on the right.
Solving runs in a thread, so that the window never stops. The way of a problem is
run() -> start() -> work() in the thread -> poll() -> write() and draw().
"""
import queue
import threading
import tkinter as tk
from tkinter import ttk
from tkinter.font import Font, nametofont

from .. import licensing
from ..equations import EXAMPLES
from ..errors import report
from ..reading import MissingValues, UserError
from .license_window import show_license
from .menus import Menus
from .pages import PAGES, get_text
from .plot_area import PlotArea
from .settings import TEXT_SIZES, Settings


class Window:
    def __init__(self):
        self.root = root = tk.Tk()
        root.title("Equation Solver")
        root.geometry("1180x720")
        root.minsize(900, 600)
        root.report_callback_exception = self.show_error
        self.settings = Settings(self)
        self.fonts = {}
        self.text_boxes = []                        # the large boxes, for their color
        for name in ("TkTextFont", "TkDefaultFont"):        # the lists use these two
            kind = nametofont(name, root)
            self.fonts[kind.cget("size"), name] = kind
        self.mono = self.font(13, "Consolas")
        ttk.Style().configure(".", font=self.font(11))
        ttk.Style().configure("Page.TMenubutton", font=self.font(12, weight="bold"))

        self.answer = None          # the queue for the answer that we wait for
        self.solved = self.plot = None                      # the last problem, and its plot
        self.shown = {}                                     # what the PDF file will say
        self.waiting = False        # the user chose something else in the meantime
        self.hold = False           # do not solve now, see Page.show()
        self.skip = False           # go() has already opened this page

        side = ttk.Frame(root, padding=12)
        side.pack(side="left", fill="y")
        right = ttk.Frame(root)
        right.pack(side="right", fill="both", expand=True)
        self.menus = Menus(self)
        self.build_pages(side)
        self.build_result(side)
        self.area = PlotArea(self, right)
        self.menus.build()

        root.bind_all("<Control-KeyPress>", self.menus.shortcut)
        root.bind_all("<Control-Return>", self.run)
        root.bind_class("TEntry", "<Return>", self.enter_key)
        root.protocol("WM_DELETE_WINDOW", self.menus.leave)
        self.tabs.bind("<<NotebookTabChanged>>", self.open_tab)
        self.pages[0].box.insert("1.0", EXAMPLES["Quadratic"])
        self.pages[0].opened = self.any_page.opened = True  # these two have an example
        self.any_page.box.insert("1.0", next(iter(self.any_page.all_examples.values())))
        self.any_page.box.focus_set()
        self.settings.apply()
        self.settings.place_window()
        self.open_tab()
        if licensing.status()[0] == "over":
            root.after(300, show_license, self)

    # ----- the parts of the window -----
    def font(self, size, family="Segoe UI", weight="normal"):
        """One font object for each kind of text, so that Settings can change its size."""
        key = size, family, weight
        if key not in self.fonts:
            self.fonts[key] = Font(self.root, family=family, weight=weight, size=round(
                size * TEXT_SIZES[self.settings.get("size")]))
        return self.fonts[key]

    def build_pages(self, side):
        """The button with the name of the open page shows the list of all of them."""
        ttk.Style().layout("Pages.TNotebook.Tab", [])       # hides the normal tabs
        self.page_name = tk.StringVar()
        self.place = tk.StringVar()                 # the page and the topic: Calculus|Limit
        row = ttk.Frame(side)
        row.pack(fill="x", pady=(0, 6))
        ttk.Button(row, text="Colors", width=7, command=self.settings.color_window).pack(
            side="right", fill="y", padx=(4, 0))
        ttk.Button(row, text="Formulas", width=9, command=self.open_sheets).pack(
            side="right", fill="y", padx=(4, 0))
        chooser = ttk.Menubutton(row, textvariable=self.page_name, style="Page.TMenubutton")
        chooser.pack(side="left", fill="x", expand=True)
        self.tabs = ttk.Notebook(side, style="Pages.TNotebook")
        self.tabs.pack(fill="x")
        self.pages = [kind(self) for kind in PAGES]
        self.any_page = self.pages[-1]
        start = self.settings.get("start")
        first = self.settings.saved["page"] if start == "The last open page" else start
        self.tabs.select(next((k for k, page in enumerate(self.pages) if page.name == first),
                              len(self.pages) - 1))
        chooser.config(menu=self.menus.page_list(chooser))

    def build_result(self, side):
        """The buttons, and under them the text of the solution."""
        row = ttk.Frame(side)
        row.pack(fill="x", pady=4)
        self.save = ttk.Button(row, text="Save as PDF", state="disabled",
                               command=self.menus.save_as)
        self.save.pack(side="right", ipady=5, padx=(4, 0))
        ttk.Button(row, text="Clear", width=6, command=self.clear_page).pack(
            side="right", ipady=5, padx=(4, 0))
        self.button = ttk.Button(row, text="Solve and Plot  (Ctrl+Enter)", command=self.run)
        self.button.pack(side="left", fill="x", expand=True, ipady=5)
        frame = ttk.Frame(side)
        frame.pack(fill="both", expand=True, pady=(8, 0))
        bar = ttk.Scrollbar(frame)
        bar.pack(side="right", fill="y")
        self.output = tk.Text(frame, width=42, font=self.font(12, "Consolas"), wrap="word",
                              state="disabled", yscrollcommand=bar.set)
        self.output.pack(side="left", fill="both", expand=True)
        bar.config(command=self.output.yview)

    # ----- the pages -----
    @property
    def page(self):
        """The open page."""
        return self.pages[self.tabs.index("current")]

    def named(self, name):
        return next(page for page in self.pages if page.name == name)

    def open_sheets(self):
        """The button Formulas: from any page to the search, and what was open there stays."""
        page = self.named("Formula Sheets")
        self.tabs.select(page.frame)
        page.box.focus_set()
        page.box.selection_range(0, "end")

    def go(self, page, group="", topic=""):
        """Opens a page, and one of its topics: what the menu Problems does."""
        if not topic or page.opened and topic == page.topics.get():
            self.tabs.select(page.frame)            # what the user typed there stays
            return
        page.opened = True
        if self.page is not page:
            self.skip = True
            self.tabs.select(page.frame)
        page.show(group, topic)

    def open_tab(self, _event=None):
        """The first time a tab opens, show its first item."""
        page = self.page
        self.page_name.set(page.name)
        self.show_status()
        if self.skip:
            self.skip = False
        elif page.opened:                           # show its own result again
            self.run()
        else:
            page.opened = True
            page.first_time()

    def show_status(self):
        """The title of the window: the page, and what is left of the trial."""
        trial = "" if licensing.status()[0] == "full" else f"   ({licensing.status_text()})"
        self.root.title(f"Equation Solver - {self.page.name}{trial}")

    def fit_page(self):
        """The page is only as high as it needs, so the result gets the rest."""
        self.root.update_idletasks()
        self.tabs.config(height=self.page.frame.winfo_reqheight())

    def clear_page(self):
        """Empties the boxes of the open page, the result and the plot."""
        boxes = self.page.inputs()
        for box in boxes:
            if isinstance(box, tk.Text):            # one Ctrl+Z brings the text back
                box.edit_separator()
            self.page.set_text(box, "")
        for page in self.pages:
            if page.examples:
                page.examples.set("")
        self.answer = self.solved = self.plot = None        # if it is still solving: see poll()
        self.waiting, self.area.next_view = False, None
        self.area.moving.clear()
        self.button.config(state="normal")
        self.save.config(state="disabled")
        self.write([])
        self.area.draw(None)
        if boxes:
            boxes[0].focus_set()
        self.page.cleared()

    def enter_key(self, event):
        if self.settings.get("enter") and event.widget in self.page.inputs():
            self.run()

    # ----- solving -----
    @property
    def busy(self):
        return str(self.button["state"]) == "disabled"

    def write(self, lines, kind=""):
        """kind: "good" for a result, "bad" if there is none. Settings has the colors."""
        self.output.config(state="normal")
        self.output.delete("1.0", "end")
        for line in "\n".join(lines).split("\n") if lines else ():
            self.output.insert("end", line + "\n", "bad" if "✗" in line else kind)
        self.output.config(state="disabled")

    def show_error(self, _kind, err, _trace):
        """tkinter calls this for a mistake in our own code, after a click or a key."""
        self.write(["✗ A mistake in the program.", *report(err, "In the window")], "bad")

    def run(self, _event=None, quiet=False):
        """Solves what the open page says. With quiet the old result stays until then."""
        if self.hold:
            return "break"
        if licensing.status()[0] == "over":
            self.write(["✗ The trial is over.", "", "To go on, buy a license key: open the menu "
                        "Help and choose License."])
            return "break"
        page = self.page
        self.place.set(f"{page.name}|{page.topics.get() if page.topics else ''}")
        self.root.after_idle(self.fit_page)
        if self.busy:
            self.waiting = True
            return "break"
        try:
            self.start(page.task(), quiet)
        except UserError as err:
            self.area.next_view = self.solved = self.plot = None
            self.save.config(state="disabled")
            self.write([str(err)], "bad")
        return "break"

    def start(self, args, quiet=False, again=False):
        self.button.config(state="disabled")
        self.save.config(state="disabled")
        self.solved = args
        if not again:
            self.shown.update(page=self.page.name, problem=self.page.problem())
        if not quiet:
            self.write(["Solving..."])
        self.answer = queue.Queue()
        threading.Thread(target=self.work, args=(args, self.answer), daemon=True).start()
        self.root.after(100, self.poll, self.answer)

    def solve_again(self):
        """The same problem again, not what the user has typed since then."""
        if self.busy:
            self.waiting = True
        elif self.solved:
            if self.plot:
                self.area.next_view = self.area.view()
            self.start(self.solved, quiet=True, again=True)

    @staticmethod
    def work(args, answer):
        """Runs in the thread. The answer: (lines, plot, solved or not, missing values)"""
        solver, *rest = args
        try:
            answer.put((*solver(*rest), True, None))
        except UserError as err:
            missing = (rest[0], err.lines) if isinstance(err, MissingValues) else None
            answer.put((str(err).split("\n"), None, False, missing))
        except Exception as err:
            answer.put((["Could not solve this.", *report(err, f"{solver.__name__}{(*rest,)}")],
                        None, False, None))

    def poll(self, answer):
        """Looks every 0.1 seconds if the answer is there, and shows it."""
        if answer is not self.answer:
            return                      # cleared in the meantime: nobody wants this answer
        try:
            lines, plot, solved, missing = answer.get_nowait()
        except queue.Empty:
            self.root.after(100, self.poll, answer)
            return
        # with empty boxes the text only says what to type, so nothing is wrong yet
        typed = any(get_text(q).strip() for q in self.page.inputs() if q.winfo_ismapped())
        self.write(lines, "" if not self.page.colored else "good" if solved
                   else "bad" if typed else "")
        self.plot, area = plot, self.area
        area.moving.clear()
        area.page, view, area.next_view = self.page, area.next_view, None
        try:
            area.draw(plot, view)
        except Exception as err:
            area.fig.clear()
            area.fig.handles = {}
            self.plot = None
            self.write([*lines, "", "✗ Could not draw the plot.",
                        *report(err, f"Plot of {self.shown}")], "good")
            area.canvas.draw()
        self.button.config(state="normal")
        self.shown["lines"] = lines
        self.save.config(state="normal" if solved else "disabled")
        if missing and not self.waiting:
            self.any_page.ask_values(*missing)
        if self.waiting:
            self.waiting = False
            self.run()


def main():
    Window().root.mainloop()
