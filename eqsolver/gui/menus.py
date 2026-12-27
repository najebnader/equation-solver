"""The menus at the top of the window, and what they do: edit, save as PDF, about."""
import sys
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, ttk
from tkinter.font import families

from .. import licensing
from ..pdf import open_file, plot_picture, write_pdf
from .license_window import show_license
from .pages import get_text
from .settings import CHOICES, SETTINGS_ORDER, SWITCHES

VERSION, VERSION_DATE = "28", "December 2026"
PROJECT = "https://github.com/najebnader/equation-solver"
EDIT_KEYS = {"z": "<<Undo>>", "x": "<<Cut>>", "c": "<<Copy>>", "v": "<<Paste>>",
             "a": "<<SelectAll>>"}


class Menus:
    def __init__(self, app):
        self.app, self.root = app, app.root

    # ----- building -----
    def build(self):
        app, settings = self.app, self.app.settings
        bar = tk.Menu(self.root, tearoff=False)

        def add(name, items, **more):
            """items: (text, keys, function), or None for a line between two groups"""
            menu = tk.Menu(bar, tearoff=False, **more)
            for item in items:
                if item is None:
                    menu.add_separator()
                else:
                    menu.add_command(label=item[0], accelerator=item[1], command=item[2])
            bar.add_cascade(label=name, menu=menu, underline=0)
            return menu
        file = add("File", [
            ("New problem", "Ctrl+N", app.clear_page), ("Save as PDF...", "Ctrl+S", self.save_as),
            None, ("Exit", "", self.leave)],
            postcommand=lambda: file.entryconfig(1, state=str(app.save["state"])))
        edit = [(text, f"Ctrl+{key.upper()}", lambda key=key: self.edit(EDIT_KEYS[key]))
                for text, key in (("Undo", "z"), ("Cut", "x"), ("Copy", "c"), ("Paste", "v"),
                                  ("Select all", "a"))]
        add("Edit", [edit[0], None, *edit[1:], None,
                     ("Copy the solution", "", lambda: (
                         self.root.clipboard_clear(), self.root.clipboard_append(
                             get_text(app.output).strip()))),
                     None, ("Find a formula...", "Ctrl+F", app.open_sheets)])
        bar.add_cascade(label="Problems", menu=self.page_list(bar), underline=0)
        more = add("Settings", [("Colors...", "", settings.color_window), None])
        for name in SETTINGS_ORDER:
            if name is None:
                more.add_separator()
            elif name in SWITCHES:
                more.add_checkbutton(label=SWITCHES[name][0], variable=settings.options[name],
                                     command=lambda name=name: settings.change(name))
            else:
                title, _, values = CHOICES[name]
                menu = tk.Menu(more, tearoff=False)
                for value in values:
                    if name != "font" or value in families(self.root) or value == "Consolas":
                        menu.add_radiobutton(label=value, variable=settings.options[name],
                                             value=value,
                                             command=lambda name=name: settings.change(name))
                more.add_cascade(label=title, menu=menu)
        more.add_separator()
        more.add_command(label="Normal settings", command=settings.normal)
        add("Help", [("About", "", self.show_about), ("Version", "", self.show_version), None] + (
            [("License...", "", lambda: show_license(app))] if licensing.needed() else
            [("Project page on GitHub", "", lambda: webbrowser.open(PROJECT))]) + (
            [("Agreement and libraries", "", lambda: open_file(licensing.TERMS))]
            if getattr(sys, "frozen", False) else []))
        self.root.config(menu=bar)

    def page_list(self, parent):
        """The menu with all the pages. The arrow next to a page opens its topics."""
        def add(menu, label, page, group="", topic=""):
            menu.add_radiobutton(label=label, variable=self.app.place,
                                 value=f"{page.name}|{topic}",
                                 command=lambda: self.app.go(page, group, topic))
        menu = tk.Menu(parent, tearoff=False)
        for page in (self.app.pages[-1], *self.app.pages[:-1]):
            if not page.groups:
                add(menu, page.name, page)
                continue
            inner = tk.Menu(menu, tearoff=False)
            menu.add_cascade(label=page.name, menu=inner)
            for group, topics in page.groups.items():
                part = inner
                if group:
                    part = tk.Menu(inner, tearoff=False)
                    if "" in page.groups:
                        inner.add_separator()
                    inner.add_cascade(label=group, menu=part)
                for k, topic in enumerate(topics):
                    label = topic.replace("Formulas: ", "")
                    add(part, label[0].upper() + label[1:], page, group, topic)
                    if k and k % 24 == 0:           # a long list goes on in a new column
                        part.entryconfig("end", columnbreak=True)
        return menu

    # ----- the menu Edit -----
    def edit(self, sign):
        """Cut, copy and the like, in the box where the cursor is."""
        output = self.app.output
        try:
            box = self.root.focus_get()
        except KeyError:                            # an open list
            return
        if not isinstance(box, (tk.Text, ttk.Entry)):
            box = next(iter(self.app.page.inputs()), output)
        marked = box.tag_ranges("sel") if isinstance(box, tk.Text) else box.selection_present()
        if sign == "<<Copy>>" and not marked:       # then a marked part of the solution
            box = output
        box.event_generate(sign)

    def shortcut(self, event):
        """Ctrl+S, Ctrl+N and Ctrl+F. Also Ctrl+C and the like while the keyboard writes Arabic."""
        key = event.keysym.lower()
        if sys.platform == "win32" and event.state & 0x20000:
            return                                  # AltGr writes signs on some keyboards
        if not (len(key) == 1 and key.isascii()) and sys.platform == "win32" \
                and chr(event.keycode) in "ACFNSVXZ":
            key = chr(event.keycode).lower()        # the place of the key, not its letter
            if key in EDIT_KEYS:
                self.edit(EDIT_KEYS[key])
        if key == "s":
            self.app.save.invoke()
        elif key == "n":
            self.app.clear_page()
        elif key == "f":
            self.app.open_sheets()

    # ----- the menus File and Help -----
    def leave(self):
        self.app.settings.remember_window()
        self.root.destroy()

    def save_as(self):
        """Asks for a name, and writes the solution that is on the screen."""
        now, option, fig = dict(self.app.shown), self.app.settings.get, self.app.area.fig
        picture = plot_picture(fig) if fig.axes and option("pdf_plot") else None
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save the solution as PDF", initialfile="solution.pdf",
            defaultextension=".pdf", filetypes=[("PDF file", "*.pdf")])
        if not path:
            return
        try:
            write_pdf(path, now["page"], now["problem"], now["lines"], picture,
                      option("paper"), option("pdf_date"))
        except OSError as err:
            messagebox.showerror("Save as PDF", f"Could not save this file:\n{path}\n\n"
                                 f"{err.strerror}\n\nIf it is open in another program, close it "
                                 "there, or choose another name.", parent=self.root)
            return
        wish = option("saved")
        if wish == "Never open it":
            messagebox.showinfo("Save as PDF", f"The solution is saved in:\n{path}",
                                parent=self.root)
        elif wish == "Always open it" or messagebox.askyesno(
                "Save as PDF", f"The solution is saved in:\n{path}\n\n"
                "Do you want to open it now?", parent=self.root):
            try:
                open_file(path)
            except OSError as err:
                messagebox.showerror("Save as PDF", f"Could not open it: {err.strerror}\n"
                                     f"The file is here:\n{path}", parent=self.root)

    def show_about(self):
        messagebox.showinfo("About", f"Equation Solver\nVersion {VERSION}\n\nSolves math problems, "
                            "shows the steps and draws the result.\n\nMade by najebnader\n"
                            + (licensing.status_text() if licensing.needed() else
                               f"All rights reserved\n{PROJECT}"), parent=self.root)

    def show_version(self):
        from importlib.metadata import version
        parts = [f"{q}  {version(q)}" for q in ("sympy", "numpy", "scipy", "matplotlib")]
        messagebox.showinfo("Version", f"Equation Solver\nVersion {VERSION}  ({VERSION_DATE})\n\n"
                            f"Python  {sys.version.split()[0]}\n"
                            f"Tk  {self.root.tk.call('info', 'patchlevel')}\n" + "\n".join(parts),
                            parent=self.root)
