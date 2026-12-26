"""The window License: the code of this computer, how to buy, and the box for the key."""
import tkinter as tk
import webbrowser
from tkinter import ttk

from .. import licensing
from ..reading import UserError


def show_license(app):
    window, contact = tk.Toplevel(app.root), licensing.seller()["contact"]
    window.title("License")
    window.transient(app.root)
    window.resizable(False, False)
    window.geometry(f"+{app.root.winfo_rootx() + 80}+{app.root.winfo_rooty() + 80}")
    body = ttk.Frame(window, padding=16)
    body.pack(fill="both", expand=True)

    def copy():
        app.root.clipboard_clear()
        app.root.clipboard_append(licensing.computer_code())

    def paste():
        try:
            text = app.root.clipboard_get()
        except tk.TclError:                         # there is no text to paste
            return
        key.delete("1.0", "end")
        key.insert("1.0", text.strip())

    def activate():
        try:
            licensing.activate(key.get("1.0", "end"))
        except UserError as err:
            state.config(text=str(err), foreground="#c8372d")
            return
        state.config(text=f"Thank you.  {licensing.status_text()}", foreground="#1c7a43")
        app.show_status()
        app.run()
    state = ttk.Label(body, text=licensing.status_text(), font=app.font(13, weight="bold"),
                      wraplength=460)
    state.pack(anchor="w")
    ttk.Label(body, text="1.  Send this code to the seller:").pack(anchor="w", pady=(14, 2))
    row = ttk.Frame(body)
    row.pack(fill="x")
    code = ttk.Entry(row, font=app.mono, width=18)
    code.insert(0, licensing.computer_code())
    code.config(state="readonly")
    code.pack(side="left")
    ttk.Button(row, text="Copy", command=copy).pack(side="left", padx=6)
    line = ttk.Label(body, text=contact, foreground="#1f5fa8", wraplength=460)
    line.pack(anchor="w", pady=(6, 0))
    if contact.startswith("http"):
        line.config(cursor="hand2")
        line.bind("<Button-1>", lambda _event: webbrowser.open(contact))
    ttk.Label(body, text="2.  Write the key that you get here:").pack(anchor="w", pady=(14, 2))
    key = tk.Text(body, font=app.font(10, "Consolas"), width=58, height=4)
    key.pack()
    row = ttk.Frame(body)
    row.pack(fill="x", pady=(10, 0))
    ttk.Button(row, text="Paste", command=paste).pack(side="left")
    ttk.Button(row, text="Activate", command=activate).pack(side="left", padx=6)
    ttk.Button(row, text="Close", command=window.destroy).pack(side="right")
    window.bind("<Escape>", lambda _event: window.destroy())
    return window
