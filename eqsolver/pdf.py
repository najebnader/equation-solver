"""Saves a solution as a PDF file: the problem, the steps and the plot."""
import io
import os
import subprocess
import sys
import textwrap
import time

PAPERS = {"A4": (595, 842), "Letter": (612, 792)}


def plot_picture(fig):
    """The plot as it is on the screen, but without the signs for the mouse."""
    signs = [m for m in getattr(fig, "marks", []) if not hasattr(m, "on_paper")]
    for m in signs:
        m.set_visible(False)
    data = io.BytesIO()
    try:
        fig.savefig(data, format="png", dpi=1700 / fig.get_figwidth(), facecolor="white")
    finally:
        for m in signs:
            m.set_visible(True)
    data.seek(0)
    return data


def write_pdf(path, page, problem, lines, picture=None, paper="A4", date=True):
    """
    Writes the problem, the solution and the plot on sheets of paper.
    page: the name of the page of the program;  picture: from plot_picture(), or None
    paper: a name from PAPERS;  date: with the date of today
    """
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    (width, height), margin, step = PAPERS[paper], 50, 14       # in points, 72 for each inch
    sheets, y = [], 0

    def put(text, x=margin, fonts=("DejaVu Sans",), **look):     # matplotlib brings its fonts
        sheets[-1].text(x / width, y / height, text, parse_math=False, family=list(fonts), **look)

    def need(room):
        """Starts a new sheet if this one has less room than that."""
        nonlocal y
        if not sheets or y - room < margin:
            sheets.append(Figure(figsize=(width / 72, height / 72)))
            y = height - margin

    def heading(text, room):
        nonlocal y
        need(room + 2.6 * step)
        y -= 2.2 * step
        put(text, fontsize=14, color="#1f5fa8", fontweight="bold")
        y -= 0.4 * step

    need(0)
    put(f"Equation Solver  -  {page}", fontsize=9, color="#555")
    if date:
        put(time.strftime("%Y-%m-%d"), x=width - margin, fontsize=9, color="#555", ha="right")
    for title, part in (("Problem", problem), ("Solution", lines)):
        heading(title, 2 * step)
        for line in "\n".join(part).strip("\n").split("\n"):
            for row in textwrap.wrap(line, 82, subsequent_indent="    ") or [""]:
                need(step)
                y -= step
                put(row, fontsize=10, fonts=("DejaVu Sans Mono", "DejaVu Sans"))
    if picture:
        pixels = imread(picture)[..., :3]
        wide = width - 2 * margin
        tall = min(wide * pixels.shape[0] / pixels.shape[1], height - 2 * margin - 3 * step)
        left = y - margin - 3 * step                    # a little smaller may still fit
        tall = left if 0.6 * tall < left < tall else tall
        heading("Plot", tall)
        wide = min(wide, tall * pixels.shape[1] / pixels.shape[0])
        ax = sheets[-1].add_axes([(width - wide) / 2 / width, (y - tall) / height,
                                  wide / width, tall / height])
        ax.imshow(pixels, interpolation="none", aspect="auto")
        ax.axis("off")
    data = io.BytesIO()                                 # so no half file is left behind
    with rc_context({"pdf.fonttype": 42}), PdfPages(
            data, metadata={"Title": f"Solution - {page}", "Creator": "Equation Solver"}) as pdf:
        for k, sheet in enumerate(sheets, 1):
            if len(sheets) > 1:
                sheet.text(0.5, 26 / height, f"{k} / {len(sheets)}", fontsize=9, color="#555",
                           ha="center", family="DejaVu Sans")
            pdf.savefig(sheet)
    with open(path, "wb") as file:
        file.write(data.getvalue())


def open_file(path):
    """Opens a file with the program that the computer uses for it."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
