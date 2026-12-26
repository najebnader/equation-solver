"""
Finds the place of a mistake in the program: the file, the line and the function.
The whole report goes to the file LOG, so that nobody has to search line by line.
"""
import os
import sys
import time
import traceback

FOLDER = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(os.path.expanduser("~"), "equation_solver_errors.txt")


def place_of(err):
    """The last step in our own files:  calculus.py, line 512, in do_taylor"""
    steps = [s for s in traceback.extract_tb(err.__traceback__)
             if os.path.abspath(s.filename).startswith(FOLDER)]
    if not steps:
        return "outside the files of this program"
    name = os.path.relpath(steps[-1].filename, FOLDER).replace(os.sep, "/")
    return f"{name}, line {steps[-1].lineno}, in {steps[-1].name}"


def report(err, doing=""):
    """Writes the error in the file LOG. Returns lines for the user, with the place."""
    text = "".join(traceback.format_exception(type(err), err, err.__traceback__))
    lines = [f"{type(err).__name__}: {err}", "", f"Place:  {place_of(err)}"]
    if sys.stderr:                                  # there is none without a console
        print(text, file=sys.stderr)
    try:
        new = os.path.exists(LOG) and os.path.getsize(LOG) > 1_000_000      # begins again
        with open(LOG, "w" if new else "a", encoding="utf-8") as file:
            file.write(f"{'=' * 70}\n{time.strftime('%Y-%m-%d %H:%M:%S')}   {place_of(err)}\n"
                       f"{doing}\n{text}\n")
    except OSError:
        return lines
    return lines + [f"The whole report:  {LOG}"]
