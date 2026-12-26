"""The topics of three pages together: Statistics, Numerical and Vectors."""
from .stats import STATISTICS
from .numerical import NUMERICAL
from .vectors import VECTORS

TOOLS = {"Statistics and Probability": STATISTICS, "Numerical Analysis": NUMERICAL,
         "Vectors": VECTORS}
ALL_TOOLS = {name: data for page in TOOLS.values() for group in page.values()
             for name, data in group.items()}
TOOLS_WIDE = ("data", "data2", "f", "g", "h")


def solve_tool(name, texts):
    fields, function = ALL_TOOLS[name]
    lines, plot = function({s: texts.get(s, "") for s, _, _ in fields})
    return [name, "", *lines], plot
