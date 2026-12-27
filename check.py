"""
Finds mistakes without reading the code line by line. It solves and draws every topic of the
program with its own example, and compares the text with check_expected.gz.

    python check.py                 everything (all the processors work at the same time)
    python check.py calculus stats  only these files of the folder eqsolver
    python check.py --save          the present results are right: keep them as the expected ones

  ✗  the topic crashed: the file, the line and the function are next to it
  ≠  the topic works, but its result is not the same as before
  -  the topic has a saved result, but it is not in the program any more
  +  the topic is new, so it has no saved result to compare with
"""
import gzip
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = os.path.join(HERE, "check_expected.gz")
FILES = ["equations", "geometry", "trigonometry", "calculus", "calculus_formulas", "physics",
         "integrals", "matrix_types", "matrix_operations", "stats", "numerical", "vectors",
         "fifty_formulas", "formula_sheets", "any_problem"]


def topics(file):
    """The topics of a file with their examples:  (name, function, value, value...)"""
    from eqsolver import (
        any_problem, calculus, equations, fifty_formulas, formula_sheets, geometry, integrals,
        matrix_operations, matrix_types, topics, trigonometry)
    example = lambda fields: {s: value for s, _, value in fields}
    if file == "equations":
        return [(k, equations.solve_text, v) for k, v in equations.EXAMPLES.items()]
    if file == "geometry":
        return [(k, geometry.solve_geometry, k, {s: str(v) for s, v in shape["size"].items()})
                for k, shape in geometry.SHAPES.items()]
    if file == "trigonometry":
        values = {"x": "0.5", "y": "0.25", "n": "3", "a": "3", "b": "4", "c": "5"}
        return [(f"{k} {f}", trigonometry.solve_trig, k, f, {
            s: values.get(s, "" if k == trigonometry.SOLVE_TRIANGLE else "35")
            for s, *_ in trigonometry.trig_fields(k, f)})
            for k in trigonometry.TRIG_TOPICS for f in trigonometry.IDENTITIES.get(k, [""])]
    if file in ("calculus", "calculus_formulas"):
        groups = {k: [""] for k in calculus.CALCULATORS} if file == "calculus" else \
            calculus.CALCULUS
        return [(f"{k} {n + 1}", calculus.solve_calc, k, n, example(calculus.calc_fields(k, n)[1]))
                for k, formulas in groups.items() for n in range(len(formulas))]
    if file in ("physics", "integrals"):
        return [(k, integrals.solve_physical, k, example(integrals.physical_boxes(k)))
                for group, names in integrals.PHYSICS_GROUPS.items() for k in names
                if (group == integrals.EVERYDAY) == (file == "physics")]
    if file == "matrix_types":
        return [(k, matrix_types.solve_matrix, k, data[2])
                for k, data in matrix_types.ALL_TYPES.items()]
    if file == "matrix_operations":
        return [(k, matrix_operations.solve_operation, k, {
            **dict(zip("AB", matrix_operations.operation_example(k))), "k": "2", "m": "3"})
            for k in matrix_operations.ALL_OPERATIONS]
    if file == "fifty_formulas":                    # each formula also backwards: another box empty
        found, solve = [], fifty_formulas.solve_formula
        for k in fifty_formulas.ALL_FORMULAS:
            boxes = example(fifty_formulas.formula_boxes(k))
            first, last = next(s for s in boxes if boxes[s]), next(s for s in boxes if not boxes[s])
            back = {**boxes, first: "", last: "0.5" if k.startswith("49") else "7"}
            found += [(k, solve, k, boxes), (f"{k}, backwards", solve, k, back)]
        return found
    if file == "formula_sheets":                    # each sheet, each card, and their examples
        found, solve = [], {}
        for sheet, cards in formula_sheets.SHEETS.items():
            found += [(sheet, formula_sheets.show_sheet, sheet)]
            for k, card in enumerate(cards):
                found.append((f"{sheet}: {card.title}", formula_sheets.show_sheet, sheet, k,
                              0 if card.laws else None))
                solve.update({f"Example: {q}": (any_problem.solve_any, q) for q in (
                    card.opens, *(law[2] for law in card.laws)) if isinstance(q, str)})
        return found + [(k, *q) for k, q in solve.items()]
    if file == "any_problem":
        return [(k, any_problem.solve_any, v) for k, v in any_problem.ANY_EXAMPLES.items()]
    page = {"stats": "Statistics and Probability", "numerical": "Numerical Analysis",
            "vectors": "Vectors"}[file]
    return [(k, topics.solve_tool, k, example(data[0]))
            for group in topics.TOOLS[page].values() for k, data in group.items()]


def same(old, new):
    """The same words, and numbers that differ less than 0.01 %."""
    number = r"\d+\.\d+(?:e[+-]?\d+)?"
    a, b = re.findall(number, old), re.findall(number, new)
    return re.sub(number, "#", old) == re.sub(number, "#", new) and all(
        abs(float(p) - float(q)) <= 1e-4 * abs(float(p)) + 1e-9 for p, q in zip(a, b))


def check(file):
    """Checks one file. Returns ({topic: text}, lines about the mistakes)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from eqsolver.errors import place_of
    from eqsolver.reading import UserError
    results, bad = {}, []
    for name, function, *values in topics(file):
        try:
            try:
                lines, plot = function(*values)
            except UserError as err:
                lines, plot = [str(err)], None
            results[name] = "\n".join(lines)
            if plot:
                fig = Figure(figsize=(7, 6), layout="constrained")
                plot(fig)
                FigureCanvasAgg(fig).draw()
        except Exception as err:
            bad.append(f"✗ {name}\n     {type(err).__name__}: {err}\n     Place:  {place_of(err)}")
    return results, bad


def run(file):
    """Checks one file in a Python of its own, so that several work at the same time."""
    start = time.time()
    done = subprocess.run([sys.executable, __file__, "--one", file], capture_output=True,
                          encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if done.returncode:
        return file, {}, [f"✗ The file cannot start:\n{done.stderr.strip()}"], 0
    return file, *json.loads(done.stdout), time.time() - start


def main(files, save):
    expected = {}
    if os.path.exists(EXPECTED):
        with gzip.open(EXPECTED, "rt", encoding="utf-8") as file:
            expected = json.load(file)
    mistakes = 0
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for name, results, bad, seconds in pool.map(run, files):
            old = expected.get(name, {})
            if save:
                expected[name] = results
            else:
                if not bad:                         # a topic that crashed has no result either
                    bad += [f"- {topic}\n     It is gone. If you removed it, use --save"
                            for topic in old if topic not in results]
                bad += [f"+ {topic}\n     It is new. If its result is right, use --save"
                        for topic in results if topic not in old]
                for topic, text in results.items():
                    if topic in old and not same(old[topic], text):
                        a, b = next((p, q) for p, q in zip([*old[topic].split("\n"), ""],
                                                           [*text.split("\n"), ""]) if p != q)
                        bad.append(f"≠ {topic}\n     before:  {a}\n     now:     {b}")
            mistakes += len(bad)
            print(f"{name + '.py':22}{len(results):4} topics {seconds:6.1f} s   "
                  + (f"{len(bad)} to look at" if bad else "ok"), *bad, sep="\n  ", flush=True)
    if save:
        with gzip.open(EXPECTED, "wt", encoding="utf-8") as file:
            json.dump(expected, file, ensure_ascii=False)
    print(f"\n{mistakes} mistakes" if mistakes else "\nEverything works.")
    return 1 if mistakes else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE] + [HERE]
    if sys.argv[1:2] == ["--one"]:
        print(json.dumps(check(sys.argv[2])))
    else:
        chosen = [a.removesuffix(".py") for a in sys.argv[1:] if a != "--save"]
        wrong = [a for a in chosen if a not in FILES]
        sys.exit(f"I do not know: {', '.join(wrong)}\nThe files are: {', '.join(FILES)}"
                 if wrong else main(chosen or FILES, "--save" in sys.argv))
