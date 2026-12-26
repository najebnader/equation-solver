# -*- coding: utf-8 -*-
"""
Equation Solver: solves math problems, shows the steps and draws the result.

Install (once):   pip install -r requirements.txt
Run:              python equation_solver.py
Find mistakes:    python check.py

This file only starts the program. DEVELOPERS.md says which file has what.
"""
import os
import sys

# The folder of this file goes to the end of the list. Then a file of yours next to it, such as
# numbers.py or queue.py, cannot hide the Python library of the same name
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE] + [HERE]

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()                # needed when building an exe
    from eqsolver.gui.window import main
    main()
