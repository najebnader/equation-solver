"""
Only for the seller. It makes the program that you sell, and the keys for the buyers.

    python seller.py build     makes the program:  dist/EquationSolver.exe  (run it on Windows)
    python seller.py key       makes a key for a buyer

The private key and the list of your sales are in the folder EquationSolverSeller in your home
folder. Keep a copy of it in a safe place, and never give it to anyone: whoever has it can make
keys, and without it you cannot make a key for a program that you have already sold.
"""
import base64
import csv
import json
import os
import re
import subprocess
import sys
import time
from importlib import metadata
from importlib.util import find_spec

HERE = os.path.dirname(os.path.abspath(__file__))
SAFE = os.path.join(os.path.expanduser("~"), "EquationSolverSeller")
PRIVATE, SALES = os.path.join(SAFE, "private_key.pem"), os.path.join(SAFE, "sales.csv")
SHOWN = "sympy", "numpy", "scipy", "matplotlib"
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE] + [HERE]


def private_key(make=False):
    """Reads the private key. With make, the first time makes a new one."""
    from cryptography.hazmat.primitives import serialization as s
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    if not os.path.exists(PRIVATE):
        if not make:
            sys.exit("There is no private key yet. First run:  python seller.py build")
        os.makedirs(SAFE, exist_ok=True)
        with open(PRIVATE, "xb") as file:           # x: never writes over an old key
            file.write(Ed25519PrivateKey.generate().private_bytes(
                s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption()))
        print(f"\nYour new private key is here. Keep a copy of it:\n{PRIVATE}\n")
    with open(PRIVATE, "rb") as file:
        return s.load_pem_private_key(file.read(), None)


def setup():
    """Asks how to buy and how long the trial is, and writes both for the program."""
    from eqsolver.licensing import SELLER
    old = {}
    if os.path.exists(SELLER):
        with open(SELLER, encoding="utf-8") as file:
            old = json.load(file)
    public = base64.b64encode(private_key(make=True).public_key().public_bytes_raw()).decode()
    if old and old["public_key"] != public:
        print("Attention: the private key is another one than before. The program that you build "
              "now needs new keys, and the keys of old buyers do not work in it.\n")
    contact = days = ""
    while not (contact or old.get("contact")):
        contact = input("How can a buyer reach you (e-mail, phone or web page)?  ").strip()
    while not re.fullmatch(r"[1-9]\d{0,3}", days):
        days = str(old.get("days") or input("How many days is the trial? (Enter = 14)  ").strip()
                   or 14)
    with open(SELLER, "w", encoding="utf-8") as file:
        json.dump({"public_key": public, "contact": contact or old["contact"], "days": int(days)},
                  file, ensure_ascii=False, indent=2)
    print(f"The trial has {days} days. To change this or how to buy, edit:\n{SELLER}\n")


def write_terms():
    """The agreement, and the licenses of the libraries, which must come with the program."""
    from eqsolver.licensing import TERMS
    with open(os.path.join(HERE, "EULA.txt"), encoding="utf-8") as file:
        parts = [file.read()]
    for name in ("sympy", "mpmath", "numpy", "scipy", "matplotlib", "pillow", "cryptography",
                 "contourpy", "cycler", "fonttools", "kiwisolver", "packaging", "pyparsing",
                 "python-dateutil", "six", "cffi", "pycparser"):
        try:
            data = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        texts = [q.locate().read_text(encoding="utf-8", errors="replace")
                 for q in data.files or () if re.search(r"dist-info/.*(licen[sc]e|copying|notice)",
                                                        str(q), re.I) and q.locate().is_file()]
        parts += [f"{'=' * 80}\n{name} {data.version}\n{'=' * 80}", *(
            texts or [str(data.metadata.get("License") or data.metadata.get("Home-page"))])]
    parts.append(f"{'=' * 80}\nPython {sys.version.split()[0]}: https://docs.python.org/3/license"
                 ".html\nTcl/Tk: https://www.tcl-lang.org/software/tcltk/license.html")
    with open(TERMS, "w", encoding="utf-8") as file:
        file.write("\n\n".join(parts))


def build():
    if not all(find_spec(q) for q in (*SHOWN, "cryptography", "PyInstaller")):
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt",
                        "pyinstaller", "cryptography"], cwd=HERE, check=True)
    setup()
    write_terms()
    data = [q for name in ("seller.json", "terms.txt") for q in (
        "--add-data", f"{os.path.join(HERE, 'eqsolver', name)}{os.pathsep}eqsolver")]
    data += [q for name in SHOWN for q in ("--copy-metadata", name)]     # for Help > Version
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile",
                    "--windowed", "--name", "EquationSolver", *data, "--specpath", "build",
                    "--hidden-import", "PIL._tkinter_finder",       # for the plot in the window
                    "equation_solver.py"], cwd=HERE, check=True)
    name = "EquationSolver" + ".exe" * (sys.platform == "win32")
    print(f"\nThe program is ready. This one file is all that you give away:\n"
          f"{os.path.join(HERE, 'dist', name)}")


def make_key():
    from eqsolver.licensing import signed_text
    private, code = private_key(), ""
    while not re.fullmatch(r"[A-Z2-7]{4}(-[A-Z2-7]{4}){2}", code):
        code = input("Code of the buyer's computer (such as K7QD-M2XA-7PLE):  ").strip().upper()
    name = ""
    while not name or len(name) > 60:
        name = " ".join(input("Name of the buyer:  ").split())
    key = base64.urlsafe_b64encode(private.sign(signed_text(code, name)) + name.encode())
    new = not os.path.exists(SALES)
    with open(SALES, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as file:
        rows = csv.writer(file)
        if new:
            rows.writerow(["Date", "Name", "Computer", "Key"])
        rows.writerow([time.strftime("%Y-%m-%d"), name, code, key.decode()])
    print(f"\nSend this key to {name}. It works only on that computer:\n\n{key.decode()}\n\n"
          f"It is also in the list of your sales:\n{SALES}")


if __name__ == "__main__":
    work = {"build": build, "key": make_key}.get(" ".join(sys.argv[1:]))
    sys.exit(work() if work else __doc__)
