"""
The license of the sold program: a trial for some days, and then a key that the buyer gets
from the seller. One key works on one computer.

A key is a signature. Only the private key of the seller can make one (see seller.py). The
program has the public key, which can only check it. A program that is started from its
source files, as a programmer does it, never asks for a license.
"""
import base64
import hashlib
import json
import os
import re
import sys
import time
import uuid
from functools import lru_cache

from .reading import UserError

FOLDER = os.path.dirname(os.path.abspath(__file__))
SELLER = os.path.join(FOLDER, "seller.json")        # written by seller.py
TERMS = os.path.join(FOLDER, "terms.txt")           # the agreement, and the libraries used
STATE = os.path.join(os.path.expanduser("~"), ".equation_solver_license")
REGISTRY = r"Software\EquationSolver"               # a second place for the same, on Windows


def needed():
    """Is this the sold program, and not the source files?"""
    return bool(getattr(sys, "frozen", False)) and os.path.exists(SELLER)


@lru_cache
def seller():
    """{"public_key": text, "contact": how to buy, "days": length of the trial}"""
    with open(SELLER, encoding="utf-8") as file:
        return json.load(file)


@lru_cache
def computer_code():
    """A short code that is different on each computer, such as  K7QD-M2XA-7PLE"""
    name = ""
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                                0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                name = winreg.QueryValueEx(key, "MachineGuid")[0]
        else:
            with open("/etc/machine-id", encoding="ascii") as file:
                name = file.read().strip()
    except OSError:
        pass
    code = hashlib.sha256(f"equation solver {name or uuid.getnode()}".encode()).digest()
    return "-".join(re.findall("....", base64.b32encode(code).decode()[:12]))


# ----- the key ----------------------------------------------------------------
def signed_text(code, name):
    return f"equation solver|{code}|{name}".encode()


def buyer_of(key):
    """The name in a key, or a UserError if the key is not for this computer."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    key = re.sub(r"\s", "", key)
    try:
        data = base64.b64decode(key + "=" * (-len(key) % 4), altchars=b"-_", validate=True)
        name = data[64:].decode()
        Ed25519PublicKey.from_public_bytes(base64.b64decode(seller()["public_key"])).verify(
            data[:64], signed_text(computer_code(), name))
    except (ValueError, InvalidSignature):
        raise UserError("This key is not correct for this computer.\nCopy the whole key, and "
                        "check that the seller got the code above.") from None
    return name


def activate(key):
    """Checks a key and keeps it. Returns the name of the buyer."""
    name = buyer_of(key)
    write_state({**(read_state() or {}), "key": key})
    return name


# ----- the trial --------------------------------------------------------------
def seal(text):
    """A sign that the text was not changed by hand."""
    return hashlib.sha256(f"{computer_code()} {text} trial".encode()).hexdigest()[:20]


def read_state():
    """
    {"first": day, "last": day, "key": text} from the two places. {} is a new computer, and
    None means that there is something, but somebody has changed it.
    """
    texts, good = [], []
    try:
        with open(STATE, encoding="utf-8") as file:
            texts.append(file.read())
    except (OSError, ValueError):
        pass
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REGISTRY) as key:
                texts.append(winreg.QueryValueEx(key, "state")[0])
        except OSError:
            pass
    for text in texts:
        body, _, mark = text.rpartition("|")
        if mark == seal(body):
            good.append(json.loads(body))
    if not good:
        return None if texts else {}
    days = [q for q in good if "first" in q]
    state = {"key": next((q["key"] for q in good if q.get("key")), "")}
    if days:
        state.update(first=min(q["first"] for q in days), last=max(q["last"] for q in days))
    return state


def write_state(state):
    body = json.dumps(state)
    text = f"{body}|{seal(body)}"
    try:
        with open(STATE, "w", encoding="utf-8") as file:
            file.write(text)
    except OSError:
        pass
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, REGISTRY) as key:
                winreg.SetValueEx(key, "state", 0, winreg.REG_SZ, text)
        except OSError:
            pass


def status():
    """("full", name of the buyer), ("trial", days that are left) or ("over", 0)"""
    if not needed():
        return "full", ""
    state = read_state()
    if state and state.get("key"):
        try:
            return "full", buyer_of(state["key"])
        except UserError:
            pass
    if state is None:
        return "over", 0
    today = int(time.time() // 86400)
    first = state.get("first", today)
    last = max(today, state.get("last", today))     # turning the clock back does not help
    if state.get("last") != last or "first" not in state:
        write_state({**state, "first": first, "last": last})
    left = seller()["days"] - (last - first)
    return ("trial", left) if left > 0 else ("over", 0)


def status_text():
    kind, more = status()
    return {"full": f"Licensed to {more}", "over": "The trial is over",
            "trial": f"Trial: {more} day{'s' * (more != 1)} left"}[kind]
