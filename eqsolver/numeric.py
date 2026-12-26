"""Fast numerical work: numpy functions from formulas, derivatives, roots, points in a region."""
import numpy as np
import sympy as sp

from .reading import RX, RY


def numeric(expr, *variables):
    """Turns an expression into a fast numpy function (NaN outside its domain)."""
    f = sp.lambdify(variables, expr, ["scipy", "numpy"])

    def g(*args):
        args = [np.asarray(a, dtype=complex) for a in args]
        with np.errstate(all="ignore"):
            out = np.asarray(f(*args), dtype=complex)
            out = np.broadcast_to(out, np.broadcast(*args).shape)
            ok = np.abs(out.imag) <= 1e-9 * np.maximum(1, np.abs(out))
            return np.where(ok & np.isfinite(out), out.real, np.nan)
    return g


def scan_real(f, low, high):
    """Finds the real roots between low and high: sign changes and touching points."""
    from scipy.optimize import brentq, minimize_scalar
    grid = np.linspace(low, high, 6001)
    vals = f(grid)
    one = lambda a: float(f(a))
    zero = vals == 0
    # neighbouring exact zeros are an interval or underflow, not single roots
    alone = zero & ~np.roll(zero, 1) & ~np.roll(zero, -1)
    found = list(grid[alone])
    for k in range(len(grid) - 1):
        a, b = vals[k], vals[k + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            try:
                r = brentq(one, grid[k], grid[k + 1], xtol=1e-14)
            except Exception:
                continue
            # At an asymptote the sign also changes, but the function is not near zero
            if abs(one(r)) <= 1e-6 * max(1, min(abs(a), abs(b))):
                found.append(r)
    size = np.abs(vals)
    for k in range(1, len(grid) - 1):
        if size[k] < size[k - 1] and size[k] <= size[k + 1] and size[k] < 1e-2:
            m = minimize_scalar(lambda a: abs(one(a)), method="bounded",
                                bounds=(grid[k - 1], grid[k + 1]),
                                options={"xatol": 1e-12})
            if m.fun < 1e-10:
                found.append(m.x)
    out = []
    for r in sorted(found):
        if not out or abs(r - out[-1]) > 1e-5:
            out.append(float(r))
    return out


# ----- numerical helpers -----------------------------------------------------
def derive(e, v=RX):
    """The derivative, where it exists (at a corner, as in |x|, it does not)."""
    return sp.diff(e, v).replace(sp.DiracDelta, lambda *_: sp.Integer(0))


def real_f(e, *variables):
    """A fast numpy function of x (or of x and y)."""
    for f, change in ((sp.sec, lambda u: 1 / sp.cos(u)), (sp.csc, lambda u: 1 / sp.sin(u)),
                      (sp.cot, lambda u: sp.cos(u) / sp.sin(u)),
                      (sp.sech, lambda u: 1 / sp.cosh(u)),
                      (sp.csch, lambda u: 1 / sp.sinh(u)),
                      (sp.coth, lambda u: sp.cosh(u) / sp.sinh(u)),
                      (sp.asec, lambda u: sp.acos(1 / u)),
                      (sp.acsc, lambda u: sp.asin(1 / u)),
                      (sp.acot, lambda u: sp.pi / 2 - sp.atan(u))):
        e = e.replace(f, change)
    return numeric(e, *(variables or (RX,)))


# Time integrals (1 to 7) have the same form as the topics of Section 10.
# In the others the region has parameters:
#   path   : r(t) = (x(t), y(t), z(t))              one parameter,    dr = r'(t) dt
#   surface: r(u, v) = (x(u, v), y(u, v), z(u, v))  two parameters,   dS = (ru × rv) du dv
#   volume : x, y, z  or  r, θ, z  or  r, θ, φ      three parameters, dV = (Jacobian) ...
# Each of these topics has:
#   kind     : "path", "surface" or "volume"
#   curve    : the example path or surface, and the example ranges
#   field    : (letter, name with unit, three examples) of a vector field, or nothing
#   scalar   : (letter, name with unit, example) of a scalar function, or nothing
#   more_in  : other number boxes (symbol, name with unit, example)
#   integrals: gives [(name, symbol, formula, what is integrated, unit)] from g, where
#              g.F, g.f = field and function on the region,  g.dr, g.ds, g.dS, g.dA, g.dV
#   more     : results computed from the integrals, as in Section 10
RZ = sp.Symbol("z", real=True)                  # the third parameter, after RX and RY
PARAMS = (RX, RY, RZ)


def fill(values):
    """Always three parameters, so that every function has the same inputs."""
    values = [np.asarray(v, float) for v in values]
    return values + [np.zeros_like(values[0])] * (3 - len(values))


def gauss_grid(limits, panels, nodes=8):
    """Points and weights that cover the region, also when a range is curved."""
    u, w = np.polynomial.legendre.leggauss(nodes)
    cells = np.arange(panels)[:, None]
    u, w = ((cells + (u + 1) / 2) / panels).ravel(), np.tile(w / 2 / panels, panels)
    dim = len(limits)
    values, weight = [], np.ones((len(u),) * dim)
    for k, (_, a, b) in enumerate(limits):
        shape = [1] * dim
        shape[k] = len(u)
        s, ws = u.reshape(shape), w.reshape(shape)
        before = fill(values) if values else [np.zeros([1] * dim)] * 3
        low = real_f(a, *PARAMS)(*before)
        if b == sp.oo:                                  # u = a + s/(1 - s)
            values.append(low + s / (1 - s))
            weight = weight * ws / (1 - s) ** 2
        else:
            wide = real_f(b, *PARAMS)(*before) - low
            values.append(low + wide * s)
            weight = weight * ws * wide
    return np.broadcast_arrays(*values), weight


def without_abs(e, limits):
    """Replaces |sin(u)| by sin(u) where sin(u) keeps one sign in the region."""
    points, _ = gauss_grid(limits, 3)
    for part in e.atoms(sp.Abs):
        ys = real_f(part.args[0], *PARAMS)(*fill(points))
        if (ys >= 0).all() or (ys <= 0).all():
            e = e.subs(part, part.args[0] if (ys >= 0).all() else -part.args[0])
    return e


def floats(v):
    return np.array([float(sp.N(e)) for e in v])
