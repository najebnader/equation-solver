"""The 30 integrals of physics. Only data: over time, paths, surfaces and volumes."""
import numpy as np
import sympy as sp

from .physics_topics import MU0, average

EPS0 = sp.Rational("8.8541878128e-12")
Vec = lambda *parts: sp.Matrix(3, 1, list(parts))


def size_of(*symbols):
    """The length of a vector whose components are results."""
    return lambda v: float(np.sqrt(sum(v[s] ** 2 for s in symbols)))


def three(name, symbol, formula, vector, unit):
    """The three components of a vector integral."""
    return [(f"{name}, {axis} component", f"{symbol}{axis}", formula, part, unit)
            for axis, part in zip("xyz", vector)]


TIME = {
    "1. Displacement  ∫ v dt": dict(
        idea="In a short time dt a body moves v·dt. Steps backward count as negative.",
        letter="t", axis=("Time t (s)", "Velocity v (m/s)"),
        boxes=[("f", "Velocity v(t) in m/s", "4 - 2t"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "5")],
        integrals=lambda q: [("Displacement", "Δx", "∫ v(t) dt", q["f"], "m")],
        more=lambda q, v: [
            ("Average velocity", "v_avg", "Δx/(b - a)", average(q, v["Δx"]), "m/s")]),
    "2. Distance  ∫ |v| dt": dict(
        idea="The distance counts every step as positive, also the steps backward.",
        letter="t", axis=("Time t (s)", "Speed |v| (m/s)"),
        boxes=[("f", "Velocity v(t) in m/s", "4 - 2t"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "5")],
        integrals=lambda q: [("Distance", "d", "∫ |v(t)| dt", sp.Abs(q["f"]), "m")],
        shown=lambda q: sp.Abs(q["f"]),
        more=lambda q, v: [
            ("Average speed", "s_avg", "d/(b - a)", average(q, v["d"]), "m/s")]),
    "3. Impulse  ∫ F dt": dict(
        idea="A force acting for a time dt changes the momentum by F·dt.",
        letter="t", axis=("Time t (s)", "Force F (N)"), positive="m",
        boxes=[("f", "Force F(t) in N", "600t(1 - t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "1"), ("m", "Mass (kg)", "20")],
        integrals=lambda q: [("Impulse", "J", "∫ F(t) dt", q["f"], "N·s")],
        more=lambda q, v: [
            ("Change of velocity", "Δv", "J/m", v["J"] / float(q["m"]), "m/s"),
            ("Average force", "F_avg", "J/(b - a)", average(q, v["J"]), "N")]),
    "4. Energy transfer  ∫ P dt": dict(
        idea="Power is energy per second, so P·dt is the energy that passes in dt.",
        letter="t", axis=("Time t (s)", "Power P (W)"), endless=True,
        boxes=[("f", "Power P(t) in W", "200 + 30t"), ("a", "From t (s)", "0"),
               ("b", "To t (s) or inf", "10")],
        integrals=lambda q: [("Energy", "E", "∫ P(t) dt", q["f"], "J")],
        more=lambda q, v: [("Average power", "P_avg", "E/(b - a)", average(q, v["E"]), "W")]),
    "5. Electric charge  ∫ I dt": dict(
        idea="Current is charge per second, so I·dt is the charge that passes in dt.",
        letter="t", axis=("Time t (s)", "Current I (A)"), endless=True,
        boxes=[("f", "Current I(t) in A", "2e^(-t/3)"), ("a", "From t (s)", "0"),
               ("b", "To t (s) or inf", "inf")],
        integrals=lambda q: [("Charge", "Q", "∫ I(t) dt", q["f"], "C")],
        more=lambda q, v: [
            ("Average current", "I_avg", "Q/(b - a)", average(q, v["Q"]), "A")]),
    "6. Change of velocity  ∫ a dt": dict(
        idea="Acceleration is the change of velocity per second.",
        letter="t", axis=("Time t (s)", "Acceleration a (m/s²)"), start=lambda q: q["v"],
        boxes=[("f", "Acceleration a(t) in m/s²", "3sqrt(t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "4"), ("v", "Start speed (m/s)", "2")],
        integrals=lambda q: [("Change of velocity", "Δv", "∫ a(t) dt", q["f"], "m/s")],
        more=lambda q, v: [("Final velocity", "v", "v₀ + Δv",
                            float(q["v"]) + v["Δv"], "m/s")]),
    "7. Angular impulse  ∫ τ dt": dict(
        idea="A torque acting for a time dt changes the angular momentum by τ·dt.",
        letter="t", axis=("Time t (s)", "Torque τ (N·m)"), positive="I",
        boxes=[("f", "Torque τ(t) in N·m", "6sin(pi*t/2)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "2"), ("I", "Inertia (kg·m²)", "0.5")],
        integrals=lambda q: [("Angular impulse", "ΔL", "∫ τ(t) dt", q["f"], "N·m·s")],
        more=lambda q, v: [("Change of spin", "Δω", "ΔL/I",
                            v["ΔL"] / float(q["I"]), "rad/s")]),
}
PATHS = {
    "8. Arc length  ∫ ds": dict(
        kind="path", idea="A short piece of the path has the length ds = |r'(t)| dt.",
        curve=("3cos(t)", "3sin(t)", "4t", "0", "2pi"),
        integrals=lambda g: [("Length", "L", "∫ ds", g.ds, "m")]),
    "9. Mass of a wire  ∫ λ ds": dict(
        kind="path", idea="A short piece ds of the wire has the mass λ·ds.",
        curve=("cos(t)", "sin(t)", "0", "0", "pi"),
        scalar=("λ", "Mass per meter λ(x, y, z) in kg/m", "2 + y"),
        integrals=lambda g: [("Mass", "M", "∫ λ ds", g.f * g.ds, "kg"),
                             ("Length", "L", "∫ ds", g.ds, "m")],
        more=lambda q, v: [("Average density", "λ_avg", "M/L", v["M"] / v["L"], "kg/m")]),
    "10. Work  ∫ F · dr": dict(
        kind="path", idea="Only the part of the force along the path does work.", curl=True,
        curve=("t", "t^2", "0", "0", "2"), field=("F", "Force", "N", "2x*y", "x^2", "0"),
        integrals=lambda g: [("Work", "W", "∫ F · dr", g.F.dot(g.dr), "J")]),
    "11. Electric potential  -∫ E · dr": dict(
        kind="path", idea="The voltage falls along the direction of the electric field.",
        curl=True, curve=("t", "0", "0", "1", "3"),
        field=("E", "Field", "V/m", "9x/r^3", "9y/r^3", "9z/r^3"),
        integrals=lambda g: [("Potential, end minus start", "ΔV", "-∫ E · dr",
                              -g.F.dot(g.dr), "V")]),
    "12. Circulation  ∮ v · dr": dict(
        kind="path", idea="Circulation shows how much a flow turns around a closed path.",
        curl=True, closed=True, curve=("2cos(t)", "2sin(t)", "0", "0", "2pi"),
        field=("v", "Velocity", "m/s", "-y", "x", "0"),
        integrals=lambda g: [("Circulation", "Γ", "∮ v · dr", g.F.dot(g.dr), "m²/s")]),
    "13. Ampere's law  ∮ B · dr = μ₀·I": dict(
        kind="path", idea="The magnetic field around a closed path gives the current inside.",
        closed=True, curve=("0.1cos(t)", "0.1sin(t)", "0", "0", "2pi"),
        field=("B", "Field", "T", "-2e-6*y/(x^2+y^2)", "2e-6*x/(x^2+y^2)", "0"),
        integrals=lambda g: [("Line integral", "∮B·dr", "∮ B · dr", g.F.dot(g.dr), "T·m")],
        more=lambda q, v: [("Current through the path", "I", "(∮ B · dr)/μ₀",
                            v["∮B·dr"] / float(MU0), "A")]),
    "14. Magnetic force on a wire  I ∫ dr × B": dict(
        kind="path", idea="Each short piece dr of a current feels the force I·dr × B.",
        curve=("0.2cos(t)", "0.2sin(t)", "0", "0", "pi"),
        field=("B", "Field", "T", "0", "0", "0.2"), more_in=[("I", "Current (A)", "5")],
        integrals=lambda g: three("Force", "F", "I ∫ dr × B",
                                  g["I"] * g.dr.cross(g.F), "N"),
        more=lambda q, v: [("Size of the force", "|F|", "√(Fx² + Fy² + Fz²)",
                            size_of("Fx", "Fy", "Fz")(v), "N")]),
    "15. Biot-Savart law  (μ₀I/4π) ∫ dr × R/R³": dict(
        kind="path", idea="Each piece of the wire adds to the field at the point P. "
        "R goes from the wire to P.",
        curve=("0.1cos(t)", "0.1sin(t)", "0", "0", "2pi"), point=True,
        more_in=[("I", "Current (A)", "10"), ("px", "Point P, x (m)", "0"),
                 ("py", "Point P, y (m)", "0"), ("pz", "Point P, z (m)", "0.1")],
        integrals=lambda g: three(
            "Magnetic field", "B", "(μ₀·I/4π) ∫ dr × R/R³", MU0 * g["I"] / (4 * sp.pi) *
            g.dr.cross(g.to_point) / sp.sqrt(g.to_point.dot(g.to_point)) ** 3, "T"),
        more=lambda q, v: [("Size of the field", "|B|", "√(Bx² + By² + Bz²)",
                            size_of("Bx", "By", "Bz")(v), "T")]),
}
SPHERE = lambda r: (f"{r}sin(u)cos(v)", f"{r}sin(u)sin(v)", f"{r}cos(u)")
DISK = ("u*cos(v)", "u*sin(v)", "0")
SURFACES = {
    "16. Surface area  ∬ dS": dict(
        kind="surface", idea="A small patch of the surface has the area |ru × rv| du dv.",
        curve=("u*cos(v)", "u*sin(v)", "u^2", "0, 2", "0, 2pi"),
        integrals=lambda g: [("Area", "A", "∬ dS", g.dA, "m²")]),
    "17. Mass of a shell  ∬ σ dS": dict(
        kind="surface", idea="A small patch dS of the shell has the mass σ·dS.",
        curve=(*SPHERE(1), "0, pi/2", "0, 2pi"),
        scalar=("σ", "Mass per area σ(x, y, z) in kg/m²", "2 + z"),
        integrals=lambda g: [("Mass", "M", "∬ σ dS", g.f * g.dA, "kg"),
                             ("Area", "A", "∬ dS", g.dA, "m²")],
        more=lambda q, v: [("Average density", "σ_avg", "M/A", v["M"] / v["A"], "kg/m²")]),
    "18. Electric flux  ∬ E · dS": dict(
        kind="surface", idea="Flux counts how much of the field passes through the surface.",
        curve=(*SPHERE(1), "0, pi/2", "0, 2pi"),
        field=("E", "Field", "V/m", "0", "0", "100"),
        integrals=lambda g: [("Electric flux", "Φ", "∬ E · dS", g.F.dot(g.dS), "V·m")]),
    "19. Gauss's law  ∯ E · dS = Q/ε₀": dict(
        kind="surface", idea="The flux out of a closed surface gives the charge inside.",
        curve=(*SPHERE("0.5"), "0, pi", "0, 2pi"),
        field=("E", "Field", "V/m", "9x/r^3", "9y/r^3", "9z/r^3"),
        integrals=lambda g: [("Flux", "Φ", "∯ E · dS", g.F.dot(g.dS), "V·m")],
        more=lambda q, v: [("Charge inside", "Q", "ε₀·Φ", float(EPS0) * v["Φ"], "C")]),
    "20. Magnetic flux  ∬ B · dS": dict(
        kind="surface", idea="A change of the magnetic flux through a loop makes a voltage.",
        curve=("u", "v", "0", "0, 0.2", "0, 0.3"),
        field=("B", "Field", "T", "0", "0", "0.5 + x"),
        integrals=lambda g: [("Magnetic flux", "Φ", "∬ B · dS", g.F.dot(g.dS), "Wb"),
                             ("Area", "A", "∬ dS", g.dA, "m²")],
        more=lambda q, v: [("Average field through the surface", "B_avg", "Φ/A",
                            v["Φ"] / v["A"], "T")]),
    "21. Volume flow rate  ∬ v · dS": dict(
        kind="surface", idea="In one second the volume v·dS flows through a small patch.",
        curve=(*DISK, "0, 0.1", "0, 2pi"),
        field=("v", "Velocity", "m/s", "0", "0", "2 - 200(x^2+y^2)"),
        integrals=lambda g: [("Flow rate", "Q", "∬ v · dS", g.F.dot(g.dS), "m³/s")],
        more=lambda q, v: [("In liters per second", "Q_L", "1000·Q", 1000 * v["Q"], "L/s")]),
    "22. Electric current  ∬ J · dS": dict(
        kind="surface", idea="The current through a small patch is J·dS.",
        curve=(*DISK, "0, 0.001", "0, 2pi"),
        field=("J", "Density", "A/m²", "0", "0", "2e6"),
        integrals=lambda g: [("Current", "I", "∬ J · dS", g.F.dot(g.dS), "A")]),
    "23. Pressure force  ∬ p dS": dict(
        kind="surface", idea="Pressure pushes each patch along its normal with the force p·dS.",
        curve=("0", "u", "v", "0, 3", "0, 2"),
        scalar=("p", "Pressure p(x, y, z) in Pa", "9810(2 - z)"),
        integrals=lambda g: three("Force", "F", "∬ p dS", g.f * g.dS, "N"),
        more=lambda q, v: [("Size of the force", "|F|", "√(Fx² + Fy² + Fz²)",
                            size_of("Fx", "Fy", "Fz")(v), "N")]),
}
BOX, CYL, SPH = "Box: x, y, z", "Cylinder: r, θ, z", "Sphere: r, θ, φ"
# System: (names of the parameters, position, Jacobian, example ranges)
SYSTEMS = {
    BOX: ("xyz", lambda a, b, c: Vec(a, b, c), lambda a, b, c: sp.Integer(1),
          ("0, 1", "0, 2", "0, 3")),
    CYL: ("rθz", lambda a, b, c: Vec(a * sp.cos(b), a * sp.sin(b), c), lambda a, b, c: a,
          ("0, 1", "0, 2pi", "0, 2")),
    SPH: ("rθφ", lambda a, b, c: Vec(a * sp.sin(b) * sp.cos(c), a * sp.sin(b) * sp.sin(c),
                                     a * sp.cos(b)),
          lambda a, b, c: a ** 2 * sp.sin(b), ("0, 1", "0, pi", "0, 2pi")),
}
VOLUMES = {
    "24. Volume  ∭ dV": dict(
        kind="volume", idea="The body is a sum of tiny blocks dV.",
        curve=(CYL, "0, 2", "0, 2pi", "0, 4 - r^2"),
        integrals=lambda g: [("Volume", "V", "∭ dV", g.dV, "m³")]),
    "25. Mass of a body  ∭ ρ dV": dict(
        kind="volume", idea="A tiny block dV has the mass ρ·dV.",
        curve=(BOX, "0, 1", "0, 2", "0, 3"),
        scalar=("ρ", "Density ρ in kg/m³", "1000 + 100z"),
        integrals=lambda g: [("Mass", "M", "∭ ρ dV", g.f * g.dV, "kg"),
                             ("Volume", "V", "∭ dV", g.dV, "m³")],
        more=lambda q, v: [("Average density", "ρ_avg", "M/V", v["M"] / v["V"], "kg/m³")]),
    "26. Charge in a volume  ∭ ρ dV": dict(
        kind="volume", idea="A tiny block dV holds the charge ρ·dV.",
        curve=(SPH, "0, 0.1", "0, pi", "0, 2pi"),
        scalar=("ρ", "Charge density ρ in C/m³", "2e-6(1 - r/0.1)"),
        integrals=lambda g: [("Charge", "Q", "∭ ρ dV", g.f * g.dV, "C")]),
    "27. Center of mass  (1/M) ∭ r ρ dV": dict(
        kind="volume", idea="The center of mass is the average position of the mass.",
        curve=(SPH, "0, 1", "0, pi/2", "0, 2pi"),
        scalar=("ρ", "Density ρ in kg/m³", "1000"), mark=("x_c", "y_c", "z_c"),
        integrals=lambda g: [("Mass", "M", "∭ ρ dV", g.f * g.dV, "kg")] + [
            (f"Moment for {s}", f"S{s}", f"∭ {s}·ρ dV", part * g.f * g.dV, "kg·m")
            for s, part in zip("xyz", g.r)],
        more=lambda q, v: [(f"Center of mass, {s}", f"{s}_c", f"S{s}/M",
                            v[f"S{s}"] / v["M"], "m") for s in "xyz"]),
    "28. Moment of inertia  ∭ ρ d² dV": dict(
        kind="volume", idea="Mass far from the axis is harder to turn: d² = x² + y² "
        "is the squared distance from the z axis.",
        curve=(CYL, "0, 0.2", "0, 2pi", "0, 0.05"),
        scalar=("ρ", "Density ρ in kg/m³", "7800"),
        integrals=lambda g: [
            ("Inertia about the z axis", "Iz", "∭ ρ·(x² + y²) dV",
             g.f * (g.r[0] ** 2 + g.r[1] ** 2) * g.dV, "kg·m²"),
            ("Mass", "M", "∭ ρ dV", g.f * g.dV, "kg")],
        more=lambda q, v: [("Radius of gyration", "k", "√(Iz/M)",
                            np.sqrt(v["Iz"] / v["M"]), "m")]),
    "29. Energy of an electric field  ½ε₀ ∭ E² dV": dict(
        kind="volume", idea="An electric field stores the energy ½·ε₀·E² in each cubic meter.",
        curve=(SPH, "0.1, inf", "0, pi", "0, 2pi"),
        scalar=("E", "Field strength E in V/m", "9/r^2"),
        integrals=lambda g: [("Energy", "U", "½·ε₀ ∭ E² dV",
                              EPS0 / 2 * g.f ** 2 * g.dV, "J")]),
    "30. Energy of a magnetic field  1/(2μ₀) ∭ B² dV": dict(
        kind="volume", idea="A magnetic field stores the energy B²/(2·μ₀) in each cubic meter.",
        curve=(CYL, "0, 0.05", "0, 2pi", "0, 0.2"),
        scalar=("B", "Field strength B in T", "0.5"),
        integrals=lambda g: [("Energy", "U", "1/(2·μ₀) ∭ B² dV",
                              g.f ** 2 * g.dV / (2 * MU0), "J")]),
}
