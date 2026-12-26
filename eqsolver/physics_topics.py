"""The everyday problems of the page Physics. Only data: a new topic is a new entry in PHYSICS."""
import numpy as np
import sympy as sp

from .reading import RX, UserError
from .background import calc

# Each topic has:
#   idea     : why the integral appears, in one sentence
#   letter   : the variable of the integral (t, x, y, r, V, T or q)
#   boxes    : the inputs (symbol, name with unit, example value).
#              "f" is a function of the letter; the others are numbers
#   limits   : gives the two ends of the integral from the inputs
#   integrals: gives [(name, symbol, formula, what is integrated, unit)]
#   more     : results computed from the integrals (name, symbol, formula, value, unit)
#   axis     : names of the axes of the plot
# Optional: positive (inputs that must be > 0), swap (the ends may be reversed),
#   zero_up (f must not be negative), start (starting value of the running total)
GRAVITY, LIGHT_G = sp.Rational("6.6743e-11"), "9.81"
COULOMB, MU0 = sp.Rational("8.9875e9"), 4 * sp.pi * sp.Rational("1e-7")


def average(q, total):
    """The mean value over the interval, or nothing if the interval is endless."""
    return total / float(q["b"] - q["a"]) if q["a"] != q["b"] and \
        (q["b"] - q["a"]).is_finite else None


def speed_from(q):
    """v(t) = v₀ + ∫ a dt, as a formula, for the second integral."""
    inner, = calc(("integrate", q["f"], RX, 0, RX))
    if inner is None or inner.has(sp.Integral, sp.nan, sp.oo, sp.zoo, sp.I):
        raise UserError("I could not integrate a(t) from t = 0. Try a simpler function.")
    return q["v"] + inner


PHYSICS = {
    "Motion: distance from velocity": dict(
        idea="In a short time dt a body moves v·dt. The integral adds all these steps.",
        letter="t", axis=("Time t (s)", "Velocity v (m/s)"),
        boxes=[("f", "Velocity v(t) in m/s", "3t^2 - 12t + 9"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "4")],
        integrals=lambda q: [("Displacement", "Δx", "∫ v(t) dt", q["f"], "m"),
                             ("Distance travelled", "d", "∫ |v(t)| dt", sp.Abs(q["f"]), "m")],
        more=lambda q, v: [
            ("Average velocity", "v_avg", "Δx/(b - a)", average(q, v["Δx"]), "m/s"),
            ("Average speed", "s_avg", "d/(b - a)", average(q, v["d"]), "m/s")]),
    "Motion: velocity and position from acceleration": dict(
        idea="Acceleration adds up to velocity, and velocity adds up to position.",
        letter="t", axis=("Time t (s)", "Acceleration a (m/s²)"), positive="T",
        boxes=[("f", "Acceleration a(t) in m/s²", "6 - 2t"), ("v", "Start speed (m/s)", "0"),
               ("x", "Start position (m)", "0"), ("T", "Time (s)", "5")],
        limits=lambda q: (sp.Integer(0), q["T"]), start=lambda q: q["v"],
        integrals=lambda q: [("Change of velocity", "Δv", "∫ a(t) dt", q["f"], "m/s"),
                             ("Change of position", "Δx", "∫ v(t) dt,  v(t) = v₀ + ∫ a dt",
                              speed_from(q), "m")],
        more=lambda q, v: [
            ("Final velocity", "v", "v₀ + Δv", float(q["v"]) + v["Δv"], "m/s"),
            ("Final position", "x", "x₀ + Δx", float(q["x"]) + v["Δx"], "m")]),
    "Work of a variable force": dict(
        idea="Over a short step dx the work is F·dx. The work is the area under the force.",
        letter="x", axis=("Position x (m)", "Force F (N)"), swap=True,
        boxes=[("f", "Force F(x) in N", "3x^2 + 2x"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "4")],
        integrals=lambda q: [("Work", "W", "∫ F(x) dx", q["f"], "J")],
        more=lambda q, v: [
            ("Average force", "F_avg", "W/(b - a)", average(q, v["W"]), "N")]),
    "Work to stretch a spring": dict(
        idea="Hooke's law: the force k·x grows while the spring is stretched.",
        letter="x", axis=("Stretch x (m)", "Force F (N)"), positive="k", swap=True,
        boxes=[("k", "Stiffness (N/m)", "200"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "0.3")],
        integrals=lambda q: [("Work", "W", "∫ k·x dx", q["k"] * RX, "J")],
        more=lambda q, v: [("Force at the end", "F", "k·b", float(q["k"] * q["b"]), "N")]),
    "Work to lift a rope and a load": dict(
        idea="The higher the rope is pulled, the less of it still hangs down.",
        letter="y", axis=("Height pulled y (m)", "Force F (N)"), positive="Lg", not_less="λm",
        boxes=[("λ", "Rope (kg/m)", "0.5"), ("L", "Rope length (m)", "20"),
               ("m", "Load (kg)", "10"), ("g", "Gravity (m/s²)", LIGHT_G)],
        limits=lambda q: (sp.Integer(0), q["L"]),
        integrals=lambda q: [("Work", "W", "∫ g·(m + λ·(L - y)) dy",
                              q["g"] * (q["m"] + q["λ"] * (q["L"] - RX)), "J")],
        more=lambda q, v: [("Total mass", "M", "m + λ·L",
                            float(q["m"] + q["λ"] * q["L"]), "kg")]),
    "Work to pump water out of a tank": dict(
        idea="A thin layer at height y has the mass ρ·A(y)·dy and is lifted H - y.",
        letter="y", axis=("Height y (m)", "Area A (m²)"), positive="dHρg", zero_up=True,
        boxes=[("f", "Cross-section area A(y) in m²,  y = 0 is the bottom", "4pi"),
               ("d", "Water depth (m)", "3"), ("H", "Outlet height (m)", "5"),
               ("ρ", "Density (kg/m³)", "1000"), ("g", "Gravity (m/s²)", LIGHT_G)],
        limits=lambda q: (sp.Integer(0), q["d"]),
        test=lambda q: "The outlet must not be lower than the water surface."
        if q["H"] < q["d"] else "",
        integrals=lambda q: [("Work", "W", "∫ ρ·g·A(y)·(H - y) dy",
                              q["ρ"] * q["g"] * q["f"] * (q["H"] - RX), "J"),
                             ("Volume of water", "V", "∫ A(y) dy", q["f"], "m³")],
        more=lambda q, v: [("Mass of water", "m", "ρ·V", float(q["ρ"]) * v["V"], "kg"),
                           ("Energy", "W_kWh", "W/3.6e6", v["W"] / 3.6e6, "kWh")]),
    "Water force on a dam or a window": dict(
        idea="Pressure ρ·g·y grows with the depth y, so each strip carries another force.",
        letter="y", axis=("Depth y (m)", "Width w (m)"), positive="ρg", not_less="a",
        zero_up=True,
        boxes=[("f", "Width w(y) in m,  y is the depth under water", "20 - y/2"),
               ("a", "From depth (m)", "0"), ("b", "To depth (m)", "10"),
               ("ρ", "Density (kg/m³)", "1000"), ("g", "Gravity (m/s²)", LIGHT_G)],
        integrals=lambda q: [
            ("Force", "F", "∫ ρ·g·y·w(y) dy", q["ρ"] * q["g"] * RX * q["f"], "N"),
            ("Moment about the surface", "M", "∫ ρ·g·y²·w(y) dy",
             q["ρ"] * q["g"] * RX ** 2 * q["f"], "N·m"),
            ("Area", "A", "∫ w(y) dy", q["f"], "m²")],
        more=lambda q, v: [("Depth where the force acts", "y_F", "M/F", v["M"] / v["F"], "m"),
                           ("Average pressure", "p", "F/A", v["F"] / v["A"], "Pa")]),
    "Rod: mass, center of mass, inertia": dict(
        idea="A short piece dx has the mass λ(x)·dx. The integral adds all the pieces.",
        letter="x", axis=("Position x (m)", "Density λ (kg/m)"), zero_up=True,
        boxes=[("f", "Mass per meter λ(x) in kg/m", "2 + x"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "3")],
        integrals=lambda q: [("Mass", "M", "∫ λ(x) dx", q["f"], "kg"),
                             ("First moment", "S", "∫ x·λ(x) dx", RX * q["f"], "kg·m"),
                             ("Inertia about x = 0", "I₀", "∫ x²·λ(x) dx",
                              RX ** 2 * q["f"], "kg·m²")],
        more=lambda q, v: [
            ("Center of mass", "x_c", "S/M", v["S"] / v["M"], "m"),
            ("Inertia about the center of mass", "I_c", "I₀ - M·x_c²",
             v["I₀"] - v["S"] ** 2 / v["M"], "kg·m²")]),
    "Flat plate: centroid": dict(
        idea="The centroid is the balance point of a plate under the curve f(x).",
        letter="x", axis=("x (m)", "Height f (m)"), zero_up=True, mark=("x_c", "y_c"),
        boxes=[("f", "Upper edge f(x) in m", "4 - x^2"), ("a", "From x (m)", "0"),
               ("b", "To x (m)", "2")],
        integrals=lambda q: [("Area", "A", "∫ f(x) dx", q["f"], "m²"),
                             ("Moment about the y axis", "My", "∫ x·f(x) dx",
                              RX * q["f"], "m³"),
                             ("Moment about the x axis", "Mx", "∫ f(x)²/2 dx",
                              q["f"] ** 2 / 2, "m³")],
        more=lambda q, v: [("Centroid, x", "x_c", "My/A", v["My"] / v["A"], "m"),
                           ("Centroid, y", "y_c", "Mx/A", v["Mx"] / v["A"], "m")]),
    "Spinning disk: inertia and energy": dict(
        idea="A thin ring of radius r has the area 2π·r·dr and the inertia r²·dm.",
        letter="r", axis=("Radius r (m)", "Density σ (kg/m²)"), positive="R", zero_up=True,
        boxes=[("f", "Mass per area σ(r) in kg/m²", "40"), ("R", "Radius (m)", "0.5"),
               ("ω", "Spin (rad/s)", "10")],
        limits=lambda q: (sp.Integer(0), q["R"]),
        integrals=lambda q: [
            ("Moment of inertia", "I", "∫ r²·σ(r)·2π·r dr", 2 * sp.pi * RX ** 3 * q["f"],
             "kg·m²"),
            ("Mass", "M", "∫ σ(r)·2π·r dr", 2 * sp.pi * RX * q["f"], "kg")],
        more=lambda q, v: [("Energy of rotation", "E", "I·ω²/2",
                            v["I"] * float(q["ω"]) ** 2 / 2, "J")]),
    "Impulse and momentum": dict(
        idea="A force acting for a time dt changes the momentum by F·dt.",
        letter="t", axis=("Time t (s)", "Force F (N)"), positive="m",
        boxes=[("f", "Force F(t) in N", "4000sin(50pi*t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "0.02"), ("m", "Mass (kg)", "0.45"),
               ("v", "Start speed (m/s)", "0")],
        integrals=lambda q: [("Impulse", "J", "∫ F(t) dt", q["f"], "N·s")],
        more=lambda q, v: [
            ("Final velocity", "v", "v₀ + J/m", float(q["v"]) + v["J"] / float(q["m"]), "m/s"),
            ("Average force", "F_avg", "J/(b - a)", average(q, v["J"]), "N")]),
    "Electric charge from current": dict(
        idea="Current is charge per second, so I·dt is the charge that passes in dt.",
        letter="t", axis=("Time t (s)", "Current I (A)"), endless=True,
        boxes=[("f", "Current I(t) in A", "5e^(-2t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s) or inf", "inf")],
        integrals=lambda q: [("Charge", "Q", "∫ I(t) dt", q["f"], "C")],
        more=lambda q, v: [
            ("Number of electrons", "N", "|Q|/1.602e-19", abs(v["Q"]) / 1.602176634e-19, ""),
            ("Average current", "I_avg", "Q/(b - a)", average(q, v["Q"]), "A")]),
    "Heat in a resistor and RMS current": dict(
        idea="The power I²·R changes with the current. The integral adds the energy.",
        letter="t", axis=("Time t (s)", "Current I (A)"), positive="R",
        boxes=[("f", "Current I(t) in A", "10sin(100pi*t)"), ("a", "From t (s)", "0"),
               ("b", "To t (s)", "0.02"), ("R", "Resistance (Ω)", "20")],
        integrals=lambda q: [("Heat", "E", "∫ R·I(t)² dt", q["R"] * q["f"] ** 2, "J")],
        more=lambda q, v: [
            ("RMS current", "I_rms", "√(E/(R·(b - a)))",
             np.sqrt(average(q, v["E"]) / float(q["R"])), "A"),
            ("Average power", "P_avg", "E/(b - a)", average(q, v["E"]), "W")]),
    "Energy from power": dict(
        idea="Power is energy per second. The energy is the area under the power curve.",
        letter="t", axis=("Time t (h)", "Power P (kW)"),
        boxes=[("f", "Power P(t) in kW,  t in hours", "5sin(pi*t/12)"),
               ("a", "From t (h)", "0"), ("b", "To t (h)", "12")],
        integrals=lambda q: [("Energy", "E", "∫ P(t) dt", q["f"], "kWh")],
        more=lambda q, v: [("In joules", "E_J", "3.6e6·E", v["E"] * 3.6e6, "J"),
                           ("Average power", "P_avg", "E/(b - a)", average(q, v["E"]), "kW")]),
    "Energy stored in a capacitor": dict(
        idea="Each new charge dq must be pushed against the voltage q/C that is already there.",
        letter="q", axis=("Charge q (C)", "Voltage U (V)"), positive="CU",
        boxes=[("C", "Capacity (μF)", "100"), ("U", "Voltage (V)", "12")],
        limits=lambda q: (sp.Integer(0), q["C"] * q["U"] / 10 ** 6),
        integrals=lambda q: [("Energy", "E", "∫ (q/C) dq", RX * 10 ** 6 / q["C"], "J")],
        more=lambda q, v: [("Charge", "Q", "C·U", float(q["C"] * q["U"]) / 1e6, "C")]),
    "Work between two charges": dict(
        idea="Coulomb's force k·q₁·q₂/r² gets weaker with the distance r.",
        letter="r", axis=("Distance r (m)", "Force F (N)"), positive="ab", swap=True,
        endless=True,
        boxes=[("p", "Charge q₁ (μC)", "2"), ("q", "Charge q₂ (μC)", "3"),
               ("a", "From r (m)", "0.1"), ("b", "To r (m) or inf", "0.5")],
        integrals=lambda q: [("Work done by the electric force", "W", "∫ k·q₁·q₂/r² dr",
                              COULOMB * q["p"] * q["q"] / 10 ** 12 / RX ** 2, "J")],
        more=lambda q, v: [("Force at the start", "F", "k·q₁·q₂/a²", float(
            COULOMB * q["p"] * q["q"] / 10 ** 12 / q["a"] ** 2), "N")]),
    "Magnetic flux beside a wire": dict(
        idea="The field μ₀·I/(2π·r) of a long wire is weaker farther from the wire.",
        letter="r", axis=("Distance r (m)", "Field B (T)"), positive="abL",
        boxes=[("I", "Current (A)", "10"), ("L", "Loop length (m)", "0.2"),
               ("a", "Near side r (m)", "0.01"), ("b", "Far side r (m)", "0.11")],
        integrals=lambda q: [("Magnetic flux through the loop", "Φ", "∫ μ₀·I·L/(2π·r) dr",
                              MU0 * q["I"] * q["L"] / (2 * sp.pi * RX), "Wb")],
        shown=lambda q: MU0 * q["I"] / (2 * sp.pi * RX),
        more=lambda q, v: [("Average field", "B_avg", "Φ/(L·(b - a))",
                            average(q, v["Φ"]) / float(q["L"]), "T")]),
    "Gravity: lifting to space, escape speed": dict(
        idea="Gravity G·M·m/r² gets weaker with the distance r from the center.",
        letter="r", axis=("Distance r from the center (m)", "Force F (N)"), positive="Mmab",
        endless=True,
        boxes=[("M", "Planet mass (kg)", "5.972e24"), ("m", "Body mass (kg)", "1000"),
               ("a", "From r (m)", "6.371e6"), ("b", "To r (m) or inf", "inf")],
        integrals=lambda q: [("Work against gravity", "W", "∫ G·M·m/r² dr",
                              GRAVITY * q["M"] * q["m"] / RX ** 2, "J")],
        more=lambda q, v: [
            ("Launch speed needed, without air", "v", "√(2W/m)",
             np.sqrt(2 * v["W"] / float(q["m"])), "m/s")]),
    "Work of a gas": dict(
        idea="When a gas grows by dV it does the work P·dV.",
        letter="V", axis=("Volume V (m³)", "Pressure P (Pa)"), positive="ab", swap=True,
        boxes=[("f", "Pressure P(V) in Pa  (isothermal: nRT/V)", "2494/V"),
               ("a", "From V (m³)", "0.01"), ("b", "To V (m³)", "0.02")],
        integrals=lambda q: [("Work done by the gas", "W", "∫ P(V) dV", q["f"], "J")],
        more=lambda q, v: [
            ("Average pressure", "P_avg", "W/(b - a)", average(q, v["W"]), "Pa")]),
    "Heat with changing heat capacity": dict(
        idea="The heat for one degree changes with the temperature T.",
        letter="T", axis=("Temperature T (°C)", "Heat capacity c (J/(kg·K))"),
        positive="m", swap=True,
        boxes=[("f", "Heat capacity c(T) in J/(kg·K)", "450 + 0.4T"), ("m", "Mass (kg)", "2"),
               ("a", "From T (°C)", "20"), ("b", "To T (°C)", "300")],
        integrals=lambda q: [("Heat", "Q", "∫ m·c(T) dT", q["m"] * q["f"], "J")],
        more=lambda q, v: [("Average heat capacity", "c_avg", "Q/(m·(b - a))",
                            None if q["a"] == q["b"] else
                            average(q, v["Q"]) / float(q["m"]), "J/(kg·K)")]),
    "Filling a tank": dict(
        idea="The flow rate is volume per minute, so rate·dt is the new volume.",
        letter="t", axis=("Time t (min)", "Rate (L/min)"), start=lambda q: q["V"],
        boxes=[("f", "Flow rate r(t) in L/min  (negative = out)", "20 - 2t"),
               ("a", "From t (min)", "0"), ("b", "To t (min)", "8"),
               ("V", "Volume at start (L)", "50")],
        integrals=lambda q: [("Change of volume", "ΔV", "∫ r(t) dt", q["f"], "L")],
        more=lambda q, v: [("Final volume", "V", "V₀ + ΔV", float(q["V"]) + v["ΔV"], "L")]),
    "Flow through a pipe": dict(
        idea="The water is fastest in the middle. A ring of radius r carries v·2π·r·dr.",
        letter="r", axis=("Radius r (m)", "Speed v (m/s)"), positive="R", zero_up=True,
        boxes=[("f", "Speed v(r) in m/s", "2(1 - (r/0.05)^2)"), ("R", "Pipe radius (m)", "0.05")],
        limits=lambda q: (sp.Integer(0), q["R"]),
        integrals=lambda q: [("Flow", "Q", "∫ v(r)·2π·r dr", 2 * sp.pi * RX * q["f"], "m³/s")],
        more=lambda q, v: [
            ("In liters per minute", "Q_L", "60000·Q", v["Q"] * 60000, "L/min"),
            ("Average speed", "v_avg", "Q/(π·R²)",
             v["Q"] / (np.pi * float(q["R"]) ** 2), "m/s")]),
}
