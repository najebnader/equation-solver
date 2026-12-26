"""Statistics and probability. A new topic is a function st_... and an entry in STATISTICS."""
import numpy as np
import sympy as sp

from .formatting import digits_text, number, signed, sum_text, table
from .reading import (
    read_between, read_count, read_groups, read_list, read_num, same_length, UserError)
from .plotting import INK, plain_axes

# ----- data --------------------------------------------------------------------
def st_describe(t):
    v = np.sort(read_list(t["data"]))
    n, mean = len(v), v.mean()
    squares = ((v - mean) ** 2).sum()
    values, counts = np.unique(v, return_counts=True)
    top = values[counts == counts.max()]
    q1, median, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    far = v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)]
    lines = [f"Sorted: {', '.join(number(a) for a in v[:30])}" + (" ..." if n > 30 else ""),
             f"n = {n}", "", "Mean = sum / n", f"  = ({sum_text(v)}) / {n}",
             f"  = {number(v.sum())} / {n} = {number(mean)}", "",
             "Median = the middle value" if n % 2 else "Median = average of the two middle values",
             f"  = {number(median)}",
             "Mode = " + ("none, every value appears equally often" if counts.max() == 1 or
                          (len(top) == len(values) and len(top) > 1) else
                          f"{', '.join(number(a) for a in top)}  ({counts.max()} times)"), "",
             "Sum of (x - mean)²", f"  = {number(squares)}",
             f"Population variance = {number(squares)}/{n}", f"  σ² = {number(squares / n)}",
             f"  σ = {number(np.sqrt(squares / n))}"]
    if n > 1:
        s = np.sqrt(squares / (n - 1))
        lines += [f"Sample variance = {number(squares)}/{n - 1}", f"  s² = {number(s * s)}",
                  f"  s = {number(s)}", f"Standard error s/√n = {number(s / np.sqrt(n))}"]
        if n > 2 and s > 1e-12 * max(1, abs(mean)):
            skew = n / ((n - 1) * (n - 2)) * (((v - mean) / s) ** 3).sum()
            lines.append(f"Skewness = {number(skew)}")
        if mean:
            lines.append(f"Coefficient of variation = {number(100 * s / abs(mean))}%")
    lines += ["", f"Minimum = {number(v[0])}", f"Q1 = {number(q1)}", f"Q2 = {number(median)}",
              f"Q3 = {number(q3)}", f"Maximum = {number(v[-1])}",
              f"Range = {number(v[-1] - v[0])}", f"IQR = Q3 - Q1 = {number(iqr)}",
              "Outliers (more than 1.5·IQR away): " + (", ".join(map(number, far)) or "none")]

    def plot(fig):
        a, b = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
        a.hist(v, bins=min(30, max(5, int(np.ceil(np.log2(n) + 1)))), color=INK.BLUE, alpha=0.6,
               edgecolor="white")
        a.axvline(mean, color=INK.RED, lw=2, label=f"Mean = {mean:.5g}")
        a.axvline(median, color=INK.GREEN, lw=2, ls="--", label=f"Median = {median:.5g}")
        a.set(ylabel="How many values")
        a.legend(fontsize=9)
        a.set_title("Histogram and box plot", fontsize=11)
        b.boxplot(v, orientation="horizontal", widths=0.5, patch_artist=True,
                  boxprops=dict(facecolor="#cfe0f2"), medianprops=dict(color=INK.GREEN, lw=2))
        b.set(yticks=[], xlabel="Value")
        a.grid(True, alpha=0.3), b.grid(True, alpha=0.3)
    return lines, plot


def st_frequency(t):
    v = read_list(t["data"])
    values, counts = np.unique(v, return_counts=True)
    if len(values) > 40:
        raise UserError("There are more than 40 different values. Use 'Describe data'.")
    share = counts / len(v)
    lines = [f"n = {len(v)}", "Relative = count / n", ""]
    lines += table(["value", "count", "relative", "cumulative"],
                   [[a, int(c), p, q] for a, c, p, q in
                    zip(values, counts, share, np.cumsum(share))], 4)

    def plot(fig):
        ax = plain_axes(fig, "Value", "Count", "Frequency of each value")
        ax.bar([number(a) for a in values], counts, color=INK.BLUE, alpha=0.75)
    return lines, plot


def st_regression(t):
    from scipy import stats
    xs, ys = read_list(t["data"], "x", 2), read_list(t["data2"], "y", 2)
    same_length(xs, ys)
    n, mx, my = len(xs), xs.mean(), ys.mean()
    sxx, syy = ((xs - mx) ** 2).sum(), ((ys - my) ** 2).sum()
    sxy = ((xs - mx) * (ys - my)).sum()
    if sxx == 0:
        raise UserError("All the x values are equal, so there is no line y = a + b·x.")
    b = sxy / sxx
    a = my - b * mx
    lines = [f"n = {n}", f"Mean of x = {number(mx)}", f"Mean of y = {number(my)}", "",
             f"Sxx = Σ(x - mean x)² = {number(sxx)}", f"Syy = Σ(y - mean y)² = {number(syy)}",
             "Sxy = Σ(x - mean x)·(y - mean y)", f"  = {number(sxy)}", "",
             "Slope: b = Sxy / Sxx", f"  = {number(sxy)} / {number(sxx)} = {number(b)}",
             "Intercept: a = mean y - b·mean x", f"  = {number(my)} - {signed(b)}·{signed(mx)}"
             f" = {number(a)}", "", "Regression line:", f"y = {line_text(a, b)}", ""]
    if syy > 0:
        r = sxy / np.sqrt(sxx * syy)
        strong = "strong" if abs(r) > 0.7 else "medium" if abs(r) > 0.4 else "weak"
        lines += ["Correlation: r = Sxy / √(Sxx·Syy)", f"  = {number(r)}",
                  f"  ({strong}{', positive' if r > 0 else ', negative' if r < 0 else ''})",
                  f"r² = {number(r * r)}",
                  f"The line explains {100 * r * r:.4g}% of the changes in y."]
        if n > 2 and abs(r) < 1 - 1e-12:
            lines.append(f"p-value of the slope = {stats.linregress(xs, ys).pvalue:.4g}")
    if t.get("x", "").strip():
        at = read_num(t["x"], "x")
        lines += ["", f"Prediction for x = {number(at)}:", f"y = {number(a + b * at)}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "y", f"y = {line_text(a, b, 4)}")
        u = np.array([xs.min(), xs.max()])
        ax.vlines(xs, ys, a + b * xs, color="#999", lw=1, label="Errors")
        ax.plot(u, a + b * u, color=INK.RED, lw=2, label="Regression line")
        ax.plot(xs, ys, "o", color=INK.BLUE, label="Data")
        if t.get("x", "").strip():
            ax.plot(at, a + b * at, "D", color=INK.GREEN, ms=8, label="Prediction")
        ax.legend(fontsize=9)
    return lines, plot


def line_text(a, b, digits=8):
    a, size = digits_text(a, digits), digits_text(abs(b), digits)
    return f"{a} {'-' if b < 0 else '+'} {size}·x"


# ----- probability ---------------------------------------------------------------
def st_counting(t):
    n, r = read_count(t["n"], "n", None, 0, 500), read_count(t["r"], "r", None, 0, 500)
    f = sp.factorial

    def big(v):
        return str(v) if v < 10 ** 24 else f"{float(v):.6e}" if v < 10 ** 300 else \
            f"a number with {len(str(v))} digits"
    lines = [f"n = {n} things,  choose r = {r}", "", "Factorial: n! = 1·2·3·...·n",
             f"{n}! = {big(f(n))}", ""]
    if r <= n:
        P, C = f(n) / f(n - r), sp.binomial(n, r)
        lines += ["Permutations (order matters):", "nPr = n! / (n - r)!",
                  f"  = {n}! / {n - r}!", f"  = {big(P)}", "",
                  "Combinations (order does not matter):", "nCr = n! / (r!·(n - r)!)",
                  f"  = {n}! / ({r}!·{n - r}!)", f"  = {big(C)}", ""]
    else:
        lines += ["r is larger than n: without repetition there are 0 ways.", ""]
    lines += ["With repetition, order matters:", f"n^r = {n}^{r} = {big(sp.Integer(n) ** r)}", "",
              "With repetition, order does not matter:", "(n + r - 1)C(r)",
              f"  = {big(sp.binomial(n + r - 1, r) if n + r else sp.Integer(1))}"]

    def plot(fig):
        ax = plain_axes(fig, "r", f"{n}Cr", f"Combinations of {n} things")
        k = np.arange(min(n, 60) + 1)
        heights = np.array([float(sp.log(sp.binomial(n, int(j)), 10)) for j in k])
        small = heights.max() < 15
        ax.bar(k, 10 ** heights if small else heights,
               color=[INK.RED if j == r else INK.BLUE for j in k], alpha=0.75)
        if not small:
            ax.set_ylabel(f"Digits of {n}Cr (log₁₀)")
    return lines, plot


def read_probability(text, label):
    p = read_num(text, label)
    if not 0 <= p <= 1:
        raise UserError(f"{label} is a probability: it must be from 0 to 1.")
    return p


def st_events(t):
    a, b = read_probability(t["A"], "P(A)"), read_probability(t["B"], "P(B)")
    both = read_probability(t["AB"], "P(A and B)")
    if both > min(a, b) + 1e-12 or a + b - both > 1 + 1e-12:
        raise UserError("These probabilities are not possible together.\n"
                        f"P(A and B) must be from {number(max(0, a + b - 1))} "
                        f"to {number(min(a, b))}.")
    lines = ["P(not A) = 1 - P(A)", f"  = {number(1 - a)}", "P(not B) = 1 - P(B)",
             f"  = {number(1 - b)}", "", "P(A or B) = P(A) + P(B) - P(A and B)",
             f"  = {number(a)} + {number(b)} - {number(both)}", f"  = {number(a + b - both)}", "",
             f"P(only A) = {number(a - both)}", f"P(only B) = {number(b - both)}",
             f"P(neither) = {number(1 - a - b + both)}", ""]
    if b:
        lines += ["P(A given B) = P(A and B) / P(B)", f"  = {number(both / b)}"]
    if a:
        lines += ["P(B given A) = P(A and B) / P(A)", f"  = {number(both / a)}"]
    free = abs(both - a * b) < 1e-9
    lines += ["", f"P(A)·P(B) = {number(a * b)}",
              "This equals P(A and B): A and B are independent." if free else
              "This is not P(A and B): A and B are dependent."]
    if both == 0:
        lines.append("They never happen together (mutually exclusive).")

    def plot(fig):
        from matplotlib.patches import Circle
        ax = fig.add_subplot(111)
        for x0, color, name in ((-0.55, INK.BLUE, "A"), (0.55, INK.ORANGE, "B")):
            ax.add_patch(Circle((x0, 0), 1, color=color, alpha=0.35))
            ax.text(1.7 * x0, 1.05, name, fontsize=16, ha="center", color=color)
        for x0, v in ((-1, a - both), (0, both), (1, b - both)):
            ax.text(x0, 0, f"{v:.4g}", ha="center", va="center", fontsize=13)
        ax.text(1.7, -1.25, f"neither: {1 - a - b + both:.4g}", ha="right", fontsize=11)
        ax.set(xlim=(-1.8, 1.8), ylim=(-1.4, 1.4), aspect="equal")
        ax.set_title("Venn diagram (areas are not to scale)", fontsize=11)
        ax.axis("off")
    return lines, plot


def st_bayes(t):
    a = read_probability(t["A"], "P(A)")
    yes, no = read_probability(t["p"], "P(B given A)"), read_probability(t["q"],
                                                                        "P(B given not A)")
    total = a * yes + (1 - a) * no
    lines = ["Total probability:", "P(B) = P(A)·P(B|A) + P(not A)·P(B|not A)",
             f"  = {number(a)}·{number(yes)} + {number(1 - a)}·{number(no)}",
             f"  = {number(total)}", "", "Bayes: P(A|B) = P(A)·P(B|A) / P(B)"]
    if total:
        lines += [f"  = {number(a * yes)} / {number(total)}", f"  = {number(a * yes / total)}"]
    else:
        lines.append("  is undefined, because P(B) = 0")
    if total < 1:
        lines += ["", "P(A|not B) = P(A)·P(not B|A) / P(not B)",
                  f"  = {number(a * (1 - yes) / (1 - total))}"]
    lines += ["", "Read P(A|B) as: the probability of A, if B happened."]

    def plot(fig):
        ax = plain_axes(fig, "", "Probability", "Before and after we know that B happened")
        after = a * yes / total if total else 0
        bars = ax.bar(["P(A)", "P(A|B)"], [a, after], color=[INK.BLUE, INK.RED], alpha=0.75)
        ax.bar_label(bars, fmt="%.4g")
        ax.set_ylim(0, 1.05)
    return lines, plot


def st_expected(t):
    xs, ps = read_list(t["data"], "x"), read_list(t["data2"], "The probabilities")
    same_length(xs, ps)
    if (ps < 0).any() or abs(ps.sum() - 1) > 1e-6:
        raise UserError("The probabilities must be 0 or more and add up to 1.\n"
                        f"Now the sum is {number(ps.sum())}.")
    mean, square = (xs * ps).sum(), (xs ** 2 * ps).sum()
    pairs = list(zip(xs, ps))
    var = max(square - mean ** 2, 0)
    lines = ["Expected value: E(X) = Σ x·p",
             "  = " + sum_text(pairs, lambda q: f"{signed(q[0])}·{number(q[1])}"),
             f"  = {number(mean)}", "", "E(X²) = Σ x²·p", f"  = {number(square)}", "",
             "Variance = E(X²) - E(X)²", f"  = {number(square)} - {number(mean ** 2)}",
             f"  = {number(var)}", f"Standard deviation = {number(np.sqrt(var))}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "Probability", "The distribution and its expected value")
        ax.vlines(xs, 0, ps, color=INK.BLUE, lw=5, alpha=0.75)
        ax.axvline(mean, color=INK.RED, ls="--", lw=2, label=f"E(X) = {mean:.5g}")
        ax.set_ylim(0), ax.legend(fontsize=9)
    return lines, plot


# ----- distributions ---------------------------------------------------------------
# name: (discrete, formula, how to read the boxes, scipy distribution)
def make_distribution(name, t):
    from scipy import stats
    if name == "Binomial":
        n, p = read_count(t["n"], "n", None, 1, 100000), read_probability(t["p"], "p")
        return True, stats.binom(n, p), ["P(X = k) = nCk·p^k·(1 - p)^(n - k)",
                                         "Mean = n·p", "Variance = n·p·(1 - p)"]
    if name == "Poisson":
        m = read_between(t["λ"], "λ", 0, 1e6)
        return True, stats.poisson(m), ["P(X = k) = λ^k·e^(-λ) / k!", "Mean = λ", "Variance = λ"]
    if name == "Geometric":
        p = read_num(t["p"], "p")
        if not 0 < p <= 1:
            raise UserError("p must be greater than 0 and not greater than 1.")
        return True, stats.geom(p), ["P(X = k) = (1 - p)^(k - 1)·p", "Mean = 1/p",
                                     "Variance = (1 - p)/p²"]
    if name == "Hypergeometric":
        N = read_count(t["N"], "N", None, 1, 100000)
        K, n = read_count(t["K"], "K", None, 0, N), read_count(t["n"], "n", None, 0, N)
        return True, stats.hypergeom(N, K, n), ["P(X = k) = KCk·(N-K)C(n-k) / NCn",
                                                "Mean = n·K/N"]
    if name == "Uniform":
        c, d = read_num(t["c"], "c"), read_num(t["d"], "d")
        if c >= d:
            raise UserError("c must be smaller than d.")
        return False, stats.uniform(c, d - c), ["f(x) = 1/(d - c) from c to d",
                                                "Mean = (c + d)/2", "Variance = (d - c)²/12"]
    if name == "Normal":
        m, s = read_num(t["μ"], "μ"), read_between(t["σ"], "σ", 0, np.inf)
        return False, stats.norm(m, s), ["f(x) = e^(-(x - μ)²/(2σ²)) / (σ·√(2π))",
                                         "Mean = μ", "Variance = σ²"]
    if name == "Exponential":
        m = read_between(t["λ"], "λ", 0, np.inf)
        return False, stats.expon(0, 1 / m), ["f(x) = λ·e^(-λ·x),  x ≥ 0", "Mean = 1/λ",
                                              "Variance = 1/λ²"]
    if name == "Student t":
        return False, stats.t(read_between(t["df"], "Degrees of freedom", 0, 1e9)), [
            "A normal curve with wider tails, for small samples"]
    if name == "Chi-square":
        return False, stats.chi2(read_between(t["df"], "Degrees of freedom", 0, 1e9)), [
            "The sum of squares of standard normal values", "Mean = df", "Variance = 2·df"]
    return False, stats.f(read_between(t["d1"], "d1", 0, 1e9),
                          read_between(t["d2"], "d2", 0, 1e9)), [
        "The ratio of two variances"]


def st_distribution(name):
    def solve(t):
        discrete, X, lines = make_distribution(name, t)
        a = read_num(t["a"], "a") if t["a"].strip() else -np.inf
        b = read_num(t["b"], "b") if t["b"].strip() else np.inf
        if a > b:
            raise UserError("'From a' must not be greater than 'to b'.")
        mean, var = (float(v) for v in X.stats())
        known = lambda v: number(v) if np.isfinite(v) else "does not exist"
        lines = lines + ["", f"Mean = {known(mean)}", f"Variance = {known(var)}",
                         f"Standard deviation = {known(np.sqrt(var))}", ""]
        if a == b and discrete:
            p, text = float(X.pmf(a)), f"P(X = {number(a)})"
        else:
            first = np.ceil(a) - 1 if discrete and np.isfinite(a) else a
            last = np.floor(b) if discrete and np.isfinite(b) else b
            # in the right tail 1 - cdf loses digits, so sf is used there
            p = float(X.sf(first) - X.sf(last)) if X.cdf(first) > 0.5 else \
                float(X.cdf(last) - X.cdf(first))
            text = f"P({number(a)} ≤ X ≤ {number(b)})" if np.isfinite([a, b]).all() else \
                f"P(X ≤ {number(b)})" if np.isfinite(b) else \
                f"P(X ≥ {number(a)})" if np.isfinite(a) else "P(any value)"
        if name == "Normal":
            m, s = mean, np.sqrt(var)
            for v, tag in ((a, "a"), (b, "b")):
                if np.isfinite(v):
                    lines += [f"z = ({tag} - μ)/σ = ({number(v)} - {signed(m)})/{number(s)}",
                              f"  = {number((v - m) / s)},   Φ(z) = {number(X.cdf(v))}"]
            lines.append("")
        low, high = (float(v) for v in X.support())
        if discrete:
            k0, k1 = max(low, np.ceil(a)), min(high, np.floor(b))
            if 1 < k1 - k0 + 1 <= 12:
                ks = np.arange(k0, k1 + 1)
                lines += table(["k", "P(X = k)"], [[int(k), float(X.pmf(k))] for k in ks]) + [""]
        lines += [f"{text} = {number(p, 0) if p else '0'}", f"  = {100 * p:.5g}%"]
        if 0 < p < 1:
            lines.append(f"The opposite probability = {number(1 - p)}")

        def plot(fig):
            ax = plain_axes(fig, "k" if discrete else "x",
                            "P(X = k)" if discrete else "Density f(x)",
                            f"{name} distribution:  {text} = {p:.5g}")
            u, v = (float(q) for q in X.ppf([0.0005, 0.9995]))
            if name == "F":
                v = float(X.ppf(0.99))
            u, v = (max(u, low), min(v, high))
            for q in (a, b):                    # keep the limits inside the picture
                if np.isfinite(q) and np.isfinite(mean) and abs(q - mean) < 3 * max(v - u, 1):
                    u, v = min(u, q), max(v, q)
            if discrete:
                ks = np.unique(np.round(np.linspace(np.floor(u), np.ceil(v),
                                                    int(min(400, np.ceil(v) - np.floor(u) + 1)))))
                inside = (ks >= a) & (ks <= b)
                ax.bar(ks, X.pmf(ks), alpha=0.75,
                       color=[INK.RED if q else INK.BLUE for q in inside],
                       width=0.85 * (ks[1] - ks[0] if len(ks) > 1 else 1))
            else:
                pad = 0.05 * (v - u)
                xs = np.linspace(u - pad, v + pad, 1500)
                ys = X.pdf(xs)
                ax.plot(xs, ys, color=INK.BLUE, lw=2)
                ax.fill_between(xs, 0, np.where(np.isfinite(ys), ys, 0),
                                where=(xs >= a) & (xs <= b), color=INK.RED, alpha=0.35)
                top = np.nanmax(ys[np.isfinite(ys)])
                ax.set_ylim(0, 1.08 * min(top, 4 * np.nanmedian(ys) + 1 if top > 20 else top))
        return lines, plot
    return solve


def st_normal_value(t):
    from scipy.stats import norm
    m, s = read_num(t["μ"], "μ"), read_between(t["σ"], "σ", 0, np.inf)
    p = read_between(t["p"], "p", 0, 1)
    z = float(norm.ppf(p))
    x0, tail = m + z * s, float(norm.ppf((1 + p) / 2))
    lines = [f"Find x so that P(X ≤ x) = {number(p)}", "", "From the normal table:",
             f"z = {number(z)}", "x = μ + z·σ",
             f"  = {number(m)} + {signed(z)}·{number(s)}", f"  = {number(x0)}", "",
             f"The middle {100 * p:.5g}% of the values:", f"μ ± {number(tail)}·σ",
             f"from {number(m - tail * s)} to {number(m + tail * s)}"]

    def plot(fig):
        ax = plain_axes(fig, "x", "Density", f"P(X ≤ {x0:.5g}) = {p:.5g}")
        xs = np.linspace(min(m - 4 * s, x0), max(m + 4 * s, x0), 800)
        ax.plot(xs, norm.pdf(xs, m, s), color=INK.BLUE, lw=2)
        ax.fill_between(xs, 0, norm.pdf(xs, m, s), where=xs <= x0, color=INK.RED, alpha=0.35)
        ax.axvline(x0, color=INK.RED, ls="--"), ax.set_ylim(0)
    return lines, plot


# ----- samples and tests --------------------------------------------------------------
def decision(p, alpha):
    return ["", f"p-value = {p:.6g}", f"Compare with α = {number(alpha)}:"] + (
        ["p < α: reject H₀. The difference is significant."] if p < alpha else
        ["p ≥ α: do not reject H₀. There is not enough evidence."])


def spread(v, name="The data"):
    s = v.std(ddof=1)
    if s <= 1e-13 * max(1, np.abs(v).max()):
        raise UserError(f"{name}: all values are equal, so this method cannot be used.")
    return s


def tail_plot(X, value, alpha, two_sided, name):
    """The distribution under H₀, the rejection area and the computed value."""
    def plot(fig):
        ax = plain_axes(fig, name, "Density",
                        "Red area = α. H₀ is rejected if the line is inside it")
        cut = float(X.ppf(1 - alpha / 2 if two_sided else 1 - alpha))
        high = max(float(X.ppf(0.999)), abs(value) * 1.1, cut * 1.2)
        if not two_sided and high > 4 * cut and value < 2 * cut:
            high = 3 * cut
        xs = np.linspace(-high if two_sided else 1e-3 * high, high, 1200)
        ys = X.pdf(xs)
        ax.plot(xs, ys, color=INK.BLUE, lw=2)
        ax.fill_between(xs, 0, ys, where=xs >= cut, color=INK.RED, alpha=0.4)
        if two_sided:
            ax.fill_between(xs, 0, ys, where=xs <= -cut, color=INK.RED, alpha=0.4)
        ax.axvline(value, color=INK.GREEN, lw=2.5, label=f"{name} = {value:.5g}")
        ax.set_ylim(0, 1.08 * min(ys.max(), 3)), ax.legend(fontsize=9)
    return plot


def st_interval(t):
    from scipy import stats
    v, c = read_list(t["data"], "The data", 2), read_num(t["C"], "Confidence")
    c = c / 100 if c > 1 else c
    if not 0 < c < 1:
        raise UserError("The confidence must be between 0 and 100 (%), such as 95.")
    n, mean, s = len(v), v.mean(), spread(v)
    k = float(stats.t.ppf((1 + c) / 2, n - 1))
    e = k * s / np.sqrt(n)
    lines = [f"n = {n}", f"Mean = {number(mean)}", f"s = {number(s)}", "",
             "Rule: mean ± t·s/√n", f"t for {n - 1} degrees of freedom = {number(k)}",
             f"Margin of error = {number(k)}·{number(s)}/√{n}", f"  = {number(e)}", "",
             f"{100 * c:.5g}% confidence interval:", f"from {number(mean - e)}",
             f"to   {number(mean + e)}"]

    def plot(fig):
        ax = plain_axes(fig, "Value", "", "The data, the mean and its confidence interval")
        ax.plot(v, np.zeros(n), "o", color=INK.BLUE, alpha=0.6, label="Data")
        ax.errorbar(mean, 1, xerr=e, fmt="D", color=INK.RED, capsize=8, lw=2.5,
                    label=f"Mean ± {e:.4g}")
        ax.set(ylim=(-1, 2), yticks=[]), ax.legend(fontsize=9)
    return lines, plot


def st_t_one(t):
    from scipy import stats
    v, m0, alpha = read_list(t["data"], "The data", 2), read_num(t["μ"], "μ"), read_between(t["α"], "α", 0, 1)
    n, mean, s = len(v), v.mean(), spread(v)
    value = (mean - m0) / (s / np.sqrt(n))
    p = 2 * float(stats.t.sf(abs(value), n - 1))
    return [f"H₀: the real mean is {number(m0)}", f"H₁: the real mean is not {number(m0)}", "",
            f"n = {n}", f"Mean = {number(mean)}", f"s = {number(s)}", "",
            "t = (mean - μ) / (s/√n)",
            f"  = ({number(mean)} - {signed(m0)}) / ({number(s)}/√{n})", f"  = {number(value)}",
            f"Degrees of freedom = {n - 1}"] + decision(p, alpha), \
        tail_plot(stats.t(n - 1), value, alpha, True, "t")


def st_t_two(t):
    from scipy import stats
    a, b = read_list(t["data"], "Data 1", 2), read_list(t["data2"], "Data 2", 2)
    alpha = read_between(t["α"], "α", 0, 1)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb == 0:
        raise UserError("All values are equal inside both groups, so this test cannot be used.")
    value = (a.mean() - b.mean()) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = 2 * float(stats.t.sf(abs(value), df))
    return ["H₀: both groups have the same mean", "(Welch test: the variances may differ)", ""] \
        + table(["", "n", "mean", "s"], [["Data 1", len(a), a.mean(), a.std(ddof=1)],
                                         ["Data 2", len(b), b.mean(), b.std(ddof=1)]]) \
        + ["", "t = (mean₁ - mean₂) / √(s₁²/n₁ + s₂²/n₂)",
           f"  = {number(a.mean() - b.mean())} / {number(np.sqrt(va + vb))}",
           f"  = {number(value)}", f"Degrees of freedom = {number(df)}"] + decision(p, alpha), \
        tail_plot(stats.t(df), value, alpha, True, "t")


def st_proportion(t):
    from scipy import stats
    n = read_count(t["n"], "n", None, 1, 10 ** 9)
    k, p0, alpha = read_count(t["k"], "k", None, 0, n), read_between(t["p"], "p₀", 0, 1), \
        read_between(t["α"], "α", 0, 1)
    ph, z = k / n, float(stats.norm.ppf(1 - alpha / 2))
    e = z * np.sqrt(ph * (1 - ph) / n)
    value = (ph - p0) / np.sqrt(p0 * (1 - p0) / n)
    lines = [f"Sample proportion = {k}/{n} = {number(ph)}", "",
             f"{100 * (1 - alpha):.5g}% confidence interval:", "p ± z·√(p·(1 - p)/n)",
             f"from {number(max(0, ph - e))}", f"to   {number(min(1, ph + e))}", "",
             f"H₀: the real proportion is {number(p0)}", "z = (p - p₀) / √(p₀·(1 - p₀)/n)",
             f"  = {number(value)}"]
    if n * p0 < 5 or n * (1 - p0) < 5:
        lines += ["", "Careful: n is small, so the normal curve is not exact here."]
    return lines + decision(2 * float(stats.norm.sf(abs(value))), alpha), \
        tail_plot(stats.norm(), value, alpha, True, "z")


def st_fit(t):
    from scipy import stats
    seen, alpha = read_list(t["data"], "Observed", 2), read_between(t["α"], "α", 0, 1)
    wanted = read_list(t["data2"], "Expected", 2) if t["data2"].strip() else \
        np.full(len(seen), seen.mean())
    same_length(seen, wanted)
    if (wanted <= 0).any() or (seen < 0).any():
        raise UserError("Counts must not be negative, and expected counts must be positive.")
    lines = ["H₀: the observed counts follow the expected ones", ""]
    if abs(wanted.sum() - seen.sum()) > 1e-6 * seen.sum():
        wanted = wanted * seen.sum() / wanted.sum()
        lines += ["The expected numbers were scaled to the same total.", ""]
    parts = (seen - wanted) ** 2 / wanted
    value, df = parts.sum(), len(seen) - 1
    lines += table(["observed", "expected", "(O-E)²/E"], [list(r) for r in
                                                          zip(seen, wanted, parts)])
    lines += ["", "χ² = Σ (O - E)²/E", f"  = {number(value)}", f"Degrees of freedom = {df}"]
    return lines + decision(float(stats.chi2.sf(value, df)), alpha), \
        tail_plot(stats.chi2(df), value, alpha, False, "χ²")


def st_independent(t):
    from scipy import stats
    alpha, rows = read_between(t["α"], "α", 0, 1), read_groups(t["data"])
    if len({len(r) for r in rows}) > 1:
        raise UserError("Every row of the table needs the same number of values.")
    seen = np.array(rows)
    if (seen < 0).any() or (seen.sum(0) == 0).any() or (seen.sum(1) == 0).any():
        raise UserError("Counts must not be negative, and no row or column may be all zero.")
    wanted = np.outer(seen.sum(1), seen.sum(0)) / seen.sum()
    value, df = ((seen - wanted) ** 2 / wanted).sum(), (seen.shape[0] - 1) * (seen.shape[1] - 1)
    lines = ["H₀: the rows and the columns are independent", "", "Observed:"]
    lines += table([f"c{k + 1}" for k in range(seen.shape[1])], [list(r) for r in seen])
    lines += ["", "Expected = row total · column total / total:"]
    lines += table([f"c{k + 1}" for k in range(seen.shape[1])], [list(r) for r in wanted], 5)
    lines += ["", "χ² = Σ (O - E)²/E", f"  = {number(value)}",
              f"Degrees of freedom = ({seen.shape[0]} - 1)·({seen.shape[1]} - 1) = {df}"]
    if (wanted < 5).any():
        lines.append("Careful: some expected counts are below 5.")
    return lines + decision(float(stats.chi2.sf(value, df)), alpha), \
        tail_plot(stats.chi2(df), value, alpha, False, "χ²")


def st_anova(t):
    from scipy import stats
    alpha, groups = read_between(t["α"], "α", 0, 1), read_groups(t["data"])
    every = np.concatenate(groups)
    between = sum(len(g) * (g.mean() - every.mean()) ** 2 for g in groups)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    d1, d2 = len(groups) - 1, len(every) - len(groups)
    if within <= 1e-24 * max(1, (every ** 2).sum()):
        raise UserError("All values are equal inside every group, so this test cannot be used.")
    value = between / d1 / (within / d2)
    lines = ["H₀: all the groups have the same mean", ""]
    lines += table(["group", "n", "mean", "s"], [[k, len(g), g.mean(), g.std(ddof=1)]
                                                 for k, g in enumerate(groups, 1)])
    lines += ["", f"Between groups: SSB = {number(between)}", f"  MSB = SSB/{d1}"
              f" = {number(between / d1)}", f"Within groups: SSW = {number(within)}",
              f"  MSW = SSW/{d2} = {number(within / d2)}", "", "F = MSB / MSW",
              f"  = {number(value)}"]

    def plot(fig):
        ax = plain_axes(fig, "Group", "Value", "The groups. The short line is the mean of each one")
        for k, g in enumerate(groups, 1):
            ax.plot(np.full(len(g), k), g, "o", color=INK.BLUE, alpha=0.6)
            ax.plot([k - 0.25, k + 0.25], [g.mean()] * 2, color=INK.RED, lw=3)
        ax.set_xticks(range(1, len(groups) + 1))
    return lines + decision(float(stats.f.sf(value, d1, d2)), alpha), plot


DATA = ("data", "Data (spaces between the numbers)", "4 8 6 5 3 7 8 9 5 8")
ALPHA = ("α", "Significance level", "0.05")
RANGE = lambda a, b: [("a", "From a (or empty)", a), ("b", "To b (or empty)", b)]
STATISTICS = {
    "Data": {
        "Describe data: mean, median, deviation": ([DATA], st_describe),
        "Frequency table": ([DATA], st_frequency),
        "Linear regression and correlation": (
            [("data", "x values", "1 2 3 4 5 6"), ("data2", "y values", "2.1 3.9 6.2 7.8 10.1 12"),
             ("x", "Predict y at (or empty)", "8")], st_regression)},
    "Probability": {
        "Permutations and combinations": ([("n", "All things", "10"), ("r", "Chosen", "3")],
                                          st_counting),
        "Two events: and, or, given": (
            [("A", "P(A)", "0.5"), ("B", "P(B)", "0.4"), ("AB", "P(A and B)", "0.2")], st_events),
        "Bayes' theorem": ([("A", "P(A)", "0.01"), ("p", "P(B given A)", "0.95"),
                            ("q", "P(B given not A)", "0.05")], st_bayes),
        "Expected value and variance": (
            [("data", "Values x", "1 2 3 4 5 6"),
             ("data2", "Their probabilities", "1/6 1/6 1/6 1/6 1/6 1/6")], st_expected)},
    "Distributions": {
        "Binomial distribution": ([("n", "Trials", "10"), ("p", "Success chance", "0.5"),
                                   *RANGE("4", "6")], st_distribution("Binomial")),
        "Poisson distribution": ([("λ", "Mean rate", "3"), *RANGE("", "2")],
                                 st_distribution("Poisson")),
        "Geometric distribution": ([("p", "Success chance", "0.2"), *RANGE("", "3")],
                                   st_distribution("Geometric")),
        "Hypergeometric distribution": (
            [("N", "All items", "52"), ("K", "Good items", "13"), ("n", "Drawn", "5"),
             *RANGE("2", "")], st_distribution("Hypergeometric")),
        "Uniform distribution": ([("c", "Smallest value", "0"), ("d", "Largest value", "10"),
                                  *RANGE("2", "5")], st_distribution("Uniform")),
        "Normal distribution": ([("μ", "Mean", "100"), ("σ", "Standard deviation", "15"),
                                 *RANGE("85", "115")], st_distribution("Normal")),
        "Normal: the value for a probability": (
            [("μ", "Mean", "0"), ("σ", "Standard deviation", "1"), ("p", "P(X ≤ x)", "0.95")],
            st_normal_value),
        "Exponential distribution": ([("λ", "Rate", "0.5"), *RANGE("", "2")],
                                     st_distribution("Exponential")),
        "Student t distribution": ([("df", "Degrees of freedom", "9"),
                                    *RANGE("-2.262", "2.262")], st_distribution("Student t")),
        "Chi-square distribution": ([("df", "Degrees of freedom", "4"), *RANGE("9.488", "")],
                                    st_distribution("Chi-square")),
        "F distribution": ([("d1", "Upper df", "3"), ("d2", "Lower df", "20"),
                            *RANGE("3.098", "")], st_distribution("F"))},
    "Samples and tests": {
        "Confidence interval of a mean": ([DATA, ("C", "Confidence (%)", "95")], st_interval),
        "t-test: one sample": ([DATA, ("μ", "Mean to test", "5"), ALPHA], st_t_one),
        "t-test: two samples": (
            [("data", "Data 1", "5.1 4.9 6.2 5.8 6.0"), ("data2", "Data 2", "6.8 7.1 6.5 7.4 6.9"),
             ALPHA], st_t_two),
        "Proportion: interval and z-test": (
            [("n", "Sample size", "200"), ("k", "Successes", "118"),
             ("p", "p₀ to test", "0.5"), ALPHA], st_proportion),
        "Chi-square test: expected counts": (
            [("data", "Observed counts", "18 22 16 25 12 27"),
             ("data2", "Expected (empty = all equal)", ""), ALPHA], st_fit),
        "Chi-square test: independence": (
            [("data", "Table: rows with ; between them", "30 10; 20 40"), ALPHA],
            st_independent),
        "ANOVA: several groups": (
            [("data", "Groups with ; between them", "4 5 6 5; 7 8 6 7; 5 9 8 10"), ALPHA],
            st_anova)},
}
