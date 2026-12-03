"""Method-comparison figure: loop positions found against false-positive rate for three methods.

Reads `derived/method_comparison.npz` (written by `derive_method_comparison.py`) and nothing else.
Single column, one panel (no panel letter): loop positions (of 32) found on more than 90 % of
breaths against the worst-position false-positive rate, one line per method through its thresholds
k (the threshold is k times that method's own rest standard deviation), k written beside each point.

Lines are grouped by (method, variant) in table order. A method's first variant is drawn filled and
solid; a further variant (a second interface-tracker threshold T) is drawn hollow and dashed and
both legend entries then carry the variant name. The table's method name "Edge" is drawn as
"Interface" (`NAMES`).

The per-breath onset rows of the table (displacement at detection and delay after the logged
departure, including the interface rows scored from the first image, "as published") are not drawn;
they are numbers for the text. The region entries do not depend on the zero of the interface track,
so there is no as-published version of this figure.

The speckle entries depend on the departure rule through the re-zero instant of its track. With
`VPETS_PAPER_OLD_DEPARTURE=1` the script reads `method_comparison_old_departure.npz` (departure
from the distance to home, written by the derive script under the same variable) and writes
`method_comparison_old_departure` instead.

    ~/.venvs/vpets_in_vitro/bin/python fig_method_comparison.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

import paper_style as ps

FIG_W_IN     = ps.SINGLE_W_IN           # in
FIG_H_IN     = 3.0                      # in
LEFT_IN      = 0.52                     # in, left margin
RIGHT_IN     = 0.10                     # in, right margin
BOTTOM_IN    = 0.46                     # in, bottom margin
TOP_IN       = 0.08                     # in, top margin
OLD_DEPARTURE_ENV = "VPETS_PAPER_OLD_DEPARTURE"   # set to 1 to draw the table derived with the earlier departure rule
ANNOT_PT     = 8                        # pt, k annotations

FALSE_LIM    = (0.008, 200.0)           # %, x range
FOUND_LIM    = (-1.5, 34.5)             # -, y range

COLORS       = {"VPETS": ps.C_VPETS, "Edge": ps.C_EDGE, "Speckle": ps.C_SPECKLE}
MARKERS      = {"VPETS": "o", "Edge": "s", "Speckle": "^"}
NAMES        = {"VPETS": "VPETS", "Edge": "Interface", "Speckle": "Speckle"}   # table method name -> name drawn
# offset of each k annotation, points: {(method, variant rank): {k: (dx, dy, ha, va)}}, None = default
K_OFFSET     = {("VPETS", 0):   {None: (4, -3, "left", "top")},
                ("Edge", 0):    {None: (-5, 1, "right", "center"), 3: (0, -5, "center", "top")},
                ("Edge", 1):    {None: (5, 0, "left", "center"), 3: (9, -4, "left", "center")},
                ("Speckle", 0): {None: (-1, 4, "right", "bottom"), 3: (-5, 0, "right", "center")}}


def plain(x: float, _pos: int = 0) -> str:
    """Tick label as a plain number (0.1, 1, 10) instead of a power of ten."""
    return "%g" % x


def groups(method: np.ndarray, variant: np.ndarray) -> list:
    """Line groups in table order.

    :param method: (n,) method name per entry.
    :param variant: (n,) variant name per entry.
    :returns: list of (method, variant, indices (m,), is_first_variant_of_method).
    """
    out, seen = [], []
    for m, v in zip(method, variant):
        if (m, v) not in [(a, b) for a, b, _, _ in out]:
            out.append((m, v, np.flatnonzero((method == m) & (variant == v)), m not in seen))
            seen.append(m)
    return out


def fig_method_comparison(z: dict) -> plt.Figure:
    """Draw the panel.

    :param z: contents of `method_comparison.npz` (the `reg_*` entries and `n_regions` are used).
    :returns: the figure, at final printed size.
    """
    w, h = FIG_W_IN, FIG_H_IN
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([LEFT_IN / w, BOTTOM_IN / h, (w - LEFT_IN - RIGHT_IN) / w, (h - BOTTOM_IN - TOP_IN) / h])

    # one line per (method, variant) through its thresholds
    grp = groups(z["reg_method"], z["reg_variant"])
    multi = {m for m, _, _, first in grp if not first}
    rank = {}
    for m, v, idx, first in grp:
        col = COLORS[m]
        rank[m] = rank.get(m, -1) + 1
        off = K_OFFSET[(m, rank[m])]
        x = 100.0 * z["reg_false_frac"][idx]                      # (n_k,) %
        clipped = x < FALSE_LIM[0] * 1.3
        x = np.where(clipped, FALSE_LIM[0] * 1.3, x)
        f = z["reg_found"][idx]                                   # (n_k,)
        name = NAMES[m] if m not in multi else "%s, %s" % (NAMES[m], v)
        ax.plot(x, f, MARKERS[m], color=col, mfc=col if first else "white", mew=0.8, ms=ps.MARKER_PT,
                ls="-" if first else "--", label=name)
        # a zero or off-axis rate is drawn at the axis minimum as a left-pointing marker
        ax.plot(x[clipped], f[clipped], "<", color=col, ms=ps.MARKER_PT, ls="none")
        for j, (xx, ff, k) in enumerate(zip(x, f, z["reg_k"][idx])):
            dx, dy, ha, va = off.get(int(k), off[None])
            ax.annotate(("k = %d" if j == 0 and m == z["reg_method"][0] else "%d") % k, (xx, ff), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=ANNOT_PT, color=col)
    ax.set_xscale("log")
    ax.set_xlim(*FALSE_LIM)
    ax.set_ylim(*FOUND_LIM)
    ax.set_xticks([0.01, 0.1, 1, 10, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(plain))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(np.arange(0, 33, 8))
    ax.set_xlabel("False-positive rate, worst position (%)")
    ax.set_ylabel("Loop positions found (of %d)" % int(z["n_regions"]))
    ax.legend(loc="upper left", handlelength=1.8, labelspacing=0.3)
    return fig


def main() -> None:
    """Build and save the figure (PNG at 600 dpi and PDF)."""
    ps.apply()
    name = "method_comparison" + ("_old_departure" if os.environ.get(OLD_DEPARTURE_ENV, "") == "1" else "")
    ps.save(fig_method_comparison(dict(np.load(ps.derived(name + ".npz")))), name)


if __name__ == "__main__":
    main()
