"""Method-comparison figure: onset of a breath and loop positions for VPETS, edge and speckle tracking.

Reads `derived/method_comparison.npz` (written by `derive_method_comparison.py`) and nothing else.
Double column, three panels: (a) logged 3-D displacement at onset detection, (b) delay after the
logged departure, both one row per method and threshold with the median as a marker and a bar from
the 25th to the 75th percentile over breaths; (c) loop positions found on more than 90 % of breaths
against the worst-region false-match rate, one line per method through its thresholds k.

Rows and lines are grouped by (method, variant) in table order. A method's first variant is drawn
filled and solid; a further variant (a second edge-tracker threshold T) is drawn hollow and dashed
and the group label then carries the variant name.

The table holds every edge variant twice: scored on dz_i measured from its mean over the rest frames
(drawn by default, `method_comparison`), and as published, from the first image (variant name with
`PUBLISHED_SUFFIX`). Setting the environment variable `VPETS_PAPER_AS_PUBLISHED=1` also writes
`method_comparison_as_published`, which differs only in the edge rows of (a) and (b).

The delay in (b) is measured from the logged departure: the last rise through 0.05 mm of the logged
distance from that rest's own median position. With `VPETS_PAPER_OLD_DEPARTURE=1` the script reads
`method_comparison_old_departure.npz` (departure from the distance to home, written by the derive
script under the same variable) and writes `method_comparison_old_departure` instead.

    ~/.venvs/vpets_in_vitro/bin/python fig_method_comparison.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

import paper_style as ps

FIG_H_IN     = 3.5                      # in, figure height
LEFT_IN      = 1.24                     # in, left margin holding the row labels
PANEL_AB_IN  = 1.60                     # in, width of panels (a) and (b)
GAP_AB_IN    = 0.14                     # in, gap between (a) and (b)
GAP_BC_IN    = 0.60                     # in, gap between (b) and (c), holds the y label of (c)
PANEL_C_IN   = 1.82                     # in, width of panel (c)
BOTTOM_IN    = 0.62                     # in, bottom margin
TOP_IN       = 0.22                     # in, top margin
GROUP_GAP    = 0.6                      # rows, extra space between method groups
GROUP_LBL_IN = 1.02                     # in, distance of the rotated method label left of panel (a)
ROW_MARKER_PT = 3.5                     # pt, median markers of (a) and (b)
PUBLISHED_SUFFIX = ", as published"      # variant suffix of the as-published edge rows in the table
PUBLISHED_ENV = "VPETS_PAPER_AS_PUBLISHED"   # set to 1 to also write the as-published figure
OLD_DEPARTURE_ENV = "VPETS_PAPER_OLD_DEPARTURE"   # set to 1 to draw the table derived with the earlier departure rule
ANNOT_PT     = 7                        # pt, k annotations in (c)

DISP_LIM_MM  = (0.02, 20.0)             # mm, x range of (a)
DELAY_LIM_MS = (-260.0, 960.0)          # ms, x range of (b)
FALSE_LIM    = (0.008, 200.0)           # %, x range of (c)
FOUND_LIM    = (-1.5, 34.0)             # -, y range of (c)

COLORS       = {"VPETS": ps.C_VPETS, "Edge": ps.C_EDGE, "Speckle": ps.C_SPECKLE}
MARKERS      = {"VPETS": "o", "Edge": "s", "Speckle": "^"}
# offset of each k annotation in (c), points: {(method, variant rank): {k: (dx, dy, ha, va)}}, None = default
K_OFFSET     = {("VPETS", 0):   {None: (3, -3, "left", "top")},
                ("Edge", 0):    {None: (-4, 2, "right", "bottom"), 3: (0, -4, "center", "top")},
                ("Edge", 1):    {None: (4, 0, "left", "center")},
                ("Speckle", 0): {None: (-1, 4, "right", "bottom"), 3: (-4, 0, "right", "center")}}


def plain(x: float, _pos: int = 0) -> str:
    """Tick label as a plain number (0.1, 1, 10) instead of a power of ten."""
    return "%g" % x


def groups(method: np.ndarray, variant: np.ndarray) -> list:
    """Row groups in table order.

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


def fig_method_comparison(z: dict, as_published: bool = False) -> plt.Figure:
    """Draw the three panels.

    :param z: contents of `method_comparison.npz`.
    :param as_published: False draws the edge rows scored from the rest mean; True draws the rows
        scored from the first image instead.
    :returns: the figure, at final printed size.
    """
    w, h = ps.DOUBLE_W_IN, FIG_H_IN
    fig = plt.figure(figsize=(w, h))
    ax_h = (h - BOTTOM_IN - TOP_IN) / h
    x_b = LEFT_IN + PANEL_AB_IN + GAP_AB_IN
    x_c = x_b + PANEL_AB_IN + GAP_BC_IN
    ax_a = fig.add_axes([LEFT_IN / w, BOTTOM_IN / h, PANEL_AB_IN / w, ax_h])
    ax_b = fig.add_axes([x_b / w, BOTTOM_IN / h, PANEL_AB_IN / w, ax_h])
    ax_c = fig.add_axes([x_c / w, BOTTOM_IN / h, PANEL_C_IN / w, ax_h])

    # rows of (a) and (b): one y position per row, a gap between groups
    grp = groups(z["row_method"], z["row_variant"])
    names = [v for _, v, _, _ in grp]
    # a variant and its as-published twin share one set of rows: keep the one asked for
    grp = [g for g in grp if not ((g[1] + PUBLISHED_SUFFIX in names and as_published) or (g[1].endswith(PUBLISHED_SUFFIX) and not as_published))]
    grp = [(m, v, idx, v.replace(PUBLISHED_SUFFIX, "") == [g[1].replace(PUBLISHED_SUFFIX, "") for g in grp if g[0] == m][0]) for m, v, idx, _ in grp]
    multi = {m for m, _, _, first in grp if not first}
    shown = np.concatenate([idx for _, _, idx, _ in grp])
    y_row, y = np.full(len(z["row_label"]), np.nan), 0.0
    for m, v, idx, first in grp:
        y_row[idx] = y + np.arange(len(idx))                      # (m,)
        y += len(idx) + GROUP_GAP
        col, fill = COLORS[m], COLORS[m] if first else "white"
        for ax, q in ((ax_a, z["disp_q_mm"]), (ax_b, z["delay_q_ms"])):
            ax.hlines(y_row[idx], q[idx, 0], q[idx, 2], color=col, lw=ps.LINE_PT)
            ax.plot(q[idx, 1], y_row[idx], MARKERS[m], color=col, mfc=fill, mew=0.8, ms=ROW_MARKER_PT, ls="none")
        name = m if m not in multi else "%s\n%s" % (m, v.replace(PUBLISHED_SUFFIX, ""))
        ax_a.text(-GROUP_LBL_IN / PANEL_AB_IN, y_row[idx].mean(), name, transform=ax_a.get_yaxis_transform(), rotation=90,
                  ha="center", va="center", color=col, fontsize=ps.TICK_PT, fontweight="bold", linespacing=1.1)
    for ax in (ax_a, ax_b):
        ax.set_ylim(np.nanmax(y_row) + 0.6, -0.6)
        ax.set_yticks(y_row[shown])
        ax.tick_params(axis="y", length=0)
    ax_a.set_yticklabels(z["row_label"][shown])
    ax_b.set_yticklabels([])
    ax_a.set_xscale("log")
    ax_a.set_xlim(*DISP_LIM_MM)
    ax_a.xaxis.set_major_formatter(FuncFormatter(plain))
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel("Logged displacement\nat detection (mm)")
    ax_b.axvline(0.0, color=ps.C_THRESH, lw=0.6, ls="--", zorder=0)
    ax_b.set_xlim(*DELAY_LIM_MS)
    ax_b.set_xticks(np.arange(-200, 801, 200))
    ax_b.set_xlabel("Delay after\ndeparture (ms)")

    # (c): one line per method through its thresholds
    rank = {}
    for m, v, idx, first in groups(z["reg_method"], z["reg_variant"]):
        col = COLORS[m]
        rank[m] = rank.get(m, -1) + 1
        off = K_OFFSET[(m, rank[m])]
        x = 100.0 * z["reg_false_frac"][idx]                      # (n_k,) %
        clipped = x < FALSE_LIM[0] * 1.3
        x = np.where(clipped, FALSE_LIM[0] * 1.3, x)
        f = z["reg_found"][idx]                                   # (n_k,)
        name = m if m not in multi else "%s, %s" % (m, v)
        ax_c.plot(x, f, MARKERS[m], color=col, mfc=col if first else "white", mew=0.8, ms=ps.MARKER_PT,
                  ls="-" if first else "--", label=name)
        # a zero or off-axis rate is drawn at the axis minimum as a left-pointing marker
        ax_c.plot(x[clipped], f[clipped], "<", color=col, ms=ps.MARKER_PT, ls="none")
        for j, (xx, ff, k) in enumerate(zip(x, f, z["reg_k"][idx])):
            dx, dy, ha, va = off.get(int(k), off[None])
            ax_c.annotate(("k = %d" if j == 0 and m == z["reg_method"][0] else "%d") % k, (xx, ff), xytext=(dx, dy), textcoords="offset points",
                          ha=ha, va=va, fontsize=ANNOT_PT, color=col)
    ax_c.set_xscale("log")
    ax_c.set_xlim(*FALSE_LIM)
    ax_c.set_ylim(*FOUND_LIM)
    ax_c.set_xticks([0.01, 0.1, 1, 10, 100])
    ax_c.xaxis.set_major_formatter(FuncFormatter(plain))
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.set_yticks(np.arange(0, 33, 8))
    ax_c.set_xlabel("Worst-region false-match rate (%)")
    ax_c.set_ylabel("Loop positions found (of %d)" % int(z["n_regions"]))
    ax_c.legend(loc="upper left", handlelength=1.8, labelspacing=0.3)

    for ax, letter in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")):
        ps.panel_label(ax, letter)
    return fig


def main() -> None:
    ps.apply()
    name = "method_comparison" + ("_old_departure" if os.environ.get(OLD_DEPARTURE_ENV, "") == "1" else "")
    z = dict(np.load(ps.derived(name + ".npz")))
    ps.save(fig_method_comparison(z), name)
    if os.environ.get(PUBLISHED_ENV, "") == "1":
        ps.save(fig_method_comparison(z, as_published=True), name + "_as_published")


if __name__ == "__main__":
    main()
