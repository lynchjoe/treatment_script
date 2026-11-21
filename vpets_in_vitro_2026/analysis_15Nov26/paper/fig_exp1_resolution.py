"""Figure `exp1_resolution`: VPETS response to small offsets from home (experiment 1).

Reads only `derived/exp1_resolution.npz` (written by `derive_exp1_resolution.py`). Panels (a) axial
z and (b) lateral y: one through-home sweep each, every pulse as a dot, the binned median with its
25th to 75th percentile band, the two 3 SD thresholds, and a tick at the median threshold crossing
on each side of home (headline threshold, all rest pulses). Panels (c) lateral x and (d) rotation
about axial z: still holds, one point per hold (median, 25th to 75th percentile whisker over the
last 10 s), hollow at home and filled at an offset, with the same two thresholds from that run.
Offsets and angles are logged arm values in the element-table frame.

    ~/.venvs/vpets_in_vitro/bin/python fig_exp1_resolution.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

import paper_style

FIG_W_IN    = paper_style.DOUBLE_W_IN   # in
FIG_H_IN    = 4.6                       # in
DIST_LIM    = (0.004, 3.0)              # -, normalised-distance axis limits, all panels
X_TICK      = {"ax": 100, "ly": 300, "lx": 200, "rot": 0.1}   # um (deg for rot), major tick spacing
X_LIM       = {"lx": (-520, 520), "rot": (-0.36, 0.36)}       # um, deg: hold panels
X_LABEL     = {"ax": "Logged axial z offset (µm)", "ly": "Logged lateral y offset (µm)",
               "lx": "Logged lateral x offset (µm)", "rot": "Logged rotation about axial z (°)"}

DOT_PT      = 1.8                       # pt, dot diameter of individual pulses
DOT_ALPHA   = 0.55                      # -, dot opacity
BAND_ALPHA  = 0.25                      # -, opacity of the 25th-75th percentile band
TICK_SPAN   = 2.2                       # -, the crossing tick runs from thr / TICK_SPAN to thr x TICK_SPAN
TICK_PT     = 1.4                       # pt, line width of the crossing tick
HOLD_PT     = 3.2                       # pt, marker size of a hold
WHISKER_PT  = 0.7                       # pt, line width of a hold's whisker
PLAIN       = FuncFormatter(lambda v, _: "%g" % v)


def load_table() -> dict:
    """Read the derived table.

    :returns: dict of the arrays written by `derive_exp1_resolution.py`.
    """
    with np.load(paper_style.derived("exp1_resolution.npz")) as z:
        return {k: z[k] for k in z.files}


def draw_thresholds(ax: plt.Axes, thr: np.ndarray) -> None:
    """Draw the two 3 SD threshold lines.

    :param ax: the panel.
    :param thr: (2,) thresholds: all rest pulses, slip pulses excluded.
    """
    ax.axhline(thr[0], color=paper_style.C_THRESH, ls="--", lw=paper_style.LINE_PT, zorder=4)
    ax.axhline(thr[1], color=paper_style.C_THRESH_2, ls="--", lw=paper_style.LINE_PT, zorder=4)


def draw_sweep(ax: plt.Axes, tab: dict, key: str) -> None:
    """One sweep panel: pulses, binned median and band, thresholds, crossing ticks.

    :param ax: the panel.
    :param tab: derived table.
    :param key: panel prefix in the table, "ax" or "ly".
    """
    c, q = tab[key + "_bin_c"], tab[key + "_bin_q"]                # (n_bin,), (n_bin, 3)
    thr = tab[key + "_thr"]                                        # (2,)
    ax.plot(tab[key + "_d_um"], tab[key + "_dist"], ".", ms=DOT_PT, mew=0, color=paper_style.C_DOTS, alpha=DOT_ALPHA,
            rasterized=True, zorder=1)
    ax.fill_between(c, q[:, 0], q[:, 2], color=paper_style.C_VPETS, alpha=BAND_ALPHA, lw=0, zorder=2)
    ax.plot(c, q[:, 1], color=paper_style.C_VPETS, lw=paper_style.LINE_PT, zorder=3)
    draw_thresholds(ax, thr)
    for j, side in enumerate((-1, 1)):
        x = side * tab[key + "_cross"][0, j, 0]                    # median crossing of the headline threshold, um
        ax.plot([x, x], [thr[0] / TICK_SPAN, thr[0] * TICK_SPAN], color=paper_style.C_ARM, lw=TICK_PT, solid_capstyle="butt", zorder=5)
    half = c[-1] + 0.5 * (c[1] - c[0])
    ax.set_xlim(-half, half)


def draw_holds(ax: plt.Axes, tab: dict, key: str) -> None:
    """One still-hold panel: median and quartile whisker per hold, thresholds.

    :param ax: the panel.
    :param tab: derived table.
    :param key: panel prefix in the table, "lx" or "rot".
    """
    x, q = tab[key + "_offset"], tab[key + "_q"]                   # (n_hold,), (n_hold, 3)
    home = tab[key + "_level"] == 0                                # (n_hold,)
    draw_thresholds(ax, tab[key + "_thr"])
    for m, face, z in ((home, "white", 6), (~home, paper_style.C_VPETS, 7)):
        ax.errorbar(x[m], q[m, 1], yerr=(q[m, 1] - q[m, 0], q[m, 2] - q[m, 1]), fmt="o", ms=HOLD_PT, mfc=face,
                    mec=paper_style.C_VPETS, mew=0.7, ecolor=paper_style.C_VPETS, elinewidth=WHISKER_PT, capsize=0, zorder=z)
    ax.set_xlim(*X_LIM[key])


def legend_handles() -> list:
    """Handles of the shared legend, in reading order.

    :returns: list of artists with labels.
    """
    c = paper_style
    return [
        Line2D([], [], ls="", marker=".", ms=4, mew=0, color=c.C_DOTS, label="Individual pulses"),
        Line2D([], [], color=c.C_VPETS, lw=c.LINE_PT, label="Binned median"),
        Patch(facecolor=c.C_VPETS, alpha=BAND_ALPHA, lw=0, label="25th–75th percentile"),
        Line2D([], [], ls="", marker="|", ms=7, mew=TICK_PT, color=c.C_ARM, label="Median crossing"),
        Line2D([], [], ls="", marker="o", ms=HOLD_PT, mfc="white", mec=c.C_VPETS, mew=0.7, label="Hold at home"),
        Line2D([], [], ls="", marker="o", ms=HOLD_PT, mfc=c.C_VPETS, mec=c.C_VPETS, mew=0.7, label="Hold at offset"),
        Line2D([], [], color=c.C_THRESH, ls="--", lw=c.LINE_PT, label="3 SD, all rest pulses"),
        Line2D([], [], color=c.C_THRESH_2, ls="--", lw=c.LINE_PT, label="3 SD, slip pulses excluded"),
    ]


def plot(tab: dict) -> plt.Figure:
    """Draw the four-panel figure at final printed size.

    :param tab: derived table, see `derive_exp1_resolution.py`.
    :returns: the figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_IN, FIG_H_IN), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.10, top=0.86, wspace=0.13, hspace=0.42)
    for ax, key, letter in zip(axes.ravel(), ("ax", "ly", "lx", "rot"), "abcd"):
        (draw_sweep if key in ("ax", "ly") else draw_holds)(ax, tab, key)
        ax.set_yscale("log")
        ax.set_ylim(*DIST_LIM)
        ax.yaxis.set_major_formatter(PLAIN)
        ax.xaxis.set_major_locator(MultipleLocator(X_TICK[key]))
        ax.set_xlabel(X_LABEL[key])
        paper_style.panel_label(ax, "(%s)" % letter)
    for ax in axes[:, 0]:
        ax.set_ylabel(paper_style.DIST_LABEL)
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.535, 1.0), ncol=4, columnspacing=1.6, handletextpad=0.6)
    return fig


def main() -> None:
    """Build and save the figure."""
    paper_style.apply()
    paper_style.save(plot(load_table()), "exp1_resolution")


if __name__ == "__main__":
    main()
