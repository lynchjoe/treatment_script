"""Figure `exp1_resolution`: VPETS response to small offsets from home (experiment 1).

Reads only `derived/exp1_resolution.npz` (written by `derive_exp1_resolution.py`). All four panels
share one style: every pulse as a grey dot at its logged offset, a median line with its 25th to
75th percentile band, the threshold tau_3 of that run (rest mean + 3 rest SD over all rest pulses), and a tick where the
median crosses it on each side of home. Panels (a) axial z and (b) lateral
y are through-home sweeps: the line is the median in offset bins and the tick is the median
per-half-pass crossing. Panels (c) lateral x and (d) rotation about axial z are still holds: the
dots are the pulses of the last 10 s of each hold (thinned in the derive stage), the line joins
one group per commanded offset (its visits pooled; all home holds pooled at zero), and the tick is
where that line crosses the threshold, drawn only where the derive stage flags the crossing clean.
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
YLABEL_X    = 0.012                     # -, figure fraction, left edge of the y label shared by both rows
X_TICK      = {"ax": 100, "ly": 300, "lx": 200, "rot": 0.1}   # um (deg for rot), major tick spacing
X_LIM       = {"lx": (-520, 520), "rot": (-0.36, 0.36)}       # um, deg: hold panels
X_LABEL     = {"ax": "Logged axial z offset (µm)", "ly": "Logged lateral y offset (µm)",
               "lx": "Logged lateral x offset (µm)", "rot": "Logged rotation about axial z (°)"}

DOT_PT      = 1.8                       # pt, dot diameter of individual pulses
DOT_ALPHA   = 0.55                      # -, dot opacity
BAND_ALPHA  = 0.25                      # -, opacity of the 25th-75th percentile band
TICK_SPAN   = 2.2                       # -, the crossing tick runs from thr / TICK_SPAN to thr x TICK_SPAN
TICK_PT     = 1.4                       # pt, line width of the crossing tick
PLAIN       = FuncFormatter(lambda v, _: "%g" % v)


def load_table() -> dict:
    """Read the derived table.

    :returns: dict of the arrays written by `derive_exp1_resolution.py`.
    """
    with np.load(paper_style.derived("exp1_resolution.npz")) as z:
        return {k: z[k] for k in z.files}


def draw_panel(ax: plt.Axes, x: np.ndarray, dist: np.ndarray, c: np.ndarray, q: np.ndarray, thr: np.ndarray, cross: list) -> None:
    """One panel in the shared style: pulses, median line and band, thresholds, crossing ticks.

    :param ax: the panel.
    :param x: logged offset of each pulse, (n_pls,).
    :param dist: normalised distance of each pulse, (n_pls,).
    :param c: positions of the median line's nodes (bin centres or hold groups), (n_node,).
    :param q: 25th / 50th / 75th percentile at the nodes, (n_node, 3).
    :param thr: (2,) thresholds from the table; only thr[0], tau_3 over all rest pulses, is drawn.
    :param cross: signed positions of the crossing ticks on tau_3.
    """
    ax.plot(x, dist, ".", ms=DOT_PT, mew=0, color=paper_style.C_DOTS, alpha=DOT_ALPHA, rasterized=True, zorder=1)
    ax.fill_between(c, q[:, 0], q[:, 2], color=paper_style.C_VPETS, alpha=BAND_ALPHA, lw=0, zorder=2)
    ax.plot(c, q[:, 1], color=paper_style.C_VPETS, lw=paper_style.LINE_PT, zorder=3)
    ax.axhline(thr[0], color=paper_style.C_THRESH, ls="--", lw=paper_style.LINE_PT, zorder=4)
    for xc in cross:
        ax.plot([xc, xc], [thr[0] / TICK_SPAN, thr[0] * TICK_SPAN], color=paper_style.C_ARM, lw=TICK_PT, solid_capstyle="butt", zorder=5)


def draw_sweep(ax: plt.Axes, tab: dict, key: str) -> None:
    """One sweep panel: binned median, ticks at the median per-half-pass crossing.

    :param ax: the panel.
    :param tab: derived table.
    :param key: panel prefix in the table, "ax" or "ly".
    """
    c = tab[key + "_bin_c"]                                        # (n_bin,)
    cross = [side * tab[key + "_cross"][0, j, 0] for j, side in enumerate((-1, 1))]   # um, headline threshold
    draw_panel(ax, tab[key + "_d_um"], tab[key + "_dist"], c, tab[key + "_bin_q"], tab[key + "_thr"], cross)
    half = c[-1] + 0.5 * (c[1] - c[0])
    ax.set_xlim(-half, half)


def draw_holds(ax: plt.Axes, tab: dict, key: str) -> None:
    """One still-hold panel: median line through the pooled groups, ticks at its clean crossings.

    The tick uses the crossing interpolated on the log distance axis, which is where the drawn
    line (straight between groups on a log axis) meets the threshold.

    :param ax: the panel.
    :param tab: derived table.
    :param key: panel prefix in the table, "lx" or "rot".
    """
    cross = [side * tab[key + "_cross"][j, 0] for j, side in enumerate((-1, 1)) if tab[key + "_cross_clean"][j]]
    draw_panel(ax, tab[key + "_pulse_x"], tab[key + "_pulse_dist"], tab[key + "_grp_x"], tab[key + "_grp_q"], tab[key + "_thr"], cross)
    ax.set_xlim(*X_LIM[key])


def legend_handles() -> list:
    """Handles of the shared legend, in reading order.

    :returns: list of artists with labels.
    """
    c = paper_style
    return [
        Line2D([], [], ls="", marker=".", ms=4, mew=0, color=c.C_DOTS, label="Individual pulses"),
        Line2D([], [], color=c.C_VPETS, lw=c.LINE_PT, label="Median"),
        Patch(facecolor=c.C_VPETS, alpha=BAND_ALPHA, lw=0, label="25th–75th percentile"),
        Line2D([], [], ls="", marker="|", ms=7, mew=TICK_PT, color=c.C_ARM, label=r"Crossing of $\tau_3$"),
        Line2D([], [], color=c.C_THRESH, ls="--", lw=c.LINE_PT, label=r"$\tau_3$"),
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
    # one y label for both rows: the label is longer than one panel is tall
    fig.text(YLABEL_X, 0.5 * (axes[1, 0].get_position().y0 + axes[0, 0].get_position().y1), paper_style.DIST_LABEL,
             rotation=90, ha="left", va="center", fontsize=paper_style.LABEL_PT)
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.535, 1.0), ncol=5, columnspacing=1.6, handletextpad=0.6)
    return fig


def main() -> None:
    """Build and save the figure."""
    paper_style.apply()
    paper_style.save(plot(load_table()), "exp1_resolution")


if __name__ == "__main__":
    main()
