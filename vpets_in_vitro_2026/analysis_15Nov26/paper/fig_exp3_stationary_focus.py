"""Figure `exp3_stationary_focus`: tilt about the focus, VPETS against speckle tracking (experiment 3).

Reads only `derived/exp3_stationary_focus.npz` (written by `derive_exp3_stationary_focus.py`). Left
column, the whole motion phase: (a) logged tilt, (b) VPETS normalised distance with the 10 SD
threshold, (c) displacement magnitude: the logged fiducial displacement from home and the
displacement reported by the speckle tracker (layout 4 x 7). Right column (d)-(f): the same three
quantities over the first seconds of the spiral out, with a thin vertical line at each method's
detection instant (VPETS at 10 SD, speckle tracker at k = 5), in that method's colour. The
grey band in the left column marks the stretch shown on the right. Time is on the arm clock, from
the start of the motion trajectory.

    ~/.venvs/vpets_in_vitro/bin/python fig_exp3_stationary_focus.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

import paper_style

FIG_W_IN    = paper_style.DOUBLE_W_IN   # in
FIG_H_IN    = 4.4                       # in
T_FULL_S    = (0.0, 70.2)               # s, left column
T_ZOOM_S    = (0.0, 2.4)                # s, right column
DIST_LIM    = (0.004, 8.0)              # -, normalised-distance axis limits
DISP_LIM_MM = (0.002, 5.0)              # mm, displacement axis limits
TILT_LIM    = {"full": (0.0, 1.15), "zoom": (0.0, 0.42)}   # deg

TRACE_PT    = 0.6                       # pt, 100 Hz traces over the whole run
DET_PT      = 0.7                       # pt, detection lines
ARM_PT      = 0.4                       # pt, 125 Hz logged fiducial trace over the whole run
SPAN_ALPHA  = 0.35                      # -, opacity of the band marking the zoomed stretch
PLAIN       = FuncFormatter(lambda v, _: "%g" % v)


def load_table() -> dict:
    """Read the derived table.

    :returns: dict of the arrays written by `derive_exp3_stationary_focus.py`.
    """
    with np.load(paper_style.derived("exp3_stationary_focus.npz")) as z:
        return {k: z[k] for k in z.files}


def draw_column(axes: np.ndarray, tab: dict, t_lim: tuple, zoom: bool) -> None:
    """Draw tilt, normalised distance and displacement over one time window.

    :param axes: the three stacked axes of the column, top to bottom.
    :param tab: derived table.
    :param t_lim: time window, s.
    :param zoom: True for the onset column (pulse-resolved lines, detection marks).
    """
    c = paper_style
    lw = c.LINE_PT if zoom else TRACE_PT
    ma = (tab["arm_t_s"] >= t_lim[0] - 0.1) & (tab["arm_t_s"] <= t_lim[1] + 0.1)   # (n_arm,)
    mp = (tab["t_s"] >= t_lim[0] - 0.1) & (tab["t_s"] <= t_lim[1] + 0.1)           # (n_pls,)
    axes[0].plot(tab["arm_t_s"][ma], tab["arm_tilt_deg"][ma], color=c.C_ARM, lw=c.LINE_PT)
    axes[1].plot(tab["t_s"][mp], tab["dist"][mp], color=c.C_VPETS, lw=lw)
    axes[1].axhline(float(tab["thr_plot"]), color=c.C_THRESH, ls="--", lw=c.LINE_PT)
    axes[2].plot(tab["arm_t_s"][ma], tab["arm_fid_mm"][ma], color=c.C_ARM, lw=lw if zoom else ARM_PT)
    axes[2].plot(tab["t_s"][mp], tab["speckle_mm"][mp], color=c.C_SPECKLE, lw=lw)
    for ax in axes:
        if zoom:
            ax.axvline(float(tab["t_det_vpets_s"]), color=c.C_VPETS, lw=DET_PT, zorder=0)
            ax.axvline(float(tab["t_det_speckle_s"]), color=c.C_SPECKLE, lw=DET_PT, zorder=0)
        else:
            ax.axvspan(*T_ZOOM_S, color=c.C_DOTS, alpha=SPAN_ALPHA, lw=0, zorder=0)
    axes[0].set_xlim(*t_lim)


def plot(tab: dict) -> plt.Figure:
    """Draw the six-panel figure at final printed size.

    :param tab: derived table, see `derive_exp3_stationary_focus.py`.
    :returns: the figure.
    """
    c = paper_style
    fig, axes = plt.subplots(3, 2, figsize=(FIG_W_IN, FIG_H_IN), sharex="col",
                             gridspec_kw=dict(width_ratios=(1.55, 1), height_ratios=(0.62, 1.55, 1.0), left=0.092, right=0.985,
                                              bottom=0.105, top=0.885, wspace=0.13, hspace=0.24))
    draw_column(axes[:, 0], tab, T_FULL_S, zoom=False)
    draw_column(axes[:, 1], tab, T_ZOOM_S, zoom=True)
    for j, key in enumerate(("full", "zoom")):
        axes[0, j].set_ylim(*TILT_LIM[key])
        for ax, lim in ((axes[1, j], DIST_LIM), (axes[2, j], DISP_LIM_MM)):
            ax.set_yscale("log")
            ax.set_ylim(*lim)
            ax.yaxis.set_major_formatter(PLAIN)
            ax.tick_params(labelleft=j == 0)
        axes[2, j].set_xlabel("Time (s)")
    axes[0, 0].yaxis.set_major_locator(MultipleLocator(0.5))
    axes[0, 1].yaxis.set_major_locator(MultipleLocator(0.2))
    axes[2, 0].xaxis.set_major_locator(MultipleLocator(10))
    axes[2, 1].xaxis.set_major_locator(MultipleLocator(0.5))
    axes[0, 0].set_ylabel("Tilt (°)")
    axes[1, 0].set_ylabel(c.DIST_LABEL.replace(" / ", " /\n"))
    axes[2, 0].set_ylabel("Displacement\n(mm)")
    fig.align_ylabels(axes[:, 0])
    for ax, letter in zip(axes.T.ravel(), "abcdef"):
        c.panel_label(ax, "(%s)" % letter)
    handles = [Line2D([], [], color=c.C_ARM, lw=c.LINE_PT, label="Logged (arm)"),
               Line2D([], [], color=c.C_VPETS, lw=c.LINE_PT, label="VPETS"),
               Line2D([], [], color=c.C_THRESH, ls="--", lw=c.LINE_PT, label=r"$\tau_{10}$"),
               Line2D([], [], color=c.C_SPECKLE, lw=c.LINE_PT, label="Speckle tracking")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.535, 1.0), ncol=4, columnspacing=2.0)
    return fig


def main() -> None:
    """Build and save the figure."""
    paper_style.apply()
    paper_style.save(plot(load_table()), "exp3_stationary_focus")


if __name__ == "__main__":
    main()
