"""Figure `exp2_home`: VPETS detects the home position between simulated breaths.

Reads only `derived/exp2_home.npz` (written by `derive_exp2_home.py`). The home reference comes
from run A and is tested on run B. Panel (a): logged 3-D displacement from home and the normalised
distance over five consecutive breaths (time re-zeroed at the start of the stretch), with the
10 SD threshold and the pulses called home shaded. Panel (b): normalised distance against logged
distance from home for every pulse of the motion phase, with the 3 SD and 10 SD thresholds and a
0.5 mm marker.

The shading in (a) is drawn per pulse from the plotted distance itself (under the 10 SD
threshold), not from the arm log, so it shows what the sensor would report.

The stretch in (a) is breaths 6 to 10 of 15 with the six complete rests around them. It was chosen
to be representative: 98.6 % (10 SD) and 84.5 % (3 SD) of its at-home pulses are under threshold,
against 97.4 % and 84.0 % for the whole run, and one of its six rests (the last) carries the 6 Hz
oscillation that two of the run's sixteen rests show (`check_exp2_home_rests.py`).

    ~/.venvs/vpets_in_vitro/bin/python fig_exp2_home.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

import paper_style

FIG_W_IN    = paper_style.DOUBLE_W_IN   # in
FIG_H_IN    = 3.2                       # in
T_WINDOW_S  = (21.2, 44.8)              # s, stretch shown in (a): breaths 6 to 10 of 15 with the six rests around them
K_MAIN      = 10                        # SD, threshold drawn in (a) and (b), used for the shading
K_LOW       = 3                         # SD, second threshold drawn in (b)
MARK_MM     = 0.5                       # mm, vertical marker in (b)
DIST_LIM    = (0.004, 8.0)              # -, normalised-distance axis limits, both panels
DISP_LIM_MM = (0.001, 30.0)             # mm, distance axis limits in (b)

TRACE_PT    = 0.8                       # pt, the 100 Hz distance trace (denser than LINE_PT allows)
DOT_PT      = 1.6                       # pt, dot diameter in (b)
DOT_ALPHA   = 0.30                      # -, dot opacity in (b)
SHADE_ALPHA = 0.28                      # -, opacity of the called-home shading
LABEL_Y     = 0.36                      # -, axes-fraction centre of the y label of the lower axes in (a)
LABEL_TOP_Y = 0.55                      # -, the same for the upper axes in (a)
PLAIN       = FuncFormatter(lambda v, _: "%g" % v)


def load_table() -> dict:
    """Read the derived table.

    :returns: dict of the arrays written by `derive_exp2_home.py`.
    """
    with np.load(paper_style.derived("exp2_home.npz")) as z:
        return {k: z[k] for k in z.files}


def plot(tab: dict) -> plt.Figure:
    """Draw the two-panel figure at final printed size.

    :param tab: derived table, see `derive_exp2_home.py`.
    :returns: the figure.
    """
    t_s, disp_mm, dist = tab["t_s"], tab["disp_mm"], tab["dist"]   # (n_pls,) each
    thr = dict(zip(tab["k"].tolist(), tab["thr"][0]))              # SD -> threshold, direction A->B
    win = (t_s >= T_WINDOW_S[0]) & (t_s <= T_WINDOW_S[1])          # (n_pls,)
    t0 = t_s[win][0]

    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN))
    gs_a = fig.add_gridspec(2, 1, left=0.092, right=0.585, bottom=0.15, top=0.90, height_ratios=(1, 1.9), hspace=0.13)
    gs_b = fig.add_gridspec(1, 1, left=0.712, right=0.985, bottom=0.15, top=0.90)
    ax_arm = fig.add_subplot(gs_a[0])
    ax_d = fig.add_subplot(gs_a[1], sharex=ax_arm)
    ax_b = fig.add_subplot(gs_b[0])

    # (a) top: logged displacement
    ax_arm.plot(t_s[win] - t0, disp_mm[win], color=paper_style.C_ARM, lw=paper_style.LINE_PT)
    ax_arm.set_ylabel("Logged\ndisplacement (mm)", y=LABEL_TOP_Y)
    ax_arm.set_ylim(0, 18)
    ax_arm.set_yticks((0, 5, 10, 15))
    ax_arm.tick_params(labelbottom=False)

    # (a) bottom: normalised distance, threshold, called-home shading
    called = dist[win] < thr[K_MAIN]                               # (n_win,)
    ax_d.fill_between(t_s[win] - t0, 0, 1, where=called, step="mid", transform=ax_d.get_xaxis_transform(),
                      color=paper_style.C_DOTS, alpha=SHADE_ALPHA, lw=0, zorder=0)
    ax_d.plot(t_s[win] - t0, dist[win], color=paper_style.C_VPETS, lw=TRACE_PT)
    ax_d.axhline(thr[K_MAIN], color=paper_style.C_THRESH, ls="--", lw=paper_style.LINE_PT)
    ax_d.set_yscale("log")
    ax_d.set_ylim(*DIST_LIM)
    ax_d.set_yticks((0.01, 0.1, 1))
    ax_d.yaxis.set_major_formatter(PLAIN)
    ax_d.yaxis.set_minor_formatter(NullFormatter())
    ax_d.set_xlim(0, T_WINDOW_S[1] - T_WINDOW_S[0])
    ax_d.set_xlabel("Time (s)")
    ax_d.set_xticks(np.arange(0, T_WINDOW_S[1] - T_WINDOW_S[0], 5))
    # both labels in (a) are longer than their axes: one centred low, the other high, so they clear
    ax_d.set_ylabel(paper_style.DIST_LABEL.replace(" / ", " /\n"))
    fig.align_ylabels((ax_arm, ax_d))
    handles = [Line2D([], [], color=paper_style.C_THRESH, ls="--", lw=paper_style.LINE_PT, label=r"$\tau_{%d}$" % K_MAIN),
               Patch(facecolor=paper_style.C_DOTS, alpha=SHADE_ALPHA, lw=0, label="Called home")]
    ax_arm.legend(handles=handles, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), columnspacing=1.2)
    paper_style.panel_label(ax_arm, "(a)")

    # (b) every motion-phase pulse against logged distance
    ax_b.plot(disp_mm, dist, ".", ms=DOT_PT, mew=0, alpha=DOT_ALPHA, color=paper_style.C_VPETS, rasterized=True)
    ax_b.axhline(thr[K_MAIN], color=paper_style.C_THRESH, ls="--", lw=paper_style.LINE_PT, label=r"$\tau_{%d}$" % K_MAIN)
    ax_b.axhline(thr[K_LOW], color=paper_style.C_THRESH, ls=":", lw=paper_style.LINE_PT, label=r"$\tau_{%d}$" % K_LOW)
    ax_b.axvline(MARK_MM, color=paper_style.C_THRESH, ls="-", lw=0.6)
    ax_b.text(MARK_MM * 1.25, DIST_LIM[0] * 1.3, "%g mm" % MARK_MM, fontsize=paper_style.TICK_PT, color=paper_style.C_THRESH, ha="left", va="bottom")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(*DISP_LIM_MM)
    ax_b.set_ylim(*DIST_LIM)
    ax_b.set_xticks((0.001, 0.01, 0.1, 1, 10))
    ax_b.set_yticks((0.01, 0.1, 1))
    for axis in (ax_b.xaxis, ax_b.yaxis):
        axis.set_major_formatter(PLAIN)
        axis.set_minor_formatter(NullFormatter())
    ax_b.set_xlabel("Displacement from home (mm)")
    ax_b.set_ylabel(paper_style.DIST_LABEL.replace(" / ", " /\n"))
    ax_b.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), columnspacing=1.2)
    paper_style.panel_label(ax_b, "(b)")
    return fig


def main() -> None:
    """Build and save the figure (PNG at 600 dpi and PDF)."""
    paper_style.apply()
    fig = plot(load_table())
    paper_style.save(fig, "exp2_home")


if __name__ == "__main__":
    main()
