"""Figure `resp_timeseries`: raw time series of three motion-sensing methods during simulated breathing.

Reads only `derived/resp_timeseries.npz` (written by `derive_resp_timeseries.py`). Single column,
three stacked panels, five consecutive breaths each:
(a) VPETS Euclidean distance (over the reference energy) of one array run (run B) with its threshold and the pulses called home shaded
(the same series, window and shading as panel (a) of the figure `exp2_home`), and behind it the
logged 3-D displacement magnitude of the same pulses on a right-hand axis with the limits and ticks of (b) and (c);
(b) magnitude of the speckle tracker's displacement estimate on the same pulses (re-zeroed before
every breath) against the logged 3-D displacement magnitude, with its threshold; shares the time axis of (a);
(c) magnitude of the interface displacement tracked on the B-mode video of a different run (the
filmed arm-only run) against the logged 3-D displacement magnitude, on its own time axis, marked "separate run"
in its x label. The tracker reports axial z only, so it reads below the 3-D magnitude by construction.

All three methods are drawn at the same k (`b_k` of the table by default): the threshold is k times
that method's own rest standard deviation, written "k = 10" in the legend. Each panel's heading
gives the method and its median delay after the logged departure with the 25th to 75th percentile
over all breaths of the full data set at that k, as "90 ms (60–108)". `CHECK_K` lists further k for
which the same figure is written as `resp_timeseries_k<k>_check`: check files for comparison, not
part of the manuscript set.

Magnitudes are drawn on logarithmic axes because the thresholds (0.1 to 0.4 mm) are up to two
orders of magnitude below the 15 mm excursion. A thin grey vertical line marks the logged departure
of each of the five breaths; a triangle at the top of a panel marks that method's detection of the
breath. All panels span the same duration and have one width: the right margin that holds the
right-hand axis of (a) is left empty beside (b) and (c), and the headings and the shared legend run
out over it to the figure's right edge.

    ~/.venvs/vpets_in_vitro/bin/python fig_resp_timeseries.py
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

import paper_style as ps

# VPETS_PAPER_OLD_DEPARTURE=1 draws the table derived with the earlier departure rule (distance from home)
TABLE        = "resp_timeseries" + ("_old_departure" if os.environ.get("VPETS_PAPER_OLD_DEPARTURE", "") == "1" else "")
CHECK_K      = (5,)                     # -, further thresholds k drawn as `<TABLE>_k<k>_check` (not for the manuscript)

FIG_W_IN     = ps.SINGLE_W_IN           # in
FIG_H_IN     = 5.4                      # in
LEFT_IN      = 0.66                     # in, left margin (two-line y labels)
RIGHT_IN     = 0.70                     # in, right margin of all panels: right-hand axis of (a)
EDGE_IN      = 0.06                     # in, from the figure's right edge to the right end of the headings and the legend
TOP_IN       = 0.62                     # in, top margin: shared legend and the heading of (a)
BOTTOM_IN    = 0.42                     # in, bottom margin
GAP_AB_IN    = 0.30                     # in, gap between (a) and (b): heading of (b)
GAP_BC_IN    = 0.68                     # in, gap between (b) and (c): x axis of (b) and heading of (c)
HEAD_Y_IN    = 0.05                     # in, heading baseline above the top of its panel
LEGEND_Y_IN  = 0.24                     # in, bottom of the shared legend above the top of panel (a)
SEPARATE_TEXT = "separate run"          # appended to the x label of (c)

DIST_LIM     = (0.004, 8.0)             # -, y range of (a), as in the figure exp2_home
MAG_LIM_MM   = (0.01, 40.0)             # mm, y range of (b) and (c)
TICK_STEP_S  = 5.0                      # s, time ticks

TRACE_PT     = 0.8                      # pt, dense traces (100 per second and the video track)
DEPART_PT    = 0.5                      # pt, logged-departure lines
DET_MARKER_PT = 4.0                     # pt, detection triangles
DET_Y        = 0.94                     # -, axes-fraction height of the detection triangles
SHADE_ALPHA  = 0.28                     # -, opacity of the called-home shading, as in the figure exp2_home
PLAIN        = FuncFormatter(lambda v, _: "%g" % v)


def load_table() -> dict:
    """Read the derived table.

    :returns: dict of the arrays written by `derive_resp_timeseries.py`.
    """
    with np.load(ps.derived(TABLE + ".npz")) as z:
        return {k: z[k] for k in z.files}


def log_axis(ax: plt.Axes, lim: tuple, ticks: tuple) -> None:
    """Logarithmic y axis with plain-number tick labels.

    :param ax: the panel.
    :param lim: (low, high) axis limits.
    :param ticks: major tick positions.
    """
    ax.set_yscale("log")
    ax.set_ylim(*lim)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_formatter(NullFormatter())


def mark_onsets(axes: list, t_dep_s: np.ndarray) -> None:
    """Thin grey vertical line at the logged departure of every breath shown, in every panel given.

    :param axes: panels sharing one run.
    :param t_dep_s: (n_shown,) s, departures on that run's plotted time axis.
    """
    for ax in axes:
        for t in t_dep_s:
            ax.axvline(t, color=ps.C_DOTS, lw=DEPART_PT, zorder=0.5)


def mark_detections(ax: plt.Axes, t_det_s: np.ndarray, color: str) -> None:
    """Downward triangle at the top of a panel at the detection of every breath shown.

    :param ax: the panel.
    :param t_det_s: (n_shown,) s, detections on the plotted time axis (NaN = none).
    :param color: the method's colour.
    """
    t = t_det_s[np.isfinite(t_det_s)]
    ax.plot(t, np.full(len(t), DET_Y), "v", transform=ax.get_xaxis_transform(), color=color, ms=DET_MARKER_PT, mew=0, ls="none", zorder=5)


def heading(ax: plt.Axes, letter: str, name: str, color: str, delay_q_ms: np.ndarray) -> None:
    """Panel letter, method name and pooled onset delay on one line above a panel.

    :param ax: the panel.
    :param letter: panel letter, e.g. "(a)".
    :param name: method name.
    :param color: the method's colour.
    :param delay_q_ms: (3,) ms, 25th / 50th / 75th percentile of the delay after the logged departure
        over all breaths of the full data set, at the threshold drawn.
    """
    y = 1.0 + HEAD_Y_IN / (ax.get_position().height * ax.figure.get_figheight())
    ax.text(0.0, y, letter, transform=ax.transAxes, fontsize=ps.LABEL_PT, fontweight="bold", va="bottom", ha="left")
    ax.text(0.105, y, name, transform=ax.transAxes, fontsize=ps.TICK_PT, fontweight="bold", color=color, va="bottom", ha="left")
    x_edge = 1.0 + (RIGHT_IN - EDGE_IN) / (ax.get_position().width * ax.figure.get_figwidth())   # heading runs over the right margin
    ax.text(x_edge, y, "Delay %.0f ms (%.0f\u2013%.0f)" % (delay_q_ms[1], delay_q_ms[0], delay_q_ms[2]), transform=ax.transAxes,
            fontsize=ps.TICK_PT, va="bottom", ha="right")


def plot(tab: dict, k: int) -> plt.Figure:
    """Draw the three panels at final printed size, all methods thresholded at the same k.

    :param tab: derived table, see `derive_resp_timeseries.py`.
    :param k: threshold in units of each method's rest standard deviation; one of `k_list` of the table.
    :returns: the figure.
    """
    w, h = FIG_W_IN, FIG_H_IN
    j = list(tab["k_list"]).index(k)
    span_s = float(tab["b_window_s"][1] - tab["b_window_s"][0])
    fig = plt.figure(figsize=(w, h))
    ax_w = w - LEFT_IN - RIGHT_IN
    ax_h = (h - TOP_IN - BOTTOM_IN - GAP_AB_IN - GAP_BC_IN) / 3
    y_b = BOTTOM_IN + ax_h + GAP_BC_IN
    ax_c = fig.add_axes([LEFT_IN / w, BOTTOM_IN / h, ax_w / w, ax_h / h])
    ax_b = fig.add_axes([LEFT_IN / w, y_b / h, ax_w / w, ax_h / h])
    ax_a = fig.add_axes([LEFT_IN / w, (y_b + ax_h + GAP_AB_IN) / h, ax_w / w, ax_h / h], sharex=ax_b)

    # (a), (b): run B on the window of the figure exp2_home
    t = tab["b_t_s"] - tab["b_window_s"][0]                       # (n_pls,) s
    win = (t >= 0) & (t <= span_s)                                # (n_pls,)
    t, disp = t[win], tab["b_disp_mm"][win]                       # (n_win,) each
    dist, mag = tab["b_dist"][win], tab["sp_mag_mm"][win]         # (n_win,) each
    thr, sp_level = float(tab["b_mu"] + k * tab["b_sd"]), float(k * tab["sp_noise_mm"])
    i_b, t0_b = tab["b_breaths"] - 1, tab["b_window_s"][0]         # breaths shown, start of the window

    # (a) right-hand axis, drawn beneath the left one: called-home shading, departures, logged displacement
    ax_r = ax_a.twinx()
    ax_a.set_zorder(ax_r.get_zorder() + 1)
    ax_a.patch.set_visible(False)
    ax_r.fill_between(t, 0, 1, where=dist < thr, step="mid", transform=ax_r.get_xaxis_transform(),
                      color=ps.C_DOTS, alpha=SHADE_ALPHA, lw=0, zorder=0)
    ax_r.plot(t, disp, color=ps.C_ARM, lw=ps.LINE_PT)
    log_axis(ax_r, MAG_LIM_MM, (0.01, 0.1, 1, 10))
    ax_r.set_ylabel("Displacement\nmagnitude (mm)", labelpad=2)
    ax_r.spines["right"].set_visible(True)
    ax_r.tick_params(labelbottom=False)

    # (a) VPETS: Euclidean distance, threshold, detections
    ax_a.plot(t, dist, color=ps.C_VPETS, lw=TRACE_PT)
    ax_a.axhline(thr, color=ps.C_THRESH, ls="--", lw=ps.LINE_PT)
    mark_detections(ax_a, tab["b_t_det_vpets_k_s"][j][i_b] - t0_b, ps.C_VPETS)
    log_axis(ax_a, DIST_LIM, (0.01, 0.1, 1))
    ax_a.set_ylabel(ps.DIST_LABEL.replace(" / ", " /\n"))
    heading(ax_a, "(a)", "VPETS", ps.C_VPETS, tab["pool_delay_q_ms_vpets"][j])

    mark_onsets([ax_r, ax_b], tab["b_t_dep_s"][i_b] - t0_b)

    # (b) speckle tracker: magnitude of the re-zeroed estimate against the logged magnitude
    ax_b.plot(t, disp, color=ps.C_ARM, lw=ps.LINE_PT)
    ax_b.plot(t, mag, color=ps.C_SPECKLE, lw=TRACE_PT)
    ax_b.axhline(sp_level, color=ps.C_THRESH, ls="--", lw=ps.LINE_PT)
    mark_detections(ax_b, tab["b_t_det_speckle_k_s"][j][i_b] - t0_b, ps.C_SPECKLE)
    log_axis(ax_b, MAG_LIM_MM, (0.01, 0.1, 1, 10))
    ax_b.set_ylabel("Displacement\nmagnitude (mm)")
    heading(ax_b, "(b)", "Speckle tracker", ps.C_SPECKLE, tab["pool_delay_q_ms_speckle"][j])

    # (c) interface tracker: the filmed run on its own time axis, magnitude against the logged 3-D magnitude
    t_arm = tab["e_arm_t_s"] - tab["e_window_s"][0]               # (n_log,) s
    t_frm = tab["e_t_s"] - tab["e_window_s"][0]                   # (n_frame,) s
    w_arm, w_frm = (t_arm >= 0) & (t_arm <= span_s), (t_frm >= 0) & (t_frm <= span_s)
    d3_log = np.linalg.norm(tab["e_arm_pos_mm"][w_arm], axis=1)   # (n_win_log,) mm
    i_e, t0_e = tab["e_breaths"] - 1, tab["e_window_s"][0]         # breaths shown, start of the window
    mark_onsets([ax_c], tab["e_t_dep_s"][i_e] - t0_e)
    ax_c.plot(t_arm[w_arm], d3_log, color=ps.C_ARM, lw=ps.LINE_PT)
    ax_c.plot(t_frm[w_frm], np.abs(tab["e_dz_mm"][w_frm]), color=ps.C_EDGE, lw=TRACE_PT)
    ax_c.axhline(float(k * tab["e_sigma_mm"]), color=ps.C_THRESH, ls="--", lw=ps.LINE_PT)
    mark_detections(ax_c, tab["e_t_det_k_s"][j][i_e] - t0_e, ps.C_EDGE)
    log_axis(ax_c, MAG_LIM_MM, (0.01, 0.1, 1, 10))
    ax_c.set_ylabel("Displacement\nmagnitude (mm)")
    heading(ax_c, "(c)", "Interface tracker", ps.C_EDGE, tab["pool_delay_q_ms_edge"][j])

    # one legend for the marks common to the panels, above (a)
    handles = [Line2D([], [], color=ps.C_ARM, lw=ps.LINE_PT, label="Logged displacement"),
               Line2D([], [], color=ps.C_DOTS, lw=DEPART_PT, label="Logged departure"),
               Line2D([], [], color=ps.C_THRESH, ls="--", lw=ps.LINE_PT, label="k = %d" % k),
               Line2D([], [], color=ps.C_THRESH, marker="v", ms=DET_MARKER_PT, mew=0, ls="none", label="Detection"),
               Patch(facecolor=ps.C_DOTS, alpha=SHADE_ALPHA, lw=0, label="Called home")]
    fig.legend(handles=handles, ncol=3, loc="lower right", bbox_to_anchor=(1.0 - EDGE_IN / w, 1.0 - (TOP_IN - LEGEND_Y_IN) / h),
               columnspacing=0.9, labelspacing=0.2, handletextpad=0.5, borderaxespad=0.0)

    ax_a.tick_params(labelbottom=False)
    for ax in (ax_b, ax_c):
        ax.set_xlim(0, span_s)
        ax.set_xticks(np.arange(0, span_s, TICK_STEP_S))
    ax_b.set_xlabel("Time (s)", labelpad=2)
    ax_c.set_xlabel("Time (s), %s" % SEPARATE_TEXT, labelpad=2)
    fig.align_ylabels((ax_a, ax_b, ax_c))
    return fig


def main() -> None:
    """Build and save the figure at the table's k, and a check copy at every k of `CHECK_K` (PNG at 600 dpi and PDF)."""
    ps.apply()
    tab = load_table()
    ps.save(plot(tab, int(tab["b_k"])), TABLE)
    for k in CHECK_K:
        ps.save(plot(tab, k), "%s_k%d_check" % (TABLE, k))


if __name__ == "__main__":
    main()
