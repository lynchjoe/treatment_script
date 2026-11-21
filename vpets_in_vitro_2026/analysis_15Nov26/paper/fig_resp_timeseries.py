"""Figure `resp_timeseries`: raw time series of three motion-sensing methods during simulated breathing.

Reads only `derived/resp_timeseries.npz` (written by `derive_resp_timeseries.py`). Double column.

Left column, one array run (run B), five consecutive breaths, shared time axis:
(a) logged 3-D displacement of the phantom from home and its components in the element-table frame;
(b) VPETS normalised distance with its threshold and the pulses called home shaded (the same series,
threshold, window and shading as panel (a) of the figure `exp2_home`);
(c) magnitude of the speckle tracker's displacement estimate (re-zeroed before every breath) against
the logged 3-D magnitude, with its threshold.

Right column, a different run (the filmed arm-only run), five consecutive breaths on its own time
axis, headed "Separate run":
(d) logged axial z and the interface displacement tracked on the B-mode video;
(e) magnitude of the tracked interface displacement against the logged 3-D magnitude, with the edge
threshold: the counterpart of (c). The tracker reports axial z only, so it reads below the 3-D
magnitude by construction; (d) shows how it follows axial z.

Magnitudes are drawn on logarithmic axes because the thresholds (0.1 to 0.2 mm) are two orders of
magnitude below the 15 mm excursion and would coincide with zero on a linear axis. A thin grey
vertical line marks the logged departure of each of the five breaths in every panel; a triangle at
the top of (b), (c) and (e) marks that method's detection of the breath. Both columns span the same duration,
so the offsets between line and triangle compare directly.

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

FIG_W_IN     = ps.DOUBLE_W_IN           # in
FIG_H_IN     = 5.4                      # in
LEFT_IN      = 0.66                     # in, left margin (two-line y labels)
COL_W_IN     = 2.80                     # in, width of every axes
COL_GAP_IN   = 0.78                     # in, gap between the columns, holds the right column's y labels
TOP_IN       = 0.60                     # in, top margin: column header and the legends of (a) and (d)
BOTTOM_IN    = 0.45                     # in, bottom margin
ROW_GAP_IN   = 0.44                     # in, vertical gap between panels, holds the legend of the lower one
HEADER_TEXT  = "Separate run"           # the only text on the figure besides labels and legends
HEADER_Y_IN  = 0.29                     # in, header baseline above the top of panel (d), clear of its legend

DISP_LIM_MM  = (-17.0, 18.0)            # mm, y range of (a)
Z_LIM_MM     = (-5.5, 1.5)              # mm, y range of (d)
DIST_LIM     = (0.004, 8.0)             # -, y range of (b), as in the figure exp2_home
MAG_LIM_MM   = (0.01, 40.0)             # mm, y range of (c) and (e)
TICK_STEP_S  = 5.0                      # s, time ticks

TRACE_PT     = 0.8                      # pt, dense traces (100 per second and the video track)
DEPART_PT    = 0.5                      # pt, logged-departure lines
DET_MARKER_PT = 4.0                     # pt, detection triangles
DET_Y        = 0.94                     # -, axes-fraction height of the detection triangles
SHADE_ALPHA  = 0.28                     # -, opacity of the called-home shading, as in the figure exp2_home
C_COMPONENT  = ps.C_THRESH              # lateral x and axial z in (a)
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

    :param axes: panels of one column.
    :param t_dep_s: (n_shown,) s, departures on the column's plotted time axis.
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


def legend_above(ax: plt.Axes, handles: list, ncol: int) -> None:
    """Legend just above a panel, right-aligned, clear of the data and of the panel letter.

    :param ax: the panel.
    :param handles: legend handles, filled row by row.
    :param ncol: number of columns.
    """
    # matplotlib fills legends column by column; reorder so the handles read row by row
    n_row = -(-len(handles) // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(n_row) if r * ncol + c < len(handles)]
    ax.legend(handles=[handles[i] for i in order], ncol=ncol, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              columnspacing=1.0, labelspacing=0.2, handletextpad=0.5)


def plot(tab: dict) -> plt.Figure:
    """Draw the five panels at final printed size.

    :param tab: derived table, see `derive_resp_timeseries.py`.
    :returns: the figure.
    """
    w, h = FIG_W_IN, FIG_H_IN
    span_s = float(tab["b_window_s"][1] - tab["b_window_s"][0])
    fig = plt.figure(figsize=(w, h))
    body = h - TOP_IN - BOTTOM_IN
    h3, h2 = (body - 2 * ROW_GAP_IN) / 3, (body - ROW_GAP_IN) / 2
    x_r = LEFT_IN + COL_W_IN + COL_GAP_IN
    ax_a = fig.add_axes([LEFT_IN / w, (BOTTOM_IN + 2 * (h3 + ROW_GAP_IN)) / h, COL_W_IN / w, h3 / h])
    ax_b = fig.add_axes([LEFT_IN / w, (BOTTOM_IN + h3 + ROW_GAP_IN) / h, COL_W_IN / w, h3 / h], sharex=ax_a)
    ax_c = fig.add_axes([LEFT_IN / w, BOTTOM_IN / h, COL_W_IN / w, h3 / h], sharex=ax_a)
    ax_d = fig.add_axes([x_r / w, (BOTTOM_IN + h2 + ROW_GAP_IN) / h, COL_W_IN / w, h2 / h])
    ax_e = fig.add_axes([x_r / w, BOTTOM_IN / h, COL_W_IN / w, h2 / h], sharex=ax_d)
    line = lambda color, label, ls="-", lw=ps.LINE_PT: Line2D([], [], color=color, ls=ls, lw=lw, label=label)
    tri = lambda color: Line2D([], [], color=color, marker="v", ms=DET_MARKER_PT, mew=0, ls="none", label="Detection")
    depart = line(ps.C_DOTS, "Logged departure", lw=DEPART_PT)

    # left column: run B on the window of the figure exp2_home
    t = tab["b_t_s"] - tab["b_window_s"][0]                       # (n_pls,) s
    win = (t >= 0) & (t <= span_s)                                # (n_pls,)
    t, pos, disp = t[win], tab["b_pos_mm"][win], tab["b_disp_mm"][win]   # (n_win,), (n_win, 3), (n_win,)
    dist, mag = tab["b_dist"][win], tab["sp_mag_mm"][win]         # (n_win,) each
    thr, sp_level = float(tab["b_thr"]), float(tab["sp_k"] * tab["sp_noise_mm"])
    i_b, t0_b = tab["b_breaths"] - 1, tab["b_window_s"][0]         # breaths shown, start of the window
    mark_onsets([ax_a, ax_b, ax_c], tab["b_t_dep_s"][i_b] - t0_b)

    # (a) logged displacement: magnitude and components
    ax_a.plot(t, pos[:, 1], color=ps.C_DOTS, lw=ps.LINE_PT)
    ax_a.plot(t, pos[:, 0], color=C_COMPONENT, lw=TRACE_PT, ls="--")
    ax_a.plot(t, pos[:, 2], color=C_COMPONENT, lw=TRACE_PT, ls=":")
    ax_a.plot(t, disp, color=ps.C_ARM, lw=ps.LINE_PT)
    ax_a.set_ylim(*DISP_LIM_MM)
    ax_a.set_yticks((-15, 0, 15))
    ax_a.set_ylabel("Logged\ndisplacement (mm)")
    legend_above(ax_a, [line(ps.C_ARM, "3-D"), line(ps.C_DOTS, "Lateral y"),
                        line(C_COMPONENT, "Lateral x", "--", TRACE_PT), line(C_COMPONENT, "Axial z", ":", TRACE_PT)], 2)

    # (b) VPETS: normalised distance, threshold, called-home shading, detections
    ax_b.fill_between(t, 0, 1, where=dist < thr, step="mid", transform=ax_b.get_xaxis_transform(),
                      color=ps.C_DOTS, alpha=SHADE_ALPHA, lw=0, zorder=0)
    ax_b.plot(t, dist, color=ps.C_VPETS, lw=TRACE_PT)
    ax_b.axhline(thr, color=ps.C_THRESH, ls="--", lw=ps.LINE_PT)
    mark_detections(ax_b, tab["b_t_det_vpets_s"][i_b] - t0_b, ps.C_VPETS)
    log_axis(ax_b, DIST_LIM, (0.01, 0.1, 1))
    ax_b.set_ylabel(ps.DIST_LABEL.replace(", ", ",\n"))
    legend_above(ax_b, [line(ps.C_THRESH, "%d SD" % tab["b_k"], "--"),
                        Patch(facecolor=ps.C_DOTS, alpha=SHADE_ALPHA, lw=0, label="Called home"), tri(ps.C_VPETS), depart], 2)

    # (c) speckle tracker: magnitude of the re-zeroed estimate against the logged magnitude
    ax_c.plot(t, disp, color=ps.C_ARM, lw=ps.LINE_PT)
    ax_c.plot(t, mag, color=ps.C_SPECKLE, lw=TRACE_PT)
    ax_c.axhline(sp_level, color=ps.C_THRESH, ls="--", lw=ps.LINE_PT)
    mark_detections(ax_c, tab["b_t_det_speckle_s"][i_b] - t0_b, ps.C_SPECKLE)
    log_axis(ax_c, MAG_LIM_MM, (0.01, 0.1, 1, 10))
    ax_c.set_ylabel("Displacement\nmagnitude (mm)")
    legend_above(ax_c, [line(ps.C_ARM, "Logged 3-D"), line(ps.C_SPECKLE, "Speckle tracker", lw=TRACE_PT),
                        line(ps.C_THRESH, "%d noise units" % tab["sp_k"], "--"), tri(ps.C_SPECKLE)], 2)

    # right column: the filmed run on its own time axis
    t_arm = tab["e_arm_t_s"] - tab["e_window_s"][0]               # (n_log,) s
    t_frm = tab["e_t_s"] - tab["e_window_s"][0]                   # (n_frame,) s
    w_arm, w_frm = (t_arm >= 0) & (t_arm <= span_s), (t_frm >= 0) & (t_frm <= span_s)
    z_log, dz = tab["e_arm_pos_mm"][w_arm, 2], tab["e_dz_mm"][w_frm]   # (n_win_log,), (n_win_frame,)
    d3_log = np.linalg.norm(tab["e_arm_pos_mm"][w_arm], axis=1)   # (n_win_log,) mm
    e_level = float(tab["e_k"] * tab["e_sigma_mm"])
    i_e, t0_e = tab["e_breaths"] - 1, tab["e_window_s"][0]         # breaths shown, start of the window
    mark_onsets([ax_d, ax_e], tab["e_t_dep_s"][i_e] - t0_e)

    # (d) logged axial z and the tracked interface displacement
    ax_d.plot(t_arm[w_arm], z_log, color=ps.C_ARM, lw=ps.LINE_PT)
    ax_d.plot(t_frm[w_frm], dz, color=ps.C_EDGE, lw=TRACE_PT)
    ax_d.set_ylim(*Z_LIM_MM)
    ax_d.set_ylabel("Axial z\ndisplacement (mm)")
    legend_above(ax_d, [line(ps.C_ARM, "Logged axial z"), line(ps.C_EDGE, "Edge tracker", lw=TRACE_PT)], 2)

    # (e) magnitude of the track against the logged 3-D magnitude, with the edge threshold and detections
    ax_e.plot(t_arm[w_arm], d3_log, color=ps.C_ARM, lw=ps.LINE_PT)
    ax_e.plot(t_frm[w_frm], np.abs(dz), color=ps.C_EDGE, lw=TRACE_PT)
    ax_e.axhline(e_level, color=ps.C_THRESH, ls="--", lw=ps.LINE_PT)
    mark_detections(ax_e, tab["e_t_det_s"][i_e] - t0_e, ps.C_EDGE)
    log_axis(ax_e, MAG_LIM_MM, (0.01, 0.1, 1, 10))
    ax_e.set_ylabel("Displacement\nmagnitude (mm)")
    legend_above(ax_e, [line(ps.C_ARM, "Logged 3-D"), line(ps.C_EDGE, "Edge tracker", lw=TRACE_PT),
                        line(ps.C_THRESH, "%d SD" % tab["e_k"], "--"), tri(ps.C_EDGE)], 2)

    for ax in (ax_a, ax_b, ax_d):
        ax.tick_params(labelbottom=False)
    for ax in (ax_c, ax_e):
        ax.set_xlim(0, span_s)
        ax.set_xticks(np.arange(0, span_s, TICK_STEP_S))
        ax.set_xlabel("Time (s)")
    fig.align_ylabels((ax_a, ax_b, ax_c))
    fig.align_ylabels((ax_d, ax_e))
    for ax, letter in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)"), (ax_d, "(d)"), (ax_e, "(e)")):
        ps.panel_label(ax, letter)
    ax_d.text(0.5, 1.0 + HEADER_Y_IN / h2, HEADER_TEXT, transform=ax_d.transAxes, ha="center", va="bottom", fontsize=ps.LABEL_PT)
    return fig


def main() -> None:
    """Build and save the figure (PNG at 600 dpi and PDF)."""
    ps.apply()
    ps.save(plot(load_table()), TABLE)


if __name__ == "__main__":
    main()
