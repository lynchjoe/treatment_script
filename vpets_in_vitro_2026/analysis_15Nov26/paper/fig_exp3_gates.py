"""Figure `exp3_gates`: the VPETS distance on time gates of the record, tilt against translation.

Reads only `derived/exp3_gates.npz` (written by `derive_exp3_gates.py`). Left column: the onset of
the tilt about the focus (experiment 3, first run of the table). Right column: the onset of one
breath of a respiration run (experiment 2, translation of the whole phantom; run and breath are
chosen by the derive script). Top row: logged motion (tilt and fiducial displacement on the left,
3-D displacement on the right). Bottom row: each gate's normalised distance as
(distance - mu_rest) / sigma_rest of that gate, on a symmetric-log axis that is linear below
`LIN_SD`. The gates have floors that differ by a factor of ten and noise that differs by a factor
of four, so only in these units does one horizontal line (10 SD) mark every gate's threshold and
can detections be compared between gates. Short ticks in the band above the traces mark each
gate's detection (first two consecutive pulses over 10 SD), one row per gate, early gate on top.

Drawn gates are `DRAWN`. The 180-200 us gate is not drawn: it holds 96 % of the reference energy
and lies on the whole-record trace. Gates flagged `low_energy` in the table are drawn with broken
lines (`LOW_STYLES`).

    ~/.venvs/vpets_in_vitro/bin/python fig_exp3_gates.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

import paper_style

FIG_W_IN    = paper_style.DOUBLE_W_IN   # in
FIG_H_IN    = 4.0                       # in
DRAWN       = (0, 1, 2, 5, 4)           # gate indices drawn, early to late: 120-140 ... 180-196, 196-200 (focal)
LOW_STYLES  = ((0, (1, 1.5)), (0, (4, 1.5)))   # line styles of the low-energy gates, in drawing order
T_TILT_S    = (0.5, 2.0)                # s from the start of the motion trajectory, left column
T_BREATH_S  = (-0.35, 0.45)             # s from the logged departure, right column
SD_LIM      = (-2.5, 4000.0)            # SD, distance axis limits (the top decades hold the detection ticks)
SD_TICKS    = (0, 3, 10, 30, 100, 300)  # SD
LIN_SD      = 3.0                       # SD, linear range of the symmetric-log axis
TILT_LIM    = (0.0, 0.25)               # deg
FID_LIM_UM  = (0.0, 250.0)              # um, logged fiducial displacement, left column
DISP_LIM_UM = (8.0, 3000.0)             # um, logged 3-D displacement, right column (log)
RUG_TOP     = 0.985                     # axes fraction, top of the detection-tick band
RUG_ROW     = 0.036                     # axes fraction, height of one row of detection ticks
WHOLE_PT    = 1.8                       # pt, whole-record trace (drawn under the gates)
TICK_PT     = 1.2                       # pt, detection ticks
C_WHOLE     = "#000000"                 # whole record
C_FID       = "#888888"                 # logged fiducial displacement, right-hand axis of panel (a)
PLAIN       = FuncFormatter(lambda v, _: "%g" % v)


def load_table() -> dict:
    """Read the derived table.

    :returns: dict of the arrays written by `derive_exp3_gates.py`.
    """
    with np.load(paper_style.derived("exp3_gates.npz")) as z:
        return {k: z[k] for k in z.files}


def gate_styles(tab: dict) -> list:
    """Colour and line style of each drawn series, gates early to late then the whole record.

    :param tab: derived table.
    :returns: list of (gate index, colour, line style, line width pt, label).
    """
    out, n_low = [], 0
    for colour, g in zip(paper_style.SEQ_COLORS, DRAWN):
        ls = "-"
        if tab["low_energy"][g]:
            ls, n_low = LOW_STYLES[min(n_low, len(LOW_STYLES) - 1)], n_low + 1
        out.append((g, colour, ls, paper_style.LINE_PT, "%s µs" % tab["gate_names"][g]))
    w = int(tab["i_whole"])
    out.append((w, C_WHOLE, "-", WHOLE_PT, "%s µs" % tab["gate_names"][w]))
    return out


def draw_distance(ax: plt.Axes, tab: dict, run: str, t0_s: float, t_lim: tuple, t_det_s: np.ndarray) -> None:
    """Draw every gate's distance above rest and its detection tick over one time window.

    :param ax: distance axes.
    :param tab: derived table.
    :param run: run label of the per-run arrays.
    :param t0_s: time subtracted from the pulse times, s.
    :param t_lim: window, s after `t0_s`.
    :param t_det_s: (n_gate,) detection time of each gate, s after `t0_s`; NaN draws no tick.
    """
    t = tab["t_" + run] - t0_s                                          # (n_pls,)
    m = (t >= t_lim[0] - 0.05) & (t <= t_lim[1] + 0.05)
    styles = gate_styles(tab)
    for row, (g, colour, ls, lw, _) in enumerate(styles):
        sd = (tab["dist_" + run][g, m] - tab["mu_" + run][g]) / tab["sigma_" + run][g]   # (n_window,)
        ax.plot(t[m], sd, color=colour, ls=ls, lw=lw, zorder=1 if g == int(tab["i_whole"]) else 2)
        if np.isfinite(t_det_s[g]):
            y1 = RUG_TOP - row * RUG_ROW
            ax.plot([t_det_s[g]] * 2, [y1 - 0.8 * RUG_ROW, y1], color=colour, lw=TICK_PT, solid_capstyle="butt",
                    transform=ax.get_xaxis_transform(), zorder=3)
    ax.axhline(float(tab["k_plot"]), color=paper_style.C_THRESH, ls="--", lw=paper_style.LINE_PT, zorder=0)
    ax.set_yscale("symlog", linthresh=LIN_SD, linscale=0.5)
    ax.set_ylim(*SD_LIM)
    ax.yaxis.set_major_locator(FixedLocator(SD_TICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(PLAIN)
    ax.set_xlim(*t_lim)


def plot(tab: dict) -> plt.Figure:
    """Draw the four-panel figure at final printed size.

    :param tab: derived table, see `derive_exp3_gates.py`.
    :returns: the figure.
    """
    c = paper_style
    i_k = int(np.flatnonzero(tab["k"] == tab["k_plot"])[0])
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_IN, FIG_H_IN), sharex="col",
                             gridspec_kw=dict(height_ratios=(1.0, 3.3), left=0.088, right=0.99, bottom=0.115, top=0.84,
                                              wspace=0.56, hspace=0.16))
    # left: tilt about the focus
    run3 = str(tab["runs3"][0])
    t = tab["t_" + run3]
    m = (t >= T_TILT_S[0] - 0.05) & (t <= T_TILT_S[1] + 0.05)
    axes[0, 0].plot(t[m], tab["tilt_" + run3][m], color=c.C_ARM)
    axes[0, 0].set_ylim(*TILT_LIM)
    axes[0, 0].yaxis.set_major_locator(MultipleLocator(0.1))
    axes[0, 0].set_ylabel("Tilt (°)")
    ax_fid = axes[0, 0].twinx()
    ax_fid.plot(t[m], tab["fid_um_" + run3][m], color=C_FID, lw=0.8)
    ax_fid.set_ylim(*FID_LIM_UM)
    ax_fid.yaxis.set_major_locator(MultipleLocator(100))
    ax_fid.set_ylabel("Fiducial\n(µm)", color=C_FID)
    ax_fid.tick_params(axis="y", colors=C_FID)
    ax_fid.spines["right"].set_visible(True)
    ax_fid.spines["right"].set_color(C_FID)
    draw_distance(axes[1, 0], tab, run3, 0.0, T_TILT_S, tab["e3_det"][0, :, i_k, 1])
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].xaxis.set_major_locator(MultipleLocator(0.5))
    # right: one breath, translation
    run2, b = str(tab["plot_run2"]), int(tab["plot_breath"])
    r2 = int(np.flatnonzero(tab["runs2"] == run2)[0])
    t_dep = float(tab["e2_dep_t"][r2, b])
    t = tab["t_" + run2] - t_dep
    m = (t >= T_BREATH_S[0] - 0.05) & (t <= T_BREATH_S[1] + 0.05)
    axes[0, 1].plot(t[m], tab["fid_um_" + run2][m], color=c.C_ARM)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylim(*DISP_LIM_UM)
    axes[0, 1].yaxis.set_major_formatter(PLAIN)
    axes[0, 1].set_ylabel("Displacement\n(µm)")
    draw_distance(axes[1, 1], tab, run2, t_dep, T_BREATH_S, tab["e2_det"][r2, :, i_k, b, 1] * 1e-3)
    axes[1, 1].set_xlabel("Time from logged departure (s)")
    axes[1, 1].xaxis.set_major_locator(MultipleLocator(0.2))
    for ax in axes[1]:
        ax.set_ylabel("Euclidean distance\nabove rest (SD)")
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    for ax, letter in zip(axes.T.ravel(), "abcd"):
        c.panel_label(ax, "(%s)" % letter)
    handles = [Line2D([], [], color=colour, ls=ls, lw=lw, label=label) for _, colour, ls, lw, label in gate_styles(tab)]
    handles.append(Line2D([], [], color=c.C_THRESH, ls="--", lw=c.LINE_PT, label=r"$\tau_{%d}$" % int(tab["k_plot"])))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=4, columnspacing=2.0)
    return fig


def main() -> None:
    """Build and save the figure."""
    paper_style.apply()
    paper_style.save(plot(load_table()), "exp3_gates")


if __name__ == "__main__":
    main()
