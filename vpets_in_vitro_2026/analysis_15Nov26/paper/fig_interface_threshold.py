"""Supplementary figure `interface_threshold`: where the thresholds T = 0.25 and T = 0.5 fall on the B-mode data.

Reads only `derived/interface_threshold.npz` (written by `derive_interface_threshold.py`). Full
text width of a single-column supplement, two panels:
(a) one rest frame of the scanner recording, cropped around the water/phantom interface, with the
region of interest (ROI) outlined and the interface position found at T = 0.25 (dashed) and at
T = 0.5 (solid) drawn across the ROI. Grey levels as recorded, pixels square, rasterized.
(b) the normalised ROI signal of that frame against depth (usual orientation: depth on x, water on
the left), the two thresholds, the first crossing of each from the water side (hollow marker
T = 0.25, filled marker T = 0.5, as in the other figures), and behind it the median, the 25th to
75th percentile and the full range of the signal over all rest frames.

Depth in both panels is relative to the median T = 0.5 crossing over the rest frames (`z_ref_px`),
positive into the phantom; the lateral position in (a) is measured from the centre column of the
recording. The panels do not share an axis: (b) spans less depth than (a) so that the band in front
of the surface line is resolved.

    ~/.venvs/vpets_in_vitro/bin/python fig_interface_threshold.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import paper_style as ps

TABLE        = "interface_threshold"

FIG_W_IN     = 6.5                      # in, line width of the single-column supplement
FIG_H_IN     = 2.95                     # in
LEFT_IN      = 0.52                     # in, left margin
RIGHT_IN     = 0.08                     # in, right margin
TOP_IN       = 0.24                     # in, top margin (panel letters)
BOTTOM_IN    = 1.34                     # in, bottom of (b): its x label and the legend below it
IMG_W_IN     = 3.25                     # in, width of (a); its height follows from the crop (square pixels)
GAP_IN       = 0.62                     # in, between (a) and (b): y label of (b)
LEGEND_GAP_IN = 0.40                    # in, from the bottom of (b) down to the top of its legend (x label in between)

DEPTH_LIM_MM = (-4.0, 2.6)              # mm, depth range of (b)
SIGNAL_LIM   = (0.0, 1.06)              # -, y range of (b)
ROI_PT       = 0.7                      # pt, ROI outline
MARK_PT      = 1.2                      # pt, interface positions on the image
THRESH_PT    = 0.8                      # pt, threshold lines in (b)
DROP_PT      = 0.6                      # pt, lines from the crossings down to the depth axis
OUTLINE_PT   = 1.0                      # pt, dark outline of text drawn on the image
LABEL_DX_MM  = 0.6                      # mm, inset of the "ROI" label; gap between the ROI's right side and the leaders
LEADER_MM    = 0.9                      # mm, lateral run of the leaders from the ROI's right side to the labels
LABEL_DEPTH_MM = (-3.0, 3.0)            # mm, depth of the "T = 0.25" and "T = 0.5" labels on the image (water, phantom)
C_ROI        = "#FFFFFF"                # ROI outline
C_BAND       = "#C8C8C8"                # range over rest frames
C_BAND_IQR   = "#8C8C8C"                # 25th to 75th percentile over rest frames
LS_T25       = (0, (3.0, 1.6))          # dash pattern of everything at T = 0.25


def load_table() -> dict:
    """Read the derived table.

    :returns: dict of the arrays written by `derive_interface_threshold.py`.
    """
    with np.load(ps.derived(TABLE + ".npz")) as z:
        return {k: z[k] for k in z.files}


def panel_image(ax: plt.Axes, tab: dict) -> None:
    """(a): the cropped frame with the ROI and the two interface positions.

    :param ax: the panel; its box must have the crop's aspect ratio.
    :param tab: derived table.
    """
    mm, z_ref, axis_col = float(tab["mm_per_px"]), float(tab["z_ref_px"]), float(tab["axis_col_px"])
    img = tab["image"]                                            # (n_row, n_col) uint8
    x0, y0 = int(tab["image_x0_px"]), int(tab["image_y0_px"])
    lat = lambda col: (col - axis_col) * mm                       # column coordinate -> lateral mm
    dep = lambda row: (row - z_ref) * mm                          # row coordinate -> depth mm
    # pixel (row, col) covers row - 0.5 .. row + 0.5
    ext = (lat(x0 - 0.5), lat(x0 + img.shape[1] - 0.5), dep(y0 + img.shape[0] - 0.5), dep(y0 - 0.5))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=ext, aspect="equal", interpolation="nearest", rasterized=True)

    rx0, rx1 = lat(float(tab["roi_x0_px"]) - 0.5), lat(float(tab["roi_x0_px"] + tab["roi_w_px"]) - 0.5)
    ry0, ry1 = dep(float(tab["rep_roi_y0_px"]) - 0.5), dep(float(tab["rep_roi_y0_px"] + tab["roi_h_px"]) - 0.5)
    ax.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, fill=False, ec=C_ROI, lw=ROI_PT))
    outline = [patheffects.withStroke(linewidth=OUTLINE_PT, foreground="black")]
    ax.text(rx0 + LABEL_DX_MM, ry0 + LABEL_DX_MM, "ROI", color=C_ROI, fontsize=ps.TICK_PT, va="top", ha="left")
    # labels beside the ROI, clear of the bright surface line, each joined to its line by a leader
    for z_px, ls, text, d_text in ((tab["rep_z25_px"], LS_T25, "T = 0.25", LABEL_DEPTH_MM[0]), (tab["rep_z5_px"], "-", "T = 0.5", LABEL_DEPTH_MM[1])):
        d = dep(float(z_px))
        ax.plot([rx0, rx1], [d, d], color=ps.C_EDGE, lw=MARK_PT, ls=ls, solid_capstyle="butt", dash_capstyle="butt")
        ax.annotate(text, xy=(rx1, d), xytext=(rx1 + LABEL_DX_MM + LEADER_MM, d_text), color=ps.C_EDGE, fontsize=ps.TICK_PT,
                    va="center", ha="left", path_effects=outline,
                    arrowprops=dict(arrowstyle="-", color=ps.C_EDGE, lw=DROP_PT, shrinkA=1.5, shrinkB=0))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("Lateral position (mm)", labelpad=2)
    ax.set_ylabel("Depth from interface (mm)", labelpad=2)
    ax.set_yticks(np.arange(-10, 11, 5))
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)


def panel_signal(ax: plt.Axes, tab: dict) -> None:
    """(b): the ROI signal of the frame shown over the spread of all rest frames, with both thresholds.

    :param ax: the panel.
    :param tab: derived table.
    """
    mm, z_ref = float(tab["mm_per_px"]), float(tab["z_ref_px"])
    q = {int(lv): tab["rest_q"][i] for i, lv in enumerate(tab["rest_q_levels"])}   # each (n_abs,)
    d_rest = (tab["rest_row"] - z_ref) * mm                       # (n_abs,) mm
    d_rep = (tab["rep_row"] - z_ref) * mm                         # (n_fine,) mm
    ax.fill_between(d_rest, q[0], q[100], color=C_BAND, lw=0, zorder=1)
    ax.fill_between(d_rest, q[25], q[75], color=C_BAND_IQR, lw=0, zorder=1.2)
    for T, ls in zip(tab["thresholds"], (LS_T25, "-")):
        ax.axhline(float(T), color=ps.C_THRESH, lw=THRESH_PT, ls=ls, zorder=1.5)
        ax.text(DEPTH_LIM_MM[0] + 0.12, float(T) + 0.015, "T = %g" % T, fontsize=ps.TICK_PT, color=ps.C_THRESH, va="bottom", ha="left")
    ax.plot(d_rep, tab["rep_signal"], color=ps.C_EDGE, lw=ps.LINE_PT + 0.5, zorder=2)
    ax.plot(d_rest, q[50], color=ps.C_ARM, lw=0.5, zorder=2.5)
    for z_px, T, ls, face in ((tab["rep_z25_px"], tab["thresholds"][0], LS_T25, "white"), (tab["rep_z5_px"], tab["thresholds"][1], "-", ps.C_EDGE)):
        d = (float(z_px) - z_ref) * mm
        ax.plot([d, d], [0, float(T)], color=ps.C_EDGE, lw=DROP_PT, ls=ls, zorder=1.8)
        ax.plot(d, float(T), "o", ms=ps.MARKER_PT, mfc=face, mec=ps.C_EDGE, mew=0.9, zorder=4)
    ax.set_xlim(*DEPTH_LIM_MM)
    ax.set_ylim(*SIGNAL_LIM)
    ax.set_xticks(np.arange(-4, 3, 1))
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_xlabel("Depth from interface (mm)", labelpad=2)
    ax.set_ylabel("Normalized ROI signal", labelpad=3)


def plot(tab: dict) -> plt.Figure:
    """Draw both panels at final printed size.

    :param tab: derived table, see `derive_interface_threshold.py`.
    :returns: the figure.
    """
    w, h = FIG_W_IN, FIG_H_IN
    fig = plt.figure(figsize=(w, h))
    top_in = h - TOP_IN
    img_h_in = IMG_W_IN * tab["image"].shape[0] / tab["image"].shape[1]
    ax_a = fig.add_axes([LEFT_IN / w, (top_in - img_h_in) / h, IMG_W_IN / w, img_h_in / h])
    b_left = LEFT_IN + IMG_W_IN + GAP_IN
    ax_b = fig.add_axes([b_left / w, BOTTOM_IN / h, (w - b_left - RIGHT_IN) / w, (top_in - BOTTOM_IN) / h])
    panel_image(ax_a, tab)
    panel_signal(ax_b, tab)
    ps.panel_label(ax_a, "(a)")
    ps.panel_label(ax_b, "(b)")

    # legend of (b) directly beneath it, one column, right-aligned with the panel
    handles = [Line2D([], [], color=ps.C_EDGE, lw=ps.LINE_PT + 0.5, label="Frame shown"),
               Line2D([], [], color=ps.C_ARM, lw=0.5, label="Rest frames, median"),
               Patch(facecolor=C_BAND_IQR, lw=0, label="Rest frames, 25th–75th percentile"),
               Patch(facecolor=C_BAND, lw=0, label="Rest frames, range"),
               Line2D([], [], color=ps.C_EDGE, marker="o", ms=ps.MARKER_PT, mfc="white", mec=ps.C_EDGE, mew=0.9, lw=DROP_PT, ls=LS_T25,
                      label="Interface, T = 0.25"),
               Line2D([], [], color=ps.C_EDGE, marker="o", ms=ps.MARKER_PT, mfc=ps.C_EDGE, mec=ps.C_EDGE, mew=0.9, lw=DROP_PT,
                      label="Interface, T = 0.5")]
    order = [0, 4, 5, 1, 2, 3]                                    # frame and crossings first, then the rest spread
    fig.legend(handles=[handles[i] for i in order], ncol=1, loc="upper right",
               bbox_to_anchor=((w - RIGHT_IN) / w, (BOTTOM_IN - LEGEND_GAP_IN) / h), labelspacing=0.25, handletextpad=0.6, borderaxespad=0.0)
    return fig


def main() -> None:
    """Build and save the figure (PNG at 600 dpi and PDF)."""
    ps.apply()
    ps.save(plot(load_table()), TABLE)


if __name__ == "__main__":
    main()
