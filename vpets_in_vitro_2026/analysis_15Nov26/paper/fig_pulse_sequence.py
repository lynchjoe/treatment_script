"""Schematic of the two pulse sequences: (a) reference collection, (b) gated treatment.

Not data: a drawing. Time is schematic (interrogation pulses 10-100 ms apart, a breath of a few
seconds); pulse heights are not to scale.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import paper_style as ps

C_INT = "#E69F00"      # interrogation pulse
C_RX = "#009E73"       # echo record
C_TX = "#111111"       # therapy pulse
C_DWELL = "#E8EEF4"    # dwell-phase shading
T_END = 17.0
BREATHS = ((3.0, 7.0), (10.0, 14.0))          # schematic inhale/exhale intervals


def displacement(t):
    d = np.zeros_like(t)
    for a, b in BREATHS:
        m = (t >= a) & (t <= b)
        d[m] = 0.5 * (1 - np.cos(2 * np.pi * (t[m] - a) / (b - a)))
    return d


def in_dwell(t):
    return not any(a - 0.05 <= t <= b + 0.05 for a, b in BREATHS)


def panel(ax, therapy, letter, title):
    t = np.linspace(0, T_END, 800)
    for a, b in ((0, BREATHS[0][0]), (BREATHS[0][1], BREATHS[1][0]), (BREATHS[1][1], T_END)):
        ax.add_patch(Rectangle((a, 0), b - a, 2.05, fc=C_DWELL, ec="none", zorder=0))
    ax.plot(t, 1.35 + 0.55 * displacement(t), color="#555555", lw=1.0)
    ax.text(0.15, 1.29, "Tissue displacement", fontsize=ps.TICK_PT - 1, color="#555555", va="top")
    for ti in np.arange(0.45, T_END - 0.3, 1.0):
        ax.plot([ti, ti], [0, 0.42], color=C_INT, lw=1.6, solid_capstyle="butt")
        ax.add_patch(Rectangle((ti + 0.14, 0), 0.34, 0.30, fc=C_RX, ec="none"))
        if therapy and in_dwell(ti) and in_dwell(ti + 0.7):
            ax.plot([ti + 0.7, ti + 0.7], [0, 0.85], color=C_TX, lw=1.8, solid_capstyle="butt")
    ax.plot([0, T_END], [0, 0], color="black", lw=0.8)
    for (a, b), lab in zip(((0, 3), (3, 7), (7, 10), (10, 14), (14, T_END)),
                           ("Dwell", "Inhale / exhale", "Dwell", "Inhale / exhale", "Dwell")):
        ax.text(0.5 * (a + b), 2.13, lab, fontsize=ps.TICK_PT - 1, ha="center", va="bottom")
    ax.text(-0.02, 1.16, letter, transform=ax.transAxes, fontsize=ps.LABEL_PT, fontweight="bold", va="bottom")
    ax.text(0.07, 1.16, title, transform=ax.transAxes, fontsize=ps.LABEL_PT, va="bottom")
    ax.set_xlim(0, T_END); ax.set_ylim(-0.6, 2.1)
    ax.set_axis_off()


def main():
    ps.apply()
    fig, (a, b) = plt.subplots(2, 1, figsize=(ps.SINGLE_W_IN, 3.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.03, hspace=0.62)
    panel(a, False, "(a)", "Reference collection")
    panel(b, True, "(b)", "Gated treatment")
    # interval between interrogations
    a.annotate("", xy=(4.45, -0.13), xytext=(5.45, -0.13), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0))
    a.text(4.95, -0.3, "10–100 ms", fontsize=ps.TICK_PT - 1, ha="center", va="top")
    a.text(T_END, -0.3, "Time", fontsize=ps.TICK_PT - 1, ha="right", va="top")
    b.text(T_END, -0.3, "Time", fontsize=ps.TICK_PT - 1, ha="right", va="top")
    handles = [plt.Line2D([], [], color=C_INT, lw=1.6), Rectangle((0, 0), 1, 1, fc=C_RX, ec="none"),
               plt.Line2D([], [], color=C_TX, lw=1.8)]
    fig.legend(handles, ["Interrogation pulse", "Echoes recorded", "Therapy pulse"], loc="upper center", ncol=3,
               fontsize=ps.TICK_PT - 0.5, handlelength=1.1, columnspacing=1.0, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    os.makedirs(ps.FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ps.FIG_DIR, f"pulse_sequence.{ext}"), dpi=ps.PNG_DPI)
    print("saved", os.path.join(ps.FIG_DIR, "pulse_sequence.png"))


if __name__ == "__main__":
    main()
