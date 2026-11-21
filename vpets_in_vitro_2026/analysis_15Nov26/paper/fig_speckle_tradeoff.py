"""Speckle-tracking trade-off figure: latency per estimate and rest noise for 25 sub-aperture layouts.

Reads `derived/speckle_tradeoff.csv` (written by `derive_speckle_tradeoff.py`) and nothing else.
Single column, two stacked panels: (a) latency per estimate against elements per sub-aperture, one
line per number of sub-apertures; (b) rest noise against latency, colour by number of sub-apertures
and marker shape by elements per sub-aperture. The layout `OUTLIER` is drawn hollow in (b).

    ~/.venvs/vpets_in_vitro/bin/python fig_speckle_tradeoff.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

import paper_style as ps

FIG_H_IN   = 4.6                        # in, figure height
LEFT_IN    = 0.58                       # in, left margin
RIGHT_IN   = 0.10                       # in, right margin
BOTTOM_IN  = 0.44                       # in, bottom margin
TOP_IN     = 0.42                       # in, top margin, holds the legend of (a)
GAP_IN     = 0.92                       # in, between the panels, holds the x label of (a) and the legend of (b)
OUTLIER    = (12, 3)                    # (sub-apertures, elements), drawn hollow in (b)
SHAPES     = ("o", "s", "^", "D", "v")  # marker per elements-per-sub-aperture level
NOISE_LIM  = (0.02, 0.22)               # mm, y range of (b)
NOISE_TICK = (0.02, 0.05, 0.1, 0.2)     # mm, labelled ticks of (b)


def fig_speckle_tradeoff(t: np.ndarray) -> plt.Figure:
    """Draw the two panels.

    :param t: structured array of `speckle_tradeoff.csv` (one row per layout).
    :returns: the figure, at final printed size.
    """
    w, h = ps.SINGLE_W_IN, FIG_H_IN
    ax_h = (h - BOTTOM_IN - TOP_IN - GAP_IN) / 2
    fig = plt.figure(figsize=(w, h))
    box = lambda y0: [LEFT_IN / w, y0 / h, (w - LEFT_IN - RIGHT_IN) / w, ax_h / h]
    ax_a, ax_b = fig.add_axes(box(BOTTOM_IN + ax_h + GAP_IN)), fig.add_axes(box(BOTTOM_IN))
    subs, els = np.unique(t["n_sub"]), np.unique(t["n_el"])
    for s, col in zip(subs, ps.SEQ_COLORS):
        m = t["n_sub"] == s
        ax_a.plot(t["n_el"][m], t["total_ms"][m], "o-", color=col, ms=3.5, label="%d" % s)
        for e, mk in zip(els, SHAPES):
            r = t[m & (t["n_el"] == e)]
            ax_b.plot(r["total_ms"], r["noise_mm"], mk, color=col, ms=ps.MARKER_PT, mew=0.8, ls="none",
                      mfc="white" if (s, e) == OUTLIER else col)
    ax_a.set_xticks(els)
    ax_a.set_ylim(0, None)
    ax_a.set_xlabel("Elements per sub-aperture")
    ax_a.set_ylabel("Modelled time per estimate (ms)")
    ax_a.legend(title="Sub-apertures", ncol=len(subs), loc="lower center", bbox_to_anchor=(0.54, 1.0), columnspacing=1.0,
                handlelength=1.2, handletextpad=0.4, title_fontsize=ps.TICK_PT, borderaxespad=0.2)
    ax_b.set_yscale("log")
    ax_b.set_ylim(*NOISE_LIM)
    ax_b.set_yticks(NOISE_TICK)
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: "%g" % v))
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xlim(0, None)
    ax_b.set_xlabel("Modelled time per estimate (ms)")
    ax_b.set_ylabel("Rest noise (mm)")
    handles = [Line2D([], [], marker=mk, color=ps.C_THRESH, ls="none", ms=ps.MARKER_PT, label="%d" % e) for e, mk in zip(els, SHAPES)]
    ax_b.legend(handles=handles, title="Elements per sub-aperture", ncol=len(els), loc="lower center", bbox_to_anchor=(0.54, 1.0),
                columnspacing=1.0, handletextpad=0.1, title_fontsize=ps.TICK_PT, borderaxespad=0.2)
    ps.panel_label(ax_a, "(a)")
    ps.panel_label(ax_b, "(b)")
    return fig


def main() -> None:
    ps.apply()
    t = np.genfromtxt(ps.derived("speckle_tradeoff.csv"), delimiter=",", names=True)
    ps.save(fig_speckle_tradeoff(t), "speckle_tradeoff")


if __name__ == "__main__":
    main()
