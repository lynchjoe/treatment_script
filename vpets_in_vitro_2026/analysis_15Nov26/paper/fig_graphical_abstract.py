"""Graphical abstract: Euclidean distance against logged offset for axial and lateral motion.

T-UFFC asks for a landscape graphical abstract of 660 x 295 px. Drawn at the size it has beside the
abstract (2.7 in wide), so the fonts are legible there; the PNG is large enough to be resampled.
Reads only derived/exp1_resolution.npz.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import paper_style as ps

C_LAT = "#D55E00"


def main():
    ps.apply()
    d = np.load(os.path.join(ps.DERIVED_DIR, "exp1_resolution.npz"), allow_pickle=True)
    w = 2.7
    fig, ax = plt.subplots(figsize=(w, w * 295 / 660))
    fig.subplots_adjust(left=0.2, right=0.955, top=0.96, bottom=0.3)
    for key, color, label in (("ax", ps.C_VPETS, "Axial"), ("ly", C_LAT, "Lateral")):
        c, q = d[key + "_bin_c"], d[key + "_bin_q"]
        ax.fill_between(c, q[:, 0], q[:, 2], color=color, alpha=0.22, lw=0)
        ax.plot(c, q[:, 1], color=color, lw=1.1, label=label)
    thr = float(np.mean([d["ax_thr"][0], d["ly_thr"][0]]))
    ax.axhline(thr, color=ps.C_THRESH, ls="--", lw=0.8)
    ax.text(-585, thr * 0.88, "threshold", fontsize=6.5, color=ps.C_THRESH, va="top", ha="left")
    ax.set_yscale("log"); ax.set_ylim(0.008, 3); ax.set_xlim(-600, 600)
    ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"])
    ax.set_xticks([-600, -300, 0, 300, 600])
    ax.tick_params(labelsize=6.5, length=2)
    ax.set_xlabel("Phantom offset from reference (µm)", fontsize=7, labelpad=1.5)
    ax.set_ylabel("Euclidean distance /\nreference energy", fontsize=7, labelpad=2)
    ax.legend(fontsize=6.5, loc="lower right", handlelength=1.2, borderaxespad=0.2, labelspacing=0.2)
    os.makedirs(ps.FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ps.FIG_DIR, f"graphical_abstract.{ext}"), dpi=1200 if ext == "png" else None)
    print("saved", os.path.join(ps.FIG_DIR, "graphical_abstract.png"))


if __name__ == "__main__":
    main()
