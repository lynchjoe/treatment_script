"""Speckle tracking: latency against receptive field for the 25 sub-aperture layouts (15 Nov 2026).

Reads `speckle_compare.csv` (written by `speckle_compare.py`) and draws, per layout: total latency
(sequential acquisition + RF transfer + host computation) against the calculated focal width of one
sub-aperture; the logged distance at which the echo decorrelates against that width; and the
displacement at which motion onset is detected against latency.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/speckle_tradeoff_fig.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE    = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures", "speckle")
K_ONSET = 5                     # -, onset threshold shown, in noise units


def fig_tradeoff(rows: list) -> plt.Figure:
    """Three panels of the latency / receptive-field trade-off.

    :param rows: rows of `speckle_compare.csv` as dicts of strings.
    :returns: the figure.
    """
    n_sub = np.array([int(r["n_sub"]) for r in rows])
    n_el = np.array([int(r["n_el"]) for r in rows])
    width = np.array([float(r["focal_width_oneway_mm"]) for r in rows])
    total = np.array([float(r["total_ms"]) for r in rows])
    rho = np.array([float(r["rho09_mm"]) for r in rows])
    onset = np.array([float(r["onset_k%d_disp_mm" % K_ONSET]) for r in rows])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for k, s in enumerate(np.unique(n_sub)):
        m = n_sub == s
        ax[0].plot(width[m], total[m], "o-", color="C%d" % k, label="%d sub-apertures" % s)
        ax[1].plot(width[m], rho[m], "o-", color="C%d" % k)
        ax[2].plot(total[m], onset[m], "o", color="C%d" % k)
        for w, t, e in zip(width[m], total[m], n_el[m]):
            ax[0].annotate("%d" % e, (w, t), textcoords="offset points", xytext=(4, 3), fontsize=7)
    ax[0].set_xlabel("calculated -6 dB focal width of one sub-aperture (mm)")
    ax[0].set_ylabel("latency per estimate (ms): acquisition + transfer + computation")
    ax[0].set_title("labels: elements per sub-aperture", fontsize=9)
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("calculated -6 dB focal width of one sub-aperture (mm)")
    ax[1].set_ylabel("logged distance from home where correlation with home < 0.9 (mm)")
    ax[2].set_xlabel("latency per estimate (ms)")
    ax[2].set_ylabel("logged 3-D displacement at onset detection, %d noise units (mm)" % K_ONSET)
    ax[2].set_yscale("log")
    fig.suptitle("Sub-aperture speckle tracking on the exp2 breathing runs: 25 layouts", fontsize=10)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    rows = list(csv.DictReader(open(os.path.join(HERE, "speckle_compare.csv"))))
    fig = fig_tradeoff(rows)
    fig.savefig(os.path.join(FIG_DIR, "speckle_latency_tradeoff.png"), dpi=120)
