"""Mean and standard deviation of the tau_3 crossings of the experiment 1 sweeps (Results, Sensitivity to Displacement).

Not a figure stage. Reads the raw sweep runs through `sweep_first_look.load_run`, prints one table,
and writes nothing. Crossings are those of `exp1_report.crossings`, threshold (a) (all quiet pulses,
k = 3), as in `derive_exp1_crossings.py`: one per half-pass, walking outward from home. Half-passes
already over threshold at home, or never crossing, are left out, as they are from the medians.

Per motion the two 100 Hz, 1 mm/s, +-3 mm runs are pooled (`RUNS`); the manuscript quotes the pooled
mean +- SD (sample SD, ddof = 1). Lateral x and rotation are reported from holds
(`derive_exp1_resolution.py`), which give one interpolated crossing per side and no spread.

    ~/.venvs/vpets_in_vitro/bin/python check_exp1_crossing_mean_sd.py
"""
import glob
import os
import sys

import numpy as np

import paper_style

sys.path.insert(0, paper_style.ANALYSIS_DIR)
from exp1_report import crossings          # noqa: E402
from sweep_first_look import load_run      # noqa: E402

EXP1_DIR = os.path.join(paper_style.RAW_DIR, "exp1", "15Nov26")
RUNS     = {"axial z": ("093513", "095704"),       # file times of the 100 Hz, 1 mm/s, +-3 mm sweep runs
            "lateral y": ("094058", "100826")}
MM_TO_UM = 1e3                                     # crossings of a translation run are in mm


def run_crossings_um(file_time: str) -> dict:
    """Valid tau_3 crossings of one sweep run, per side of home.

    :param file_time: HHMMSS suffix of the run file.
    :returns: {+1 | -1: (n_valid,) um}.
    """
    path, = glob.glob(os.path.join(EXP1_DIR, "*_%s.h5" % file_time))
    cr = crossings(load_run(path))["a"]
    out = {}
    for side in (-1, 1):
        x = cr[side]["x"] * MM_TO_UM                # (n_half,)
        out[side] = x[np.isfinite(x) & (x > 0)]
    return out


def main() -> None:
    """Print the per-side and pooled statistics."""
    print("motion     run     side   n   mean   SD  median (um)")
    for motion, times in RUNS.items():
        pooled = []
        for tm in times:
            for side, x in run_crossings_um(tm).items():
                pooled.append(x)
                print("%-9s  %s  %+d    %3d  %5.0f  %3.0f  %5.0f" % (motion, tm, side, len(x), x.mean(), x.std(ddof=1), np.median(x)))
        p = np.concatenate(pooled)                  # (n_pooled,)
        print("%-9s  pooled       %3d  %5.0f  %3.0f  %5.0f" % (motion, len(p), p.mean(), p.std(ddof=1), np.median(p)))


if __name__ == "__main__":
    main()
