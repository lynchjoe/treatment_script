"""Noise of the logged arm pose with the arm still, for the manuscript Methods.

For each run: the standard deviation of the logged fiducial position (`arm_log/p_m`) per axis and
of the logged rotation vector (`arm_log/rotvec`) per component, over the still (reference-phase)
recording. The window is `phases/reference` attribute `stream_result`, `t_first` to `t_last`, on
`arm_log/host_t`. Vectors pass through `paper_style.to_element_frame`; a sign change does not
alter a standard deviation, so the columns are x, y, z in either frame. Prints a markdown table
(copied into `methods_arm_noise.md`); writes nothing.

    ~/.venvs/vpets_in_vitro/bin/python derive_arm_noise.py
"""
import json
import os

import h5py
import numpy as np

import paper_style

RUNS = (("Exp. 1 axial z sweep", "exp1/15Nov26/exp1_stair-axial-sweep-r1-d67e72ad_live_100hz_093513.h5"),
        ("Exp. 1 lateral y sweep", "exp1/15Nov26/exp1_stair-lateral-y-sweep-r1-7a63b1e6_live_100hz_100826.h5"),
        ("Exp. 1 lateral x holds", "exp1/15Nov26/exp1_stair-lateral-x-r1-e00679de_live_100hz_114739.h5"),
        ("Exp. 1 rotation holds", "exp1/15Nov26/exp1_stair-rotation-r1-11d8c3e0_live_100hz_120058.h5"),
        ("Exp. 3 run 1", "exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_144756.h5"),
        ("Exp. 3 run 2", "exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_145013.h5"))


def still_noise(path: str) -> tuple:
    """Standard deviation of the logged pose over the still recording of one run.

    :param path: run file.
    :returns: (position SD (3,) um, rotation-vector SD (3,) millidegrees, samples, window s).
    """
    with h5py.File(path, "r") as f:
        t_arm = f["arm_log/host_t"][:]
        sr = json.loads(f["phases/reference"].attrs["stream_result"])
        m = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
        # frame correction: logged array frame -> element-table frame
        p_um = paper_style.to_element_frame(f["arm_log/p_m"][:][m]) * 1e6                       # (n, 3)
        rot_mdeg = np.rad2deg(paper_style.to_element_frame(f["arm_log/rotvec"][:][m])) * 1e3   # (n, 3)
    return p_um.std(0), rot_mdeg.std(0), int(m.sum()), sr["t_last"] - sr["t_first"]


def main() -> None:
    """Print the table."""
    print("| Run | File | Samples | x (µm) | y (µm) | z (µm) | rot x (m°) | rot y (m°) | rot z (m°) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, rel in RUNS:
        p, r, n, dur = still_noise(os.path.join(paper_style.RAW_DIR, rel))
        print("| %s | `%s` | %d (%.1f s) | %.1f | %.1f | %.1f | %.2f | %.2f | %.2f |" % (label, os.path.basename(rel)[-10:], n, dur, *p, *r))


if __name__ == "__main__":
    main()
