"""Least-squares fits of the still-hold L2 levels in `holds.csv` against the logged pose.

L2 near home is a squared distance between echoes, so to second order it is a quadratic form in
the pose error. Fits a constant plus chosen squares and cross terms of the logged fiducial offset
(x, y, z in units of 100 um, array frame; z is axial) and, for the rotation run, the logged angle
about z (units of 0.1 deg). Holds whose L2 changed inside the hold (more than 11 % of pulses far
above the median) are left out. Run `holds_first_look.py` first.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/holds_pose_fit.py
"""
import csv
import os

import numpy as np

HERE         = os.path.dirname(os.path.abspath(__file__))
MAX_SLIP     = 0.11             # -, holds with a larger far-above-median fraction are dropped


def col(rows: list, key: str) -> np.ndarray:
    """:returns: one CSV column as floats, (n,)."""
    return np.array([float(r[key]) for r in rows])


def fit(names: list, cols: list, y: np.ndarray, label: str) -> np.ndarray:
    """Fit y = const + sum(coef * col), print R2, residual and coefficients.

    :returns: coefficients, constant first.
    """
    a = np.column_stack([np.ones(len(y))] + cols)
    c, *_ = np.linalg.lstsq(a, y, rcond=None)
    res = y - a @ c
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print("  %-36s R2 %.3f  resid rms %.4f (max %.3f) | const %.4f | " % (label, r2, res.std(), np.abs(res).max(), c[0])
          + ", ".join("%s %.3g" % (n, v) for n, v in zip(names, c[1:])))
    return c


def main() -> None:
    rows = list(csv.DictReader(open(os.path.join(HERE, "holds.csv"))))
    for motion in ("lateral x", "rotation"):
        rs = [r for r in rows if r["motion"] == motion and float(r["slip_frac"]) < MAX_SLIP]
        x, y, z = (col(rs, k) / 100 for k in ("fid_x_um", "fid_y_um", "fid_z_um"))   # units of 100 um
        th = col(rs, "rot_z_mdeg") / 100                                              # units of 0.1 deg
        l2 = col(rs, "l2_median")
        home = col(rs, "level") == 0
        print("\n%s: %d holds kept; home holds %d, L2 %.4f to %.4f" % (motion, len(rs), home.sum(), l2[home].min(), l2[home].max()))
        fit(["x2"], [x[home] ** 2], l2[home], "home: x^2")
        fit(["z2"], [z[home] ** 2], l2[home], "home: z^2 (axial)")
        fit(["x2", "y2", "z2"], [x[home] ** 2, y[home] ** 2, z[home] ** 2], l2[home], "home: x^2, y^2, z^2")
        if motion == "lateral x":
            fit(["x2"], [x ** 2], l2, "all: x^2")
            fit(["x2", "z2"], [x ** 2, z ** 2], l2, "all: x^2, z^2")
            fit(["x2", "z2", "xz"], [x ** 2, z ** 2, x * z], l2, "all: x^2, z^2, xz")
        else:
            fit(["th2"], [th ** 2], l2, "all: angle^2")
            fit(["th2", "z2", "th*z"], [th ** 2, z ** 2, th * z], l2, "all: angle^2, z^2, angle*z")
            fit(["th2", "x2", "z2", "th*x", "th*z"], [th ** 2, x ** 2, z ** 2, th * x, th * z], l2, "all: angle^2, x^2, z^2, angle*x, angle*z")


if __name__ == "__main__":
    main()
