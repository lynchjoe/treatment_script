"""Derived table for the figure `exp1_resolution`: VPETS spatial resolution (experiment 1).

Two through-home sweeps (axial z, lateral y) and two still-hold runs (lateral x, rotation about
axial z). The normalised distance is the boards' squared L2 distance divided by the reference
energy. Thresholds come from the quiet reference phase of the same run: (a) mean + 3 SD over all
quiet pulses, (b) the same without the quiet pulses above `sweep_first_look.SLIP_L2`. Sweep
crossings use `exp1_report.crossings` unchanged (each pass split at the logged zero crossing, first
2 consecutive pulses over threshold walking outward, median and quartiles over half-passes per
side). Hold levels use the segmentation of `holds_first_look.load_holds` (planned-constant
stretches, last `USE_LAST_S`); the quartiles over the pulses of each hold are computed here.

Every logged position and rotation vector is passed through `paper_style.to_element_frame`, so
offsets, angles and the side of home (+ / -) are in the element-table frame. That flips the sign of
the lateral x and lateral y offsets and leaves axial z and a rotation about z unchanged.

Written to `derived/exp1_resolution.npz` (sweep panels prefixed `ax_`, `ly_`; hold panels `lx_`,
`rot_`):

    <sweep>_d_um, _dist        per pulse inside the plotted range: logged offset (um), normalised distance
    <sweep>_bin_c, _bin_q      bin centres (um) and (n_bin, 3) 25th / 50th / 75th percentile per bin
    <sweep>_thr                (2,) thresholds (a), (b)
    <sweep>_cross              (2, 2, 3): threshold (a, b) x side (-, +) x (median, q25, q75), um
    <sweep>_cross_n            (2, 2, 3): half-passes (total, with a crossing, already over at home)
    <sweep>_floor              (2, 2): (all, slip excluded) x (mean, SD) of the quiet phase
    <sweep>_run                (4,) rate (Hz), speed (mm/s), extent (mm), quiet-pulse slip fraction
    <hold>_offset              per hold: logged offset (um) or angle (deg), mean over the used window
    <hold>_level               per hold: planned level (mm or deg, element frame); 0 = home
    <hold>_q                   (n_hold, 3) 25th / 50th / 75th percentile of the normalised distance
    <hold>_n, _hold_s          pulses used per hold, planned hold duration (s)
    <hold>_thr, _floor         as for the sweeps
    <hold>_axis                (3,) motion axis from `trajectory_meta`
    all_ranges                 (4, 2, 2): motion (axial, lateral y, lateral x, rotation) x threshold
                               (a, b) x (min, max) of the per-side medians over every sweep run of
                               `exp1_resolution_table.csv` (um; deg for rotation)
    use_last_s                 hold window, s

    ~/.venvs/vpets_in_vitro/bin/python derive_exp1_resolution.py
"""
import csv
import json
import os
import sys

import h5py
import numpy as np

import paper_style

sys.path.insert(0, paper_style.ANALYSIS_DIR)
from exp1_report import crossings, hold_thresholds  # noqa: E402
from holds_first_look import USE_LAST_S, load_holds  # noqa: E402
from sweep_first_look import SLIP_L2, load_run  # noqa: E402

EXP1_DIR    = os.path.join(paper_style.RAW_DIR, "exp1", "15Nov26")
SWEEPS      = {"ax": "exp1_stair-axial-sweep-r1-d67e72ad_live_100hz_093513.h5",          # axial z, 1 mm/s
               "ly": "exp1_stair-lateral-y-sweep-r1-7a63b1e6_live_100hz_100826.h5"}      # lateral y, 1 mm/s
HOLDS       = {"lx": "exp1_stair-lateral-x-r1-e00679de_live_100hz_114739.h5",            # lateral x holds
               "rot": "exp1_stair-rotation-r1-11d8c3e0_live_100hz_120058.h5"}            # rotation holds
TABLE_CSV   = os.path.join(paper_style.ANALYSIS_DIR, "exp1_resolution_table.csv")

HALF_UM     = {"ax": 300.0, "ly": 900.0}    # um, plotted half-range of each sweep panel
N_BINS      = 36                            # bins across a sweep panel
MOTIONS     = ("axial", "lateral y", "lateral x", "rotation")   # order of `all_ranges`


def quartiles(v: np.ndarray) -> np.ndarray:
    """25th, 50th and 75th percentile of a sample.

    :param v: values, (n,).
    :returns: (3,) array, NaN when empty.
    """
    return np.percentile(v, [25, 50, 75]) if len(v) else np.full(3, np.nan)


def floor_stats(fl: np.ndarray) -> np.ndarray:
    """Mean and SD of the quiet phase, with and without the pulses above `SLIP_L2`.

    :param fl: normalised distance of the quiet pulses, (n_quiet,).
    :returns: (2, 2) array: (all, slip excluded) x (mean, SD).
    """
    body = fl[fl < SLIP_L2]                                       # (n_normal,)
    return np.array([[fl.mean(), fl.std()], [body.mean(), body.std()]])


def derive_sweep(path: str, half_um: float) -> dict:
    """Per-pulse cloud, binned quartiles, thresholds and crossings of one sweep run.

    :param path: run file.
    :param half_um: plotted half-range, um.
    :returns: dict of arrays without the panel prefix (see the module docstring).
    """
    r = load_run(path)
    cr = crossings(r)
    # frame correction: logged array frame -> element-table frame
    coord_um = paper_style.to_element_frame(r["p_um"]) @ r["axis"]              # (n_arm,)
    side_sign = float(paper_style.to_element_frame(r["axis"]) @ r["axis"])      # +1 or -1: logged side -> element side
    d_um = np.interp(r["t"], r["t_arm"], coord_um)                              # (n_pls,)
    m = (r["seg"] >= 0) & (np.abs(d_um) <= half_um)
    d_um, dist = d_um[m], r["l2"][m]                                            # (n_shown,) each
    edges = np.linspace(-half_um, half_um, N_BINS + 1)
    idx = np.digitize(d_um, edges) - 1
    bin_q = np.array([quartiles(dist[idx == i]) for i in range(N_BINS)])        # (n_bin, 3)
    cross = np.full((2, 2, 3), np.nan)
    cross_n = np.zeros((2, 2, 3), int)
    for i, lab in enumerate(("a", "b")):
        for s_logged in (-1, 1):
            c = cr[lab][s_logged]
            j = 0 if s_logged * side_sign < 0 else 1
            cross[i, j] = np.array([c["med"], c["q25"], c["q75"]]) * 1e3        # mm -> um
            cross_n[i, j] = (c["n"], c["n"] - c["n_no_cross"] - c["n_never_floor"], c["n_never_floor"])
    return dict(d_um=d_um.astype(np.float32), dist=dist.astype(np.float32), bin_c=0.5 * (edges[:-1] + edges[1:]), bin_q=bin_q,
                thr=np.array([cr["a"]["thr"], cr["b"]["thr"]]), cross=cross, cross_n=cross_n, floor=floor_stats(r["floor_ref"]),
                run=np.array([r["rate_hz"], r["speed"], r["extent"], np.mean(r["floor_ref"] > SLIP_L2)]))


def derive_holds(path: str) -> dict:
    """Quartiles of the normalised distance over the used window of every hold of one run.

    The hold windows are those of `load_holds`: its rows give the planned stretch (`t_mid`,
    `hold_s`) and the window is the last `USE_LAST_S` of it, on the pulse arrival stamps.

    :param path: run file.
    :returns: dict of arrays without the panel prefix (see the module docstring).
    """
    h = load_holds(path)
    with h5py.File(path, "r") as f:
        axis = np.array(json.loads(f["phases/test"].attrs["trajectory_meta"])["axis"], float)   # (3,)
    side_sign = float(paper_style.to_element_frame(axis) @ axis)
    thr = hold_thresholds(h)
    offset, level, q, n = [], [], [], []
    for row in h["rows"]:
        t1 = row["t_mid"] + 0.5 * row["hold_s"]
        use = (h["t"] >= t1 - USE_LAST_S) & (h["t"] <= t1)
        # frame correction: logged array frame -> element-table frame
        vec = paper_style.to_element_frame(row["ang_mdeg"] * 1e-3 if h["rot"] else row["fid_um"])   # deg or um
        offset.append(float(vec @ axis))
        level.append(side_sign * row["level"])
        q.append(quartiles(h["l2"][use]))
        n.append(int(use.sum()))
        assert n[-1] == row["n"] and np.isclose(q[-1][1], row["l2_med"])
    return dict(offset=np.array(offset), level=np.array(level), q=np.array(q), n=np.array(n),
                hold_s=np.array([row["hold_s"] for row in h["rows"]]), thr=np.array([thr["a"], thr["b"]]),
                floor=floor_stats(h["floor_ref"]), axis=axis)


def all_run_ranges() -> np.ndarray:
    """Range of the per-side median crossings over every sweep run of the resolution table.

    :returns: (4, 2, 2) array: motion (`MOTIONS`) x threshold (a, b) x (min, max); um, deg for rotation.
    """
    with open(TABLE_CSV) as fh:
        rows = list(csv.DictReader(fh))
    out = np.full((len(MOTIONS), 2, 2), np.nan)
    for i, motion in enumerate(MOTIONS):
        for j, lab in enumerate(("a", "b")):
            v = np.array([float(r[lab + side + "_med"]) for r in rows if r["motion"] == motion for side in ("_plus", "_minus")])
            out[i, j] = np.nanmin(v), np.nanmax(v)
    return out


def main() -> None:
    """Write the table and print the caption numbers."""
    out = dict(use_last_s=USE_LAST_S, all_ranges=all_run_ranges())
    for key, name in SWEEPS.items():
        d = derive_sweep(os.path.join(EXP1_DIR, name), HALF_UM[key])
        out.update({"%s_%s" % (key, k): v for k, v in d.items()})
        print("\n%s  %s  rate %g Hz, speed %g mm/s, extent +-%g mm, slip fraction %.3f, pulses shown %d" % (key, name, *d["run"], len(d["dist"])))
        print("  floor all %.4f +- %.4f | slip excluded %.4f +- %.4f | thr (a) %.4f (b) %.4f" % (*d["floor"].ravel(), *d["thr"]))
        for i, lab in enumerate("ab"):
            for j, side in enumerate("-+"):
                print("  (%s) %s side: %.0f [%.0f, %.0f] um, half-passes %d, crossing %d, over at home %d" % (
                    lab, side, *d["cross"][i, j], *d["cross_n"][i, j]))
    for key, name in HOLDS.items():
        d = derive_holds(os.path.join(EXP1_DIR, name))
        out.update({"%s_%s" % (key, k): v for k, v in d.items()})
        print("\n%s  %s  axis %s  holds %d, hold %.1f-%.1f s, pulses used %d-%d" % (
            key, name, d["axis"], len(d["n"]), d["hold_s"].min(), d["hold_s"].max(), d["n"].min(), d["n"].max()))
        print("  floor all %.4f +- %.4f | slip excluded %.4f +- %.4f | thr (a) %.4f (b) %.4f" % (*d["floor"].ravel(), *d["thr"]))
        for lev in np.unique(d["level"]):
            m = d["level"] == lev
            print("  level %+.2f: n %d | logged %s | median %s | over (a) %d, over (b) %d" % (
                lev, m.sum(), np.array2string(d["offset"][m], precision=3), np.array2string(d["q"][m, 1], precision=4),
                (d["q"][m, 1] > d["thr"][0]).sum(), (d["q"][m, 1] > d["thr"][1]).sum()))
    print("\nall sweep runs, range of per-side medians (min, max): threshold (a), (b)")
    for i, motion in enumerate(MOTIONS):
        print("  %-9s (a) %.3g-%.3g  (b) %.3g-%.3g" % (motion, *out["all_ranges"][i, 0], *out["all_ranges"][i, 1]))
    np.savez(paper_style.derived("exp1_resolution.npz"), **out)


if __name__ == "__main__":
    main()
