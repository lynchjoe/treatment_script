"""Derived table for the figure `exp1_resolution`: VPETS spatial resolution (experiment 1).

Two through-home sweeps (axial z, lateral y) and two still-hold runs (lateral x, rotation about
axial z). The normalised distance is the boards' squared L2 distance divided by the reference
energy. Thresholds come from the quiet reference phase of the same run: (a) mean + 3 SD over all
quiet pulses, (b) the same without the quiet pulses above `sweep_first_look.SLIP_L2`. Sweep
crossings use `exp1_report.crossings` unchanged (each pass split at the logged zero crossing, first
2 consecutive pulses over threshold walking outward, median and quartiles over half-passes per
side). Hold levels use the segmentation of `holds_first_look.load_holds` (planned-constant
stretches, last `USE_LAST_S`); the quartiles over the pulses of each hold are computed here.

The hold panels are drawn in the style of the sweep panels, so the holds are also reduced to
groups: the pulses of the three visits to one commanded offset are pooled into one group, all home
holds into one group at zero. A group sits at the median logged offset of its pulses and carries
the 25th / 50th / 75th percentile of their normalised distance. The median line is the straight
line between neighbouring groups on a log distance axis; its crossing of threshold (a) is found on
each side of home (`line_crossings`) both on the log and on the linear distance axis. A crossing
is flagged clean only if (1) the line crosses the threshold once on that side, (2) every visit of
the group just inside the crossing has its own median under the threshold and every visit of the
group just outside has it over, and (3) the two sides of the panel differ by less than
`SIDE_RATIO_MAX`. The groups are 0.1 mm / 0.1 deg apart, so a crossing is located no better than
the two groups that bracket it; `cross_bracket` stores them.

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
    <hold>_pulse_x, _pulse_dist  every `PULSE_STRIDE`-th pulse of the used hold windows: logged offset
                               (um) or angle (deg) at the pulse, normalised distance
    <hold>_grp_level, _grp_x   per group (ascending): commanded level (mm or deg), median logged offset
    <hold>_grp_q               (n_grp, 3) 25th / 50th / 75th percentile over the pooled pulses
    <hold>_grp_n, _grp_visits  pulses and holds pooled per group
    <hold>_grp_visit_med       (n_grp, 2) lowest and highest per-visit median of the group
    <hold>_cross               (2, 2): side (-, +) x (log, linear distance axis); distance from home of
                               the first crossing of threshold (a) by the median line, um or deg
    <hold>_cross_n             (2,) crossings of threshold (a) by the median line per side
    <hold>_cross_bracket       (2, 2) logged offset of the groups just inside and just outside
    <hold>_cross_visits        (2, 2) visits of the inside group under, of the outside group over (a)
    <hold>_cross_loo           (2, 2) min, max of the log-axis crossing with one visit of a bracketing
                               group left out (NaN if the line then never crosses)
    <hold>_cross_clean         (2,) bool, the three conditions above
    <hold>_axis                (3,) motion axis from `trajectory_meta`
    all_ranges                 (4, 2, 2): motion (axial, lateral y, lateral x, rotation) x threshold
                               (a, b) x (min, max) of the per-side medians over every sweep run of
                               `exp1_resolution_table.csv` (um; deg for rotation)
    use_last_s                 hold window, s
    pulse_stride               thinning of the per-pulse hold arrays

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
PULSE_STRIDE = 8                            # pulses, every n-th hold pulse is kept for the figure's dots
SIDE_RATIO_MAX = 2.0                        # -, hold crossings of the two sides further apart than this factor are not clean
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


def group_holds(level: np.ndarray, hold: np.ndarray, x: np.ndarray, dist: np.ndarray, skip: int = -1) -> dict:
    """Pool the pulses of all holds at one commanded level into one group.

    :param level: commanded level of each hold (element frame; 0 = home), (n_hold,).
    :param hold: hold index of each pulse, (n_pls,).
    :param x: logged offset or angle at each pulse, (n_pls,).
    :param dist: normalised distance of each pulse, (n_pls,).
    :param skip: index of one hold to leave out, -1 for none.
    :returns: dict with level, x (median logged offset), q (n_grp, 3), n, visits, visit_med
              (n_grp, 2: lowest and highest per-visit median), ascending in level.
    """
    out = dict(level=[], x=[], q=[], n=[], visits=[], visit_med=[])
    for lev in np.unique(level):
        holds = [i for i in np.flatnonzero(level == lev) if i != skip]
        m = np.isin(hold, holds)                                                # (n_pls,)
        vm = [np.median(dist[hold == i]) for i in holds]
        for k, v in zip(out, (lev, np.median(x[m]), quartiles(dist[m]), m.sum(), len(holds), (min(vm), max(vm)))):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def line_crossings(x: np.ndarray, med: np.ndarray, thr: float, side: int) -> tuple:
    """Crossings of a threshold by the piecewise-linear median line, walking outward from home.

    :param x: group positions, ascending, (n_grp,); the home group is the one nearest zero.
    :param med: group medians, (n_grp,).
    :param thr: threshold on the normalised distance.
    :param side: -1 or +1, the side of home to walk.
    :returns: (first crossing distance from home interpolated on a log distance axis, the same on a
              linear axis, number of crossings, index of the group just inside the first crossing,
              index of the group just outside); NaN and -1 when the line never crosses.
    """
    i_home = int(np.argmin(np.abs(x)))
    order = np.arange(i_home, len(x)) if side > 0 else np.arange(i_home, -1, -1)
    over = med[order] > thr
    flips = np.flatnonzero(over[1:] != over[:-1])
    if flips.size == 0 or over[0]:
        return np.nan, np.nan, int(flips.size), -1, -1
    i, j = order[flips[0]], order[flips[0] + 1]
    f_log = np.log(thr / med[i]) / np.log(med[j] / med[i])
    f_lin = (thr - med[i]) / (med[j] - med[i])
    return abs(x[i] + f_log * (x[j] - x[i])), abs(x[i] + f_lin * (x[j] - x[i])), int(flips.size), int(i), int(j)


def hold_crossings(level: np.ndarray, hold: np.ndarray, x: np.ndarray, dist: np.ndarray, grp: dict, thr: float) -> dict:
    """Threshold crossings of the pooled median line on each side of home, with their checks.

    :param level: commanded level of each hold, (n_hold,).
    :param hold: hold index of each pulse, (n_pls,).
    :param x: logged offset or angle at each pulse, (n_pls,).
    :param dist: normalised distance of each pulse, (n_pls,).
    :param grp: `group_holds` of all holds.
    :param thr: threshold (a).
    :returns: dict of cross (2, 2), cross_n, cross_bracket, cross_visits, cross_loo, cross_clean
              (see the module docstring).
    """
    cross, n_cross = np.full((2, 2), np.nan), np.zeros(2, int)
    bracket, visits, loo = np.full((2, 2), np.nan), np.zeros((2, 2), int), np.full((2, 2), np.nan)
    unanimous = np.zeros(2, bool)
    for s, side in enumerate((-1, 1)):
        c_log, c_lin, n_cross[s], i, j = line_crossings(grp["x"], grp["q"][:, 1], thr, side)
        cross[s] = c_log, c_lin
        if i < 0:
            continue
        bracket[s] = grp["x"][i], grp["x"][j]
        visits[s] = [sum(np.median(dist[hold == h]) < thr for h in np.flatnonzero(level == grp["level"][k])) if k == i else
                     sum(np.median(dist[hold == h]) > thr for h in np.flatnonzero(level == grp["level"][k])) for k in (i, j)]
        unanimous[s] = visits[s, 0] == grp["visits"][i] and visits[s, 1] == grp["visits"][j]
        # leave one visit of either bracketing group out and cross again
        left = []
        for h in np.flatnonzero(np.isin(level, grp["level"][[i, j]]) & (level != 0)):
            g = group_holds(level, hold, x, dist, skip=h)
            left.append(line_crossings(g["x"], g["q"][:, 1], thr, side)[0])
        loo[s] = (np.nanmin(left), np.nanmax(left)) if np.isfinite(left).all() else (np.nan, np.nan)
    ratio = cross[:, 0].max() / cross[:, 0].min()
    clean = (n_cross == 1) & unanimous & bool(ratio <= SIDE_RATIO_MAX)
    return dict(cross=cross, cross_n=n_cross, cross_bracket=bracket, cross_visits=visits, cross_loo=loo, cross_clean=clean)


def derive_holds(path: str) -> dict:
    """Per-hold quartiles, pooled groups, thinned pulses and line crossings of one hold run.

    The hold windows are those of `load_holds`: its rows give the planned stretch (`t_mid`,
    `hold_s`) and the window is the last `USE_LAST_S` of it, on the pulse arrival stamps. The
    per-pulse logged coordinate is `load_holds`' `d` (arm log interpolated to the pulse stamps);
    the motion axes are coordinate axes, so the frame correction of a projection on the axis is
    its sign (`side_sign`, asserted).

    :param path: run file.
    :returns: dict of arrays without the panel prefix (see the module docstring).
    """
    h = load_holds(path)
    with h5py.File(path, "r") as f:
        axis = np.array(json.loads(f["phases/test"].attrs["trajectory_meta"])["axis"], float)   # (3,)
    side_sign = float(paper_style.to_element_frame(axis) @ axis)
    assert np.isclose(abs(side_sign), 1.0) and np.count_nonzero(axis) == 1
    thr = hold_thresholds(h)
    # frame correction: logged array frame -> element-table frame; mm -> um for translation
    x_pls = side_sign * h["d"] * (1.0 if h["rot"] else 1e3)                     # (n_pls,) deg or um
    offset, level, q, n, p_x, p_dist, p_hold = [], [], [], [], [], [], []
    for i, row in enumerate(h["rows"]):
        t1 = row["t_mid"] + 0.5 * row["hold_s"]
        use = (h["t"] >= t1 - USE_LAST_S) & (h["t"] <= t1)
        # frame correction: logged array frame -> element-table frame
        vec = paper_style.to_element_frame(row["ang_mdeg"] * 1e-3 if h["rot"] else row["fid_um"])   # deg or um
        offset.append(float(vec @ axis))
        level.append(side_sign * row["level"] + 0.0)                            # + 0.0 turns -0.0 into 0.0
        q.append(quartiles(h["l2"][use]))
        n.append(int(use.sum()))
        assert n[-1] == row["n"] and np.isclose(q[-1][1], row["l2_med"])
        p_x.append(x_pls[use])
        p_dist.append(h["l2"][use])
        p_hold.append(np.full(n[-1], i))
    level = np.array(level)
    p_x, p_dist, p_hold = np.concatenate(p_x), np.concatenate(p_dist), np.concatenate(p_hold)   # (n_pls_used,) each
    grp = group_holds(level, p_hold, p_x, p_dist)
    out = dict(offset=np.array(offset), level=level, q=np.array(q), n=np.array(n),
               hold_s=np.array([row["hold_s"] for row in h["rows"]]), thr=np.array([thr["a"], thr["b"]]),
               floor=floor_stats(h["floor_ref"]), axis=axis,
               pulse_x=p_x[::PULSE_STRIDE].astype(np.float32), pulse_dist=p_dist[::PULSE_STRIDE].astype(np.float32))
    out.update({"grp_" + k: v for k, v in grp.items()})
    out.update(hold_crossings(level, p_hold, p_x, p_dist, grp, thr["a"]))
    return out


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
    out = dict(use_last_s=USE_LAST_S, pulse_stride=PULSE_STRIDE, all_ranges=all_run_ranges())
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
        print("  pooled groups (dots kept: %d of %d pulses)" % (len(d["pulse_x"]), d["n"].sum()))
        for g in range(len(d["grp_level"])):
            print("    level %+.2f: holds %2d, pulses %5d, logged %+.4g, quartiles %.4f %.4f %.4f, visit medians %.3f-%.3f" % (
                d["grp_level"][g], d["grp_visits"][g], d["grp_n"][g], d["grp_x"][g], *d["grp_q"][g], *d["grp_visit_med"][g]))
        for j, side in enumerate("-+"):
            print("  median line x threshold (a), %s side: log axis %.4g, linear axis %.4g | crossings %d | between groups at %+.4g and %+.4g | "
                  "inside visits under %d, outside visits over %d | one visit left out: %.4g to %.4g | clean %s" % (
                      side, *d["cross"][j], d["cross_n"][j], *d["cross_bracket"][j], *d["cross_visits"][j], *d["cross_loo"][j], d["cross_clean"][j]))
        print("  side ratio of the log-axis crossings: %.2f (limit %.1f)" % (d["cross"][:, 0].max() / d["cross"][:, 0].min(), SIDE_RATIO_MAX))
    print("\nall sweep runs, range of per-side medians (min, max): threshold (a), (b)")
    for i, motion in enumerate(MOTIONS):
        print("  %-9s (a) %.3g-%.3g  (b) %.3g-%.3g" % (motion, *out["all_ranges"][i, 0], *out["all_ranges"][i, 1]))
    np.savez(paper_style.derived("exp1_resolution.npz"), **out)


if __name__ == "__main__":
    main()
