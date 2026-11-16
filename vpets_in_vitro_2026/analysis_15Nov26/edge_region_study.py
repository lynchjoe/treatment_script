"""Regions of the breathing loop as seen by the B-mode edge tracker (Image18, 15 Nov 2026).

The counterpart of `resp_vpets_study.py` for the interface tracker of Thomas et al. 2021
(`edge_tracker.py`). The tracker outputs one number per image, the interface displacement dz_i along
the imaging depth, so a region's reference is a displacement value rather than a waveform: the
median dz_i of the reference breaths' images inside the region. On each test breath the region is
FOUND if an image inside it has |dz_i - reference| under k times the tracker's rest noise; a FALSE
MATCH is an image under that tolerance more than `GUARD_U` away in progress u (or at home). Regions,
progress u and thresholds k are defined exactly as in `resp_vpets_study.py`. The video is one run,
so its breaths are split: even-numbered breaths give the references, odd-numbered are the test, and
the reverse.

Nothing is added to the published tracker: the track is used image by image as recorded (30 per
second in the file, about 13.5 new images per second from the scanner), with no interpolation, and
no use of the direction of motion. A breath on which no image falls inside a region counts as a
miss and is tallied separately.

Truth is the arm log on the "shape" time alignment of `edge_tracker.py` (`t_arm_shape_s`), which
fits the logged axial motion best; the first-motion alignment is 80 ms earlier.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/edge_region_study.py
"""
import csv
import os

import numpy as np

from edge_tracker import arm_at, load_arm
from resp_vpets_study import AWAY_MM, BREATH_MM, BREATH_S, GUARD_U, HALF_U, HOME_MM, K_SIGMA, N_REGIONS, progress

HERE         = os.path.dirname(os.path.abspath(__file__))
TRACK_CSV    = os.path.join(HERE, "edge_track_image18_aligned.csv")
REST_STD_MM  = 0.0372           # mm, std of dz_i over the rests at home (edge_tracker_output.txt)


def load_track() -> dict:
    """Read the track and attach the logged position, progress u and breath index of every image.

    :returns: dict with t (s, arm trajectory clock), dz_mm, pos_mm (n, 3), dist_mm, u, breath, phase.
    """
    rows = list(csv.DictReader(open(TRACK_CSV)))
    t = np.array([float(r["t_arm_shape_s"]) for r in rows])
    dz = np.array([float(r["dz_i_mm"]) for r in rows])
    pos = arm_at(load_arm(), t)                                   # (n, 3) mm
    ok = np.isfinite(pos).all(1) & np.isfinite(dz)
    r = dict(t=t[ok], dz_mm=dz[ok], pos_mm=pos[ok], dist_mm=np.linalg.norm(pos[ok], axis=1), phase=np.ones(ok.sum(), int))
    r["u"], r["breath"] = progress(r)
    return r


def region_rows(r: dict, ref_parity: int) -> list:
    """Region study with the breaths of one parity as reference and the others as test.

    :param r: track from `load_track`.
    :param ref_parity: 0 or 1, breath index parity of the reference breaths.
    :returns: rows, one per (N, region, k).
    """
    gap = np.where(r["breath"] < 0, np.maximum.accumulate(r["breath"]) + 1, -1)   # rest index
    owner = np.where(r["breath"] >= 0, r["breath"], gap)
    is_ref, is_test = owner % 2 == ref_parity, owner % 2 != ref_parity
    test_breaths = np.unique(r["breath"][(r["breath"] >= 0) & is_test])
    test_rests = np.unique(gap[(gap >= 0) & is_test])
    rows = []
    for n in N_REGIONS:
        for j in range(n):
            if j == 0:
                inside = r["dist_mm"] < HOME_MM
                far = r["dist_mm"] > AWAY_MM
                groups, grp, uc = test_rests, np.where(inside, gap, -1), 0.0
            else:
                uc = j / n
                inside = np.abs(r["u"] - uc) < HALF_U
                far = ~(np.abs(r["u"] - uc) < GUARD_U)
                groups, grp = test_breaths, np.where(inside, r["breath"], -1)
            ref_val = np.median(r["dz_mm"][inside & is_ref])
            err = np.abs(r["dz_mm"] - ref_val)                    # (n,) mm
            best = np.array([err[grp == b].min() if (grp == b).any() else np.inf for b in groups])
            for k in K_SIGMA:
                tol = k * REST_STD_MM
                fm = far & is_test & (err < tol)
                rows.append(dict(ref_parity=ref_parity, n_regions=n, region=j, u=uc, k=k, tol_mm=tol, ref_dz_mm=ref_val,
                                 ref_spread_mm=r["dz_mm"][inside & is_ref].std(), passes=len(groups), no_image=int(np.isinf(best).sum()),
                                 found=int((best < tol).sum()), false_frac=fm.sum() / max((far & is_test).sum(), 1),
                                 false_far_mm=np.linalg.norm(r["pos_mm"][fm] - np.median(r["pos_mm"][inside & is_ref], axis=0), axis=1).max() if fm.any() else 0.0))
    return rows


def main() -> None:
    r = load_track()
    print("images %d, breaths %d, images per breath outside home: median %d" % (
        len(r["t"]), r["breath"].max() + 1, np.median(np.bincount(r["breath"][r["breath"] >= 0]))))
    rows = []
    for parity in (0, 1):
        rg = region_rows(r, parity)
        rows += rg
        print("\nreference breaths: %s" % ("even" if parity == 0 else "odd"))
        print("  N, k -> positions found on >90 %% of breaths / on any | found/passes (passes with no image inside) | worst false-match fraction, median false-match fraction")
        for n in N_REGIONS:
            for k in K_SIGMA:
                rs = [x for x in rg if x["n_regions"] == n and x["k"] == k]
                print("   N %2d k %2d (tol %.2f mm): %2d / %2d of %2d | %d/%d (%d) | false %.3f, %.3f" % (
                    n, k, rs[0]["tol_mm"], sum(x["found"] > 0.9 * x["passes"] for x in rs), sum(x["found"] > 0 for x in rs), n,
                    sum(x["found"] for x in rs), sum(x["passes"] for x in rs), sum(x["no_image"] for x in rs),
                    max(x["false_frac"] for x in rs), np.median([x["false_frac"] for x in rs])))
    with open(os.path.join(HERE, "edge_regions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in x.items()} for x in rows])


if __name__ == "__main__":
    main()
