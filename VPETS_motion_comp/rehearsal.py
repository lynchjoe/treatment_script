"""Rehearsal analysis of treat.py run files: targeting (hardware test H10) and what the treatment
does to the speckle (H11) (docs/hardware_tests.md 4, N3).

Input is one treat.py run file (any arm, either variant, ``no_cavitate`` or ``cavitate``) on the
breathing path. Everything it needs is in that file: the ``treat`` phase's frame log
(treat.FRAME_KEYS), the arm log, and params["treat"] (refs: threshold, target_A_m, phase; resp:
the breathing path's shape; steering: cloud_mm, n_locs; params: pulses_per_loc, frame_prf_hz).
``--refs`` only checks that an I3 file is the one the run used (sha256); nothing is read from it.

Per frame, the phantom's true state is the arm log interpolated at the frame's host_t (arrival of
the interrogation's result), as hw_loop.analyse does. arm_log p_m is the
phantom point's position in A, zero at home, and rotvec its rotation from home (common/geometry.py
module docstring), so the fiducial, at home_A_m = target_A_m[0] at rest (references.py step 6),
is at R h + p and has moved d = R h + p - h. host_t is not the instant the treatment pulse fires:
that follows the resume, decide_t - host_t later plus the board turnaround (reported as
decide_latency_*; ~2 ms at ~30 mm/s peak speed is ~0.06 mm).

H10, targeting. A fired frame steers at target_A_m[slot] (slot 0 = home for ``none`` and ``gated``),
so the phantom point under the cube's centre is off by err = d - (target_A_m[slot] - home). That
error splits exactly into selection + target error with the nominal pose n_k = the unscaled breath
at reference k's own phase (breathing.excursion_pose, rebuilt from the run's recorded ``resp``;
NaN phase = rest = home):

    err = (d - n_k)  +  (n_k - (target_A_m[k] - home))
          selection      target (pigMotion + registration, I1)

A large selection error with a small target error is VPETS choosing the wrong reference (or the
breath differing from nominal by its 0.9-1.1 scales); the reverse is pigMotion's trajectory or
T_AW. The same split is also reported over every active frame whose decision selected a
reference, whatever the arm fired ("selected_frames"), so a ``none`` run says where ``comp``
would have fired on the same distances. Within tolerance = inside the ellipsoid of semi-axes
TARGET_TOL_FRAC_CLOUD x steering cloud_mm (cloud (2, 2, 4) mm -> (1, 1, 2) mm).

Fire fraction and time: frames are "active" up to the row that stamped RUN = 0 (the dose done or
the run stopped; later rows only finish the pass). want_fraction (the arm's wish before the dose
cap, over active valid-or-not frames) is what treat.DUTY_GUESS guesses; projected_treatment_time_s
= n_locs x pulses_per_loc / (measured frame rate x want_fraction). treat.summarize's own numbers
(fire_fraction over every row, frame_rate_hz, treatment_time_s, selected_hist) are copied in as
"summary", not recomputed.

H11, the speckle. Dwell frames are those with |d| < DWELL_TOL_M, valid and not suspect.
(a) staleness: dist[:, 0] (to the rest reference) against the fires given before the frame;
    a straight-line slope per 1000 fires, and early / late halves (split at the midpoint of the
    dwell frames' cumulative-fire range): median and fraction above the rest threshold. A late
    fraction well above the early one means gated and comp will starve as the lesion forms.
(b) residual bubbles: dwell frames whose previous row (frame - 1) fired, against those whose
    previous row was withheld. The previous frame's pulse is 1 / frame rate earlier. Withheld
    frames cluster in time (in motion, or after the dose) so the two groups differ in cumulative
    fires too: compare with (a)'s trend before reading a difference as bubbles.
(c) supply droop: NOT available from treat.py runs. The treat phase keeps no interrogation
    waveforms (phases/treat/wfs has 0 rows) and board_vals holds only f[0..K-1] distances
    (f[K..9] are left 0, common/mref.py:116); no amplitude is recorded. The JSON says so.

Output: ``<run stem>_rehearsal_<HHMMSS>.json`` next to the run file, created exclusively, and with
``--figures`` one PNG per figure beside it, also created exclusively::

    ~/.venvs/vpets_in_vitro/bin/python rehearsal.py analyse <treat run.h5> [<run.h5> ...] [--refs I3.npz] [--figures]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import breathing as BR
import treat
from common import config as C, runfile
from common.geometry import rotvec_to_R

DWELL_TOL_M           = 0.1e-3                    # m, a frame is a dwell frame within this of home, PLACEHOLDER
TARGET_TOL_FRAC_CLOUD = 0.5                       # of steering cloud_mm per axis: the tolerance ellipsoid's semi-axes
STALE_PER_FIRES       = 1000                      # slope reported per this many fires
RESP_POSE_KEYS        = ("extent_m", "sign", "lag_rad", "period_s", "dwell_frac")   # excursion_pose's resp kwargs


# ---- per-frame state -----------------------------------------------------------------------------
def fiducial_displacement(host_t: np.ndarray, arm: dict, home_A_m: np.ndarray) -> np.ndarray:
    """The fiducial's displacement from rest in A at each frame, from the arm log (module docstring).

    :param host_t: frame arrival times, (n,) perf_counter s
    :type host_t: ndarray
    :param arm: runfile.RunFile.arm_log() (host_t (m,), p_m (m, 3), rotvec (m, 3))
    :type arm: dict
    :param home_A_m: the fiducial at rest in A, (3,) m
    :type home_A_m: ndarray
    :returns: displacement, (n, 3) m; NaN outside the arm log's time span
    :rtype: ndarray
    :raises ValueError: the log lacks host_t, p_m or rotvec (no calibration frames at the run)
    """
    missing = [k for k in ("host_t", "p_m", "rotvec") if k not in arm]
    if missing:
        raise ValueError(f"arm log lacks {missing}: written only with calibration frames (common/runfile.py write_arm_log)")
    at =np.asarray(arm["host_t"], float)                                                 # (m,)
    p = np.stack([np.interp(host_t, at, arm["p_m"][:, i]) for i in range(3)], 1)          # (n, 3) m
    rv = np.stack([np.interp(host_t, at, arm["rotvec"][:, i]) for i in range(3)], 1)      # (n, 3) rad
    h = np.asarray(home_A_m, float)                                                       # (3,) m
    d = np.einsum("nij,j->ni", rotvec_to_R(rv), h) + p - h                                # (n, 3) m
    d[(host_t < at[0]) | (host_t > at[-1])] = np.nan
    return d


def nominal_poses(phase: np.ndarray, resp: dict) -> np.ndarray:
    """Each reference's nominal pose: the unscaled breath of the run's recorded path at its phase.

    :param phase: I3 phase per slot, (K,); NaN = rest (home)
    :type phase: ndarray
    :param resp: params["treat"]["resp"] of the run
    :type resp: dict
    :returns: phantom displacement, (K, 3) m
    :rtype: ndarray
    """
    return BR.excursion_pose(np.asarray(phase, float), **{k: resp[k] for k in RESP_POSE_KEYS if k in resp})


def split_errors(disp_m: np.ndarray, slot: np.ndarray, target_A_m: np.ndarray,
                 nominal_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Targeting error of each frame steered at ``slot``, and its selection / target split.

    :param disp_m: fiducial displacement, (n, 3) m
    :type disp_m: ndarray
    :param slot: reference steered at, (n,); -1 = not steered (rows NaN)
    :type slot: ndarray
    :param target_A_m: I3 targets, (K, 3) m; row 0 = home
    :type target_A_m: ndarray
    :param nominal_m: nominal_poses, (K, 3) m
    :type nominal_m: ndarray
    :returns: (total, selection, target) errors, each (n, 3) m; total = selection + target
    :rtype: tuple of ndarray
    """
    n = len(slot)
    tot, sel, tgt = (np.full((n, 3), np.nan) for _ in range(3))
    m = np.asarray(slot) >= 0
    k = np.asarray(slot)[m]
    aim = np.asarray(target_A_m, float)[k] - np.asarray(target_A_m, float)[0]            # (m, 3) m
    tot[m] = disp_m[m] - aim
    sel[m] = disp_m[m] - nominal_m[k]
    tgt[m] = nominal_m[k] - aim
    return tot, sel, tgt


def error_stats(err_m: np.ndarray, tol_semi_m: np.ndarray) -> dict:
    """Distribution of 3-D errors (rows with any NaN dropped).

    :param err_m: errors, (n, 3) m
    :type err_m: ndarray
    :param tol_semi_m: tolerance ellipsoid semi-axes, (3,) m
    :type tol_semi_m: ndarray
    :returns: n, median / p90 / max of |err| in mm, per-axis mean (bias) and median |err_i| in mm,
        within_tol_frac (inside the ellipsoid); values None when n = 0
    :rtype: dict
    """
    e = np.asarray(err_m, float).reshape(-1, 3)
    e = e[np.all(np.isfinite(e), axis=1)]                                                 # (m, 3) m
    if not len(e):
        return {"n": 0, "median_mm": None, "p90_mm": None, "max_mm": None, "bias_mm": None,
                "median_abs_axis_mm": None, "within_tol_frac": None}
    r_mm = np.linalg.norm(e, axis=1) * 1e3                                                # (m,) mm
    inside = np.sum((e / np.asarray(tol_semi_m, float)) ** 2, axis=1) <= 1.0
    return {"n": int(len(e)), "median_mm": float(np.median(r_mm)), "p90_mm": float(np.percentile(r_mm, 90)),
            "max_mm": float(r_mm.max()), "bias_mm": (e.mean(axis=0) * 1e3).tolist(),
            "median_abs_axis_mm": (np.median(np.abs(e), axis=0) * 1e3).tolist(),
            "within_tol_frac": float(inside.mean())}


# ---- H11 -----------------------------------------------------------------------------------------
def _dist_stats(d: np.ndarray, thr: float) -> dict:
    """n, median, p90 and fraction above ``thr`` of distances ``d`` (counts^2)."""
    if not len(d):
        return {"n": 0, "median": None, "p90": None, "frac_above_thr": None}
    return {"n": int(len(d)), "median": float(np.median(d)), "p90": float(np.percentile(d, 90)),
            "frac_above_thr": float(np.mean(d > thr))}


def staleness(dist_rest: np.ndarray, cum_fires: np.ndarray, thr_rest: float) -> dict:
    """Dwell distance to the rest reference against fires given so far (H11 a).

    :param dist_rest: dwell frames' distance to slot 0, (n,) counts^2
    :type dist_rest: ndarray
    :param cum_fires: fires before each of those frames, (n,)
    :type cum_fires: ndarray
    :param thr_rest: rest threshold, counts^2
    :type thr_rest: float
    :returns: slope (counts^2 per STALE_PER_FIRES fires) and intercept of a least-squares line,
        slope_rel (slope / early median), early / late _dist_stats split at the midpoint of the
        cumulative-fire range, late_over_early_median; fit values None with < 3 frames or no fires
    :rtype: dict
    """
    d, c = np.asarray(dist_rest, float), np.asarray(cum_fires, float)
    out: dict = {"n": int(len(d)), "per_fires": STALE_PER_FIRES, "slope": None, "intercept": None, "slope_rel": None,
                 "split_fires": None, "early": _dist_stats(d, thr_rest), "late": _dist_stats(d[:0], thr_rest),
                 "late_over_early_median": None}
    if len(d) < 3 or np.ptp(c) == 0:
        return out
    slope, icpt = np.polyfit(c, d, 1)
    split = 0.5 * (c.min() + c.max())
    early, late = _dist_stats(d[c < split], thr_rest), _dist_stats(d[c >= split], thr_rest)
    out.update(slope=float(slope * STALE_PER_FIRES), intercept=float(icpt), split_fires=float(split),
               early=early, late=late)
    if early["median"]:
        out["slope_rel"] = float(slope * STALE_PER_FIRES / early["median"])
        if late["median"] is not None:
            out["late_over_early_median"] = float(late["median"] / early["median"])
    return out


def post_fire(dist_rest: np.ndarray, prev_fired: np.ndarray, thr_rest: float) -> dict:
    """Dwell frames right after a fired frame against those right after a withheld one (H11 b).

    :param dist_rest: dwell frames' distance to slot 0, (n,) counts^2
    :type dist_rest: ndarray
    :param prev_fired: the frame before fired, (n,) bool
    :type prev_fired: ndarray
    :param thr_rest: rest threshold, counts^2
    :type thr_rest: float
    :returns: {"after_fire", "after_withheld": _dist_stats, "median_ratio": fire / withheld or None}
    :rtype: dict
    """
    d, pf = np.asarray(dist_rest, float), np.asarray(prev_fired, bool)
    a, b = _dist_stats(d[pf], thr_rest), _dist_stats(d[~pf], thr_rest)
    ratio = float(a["median"] / b["median"]) if a["median"] is not None and b["median"] else None
    return {"after_fire": a, "after_withheld": b, "median_ratio": ratio}


# ---- the run file ----------------------------------------------------------------------------------
def frame_table(path: str) -> dict:
    """Per-frame arrays of one treat.py run file, for analyse and the figures.

    :param path: treat.py run file
    :type path: str
    :returns: arm, params (params["treat"]), threshold (K,), target_A_m (K, 3) m, nominal_m (K, 3) m,
        tol_semi_m (3,), and per frame (n,): host_t, decide_t, fire, want, slot, selected, valid,
        suspect, active, dwell, cum_fires (before the frame), prev_fired, has_prev, dist (n, K),
        disp_m / err_m / sel_err_m / tgt_err_m (n, 3) m (fired frames), sel_any_* (n, 3) m
        (frames that selected a reference)
    :rtype: dict
    :raises ValueError: not a treat.py run file, or no arm log
    """
    with runfile.RunFile(path) as rf:
        allp = json.loads(rf.attrs["params"])
        if treat.EXPERIMENT not in allp or "treat" not in rf.phase_names:
            raise ValueError(f"{path}: not a treat.py run file (no params['treat'] or no treat phase)")
        params = allp[treat.EXPERIMENT]
        fr = rf.phase("treat").frames
        arm = rf.arm_log()
    missing = [k for k in ("host_t", "p_m", "rotvec") if k not in arm]
    if missing:
        raise ValueError(f"{path}: arm log lacks {missing}, so no true phantom position (p_m and rotvec are "
                         "written only when the run had calibration frames, common/runfile.py write_arm_log)")
    refs = params["refs"]
    thr = np.asarray(refs["threshold"], float)                                            # (K,) counts^2
    tg = np.asarray(refs["target_A_m"], float).reshape(-1, 3)                             # (K, 3) m
    nom = nominal_poses(np.asarray(refs["phase"], float), params["resp"])                 # (K, 3) m
    cloud_mm = np.asarray(params["steering"].get("cloud_mm"), float)                      # (3,) mm
    n = len(fr.get("frame", []))
    t = {"path": path, "arm": params["arm"], "params": params, "threshold": thr, "target_A_m": tg,
         "nominal_m": nom, "tol_semi_m": TARGET_TOL_FRAC_CLOUD * cloud_mm * 1e-3, "n": n}
    if not n:
        return t
    host_t = np.asarray(fr["host_t"], float)                                              # (n,) s
    fire = np.asarray(fr["fire"], bool)                                                   # (n,)
    stop = np.flatnonzero(np.asarray(fr["flag"]) == C.MREF_RUN_FLAG)
    active = np.arange(n) < (stop[0] if stop.size else n)                                 # (n,) before RUN = 0
    disp = fiducial_displacement(host_t, arm, tg[0])                                      # (n, 3) m
    slot = np.where(fire, fr["slot"], -1)                                                 # (n,)
    sel = np.asarray(fr["selected"], np.int64)                                            # (n,)
    err, s_err, t_err = split_errors(disp, slot, tg, nom)                                 # (n, 3) m each
    a_err, a_sel, a_tgt = split_errors(disp, np.where(active, sel, -1), tg, nom)          # (n, 3) m each
    frame = np.asarray(fr["frame"], np.int64)
    has_prev = np.r_[False, np.diff(frame) == 1]                                          # (n,) row before is frame - 1
    t.update(host_t=host_t, decide_t=np.asarray(fr["decide_t"], float), fire=fire,
             want=np.asarray(fr["want"], bool), slot=slot, selected=sel, valid=np.asarray(fr["valid"], bool),
             suspect=np.asarray(fr["suspect"], bool), active=active,
             dwell=np.linalg.norm(disp, axis=1) < DWELL_TOL_M, cum_fires=np.cumsum(fire) - fire,
             prev_fired=np.r_[False, fire[:-1]], has_prev=has_prev, dist=np.asarray(fr["dist"], float),
             disp_m=disp, err_m=err, sel_err_m=s_err, tgt_err_m=t_err,
             sel_any_err_m=a_err, sel_any_sel_m=a_sel, sel_any_tgt_m=a_tgt)
    return t


def analyse(path: str, refs_path: str | None = None) -> dict:
    """The H10 / H11 report of one treat.py run file (module docstring).

    :param path: treat.py run file
    :type path: str
    :param refs_path: I3 file to check against the run's recorded sha256 (None: not checked)
    :type refs_path: str or None
    :returns: JSON-able report
    :rtype: dict
    :raises ValueError: ``refs_path`` is not the I3 file the run used
    """
    t = frame_table(path)
    p = t["params"]
    out: dict = {"path": os.path.abspath(path), "arm": t["arm"], "variant": p["variant"],
                 "param_set": p.get("param_set"), "refs": {k: p["refs"].get(k) for k in ("path", "sha256", "K")},
                 "summary": treat.summarize(path),
                 "constants": {"dwell_tol_m": DWELL_TOL_M, "target_tol_frac_cloud": TARGET_TOL_FRAC_CLOUD,
                               "tol_semi_mm": (t["tol_semi_m"] * 1e3).tolist(),
                               "nominal_from": "breathing.excursion_pose with the run's resp " + str(RESP_POSE_KEYS)}}
    if refs_path is not None:
        with open(refs_path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        if sha != p["refs"].get("sha256"):
            raise ValueError(f"{refs_path} (sha256 {sha[:12]}) is not the I3 file this run used "
                             f"({p['refs'].get('path')}, sha256 {str(p['refs'].get('sha256'))[:12]})")
        out["refs"]["checked_against"] = os.path.abspath(refs_path)
    out["interrogation_amplitude"] = {
        "available": False,
        "reason": "treat.py keeps no interrogation waveforms in the treat phase (wfs/interrogation has 0 rows) and "
                  "board_vals carries only the K distances (f[K..9] = 0): no amplitude is recorded per frame"}
    if not t["n"]:
        return out
    ok, act, tol = t["valid"] & ~t["suspect"], t["active"], t["tol_semi_m"]
    fired = t["fire"] & ~t["suspect"]
    dwell = t["dwell"] & ok
    ht = t["host_t"]
    n_act = int(act.sum())
    frame_rate = float((n_act - 1) / (ht[act][-1] - ht[act][0])) if n_act > 1 else None
    want_frac = float(t["want"][act].mean()) if n_act else None
    n_dose = int(p["steering"]["n_locs"]) * int(p["params"]["pulses_per_loc"])
    gaps = np.diff(ht)
    lat = t["decide_t"] - ht
    out["frames"] = {"total": t["n"], "active": n_act, "suspect": int(t["suspect"].sum()),
                     "invalid": int((~t["valid"]).sum()), "no_arm_pose": int(np.isnan(t["disp_m"][:, 0]).sum()),
                     "dwell": int(dwell.sum())}
    out["h10"] = {
        "targeting_fired": {"total": error_stats(t["err_m"][fired], tol),
                            "selection": error_stats(t["sel_err_m"][fired], tol),
                            "target": error_stats(t["tgt_err_m"][fired], tol),
                            "per_slot_n": np.bincount(t["slot"][fired], minlength=len(t["threshold"])).tolist()},
        "selected_frames": {"total": error_stats(t["sel_any_err_m"][ok], tol),
                            "selection": error_stats(t["sel_any_sel_m"][ok], tol),
                            "target": error_stats(t["sel_any_tgt_m"][ok], tol)},
        "duty": {"want_fraction": want_frac, "fire_fraction_active": float(t["fire"][act].mean()) if n_act else None,
                 "duty_guess": p.get("duty_guess", {}).get(t["arm"]), "frame_rate_hz": frame_rate,
                 "frame_prf_hz": p["params"]["frame_prf_hz"], "dose_fires": n_dose,
                 "projected_treatment_time_s": n_dose / (frame_rate * want_frac) if frame_rate and want_frac else None,
                 "gap_max_s": float(gaps.max()) if gaps.size else None,
                 "gap_p99_s": float(np.percentile(gaps, 99)) if gaps.size else None,
                 "decide_latency_median_s": float(np.median(lat)), "decide_latency_max_s": float(lat.max())},
        "dwell_withheld": {"dwell_active": int((dwell & act).sum()),
                           "withheld": int((dwell & act & ~t["want"]).sum()),
                           "withheld_frac": float((~t["want"][dwell & act]).mean()) if (dwell & act).any() else None}}
    thr0 = float(t["threshold"][0])
    post = dwell & t["has_prev"]
    out["h11"] = {"rest_threshold": thr0,
                  "staleness": staleness(t["dist"][dwell, 0], t["cum_fires"][dwell], thr0),
                  "post_fire": post_fire(t["dist"][post, 0], t["prev_fired"][post], thr0)}
    return out


# ---- figures -----------------------------------------------------------------------------------------
def fig_targeting_hist(tables: list[dict]) -> matplotlib.figure.Figure:
    """Targeting error |err| of fired frames, one histogram per run (arm), with the tolerance.

    :param tables: frame_table outputs
    :type tables: list of dict
    :returns: figure
    :rtype: matplotlib.figure.Figure
    """
    fig, ax = plt.subplots()
    for t in tables:
        if not t["n"]:
            continue
        e = t["err_m"][t["fire"] & ~t["suspect"]]
        r_mm = np.linalg.norm(e[np.all(np.isfinite(e), axis=1)], axis=1) * 1e3           # (m,) mm
        if r_mm.size:
            ax.hist(r_mm, bins=30, histtype="step", lw=2, label=f"{t['arm']} (n = {r_mm.size})")
    if tables:
        ax.axvline(float(tables[0]["tol_semi_m"].min()) * 1e3, color="k", ls="--", lw=1, label="smallest tolerance semi-axis")
    ax.set_xlabel("targeting error, mm")
    ax.set_ylabel("fired frames")
    ax.legend()
    return fig


def fig_dwell_vs_fires(tables: list[dict]) -> matplotlib.figure.Figure:
    """Dwell frames' distance to the rest reference against cumulative fires, per run, with the
    rest threshold and the staleness line.

    :param tables: frame_table outputs
    :type tables: list of dict
    :returns: figure
    :rtype: matplotlib.figure.Figure
    """
    fig, ax = plt.subplots()
    for t in tables:
        if not t["n"]:
            continue
        m = t["dwell"] & t["valid"] & ~t["suspect"]
        c, d = t["cum_fires"][m], t["dist"][m, 0]
        pts = ax.plot(c, d, ".", ms=3, label=f"{t['arm']}")[0]
        ax.axhline(t["threshold"][0], color=pts.get_color(), ls="--", lw=1)
        s = staleness(d, c, float(t["threshold"][0]))
        if s["slope"] is not None:
            x = np.array([c.min(), c.max()], float)                                       # (2,)
            ax.plot(x, s["intercept"] + s["slope"] / STALE_PER_FIRES * x, color=pts.get_color(), lw=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("fires before the frame")
    ax.set_ylabel("distance to rest reference, counts$^2$")
    ax.legend()
    return fig


def fig_post_fire(tables: list[dict]) -> matplotlib.figure.Figure:
    """Dwell frames' distance to the rest reference after a fired frame against after a withheld one.

    :param tables: frame_table outputs
    :type tables: list of dict
    :returns: figure
    :rtype: matplotlib.figure.Figure
    """
    fig, ax = plt.subplots()
    data, labels = [], []
    for t in tables:
        if not t["n"]:
            continue
        m = t["dwell"] & t["valid"] & ~t["suspect"] & t["has_prev"]
        for name, sel in (("after fire", t["prev_fired"][m]), ("after withheld", ~t["prev_fired"][m])):
            d = t["dist"][m, 0][sel]
            if d.size:
                data.append(d)
                labels.append(f"{t['arm']}\n{name}\n(n = {d.size})")
    if data:
        ax.boxplot(data, showfliers=True)
        ax.set_xticks(np.arange(1, len(data) + 1), labels)
    ax.set_yscale("log")
    ax.set_ylabel("distance to rest reference, counts$^2$")
    return fig


FIGURES = {"targeting_hist": fig_targeting_hist, "dwell_vs_fires": fig_dwell_vs_fires, "post_fire": fig_post_fire}


# ---- output --------------------------------------------------------------------------------------
def report_path(run_path: str, when: datetime.datetime | None = None) -> str:
    """:returns: ``<run stem>_rehearsal_<HHMMSS>.json`` beside the run file
    :rtype: str
    """
    when = when or datetime.datetime.now()
    return f"{os.path.splitext(os.path.abspath(run_path))[0]}_rehearsal_{when:%H%M%S}.json"


def write_report(report: dict, path: str) -> str:
    """Write the report, refusing to replace an existing file (mode "x").

    :param report: analyse output
    :type report: dict
    :param path: output path
    :type path: str
    :returns: path
    :rtype: str
    """
    with open(path, "x") as f:
        json.dump(report, f, indent=1, default=str)
    return path


def save_figure(fig: matplotlib.figure.Figure, path: str) -> str:
    """Save a PNG, refusing to replace an existing file (mode "xb").

    :param fig: figure
    :type fig: matplotlib.figure.Figure
    :param path: output .png
    :type path: str
    :returns: path
    :rtype: str
    """
    with open(path, "xb") as f:
        fig.savefig(f, format="png", dpi=150, bbox_inches="tight")
    return path


def main(argv: list[str] | None = None) -> list[str]:
    """``analyse RUN [RUN ...] [--refs I3.npz] [--figures]``: one report per run file; with
    --figures, each figure over all the runs given, named after the first.

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :returns: paths written
    :rtype: list of str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyse", help="H10 / H11 report of treat.py run files")
    a.add_argument("runs", nargs="+", help="treat.py run files")
    a.add_argument("--refs", default=None, help="I3 file to check against the runs' recorded sha256")
    a.add_argument("--figures", action="store_true", help="also write the figures as PNG beside the first run")
    args = ap.parse_args(argv)
    when = datetime.datetime.now()
    written = []
    for run in args.runs:
        try:
            rep = analyse(run, args.refs)
        except ValueError as exc:
            ap.error(str(exc))
        try:
            written.append(write_report(rep, report_path(run, when)))
        except FileExistsError as exc:
            ap.error(f"{exc.filename} exists; reports are never overwritten")
        print(json.dumps({k: rep.get(k) for k in ("path", "arm", "frames", "h10", "h11")}, indent=1, default=str),
              flush=True)
    if args.figures:
        tables = [frame_table(r) for r in args.runs]
        stem = report_path(args.runs[0], when)[:-len(".json")]
        for name, fn in FIGURES.items():
            fig = fn(tables)
            try:
                written.append(save_figure(fig, f"{stem}_{name}.png"))
            except FileExistsError as exc:
                ap.error(f"{exc.filename} exists; figures are never overwritten")
            finally:
                plt.close(fig)
    for w in written:
        print(f"[out] {w}", flush=True)
    return written


if __name__ == "__main__":
    main(sys.argv[1:])
