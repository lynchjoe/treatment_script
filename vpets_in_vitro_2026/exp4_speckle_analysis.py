"""exp4 analysis: speckle-tracking baseline versus the VPETS Euclidean-distance classifier
(speckle_spec_final.md = SPEC, C.3-C.9; decisions REVISION 2).

Each commanded path is run twice: LIVE (classifier as used: interrogation pulse only, the
boards return norms, 100 or 10 Hz) and RAW (all waveforms: interrogation + speckle events, 50
or 10 Hz). Give any run files of experiments 1-4; runs are grouped by
``runfile.parse_paired_name`` (motion id) and every LIVE x RAW pair of a group is checked with
``runfile.check_pair`` (per-phase trajectory_sha256): mismatched paths are refused, not
compared. A single raw or live file is analysed on its own.

Per RAW test phase (scored against the RAW run's own logged pose):
- 3-D track of every tracking mode the recorded events support (common/speckle.build_modes),
  per-axis bias/RMS/max/drift against the logged phantom-point displacement in array axes,
  failed-frame fraction and flags.
- Detection: VPETS distance computed offline from the raw interrogation waveforms
  ("VPETS_offline": same pulses and motion as the speckle data, the fairest like-for-like),
  S1 (+-240 ns, zero lag, full search), Thomas-literal E9, S2 and |D| of the tracks.
Per LIVE test phase (scored against the LIVE run's own logged pose): "VPETS_live", the board
norms at the live rate against the boards' reference (the method as used: headline), plus the
k-sweep of the paper's upper-cluster threshold.

Fairness rules. "Still" (home) is the same for every method: the logged pose within
HOME_TOL_M / HOME_TOL_RAD of the calibration home (A origin), never a method's own reference
pulse. Two kinds of thresholds, labelled everywhere: "oracle_spec*" = matched specificity with
the threshold tuned on the TEST pulses' own truth labels (optimistic, comparable across methods
only as an upper bound); "refthr_spec*" = threshold from the REFERENCE phase only (quantile of
the method's scores on that phase's logged-still pulses), applied unchanged to the test phase,
the same procedure for every method (sensitivity AND specificity are then both measured).
Detection latencies rest on different unmeasured delays (raw: start latency; live: result
latency); each is carried as a separate systematic (LATENCY_UNMEASURED_S) and latency
differences smaller than their quadrature sum are reported as not resolved. Pairing uses the
strict ``check_pair``: only phases with identical commanded-path hashes are compared, and
unmatched / mismatched phases are listed.

For every method: ROC/AUC, sensitivity at matched specificity 0.95/0.99 (thresholds only from
sweeping), detection rate per true-displacement bin and minimum detectable displacement,
latency after motion onset; failed speckle frames score +inf ("moved") and are also excluded
in a second set of numbers. Methods from different runs are compared on a common
DISPLACEMENT (or rotation-angle) axis, never on a common time axis: the pulses of the two runs
are not simultaneous. Paired outputs add the agreement of the two logged paths (robot
repeatability bounds the comparison) and of the two classifier variants.

End-to-end cost per decision/estimate (``speckle.readout_cost``): transmit events, gather
time, bytes that must leave the boards, max sustainable rate at speckle.LINK_BYTES_S, host
computation measured here. The readout term is a property of THIS implementation: the
classifier already runs on the boards; a board-side speckle correlator would remove most of
the tracker's readout, and the table also gives the minimum data such an implementation
would still move (per-board partial beam sums over gate + search, or (tau, rho) per look).

Usage::

    ~/.venvs/vpets_in_vitro/bin/python exp4_speckle_analysis.py RUN.h5 [RUN2.h5 ...] [--out DIR]

Outputs (default ``<first run dir>/data/<run name>/figures/``): PNG + PDF figures,
``exp4_summary.json`` (nested, every number), ``exp4_metrics.csv`` (long format).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import array_io, config as C, figstyle, runfile, speckle as S, speckle_events as SE, sync, vpets
from common.geometry import rot_angle, rotvec_to_R

# ---- scoring constants ---------------------------------------------------------------
HOME_TOL_M        = 0.05e-3                          # m, "still" = within this of the reference pose
HOME_TOL_RAD      = np.deg2rad(0.05)                 # rad
TOL_SWEEP_M       = np.array([0.025, 0.05, 0.1, 0.25, 0.5, 1.0]) * 1e-3   # m, results also vs the tolerance
SPECS             = (0.95, 0.99)                     # specificities: "oracle" = threshold tuned on the test pulses' own
                                                     # truth labels; "refthr" = threshold from the reference phase only
LATENCY_UNMEASURED_S = 0.010                         # s, [D] systematic assigned to an assumed, unmeasured start/result
                                                     # latency (DESIGN.md 9 q1: "likely several ms") until hw_checkout "latency"
MDD_BINS_M        = np.array([0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]) * 1e-3   # m
ANGLE_BINS_RAD    = np.deg2rad([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0])        # rad
MDD_RATE          = 0.9                              # detection rate defining the minimum detectable displacement
MDD_MIN_N         = 3                                # frames per bin to count
ONSET_STILL_S     = 0.3                              # s still before a motion onset counts
MAX_LATENCY_S     = 2.0                              # s, no detection within this after onset = missed
ROT_RUN_MIN_RAD   = np.deg2rad(0.2)                  # rad, phases rotating more than this: rotation axis + off-focus analysis
ROT_RUN_MAX_TRANS_M = 0.5e-3                         # m, ... while translating less than this
ANGLE_BIN_RAD     = np.deg2rad(0.25)                 # rad, off-focus figure bins
PATH_LAG_MAX_S    = 3.0                              # s, search range when aligning the two logged paths
K_SWEEP           = np.linspace(-1.0, 3.0, 17)       # VPETS threshold multipliers (paper rule) for live runs
TRACK_PLOT_MODES  = ("M1_pernot2004", "M2_K4diag", "M2_K8", "M4b_two", "M2_K8_dbl", "M4b_two_dbl")
DETECT_TRACK_MODES = ("M1_pernot2004", "M2_K4diag", "M2_K8", "M3_K8", "M4_single", "M4b_two", "M2_K8_dbl")
N_BOARDS          = 33                               # receive boards returning live results (board 33 = trigger)
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "exp4_speckle_analysis")



# ======================================================================================
# helpers
# ======================================================================================
def fire_times(rf: runfile.RunFile, phase: str, events: list) -> tuple:
    """Per-event fire time of every iteration on host perf_counter.

    Schema /2 files: sync.align_phase already gives fire times (the synthetic source stamps at
    the fire, iteration start + command offset + at_s). Schema /1 files (older layer): stamps
    were command starts, so the in-command pad at_s is added, except in synthetic files that
    were rendered at command start (no ``synthetic_pose_at_fire_time`` flag).

    :returns: ({event: (n,) s}, aligned)
    :rtype: tuple
    """
    al = sync.align_phase(rf, phase)
    schema1 = str(rf.attrs.get("schema", "")).endswith("/1")
    synthetic = rf.devices.get("array") == "synthetic"
    add_at = schema1 and ((not synthetic) or bool(rf.params.get("synthetic_pose_at_fire_time", False)))
    out = {}
    for k, e in enumerate(events):
        t0 = al.pulse_host_t[al.event_index == k]
        out[e.name] = t0 + (min(g.at_s for g in e.tx) if add_at else 0.0)
    return out, al


def pose_at(t: np.ndarray, al: sync.Aligned, log: dict) -> tuple:
    """:returns: logged (p (n, 3) m, R (n, 3, 3)) at host times (NaN outside the log)
    :rtype: tuple
    """
    return sync.interp_pose(np.asarray(t, float), al.arm_host_t, log["p_m"], log["rotvec"])


def make_truth(al: sync.Aligned, log: dict, p_ref: np.ndarray, R_ref: np.ndarray):
    """:returns: f(t, tol_m, tol_rad) -> (moved, disp (m), angle (rad), p, R) from this run's own log
    :rtype: callable
    """
    def truth(t, tol_m=HOME_TOL_M, tol_rad=HOME_TOL_RAD):
        p, R = pose_at(t, al, log)
        disp = np.linalg.norm(p - p_ref, axis=1)
        ang = rot_angle(np.swapaxes(R_ref, -1, -2)[None] @ R)
        return (disp > tol_m) | (ang > tol_rad) | ~np.isfinite(disp), disp, ang, p, R
    return truth


def roc(score: np.ndarray, truth: np.ndarray) -> dict:
    """:returns: fpr, tpr (moved = score > threshold, swept over every value), auc
    :rtype: dict
    """
    s = np.where(np.isnan(score), np.inf, np.asarray(score, float))
    t = np.asarray(truth, bool)
    if t.all() or (~t).all():
        return {"fpr": np.array([0.0, 1.0]), "tpr": np.array([0.0, 1.0]), "auc": np.nan}
    thr = np.unique(s)[::-1]
    tpr = np.array([(s[t] >= th).mean() for th in thr])
    fpr = np.array([(s[~t] >= th).mean() for th in thr])
    tpr, fpr = np.r_[0.0, tpr, 1.0], np.r_[0.0, fpr, 1.0]
    return {"fpr": fpr, "tpr": tpr, "auc": float(np.trapezoid(tpr, fpr))}


def at_spec(score: np.ndarray, truth: np.ndarray, spec: float) -> dict:
    """vpets.metrics_at_specificity with inf/NaN (failed frames) kept as "moved".

    :returns: sensitivity, specificity, threshold, ...
    :rtype: dict
    """
    s = np.where(np.isnan(score), np.inf, np.asarray(score, float))
    if (~truth).sum() == 0 or truth.sum() == 0:
        return {"sensitivity": np.nan, "specificity": np.nan, "threshold": np.nan}
    m = vpets.metrics_at_specificity(s, truth, spec)
    return {k: (float(v) if np.isfinite(v) else (np.nan if np.isnan(v) else float("inf"))) for k, v in m.items()}


def rate_by_bin(score: np.ndarray, truth: np.ndarray, x: np.ndarray, thr: float, bins: np.ndarray) -> dict:
    """Detection rate per bin of x (true displacement or angle) and the minimum detectable value:
    lowest bin edge from which every populated bin is detected at >= MDD_RATE.

    :returns: edges, rate, n, min_detectable (NaN if never reached)
    :rtype: dict
    """
    s = np.where(np.isnan(score), np.inf, score)
    rate, n = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = truth & (x >= lo) & (x < hi)
        n.append(int(m.sum()))
        rate.append(float((s[m] > thr).mean()) if m.any() else np.nan)
    rate, n = np.array(rate), np.array(n)
    ok = n >= MDD_MIN_N
    out = np.nan
    for i in range(len(rate)):
        if ok[i] and np.all(rate[i:][ok[i:]] >= MDD_RATE):
            out = float(bins[i])
            break
    return {"edges": bins.tolist(), "rate": rate.tolist(), "n": n.tolist(), "min_detectable": out}


def onsets(arm_t: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """:returns: times the logged state leaves "still" after >= ONSET_STILL_S of stillness, s
    :rtype: ndarray
    """
    out, still_since = [], None
    for t, m in zip(arm_t, moved):
        if not m:
            still_since = t if still_since is None else still_since
        else:
            if still_since is not None and t - still_since >= ONSET_STILL_S:
                out.append(t)
            still_since = None
    return np.array(out)


def detection_latency(score: np.ndarray, t_avail: np.ndarray, thr: float, t_on: np.ndarray, disp_at) -> dict:
    """Per onset: first time the method's data are complete with score > thr, minus onset.

    :returns: latency_s, disp_at_detect_m, median latency, missed count
    :rtype: dict
    """
    s = np.where(np.isnan(score), np.inf, score)
    lat, dd = [], []
    for t0 in t_on:
        m = (t_avail >= t0) & (t_avail <= t0 + MAX_LATENCY_S) & (s > thr)
        j = np.flatnonzero(m)
        lat.append(float(t_avail[j[0]] - t0) if len(j) else np.nan)
        dd.append(float(disp_at(t_avail[j[0]])) if len(j) else np.nan)
    la = np.array(lat)
    return {"latency_s": lat, "disp_at_detect_m": dd,
            "median_latency_s": float(np.nanmedian(la)) if np.isfinite(la).any() else np.nan,
            "missed": int(np.isnan(la).sum()), "n_onsets": len(t_on)}


def axis_stats(err: np.ndarray, t: np.ndarray) -> dict:
    """:returns: per axis bias, rms, max (m), drift (m/s, slope of a line fit), 3-D rms
    :rtype: dict
    """
    if len(err) == 0:
        return {"n": 0}
    out = {"n": int(len(err)), "rms3d_m": float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))}
    for k, ax in enumerate("xyz"):
        e = err[:, k]
        out[ax] = {"bias_m": float(e.mean()), "rms_m": float(np.sqrt(np.mean(e ** 2))), "max_m": float(np.abs(e).max()),
                   "drift_m_s": float(np.polyfit(t - t[0], e, 1)[0]) if len(e) > 2 else np.nan}
    return out


def home_pose() -> tuple:
    """The pose every method is scored against: home from the calibration (array frame A has
    its origin at the phantom point at the taught home pose, DESIGN.md 2), identical for all
    methods; not the classifier's reference-pulse pose, which would favour the classifier.

    :returns: (p (3,) m, R (3, 3))
    :rtype: tuple
    """
    return np.zeros(3), np.eye(3)


def logged_home_offset(al: sync.Aligned, log: dict, t0: float, hold_s: float = 0.3) -> dict:
    """Median logged pose over the first ``hold_s`` of a phase (diagnostic of the home pose)."""
    m = (al.arm_host_t >= t0) & (al.arm_host_t <= t0 + hold_s)
    if not m.any():
        return {}
    return {"p_m": np.median(log["p_m"][m], axis=0),
            "angle_rad": float(np.median(rot_angle(rotvec_to_R(log["rotvec"][m]))))}


def latency_systematic(rf: runfile.RunFile, live: bool) -> dict:
    """The unmeasured delay a run's pulse times rest on: start latency (raw: executeCommand ->
    first fire, anchors every pulse) or result latency (live: fire -> result at the host). Both
    are ASSUMED until hw_checkout "latency"; each shifts its run's pulse times against its arm
    log, hence its detection latency (and slightly its truth labels).

    :returns: source, assumed_s, measured (False), uncertainty_s
    :rtype: dict
    """
    t = getattr(rf, "timing", None) or {}
    key = "result_latency_s" if live else "start_latency_s"
    return {"source": key, "assumed_s": t.get(key), "measured": False, "uncertainty_s": LATENCY_UNMEASURED_S}


def is_rotation_run(truth, t: np.ndarray) -> bool:
    _, disp, ang, _, _ = truth(t)
    return bool(np.nanmax(ang) > ROT_RUN_MIN_RAD and np.nanmax(disp) < ROT_RUN_MAX_TRANS_M)


def detection(sc: dict, t_on: np.ndarray, disp_at, rotation: bool) -> dict:
    """All detection metrics of one score (see module docstring).

    :param sc: {"score", "t", "t_avail", "failed", "truth" (callable), "events", ...}
    :type sc: dict
    :returns: metrics
    :rtype: dict
    """
    tm, disp, ang, _, _ = sc["truth"](sc["t"])
    s = sc["score"]
    r = {"n": int(len(s)), "n_still": int((~tm).sum()), "n_moved": int(tm.sum()),
         "failed_frames": int(sc["failed"].sum()), "failed_on_still": int((sc["failed"] & ~tm).sum()),
         "roc_auc": roc(s, tm)["auc"], "prf_hz": sc.get("prf_hz"), "run_mode": sc.get("run_mode")}
    for sp in SPECS:
        r[f"oracle_spec{sp}"] = at_spec(s, tm, sp)
        ok = ~sc["failed"]
        r[f"oracle_spec{sp}_failed_excluded"] = at_spec(s[ok], tm[ok], sp)
    r["n_invalid"] = int(np.isnan(s).sum())
    if sc.get("ref_score") is not None and np.any(sc["ref_still"]):
        rs = np.where(np.isnan(sc["ref_score"]), np.inf, sc["ref_score"])[sc["ref_still"]]
        for sp in SPECS:
            th = float(np.quantile(rs, sp, method="higher"))
            r[f"refthr_spec{sp}"] = {"threshold": th, "n_ref_still": int(len(rs)),
                                     **vpets.confusion(np.where(np.isnan(s), np.inf, s) > th, tm)}
        th = r["refthr_spec0.95"]["threshold"]
        r["by_disp_refthr_spec0.95"] = rate_by_bin(s, tm, disp, th if np.isfinite(th) else np.inf, MDD_BINS_M)
        r["mdd_refthr_m"] = r["by_disp_refthr_spec0.95"]["min_detectable"]
    else:
        r["refthr_note"] = "not computed: no reference-phase scores for this method"
    r["latency_systematic"] = sc.get("latency_systematic")
    thr95 = r["oracle_spec0.95"]["threshold"]
    thr99 = r["oracle_spec0.99"]["threshold"]
    thr95 = np.inf if not np.isfinite(thr95) else thr95
    r["by_disp_oracle_spec0.95"] = rate_by_bin(s, tm, disp, thr95, MDD_BINS_M)
    r["by_angle_oracle_spec0.95"] = rate_by_bin(s, tm, ang, thr95, ANGLE_BINS_RAD)
    r["mdd_m"] = r["by_disp_oracle_spec0.95"]["min_detectable"]
    r["min_detectable_angle_rad"] = r["by_angle_oracle_spec0.95"]["min_detectable"]
    r["latency_oracle_spec0.99"] = detection_latency(s, sc["t_avail"], thr99 if np.isfinite(thr99) else np.inf, t_on, disp_at)
    if "fixed_threshold" in sc:
        r["fixed_threshold"] = {"threshold": sc["fixed_threshold"],
                                **vpets.confusion(np.where(np.isnan(s), np.inf, s) > sc["fixed_threshold"], tm)}
    if "d_set" in sc:
        sw = vpets.sweep_k_scores(s, sc["d_set"], K_SWEEP, tm)
        r["k_sweep"] = {k: v.tolist() for k, v in sw.items()}
    r["vs_home_tol"] = {}
    for tol in TOL_SWEEP_M:
        tmk = sc["truth"](sc["t"], tol, HOME_TOL_RAD)[0]
        r["vs_home_tol"][f"{tol * 1e3:g}mm"] = {"auc": roc(s, tmk)["auc"], "sens_oracle_spec0.95": at_spec(s, tmk, 0.95)["sensitivity"]}
    return r


def motion_onsets(al: sync.Aligned, log: dict, p_ref, R_ref, t_lo: float, t_hi: float) -> np.ndarray:
    tw = (al.arm_host_t >= t_lo) & (al.arm_host_t <= t_hi)
    ang = rot_angle(np.swapaxes(R_ref, -1, -2)[None] @ rotvec_to_R(log["rotvec"]))
    moved = (np.linalg.norm(log["p_m"] - p_ref, axis=1) > HOME_TOL_M) | (ang > HOME_TOL_RAD)
    return onsets(al.arm_host_t[tw], moved[tw]) if tw.any() else np.array([])


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else (float(o) if np.isfinite(o) else str(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def print_det(lab: str, r: dict) -> None:
    rt = r.get("refthr_spec0.95", {})
    print(f"   detect {lab:28s} AUC={r['roc_auc']:.3f}  refthr0.95 sens/spec={rt.get('sensitivity', np.nan):.3f}/"
          f"{rt.get('specificity', np.nan):.3f}  oracle sens@0.95={r['oracle_spec0.95']['sensitivity']:.3f}  "
          f"oracle sens@0.99={r['oracle_spec0.99']['sensitivity']:.3f}  oracle MDD={r['mdd_m'] * 1e3 if np.isfinite(r['mdd_m']) else np.nan:.3g} mm  "
          f"oracle lat={r['latency_oracle_spec0.99']['median_latency_s'] * 1e3:.0f} ms  failed={r['failed_frames']}")


# ======================================================================================
# RAW test phase
# ======================================================================================
def analyse_raw_phase(rf: runfile.RunFile, name: str, out_dir: str, args, tag: str) -> dict:
    """Tracks and detection scores of one raw test phase; writes its figures.

    :returns: results (keys starting with "_" are not written to JSON)
    :rtype: dict
    """
    test, refp = rf.phase(name), rf.phase(rf.phase(name).reference_phase)
    ref_names = set(refp.event_names)
    events = {e.name: e for e in test.events if e.name in ref_names}
    prf = test.prf_hz
    el = array_io.load_element_table()
    tx_dead = tuple(getattr(rf.channels, "tx_dead", ()) or C.TX_DEAD_ELEMENTS)
    tx_ok = SE.usable_masks(tuple(tx_dead))[0]
    c = float(rf.calibration.get("phantom_sound_speed_m_s") or C.SOUND_SPEED_M_S)
    t_sys = rf.calibration.get("speckle_t_sys_s")
    stored = rf.channels.element
    n_ch = len(stored)
    res = {"phase": name, "run_mode": "raw", "reference_phase": refp.name, "prf_hz": prf, "events": list(events),
           "c_m_s": c, "trajectory": test.trajectory_meta, "n_channels": int(n_ch)}
    print(f"\n== RAW {os.path.basename(rf.path)} / {name}  {prf:g} Hz, {n_ch} channels, events {list(events)}")

    modes, skipped = S.build_modes(events, el["xyz_m"], tx_ok, stored, with_mimo=not args.no_mimo)
    if args.modes:
        modes = [m for m in modes if m.name in set(args.modes.split(","))]
    res["modes_skipped"] = skipped
    tmp, _ = S.build_modes(events, el["xyz_m"], tx_ok, stored, with_mimo=False)
    s1_mode = next((m for m in tmp if m.name == "M1_pernot2004"), None)
    s1_looks = s1_mode.looks if s1_mode is not None else []
    flook = S.full_look(events, el["xyz_m"], tx_ok, stored)
    pairs = S.doublet_looks(events, el["xyz_m"], tx_ok, stored)
    looks = [lk for m in modes for lk in m.looks] + list(s1_looks) + ([flook] if flook else []) \
        + [lk for p in pairs for lk in p]
    tf, al = fire_times(rf, name, test.events)
    tf_ref, al_ref = fire_times(rf, refp.name, refp.events)
    log = rf.arm_log()
    res["sync_report"] = {k: v for k, v in al.report.items() if k != "board"}
    first = test.events[0].name
    fo = {e.name: float(np.median(tf[e.name] - tf[first])) for e in test.events}
    gate_end = {e.name: e.rx_start_s - min(g.at_s for g in e.tx) + e.rx_duration_s for e in test.events}
    res["fire_offsets_s"] = fo

    t0 = time.perf_counter()
    has_vp = "interrogation" in events
    vref, ref_t = None, None
    if has_vp:
        vref = vpets.make_reference(refp.wfs_dataset("interrogation"))
        ref_t = tf_ref["interrogation"][vref.index]
    bank_ref = bank = cal = None
    if looks:
        bank_ref = S.LookBank(refp.wfs_dataset, events, rf.channels, looks)
        bank = S.LookBank(test.wfs_dataset, events, rf.channels, looks)
        cal = S.calibrate(bank_ref, c, t_sys_s=t_sys)
        res["calibration"] = {"t_sys_s": cal.t_sys_s, "t_sys_est_s": cal.t_sys_est_s, "bandwidth": cal.bandwidth,
                              "snr_db": {lk.label: 20 * np.log10(cal.looks[lk.key].snr) for lk in s1_looks}}
    s1_ref = None
    if s1_looks:
        s1_ref = {tol: S.s1_reference(bank_ref, cal, s1_looks, tol) for tol in (S.S1_TOL_S, 0.0, S.S1_BOUR_TOL_S)}
        if ref_t is None:
            ref_t = np.mean([tf_ref[lk.evs[0]] for lk in s1_looks], axis=0)[s1_ref[S.S1_TOL_S]]
    if ref_t is not None:
        pr, Rr = pose_at(np.array([ref_t]), al_ref, log)
        res["classifier_reference_pose"] = {"p_m": pr[0], "angle_rad": float(rot_angle(Rr[0]))}
    p_ref, R_ref = home_pose()
    res["scoring_pose"] = "calibration home (identical for every method)"
    res["logged_home_offset"] = logged_home_offset(al, log, tf[test.events[0].name][0])
    truth = make_truth(al, log, p_ref, R_ref)
    truth_ref = make_truth(al_ref, log, p_ref, R_ref)
    lat_sys = latency_systematic(rf, live=False)
    print(f"   references and beams: {time.perf_counter() - t0:.1f} s")

    base = {"truth": truth, "prf_hz": prf, "run_mode": "raw", "latency_systematic": lat_sys}
    still_ref = lambda t: ~truth_ref(t)[0]
    scores = {}
    if has_vp:
        w = test.wfs_dataset("interrogation")
        t1 = time.perf_counter()
        d = np.concatenate([vpets.sq_distance(w[s:s + 256], vref.wf) for s in range(0, len(w), 256)])
        tc = (time.perf_counter() - t1) / max(len(d), 1)
        wr = refp.wfs_dataset("interrogation")
        dr = np.concatenate([vpets.sq_distance(wr[s:s + 256], vref.wf) for s in range(0, len(wr), 256)])
        dr[vref.index] = np.nan                                                # the reference itself
        scores["VPETS_offline"] = {**base, "score": d, "t": tf["interrogation"], "events": ["interrogation"],
                                   "ref_score": dr, "ref_still": still_ref(tf_ref["interrogation"]) & np.isfinite(dr),
                                   "t_avail": tf["interrogation"] + gate_end["interrogation"], "d_set": vref.d_set,
                                   "failed": np.zeros(len(d), bool), "_t_comp": tc,
                                   "_bytes": n_ch * events["interrogation"].n_samples * 2,
                                   "_board_min": N_BOARDS * 4}
    if s1_looks:
        ts1 = np.mean([tf[lk.evs[0]] for lk in s1_looks], axis=0)
        ts1_ref = np.mean([tf_ref[lk.evs[0]] for lk in s1_looks], axis=0)
        ta1 = np.max([tf[lk.evs[0]] + gate_end[lk.evs[0]] for lk in s1_looks], axis=0)
        ev1 = [lk.evs[0] for lk in s1_looks]
        rb = S.look_readout_bytes(s1_looks, rf.channels, events[ev1[0]].fs_hz, search_s=S.S1_TOL_S)
        for lab, tol in (("S1_240ns", S.S1_TOL_S), ("S1_zero_lag", 0.0), ("S1_full_search", S.S1_BOUR_TOL_S)):
            t1 = time.perf_counter()
            sc = S.s1_scores(bank_ref, s1_ref[tol], bank, cal, s1_looks, tol)
            sr = S.s1_scores(bank_ref, s1_ref[tol], bank_ref, cal, s1_looks, tol)
            sr[s1_ref[tol]] = np.nan
            scores[lab] = {**base, "score": sc, "t": ts1, "t_avail": ta1, "events": ev1, "failed": np.zeros(len(sc), bool),
                           "ref_score": sr, "ref_still": still_ref(ts1_ref) & np.isfinite(sr),
                           "_t_comp": (time.perf_counter() - t1) / max(len(sc), 1),
                           "_bytes": len(ev1) * n_ch * events[ev1[0]].n_samples * 2, "_board_min": rb[1]}
        t1 = time.perf_counter()
        s2, _ = S.s2_scores(bank_ref, s1_ref[S.S1_TOL_S], bank, cal, s1_looks)
        s2r, _ = S.s2_scores(bank_ref, s1_ref[S.S1_TOL_S], bank_ref, cal, s1_looks)
        scores["S2"] = {**base, "score": np.where(np.isfinite(s2), s2, np.inf), "t": ts1, "t_avail": ta1, "events": ev1,
                        "ref_score": np.where(np.isfinite(s2r), s2r, np.inf),
                        "ref_still": still_ref(ts1_ref) & (np.arange(len(s2r)) != s1_ref[S.S1_TOL_S]),
                        "failed": ~np.isfinite(s2), "_t_comp": (time.perf_counter() - t1) / max(len(s2), 1),
                        "_bytes": len(ev1) * n_ch * events[ev1[0]].n_samples * 2,
                        "_board_min": S.look_readout_bytes(s1_looks, rf.channels, events[ev1[0]].fs_hz)[1]}
    if flook is not None:
        ref_th = S.s1_reference(bank_ref, cal, [flook], S.S1_TOL_S, half_s=S.THOMAS_HALF_S)
        t1 = time.perf_counter()
        sc = S.s1_scores(bank_ref, ref_th, bank, cal, [flook], S.S1_TOL_S, half_s=S.THOMAS_HALF_S)
        sr = S.s1_scores(bank_ref, ref_th, bank_ref, cal, [flook], S.S1_TOL_S, half_s=S.THOMAS_HALF_S)
        sr[ref_th] = np.nan
        scores["Thomas_E9"] = {**base, "score": sc, "t": tf["full"], "t_avail": tf["full"] + gate_end["full"],
                               "events": ["full"], "failed": np.zeros(len(sc), bool), "fixed_threshold": 1 - S.THOMAS_RHO,
                               "ref_score": sr, "ref_still": still_ref(tf_ref["full"]) & np.isfinite(sr),
                               "_t_comp": (time.perf_counter() - t1) / max(len(sc), 1),
                               "_bytes": n_ch * events["full"].n_samples * 2,
                               "_board_min": S.look_readout_bytes([flook], rf.channels, events["full"].fs_hz,
                                                                  gate_s=2 * S.THOMAS_HALF_S, search_s=S.S1_TOL_S)[1]}

    v_dbl = S.doublet_velocity(bank, cal, pairs, tf, tf) if pairs and any(m.doublet for m in modes) else None
    tracks, res["tracks"] = {}, {}
    for m in modes:
        t1 = time.perf_counter()
        tt = np.mean([tf[e] for e in m.events], axis=0)
        tr = S.track(bank, cal, m, tt, v_doublet=v_dbl if m.doublet else None, gap_period_s=1.0 / prf)
        p = truth(tt)[3]
        dtrue = p - p[0]
        err = tr.D - dtrue
        ok = ~tr.failed & np.isfinite(err).all(axis=1)
        ev_all = m.events + ([rk.evs[0] for _, rk in pairs] if m.doublet else [])
        lat = S.latency(fo, ev_all, gate_end, n_ch=n_ch, n_s=events[m.events[0]].n_samples)
        all_looks = list(m.looks) + ([lk for p_ in pairs for lk in p_] if m.doublet else [])
        tcomp = float(np.median(tr.t_comp[1:])) if len(tr.t_comp) > 1 else 0.0
        rb = S.look_readout_bytes(all_looks, rf.channels, events[m.events[0]].fs_hz)
        cost = S.readout_cost(m.name, lat["n_events"], lat["L_acq_s"], lat["bytes"], tcomp, rb[1], prf)
        cost["restricted_rx_rf_bytes"] = rb[0]
        cost["board_correlator_bytes"] = 8 * len(all_looks)                 # (tau, rho) float32 per look
        r = {"family": m.family, "note": m.note, "K": m.K, "faithful": m.faithful, "reset": m.reset, "doublet": m.doublet,
             "n_events": lat["n_events"], "latency": lat, "cost": cost,
             "conditioning": {"cond": tr.meta["cond"]["cond"], "g": tr.meta["cond"]["g"]},
             "failed_fraction": float(tr.failed.mean()),
             "flag_counts": {nm: int(np.sum(tr.flags & b != 0)) for b, nm in S.FLAG_NAMES.items()},
             "accuracy": axis_stats(err[ok], tt[ok]), "final_error_m": err[-1] if len(err) else None,
             "max_true_disp_m": float(np.nanmax(np.linalg.norm(dtrue, axis=1))) if len(dtrue) else 0.0,
             "mean_rho": float(np.nanmean(np.where(tr.valid, tr.rho, np.nan))) if tr.valid.any() else np.nan}
        res["tracks"][m.name] = r
        tracks[m.name] = (tr, dtrue)
        a = r["accuracy"]
        print(f"   {m.name:22s} K={m.K:2d} ev={lat['n_events']:2d} L_acq={lat['L_acq_s'] * 1e3:6.2f} ms  "
              f"rms xyz um=({a.get('x', {}).get('rms_m', np.nan) * 1e6:7.1f},{a.get('y', {}).get('rms_m', np.nan) * 1e6:7.1f},"
              f"{a.get('z', {}).get('rms_m', np.nan) * 1e6:7.1f})  failed={r['failed_fraction']:.2f}  "
              f"[{time.perf_counter() - t1:.1f} s]")
        if m.name in DETECT_TRACK_MODES or args.all_track_scores:
            # reference-phase threshold: the same tracker over the reference phase (zero = its first frame)
            v_ref = S.doublet_velocity(bank_ref, cal, pairs, tf_ref, tf_ref) if m.doublet else None
            tt_r = np.mean([tf_ref[e] for e in m.events], axis=0)
            trr = S.track(bank_ref, cal, m, tt_r, v_doublet=v_ref, gap_period_s=1.0 / prf)
            scores[f"track|D| {m.name}"] = {**base, "score": np.where(tr.failed, np.inf, np.linalg.norm(tr.D, axis=1)),
                                             "ref_score": np.where(trr.failed, np.inf, np.linalg.norm(trr.D, axis=1)),
                                             "ref_still": still_ref(trr.t),
                                             "t": tt, "t_avail": np.max([tf[e] + gate_end[e] for e in ev_all], axis=0),
                                             "events": ev_all, "failed": tr.failed.copy(), "_t_comp": tcomp,
                                             "_bytes": lat["bytes"], "_board_min": rb[1]}

    t_on = motion_onsets(al, log, p_ref, R_ref, tf[first][0], tf[first][-1])
    disp_at = lambda tq: float(np.linalg.norm(pose_at(np.array([tq]), al, log)[0][0] - p_ref))
    rotation = is_rotation_run(truth, tf[first])
    res["rotation_run"] = rotation
    res["detection"], res["cost"] = {}, {}
    for lab, sc in scores.items():
        r = detection(sc, t_on, disp_at, rotation)
        r["events"], r["n_events"] = sc["events"], len(sc["events"])
        r["L_acq_s"] = S.latency(fo, sc["events"], gate_end)["L_acq_s"]
        res["detection"][lab] = r
        res["cost"][lab] = S.readout_cost(lab, len(sc["events"]), r["L_acq_s"], sc["_bytes"], sc["_t_comp"],
                                          sc["_board_min"], prf)
        print_det(lab, r)
    res["_scores"], res["_tracks"] = scores, tracks

    figstyle.apply_style()
    fig_track(tracks, out_dir, tag)
    fig_errors(res["tracks"], out_dir, tag)
    fig_roc(scores, out_dir, tag)
    fig_scores_time(scores, res["detection"], out_dir, tag)
    fig_by_axis({k: (v, res["detection"][k]) for k, v in scores.items()}, out_dir, tag, rotation)
    fig_tradeoff([res], out_dir, tag)
    max_ang = float(np.nanmax(truth(tf[first])[2]))
    res["max_rotation_rad"] = max_ang
    if max_ang > ROT_RUN_MIN_RAD:
        res["off_focus"] = off_focus(scores, res["detection"], tracks, out_dir, tag)
    return res


# ======================================================================================
# LIVE test phase
# ======================================================================================
def analyse_live_phase(rf: runfile.RunFile, name: str, out_dir: str, args, tag: str) -> dict:
    """The classifier as used: board norms at the live rate, scored against this run's own log.

    :returns: results (keys starting with "_" are not written to JSON)
    :rtype: dict
    """
    test = rf.phase(name)
    refp = rf.phase(test.reference_phase)
    live = test.live
    lref = refp.live_reference
    print(f"\n== LIVE {os.path.basename(rf.path)} / {name}  {test.prf_hz:g} Hz, {len(live.get('score', []))} results")
    al = sync.align_phase(rf, name)
    log = rf.arm_log()
    t = al.pulse_host_t
    p_ref, R_ref = home_pose()
    truth = make_truth(al, log, p_ref, R_ref)
    ref_score = ref_still = None
    if lref is not None and lref.get("d_set") is not None:
        al_r = sync.align_phase(rf, refp.name)
        t_r = al_r.pulse_host_t[al_r.event_index == 0]
        idx = np.asarray(lref["set_idx"], int)
        idx = idx[idx != int(lref["index"])]
        if len(idx) == len(lref["d_set"]) and idx.max(initial=-1) < len(t_r):
            ref_score = np.asarray(lref["d_set"], float)
            ref_still = ~make_truth(al_r, log, p_ref, R_ref)(t_r[idx])[0]
    score = np.asarray(live["score"], float)
    ev = test.events[0]
    gate_end = ev.rx_start_s - min(g.at_s for g in ev.tx) + ev.rx_duration_s
    n_ch = len(rf.channels.element)
    sc = {"truth": truth, "prf_hz": test.prf_hz, "run_mode": "live", "score": score, "t": t, "t_avail": t + gate_end,
          "events": [ev.name], "failed": ~np.isfinite(score), "_t_comp": host_threshold_time(score),
          "ref_score": ref_score, "ref_still": ref_still, "latency_systematic": latency_systematic(rf, live=True),
          "_bytes": n_ch * S.LIVE_RESULT_BYTES_PER_CH + N_BOARDS * S.LIVE_RESULT_BYTES_PER_BOARD,
          "_board_min": N_BOARDS * 4}
    if lref is not None:
        sc["d_set"] = np.asarray(lref["d_set"], float)
    t_on = motion_onsets(al, log, p_ref, R_ref, t[0], t[-1])
    disp_at = lambda tq: float(np.linalg.norm(pose_at(np.array([tq]), al, log)[0][0] - p_ref))
    rotation = is_rotation_run(truth, t)
    r = detection(sc, t_on, disp_at, rotation)
    r["events"], r["n_events"], r["L_acq_s"] = [ev.name], 1, gate_end
    if "d_set" in sc:
        th1 = float(vpets.upper_cluster_threshold(sc["d_set"], 1.0))
        r["paper_k1"] = {"threshold": th1, **vpets.confusion(score >= th1, truth(t)[0])}
    print_det("VPETS_live", r)
    res = {"phase": name, "run_mode": "live", "reference_phase": refp.name, "prf_hz": test.prf_hz,
           "scoring_pose": "calibration home (identical for every method)",
           "classifier_reference_pose": {k: lref.get(k) for k in ("p_m", "rotvec")} if lref else None,
           "logged_home_offset": logged_home_offset(al, log, t[0]), "rotation_run": rotation,
           "sync_report": {k: v for k, v in al.report.items() if k != "board"},
           "detection": {"VPETS_live": r},
           "cost": {"VPETS_live": S.readout_cost("VPETS_live", 1, gate_end, sc["_bytes"], sc["_t_comp"], sc["_board_min"],
                                                 test.prf_hz, overhead_s=C.RESULT_LATENCY_S)},
           "_scores": {"VPETS_live": sc}, "_al": al, "_log": log}
    figstyle.apply_style()
    fig_roc(res["_scores"], out_dir, tag)
    return res


def host_threshold_time(score: np.ndarray) -> float:
    """Host work per live decision (threshold test of a returned score), measured, s."""
    t1 = time.perf_counter()
    for _ in range(20):
        _ = score > np.median(score)
    return (time.perf_counter() - t1) / 20 / max(len(score), 1)


# ======================================================================================
# pairing
# ======================================================================================
def logged_path(rf: runfile.RunFile, phase: str, rate_hz: float = C.RTDE_RATE_HZ) -> tuple:
    """This run's logged phantom state over one phase, resampled on a uniform grid from the
    phase's first pulse - 0.5 s to its last + 0.5 s.

    :returns: (t (m,) s from the grid start, p (m, 3) m, rotvec (m, 3) rad)
    :rtype: tuple
    """
    al = sync.align_phase(rf, phase)
    log = rf.arm_log()
    t0, t1 = al.pulse_host_t[0] - 0.5, al.pulse_host_t[-1] + 0.5
    tg = np.arange(t0, t1, 1.0 / rate_hz)
    p, R = sync.interp_pose(tg, al.arm_host_t, log["p_m"], log["rotvec"])
    from common.geometry import R_to_rotvec
    ok = np.isfinite(p).all(axis=1)
    return tg[ok] - t0, p[ok], R_to_rotvec(R[ok])


def path_agreement(ra: runfile.RunFile, rb: runfile.RunFile, phase: str) -> dict:
    """How well the two runs' LOGGED paths of one phase agree (robot repeatability bounds the
    comparison): time-shift by the best match of the state signals, then RMS / max difference
    of position and rotation; also the time-free largest distance from a point of one path to
    the other path, and the peak excursions.

    :returns: metrics (m, rad, s) and the aligned paths for plotting (``_``-prefixed)
    :rtype: dict
    """
    ta, pa, ra_ = logged_path(ra, phase)
    tb, pb, rb_ = logged_path(rb, phase)
    dt = 1.0 / C.RTDE_RATE_HZ
    sa, sb = np.c_[pa, ra_ * 0.1], np.c_[pb, rb_ * 0.1]          # 0.1 m/rad: 1 deg ~ 1.7 mm
    best, lag = np.inf, 0
    for k in range(-int(PATH_LAG_MAX_S / dt), int(PATH_LAG_MAX_S / dt) + 1):
        ia = np.arange(max(0, -k), min(len(sa), len(sb) - k))
        if len(ia) < 0.5 * min(len(sa), len(sb)):
            continue
        e = np.mean(np.sum((sa[ia] - sb[ia + k]) ** 2, axis=1))
        if e < best:
            best, lag = e, k
    # refine to a fraction of a packet: interpolate run b at t + lag
    ia = np.arange(max(0, -lag) + 1, min(len(sa), len(sb) - lag) - 1)
    interp = lambda x, f: np.stack([np.interp(ta[ia] + f * dt, tb, x[:, k]) for k in range(x.shape[1])], axis=1)
    fr = min(np.linspace(lag - 1, lag + 1, 81), key=lambda f: np.mean(np.sum((sa[ia] - interp(sb, f)) ** 2, axis=1)))
    pb_al, rb_al = interp(pb, fr), interp(rb_, fr)
    dp = pa[ia] - pb_al
    da = rot_angle(np.swapaxes(rotvec_to_R(ra_[ia]), -1, -2) @ rotvec_to_R(rb_al))
    lag = fr
    sub = slice(None, None, 5)
    dmin = np.min(np.linalg.norm(pa[sub][:, None] - pb[sub][None], axis=2), axis=1)
    return {"lag_s": lag * dt, "rms_m": np.sqrt(np.mean(dp ** 2, axis=0)), "max_m": np.abs(dp).max(axis=0),
            "rms3d_m": float(np.sqrt(np.mean(np.sum(dp ** 2, axis=1)))), "max3d_m": float(np.linalg.norm(dp, axis=1).max()),
            "rot_rms_rad": float(np.sqrt(np.mean(da ** 2))), "rot_max_rad": float(da.max()),
            "path_to_path_max_m": float(dmin.max()),
            "peak_disp_m": (float(np.linalg.norm(pa, axis=1).max()), float(np.linalg.norm(pb, axis=1).max())),
            "_t": ta[ia], "_pa": pa[ia], "_pb": pb_al}


def classifier_agreement(live: dict, off: dict, rotation: bool) -> dict:
    """Live board norms vs offline host norms of the raw run: different runs and pulses, so
    compared per true-displacement (or angle) bin: detection rate at matched specificity 0.95,
    and the median score in each bin over the median still score (scale-free).

    :returns: per-bin rates and normalised medians of both, their differences, AUC difference
    :rtype: dict
    """
    key = "by_angle_oracle_spec0.95" if rotation else "by_disp_oracle_spec0.95"
    bins = ANGLE_BINS_RAD if rotation else MDD_BINS_M
    out = {"axis": "angle_rad" if rotation else "disp_m", "edges": bins.tolist()}
    norm = {}
    for lab, (sc, r) in (("live", live), ("offline", off)):
        tm, disp, ang, _, _ = sc["truth"](sc["t"])
        x = ang if rotation else disp
        s = sc["score"]
        still = np.median(s[~tm]) if (~tm).any() else np.nan
        norm[lab] = [float(np.median(s[tm & (x >= a) & (x < b)]) / still) if np.any(tm & (x >= a) & (x < b)) else np.nan
                     for a, b in zip(bins[:-1], bins[1:])]
        out[f"{lab}_rate"] = r[key]["rate"]
        out[f"{lab}_norm_median"] = norm[lab]
        out[f"{lab}_auc"] = r["roc_auc"]
        out[f"{lab}_prf_hz"] = sc["prf_hz"]
    out["rate_diff"] = (np.array(out["live_rate"], float) - np.array(out["offline_rate"], float)).tolist()
    out["log10_norm_ratio"] = np.log10(np.array(norm["live"]) / np.array(norm["offline"])).tolist()
    out["auc_diff"] = out["live_auc"] - out["offline_auc"]
    out["same_rate"] = abs(out["live_prf_hz"] - out["offline_prf_hz"]) < 1e-6
    return out


def analyse_pair(live_path: str, raw_path: str, live_res: list, raw_res: list, out_dir: str, motion: str) -> dict:
    """Paired comparison of one LIVE and one RAW run of the same commanded path.

    :returns: pair results per common test phase
    :rtype: dict
    """
    chk = runfile.check_pair(live_path, raw_path)
    good = [n for n, (x, y) in chk["phases"].items() if x and x == y]
    out = {"live": live_path, "raw": raw_path, "check_pair": {k: v for k, v in chk.items() if k != "phases"},
           "phase_hashes": chk.get("phases"), "unmatched_phases": chk.get("unmatched", []),
           "mismatched_phases": chk.get("mismatched", []), "strict_same_paths": chk["same_paths"]}
    if not good:
        print(f"\n!! REFUSED pair {os.path.basename(live_path)} / {os.path.basename(raw_path)}: no phase with identical "
              f"commanded path (mismatched {chk.get('mismatched')}, unmatched {chk.get('unmatched')})")
        out["refused"] = "no phase with identical trajectory_sha256"
        return out
    if not chk["same_paths"]:
        print(f"\n!! pair {os.path.basename(live_path)} / {os.path.basename(raw_path)} is not a strict pair: comparing "
              f"only {good}; mismatched {chk.get('mismatched')}, unmatched {chk.get('unmatched')}")
    out["phases"] = {}
    with runfile.RunFile(live_path) as rl, runfile.RunFile(raw_path) as rr:
        for lr in live_res:
            rr_ = next((x for x in raw_res if x["phase"] == lr["phase"]), None)
            if rr_ is None or lr["phase"] not in good:
                continue
            ph = lr["phase"]
            pa = path_agreement(rl, rr, ph)
            rot = lr["rotation_run"] or rr_["rotation_run"]
            entry = {"path_agreement": pa, "rotation_run": rot}
            print(f"\n== PAIR {motion} / {ph}: logged paths differ by rms {pa['rms3d_m'] * 1e6:.1f} um "
                  f"(max {pa['max3d_m'] * 1e6:.1f} um), rotation rms {np.rad2deg(pa['rot_rms_rad']):.3f} deg, "
                  f"lag {pa['lag_s'] * 1e3:.0f} ms")
            lsc = lr["_scores"]["VPETS_live"]
            if "VPETS_offline" in rr_["_scores"]:
                entry["classifier_agreement"] = classifier_agreement(
                    (lsc, lr["detection"]["VPETS_live"]), (rr_["_scores"]["VPETS_offline"], rr_["detection"]["VPETS_offline"]), rot)
                ca = entry["classifier_agreement"]
                print(f"   VPETS live ({ca['live_prf_hz']:g} Hz) vs offline ({ca['offline_prf_hz']:g} Hz): AUC "
                      f"{ca['live_auc']:.3f} vs {ca['offline_auc']:.3f}; oracle rate diff per bin "
                      f"{np.round(np.array(ca['rate_diff'], float), 2).tolist()}")
            entry["latency_comparison"] = latency_comparison(lr["detection"]["VPETS_live"], rr_["detection"])
            dets = {"VPETS_live": lr["detection"]["VPETS_live"], **rr_["detection"]}
            entry["summary"] = {k: {"run_mode": "live" if k == "VPETS_live" else "raw", "prf_hz": v["prf_hz"],
                                    "refthr_spec0.95": v.get("refthr_spec0.95"),
                                    "auc": v["roc_auc"], "sens_oracle_spec0.95": v["oracle_spec0.95"]["sensitivity"],
                                    "sens_oracle_spec0.99": v["oracle_spec0.99"]["sensitivity"], "mdd_m": v["mdd_m"],
                                    "min_detectable_angle_rad": v["min_detectable_angle_rad"],
                                    "median_latency_s": v["latency_oracle_spec0.99"]["median_latency_s"]}
                                for k, v in dets.items()}
            entry["cost"] = {**lr["cost"], **rr_["cost"]}
            out["phases"][ph] = entry
            tag = f"pair_{motion}_{ph}"
            figstyle.apply_style()
            fig_by_axis({"VPETS_live": (lsc, lr["detection"]["VPETS_live"]),
                         **{k: (v, rr_["detection"][k]) for k, v in rr_["_scores"].items()}}, out_dir, tag, rot)
            fig_paths(pa, out_dir, tag)
            fig_cost(entry["cost"], out_dir, tag)
            print_cost(entry["cost"])
    return out


def latency_comparison(live: dict, raw: dict) -> dict:
    """Detection-latency differences (raw method - live classifier) against the two runs'
    separate unmeasured systematics (start latency, result latency): a difference smaller
    than their quadrature sum is reported as NOT resolved.

    :returns: per raw method: diff_s, systematic_s, resolved
    :rtype: dict
    """
    ul = (live.get("latency_systematic") or {}).get("uncertainty_s", LATENCY_UNMEASURED_S)
    tl = live["latency_oracle_spec0.99"]["median_latency_s"]
    out = {"note": "both delays are assumed, not measured, until hw_checkout 'latency'"}
    for k, r in raw.items():
        ur = (r.get("latency_systematic") or {}).get("uncertainty_s", LATENCY_UNMEASURED_S)
        d = r["latency_oracle_spec0.99"]["median_latency_s"] - tl
        u = float(np.hypot(ul, ur))
        out[k] = {"diff_s": d, "systematic_s": u, "resolved": bool(np.isfinite(d) and abs(d) > u)}
    unres = [k for k, v in out.items() if isinstance(v, dict) and not v["resolved"]]
    print(f"   latency vs live classifier: differences within the unmeasured-latency systematic "
          f"(+-{np.hypot(ul, LATENCY_UNMEASURED_S) * 1e3:.0f} ms) are NOT results: {len(unres)} of {len(raw)} methods")
    return out


def print_cost(cost: dict) -> None:
    print("   method                        ev  gather_ms  kB/estimate  t_comp_ms  latency_ms  max_rate_Hz(limit)   board-side: kB  max_Hz")
    for k, c in cost.items():
        if k.startswith("track|D|") and not any(k.endswith(m) for m in ("M2_K8", "M3_K8", "M4b_two", "M4_single", "M2_K8_dbl")):
            continue
        print(f"   {k:28s} {c['n_events']:3d} {c['gather_s'] * 1e3:9.2f} {c['bytes_per_estimate'] / 1e3:11.1f} "
              f"{c['t_comp_s'] * 1e3:10.3f} {c['latency_s'] * 1e3:10.2f} {c['max_rate_hz']:9.1f} ({c['limited_by']:11s}) "
              f"{c['board_side_min_bytes'] / 1e3:10.2f} {c['board_side_max_rate_hz']:9.0f}")


# ======================================================================================
# off-focus (rotation) analysis
# ======================================================================================
def off_focus(scores: dict, det: dict, tracks: dict, out_dir: str, tag: str) -> dict:
    """Scores normalised by their 0.99-specificity threshold, and the tracker's apparent
    displacement, versus rotation angle from the reference pose.

    :returns: per-bin medians
    :rtype: dict
    """
    edges = np.arange(0, np.deg2rad(15) + ANGLE_BIN_RAD, ANGLE_BIN_RAD)
    out = {"angle_edges_deg": np.rad2deg(edges).tolist(), "scores": {}, "tracks": {}}
    fig, axs = plt.subplots(1, 2, figsize=(18, 7))
    for lab, sc in scores.items():
        if lab.startswith("track"):
            continue
        ang = sc["truth"](sc["t"])[2]
        thr = det[lab]["oracle_spec0.99"]["threshold"]
        if not np.isfinite(thr) or thr <= 0:
            continue
        s = sc["score"] / thr
        med = [float(np.median(s[(ang >= a) & (ang < b)])) if np.any((ang >= a) & (ang < b)) else np.nan
               for a, b in zip(edges[:-1], edges[1:])]
        out["scores"][lab] = med
        axs[0].plot(np.rad2deg(0.5 * (edges[:-1] + edges[1:])), med, marker="o", label=lab)
    axs[0].axhline(1.0, color="k", lw=1, ls="--")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("rotation from reference (deg)")
    axs[0].set_ylabel("score / oracle thr(spec 0.99)")
    axs[0].legend(fontsize=11)
    truth = next(iter(scores.values()))["truth"] if scores else None
    for name in ("M2_K8", "M2_K8_dbl", "M2_K4diag", "M4b_two", "M1_pernot2004"):
        if name not in tracks or truth is None:
            continue
        tr, dtrue = tracks[name]
        ang = truth(tr.t)[2]
        ok = ~tr.failed
        app = tr.D - dtrue
        out["tracks"][name] = {"apparent_minus_true_disp_m": [
            np.median(app[ok & (ang >= a) & (ang < b)], axis=0).tolist() if np.any(ok & (ang >= a) & (ang < b)) else [np.nan] * 3
            for a, b in zip(edges[:-1], edges[1:])],
            "per_deg_fit_m": np.polyfit(np.rad2deg(ang[ok]), app[ok], 1)[0].tolist() if ok.sum() > 2 else None}
        axs[1].plot(np.rad2deg(ang[ok]), np.linalg.norm(tr.D[ok], axis=1) * 1e3, ".", ms=3, label=f"|D| {name}")
    if "M2_K8" in tracks and truth is not None:
        tr, dtrue = tracks["M2_K8"]
        axs[1].plot(np.rad2deg(truth(tr.t)[2]), np.linalg.norm(dtrue, axis=1) * 1e3, "k.", ms=2, label="|true translation|")
    axs[1].set_xlabel("rotation from reference (deg)")
    axs[1].set_ylabel("reported displacement (mm)")
    axs[1].legend(fontsize=11, markerscale=4)
    fig.suptitle(f"{tag}: off-focus sensitivity (rotation about the phantom point)", fontsize=16)
    figstyle.save(fig, out_dir, f"{tag}_offfocus")
    return out


# ======================================================================================
# figures
# ======================================================================================
def fig_track(tracks: dict, out_dir: str, tag: str) -> None:
    names = [n for n in TRACK_PLOT_MODES if n in tracks]
    if not names:
        return
    fig, axs = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    tr0, dtrue0 = tracks[names[0]]
    for k, ax in enumerate("xyz"):
        axs[k].plot(tr0.t - tr0.t[0], dtrue0[:, k] * 1e3, "k-", lw=3, label="logged")
        for nm in names:
            tr, _ = tracks[nm]
            D = tr.D[:, k] * 1e3
            axs[k].plot(tr.t - tr0.t[0], D, lw=1.2, label=nm)
            if tr.failed.any():
                axs[k].plot(tr.t[tr.failed] - tr0.t[0], D[tr.failed], "x", ms=5, color=axs[k].lines[-1].get_color())
        axs[k].set_ylabel(f"{ax} (mm)")
    axs[0].legend(fontsize=10, ncol=4)
    axs[-1].set_xlabel("time (s)")
    fig.suptitle(f"{tag}: 3-D track vs logged phantom-point displacement (x = failed frame)", fontsize=16)
    figstyle.save(fig, out_dir, f"{tag}_track")


def fig_errors(tr: dict, out_dir: str, tag: str) -> None:
    names = [n for n in tr if tr[n]["accuracy"].get("n", 0)]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(14, max(6, 0.45 * len(names) + 2)))
    y = np.arange(len(names))
    for j, a in enumerate("xyz"):
        ax.barh(y + (j - 1) * 0.27, [tr[n]["accuracy"][a]["rms_m"] * 1e3 for n in names], 0.27, label=f"RMS {a}")
    ax.set_yticks(y, [f"{n} ({tr[n]['failed_fraction'] * 100:.0f}% failed)" for n in names], fontsize=11)
    ax.set_xscale("log")
    ax.set_xlabel("RMS error vs logged (mm), valid frames")
    ax.legend(fontsize=12)
    ax.set_title(f"{tag}: tracking error per mode", fontsize=16)
    figstyle.save(fig, out_dir, f"{tag}_errors")


def fig_roc(scores: dict, out_dir: str, tag: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.set_prop_cycle(color=plt.cm.tab20(np.linspace(0, 1, 20)))
    for lab, sc in scores.items():
        r = roc(sc["score"], sc["truth"](sc["t"])[0])
        tr = lab.startswith("track")
        ax.plot(r["fpr"], r["tpr"], lw=1 if tr else 2, ls="--" if tr else "-", label=f"{lab} ({r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0, 1)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title(f"{tag}: ROC (AUC) vs own logged pose, home tol {HOME_TOL_M * 1e3:g} mm", fontsize=13)
    figstyle.save(fig, out_dir, f"{tag}_roc")


def fig_scores_time(scores: dict, det: dict, out_dir: str, tag: str) -> None:
    labs = [l for l in scores if not l.startswith("track")] + [l for l in scores if l.startswith("track")][:2]
    if not labs:
        return
    fig, ax = plt.subplots(figsize=(16, 8))
    t00 = min(scores[l]["t"][0] for l in labs)
    for lab in labs:
        sc = scores[lab]
        thr = det[lab]["oracle_spec0.99"]["threshold"]
        if not np.isfinite(thr) or thr <= 0:
            continue
        ax.plot(sc["t"] - t00, np.where(np.isfinite(sc["score"]), sc["score"], np.nan) / thr, lw=1, label=lab)
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_ylabel("score / oracle thr(spec 0.99)")
    ax.set_xlabel("time (s)")
    ax2 = ax.twinx()
    sc0 = scores[labs[0]]
    _, disp, ang, _, _ = sc0["truth"](sc0["t"])
    ax2.plot(sc0["t"] - t00, disp * 1e3, "k-", lw=2.5, alpha=0.5)
    ax2.plot(sc0["t"] - t00, np.rad2deg(ang), "k:", lw=2.5, alpha=0.5)
    ax2.set_ylabel("|p - p_ref| (mm, solid), angle (deg, dotted)", fontsize=14)
    ax.legend(fontsize=9, ncol=3, loc="upper left")
    ax.set_title(f"{tag}: scores (one run) normalised to their ORACLE matched-specificity threshold", fontsize=14)
    figstyle.save(fig, out_dir, f"{tag}_scores_time")


def fig_by_axis(items: dict, out_dir: str, tag: str, rotation: bool) -> None:
    """Detection rate vs TRUE displacement (or angle) of each method from its own run: the
    common axis on which runs that are not simultaneous can be compared."""
    key = "by_angle_oracle_spec0.95" if rotation else "by_disp_oracle_spec0.95"
    scale = np.rad2deg(1.0) if rotation else 1e3
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_prop_cycle(color=plt.cm.tab20(np.linspace(0, 1, 20)))
    for lab, (sc, r) in items.items():
        e = np.array(r[key]["edges"]) * scale
        rate = np.array(r[key]["rate"], float)
        if np.isfinite(rate).any():
            tr = lab.startswith("track")
            lw = 3 if lab.startswith("VPETS") else (1 if tr else 1.5)
            ax.plot(np.sqrt(e[:-1] * e[1:]), rate, marker="o", lw=lw, ls="--" if tr else "-",
                    label=f"{lab} [{sc['run_mode']} {sc['prf_hz']:g} Hz]")
    ax.axhline(MDD_RATE, color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("true rotation from reference (deg)" if rotation else "true displacement from reference (mm)")
    ax.set_ylabel("detection rate @ ORACLE spec 0.95")
    ax.legend(fontsize=9)
    ax.set_title(f"{tag}: detection vs true motion, each method vs its own logged pose", fontsize=13)
    figstyle.save(fig, out_dir, f"{tag}_detect_vs_{'angle' if rotation else 'disp'}")


def fig_paths(pa: dict, out_dir: str, tag: str) -> None:
    fig, axs = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for k, ax in enumerate("xyz"):
        l, = axs[0].plot(pa["_t"], pa["_pa"][:, k] * 1e3, lw=2, label=f"{ax} live run")
        axs[0].plot(pa["_t"], pa["_pb"][:, k] * 1e3, "--", lw=2, color=l.get_color(), label=f"{ax} raw run")
        axs[1].plot(pa["_t"], (pa["_pa"][:, k] - pa["_pb"][:, k]) * 1e6, lw=1.5, label=ax)
    axs[0].set_ylabel("logged p (mm)")
    axs[1].set_ylabel("live - raw (um)")
    axs[1].set_xlabel("time after best alignment (s)")
    axs[0].legend(fontsize=10, ncol=3)
    axs[1].legend(fontsize=10)
    fig.suptitle(f"{tag}: logged paths of the two runs (rms {pa['rms3d_m'] * 1e6:.1f} um, "
                 f"rot rms {np.rad2deg(pa['rot_rms_rad']):.3f} deg)", fontsize=14)
    figstyle.save(fig, out_dir, f"{tag}_paths")


def fig_cost(cost: dict, out_dir: str, tag: str) -> None:
    labs = [k for k in cost if not k.startswith("track|D|") or k.endswith(("M2_K8", "M3_K8", "M4b_two", "M4_single", "M2_K8_dbl"))]
    fig, ax = plt.subplots(figsize=(14, 0.5 * len(labs) + 3))
    y = np.arange(len(labs))
    ax.barh(y - 0.2, [cost[k]["max_rate_hz"] for k in labs], 0.4, label="as implemented")
    ax.barh(y + 0.2, [cost[k]["board_side_max_rate_hz"] for k in labs], 0.4, label="board-side (min readout)")
    ax.set_yticks(y, [f"{k} ({cost[k]['bytes_per_estimate'] / 1e3:.0f} kB, {cost[k]['n_events']} ev)" for k in labs],
                  fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel(f"max sustainable rate (Hz) at {S.LINK_BYTES_S / 1e6:g} MB/s, measured host compute")
    ax.legend(fontsize=11)
    ax.set_title(f"{tag}: end-to-end cost per decision/estimate (readout is an implementation property)", fontsize=12)
    figstyle.save(fig, out_dir, f"{tag}_cost")


def fig_tradeoff(results: list, out_dir: str, tag: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(20, 8))
    for res in results:
        for nm, r in res.get("tracks", {}).items():
            a = r["accuracy"]
            if not a.get("n"):
                continue
            axs[0].scatter(r["latency"]["L_acq_s"] * 1e3, a["rms3d_m"] * 1e3, s=40 + 300 * r["failed_fraction"])
            axs[0].annotate(nm if len(results) == 1 else f"{nm}|{res['prf_hz']:g}",
                            (r["latency"]["L_acq_s"] * 1e3, a["rms3d_m"] * 1e3), fontsize=8)
        for lab, r in res["detection"].items():
            s = r["oracle_spec0.99"]["sensitivity"]
            if not np.isfinite(s):
                continue
            axs[1].scatter(r["n_events"], s, marker="o" if lab.startswith("track") else "s", s=50)
            axs[1].annotate(lab.replace("track|D| ", "") + ("" if len(results) == 1 else f"|{res['phase']}"),
                            (r["n_events"], s), fontsize=8)
    axs[0].set_xlabel("acquisition latency per estimate (ms)")
    axs[0].set_ylabel("3-D RMS error (mm); size = failed fraction")
    axs[0].set_yscale("log")
    axs[1].set_xlabel("transmit events per estimate")
    axs[1].set_ylabel("sensitivity @ ORACLE specificity 0.99")
    axs[1].set_ylim(-0.05, 1.05)
    fig.suptitle(f"{tag}: latency / accuracy trade-off (classifier = 1 event, squares = detection-only)", fontsize=16)
    figstyle.save(fig, out_dir, f"{tag}_tradeoff")


# ======================================================================================
# driver
# ======================================================================================
def csv_rows(run: str, res: dict) -> list:
    rows = []
    base = [run, res["phase"], res["run_mode"], res["prf_hz"]]
    for nm, r in res.get("tracks", {}).items():
        rows += [base + [nm, "failed_fraction", "", r["failed_fraction"]], base + [nm, "n_events", "", r["n_events"]],
                 base + [nm, "L_acq_s", "", r["latency"]["L_acq_s"]],
                 base + [nm, "rms3d_m", "", r["accuracy"].get("rms3d_m", np.nan)]]
        for ax in "xyz":
            for k, v in r["accuracy"].get(ax, {}).items():
                rows.append(base + [nm, k, ax, v])
    for lab, r in res["detection"].items():
        rows.append(base + [lab, "auc", "", r["roc_auc"]])
        for sp in SPECS:
            rows.append(base + [lab, f"sens_oracle_spec{sp}", "", r[f"oracle_spec{sp}"]["sensitivity"]])
            rows.append(base + [lab, f"sens_oracle_spec{sp}_failed_excluded", "", r[f"oracle_spec{sp}_failed_excluded"]["sensitivity"]])
        rows += [base + [lab, "mdd_m", "", r["mdd_m"]], base + [lab, "min_detectable_angle_rad", "", r["min_detectable_angle_rad"]],
                 base + [lab, "median_latency_s", "", r["latency_oracle_spec0.99"]["median_latency_s"]],
                 base + [lab, "failed_frames", "", r["failed_frames"]]]
    for lab, c in res.get("cost", {}).items():
        for k in ("n_events", "gather_s", "bytes_per_estimate", "t_comp_s", "max_rate_hz", "board_side_min_bytes",
                  "board_side_max_rate_hz"):
            rows.append(base + [lab, f"cost_{k}", "", c[k]])
    return rows


def run_mode_of(rf: runfile.RunFile) -> str:
    """:returns: "live" if every test phase is live, else "raw"
    :rtype: str
    """
    modes = {getattr(rf.phase(p), "mode", "raw") for p in rf.phase_names if rf.phase(p).role == "test"}
    return "live" if modes == {"live"} else "raw"


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run file(s) from experiments 1-4 (live and/or raw)")
    ap.add_argument("--out", default=None, help="output directory (default <first run dir>/data/<run name>/figures)")
    ap.add_argument("--phases", default=None, help="comma list of test phases (default all test phases)")
    ap.add_argument("--modes", default=None, help="comma list of tracking modes (default all supported)")
    ap.add_argument("--no-mimo", action="store_true", help="skip the all-pairs modes (64 looks for K = 8)")
    ap.add_argument("--all-track-scores", action="store_true", help="detection metrics for every mode's |D|")
    args = ap.parse_args(argv)
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.runs[0])), "data",
                                       os.path.splitext(os.path.basename(args.runs[0]))[0], "figures")
    os.makedirs(out_dir, exist_ok=True)
    per_run, info = {}, {}
    for path in args.runs:
        stem = os.path.splitext(os.path.basename(path))[0]
        with runfile.RunFile(path) as rf:
            mode = run_mode_of(rf)
            names = [p for p in rf.phase_names if rf.phase(p).role == "test" and rf.phase(p).reference_phase in rf.phase_names]
            if args.phases:
                names = [p for p in names if p in args.phases.split(",")]
            res = []
            for nm in names:
                tag = f"{stem}_{nm}"
                res.append(analyse_live_phase(rf, nm, out_dir, args, tag) if rf.phase(nm).mode == "live"
                           else analyse_raw_phase(rf, nm, out_dir, args, tag))
        pn = runfile.parse_paired_name(path, rf.attrs.get("experiment"))
        per_run[path] = res
        info[path] = {"mode": mode, "motion_id": pn.get("motion_id", stem)}
    groups: dict = {}
    for p, i in info.items():
        groups.setdefault(i["motion_id"], []).append(p)
    pairs = []
    for motion, paths in groups.items():
        for lp in [p for p in paths if info[p]["mode"] == "live"]:
            for rp in [p for p in paths if info[p]["mode"] == "raw"]:
                pairs.append(analyse_pair(lp, rp, per_run[lp], per_run[rp], out_dir, motion))
    allres = [r for v in per_run.values() for r in v if r["run_mode"] == "raw"]
    if len(allres) > 1:
        fig_tradeoff(allres, out_dir, "combined")
    summary = {"runs": {p: {**info[p], "phases": per_run[p]} for p in per_run}, "pairs": pairs,
               "constants": {"HOME_TOL_M": HOME_TOL_M, "HOME_TOL_RAD": HOME_TOL_RAD, "SPECS": SPECS, "MDD_RATE": MDD_RATE,
                             "GATE_S": S.GATE_S, "S1_TOL_S": S.S1_TOL_S, "RHO_MIN": S.RHO_MIN, "RHO_KEY": S.RHO_KEY,
                             "RHO_RESET": S.RHO_RESET, "LINK_BYTES_S": S.LINK_BYTES_S},
               "note": "readout cost is a property of this implementation; a board-side correlator would remove most of it"}
    with open(os.path.join(out_dir, "exp4_summary.json"), "w") as f:
        json.dump(_jsonable(summary), f, indent=1)
    with open(os.path.join(out_dir, "exp4_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "phase", "run_mode", "prf_hz", "method", "metric", "axis", "value"])
        for p, res in per_run.items():
            for r in res:
                w.writerows(csv_rows(os.path.basename(p), r))
        for pr in pairs:
            for ph, e in pr.get("phases", {}).items():
                for k, v in e["path_agreement"].items():
                    if not k.startswith("_"):
                        w.writerow([os.path.basename(pr["raw"]), ph, "pair", "", "logged_path", k, "",
                                    json.dumps(_jsonable(v))])
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
