"""Experiment 1 analysis: VPETS detection per motion regime, scored against the LOGGED pose.

Reads exp1 run files only (exp1_motion_regimes.py), LIVE or RAW (DESIGN.md 10). The score
of every test-phase interrogation pulse is the board norm stored by a live run (reference
chosen at acquisition, read with vpets.reference_from_live; its rule and logged pose come
from the file) or the host distance of a raw run's waveforms to a reference chosen here by
each rule in REF_RULES_RAW ("medoid" as in vivo, primary unless --ref-rule; "home_medoid"
restricted to pulses within config.LIVE_HOME_TOL_* of home). Every number states its rule.
With the logged phantom state at each pulse (common/sync.py):

- accuracy / sensitivity / specificity at k = K_MARKED, at "refcal_spec=S" (threshold set
  so S of the REFERENCE phase's home pulses fall below it, then applied to the test phase)
  and at "oracle_spec=S" (threshold tuned on the TEST phase's own truth labels: an upper
  bound, labelled "oracle" everywhere), and versus k; a NaN live score (missing board value)
  counts as displaced (n_invalid). The k rule is chosen by the stored params["exp1"]
  ["ref_motion"], never guessed: "still" (stationary reference set, exp1 staircases) ->
  noise floor, threshold = mean(d) + k std(d) of the set's distances to its reference;
  anything else, or absent (older files, excursion regimes) -> upper cluster, mean(U) - k std(U)
  (common/vpets.py rule_threshold);
- noise floors (staircases and stationary references): "ideal" = the stationary reference
  set's distances to its reference (live_reference/d_set), "practical" = test-phase scores
  of pulses held at home (logged pose, logged speed below STILL_*) after the first displaced
  pulse, i.e. the returned-home holds; and for the drift phase (role config.ROLE_DRIFT: a
  second, independent stationary set of full waveforms at home after the test, nothing
  computed on the boards) both "drift_own" = its distances to its OWN medoid (its noise floor,
  side by side with "ideal") and "drift" = host distances of its pulses to the FIRST set's
  reference (the drift over the run);
- the "would have fired therapy while displaced" numbers versus X;
- metrics versus the home tolerance (no guard band);
- excursions: logged displacement at the first pulse called displaced (onset) and at the
  first pulse called home on the way back (return), latency after logged motion onset;
- staircases: detection probability versus step size, logistic fit, 50 % and 95 % points.
  The x axis is the LOGGED step (median logged displacement of the held pulses assigned to a
  commanded step), not the commanded one; the commanded steps stay in "levels";
- the array-to-pose time offset estimated from the data (sync.estimate_time_offset) next to
  the assumed start (raw) or result (live) latency;
- for a live and a raw run of the same motion id (runfile.motion_id: identical commanded paths):
  hashes, agreement of the two LOGGED paths (lag-aligned), and score versus logged
  displacement for both runs (any rates, e.g. live 100 Hz with raw 50 Hz); at EQUAL rates
  also board-vs-host score agreement at matched path points (pulses are not simultaneous).
- latencies carry two uncertainties, reported separately: random (clock fits) and
  systematic (the assumed start/result latency, unmeasured until hw_checkout --steps latency).

"Home" for scoring (all from the logged pose, never the command)::

    home       |p| <= HOME_TOL_M      and  angle <= HOME_TOL_RAD
    displaced  |p| >  DISPLACED_MIN_M or   angle >  DISPLACED_MIN_RAD
    excluded   in between (guard band), within EDGE_GUARD_S of a home/not-home change,
               or no logged pose at that time

The guard band absorbs pose-to-pulse timing error at the edges of holds (5 ms at the
start of a 25 mm/s move is < 0.1 mm, inside the band) and pose noise; ringing after a
stop counts as displaced when the logged pose shows it. The logged pose is the robot's
TCP: rod flex between the flange and the phantom is not seen. "Displacement" on plots and
for X is |p| for translation regimes and the rotation angle for rotation regimes.

Onset/return definitions (per excursion = contiguous pulses with displacement > ONSET_*,
peak above DISPLACED_MIN_*): onset = first pulse from the excursion's first pulse to its
peak called displaced; return = first pulse after the peak called home (up to the next
excursion). An excursion whose preceding pulse was already called displaced is flagged
"pre_alarm" (a false alarm running into the motion) and left out of the onset statistics.
Latency = onset pulse time minus the time the logged displacement crossed ONSET_* (arm log,
125 Hz, interpolated); its uncertainty is the clock-fit uncertainty reported alongside
(raw: executeCommand bracket, board spread, anchor fit residual and skew bound; live: result
arrival jitter; both: controller-fit residual) plus the assumed latency (start for raw,
result for live), which the data-derived offset checks.

Speckle events (exp 4) in the same file are ignored.

Usage::

    ~/.venvs/vpets_in_vitro/bin/python exp1_analysis.py RUN.h5 [RUN2.h5 ...] [--out DIR] [--overwrite]

Per run: <run dir>/data/<run name>/figures/*.png|pdf and exp1_results.json; across runs:
<out root>/exp1_summary/ (summary_bars, summary_mdd, exp1_summary.csv/json).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from common import config as C, figstyle, geometry as G, runfile, sync, vpets as V  # noqa: E402

EVENT               = "interrogation"                                 # the VPETS pulse; other events ignored

# ---- definition of "home" for scoring (logged pose) ---------------------------------
HOME_TOL_M          = 0.10e-3                                         # m, |p| at or below: home
DISPLACED_MIN_M     = 0.20e-3                                         # m, |p| above: displaced (below the 0.25 mm stair step)
HOME_TOL_RAD        = np.deg2rad(0.04)                                # rad
DISPLACED_MIN_RAD   = np.deg2rad(0.08)                                # rad (below the 0.1 deg stair step)
EDGE_GUARD_S        = 0.0                                             # s, also exclude pulses this close to a home/not-home change

# ---- classifier operating points ---------------------------------------------------
K_MARKED            = (1.0, 3.0)                                      # k of the in vivo code (RGH:192) and of the manuscript
K_SUMMARY           = 3.0                                             # k for the shaded decision and the bar chart
K_SWEEP             = np.round(np.arange(-2.0, 6.0001, 0.05), 3)      # k values swept
SPECS               = (0.95, 0.99)                                    # matched-specificity operating points

# ---- "fired while displaced by more than X" ------------------------------------------
FIRE_X_M            = 1.0e-3                                          # m
FIRE_X_RAD          = np.deg2rad(1.0)                                 # rad
TOL_SWEEP_M         = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]) * 1e-3   # m, single-tolerance truth (no guard band)
TOL_SWEEP_RAD       = np.deg2rad([0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])      # rad

# ---- excursion onset / return -----------------------------------------------------------
ONSET_M             = 0.05e-3                                         # m, logged |p| above this = moving away from home
ONSET_RAD           = np.deg2rad(0.02)                                # rad
MERGE_GAP_S         = 0.3                                             # s, excursion runs closer than this are one excursion

# ---- staircase -------------------------------------------------------------------------
STILL_M_S           = 0.5e-3                                          # m/s, logged speed below this = holding
STILL_RAD_S         = np.deg2rad(0.1)                                 # rad/s
PLATEAU_ABS_M       = 0.05e-3                                         # m, a held pulse belongs to step L if |s - L| <= max(abs, rel L)
PLATEAU_ABS_RAD     = np.deg2rad(0.02)                                # rad
PLATEAU_REL         = 0.2
PSYCHO_TARGETS      = (0.5, 0.95)                                     # detection probabilities reported

# ---- reference rules and clocks -----------------------------------------------------------
REF_RULE            = "medoid"                                        # raw runs: primary offline rule (as used in vivo)
REF_RULES_RAW       = ("medoid", "home_medoid")                       # raw runs: every rule reported (home tol C.LIVE_HOME_TOL_*)
SCORE_CHUNK         = 256                                             # pulses per scoring read
PAIR_LAG_MAX_S      = 2.0                                             # s, search range when aligning a live and a raw logged path
PAIR_GRID_S         = 0.008                                           # s, common grid for the path comparison (~125 Hz)
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "exp1_analysis")


REGIME_ORDER = ("axial", "lateral_x", "lateral_y", "rotation")


# ===================================================================================
# loading
# ===================================================================================
def scores_chunked(ds, ref_wf: np.ndarray) -> np.ndarray:
    """:param ds: test records, (n, n_ch, n_samples) int16
    :type ds: h5py.Dataset or ndarray
    :param ref_wf: reference record, (n_ch, n_samples)
    :type ref_wf: ndarray
    :returns: squared distances, (n,) float64
    :rtype: ndarray
    """
    n = ds.shape[0]
    return np.concatenate([V.sq_distance(ds[s:s + SCORE_CHUNK], ref_wf) for s in range(0, n, SCORE_CHUNK)]
                          ) if n else np.zeros(0)


def _exp1_params(rf: runfile.RunFile, test: runfile.PhaseView) -> dict:
    """exp1 parameters stored by exp1_motion_regimes.py, or a best guess from the trajectory meta."""
    p = dict(rf.params.get("exp1", {}))
    if p:
        return p
    kind = str(test.trajectory_meta.get("kind", ""))
    rot = "rotation" in kind
    return {"regime": kind or "unknown", "base": "rotation" if rot else kind or "unknown",
            "dof": "rotation" if rot else "translation", "staircase": kind.startswith("staircase"),
            "prf_hz": test.prf_hz, "repeat": 0}


def threshold_rule_of(params: dict) -> str:
    """Threshold rule from the stored exp1 parameters: noise floor only when the file says the
    reference set was stationary (params["ref_motion"] == "still").

    :param params: params["exp1"] of the run file (or _exp1_params)
    :type params: dict
    :returns: vpets.RULE_FLOOR or vpets.RULE_UPPER
    :rtype: str
    """
    return V.RULE_FLOOR if params.get("ref_motion") == "still" else V.RULE_UPPER


def _arm_window(rd_t: np.ndarray, arm_t: np.ndarray, pad_s: float = 0.5) -> np.ndarray:
    return (arm_t >= rd_t[0] - pad_s) & (arm_t <= rd_t[-1] + pad_s)


def load_run(path: str, ref_rule: str = REF_RULE, start_latency_s: float | None = None,
             result_latency_s: float | None = None) -> dict:
    """Everything the analysis needs from one run file, live or raw.

    Live test phases: the stored board scores against the reference chosen at acquisition
    (vpets.reference_from_live; its rule and logged pose come from the file). Raw test phases:
    host scores of the interrogation waveforms against a reference chosen here by every rule
    in REF_RULES_RAW (vpets.choose_reference); ``ref_rule`` is the primary one.

    :param path: run file
    :type path: str
    :param ref_rule: raw runs: primary reference rule
    :type ref_rule: str
    :param start_latency_s: override of the assumed array start latency (None = from the file)
    :type start_latency_s: float or None
    :param result_latency_s: override of the assumed live result latency (None = from the file)
    :type result_latency_s: float or None
    :returns: dict with name, mode, params, threshold_rule, t (pulse time from the first test
        pulse, s), p_m (n, 3), ang_rad (n,), refs {rule: {"ref", "score", "pose", "ref_score",
        "drift_score"}}, rule (primary), drift_t / drift_lab / drift_own (its own medoid: index,
        n_set, d_set; all None without a drift phase),
        arm_t / arm_p / arm_R, timing, time_offset, synthetic_timing
    :rtype: dict
    """
    with runfile.RunFile(path) as rf:
        tests = [n for n in rf.phase_names if rf.phase(n).role == "test"]
        if not tests:
            raise ValueError(f"{path}: no test phase")
        test = rf.phase(tests[0])
        if not test.reference_phase:
            raise ValueError(f"{path}: test phase has no reference_phase")
        refph = rf.phase(test.reference_phase)
        synthetic = rf.devices.get("array") == "synthetic"
        tim = sync.file_timing(rf)
        al = sync.align_phase(rf, test.name, start_latency_s, result_latency_s)
        k_ev = refph.event_names.index(EVENT)
        rt, rp, rR = sync.align_phase(rf, refph.name, start_latency_s, result_latency_s).for_event(k_ev)
        ref_lab = truth_labels(rp, G.rot_angle(rR), rt)   # for the refcal thresholds
        ds_ref = refph.wfs_dataset(EVENT)
        drifts = [n for n in rf.phase_names if rf.phase(n).role == C.ROLE_DRIFT]
        drift = rf.phase(drifts[0]) if drifts else None
        refs = {}

        def pose(i: int) -> dict:
            return {"index": int(i), "p_mm": (rp[i] * 1e3).tolist(), "disp_mm": float(np.linalg.norm(rp[i]) * 1e3),
                    "angle_deg": float(np.rad2deg(G.rot_angle(rR[i])))}
        if test.mode == C.MODE_LIVE:
            t_host, p, R = al.pulse_host_t, al.p_m, al.R
            lr = refph.live_reference
            if lr is None:
                raise ValueError(f"{path}: live test without a live_reference in phase {refph.name}")
            ref = V.reference_from_live(lr)
            ps = pose(ref.index)
            if "p_m" in lr:   # the pose estimated and stored at acquisition (session.reference_chooser)
                ps["at_acquisition"] = {"disp_mm": float(np.linalg.norm(lr["p_m"]) * 1e3),
                                        "angle_deg": float(np.rad2deg(np.linalg.norm(lr.get("rotvec", np.zeros(3)))))}
            # reference-phase scores computed on the host (board and host norms agree to float32, DESIGN.md 10)
            refs[ref.rule] = {"ref": ref, "score": np.asarray(test.live["score"], float), "pose": ps,
                              "ref_score": scores_chunked(ds_ref, ref.wf)}
            rule = ref.rule
        else:
            t_host, p, R = al.for_event(test.event_names.index(EVENT))
            ds = test.wfs_dataset(EVENT)
            for r in REF_RULES_RAW:
                ref = V.choose_reference(ds_ref, r, rp, rR, C.LIVE_HOME_TOL_M, C.LIVE_HOME_TOL_RAD)
                refs[r] = {"ref": ref, "score": scores_chunked(ds, ref.wf), "pose": pose(ref.index),
                           "ref_score": scores_chunked(ds_ref, ref.wf)}
            rule = ref_rule
        n = min(len(t_host), *(len(v["score"]) for v in refs.values()))
        for v in refs.values():
            v["score"] = v["score"][:n]
            v["drift_score"] = scores_chunked(drift.wfs_dataset(EVENT), v["ref"].wf) if drift is not None else None
        drift_t = drift_lab = drift_own = None
        if drift is not None:
            own = V.make_reference(drift.wfs_dataset(EVENT))
            drift_own = {"index": own.index, "n_set": int(len(own.set_idx)), "d_set": own.d_set}
            try:
                dt, dp, dR = sync.align_phase(rf, drift.name, start_latency_s, result_latency_s).for_event(
                    drift.event_names.index(EVENT))
                drift_t, drift_lab = dt, truth_labels(dp, G.rot_angle(dR), dt)
            except Exception as exc:   # scores stay usable without a time base
                print(f"{path}: drift phase not aligned ({type(exc).__name__}: {exc}); all its pulses used")
        t_host, p, R = t_host[:n], p[:n], R[:n]
        log = rf.arm_log()
        arm_t = al.arm_host_t
        arm_p = log.get("p_m", np.zeros((0, 3)))
        arm_R = G.rotvec_to_R(log["rotvec"]) if len(arm_p) else np.zeros((0, 3, 3))
        a2h, ctrl = al.report["array_to_host"], al.report.get("controller_to_host", {})
        timing = {"mode": test.mode, "assumed_start_latency_ms": tim["start_latency_s"] * 1e3,
                  "assumed_result_latency_ms": tim["result_latency_s"] * 1e3, "array_to_host": a2h,
                  "controller_to_host": ctrl, "board_spread_ms_max": al.report.get("board_spread_ms_max", 0.0)}
        if test.mode == C.MODE_LIVE:
            parts = [a2h.get("arrival_jitter_ms_p99", 0.0)]
        else:
            seg = test.table("segments")
            timing["exec_bracket_half_ms_max"] = float(np.max(seg["host_t_after"] - seg["host_t_before"]) / 2 * 1e3)
            parts = [timing["exec_bracket_half_ms_max"], timing["board_spread_ms_max"], a2h.get("bound_ms", 0.0),
                     a2h.get("resid_ms_max", 0.0)]
        timing["uncertainty_ms_excl_latency"] = float(np.nansum(parts) + ctrl.get("resid_ms_p99", np.nan))
        # systematic: every latency number shifts one-for-one with the assumed latency, which is unmeasured
        kind = "start" if test.mode == C.MODE_RAW else "result"
        timing["systematic_latency_kind"] = kind
        timing["systematic_latency_assumed_ms"] = timing[f"assumed_{kind}_latency_ms"]
        timing["systematic_latency_note"] = (f"assumed {kind} latency, UNMEASURED until hw_checkout.py --steps latency; "
                                             "latencies shift one-for-one with its error")
        try:
            w = _arm_window(t_host, arm_t, 1.0)
            off = sync.estimate_time_offset(t_host, refs[rule]["score"], arm_t[w], arm_p[w], arm_R[w])
            sign = 1.0 if test.mode == C.MODE_RAW else -1.0
            assumed = tim["start_latency_s"] if test.mode == C.MODE_RAW else tim["result_latency_s"]
            time_offset = {"offset_ms": off["offset_s"] * 1e3, "std_ms": off["std_s"] * 1e3, "peak_corr": off["peak_corr"],
                           "implied_latency_ms": (assumed + sign * off["offset_s"]) * 1e3,
                           "latency_kind": "start" if test.mode == C.MODE_RAW else "result"}
        except ValueError as exc:
            time_offset = {"error": str(exc)}
        extra = test.table("extra")
        syn = {}
        if "true_host_fire_t" in extra:
            tf = np.asarray(extra["true_host_fire_t"])
            idx = test.pulse_indices(EVENT)[:n] if test.mode == C.MODE_RAW else np.arange(n)
            if len(tf) > idx.max():
                err = (t_host - tf[idx]) * 1e3
                syn = {"pulse_time_err_ms_median": float(np.median(err)), "pulse_time_err_ms_maxabs": float(np.abs(err).max())}
                if "true_p" in extra and len(extra["true_p"]) > idx.max():
                    syn["pose_err_mm_max"] = float(np.nanmax(np.linalg.norm(p - extra["true_p"][idx], axis=1)) * 1e3)
        t0 = float(t_host[0])
        params = _exp1_params(rf, test)
        return {"path": path, "name": str(rf.attrs["run_name"]), "params": params, "mode": test.mode,
                "threshold_rule": threshold_rule_of(params),
                "drift_t": None if drift_t is None else drift_t - t0, "drift_lab": drift_lab, "drift_own": drift_own,
                "pair": runfile.parse_paired_name(path, "exp1"), "elements": rf.channels.element.copy(),
                "prf_hz": test.prf_hz, "aborted": bool(rf.attrs["aborted"]), "synthetic": synthetic,
                "t": t_host - t0, "p_m": p, "ang_rad": G.rot_angle(R), "refs": refs, "rule": rule, "ref_lab": ref_lab,
                "arm_t": arm_t - t0, "arm_p": arm_p, "arm_R": arm_R, "arm_ang": G.rot_angle(arm_R),
                "timing": timing, "time_offset": time_offset, "synthetic_timing": syn,
                "packet_report": log.get("packet_report", {})}


# ===================================================================================
# scoring helpers
# ===================================================================================
def truth_labels(p_m: np.ndarray, ang_rad: np.ndarray, t_s: np.ndarray, edge_guard_s: float = EDGE_GUARD_S
                 ) -> np.ndarray:
    """Logged-pose truth: 0 home, 1 displaced, -1 excluded (guard band, edge guard, no pose).

    :param p_m: phantom-point position in A, (n, 3) m
    :type p_m: ndarray
    :param ang_rad: rotation angle from home, (n,) rad
    :type ang_rad: ndarray
    :param t_s: pulse times, (n,) s
    :type t_s: ndarray
    :param edge_guard_s: exclusion around home/not-home changes, s
    :type edge_guard_s: float
    :returns: labels, (n,) int8
    :rtype: ndarray
    """
    d = np.linalg.norm(p_m, axis=1)
    ok = np.isfinite(d) & np.isfinite(ang_rad)
    with np.errstate(invalid="ignore"):
        home = ok & (d <= HOME_TOL_M) & (ang_rad <= HOME_TOL_RAD)
        disp = ok & ((d > DISPLACED_MIN_M) | (ang_rad > DISPLACED_MIN_RAD))
    lab = np.full(len(d), -1, np.int8)
    lab[home], lab[disp] = 0, 1
    if edge_guard_s > 0 and len(d) > 1:
        tc = t_s[1:][np.diff(home.astype(np.int8)) != 0]
        if len(tc):
            near = np.abs(t_s[:, None] - tc[None, :]).min(axis=1) < edge_guard_s
            lab[near] = -1
    return lab


def k_equivalent(ref: V.Reference, thr: float, rule: str = V.RULE_UPPER) -> float:
    """k at which the rule's threshold equals ``thr`` (vpets.rule_threshold)."""
    d = np.asarray(ref.d_set, float)
    if rule == V.RULE_FLOOR:
        return float((thr - d.mean()) / d.std()) if d.size and d.std() > 0 else float("nan")
    up = d[d > d.mean()] if d.size else d
    up = up if up.size else d
    return float((up.mean() - thr) / up.std()) if up.size and up.std() > 0 else float("nan")


def spec_threshold(score: np.ndarray, home: np.ndarray, spec: float) -> float:
    """Threshold leaving ``spec`` of the finite home-pulse scores below it (moved = score >= thr).

    vpets.threshold_at_specificity takes the "higher" quantile and calls moved for score > thr
    (common/vpets.py); nextafter keeps that with predict()'s >=.
    """
    sc = np.asarray(score, float)[np.asarray(home, bool)]
    sc = sc[np.isfinite(sc)]
    if not sc.size:
        return float("nan")
    return float(np.nextafter(np.quantile(sc, spec, method="higher"), np.inf))


def operating_points(ref: V.Reference, score: np.ndarray, lab: np.ndarray, ref_score: np.ndarray | None = None,
                     ref_lab: np.ndarray | None = None, rule: str = V.RULE_UPPER) -> dict:
    """Thresholds of the classifiers reported.

    - "k=K": ``rule`` at K_MARKED on the reference set's distances: upper cluster mean(U) - K
      std(U) (the in vivo rule) or noise floor mean(d) + K std(d) (stationary reference set).
    - "refcal_spec=S": leaves S of the reference-phase pulses that are home by the logged pose
      below it; set from the reference phase only, then applied to the test phase (as exp2's
      "refcal"). Needs the reference-phase scores and labels.
    - "oracle_spec=S": leaves S of the TEST phase's own home pulses below it, i.e. tuned on the
      truth labels it is then scored against: an upper bound, not an operating point.

    :returns: name -> {"threshold", "k"}; "moved" means score >= threshold (NaN score: moved)
    :rtype: dict
    """
    ops = {f"k={k:g}": {"threshold": float(V.rule_threshold(ref.d_set, k, rule)), "k": float(k)} for k in K_MARKED}
    if ref_score is not None and ref_lab is not None:
        for sp in SPECS:
            thr = spec_threshold(ref_score, ref_lab == 0, sp)
            ops[f"refcal_spec={sp:g}"] = {"threshold": thr, "k": k_equivalent(ref, thr, rule)}
    for sp in SPECS:
        thr = spec_threshold(score, lab == 0, sp)
        ops[f"oracle_spec={sp:g}"] = {"threshold": thr, "k": k_equivalent(ref, thr, rule)}
    return ops


def predict(score: np.ndarray, thr: float) -> np.ndarray:
    """:returns: called displaced, (n,) bool; a NaN score (missing board value, vpets.n_invalid)
        counts as displaced; a NaN threshold gives all False
    :rtype: ndarray
    """
    if not np.isfinite(thr):
        return np.zeros(len(score), bool)
    with np.errstate(invalid="ignore"):
        return ~(np.asarray(score) < thr)


def fire_curves(s: np.ndarray, pred: np.ndarray, xs: np.ndarray) -> dict:
    """"Would have fired while displaced by more than X", two ways.

    miss_rate(X) = fraction of pulses displaced > X that were called home;
    unsafe_fire(X) = fraction of pulses called home that were displaced > X.

    :param s: displacement coordinate, (n,) (NaN ignored)
    :type s: ndarray
    :param pred: called displaced, (n,) bool
    :type pred: ndarray
    :param xs: thresholds X, (m,)
    :type xs: ndarray
    :returns: x, miss_rate, unsafe_fire, n_displaced (m,)
    :rtype: dict
    """
    ok = np.isfinite(s)
    s, home_call = s[ok], ~pred[ok]
    miss, unsafe, nd = [], [], []
    for x in xs:
        big = s > x
        nd.append(int(big.sum()))
        miss.append(float(np.mean(home_call[big])) if big.any() else float("nan"))
        unsafe.append(float(np.mean(big[home_call])) if home_call.any() else float("nan"))
    return {"x": np.asarray(xs, float), "miss_rate": np.array(miss), "unsafe_fire": np.array(unsafe),
            "n_displaced": np.array(nd)}


def find_excursions(s: np.ndarray, t: np.ndarray, onset: float, min_peak: float,
                    merge_gap_s: float = MERGE_GAP_S) -> list[tuple[int, int, int]]:
    """Contiguous pulse runs with s > onset whose peak exceeds min_peak.

    :param s: displacement coordinate, (n,)
    :type s: ndarray
    :param t: pulse times, (n,) s
    :type t: ndarray
    :param onset: start/end level
    :type onset: float
    :param min_peak: required peak
    :type min_peak: float
    :param merge_gap_s: runs separated by less than this are merged
    :type merge_gap_s: float
    :returns: (first, peak, last) pulse indices per excursion
    :rtype: list of tuple
    """
    with np.errstate(invalid="ignore"):
        mv = np.isfinite(s) & (s > onset)
    edges = np.diff(np.r_[0, mv.astype(np.int8), 0])
    runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and t[a] - t[merged[-1][1]] < merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        seg = np.where(np.isfinite(s[a:b + 1]), s[a:b + 1], -np.inf)
        if seg.max() > min_peak:
            out.append((int(a), int(a + np.argmax(seg)), int(b)))
    return out


def _crossing_time(arm_t: np.ndarray, arm_s: np.ndarray, level: float, t_from: float, t_to: float,
                   upward: bool) -> float:
    """Interpolated time the arm-log displacement crosses ``level`` within [t_from, t_to].

    Upward: the last crossing before t_to; downward: the first crossing after t_from.
    """
    m = (arm_t >= t_from) & (arm_t <= t_to)
    idx = np.flatnonzero(m)
    if len(idx) < 2:
        return float("nan")
    a = arm_s[idx] > level
    ch = np.flatnonzero(a[1:] != a[:-1])
    ch = ch[a[ch + 1]] if upward else ch[~a[ch + 1]]
    if not len(ch):
        return float("nan")
    i = idx[ch[-1] if upward else ch[0]]
    s0, s1, t0, t1 = arm_s[i], arm_s[i + 1], arm_t[i], arm_t[i + 1]
    return float(t0 + (level - s0) / (s1 - s0) * (t1 - t0)) if s1 != s0 else float(t0)


def onset_return(s: np.ndarray, t: np.ndarray, pred: np.ndarray, excursions: list, arm_t: np.ndarray,
                 arm_s: np.ndarray, onset: float) -> list[dict]:
    """Per excursion: displacement and latency at the first displaced call (onset) and at the
    first home call after the peak (return). Definitions in the module docstring.

    :param s: displacement coordinate, (n,)
    :type s: ndarray
    :param t: pulse times, (n,) s
    :type t: ndarray
    :param pred: called displaced, (n,) bool
    :type pred: ndarray
    :param excursions: from find_excursions
    :type excursions: list
    :param arm_t: arm-log times on the pulse time base, (m,) s
    :type arm_t: ndarray
    :param arm_s: arm-log displacement coordinate, (m,)
    :type arm_s: ndarray
    :param onset: ONSET_M or ONSET_RAD
    :type onset: float
    :returns: one dict per excursion
    :rtype: list of dict
    """
    out = []
    for e, (i0, ip, i1) in enumerate(excursions):
        i_next = excursions[e + 1][0] if e + 1 < len(excursions) else len(s)
        t_prev = t[i0 - 1] if i0 > 0 else t[i0] - 1.0
        r = {"first": i0, "peak": ip, "last": i1, "peak_disp": float(s[ip]),
             "pre_alarm": bool(i0 > 0 and pred[i0 - 1])}
        det = np.flatnonzero(pred[i0:ip + 1])
        t_on = _crossing_time(arm_t, arm_s, onset, t_prev - 0.5, t[min(i0 + 1, len(t) - 1)], upward=True)  # pulse-vs-log interpolation differ by < 1 pulse
        if len(det):
            j = i0 + int(det[0])
            r.update(detected=True, onset_disp=float(s[j]), onset_t=float(t[j]),
                     onset_step=float(s[j] - s[j - 1]) if j > 0 else float("nan"),
                     onset_latency_ms=(float(t[j]) - t_on) * 1e3)
        else:
            r.update(detected=False, onset_disp=float("nan"), onset_t=float("nan"), onset_step=float("nan"),
                     onset_latency_ms=float("nan"))
        home = np.flatnonzero(~pred[ip + 1:i_next])
        t_arr = _crossing_time(arm_t, arm_s, onset, t[ip], t[i_next - 1] if i_next - 1 > ip else t[ip] + 1.0,
                               upward=False)
        if len(home):
            k = ip + 1 + int(home[0])
            r.update(returned=True, return_disp=float(s[k]), return_t=float(t[k]),
                     rearm_latency_ms=(float(t[k]) - t_arr) * 1e3)
        else:
            r.update(returned=False, return_disp=float("nan"), return_t=float("nan"), rearm_latency_ms=float("nan"))
        out.append(r)
    return out


def dist_stats(x: np.ndarray) -> dict:
    """:returns: n, median, p25, p75, max of the finite values
    :rtype: dict
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "median": float("nan"), "p25": float("nan"), "p75": float("nan"), "max": float("nan")}
    return {"n": int(len(x)), "median": float(np.median(x)), "p25": float(np.percentile(x, 25)),
            "p75": float(np.percentile(x, 75)), "max": float(np.max(x))}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval of a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def fit_psychometric(levels: np.ndarray, n: np.ndarray, k: np.ndarray, gamma: float) -> dict:
    """Binomial maximum-likelihood fit of p(x) = g + (1 - g) / (1 + exp(-(ln x - mu) / sigma)).

    g is the false-alarm rate measured at home (fixed). The step size at detection
    probability P is exp(mu + sigma ln(q / (1 - q))), q = (P - g) / (1 - g); a model-free
    estimate interpolates the running maximum of the empirical curve in log x. When the
    smallest step is already at P the value is reported as that step with bound "<=".

    :param levels: step sizes, (m,) (> 0)
    :type levels: ndarray
    :param n: pulses per step, (m,)
    :type n: ndarray
    :param k: pulses called displaced per step, (m,)
    :type k: ndarray
    :param gamma: false-alarm rate at home, in [0, 1)
    :type gamma: float
    :returns: mu, sigma, and per target P: x_fit, x_interp, bound ("", "<=", ">")
    :rtype: dict
    """
    levels, n, k = (np.asarray(a, float) for a in (levels, n, k))
    use = n > 0
    lx, n, k = np.log(levels[use]), n[use], k[use]
    g = float(np.clip(gamma if np.isfinite(gamma) else 0.0, 0.0, 0.99))
    out: dict = {"gamma": g}
    if not len(lx):
        return out
    pe = k / n

    def nll(th: np.ndarray) -> float:
        p = g + (1 - g) / (1 + np.exp(-(lx - th[0]) / np.exp(th[1])))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -float(np.sum(k * np.log(p) + (n - k) * np.log(1 - p)))
    # a fit needs at least one step with a partial detection rate; otherwise the transition lies
    # between two steps and only that bracket is known (x_fit NaN, "bracket" given)
    fit_ok = bool(np.any((pe > 0.05) & (pe < 0.95)))
    out["resolved"] = fit_ok
    lo = np.flatnonzero(pe < 0.5)
    hi = np.flatnonzero(pe >= 0.5)
    if len(lo) and len(hi) and not fit_ok:
        out["bracket"] = [float(np.exp(lx[lo[lo < hi[0]].max()])) if np.any(lo < hi[0]) else float("nan"),
                          float(np.exp(lx[hi[0]]))]
    if fit_ok:
        best = min((minimize(nll, [m0, np.log(0.3)], method="Nelder-Mead") for m0 in lx), key=lambda r: r.fun)
        out["mu"], out["sigma"] = float(best.x[0]), float(np.exp(best.x[1]))
    run_max = np.maximum.accumulate(pe)
    for P in PSYCHO_TARGETS:
        key = f"p{int(round(P * 100))}"
        r: dict = {"bound": ""}
        if fit_ok and P > g:
            q = (P - g) / (1 - g)
            r["x_fit"] = float(np.exp(out["mu"] + out["sigma"] * np.log(q / (1 - q))))
        else:
            r["x_fit"] = float("nan")
        hit = np.flatnonzero(run_max >= P)
        if not len(hit):
            r["x_interp"], r["bound"] = float(np.exp(lx[-1])), ">"
        elif hit[0] == 0:
            r["x_interp"], r["bound"] = float(np.exp(lx[0])), "<="
        else:
            i = hit[0]
            f = (P - run_max[i - 1]) / (run_max[i] - run_max[i - 1])
            r["x_interp"] = float(np.exp(lx[i - 1] + f * (lx[i] - lx[i - 1])))
        out[key] = r
    return out


# ===================================================================================
# per-run analysis
# ===================================================================================
def dof_of(rd: dict) -> str:
    return rd["params"].get("dof", "translation")


def disp_coord(rd: dict) -> tuple[np.ndarray, np.ndarray, float, str]:
    """:returns: (s at pulses, s on the arm log, display scale, display unit): |p| in mm or angle in deg
    :rtype: tuple
    """
    if dof_of(rd) == "rotation":
        return rd["ang_rad"], rd["arm_ang"], 180.0 / np.pi, "deg"
    return (np.linalg.norm(rd["p_m"], axis=1), np.linalg.norm(rd["arm_p"], axis=1) if len(rd["arm_p"]) else
            np.zeros(0), 1e3, "mm")


def home_definition() -> dict:
    """:returns: the scoring definition, stored with every result
    :rtype: dict
    """
    return {"home": f"|p| <= {HOME_TOL_M * 1e3:g} mm and angle <= {np.rad2deg(HOME_TOL_RAD):g} deg",
            "displaced": f"|p| > {DISPLACED_MIN_M * 1e3:g} mm or angle > {np.rad2deg(DISPLACED_MIN_RAD):g} deg",
            "excluded": "between the two (guard band), no logged pose"
                        + (f", or within {EDGE_GUARD_S * 1e3:g} ms of a home/not-home change" if EDGE_GUARD_S else ""),
            "HOME_TOL_M": HOME_TOL_M, "DISPLACED_MIN_M": DISPLACED_MIN_M, "HOME_TOL_RAD": HOME_TOL_RAD,
            "DISPLACED_MIN_RAD": DISPLACED_MIN_RAD, "EDGE_GUARD_S": EDGE_GUARD_S, "ONSET_M": ONSET_M,
            "ONSET_RAD": ONSET_RAD, "source": "logged robot pose (RTDE actual TCP -> phantom point), not the command"}


def nominal_floor(rd: dict) -> float:
    """Sampling-limited floor: nominal cruise speed / PRF (m or rad).

    Staircase steps shorter than the ramp never reach cruise, so the floor there is lower.
    """
    p = rd["params"]
    if p.get("staircase"):
        v = p.get("stair_rot_speed_rad_s") if dof_of(rd) == "rotation" else p.get("stair_speed_m_s")
    else:
        v = p.get("rot_speed_rad_s") if dof_of(rd) == "rotation" else p.get("excursion_speed_m_s")
    return float(v) / rd["prf_hz"] if v else float("nan")


def held_mask(rd: dict) -> np.ndarray:
    """:returns: pulses whose logged speed (arm log, interpolated) is below STILL_M_S / STILL_RAD_S,
        (n,) bool; all False without an arm log
    :rtype: ndarray
    """
    rot = dof_of(rd) == "rotation"
    _, arm_s, _, _ = disp_coord(rd)
    if len(arm_s) < 3:
        return np.zeros(len(rd["t"]), bool)
    v = np.abs(np.interp(rd["t"], rd["arm_t"], np.gradient(arm_s, rd["arm_t"])))
    return v < (STILL_RAD_S if rot else STILL_M_S)


def returned_home_mask(lab: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Pulses of the returned-home holds: held, home by the logged pose, and after the first
    pulse labelled displaced (so the initial hold before any move is left out).

    :param lab: truth_labels of the test pulses, (n,)
    :type lab: ndarray
    :param held: held_mask, (n,) bool
    :type held: ndarray
    :returns: (n,) bool; all False if no pulse was displaced
    :rtype: ndarray
    """
    out = np.asarray(held, bool) & (np.asarray(lab) == 0)
    disp = np.flatnonzero(np.asarray(lab) == 1)
    out[:disp[0] if disp.size else len(out)] = False
    return out


def floor_stats(x: np.ndarray, thresholds: dict) -> dict:
    """Distribution of one noise-floor set and the fraction of it called displaced per threshold.

    :param x: distances or scores, (m,); NaN (invalid live score) counts as called displaced
    :type x: ndarray
    :param thresholds: operating-point name -> threshold
    :type thresholds: dict
    :returns: n, n_invalid, mean, std, median, p95, max (finite values), frac_called_displaced {name: float}
    :rtype: dict
    """
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    nan = float("nan")
    return {"n": int(len(x)), "n_invalid": int(len(x) - len(f)),
            "mean": float(f.mean()) if len(f) else nan, "std": float(f.std()) if len(f) else nan,
            "median": float(np.median(f)) if len(f) else nan,
            "p95": float(np.percentile(f, 95)) if len(f) else nan, "max": float(f.max()) if len(f) else nan,
            "frac_called_displaced": {n: float(np.mean(predict(x, t))) if len(x) else nan
                                      for n, t in thresholds.items()}}


def noise_floors(rd: dict, ops: dict, lab: np.ndarray) -> tuple[dict, dict]:
    """The idealised, practical and drift noise floors (module docstring) against rd["ref"].

    "ideal" only when the reference set was stationary (threshold rule noise floor); "drift"
    (distances to the first set's reference, restricted to pulses home by the logged pose when
    the phase could be aligned) and "drift_own" (distances to the drift set's own medoid, all
    pulses, medoid excluded, as "ideal") only with a drift phase. Live practical-floor values are board scores; ideal and drift are host distances
    (they agree to float32 rounding, DESIGN.md 10).

    :param rd: load_run output with rd["score"], rd["ref"], rd["drift_score"] set
    :type rd: dict
    :param ops: operating_points output
    :type ops: dict
    :param lab: truth_labels of the test pulses, (n,)
    :type lab: ndarray
    :returns: (floors dict for the results, raw value arrays per floor for figures)
    :rtype: tuple of dict
    """
    thr = {n: o["threshold"] for n, o in ops.items()}
    out: dict = {"threshold_rule": rd["threshold_rule"], "ref_motion": rd["params"].get("ref_motion")}
    sets: dict = {}
    if rd["threshold_rule"] == V.RULE_FLOOR:
        d = np.asarray(rd["ref"].d_set, float)
        rl = np.delete(np.asarray(rd["ref_lab"]), rd["ref"].index) if len(rd["ref_lab"]) == len(d) + 1 else None
        out["ideal"] = {"source": "stationary reference set: distances to its reference, reference excluded",
                        **floor_stats(d, thr), "n_not_home_logged": None if rl is None else int(np.sum(rl != 0))}
        sets["ideal"] = d
    m = returned_home_mask(lab, held_mask(rd))
    out["practical"] = {"source": "test phase: held at home (logged pose) after the first displaced pulse",
                        **floor_stats(rd["score"][m], thr)}
    sets["practical"] = rd["score"][m]
    ds = rd.get("drift_score")
    if ds is not None:
        dl = rd.get("drift_lab")
        use = np.ones(len(ds), bool) if dl is None or len(dl) != len(ds) else dl == 0
        x = ds[use]
        h = len(x) // 2
        out["drift"] = {"source": "drift phase at home after the test phase: host distances to the reference",
                        **floor_stats(x, thr), "n_not_home_logged": int(np.sum(~use)),
                        "median_first_half": float(np.median(x[:h])) if h else float("nan"),
                        "median_second_half": float(np.median(x[h:])) if len(x) - h else float("nan")}
        sets["drift"] = x
    do = rd.get("drift_own")
    if do is not None:
        out["drift_own"] = {"source": "drift phase: distances to its own medoid, medoid excluded (its noise floor)",
                            **floor_stats(do["d_set"], thr), "medoid_index": int(do["index"]), "n_set": do["n_set"]}
        sets["drift_own"] = np.asarray(do["d_set"], float)
    return out, sets


def staircase_curve(rd: dict, s: np.ndarray, lab: np.ndarray, ops: dict) -> dict:
    """Detection probability versus step size from the held pulses of a staircase run.

    Held pulses are assigned to a commanded step by their logged displacement (within
    max(PLATEAU_ABS, PLATEAU_REL x step)); the x value of a step is the MEDIAN LOGGED
    displacement of its pulses (``x_logged``), which is what the psychometric fit uses. The
    commanded steps are kept in ``levels``; per-step arrays are in commanded order.
    """
    p = rd["params"]
    rot = dof_of(rd) == "rotation"
    levels = np.asarray(p.get("stair_steps_rad" if rot else "stair_steps_m", []), float)
    _, arm_s, _, _ = disp_coord(rd)
    if not len(levels) or len(arm_s) < 3:
        return {}
    held = held_mask(rd)
    tol = np.maximum(PLATEAU_ABS_RAD if rot else PLATEAU_ABS_M, PLATEAU_REL * levels)
    with np.errstate(invalid="ignore"):
        member = held[:, None] & (np.abs(s[:, None] - levels[None, :]) <= tol[None, :])
    home = held & (lab == 0)
    n = member.sum(axis=0)
    pct = np.array([np.percentile(s[member[:, j]], [25, 50, 75]) if n[j] else [np.nan] * 3
                    for j in range(len(levels))])
    out = {"levels": levels, "x_logged": pct[:, 1], "x_logged_p25": pct[:, 0], "x_logged_p75": pct[:, 2],
           "x_axis": "logged", "n": n, "n_home": int(home.sum()), "curves": {}}
    order = np.argsort(np.where(np.isfinite(pct[:, 1]), pct[:, 1], np.inf), kind="stable")
    use = order[n[order] > 0]
    for name, op in ops.items():
        pred = predict(rd["score"], op["threshold"])
        k = (member & pred[:, None]).sum(axis=0)
        fa = float(pred[home].mean()) if home.any() else float("nan")
        ci = np.array([wilson(int(a), int(b)) for a, b in zip(k, n)])
        out["curves"][name] = {"k": k, "p": np.where(n > 0, k / np.maximum(n, 1), np.nan),
                               "ci": ci, "false_alarm_home": fa,
                               "fit": fit_psychometric(pct[use, 1], n[use], k[use], fa)}
    return out


def analyse_run(rd: dict) -> dict:
    """All per-run numbers (see module docstring) with the primary reference rule; raw runs
    also get the main numbers with every other rule in REF_RULES_RAW under "alt".

    :param rd: from load_run (rd["score"], rd["ref"] are set here to the primary rule)
    :type rd: dict
    :returns: results (arrays inside; to_jsonable() for writing)
    :rtype: dict
    """
    rd["score"], rd["ref"] = rd["refs"][rd["rule"]]["score"], rd["refs"][rd["rule"]]["ref"]
    rd["ref_score"] = rd["refs"][rd["rule"]]["ref_score"]
    rd["drift_score"] = rd["refs"][rd["rule"]].get("drift_score")
    res = _analyse(rd, floors=True)
    res["alt"] = {}
    for rule, v in rd["refs"].items():
        if rule == rd["rule"]:
            continue
        r = _analyse({**rd, "score": v["score"], "ref": v["ref"], "ref_score": v["ref_score"], "rule": rule})
        res["alt"][rule] = {"reference_rule": rule, "medoid": r["medoid"], "metrics": r["metrics"],
                            "excursions": {n: {k: x for k, x in e.items() if k != "per_excursion"}
                                           for n, e in r["excursions"].items()},
                            "staircase_fits": {n: c["fit"] for n, c in
                                               (r.get("staircase_curve") or {}).get("curves", {}).items()}}
    return res


def _analyse(rd: dict, floors: bool = False) -> dict:
    """Per-run numbers for the score and reference in rd["score"], rd["ref"]; with ``floors``
    also the noise floors (staircases, stationary references), their value arrays left in
    rd["floor_sets"] for the figure."""
    s, arm_s, scale, unit = disp_coord(rd)
    rot = dof_of(rd) == "rotation"
    rule = rd["threshold_rule"]
    lab = truth_labels(rd["p_m"], rd["ang_rad"], rd["t"])
    m = lab >= 0
    ops = operating_points(rd["ref"], rd["score"], lab, rd["ref_score"], rd["ref_lab"], rule)
    fire_x = FIRE_X_RAD if rot else FIRE_X_M
    res: dict = {"name": rd["name"], "path": rd["path"], "regime": rd["params"].get("regime"),
                 "base": rd["params"].get("base"), "dof": dof_of(rd), "staircase": bool(rd["params"].get("staircase")),
                 "prf_hz": rd["prf_hz"], "repeat": rd["params"].get("repeat", 0), "aborted": rd["aborted"],
                 "synthetic": rd["synthetic"], "unit": unit, "scale": scale, "home_definition": home_definition(),
                 "n_pulses": int(len(s)), "n_home": int(np.sum(lab == 0)), "n_displaced": int(np.sum(lab == 1)),
                 "n_excluded": int(np.sum(lab == -1)), "n_invalid": int(V.n_invalid(rd["score"])),
                 "fire_x": fire_x, "operating_points": ops,
                 "timing": rd["timing"], "synthetic_timing": rd["synthetic_timing"],
                 "packet_report": rd["packet_report"], "floor_nominal": nominal_floor(rd),
                 "mode": rd["mode"], "pair": rd["pair"], "reference_rule": rd["rule"], "threshold_rule": rule,
                 "ref_motion": rd["params"].get("ref_motion"),
                 "medoid": rd["refs"][rd["rule"]]["pose"], "time_offset": rd["time_offset"]}
    res["metrics"] = {}
    s_max = float(np.nanmax(s)) if np.isfinite(s).any() else 0.0
    x_lo = (ONSET_RAD if rot else ONSET_M) / 2
    xs = np.geomspace(x_lo, max(s_max, 2 * x_lo), 200)
    res["fire_curves"] = {}
    for name, op in ops.items():
        pred = predict(rd["score"], op["threshold"])
        c = V.confusion(pred[m], lab[m] == 1) if m.any() else {}
        fc = fire_curves(s, pred, np.array([fire_x]))
        res["metrics"][name] = {**c, "threshold": op["threshold"], "k": op["k"],
                                "miss_rate_gt_X": float(fc["miss_rate"][0]), "unsafe_fire_gt_X": float(fc["unsafe_fire"][0])}
        res["fire_curves"][name] = fire_curves(s, pred, xs)
    k_hi = max([K_SWEEP[-1]] + [o["k"] + 1.0 for o in ops.values() if np.isfinite(o["k"])])   # reach the matched-spec k
    ks = np.r_[K_SWEEP, np.arange(K_SWEEP[-1] + 0.25, k_hi + 0.25, 0.25)]
    res["sweep_k"] = V.sweep_k_scores(rd["score"][m], rd["ref"].d_set, ks, lab[m] == 1, rule) if m.any() else {}
    tols = TOL_SWEEP_RAD if rot else TOL_SWEEP_M
    ok = np.isfinite(s)
    res["tol_sweep"] = {"tol": tols}
    for name, op in ops.items():
        pred = predict(rd["score"], op["threshold"])
        rows = [V.confusion(pred[ok], s[ok] > tol) for tol in tols]
        res["tol_sweep"][name] = {q: np.array([r[q] for r in rows]) for q in ("sensitivity", "specificity", "accuracy")}

    exc = find_excursions(s, rd["t"], ONSET_RAD if rot else ONSET_M, DISPLACED_MIN_RAD if rot else DISPLACED_MIN_M)
    res["excursions"] = {}
    for name, op in ops.items():
        pred = predict(rd["score"], op["threshold"])
        ev = onset_return(s, rd["t"], pred, exc, rd["arm_t"], arm_s, ONSET_RAD if rot else ONSET_M)
        clean = [e for e in ev if not e["pre_alarm"]]
        res["excursions"][name] = {
            "per_excursion": ev, "n": len(ev), "n_pre_alarm": sum(e["pre_alarm"] for e in ev),
            "n_missed": sum(not e["detected"] for e in clean), "n_never_home": sum(not e["returned"] for e in ev),
            "onset": dist_stats([e["onset_disp"] for e in clean]),
            "return": dist_stats([e["return_disp"] for e in ev]),
            "onset_latency_ms": dist_stats([e["onset_latency_ms"] for e in clean]),
            "latency_systematic": {k: rd["timing"][k] for k in ("systematic_latency_kind", "systematic_latency_assumed_ms",
                                                                 "systematic_latency_note")},
            "rearm_latency_ms": dist_stats([e["rearm_latency_ms"] for e in ev]),
            "onset_step": dist_stats([e["onset_step"] for e in clean])}
    if res["staircase"]:
        res["staircase_curve"] = staircase_curve(rd, s, lab, ops)
    res["noise_floors"] = None
    if floors and (res["staircase"] or rule == V.RULE_FLOOR or rd.get("drift_score") is not None):
        res["noise_floors"], rd["floor_sets"] = noise_floors(rd, ops, lab)
    return res


# ===================================================================================
# figures
# ===================================================================================
def _legend(ax, **kw) -> None:
    ax.legend(fontsize=12, frameon=False, **kw)


def _decision_shade(ax, t: np.ndarray, pred: np.ndarray) -> None:
    tr = ax.get_xaxis_transform()
    ax.fill_between(t, 0, 1, where=~pred, step="mid", color=figstyle.COLOR_WITHIN, alpha=figstyle.SHADE_ALPHA,
                    transform=tr, lw=0)
    ax.fill_between(t, 0, 1, where=pred, step="mid", color=figstyle.COLOR_EXCEEDED, alpha=figstyle.SHADE_ALPHA,
                    transform=tr, lw=0)


def fig_score_time(rd: dict, res: dict):
    """Distance score vs time (decision at K_SUMMARY shaded) over the logged displacement (truth shaded)."""
    s, _, sc, unit = disp_coord(rd)
    t, score = rd["t"], rd["score"]
    lab = truth_labels(rd["p_m"], rd["ang_rad"], t)
    op = res["operating_points"][f"k={K_SUMMARY:g}"]
    pred = predict(score, op["threshold"])
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(14, 9), height_ratios=[1.3, 1])
    _decision_shade(a1, t, pred)
    a1.plot(t, score, ".-", ms=3, lw=0.6, color="k")
    for name, o in res["operating_points"].items():
        if np.isfinite(o["threshold"]) and o["threshold"] > 0:
            a1.axhline(o["threshold"], ls="--" if name.startswith("k") else ":", lw=1.2,
                       color={"k=1": "C0", "k=3": "C3"}.get(name, "C2"), label=f"{name} (k={o['k']:.2f})")
    a1.set_yscale("log")
    a1.set_ylabel("distance score")
    _legend(a1, loc="center left", bbox_to_anchor=(1.01, 0.5))
    a1.set_title(f"{res['name']}: {res['mode']}, reference {res['reference_rule']}; shaded = decision at "
                 f"k={K_SUMMARY:g} (green home, red displaced)", fontsize=14)
    a2.plot(rd["arm_t"], disp_coord(rd)[1] * sc, "-", lw=0.8, color="0.6", label="arm log (125 Hz)")
    for code, col, lbl in ((0, figstyle.COLOR_WITHIN, "truth home"), (1, figstyle.COLOR_EXCEEDED, "truth displaced"),
                           (-1, "0.5", "excluded")):
        mm = lab == code
        a2.plot(t[mm], s[mm] * sc, ".", ms=4, color=col if code != 0 else "green", label=lbl)
    rot = dof_of(rd) == "rotation"
    a2.axhline((HOME_TOL_RAD if rot else HOME_TOL_M) * sc, color="green", lw=0.8, ls="--")
    a2.axhline((DISPLACED_MIN_RAD if rot else DISPLACED_MIN_M) * sc, color="red", lw=0.8, ls="--")
    a2.set_yscale("symlog", linthresh=(DISPLACED_MIN_RAD if rot else DISPLACED_MIN_M) * sc)
    a2.set_ylabel(f"logged {'angle' if rot else '|p|'} ({unit})")
    a2.set_xlabel("time from first test pulse (s)")
    a2.set_xlim(t[0], t[-1])
    a2.set_ylim(bottom=0)
    _legend(a2, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig


def fig_threshold_sweep(res: dict):
    sw = res["sweep_k"]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    if sw:
        for q, c in (("accuracy", "k"), ("sensitivity", "C3"), ("specificity", "C0")):
            ax.plot(sw["k"], sw[q], color=c, label=q)
    for k in K_MARKED:
        ax.axvline(k, color="0.4", ls="--", lw=1)
        ax.text(k, 0.02, f" k={k:g}", fontsize=12, color="0.3")
    for i, sp in enumerate(SPECS):
        o = res["operating_points"][f"oracle_spec={sp:g}"]
        if np.isfinite(o["k"]):
            y = res["metrics"][f"oracle_spec={sp:g}"]["sensitivity"]
            ax.plot(o["k"], y, "o", color="C3", mfc="w", ms=9)
            ax.annotate(f"oracle spec {sp:g}: k={o['k']:.2f}", (o["k"], y), fontsize=11, ha="right",
                        xytext=(-8, -18 - 16 * i), textcoords="offset points")
    ax.set_xlabel("k  (threshold = mean(d) + k std(d), stationary reference)" if res.get("threshold_rule") == V.RULE_FLOOR
                  else "k  (threshold = mean(U) - k std(U))")
    ax.set_ylabel("fraction")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"{res['name']}  (n scored = {res['n_home'] + res['n_displaced']}, excluded = {res['n_excluded']})",
                 fontsize=13)
    _legend(ax, loc="center right")
    return fig


def fig_fire(res: dict):
    sc, unit = res["scale"], res["unit"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6))
    for name, fc in res["fire_curves"].items():
        a1.plot(fc["x"] * sc, fc["miss_rate"], label=name)
        a2.plot(fc["x"] * sc, fc["unsafe_fire"], label=name)
    for a, yl in ((a1, "called home | displaced > X"), (a2, "displaced > X | called home")):
        a.axvline(res["fire_x"] * sc, color="0.4", ls="--", lw=1)
        a.set_xscale("log")
        a.set_xlabel(f"X ({unit})")
        a.set_ylabel(yl, fontsize=16)
        a.set_ylim(-0.02, 1.02)
    _legend(a2)
    fig.suptitle(f"{res['name']}: would have fired while displaced", fontsize=14)
    return fig


def fig_tolerance(res: dict):
    ts = res["tol_sweep"]
    sc, unit = res["scale"], res["unit"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)
    for a, q in zip(axs, ("accuracy", "sensitivity", "specificity")):
        for name in res["operating_points"]:
            a.plot(ts["tol"] * sc, ts[name][q], "o-", ms=4, label=name)
        a.set_xscale("log")
        a.set_xlabel(f"home tolerance ({unit})", fontsize=16)
        a.set_title(q, fontsize=15)
    axs[0].set_ylabel("fraction")
    _legend(axs[2])
    fig.suptitle(f"{res['name']}: metrics vs single home tolerance (no guard band)", fontsize=14)
    return fig


def fig_onset_return(res: dict):
    sc, unit = res["scale"], res["unit"]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    names = list(res["excursions"])
    for i, name in enumerate(names):
        ev = res["excursions"][name]["per_excursion"]
        on = np.array([e["onset_disp"] for e in ev if not e["pre_alarm"]]) * sc
        rt = np.array([e["return_disp"] for e in ev]) * sc
        jit = (np.arange(len(on)) - len(on) / 2) * 0.03
        ax.plot(i - 0.15 + jit, on, "^", color="C3", ms=8, label="onset" if i == 0 else None)
        jit = (np.arange(len(rt)) - len(rt) / 2) * 0.03
        ax.plot(i + 0.15 + jit, rt, "v", color="C0", ms=8, label="return" if i == 0 else None)
    fl = res["floor_nominal"] * sc
    if np.isfinite(fl):
        ax.axhline(fl, color="0.3", ls="--", lw=1, label=f"speed/PRF = {fl:.3g} {unit}")
    ax.set_xticks(range(len(names)), [f"{n}\n{res['excursions'][n]['n_missed']} missed / {res['excursions'][n]['n']}"
                                      for n in names], fontsize=12)
    ax.set_ylabel(f"logged displacement ({unit})")
    ax.set_yscale("symlog", linthresh=max(fl if np.isfinite(fl) else 0.01, 1e-3))
    ax.set_ylim(bottom=0)
    ax.set_title(f"{res['name']}: displacement at first displaced call / first home call", fontsize=13)
    _legend(ax)
    return fig


def fig_psychometric(res: dict):
    st = res.get("staircase_curve") or {}
    sc, unit = res["scale"], res["unit"]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    if st:
        cmd = st["levels"] * sc
        lv = np.where(np.isfinite(st["x_logged"]), st["x_logged"], st["levels"]) * sc
        xerr = np.abs(np.vstack([st["x_logged"] - st["x_logged_p25"], st["x_logged_p75"] - st["x_logged"]])) * sc
        xerr = np.where(np.isfinite(xerr), xerr, 0.0)
        xx = np.geomspace(np.nanmin(lv) * 0.5, np.nanmax(lv) * 1.5, 200)
        for i, (name, cu) in enumerate(st["curves"].items()):
            c = f"C{i}"
            yerr = np.abs(np.vstack([cu["p"] - cu["ci"][:, 0], cu["ci"][:, 1] - cu["p"]]))
            ax.errorbar(lv * (1 + 0.03 * (i - 1)), cu["p"], yerr=yerr, xerr=xerr, fmt="o", color=c, capsize=3,
                        label=f"{name} (FA at home {cu['false_alarm_home']:.2f})")
            f = cu["fit"]
            if "mu" in f:
                g = f["gamma"]
                ax.plot(xx, g + (1 - g) / (1 + np.exp(-(np.log(xx / sc) - f["mu"]) / f["sigma"])), "-", color=c, lw=1)
                for P in PSYCHO_TARGETS:
                    x = f[f"p{int(round(P * 100))}"]["x_fit"] * sc
                    if np.isfinite(x):
                        ax.plot(x, P, "|", color=c, ms=18, mew=2)
        for P in PSYCHO_TARGETS:
            ax.axhline(P, color="0.6", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks(lv, [f"{v:.3g}\n({c:g})" for v, c in zip(lv, cmd)], fontsize=11)
    ax.set_xlabel(f"logged step from home, median of held pulses ({unit}); (commanded)")
    ax.set_ylabel("P(called displaced)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(f"{res['name']}: detection vs step (held pulses, Wilson 95 % CI)", fontsize=13)
    _legend(ax, loc="lower right")
    return fig


def fig_noise_floors(rd: dict, res: dict):
    """Histograms of the noise-floor sets (log distance) with the k thresholds of the run's rule."""
    sets, nf = rd.get("floor_sets") or {}, res.get("noise_floors") or {}
    fig, ax = plt.subplots(figsize=(11, 6.5))
    vals = [np.asarray(v, float) for v in sets.values()]
    vals = [v[np.isfinite(v) & (v > 0)] for v in vals]
    allv = np.concatenate(vals) if vals else np.zeros(0)
    if allv.size:
        bins = np.geomspace(allv.min(), allv.max() * 1.001, 50) if allv.max() > allv.min() else 20
        for (name, _), v, c in zip(sets.items(), vals, ("C0", "C2", "C1", "C5")):
            st = nf.get(name, {})
            ax.hist(v, bins=bins, histtype="step", lw=1.8, color=c, density=True,
                    label=f"{name} (n={st.get('n', len(v))}, median {st.get('median', np.nan):.3g})")
        ax.set_xscale("log")
    for name, o in res["operating_points"].items():
        if name.startswith("k=") and np.isfinite(o["threshold"]) and o["threshold"] > 0:
            ax.axvline(o["threshold"], ls="--", lw=1.2, color={"k=1": "C4", "k=3": "C3"}.get(name, "0.4"),
                       label=f"{name} ({res['threshold_rule']})")
    ax.set_xlabel("distance to the reference (live practical floor: board score)")
    ax.set_ylabel("density")
    ax.set_title(f"{res['name']}: noise floors (ideal = reference set to its medoid, practical = returned-home "
                 "holds,\ndrift = end set to the reference, drift_own = end set to its own medoid)", fontsize=12)
    _legend(ax, loc="upper right")
    return fig


def summary_rows(results: list[dict]) -> list[dict]:
    """One flat row per run: every scalar number."""
    rows = []
    for r in results:
        row = {k: r[k] for k in ("name", "mode", "reference_rule", "threshold_rule", "ref_motion", "regime", "dof",
                                 "staircase", "prf_hz", "repeat", "aborted", "synthetic", "unit", "n_pulses", "n_home",
                                 "n_displaced", "n_excluded")}
        row["motion_id"] = r["pair"].get("motion_id", "")
        sc = r["scale"]
        row["fire_x_disp"] = r["fire_x"] * sc
        row["medoid_disp_mm"], row["medoid_angle_deg"] = r["medoid"]["disp_mm"], r["medoid"]["angle_deg"]
        row["floor_nominal_disp"] = r["floor_nominal"] * sc
        row["latency_random_unc_ms"] = r["timing"]["uncertainty_ms_excl_latency"]
        row["latency_systematic_kind"] = r["timing"]["systematic_latency_kind"]
        row["latency_systematic_assumed_ms_unmeasured"] = r["timing"]["systematic_latency_assumed_ms"]
        row["n_invalid"] = r["n_invalid"]
        row["assumed_start_latency_ms"] = r["timing"]["assumed_start_latency_ms"]
        row["assumed_result_latency_ms"] = r["timing"]["assumed_result_latency_ms"]
        to = r["time_offset"]
        row["est_time_offset_ms"], row["est_time_offset_std_ms"] = to.get("offset_ms"), to.get("std_ms")
        row["implied_latency_ms"], row["implied_latency_kind"] = to.get("implied_latency_ms"), to.get("latency_kind", "")
        for rule, alt in r.get("alt", {}).items():
            row[f"alt[{rule}]:medoid_disp_mm"] = alt["medoid"]["disp_mm"]
            row[f"alt[{rule}]:medoid_angle_deg"] = alt["medoid"]["angle_deg"]
            for name, mt in alt["metrics"].items():
                for q in ("k", "accuracy", "sensitivity", "specificity", "miss_rate_gt_X"):
                    row[f"alt[{rule}]:{name}:{q}"] = mt.get(q)
            for name, ex in alt["excursions"].items():
                row[f"alt[{rule}]:{name}:onset_median_disp"] = ex["onset"]["median"] * sc
        for name, mt in r["metrics"].items():
            for q in ("threshold", "k", "accuracy", "sensitivity", "specificity", "miss_rate_gt_X", "unsafe_fire_gt_X"):
                row[f"{name}:{q}"] = mt.get(q)
        for name, ex in r["excursions"].items():
            row[f"{name}:n_exc"], row[f"{name}:n_missed"] = ex["n"], ex["n_missed"]
            row[f"{name}:n_pre_alarm"], row[f"{name}:n_never_home"] = ex["n_pre_alarm"], ex["n_never_home"]
            for part in ("onset", "return", "onset_step"):
                for q in ("median", "p25", "p75", "max"):
                    row[f"{name}:{part}_{q}_disp"] = ex[part][q] * sc
            for part in ("onset_latency_ms", "rearm_latency_ms"):
                for q in ("median", "p25", "p75", "max"):
                    row[f"{name}:{part}_{q}"] = ex[part][q]
        for floor, st in ((k, v) for k, v in (r.get("noise_floors") or {}).items() if isinstance(v, dict)):
            for q in ("n", "mean", "std", "median", "p95", "max"):
                row[f"floor_{floor}:{q}"] = st.get(q)
            for name, fr in st.get("frac_called_displaced", {}).items():
                row[f"floor_{floor}:{name}:frac_called_displaced"] = fr
        if r.get("staircase_curve"):
            row["stair_x_axis"] = r["staircase_curve"].get("x_axis", "commanded")
        for name, cu in (r.get("staircase_curve") or {}).get("curves", {}).items():
            row[f"{name}:stair_false_alarm_home"] = cu["false_alarm_home"]
            for P in PSYCHO_TARGETS:
                f = cu["fit"].get(f"p{int(round(P * 100))}", {})
                row[f"{name}:stair_x{int(round(P * 100))}_fit_disp"] = f.get("x_fit", np.nan) * sc
                row[f"{name}:stair_x{int(round(P * 100))}_interp_disp"] = f.get("x_interp", np.nan) * sc
                row[f"{name}:stair_x{int(round(P * 100))}_bound"] = f.get("bound", "")
            br = cu["fit"].get("bracket", [np.nan, np.nan])
            row[f"{name}:stair_transition_between_disp"] = f"{br[0] * sc:g}-{br[1] * sc:g}" if "bracket" in cu["fit"] else ""
        rows.append(row)
    return rows


def fig_summary_bars(results: list[dict]):
    """Grouped bars (regime x mode/rate) of accuracy / sensitivity / specificity at K_SUMMARY, as manuscript
    Fig. 6; each run with its primary reference rule (live: the acquisition rule)."""
    exc = [r for r in results if not r["staircase"]]
    regimes = [g for g in REGIME_ORDER if any(r["base"] == g for r in exc)] + sorted(
        {r["base"] for r in exc} - set(REGIME_ORDER))
    rates = sorted({(r["mode"], r["prf_hz"]) for r in exc}, key=lambda x: (x[0] != C.MODE_LIVE, -x[1]))
    name = f"k={K_SUMMARY:g}"
    fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    w = 0.8 / max(len(rates), 1)
    for a, q in zip(axs, ("accuracy", "sensitivity", "specificity")):
        for j, rate in enumerate(rates):
            for i, g in enumerate(regimes):
                v = np.array([r["metrics"][name][q] for r in exc if r["base"] == g and (r["mode"], r["prf_hz"]) == rate],
                             float)
                if not len(v):
                    continue
                x = i + (j - (len(rates) - 1) / 2) * w
                a.bar(x, np.nanmean(v), w * 0.9, color=f"C{j}", yerr=np.nanstd(v) if len(v) > 1 else None,
                      capsize=4, label=f"{rate[0]} {rate[1]:g} Hz" if i == 0 else None)
                a.plot(np.full(len(v), x), v, "k.", ms=6)
        a.set_xticks(range(len(regimes)), regimes, rotation=20, fontsize=14)
        a.set_title(q, fontsize=18)
        a.set_ylim(0, 1.05)
    axs[0].set_ylabel(f"fraction (k = {K_SUMMARY:g})")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=len(rates), fontsize=14, frameon=False)
    fig.subplots_adjust(top=0.84)
    return fig


def fig_summary_mdd(results: list[dict]):
    """Onset displacement per regime x rate (translation mm, rotation deg) with speed/PRF floors."""
    exc = [r for r in results if not r["staircase"]]
    name = f"k={K_SUMMARY:g}"
    groups = sorted({(r["dof"], r["base"], r["mode"], r["prf_hz"]) for r in exc},
                    key=lambda g: (g[0] == "rotation", REGIME_ORDER.index(g[1]) if g[1] in REGIME_ORDER else 9, g[2], g[3]))
    dofs = [d for d in ("translation", "rotation") if any(g[0] == d for g in groups)]
    fig, axs = plt.subplots(1, max(len(dofs), 1), figsize=(8 * max(len(dofs), 1), 6.5), squeeze=False)
    for a, d in zip(axs[0], dofs):
        gs = [g for g in groups if g[0] == d]
        for i, g in enumerate(gs):
            rr = [r for r in exc if (r["dof"], r["base"], r["mode"], r["prf_hz"]) == g]
            sc = rr[0]["scale"]
            on = np.array([e["onset_disp"] for r in rr for e in r["excursions"][name]["per_excursion"]
                           if not e["pre_alarm"]]) * sc
            on = on[np.isfinite(on)]
            if len(on):
                a.boxplot([on], positions=[i], widths=0.5)
                a.plot(np.full(len(on), i) + np.linspace(-0.1, 0.1, len(on)), on, ".", color="C3")
            fl = rr[0]["floor_nominal"] * sc
            a.plot([i - 0.3, i + 0.3], [fl, fl], "--", color="0.3")
        a.set_xticks(range(len(gs)), [f"{g[1]}\n{g[2]} {g[3]:g} Hz" for g in gs], fontsize=12)
        a.set_ylabel(f"displacement at detection ({'deg' if d == 'rotation' else 'mm'})", fontsize=16)
        a.set_yscale("log")
    fig.suptitle(f"onset displacement at k = {K_SUMMARY:g}; dashed = speed / PRF", fontsize=14)
    return fig


# ===================================================================================
# live / raw pairs
# ===================================================================================
def path_agreement(la: dict, rb: dict) -> dict:
    """Align run b's logged test path to run a's in time and compare them.

    The two runs follow the same commanded path but start at different times, so b's path is
    shifted by the lag maximising the correlation of the motion magnitudes (sync.motion_magnitude)
    on a PAIR_GRID_S grid, then |p_a - p_b| and the relative rotation angle are taken.

    :param la: load_run output (run a)
    :type la: dict
    :param rb: load_run output (run b)
    :type rb: dict
    :returns: lag_s (t_b = t_a + lag), rms_mm, max_mm, max_angle_deg, n
    :rtype: dict
    """
    wa, wb = _arm_window(la["t"], la["arm_t"]), _arm_window(rb["t"], rb["arm_t"])
    ta, tb = la["arm_t"][wa], rb["arm_t"][wb]
    ma = sync.motion_magnitude(la["arm_p"][wa], la["arm_R"][wa])
    mb = sync.motion_magnitude(rb["arm_p"][wb], rb["arm_R"][wb])
    g = np.arange(ta[0], ta[-1], PAIR_GRID_S)
    xa = np.interp(g, ta, ma)
    best, lag = -np.inf, 0.0
    for L in np.arange(-PAIR_LAG_MAX_S, PAIR_LAG_MAX_S, PAIR_GRID_S) + (tb[0] - ta[0]):
        ok = (g + L >= tb[0]) & (g + L <= tb[-1])
        if ok.sum() < 0.8 * len(g):
            continue
        c = np.corrcoef(xa[ok], np.interp(g[ok] + L, tb, mb))[0, 1]
        if c > best:
            best, lag = c, float(L)
    ok = (g + lag >= tb[0]) & (g + lag <= tb[-1])
    pa, Ra = sync.interp_pose(g[ok], ta, la["arm_p"][wa], G.R_to_rotvec(la["arm_R"][wa]))
    pb, Rb = sync.interp_pose(g[ok] + lag, tb, rb["arm_p"][wb], G.R_to_rotvec(rb["arm_R"][wb]))
    d = np.linalg.norm(pa - pb, axis=1) * 1e3
    ang = np.rad2deg(G.rot_angle(np.swapaxes(Ra, -1, -2) @ Rb))
    return {"lag_s": lag, "corr": float(best), "rms_mm": float(np.sqrt(np.mean(d ** 2))), "max_mm": float(d.max()),
            "max_angle_deg": float(ang.max()), "n": int(ok.sum()), "t": g[ok], "diff_mm": d}


def score_agreement(live: dict, raw: dict, res_live: dict, lag_s: float) -> dict:
    """Board scores (live run) against host scores (raw run) at matched points of the path.

    Two host scores of the raw run's interrogation waveforms: against the raw run's own primary
    reference ("own") and against the LIVE run's reference waveform ("same_ref", only when both
    runs stored the same elements), which with the live threshold gives a like-for-like decision
    comparison. Pulses are matched by path time (t_raw = t_live + lag) to the nearest raw pulse
    within half a period; they are not simultaneous, so "held" (logged speed below STILL_*)
    pulses are reported separately from all matched pulses.

    :param live: load_run output, live run
    :type live: dict
    :param raw: load_run output, raw run
    :type raw: dict
    :param res_live: analyse_run output of the live run (thresholds)
    :type res_live: dict
    :param lag_s: path lag from path_agreement
    :type lag_s: float
    :returns: per comparison: n, n_held, pearson_log, median/IQR log10 ratio (live / raw), decision agreement
    :rtype: dict
    """
    period = 1.0 / raw["prf_hz"]
    j = np.searchsorted(raw["t"], live["t"] + lag_s)
    j = np.clip(j, 1, len(raw["t"]) - 1)
    j = np.where(np.abs(raw["t"][j - 1] - (live["t"] + lag_s)) < np.abs(raw["t"][j] - (live["t"] + lag_s)), j - 1, j)
    ok = np.abs(raw["t"][j] - (live["t"] + lag_s)) < period / 2
    rot = dof_of(live) == "rotation"
    _, arm_s, _, _ = disp_coord(live)
    v = np.abs(np.interp(live["t"], live["arm_t"], np.gradient(arm_s, live["arm_t"])))
    held = v < (STILL_RAD_S if rot else STILL_M_S)
    sl = live["refs"][live["rule"]]["score"]
    thr_live = res_live["operating_points"][f"k={K_SUMMARY:g}"]["threshold"]
    comps = {"own": (raw["refs"][raw["rule"]]["score"], float(raw["refs"][raw["rule"]]["ref"].threshold(K_SUMMARY)))}
    if np.array_equal(live["elements"], raw["elements"]):
        with runfile.RunFile(raw["path"]) as rf:
            test = rf.phase([n for n in rf.phase_names if rf.phase(n).role == "test"][0])
            same = scores_chunked(test.wfs_dataset(EVENT), live["refs"][live["rule"]]["ref"].wf)[:len(raw["t"])]
        comps["same_ref"] = (same, thr_live)
    out = {"lag_s": lag_s, "n_matched": int(ok.sum()), "n_held": int((ok & held).sum())}
    for name, (sr, thr_r) in comps.items():
        r = {}
        for part, m in (("all", ok), ("held", ok & held)):
            a, b = sl[m], sr[j[m]]
            good = (a > 0) & (b > 0)
            la, lb = np.log10(a[good]), np.log10(b[good])
            lr = la - lb
            r[part] = {"n": int(good.sum()),
                       "pearson_log": float(np.corrcoef(la, lb)[0, 1]) if good.sum() > 2 else float("nan"),
                       "log10_ratio_median": float(np.median(lr)) if len(lr) else float("nan"),
                       "log10_ratio_iqr": float(np.subtract(*np.percentile(lr, [75, 25]))) if len(lr) else float("nan"),
                       "decision_agreement": float(np.mean((a >= thr_live) == (b >= thr_r))) if len(a) else float("nan")}
        out[name] = r
    out["_plot"] = {"live": sl[ok], "raw_same": comps.get("same_ref", comps["own"])[0][j[ok]], "held": held[ok]}
    return out


def fig_pair(pair: dict):
    """Path difference after lag alignment; board vs host scores (equal rates) or score vs displacement.
    A pair whose commanded paths differ (displacement None) gets the path panel only, titled so."""
    pa, sa, dc = pair["path"], pair["scores"], pair["displacement"]
    if dc is None:   # non-strict pair: logged paths only
        fig, a1 = plt.subplots(figsize=(10, 6.5))
        a1.plot(pa["t"] - pa["t"][0], pa["diff_mm"], lw=0.8)
        a1.set_xlabel("path time (s)", fontsize=18)
        a1.set_ylabel("|p_live - p_raw| (mm)", fontsize=18)
        a1.set_title(f"{pair['live']} / {pair['raw']}: NOT the same commanded path (logged paths only)", fontsize=12)
        return fig
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.5))
    a1.plot(pa["t"] - pa["t"][0], pa["diff_mm"], lw=0.8)
    a1.set_xlabel("path time (s)", fontsize=18)
    a1.set_ylabel("|p_live - p_raw| (mm)", fontsize=18)
    a1.set_title(f"logged paths after {pa['lag_s']:.3f} s lag: rms {pa['rms_mm']:.3f} mm, max {pa['max_mm']:.3f} mm",
                 fontsize=13)
    if sa:
        pl = sa["_plot"]
        lab = "raw waveforms vs live reference" if "same_ref" in sa else "raw run, own reference"
        for m, c, nm in ((~pl["held"], "0.6", "moving"), (pl["held"], "C3", "held")):
            a2.loglog(pl["raw_same"][m], pl["live"][m], ".", color=c, ms=5, label=nm)
        lim = [np.nanmin([pl["live"].min(), pl["raw_same"].min()]), np.nanmax([pl["live"].max(), pl["raw_same"].max()])]
        a2.plot(lim, lim, "k--", lw=0.8)
        a2.set_xlabel(f"host score ({lab})", fontsize=14)
        a2.set_ylabel("board score (live run)", fontsize=16)
    else:
        e = dc["edges"] * dc["scale"]
        mid = np.sqrt(np.maximum(e[:-1], e[1] / 2) * e[1:])
        for nm, c in (("live", "C0"), ("raw", "C3")):
            a2.semilogx(mid, dc[nm]["median_log10_score"], "o-", color=c,
                        label=f"{nm} {dc[nm]['prf_hz']:g} Hz ({dc[nm]['reference_rule']})")
        a2.set_xlabel(f"logged displacement ({dc['unit']})", fontsize=16)
        a2.set_ylabel("median log10 score (own reference)", fontsize=14)
    _legend(a2)
    fig.suptitle(f"{pair['motion_id']}: live {pair['live_prf_hz']:g} Hz vs raw {pair['raw_prf_hz']:g} Hz "
                 "(pulses not simultaneous)", fontsize=14)
    return fig


def find_pairs(rds: list[dict]) -> list[tuple[dict, dict]]:
    """(live, raw) load_run outputs with the same motion id (file names, runfile.parse_paired_name),
    any rates; the caller confirms the paths with runfile.check_pair."""
    out = []
    for a in rds:
        if a["mode"] != C.MODE_LIVE or not a["pair"]:
            continue
        for b in rds:
            if b["mode"] == C.MODE_RAW and b["pair"].get("motion_id") == a["pair"]["motion_id"]:
                out.append((a, b))
    return out


def displacement_comparison(live: dict, raw: dict, res_live: dict, res_raw: dict, n_bins: int = 12) -> dict:
    """Median score per logged-displacement bin for both runs (each against its own reference), and
    the onset/return displacements at K_SUMMARY: the rate-independent comparison of a pair.

    :returns: bin edges (m or rad), per-run median log10 score and count per bin, onset/return stats
    :rtype: dict
    """
    rot = dof_of(live) == "rotation"
    lo = ONSET_RAD if rot else ONSET_M
    s_l, s_r = disp_coord(live)[0], disp_coord(raw)[0]
    hi = max(np.nanmax(s_l), np.nanmax(s_r))
    edges = np.r_[0.0, np.geomspace(lo, hi * 1.001, n_bins)]
    out = {"edges": edges, "unit": res_live["unit"], "scale": res_live["scale"]}
    for name, rd, res in (("live", live, res_live), ("raw", raw, res_raw)):
        sc = rd["refs"][rd["rule"]]["score"]
        b = np.digitize(disp_coord(rd)[0], edges) - 1
        med = [float(np.median(np.log10(sc[(b == i) & (sc > 0)]))) if np.any((b == i) & (sc > 0)) else float("nan")
               for i in range(len(edges) - 1)]
        ex = res["excursions"][f"k={K_SUMMARY:g}"]
        out[name] = {"prf_hz": rd["prf_hz"], "reference_rule": rd["rule"], "median_log10_score": np.array(med),
                     "n": np.bincount(b[(b >= 0) & (b < len(edges) - 1)], minlength=len(edges) - 1),
                     "onset": ex["onset"], "return": ex["return"]}
    return out


# ===================================================================================
# output
# ===================================================================================
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _check_free(d: str, overwrite: bool) -> None:
    if os.path.isdir(d) and os.listdir(d) and not overwrite:
        raise SystemExit(f"{d} already has files; pass --overwrite or --out elsewhere")


def print_run(res: dict) -> None:
    sc, u = res["scale"], res["unit"]
    md = res["medoid"]
    print(f"\n{res['name']}  [{res['regime']}, {res['mode']} {res['prf_hz']:g} Hz]  pulses {res['n_pulses']} "
          f"(home {res['n_home']}, displaced {res['n_displaced']}, excluded {res['n_excluded']}, "
          f"invalid {res['n_invalid']}); "
          f"reference rule {res['reference_rule']}{' (acquisition)' if res['mode'] == C.MODE_LIVE else ''}, "
          f"its logged pose {md['disp_mm']:.3f} mm, {md['angle_deg']:.3f} deg")
    print(f"  k rule: {res['threshold_rule']} (stored ref_motion {res.get('ref_motion')!r}); "
          "oracle_spec: threshold tuned on this test phase's own truth labels, an upper bound; "
          "refcal_spec: set on the reference phase only")
    for name, mt in res["metrics"].items():
        print(f"  {name:<17} k={mt['k']:6.2f}  acc {mt['accuracy']:.3f}  sens {mt['sensitivity']:.3f}  "
              f"spec {mt['specificity']:.3f}  called home while > {res['fire_x'] * sc:g} {u}: "
              f"{mt['miss_rate_gt_X']:.3f} of displaced, {mt['unsafe_fire_gt_X']:.3f} of home calls")
    ex = res["excursions"].get(f"k={K_SUMMARY:g}", {})
    if ex.get("n"):
        on, rt, lat = ex["onset"], ex["return"], ex["onset_latency_ms"]
        print(f"  excursions {ex['n']} (missed {ex['n_missed']}, pre-alarm {ex['n_pre_alarm']}, never home "
              f"{ex['n_never_home']}) at k={K_SUMMARY:g}: onset {on['median'] * sc:.3g} [{on['p25'] * sc:.3g}, "
              f"{on['p75'] * sc:.3g}] max {on['max'] * sc:.3g} {u}; return {rt['median'] * sc:.3g} max "
              f"{rt['max'] * sc:.3g} {u}; floor speed/PRF {res['floor_nominal'] * sc:.3g} {u}")
        tm = res["timing"]
        print(f"  latency after logged onset {lat['median']:.1f} ms [{lat['p25']:.1f}, {lat['p75']:.1f}]; random "
              f"+- {tm['uncertainty_ms_excl_latency']:.2f} ms (clock fits); SYSTEMATIC: assumed "
              f"{tm['systematic_latency_kind']} latency {tm['systematic_latency_assumed_ms']:.1f} ms, UNMEASURED until "
              "the hardware latency check (shifts every latency one-for-one)")
    to = res["time_offset"]
    if "offset_ms" in to:
        print(f"  data-derived time offset {to['offset_ms']:+.1f} +- {to['std_ms']:.1f} ms (corr {to['peak_corr']:.2f}) "
              f"-> implied {to['latency_kind']} latency {to['implied_latency_ms']:.1f} ms")
    for rule, alt in res.get("alt", {}).items():
        mt, md2 = alt["metrics"][f"k={K_SUMMARY:g}"], alt["medoid"]
        print(f"  [reference {rule}: pose {md2['disp_mm']:.3f} mm, {md2['angle_deg']:.3f} deg] k={K_SUMMARY:g} acc "
              f"{mt['accuracy']:.3f} sens {mt['sensitivity']:.3f} spec {mt['specificity']:.3f}; refcal_spec=0.99 sens "
              f"{alt['metrics'].get('refcal_spec=0.99', {}).get('sensitivity', np.nan):.3f}, oracle_spec=0.99 sens "
              f"{alt['metrics']['oracle_spec=0.99']['sensitivity']:.3f}")
    for name, cu in (res.get("staircase_curve") or {}).get("curves", {}).items():
        f = cu["fit"]
        p50, p95 = f.get("p50", {}), f.get("p95", {})
        if "bracket" in f:
            print(f"  staircase {name:<9} FA at home {cu['false_alarm_home']:.3f}; detection jumps 0 -> 1 between "
                  f"{f['bracket'][0] * sc:g} and {f['bracket'][1] * sc:g} {u} (not resolved by the steps)")
            continue
        print(f"  staircase {name:<9} FA at home {cu['false_alarm_home']:.3f}; 50 %: fit "
              f"{p50.get('x_fit', np.nan) * sc:.3g} / interp {p50.get('bound', '')}{p50.get('x_interp', np.nan) * sc:.3g} {u}; "
              f"95 %: fit {p95.get('x_fit', np.nan) * sc:.3g} / interp {p95.get('bound', '')}"
              f"{p95.get('x_interp', np.nan) * sc:.3g} {u}")
    for floor, st in ((k, v) for k, v in (res.get("noise_floors") or {}).items() if isinstance(v, dict)):
        fr = st["frac_called_displaced"].get(f"k={K_SUMMARY:g}", np.nan)
        print(f"  noise floor {floor:<9} n {st['n']:5d}  median {st['median']:.4g}  mean {st['mean']:.4g}  "
              f"std {st['std']:.4g}  p95 {st['p95']:.4g}  called displaced at k={K_SUMMARY:g}: {fr:.3f}"
              + (f"  (median 1st/2nd half {st['median_first_half']:.4g} / {st['median_second_half']:.4g})"
                 if floor == "drift" else ""))
    if res["synthetic_timing"]:
        st = res["synthetic_timing"]
        print(f"  synthetic check: pulse time error median {st['pulse_time_err_ms_median']:.2f} ms, "
              f"max {st['pulse_time_err_ms_maxabs']:.2f} ms; pose error max {st['pose_err_mm_max']:.3f} mm")


def main(argv: list[str] | None = None) -> dict:
    """:param argv: command line
    :type argv: list of str or None
    :returns: {"runs": [per-run results], "summary_dir": path}
    :rtype: dict
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="exp1 run files (.h5)")
    ap.add_argument("--out", default=None, help="output root (default <run dir>/data)")
    ap.add_argument("--overwrite", action="store_true", help="allow writing into non-empty output folders")
    ap.add_argument("--start-latency-ms", type=float, default=None, help="override the assumed array start latency")
    ap.add_argument("--result-latency-ms", type=float, default=None, help="override the assumed live result latency")
    ap.add_argument("--ref-rule", choices=REF_RULES_RAW, default=REF_RULE, help="raw runs: primary reference rule")
    args = ap.parse_args(argv)
    figstyle.apply_style()
    lat = None if args.start_latency_ms is None else args.start_latency_ms * 1e-3
    rlat = None if args.result_latency_ms is None else args.result_latency_ms * 1e-3
    roots = {p: args.out or os.path.join(os.path.dirname(os.path.abspath(p)), "data") for p in args.runs}
    summary_dir = os.path.join(roots[args.runs[0]], "exp1_summary")
    for p in args.runs:
        _check_free(os.path.join(roots[p], os.path.splitext(os.path.basename(p))[0]), args.overwrite)
    _check_free(summary_dir, args.overwrite)

    hd = home_definition()
    print(f"home: {hd['home']}; displaced: {hd['displaced']}; excluded: {hd['excluded']}")
    results, rds = [], []
    for p in args.runs:
        rd = load_run(p, args.ref_rule, lat, rlat)
        res = analyse_run(rd)
        d = os.path.join(roots[p], rd["name"])
        figs = os.path.join(d, "figures")
        figstyle.save(fig_score_time(rd, res), figs, "score_time")
        figstyle.save(fig_threshold_sweep(res), figs, "threshold_sweep")
        figstyle.save(fig_fire(res), figs, "fire_vs_X")
        figstyle.save(fig_tolerance(res), figs, "metrics_vs_home_tol")
        figstyle.save(fig_onset_return(res), figs, "onset_return")
        if res["staircase"]:
            figstyle.save(fig_psychometric(res), figs, "psychometric")
        if res["noise_floors"]:
            figstyle.save(fig_noise_floors(rd, res), figs, "noise_floors")
        with open(os.path.join(d, "exp1_results.json"), "w") as fh:
            json.dump(to_jsonable(res), fh, indent=1)
        print_run(res)
        results.append(res)
        rds.append(rd)

    pairs = []
    os.makedirs(summary_dir, exist_ok=True)
    nonstrict = []
    for live, raw in find_pairs(rds):
        res_live, res_raw = results[rds.index(live)], results[rds.index(raw)]
        hp = runfile.check_pair(live["path"], raw["path"])
        pa = path_agreement(live, raw)
        if not hp["same_paths"]:
            # names match but the commanded paths do not: logged-path comparison only, kept apart from strict pairs
            pair = {"motion_id": live["pair"]["motion_id"], "live": live["name"], "raw": raw["name"],
                    "label": "NOT the same commanded path", "phase_hashes": hp["phases"], "path": pa,
                    "live_prf_hz": live["prf_hz"], "raw_prf_hz": raw["prf_hz"], "scores": None, "displacement": None}
            figstyle.save(fig_pair(pair), summary_dir,
                          f"NOT_SAME_PATH_{pair['motion_id']}_live{live['prf_hz']:g}_raw{raw['prf_hz']:g}")
            print(f"\nNOT the same commanded path: {live['name']} / {raw['name']}; logged paths (lag {pa['lag_s']:.3f} s) "
                  f"rms {pa['rms_mm']:.4f} mm, max {pa['max_mm']:.4f} mm; no score comparison")
            nonstrict.append({**pair, "path": {k: v for k, v in pa.items() if k not in ("t", "diff_mm")}})
            continue
        same_rate = live["prf_hz"] == raw["prf_hz"]
        sa = score_agreement(live, raw, res_live, pa["lag_s"]) if same_rate else None
        dc = displacement_comparison(live, raw, res_live, res_raw)
        pair = {"motion_id": live["pair"]["motion_id"], "live_prf_hz": live["prf_hz"], "raw_prf_hz": raw["prf_hz"],
                "live": live["name"], "raw": raw["name"], "same_commanded_paths": True, "path": pa,
                "scores": sa, "displacement": dc}
        figstyle.save(fig_pair(pair), summary_dir,
                      f"pair_{pair['motion_id']}_live{live['prf_hz']:g}_raw{raw['prf_hz']:g}")
        print(f"\npair {pair['motion_id']} live {live['prf_hz']:g} Hz / raw {raw['prf_hz']:g} Hz: same commanded paths "
              f"{hp['same_paths']}; logged paths (lag {pa['lag_s']:.3f} s) rms {pa['rms_mm']:.4f} mm, max "
              f"{pa['max_mm']:.4f} mm, max angle {pa['max_angle_deg']:.4f} deg")
        sc, u = res_live["scale"], res_live["unit"]
        print(f"  onset at k={K_SUMMARY:g}: live median {dc['live']['onset']['median'] * sc:.3g} {u}, raw "
              f"{dc['raw']['onset']['median'] * sc:.3g} {u}; return: live {dc['live']['return']['median'] * sc:.3g}, "
              f"raw {dc['raw']['return']['median'] * sc:.3g} {u}")
        for name in ("same_ref", "own") if sa else ():
            if name in sa:
                h, al_ = sa[name]["held"], sa[name]["all"]
                print(f"  board vs host ({name}): held n={h['n']} r_log={h['pearson_log']:.4f} "
                      f"median log10(live/raw)={h['log10_ratio_median']:+.4f} (IQR {h['log10_ratio_iqr']:.4f}), decisions "
                      f"agree {h['decision_agreement']:.3f}; all matched n={al_['n']} r_log={al_['pearson_log']:.3f}, "
                      f"agree {al_['decision_agreement']:.3f}")
        if not same_rate:
            print("  (board vs host score check needs equal rates; not done)")
        pairs.append(dict(pair))
        pairs[-1]["scores"] = {k: v for k, v in sa.items() if k != "_plot"} if sa else None
        pairs[-1]["path"] = {k: v for k, v in pa.items() if k not in ("t", "diff_mm")}

    rows = summary_rows(results)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(summary_dir, "exp1_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(to_jsonable(rows))
    with open(os.path.join(summary_dir, "exp1_summary.json"), "w") as fh:
        json.dump(to_jsonable({"home_definition": hd, "K_SUMMARY": K_SUMMARY, "runs": rows, "pairs": pairs,
                                "nonstrict_pairs_NOT_same_commanded_path": nonstrict}), fh, indent=1)
    if any(not r["staircase"] for r in results):
        figstyle.save(fig_summary_bars(results), summary_dir, "summary_bars")
        figstyle.save(fig_summary_mdd(results), summary_dir, "summary_mdd")
    print(f"\nsummary -> {summary_dir}")
    return {"runs": results, "pairs": pairs, "nonstrict_pairs": nonstrict, "summary_dir": summary_dir}


if __name__ == "__main__":
    main(sys.argv[1:])
