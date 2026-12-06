"""S6: one treatment arm per invocation, closed loop on VPETS (DESIGN.md S6, D2, D3, D7).

Arms (DESIGN.md 1): ``none`` fires every frame at the home cube; ``gated`` fires only when the home
(rest) reference is the nearest one and under its threshold; ``comp`` fires at the cube of the
selected reference. Nothing under threshold: ``gated`` and ``comp`` withhold. Every arm runs the
interrogation pulse and logs the K distances and its decision (D2). Steering variant ``partition``
(a) or ``offset`` (b) (steering.py); parameter set ``cavitate`` or ``no_cavitate`` (D3).

One run file, two phases on the breathing path (breathing.py), both session.run phases of mode
config.MODE_MREF:

1. ``capture`` (role "reference"): CAPTURE_BREATHS breaths with interrogation pulses buffered on the
   boards, then one load pulse. The boards cannot take a waveform from the host
   (common/mref.py docstring), so the K references of the I3 file are SUBSTITUTED: for each slot
   k the captured pulse nearest (squared L2) to I3 ``wf[k]`` is loaded into slot k. Its distance
   to wf[k] is stored and must be within make_match's limit (SUB_MAX_SEP_FRAC of the separation
   from the nearest other reference, and under threshold[k]), else the run stops before
   any treatment pulse. The thresholds stay I3's. So the boards compare against a pulse of this
   session that resembles the S3 reference, not the S3 reference itself.
2. ``treat`` (role "test"): the frame loop of mref.build_treat_program. Per frame::

     boards: interrogation -> ops 3/8: f[0..K-1] per board ---------+   interrog slot (its minimum)
     host (onDataProcRes): K distances = sum over boards; decide; |  boards hold   round trip,
       stamp ONE flag (FIRE=0/1, or RUN=0 once at the end)        |  for the       budgeted as
       + partition k (a) or offset k - home in mm (b)  -> resume <-+  resume        FRAME_RTT_BUDGET_S
     boards: if FIRE and RUN: treatment pulse at location s_loop    treat slot = 1 / frame_prf_hz
               (of partition / + offset)                              - interrog slot - budget
             else: idle for the same slot (the frame period does not depend on the decision)

   So the frame totals 1 / frame_prf_hz when the round trip equals FRAME_RTT_BUDGET_S, and runs
   longer by whatever the round trip exceeds it (frame_budget). A VPETS decision is made on every
   frame. The treatment pulse is ``fireAt(ct=)`` for a charge-time set, ``fireAt(pressure=)`` for a
   pressure set (each board picks the ct per location; variant ``partition`` only, the boards
   refuse a pressure with a live offset). A pressure set on the real array needs --power-supply
   (the boards refuse a pressure fire at the build unless setPowerSupplyVoltage reached them,
   which TransducerSource.connect does with the supply), and before the build the host queries the
   charge times of every row of the uploaded table (mref.check_pressure_ct; min / median / max
   printed and stored as params["treat_ct"]) and applies the house limits to the largest. The
   synthetic array stands in mref.SYN_CT_CHECK_S.

Fixed dose (D7): the location of frame f is f mod N (the for-loop counter over the cube; I5 keeps
it across a partition switch: client program_execution_handler.h:1092, :1146 add the partition
offset to the counter). The location loop holds the interrogation, so its counter advances on
every frame, fired or withheld, and its endVal is N exactly (mref.TreatProgram.locs_per_partition
is checked against it for variant (a)). The host fires a frame only if its location has fewer than
PULSES_PER_LOC fires, and counts the fire when it stamps it. When every location is full the run
is done (treatment time = first frame to the last fire's frame); the next frame stamps RUN = 0,
which stops the ``if`` at once and the while loop at the end of that pass. If the arm's path ends
first the host stops the same way and the file says the dose is incomplete. With
STOP_ARM_AT_DOSE the arm stream is ended at the next dwell at home after the dose is done.

Dry run (fake arm, synthetic array, references built from the synthetic phantom)::

    ~/.venvs/vpets_in_vitro/bin/python treat.py --calibration /tmp/cal_dry.json --fake-refs 4 \\
        --arm comp --variant offset --params no_cavitate --channels 16
    ~/.venvs/vpets_in_vitro/bin/python treat.py --calibration /tmp/cal_dry.json --refs <I3.npz> --arm gated \\
        --variant partition --params cavitate --plan

Steering readback (STEER_READBACK / --steer-readback, off by default; common/mref.py docstring):
every fired frame's treatment pulse also records, on one element per board, the steering row and
location that board fired at; steer_readback_report matches them to the frames and says whether
the majority of the boards fired the host's slot at the frame's location, naming boards that
reported no location and boards that reported a different one. Records are placed by
time and the fire pattern only, so an arm that fires nearly every frame (none, gated, or comp
through a long dwell) leaves the boards ambiguous and the verdicts not judged ("STEER READBACK:"
line); hw_loop.py's cold run, which fires about half the frames, is the check for that. Off, the program and the
run file are those without it; on, params["steer_readback"] records it and summarize reports it.

Hardware needs --array and --robot-host with a real calibration; the HV supply only through
--power-supply --ps-voltage --ps-current and the typed ENABLE inside the run
(treatment_script CLAUDE.md 2.1: ask Joseph first, every run). A parameter set whose ``chosen`` is
False is refused on the real array, and so is a pressure set without --power-supply.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys

import numpy as np

import breathing as BR
import hw_oneshot
import references
import steering
from common import array_io, calibration, config as C, mref, runfile, session
from common import vpets as V
from common.geometry import R_to_rotvec

EXPERIMENT          = "treat"
ARMS                = ("none", "gated", "comp")
DECISION_RULES      = ("table", "argmin", "ratio", "nearest")                 # "nearest": always fire, at the reference nearest in
                                                                      #   distance over reference energy; no threshold is used
DECISION_RULE       = "ratio"                                         # the reference with the smallest distance / threshold, if under 1
                                                                      #   (thresholds proportional to reference energy: nearest in
                                                                      #   normalised distance); "argmin": the nearest in raw distance if
                                                                      #   under its own threshold (D11); "table": the nearest among those under

# ---- treatment parameters, set "cavitate" ------------------------------------------------------------
CAV_CHOSEN          = True                                            # block set by the operator on 2026-12-06: pressure 35 MPa,
                                                                      #   50 pulses per location, 100 Hz frames, every element
CAV_TREAT_P_MPA     = 35.0                                            # MPa, focal pressure (fireAt(pressure=): boards pick ct per location)
CAV_TREAT_ELEMENTS  = tuple(range(C.N_ELEMENTS))                      # every element
CAV_FRAME_PRF_HZ    = 100.0                                           # Hz, frame rate: interrogation + round trip + treatment or idle,
                                                                      #   a VPETS decision every frame (frame_budget)
CAV_PULSES_PER_LOC  = 50                                              # fires per cube location (fixed dose, D7)

# ---- treatment parameters, set "no_cavitate": the same sequence below cavitation (PLACEHOLDER) -----
NOCAV_CHOSEN        = False                                           # True once Joseph has set this block for hardware tests
NOCAV_TREAT_CT_S    = 0.2e-6                                          # s, treatment charge time (below cavitation threshold)
NOCAV_TREAT_ELEMENTS = CAV_TREAT_ELEMENTS
NOCAV_FRAME_PRF_HZ  = CAV_FRAME_PRF_HZ                                # Hz
NOCAV_PULSES_PER_LOC = CAV_PULSES_PER_LOC

# ---- reference capture and substitution ------------------------------------------------------------
CAPTURE_BREATHS     = 6                                               # breaths captured before the treatment: 2 left a mid-breath
                                                                      #   reference without a substitute inside make_match's limit (site2,
                                                                      #   2026-12-06); every 4-breath window of that site's S3 run passes
CAPTURE_PRF_HZ      = 100.0                                           # Hz, capture pulse rate, PLACEHOLDER
CAPTURE_VAR_SEED    = 11                                              # per-breath draws of the capture path
SUB_LIMITS          = ("separation", "threshold")                     # make_match: limit = min(threshold, (SUB_MAX_SEP_FRAC x separation)^2),
SUB_LIMIT           = "separation"                                    #   or the slot's threshold alone (--sub-limit)
SUB_MAX_SEP_FRAC    = 0.25                                            # substitute within this fraction of the L2 distance from wf[k] to the
                                                                      #   nearest other reference (make_match), PLACEHOLDER

# ---- treatment path and run end ---------------------------------------------------------------------
TREAT_VAR_SEED      = 12                                              # per-breath draws of the treatment path
DUTY_GUESS          = {"none": 1.0, "gated": 0.3, "comp": 0.8}        # fraction of frames expected to fire, sizes the path, PLACEHOLDER
TIME_MARGIN         = 1.5                                             # path length = expected treatment time x this
STOP_ARM_AT_DOSE    = True                                            # end the arm stream at the next dwell at home once the dose is done
DWELL_STOP_MARGIN_S = 0.3                                             # s, stop only this far inside a dwell (arm tracking lag ~0.12 s)
SETTLE_S            = 2.0                                             # s, arm still at home before each phase
MAX_FRAME_GAP_S     = 0.5                                             # s, longer between results (50 frames at 100 Hz): the backend may have
                                                                      #   replayed the last resume (client resume timeout >= 2 s, common/mref.py);
                                                                      #   the run ends, PLACEHOLDER
INTERROG_MARGIN_S   = 20e-6                                           # s, interrogation command = the event's minimum + this, PLACEHOLDER
FRAME_RTT_BUDGET_S  = 3.6e-3                                          # s, board-to-board round trip at the interrogation's hold, inside the
                                                                      #   frame: 3.6 ms measured hot (hw_partition_fire, 65 V, 2026-12-06: gap
                                                                      #   9.03-9.19 ms against 10 ms with a 4.5 ms budget); ~5 ms cold

# ---- steering readback (common/mref.py docstring) ----------------------------------------------
STEER_READBACK      = False                                           # record each board's applied steering per fired frame (--steer-readback)
STEER_TOL_M         = 50e-6                                           # m, readback location vs the commanded one: live offsets travel in
                                                                      #   10 um steps (SC client control_struct_modifiers.h:1227), float32 on the board
READBACK_SHOW       = 5                                               # disagreeing frames listed in the report
READBACK_MAX_RESID_FRAC = 0.2                                         # of the frame period: a board's post-fit clock residual (p95) above
                                                                      #   this is flagged (readback_match), PLACEHOLDER
READBACK_SCORE_ROWS = 2000                                            # rows per board scored per candidate offset (readback_match)
READBACK_MIN_MARGIN = 3                                               # rows, alignment score of a board's best clock offset over the
                                                                      #   runner-up below this: ambiguous (readback_match), PLACEHOLDER

DRY_ARM_NOISE_M     = 10e-6                                           # m, fake-arm pose noise
NO_REFS_K           = 2                                               # --no-refs: slots loaded from the capture (rest + one), unused by arm "none"
FAKE_REF_K_THR      = 3.0                                             # --fake-refs: threshold = mean + this x std
FAKE_REF_N          = 24                                              # --fake-refs: renders per reference for its threshold

PARAM_SETS = {                                                        # amplitude: exactly one of treat_ct_s, treat_pressure_mpa
    "cavitate": {"chosen": CAV_CHOSEN, "treat_pressure_mpa": CAV_TREAT_P_MPA, "treat_elements": CAV_TREAT_ELEMENTS,
                 "frame_prf_hz": CAV_FRAME_PRF_HZ, "pulses_per_loc": CAV_PULSES_PER_LOC},
    "no_cavitate": {"chosen": NOCAV_CHOSEN, "treat_ct_s": NOCAV_TREAT_CT_S, "treat_elements": NOCAV_TREAT_ELEMENTS,
                    "frame_prf_hz": NOCAV_FRAME_PRF_HZ, "pulses_per_loc": NOCAV_PULSES_PER_LOC},
}


class ReferenceMatchError(RuntimeError):
    """A captured substitute is too far from its I3 reference; nothing was loaded."""


# ---- I3 ---------------------------------------------------------------------------------------
def load_refs(path: str, event: array_io.EventSpec | None = None, site: str | None = None) -> dict:
    """Read and check an I3 references file (DESIGN.md 9).

    :param path: the .npz written by references.py
    :type path: str
    :param event: the interrogation this script fires (None: array_io.interrogation_event())
    :type event: array_io.EventSpec or None
    :param site: the site this run treats; the file's "site" must equal it (None: not checked)
    :type site: str or None
    :returns: {"wf" (K, n_ch, ns) int16, "threshold" (K,), "is_rest" (K,), "phase" (K,),
        "target_A_m" (K, 3), "element" (n_ch,), "K", "path", "sha256", ...}
    :rtype: dict
    :raises ValueError: a broken contract (layout, rest not at slot 0, K too large, other event,
        another site or none recorded)
    """
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if site is not None:
        have = str(d["site"]) if "site" in d else None
        if have != site:
            raise ValueError(f"{path}: references are for site {have!r}, this run is --site {site!r}")
    with open(path, "rb") as f:
        d["sha256"] = hashlib.sha256(f.read()).hexdigest()
    d["path"] = os.path.abspath(path)
    references.check_targets_link(path)                                                   # targets unchanged since I3
    return check_refs(d, event)


def check_refs(d: dict, event: array_io.EventSpec | None = None) -> dict:
    """The I3 checks of load_refs on an in-memory dict (also used for --fake-refs).

    :param d: I3 arrays
    :type d: dict
    :param event: the interrogation this script fires
    :type event: array_io.EventSpec or None
    :returns: d, with K an int
    :rtype: dict
    """
    event = event or array_io.interrogation_event()
    wf, thr = np.asarray(d["wf"]), np.asarray(d["threshold"], float)
    rest = np.asarray(d["is_rest"], bool)
    K = len(wf)
    if wf.ndim != 3 or wf.dtype != np.int16:
        raise ValueError(f"I3 wf must be (K, n_ch, n_samples) int16, got {wf.shape} {wf.dtype}")
    if not 1 <= K <= C.MREF_MAX_REFS:
        raise ValueError(f"K = {K}: the boards return at most {C.MREF_MAX_REFS} distances per pulse "
                         f"(f[] has {array_io.N_DPROC_F} floats); write the references with K <= {C.MREF_MAX_REFS}")
    if thr.shape != (K,) or not np.all(np.isfinite(thr) & (thr > 0)):
        raise ValueError("I3 threshold must be (K,) finite and > 0")
    if rest.shape != (K,) or rest.sum() != 1 or not rest[0]:
        raise ValueError("I3 is_rest must have exactly one True, at slot 0")
    if wf.shape[2] != event.n_samples:
        raise ValueError(f"I3 records have {wf.shape[2]} samples, this interrogation {event.n_samples}")
    ev_json = str(d.get("events_json", ""))
    if ev_json:
        ev = {e.name: e for e in array_io.events_from_json(ev_json)}
        if event.name in ev and ev[event.name] != event:
            raise ValueError("the I3 references were recorded with another interrogation pulse "
                             "(events_json differs from array_io.interrogation_event())")
    d["K"] = int(K)
    d["target_A_m"] = np.asarray(d["target_A_m"], float).reshape(K, 3)
    return d


def fake_references(model, channels: array_io.ChannelMap, K: int, event: array_io.EventSpec | None = None,
                    k_thr: float = FAKE_REF_K_THR, n: int = FAKE_REF_N, seed: int = 0,
                    rest_jitter_m: float = DRY_ARM_NOISE_M) -> dict:
    """A synthetic I3 for dry runs and tests: slot 0 rendered at home, slot j (1..K-1) at the
    nominal breath's excursion phase (j - 0.5) / (K - 1); threshold k = mean + k_thr std of the
    distances of ``n`` renders spread over the slot's phase bin (rest: home + the fake arm's pose
    noise, without which the rest threshold is pure render noise and no dwell pulse passes it).
    target_A_m = the phantom displacement at the slot's phase (the fiducial sits at the focus at rest).

    :param model: synthetic.SyntheticModel of the run's channels
    :type model: SyntheticModel
    :param channels: stored channels (the run's)
    :type channels: ChannelMap
    :param K: references incl. rest
    :type K: int
    :param event: interrogation (None: array_io.interrogation_event())
    :type event: EventSpec or None
    :param k_thr: threshold multiplier
    :type k_thr: float
    :param n: renders per threshold
    :type n: int
    :param seed: noise seed
    :type seed: int
    :param rest_jitter_m: per-axis std of the rest renders, m
    :type rest_jitter_m: float
    :returns: I3-shaped dict (check_refs applied)
    :rtype: dict
    """
    event = event or array_io.interrogation_event()
    rng = np.random.default_rng(seed)
    phase = np.array([np.nan] + [(j - 0.5) / (K - 1) for j in range(1, K)])            # (K,)
    edges = np.linspace(0.0, 1.0, K)                                                      # (K,) bin edges
    I = np.repeat(np.eye(3)[None], n, 0)
    wf, thr = [], []
    for k in range(K):
        p0 = BR.excursion_pose(phase[k:k + 1])                                            # (1, 3) m
        w0 = model.render(event, p0, np.eye(3)[None], rng=rng)[0]
        if k == 0:
            ps = rng.normal(0.0, rest_jitter_m, (n, 3))                                    # (n, 3) m
        else:
            ps = BR.excursion_pose(rng.uniform(edges[k - 1], edges[k], n))                # (n, 3) m
        d = V.sq_distance(model.render(event, ps, I, rng=rng), w0)
        wf.append(w0)
        thr.append(float(d.mean() + k_thr * d.std()))
    out = {"wf": np.asarray(wf, np.int16), "threshold": np.asarray(thr), "phase": phase,
           "is_rest": np.arange(K) == 0, "target_A_m": BR.excursion_pose(phase), "element": channels.element.copy(),
           "events_json": array_io.events_to_json([event]), "K": K, "k_thr": k_thr, "path": "(synthetic)",
           "sha256": ""}
    return check_refs(out, event)


# ---- the capture's chooser ------------------------------------------------------------------------
def make_match(refs: dict, sub_max_sep_frac: float = SUB_MAX_SEP_FRAC, limit_rule: str | None = None):
    """The capture's chooser (mref.CaptureProgram.match): slot k = the captured pulse nearest to I3
    wf[k]. Refuses (ReferenceMatchError, before any load) if two slots would get the same pulse,
    or if a substitute is not within limit[k] of its reference.

    limit[k] = min(threshold[k], sub_max_sep_frac^2 x sep[k]), sep[k] = squared distance from wf[k]
    to the nearest other I3 reference. Why: in L2 (not squared) units the triangle inequality gives
    |L2(x, sub) - L2(x, wf[k])| <= L2(sub, wf[k]) for every pulse x, so a substitute within a
    fraction f of the separation moves every board distance to slot k by at most f of the gap
    between references, and it is nearer its own reference than any other for f < 1/2. The
    threshold alone is too lenient: an excursion bin's threshold is about its bin's width, so a
    substitute at d < threshold can sit at the bin edge, next to the neighbouring reference. The
    rest threshold (the noise floor) is too strict for excursion slots: the capture's breaths are
    scaled 0.9-1.1, so it rarely revisits an excursion state that closely.

    :param refs: I3 dict
    :type refs: dict
    :param sub_max_sep_frac: allowed substitute distance, fraction of the L2 separation
    :type sub_max_sep_frac: float
    :returns: match(wfs (n, n_ch, ns), board_t, p_m (n, 3) or None, R (n, 3, 3) or None) -> info
    :rtype: callable
    """
    wf, thr = refs["wf"], np.asarray(refs["threshold"], float)
    K = len(wf)
    sep = np.full(K, np.inf)                                                              # (K,) counts^2
    for k in range(K):
        for j in range(K):
            if j != k:
                sep[k] = min(sep[k], float(V.sq_distance(wf[j][None], wf[k])[0]))
    limit = np.minimum(thr, sub_max_sep_frac ** 2 * sep)                                  # (K,) counts^2
    if (limit_rule or SUB_LIMIT) == "threshold":
        # the slot's own threshold alone: with home-floor thresholds (references.py k_thr_motion, < 1 x reference
        # energy) a substitute under it is a match by the run's own rule; the separation limit (~0.07 x energy)
        # refused 6-breath captures whose best pulses sat at 0.08-0.18 x energy (site5, 2026-12-06)
        limit = thr.copy()

    def match(wfs: np.ndarray, board_t: np.ndarray, p_m: np.ndarray | None, R: np.ndarray | None) -> dict:
        if wfs.shape[1:] != wf.shape[1:]:
            raise ReferenceMatchError(f"captured records {wfs.shape[1:]} vs I3 {wf.shape[1:]}: other channels?")
        D = np.stack([V.sq_distance(wfs, wf[k]) for k in range(K)])                       # (K, n) counts^2
        idx = D.argmin(axis=1)                                                            # (K,)
        d_sub = D[np.arange(K), idx]                                                      # (K,)
        info = {"indices": idx.astype(np.int64), "d_sub": d_sub, "threshold": thr, "sep": sep, "limit": limit,
                "ratio": d_sub / limit, "wf": np.asarray(wfs[idx], np.int16), "n_captured": int(len(wfs)),
                "n_unique": int(len(np.unique(idx))), "sub_max_sep_frac": float(sub_max_sep_frac)}
        if p_m is not None and R is not None:
            info["p_m"], info["rotvec"] = np.asarray(p_m)[idx], R_to_rotvec(np.asarray(R)[idx])
        if info["n_unique"] < K:
            u, c = np.unique(idx, return_counts=True)
            raise ReferenceMatchError(f"captured pulse(s) {u[c > 1].tolist()} nearest to more than one reference: "
                                      "two slots would hold the same pulse")
        bad = np.flatnonzero(info["ratio"] >= 1.0)
        if bad.size:
            raise ReferenceMatchError(
                f"no captured pulse within the limit of reference(s) {bad.tolist()} (d_sub / limit "
                f"{np.round(info['ratio'][bad], 2).tolist()}): the capture did not visit those states closely enough")
        return info
    return match


# ---- the host's decision ----------------------------------------------------------------------------
FRAME_KEYS = ("host_t", "decide_t", "pls_n", "frame", "pass_idx", "loc", "dist", "valid", "nearest", "selected",
              "want", "fire", "slot", "partition", "offset_mm", "flag", "flag_value", "count", "board_vals", "suspect",
              "fault", "stamp_idx_min", "stamp_idx_max", "stamp_count_min", "stamp_count_max", "stamp_present")


class Controller:
    """The host's per-frame decision, dose counter and log (mref.TreatProgram.controller).

    ``on_frame`` runs on the thread that owes the boards their resume: numpy on (n_boards, 10)
    values and list appends only, nothing that waits on the array (SC utils/plotting/feedback.py
    class docstring). Frame f's location is f mod n_locs: the for-loop counter, which holds only
    while every interrogation yields exactly one result. A lost result or a late resume shows as a
    gap (the boards wait >= 2 s for the backend's replay; common/mref.py docstring), a repeated
    result as board values bitwise equal to the previous row's (impossible for two real pulses).
    Either stops the run (RUN = 0), sets "fault" on the detecting row and marks it, the row before
    and the row after "suspect": a late resume leaves the previous row's counted fire unfired (or,
    on main, fired on the decision before it) and fires the detecting row's location unlogged; a
    lost result fires the detecting row's logged location unlogged (fault_margin). The row before
    may already be streamed: rows_since reports it in "retro_suspect".

    Frame log (``table()``, one row per frame; the run file's phases/treat/frames): host_t (arrival,
    perf_counter s), decide_t (after the decision), pls_n, frame, pass_idx, loc, dist (K,) counts^2
    (NaN = a board missing), valid, nearest (argmin, -1 invalid), selected (-1 none), want (the arm's
    wish before the dose cap), fire (stamped FIRE=1), slot (steering slot, -1 none), partition (-1 =
    not stamped), offset_mm (3,) (NaN = not stamped), flag / flag_value (the one user flag
    written), count (fires at loc after this frame), board_vals (n_boards, 10) float32, suspect
    (bool: next to a detected gap or duplicate), fault (bool: this row detected it), stamp_idx_min /
    _max and stamp_count_min / _max (the expected boards' stamp_loop_idx and stamp_count; -1 = none,
    i.e. unstamped), stamp_present (bool: every answering expected board set stamp_flags bit 0).
    With ``stamp``, loc is the boards' stamp_loop_idx.

    :param arm: "none", "gated" or "comp"
    :type arm: str
    :param lay: steering layout
    :type lay: steering.Layout
    :param threshold: per-slot thresholds, (K,) counts^2
    :type threshold: ndarray
    :param pulses_per_loc: fires per location
    :type pulses_per_loc: int
    :param expected_boards: boards that must answer every frame
    :type expected_boards: ndarray
    :param rule: DECISION_RULES entry
    :type rule: str
    :param max_gap_s: a longer gap between two results ends the run (mref module docstring:
        the backend may have replayed the previous resume and the frames after it be shifted), s
    :type max_gap_s: float
    :param initial_counts: fires per location already given (--resume-from), (N,); None = zeros
    :type initial_counts: ndarray or None
    :param stamp: the interrogation is board-stamped (mref.TreatProgram.stamp): check every frame's
        stamps (check_stamps) and log the board-reported location; else f mod n_locs and the gap stop
    :type stamp: bool
    """

    def __init__(self, arm: str, lay: steering.Layout, threshold: np.ndarray, pulses_per_loc: int,
                 expected_boards: np.ndarray, rule: str = DECISION_RULE, max_gap_s: float = MAX_FRAME_GAP_S,
                 initial_counts: np.ndarray | None = None, stamp: bool = False) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm {arm!r} not in {ARMS}")
        if rule not in DECISION_RULES:
            raise ValueError(f"rule {rule!r} not in {DECISION_RULES}")
        self.arm, self.lay, self.rule = arm, lay, rule
        self.thr = np.asarray(threshold, float)                                           # (K,)
        self.norm = np.ones_like(self.thr)                                                # (K,) reference energies, rule "nearest" (build_phases)
        self.K, self.n_locs, self.ppl = len(self.thr), int(lay.n_locs), int(pulses_per_loc)
        if self.K != lay.K:
            raise ValueError(f"{self.K} thresholds for a layout of {lay.K} references")
        self.expected = np.asarray(expected_boards, int)
        self.stamp = bool(stamp)
        self.n_stamp_mismatch = 0
        self.max_gap_s = float(max_gap_s)
        self.max_gap_seen_s = 0.0
        self.counts = np.zeros(self.n_locs, np.int64)                                     # (N,)
        if initial_counts is not None:
            ic = np.asarray(initial_counts, np.int64)
            if ic.shape != (self.n_locs,) or ic.min() < 0:
                raise ValueError(f"initial counts must be (N,) = ({self.n_locs},) and >= 0")
            self.counts[:] = ic
        self.seed_counts = self.counts.copy()
        self.n_suspect_left = 0
        self.faults: list = []
        self._fault_now = False
        self._retro: list[int] = []                                                       # rows marked after logging
        self.n_fired = 0
        self.done = False
        self.stop_reason = ""
        self.run_cleared = False
        self.t_first = self.t_done = np.nan
        self.f_done = -1
        self._rows: dict = {k: [] for k in FRAME_KEYS}

    @property
    def n_rows(self) -> int:
        """:returns: frames logged
        :rtype: int
        """
        return len(self._rows["frame"])

    def request_stop(self, reason: str) -> None:
        """End the run at the next frame (RUN = 0, no fire), e.g. the arm's path ended.

        :param reason: stored in the summary
        :type reason: str
        """
        if not self.stop_reason and not self.done:
            self.stop_reason = reason

    def decide(self, d: np.ndarray) -> tuple[bool, int, int, int]:
        """The arm's wish for one frame's distances (before the dose cap).

        :param d: distances, (K,) counts^2, NaN = invalid
        :type d: ndarray
        :returns: (want, slot, nearest, selected); slot = steering slot (-1: none)
        :rtype: tuple
        """
        valid = bool(np.all(np.isfinite(d)))
        if not valid:
            nearest = selected = -1
        else:
            nearest = int(np.argmin(d))
            under = d < self.thr
            if self.rule == "nearest" and self.arm == "comp":
                selected = int(np.argmin(d / self.norm))
            elif self.rule in ("ratio", "nearest"):
                best = int(np.argmin(d / self.thr))
                selected = best if under[best] else -1
            elif self.rule == "argmin" or self.arm == "gated":
                selected = nearest if under[nearest] else -1
            else:
                selected = int(np.argmin(np.where(under, d, np.inf))) if under.any() else -1
        if self.arm == "none":
            return True, 0, nearest, selected
        if self.arm == "gated":
            return selected == 0, 0 if selected == 0 else -1, nearest, selected
        return selected >= 0, selected, nearest, selected

    def check_stamps(self, f: int, idx: np.ndarray, cnt: np.ndarray,
                     flg: np.ndarray | None = None) -> tuple[int | None, str]:
        """Frame f's board stamps against the host's count. Every answering expected board must
        report stamp_count f + 1 (its stamped results since executeCommand) and stamp_loop_idx
        f mod n_locs (SC utils/domain/commands.py beginSyncCmd stamp_loop); a board that lags,
        repeats or skips a frame, or a lost or duplicated result, fails on the first such frame.

        :param f: host frame index
        :type f: int
        :param idx: per board stamp_loop_idx, (n_boards,), -1 = no header
        :type idx: ndarray
        :param cnt: per board stamp_count, (n_boards,), -1 = no header
        :type cnt: ndarray
        :param flg: per board stamp_flags, (n_boards,); bit config.STAMP_FLAG_PRESENT must be set
            (None: taken as set, for callers without the field)
        :type flg: ndarray or None
        :returns: (board-reported location or None if the boards disagree, "" or the fault reason)
        :rtype: tuple
        """
        e = self.expected[(self.expected < len(cnt))]
        e = e[np.asarray(cnt)[e] >= 0]
        if e.size == 0:
            return None, f"frame {f}: no expected board returned a stamp"
        ci, ii = np.asarray(cnt)[e], np.asarray(idx)[e]
        if flg is not None:
            bare = e[(np.asarray(flg)[e] & C.STAMP_FLAG_PRESENT) == 0]
            if bare.size:
                return None, f"frame {f}: unstamped header from board(s) {bare.tolist()[:6]}: frame/location sync broken"
        bad = e[(ci != f + 1) | (ii != f % self.n_locs)]
        loc = int(ii[0]) if np.all(ii == ii[0]) else None
        if not bad.size:
            return loc, ""
        vals = ", ".join(f"board {b}: idx {int(idx[b])} count {int(cnt[b])}" for b in bad[:6])
        return loc, (f"frame {f}: board stamps disagree with the host (want idx {f % self.n_locs} count {f + 1}; "
                     f"{vals}{' ...' if bad.size > 6 else ''}): frame/location sync broken")

    def on_frame(self, host_t: float, pls_n: int, board_vals: np.ndarray,
                 stamps: tuple[np.ndarray, np.ndarray] | None = None) -> mref.Stamp:
        """One interrogation's result -> the stamp for its resume (and one log row).

        :param host_t: arrival, perf_counter s
        :type host_t: float
        :param pls_n: host pulse counter
        :type pls_n: int
        :param board_vals: per-board f[], (n_boards, 10) float32
        :type board_vals: ndarray
        :param stamps: per board (stamp_loop_idx, stamp_count[, stamp_flags]), each (n_boards,), -1 = no header;
            None = not available (checked only when ``self.stamp``, and then None is a fault)
        :type stamps: tuple or None
        :returns: stamp
        :rtype: mref.Stamp
        """
        import time
        f = self.n_rows
        loc = f % self.n_locs
        bv = np.asarray(board_vals, np.float32)
        nb = len(bv)
        idx, cnt = (np.full(nb, -1, np.int64), np.full(nb, -1, np.int64)) if stamps is None else \
            (np.asarray(stamps[0], np.int64), np.asarray(stamps[1], np.int64))
        flg = np.asarray(stamps[2], np.int64) if stamps is not None and len(stamps) > 2 else None
        if self.stamp:
            board_loc, why = self.check_stamps(f, idx, cnt, flg)
            if board_loc is not None:
                loc = board_loc % self.n_locs                                             # the boards' location
            if why:
                self.n_stamp_mismatch += 1
                if not self.faults:                                                       # after the first, the run is stopping
                    self._fault(why)
        if f == 0:
            self.t_first = host_t
        else:
            gap = host_t - self._rows["host_t"][-1]
            self.max_gap_seen_s = max(self.max_gap_seen_s, gap)
            if gap > self.max_gap_s:
                self._fault(f"{gap:.3f} s between results at frame {f} > {self.max_gap_s:g} s: possible replayed "
                            "resume, frame/location sync not trusted")
            elif np.array_equal(bv, self._rows["board_vals"][-1], equal_nan=True):
                self._fault(f"frame {f} repeats frame {f - 1}'s board values: duplicated result, frame/location "
                            "sync not trusted")
        e = self.expected[self.expected < nb]
        got = e[cnt[e] >= 0] if e.size else e
        smm = (int(idx[got].min()), int(idx[got].max()), int(cnt[got].min()), int(cnt[got].max())) if got.size \
            else (-1, -1, -1, -1)
        present = bool(got.size) and (flg is None or bool(np.all(flg[got] & C.STAMP_FLAG_PRESENT)))
        suspect, fault = self.n_suspect_left > 0, self._fault_now
        self.n_suspect_left = max(0, self.n_suspect_left - 1)
        self._fault_now = False
        d = mref.mref_distances(bv, self.K, self.expected)                               # (K,)
        want, slot, nearest, selected = self.decide(d)
        steer: dict = {}
        if self.done or self.stop_reason:
            fire = False
            stamp = mref.Stamp(C.MREF_FIRE_FLAG, 0) if self.run_cleared else mref.STOP_STAMP
            self.run_cleared = True
        else:
            fire = bool(want and slot >= 0 and self.counts[loc] < self.ppl)
            if fire:
                steer = self.lay.steer_for(slot)
                self.counts[loc] += 1
                self.n_fired += 1
                if self.counts.min() >= self.ppl:
                    self.done, self.t_done, self.f_done = True, host_t, f
            stamp = mref.Stamp(C.MREF_FIRE_FLAG, int(fire), steer.get("partition"), steer.get("offset_mm"))
        r = self._rows
        for key, val in (("host_t", host_t), ("decide_t", time.perf_counter()), ("pls_n", pls_n), ("frame", f),
                         ("pass_idx", f // self.n_locs), ("loc", loc), ("dist", d), ("valid", bool(np.isfinite(d).all())),
                         ("nearest", nearest), ("selected", selected), ("want", bool(want)), ("fire", fire),
                         ("slot", slot if fire else -1),
                         ("partition", -1 if stamp.partition is None else stamp.partition),
                         ("offset_mm", (np.nan,) * 3 if stamp.offset_mm is None else stamp.offset_mm),
                         ("flag", stamp.flag), ("flag_value", stamp.value), ("count", int(self.counts[loc])),
                         ("board_vals", bv), ("suspect", suspect), ("fault", fault),
                         ("stamp_idx_min", smm[0]), ("stamp_idx_max", smm[1]), ("stamp_count_min", smm[2]),
                         ("stamp_count_max", smm[3]), ("stamp_present", present)):
            r[key].append(val)
        return stamp

    def _fault(self, reason: str) -> None:
        """Stop; mark the row before, this row and the next suspect, this row fault (class docstring)."""
        self.n_suspect_left = 2
        self._fault_now = True
        f = self.n_rows - 1
        if f >= 0 and not self._rows["suspect"][f]:
            self._rows["suspect"][f] = True
            self._retro.append(f)
        self.faults.append(reason)
        if not self.stop_reason:
            self.stop_reason = reason

    def rows_since(self, n: int) -> dict | None:
        """Rows not yet taken, plus "retro_suspect": rows before ``n`` marked suspect since they
        were logged (the sink sets their flag in place; runfile.RunWriter.frames_sink).

        :param n: rows already taken
        :type n: int
        :returns: rows n.. as arrays (+ "retro_suspect" (m,) int64), or None if there is nothing new
        :rtype: dict or None
        """
        m = self.n_rows
        retro = np.asarray(sorted(i for i in self._retro if i < n), np.int64)
        if m <= n and not retro.size:
            return None
        self._retro = [i for i in self._retro if i >= n]
        out = self._arrays(n, m) if m > n else {}
        if retro.size:
            out["retro_suspect"] = retro
        return out

    def table(self) -> dict:
        """:returns: every row as arrays (FRAME_KEYS)
        :rtype: dict
        """
        return self._arrays(0, self.n_rows)

    def _arrays(self, a: int, b: int) -> dict:
        r = self._rows
        K = self.K
        out = {}
        for key in FRAME_KEYS:
            v = r[key][a:b]
            if key == "dist":
                out[key] = np.asarray(v, float).reshape(-1, K)
            elif key == "offset_mm":
                out[key] = np.asarray(v, float).reshape(-1, 3)
            elif key == "board_vals":
                out[key] = np.asarray(v, np.float32).reshape((-1,) + (np.shape(v[0]) if v else (34, array_io.N_DPROC_F)))
            elif key in ("valid", "want", "fire", "suspect", "fault", "stamp_present"):
                out[key] = np.asarray(v, bool)
            elif key in ("host_t", "decide_t"):
                out[key] = np.asarray(v, float)
            else:
                out[key] = np.asarray(v, np.int64)
        return out

    def summary(self) -> dict:
        """:returns: dose and time summary, JSON-able
        :rtype: dict
        """
        return {"arm": self.arm, "frames": self.n_rows, "fires": int(self.n_fired), "dose_complete": bool(self.done),
                "treatment_time_s": float(self.t_done - self.t_first) if self.done else None,
                "first_frame_t": float(self.t_first), "done_t": float(self.t_done), "done_frame": int(self.f_done),
                "stop_reason": self.stop_reason or ("dose complete" if self.done else ""),
                "pulses_per_loc": self.ppl, "n_locs": self.n_locs, "max_gap_seen_s": float(self.max_gap_seen_s),
                "count_min": int(self.counts.min()), "count_max": int(self.counts.max()),
                "seed_fires": int(self.seed_counts.sum()), "faults": list(self.faults),
                "suspect_frames": int(sum(self._rows["suspect"])),
                "stamp_mismatch_frames": int(self.n_stamp_mismatch),
                "location_source": "board stamp" if self.stamp else "host frame index (f mod N) + gap stop"}


def make_poll(ctrl: Controller, trajectory, stop_arm_at_dose: bool = STOP_ARM_AT_DOSE):
    """The treatment phase's session poll hook (mref.TreatProgram.poll): the arm's path ending
    stops the run; with ``stop_arm_at_dose`` a finished dose ends the arm stream inside the next
    dwell at home (so the arm stops at home, not mid-breath). Path time is measured from the
    worker's first setpoint (arm_io.ArmWorker.t_first), not from the first poll.

    :param ctrl: the controller
    :type ctrl: Controller
    :param trajectory: the treatment path (meta "segments")
    :type trajectory: geometry.Trajectory
    :param stop_arm_at_dose: end the stream at a dwell once done
    :type stop_arm_at_dose: bool
    :returns: poll(worker)
    :rtype: callable
    """
    import time
    dwell = [(g["t0_s"] + DWELL_STOP_MARGIN_S, g["t1_s"] - DWELL_STOP_MARGIN_S)
             for g in trajectory.meta.get("segments", []) if g["kind"] == "dwell"]
    st: dict = {"stopped": False}

    def poll(worker) -> None:
        if not worker.alive():
            ctrl.request_stop("arm path ended")
            return
        t0 = getattr(worker, "t_first", np.nan)
        if stop_arm_at_dose and ctrl.done and not st["stopped"] and np.isfinite(t0):
            e = time.perf_counter() - t0
            if any(a <= e <= b for a, b in dwell):
                worker.request_stop()
                st["stopped"] = True
    return poll


# ---- planning ------------------------------------------------------------------------------------
def treat_amplitude(ps: dict) -> dict:
    """The treatment amplitude of a parameter set: exactly one of a charge time and a pressure.

    :param ps: PARAM_SETS entry
    :type ps: dict
    :returns: {"treat_ct_s": s or None, "treat_pressure_mpa": MPa or None}
    :rtype: dict
    :raises ValueError: both or neither given
    """
    ct, p = ps.get("treat_ct_s"), ps.get("treat_pressure_mpa")
    if (ct is None) == (p is None):
        raise ValueError("a parameter set gives exactly one of treat_ct_s and treat_pressure_mpa")
    return {"treat_ct_s": None if ct is None else float(ct), "treat_pressure_mpa": None if p is None else float(p)}


def frame_budget(ps: dict, event: array_io.EventSpec | None = None, rtt_budget_s: float = FRAME_RTT_BUDGET_S) -> dict:
    """The frame, 1 / frame_prf_hz in total: the interrogation command at its minimum (+
    INTERROG_MARGIN_S), so the treatment pulse follows the measurement as closely as the host
    turnaround allows; the round trip budget (the boards hold for the resume); the treatment (or
    idle) slot, the rest. A round trip over the budget lengthens the frame by the excess.

    :param ps: parameter set
    :type ps: dict
    :param event: interrogation (None: array_io.interrogation_event())
    :type event: EventSpec or None
    :param rtt_budget_s: round trip budgeted inside the frame, s
    :type rtt_budget_s: float
    :returns: frame_period_s, interrog_slot_s, rtt_budget_s, treat_slot_s, s
    :rtype: dict
    :raises ValueError: the frame period leaves no treatment slot after the interrogation and the budget
    """
    event = event or array_io.interrogation_event()
    T = 1.0 / ps["frame_prf_hz"]
    ti = event.min_duration_s + INTERROG_MARGIN_S
    slot = T - ti - rtt_budget_s
    if slot <= 0:
        raise ValueError(f"frame period {T * 1e3:.3f} ms <= interrogation {ti * 1e3:.3f} ms + round-trip budget "
                         f"{rtt_budget_s * 1e3:.3f} ms: no treatment slot")
    return {"frame_period_s": T, "interrog_slot_s": ti, "rtt_budget_s": float(rtt_budget_s), "treat_slot_s": slot}


def treat_breaths(arm: str, ps: dict, n_locs: int, period_s: float = BR.RESP_PERIOD_S, frac: float = 1.0) -> int:
    """Breaths of the treatment path: expected treatment time (N x PULSES_PER_LOC fires at the frame
    rate, 1 / frame_prf_hz for the whole frame (frame_budget), and DUTY_GUESS[arm]) x TIME_MARGIN.

    :param arm: arm
    :type arm: str
    :param ps: parameter set
    :type ps: dict
    :param n_locs: cube locations
    :type n_locs: int
    :param period_s: nominal breath, s
    :type period_s: float
    :param frac: fraction of the dose still to give (--resume-from)
    :type frac: float
    :returns: breaths
    :rtype: int
    """
    t = frac * n_locs * ps["pulses_per_loc"] / (ps["frame_prf_hz"] * DUTY_GUESS[arm])
    return max(1, math.ceil(t * TIME_MARGIN / period_s))


def build_phases(refs: dict, arm: str, variant: str, ps: dict, expected_boards: np.ndarray,
                 breaths: int | None = None, cube_m: np.ndarray | None = None, rule: str = DECISION_RULE,
                 initial_counts: np.ndarray | None = None, one_shot: bool | None = None,
                 boards_confirmed: bool = False, stamp: bool | None = None, readback_elements: tuple = (),
                 ps_voltage: float | None = None) -> tuple[list[session.PhaseSpec], dict, Controller]:
    """The capture and treatment phases for one arm, plus params for the run file.

    :param refs: I3 dict (load_refs / fake_references)
    :type refs: dict
    :param arm: "none", "gated" or "comp"
    :type arm: str
    :param variant: "partition" or "offset"
    :type variant: str
    :param ps: PARAM_SETS entry
    :type ps: dict
    :param expected_boards: boards that must answer (the run's channel map)
    :type expected_boards: ndarray
    :param breaths: treatment path breaths (None: treat_breaths)
    :type breaths: int or None
    :param cube_m: cube locations (None: steering.cube_locs())
    :type cube_m: ndarray or None
    :param rule: decision rule
    :type rule: str
    :param initial_counts: fires per location already given (resume_counts), (N,)
    :type initial_counts: ndarray or None
    :param one_shot: board-side one-shot FIRE (common/mref.py; None: mref.one_shot_supported())
    :type one_shot: bool or None
    :param boards_confirmed: a hw_oneshot.py record vouches that these boards clear FIRE
    :type boards_confirmed: bool
    :param stamp: board-stamped interrogation (None: mref.stamp_supported(); an old client then
        refuses at the build, sukesChip CLIENT_FEATURE_DPROC_STAMP)
    :type stamp: bool or None
    :param readback_elements: steering readback on these elements, one per board (readback_elements());
        () = off: no readback receive and no params entry
    :type readback_elements: tuple of int
    :param ps_voltage: supply voltage, V; a pressure set's charge-time check on the real array
        runs at it (ct_preflight; None: refused there)
    :type ps_voltage: float or None
    :returns: (phases, params, controller)
    :rtype: tuple
    :raises ValueError: a pressure set with variant "offset" (TreatProgram docstring), or a layout
        or frame the boards would refuse
    """
    ev = array_io.interrogation_event()
    amp = treat_amplitude(ps)
    if amp["treat_pressure_mpa"] is not None and variant == "offset":
        raise ValueError("a pressure parameter set needs variant 'partition': the boards refuse fireAt(pressure=) "
                         "with a live offset (common/mref.py TreatProgram)")
    home = refs["target_A_m"][0]                                                          # (3,) m, slot 0 = rest
    lay = steering.layout(variant, refs["target_A_m"], home, cube_m)
    if variant == "partition" and len(lay.locs_m) != lay.K * lay.n_locs:
        raise ValueError(f"partition table has {len(lay.locs_m)} rows, not K x N = {lay.K} x {lay.n_locs}")
    stamp = mref.stamp_supported() if stamp is None else bool(stamp)
    ctrl = Controller(arm, lay, refs["threshold"], ps["pulses_per_loc"], expected_boards, rule,
                      initial_counts=initial_counts, stamp=stamp)
    ctrl.norm = np.maximum(np.sum(np.asarray(refs["wf"], np.float64) ** 2, axis=(1, 2)), 1.0)   # (K,) counts^2
    if ctrl.counts.min() >= ctrl.ppl:
        raise ValueError("every location already has its dose (initial counts)")
    left = float((ctrl.ppl - ctrl.counts).clip(0).sum()) / (lay.n_locs * ctrl.ppl)
    n_breaths = breaths or treat_breaths(arm, ps, lay.n_locs, frac=left)
    cap_tr = BR.resp_trajectory(cycles=CAPTURE_BREATHS, seed=CAPTURE_VAR_SEED)
    tr = BR.resp_trajectory(cycles=n_breaths, seed=TREAT_VAR_SEED)
    fb = frame_budget(ps)
    prog = mref.TreatProgram(ev, lay.n_locs, fb["frame_period_s"], fb["treat_slot_s"], amp["treat_ct_s"],
                             tuple(ps["treat_elements"]), variant == "offset", ctrl,
                             upload=lambda t: steering.upload(t, lay) if t is not None else None,
                             poll=make_poll(ctrl, tr), meta={"arm": arm, "variant": variant},
                             locs_per_partition=lay.n_locs if variant == "partition" else None,
                             one_shot=mref.one_shot_supported() if one_shot is None else bool(one_shot),
                             stamp=stamp, rtt_budget_s=fb["rtt_budget_s"],
                             treat_pressure_mpa=amp["treat_pressure_mpa"])
    if readback_elements:
        prog.readback_elements, prog.steer_table_m = tuple(map(int, readback_elements)), np.asarray(lay.locs_m, float)
    phases = [session.PhaseSpec("capture", "reference", cap_tr, [ev], CAPTURE_PRF_HZ, mode=C.MODE_MREF,
                                settle_s=SETTLE_S, program=mref.CaptureProgram(refs["K"], make_match(refs))),
              session.PhaseSpec("treat", "test", tr, [ev], ps["frame_prf_hz"], reference_phase="capture",
                                mode=C.MODE_MREF, settle_s=SETTLE_S, program=prog)]
    params = {"arm": arm, "variant": variant, "decision_rule": rule, "params": {k: v for k, v in ps.items()
                                                                                 if k != "treat_elements"},
              "treat_elements": list(map(int, ps["treat_elements"])), "frame_budget": fb,
              "refs": {"path": str(refs.get("path", "")), "sha256": str(refs.get("sha256", "")), "K": refs["K"],
                       "threshold": np.asarray(refs["threshold"]).tolist(),
                       "target_A_m": np.asarray(refs["target_A_m"]).tolist(),
                       "phase": np.asarray(refs["phase"]).tolist()},
              "steering": steering.describe(lay), "capture_breaths": CAPTURE_BREATHS, "capture_prf_hz": CAPTURE_PRF_HZ,
              "capture_var_seed": CAPTURE_VAR_SEED, "treat_breaths": n_breaths, "treat_var_seed": TREAT_VAR_SEED,
              "sub_max_sep_frac": SUB_MAX_SEP_FRAC, "duty_guess": DUTY_GUESS, "time_margin": TIME_MARGIN,
              "stop_arm_at_dose": STOP_ARM_AT_DOSE, "expected_boards": np.asarray(expected_boards).tolist(),
              "flags": {"run": C.MREF_RUN_FLAG, "fire": C.MREF_FIRE_FLAG, "demo": True, "one_shot_fire": prog.one_shot,
                        "one_shot_boards_confirmed": bool(boards_confirmed),                # hw_oneshot.probe_status
                        "stamp": stamp, "location_source": ctrl.summary()["location_source"]},
              "resp": {k: tr.meta[k] for k in ("extent_m", "sign", "lag_rad", "period_s", "dwell_frac",
                                               "amp_scale_range", "period_scale_range")}}
    if readback_elements:
        params["steer_readback"] = readback_params(prog)
    if amp["treat_pressure_mpa"] is not None:
        prog.preflight = ct_preflight(prog, lay, ps_voltage, params)
    return phases, params, ctrl


def ct_preflight(prog: mref.TreatProgram, lay: steering.Layout, ps_voltage: float | None, params: dict):
    """The pressure set's charge-time check (TreatProgram.preflight: the source runs it after the
    steering upload, before the build). Real array: mref.check_pressure_ct over every row of the
    uploaded partition table (partition x location) at ``ps_voltage``, printed; synthetic (t None):
    mref.SYN_CT_CHECK_S stands in. Either way ct_max_s is set on the program, the result stored in
    params["treat_ct"] (session.run re-writes the params after the prepares), and the house limits
    applied to the largest (the --allow-high-ct state of array_io).

    :param prog: the treatment program (pressure set)
    :type prog: mref.TreatProgram
    :param lay: its steering layout
    :type lay: steering.Layout
    :param ps_voltage: supply voltage, V (None: refused on the real array)
    :type ps_voltage: float or None
    :param params: the run's treat params, given "treat_ct"
    :type params: dict
    :returns: preflight(t)
    :rtype: callable
    """
    def preflight(t) -> None:
        if t is None:
            info = {"ct_max_s": mref.SYN_CT_CHECK_S, "pressure_mpa": prog.treat_pressure_mpa,
                    "source": "mref.SYN_CT_CHECK_S (synthetic: no pressure model)"}
        else:
            if ps_voltage is None:
                raise ValueError("a pressure set's charge-time check needs the supply voltage (--power-supply "
                                 "--ps-voltage)")
            info = mref.check_pressure_ct(t, lay.locs_m, lay.n_locs, prog.treat_pressure_mpa, ps_voltage,
                                          prog.treat_elements, group="partition")
            mref.print_ct(info)
        prog.ct_max_s = float(info["ct_max_s"])
        params["treat_ct"] = info
        prog.validate(C.N_ELEMENTS if t is None else int(t.nEls), array_io._HIGH_CT_ALLOWED, require_ct=True)
    return preflight


# ---- steering readback ------------------------------------------------------------------------------
def readback_file_info(rf: runfile.RunFile, phase: str) -> dict | None:
    """:param rf: open run file
    :type rf: runfile.RunFile
    :param phase: treatment phase
    :type phase: str
    :returns: the phase's steer_readback attr "info" (mref.readback_info), None if absent
    :rtype: dict or None
    """
    if phase not in rf.phase_names or "steer_readback" not in rf.phase(phase).g:
        return None
    a = rf.phase(phase).g["steer_readback"].attrs
    return json.loads(a["info"]) if "info" in a else None


def readback_elements(channels: array_io.ChannelMap) -> tuple:
    """:param channels: stored channels
    :type channels: ChannelMap
    :returns: one readback element per board: its first stored channel, in board order
    :rtype: tuple of int
    """
    return tuple(int(channels.element[np.flatnonzero(channels.board == b)[0]]) for b in np.unique(channels.board))


def readback_params(prog: mref.TreatProgram) -> dict:
    """:param prog: treatment program with readback_elements set
    :type prog: mref.TreatProgram
    :returns: the run file's params["steer_readback"]: elements, receive length and start, the
        uploaded table (m) the report maps rows back through, tolerance
    :rtype: dict
    """
    return {"elements": list(prog.readback_elements), "reclen": mref.READBACK_RECLEN, "at_s": mref.READBACK_AT_S,
            "wait_s": mref.READBACK_WAIT_S, "table_m": np.asarray(prog.steer_table_m, float).tolist(),
            "tol_m": STEER_TOL_M}


def readback_slots(rb: dict, params: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each readback row's location index and reference slot, from what the board fired at.
    Partition: row = partition x N + location (SC client program_execution_handler.h:1144), slot =
    the partition; the fired location must be that table row. Offset: row = location, slot = the
    offsets_mm entry nearest the fired location minus the row. Residual over params tol_m: slot -1.

    :param rb: readback rows (array_io.readback_rows)
    :type rb: dict
    :param params: the run's treat params (steering, steer_readback)
    :type params: dict
    :returns: loc (n,) (-1: not a table row), slot (n,) (-1: unresolved), residual (n,) m
    :rtype: tuple
    """
    table = np.asarray(params["steer_readback"]["table_m"], float).reshape(-1, 3)      # (rows, 3) m
    tol = float(params["steer_readback"]["tol_m"])
    N = int(params["steering"]["n_locs"])
    idx = np.asarray(rb["steering_idx"], np.int64)
    m = np.asarray(rb["steering_m"], float).reshape(-1, 3)
    ok = (idx >= 0) & (idx < len(table))
    loc, slot, res = np.full(len(idx), -1), np.full(len(idx), -1), np.full(len(idx), np.inf)
    d = m[ok] - table[idx[ok]]                                                            # (n_ok, 3) m
    if params["variant"] == "partition":
        loc[ok], slot[ok], res[ok] = idx[ok] % N, idx[ok] // N, np.linalg.norm(d, axis=1)
    else:
        off = np.asarray(params["steering"]["offsets_mm"], float) * 1e-3                 # (K, 3) m
        e = np.linalg.norm(d[:, None] - off[None], axis=2)                                # (n_ok, K) m
        loc[ok], slot[ok], res[ok] = idx[ok], e.argmin(axis=1), e.min(axis=1)
    slot[res > tol] = -1
    return loc, slot, res


def readback_match(fr: dict, rb: dict) -> tuple[np.ndarray, dict]:
    """Each readback row's frame, by time on its own board's clock. The bulk preamble has no
    board-side frame counter (SC client structure_defs.h:575-629: timestamp, steering row and
    location, gain), so the only anchor is time plus the fired/withheld pattern. Board time is the
    board's CLOCK_MONOTONIC (SC client rcv_funcs.h:133), host time perf_counter, so the map is
    board_t = a + (1 + r) decide_t, with r the clocks' rate difference (ppm: a 100 ppm drift is
    a full 10 ms frame after 100 s).

    Alignment, per board, in two steps. (1) The offset a, known only modulo the frame spacing, is
    chosen among the candidates (one of the board's first rows) - (one of the first fired frames)
    by score = rows of the first READBACK_SCORE_ROWS landing, nearest in time, on distinct fired
    frames minus rows landing on withheld frames; ties go to the candidate that puts the first row
    on the first fired frame. margin = best score minus the best score of an offset at least half
    a frame away. (2) a and r are fitted by least squares over the rows on fired frames, the
    fitted span doubling from READBACK_SCORE_ROWS rows until it covers the board's rows, re-matching
    under the current fit each time, then twice more over all rows. Location and slot take no
    part, so a board at the wrong location or slot shows as a mismatch instead of shifting the
    alignment. A row is its nearest frame if within half the median frame period, else -1.

    Flags. "ambiguous": margin < READBACK_MIN_MARGIN. A run where nearly every frame fires (gated
    or none arms, long dwells of the comp arm) has no pattern to align by: every one-frame shift
    scores the same, and a board that missed its first fire would be read one frame off. Such a
    board's verdicts are not judged (steer_readback_report); to check the boards' steering, run the
    cold hw_loop, which fires about half the frames. "drift": the post-fit residual (95th
    percentile of |board_t - fit|) exceeds READBACK_MAX_RESID_FRAC of the frame period (clock not
    linear over the run, or host jitter that large), so rows may sit on a neighbouring frame.

    :param fr: frames (Controller.table)
    :type fr: dict
    :param rb: readback rows
    :type rb: dict
    :returns: frame per row (n,) (-1 = unmatched); per board {"offset_s", "rate_ppm", "resid_p95_s",
        "score", "margin" (None: one candidate shift only), "ambiguous", "drift"}
    :rtype: tuple
    """
    ht = np.asarray(fr["decide_t"], float)                                                # (n_fr,) host s
    fire = np.asarray(fr["fire"], bool)
    fired = np.flatnonzero(fire)
    out = np.full(len(rb["board"]), -1, np.int64)
    align: dict = {}
    if len(ht) < 2 or not fired.size:
        return out, align
    period = float(np.median(np.diff(ht)))
    half = 0.5 * period

    def nearest(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        j = np.clip(np.searchsorted(ht, t), 1, len(ht) - 1)
        j = np.where(np.abs(ht[j - 1] - t) <= np.abs(ht[j] - t), j - 1, j)
        return j, np.abs(ht[j] - t) <= half

    def fit(bt: np.ndarray, a: float, g: float) -> tuple[float, float]:
        """Least-squares board_t = a + g * host_t over rows matched to fired frames under (a, g)."""
        j, near = nearest((bt - a) / g)
        on = near & fire[j]
        if on.sum() < 2:
            return a, g
        g1, a1 = np.polyfit(ht[j[on]] - ht[0], bt[on], 1)
        return float(a1 - g1 * ht[0]), float(g1)

    for b in np.unique(rb["board"]):
        r = np.flatnonzero(rb["board"] == b)
        bt = np.asarray(rb["board_t"], float)[r]
        bs = bt[:READBACK_SCORE_ROWS]                                                     # scoring subset
        tried = []                                                                        # (score, first_ok, offset)
        for c in (bt[:5, None] - ht[fired[:50]][None]).ravel():
            j, near = nearest(bs - c)
            on = near & fire[j]
            off = float(np.median(bs[on] - ht[j[on]])) if on.any() else float(c)
            j, near = nearest(bs - off)
            on = near & fire[j]
            score = len(np.unique(j[on])) - int((near & ~fire[j]).sum())
            tried.append((score, bool(near[0] and j[0] == fired[0]), off))
        best = max(tried, key=lambda x: (x[0], x[1]))
        others = [x[0] for x in tried if abs(x[2] - best[2]) > half]
        margin = best[0] - max(others) if others else None
        a, g = best[2], 1.0
        n_fit = READBACK_SCORE_ROWS
        while True:
            a, g = fit(bt[:n_fit], a, g)
            if n_fit >= len(bt):
                break
            n_fit *= 2
        a, g = fit(bt, *fit(bt, a, g))
        j, near = nearest((bt - a) / g)
        on = near & fire[j]
        resid = float(np.percentile(np.abs(bt[on] - (a + g * ht[j[on]])), 95)) if on.any() else None
        out[r] = np.where(near, j, -1)
        align[int(b)] = {"offset_s": a, "rate_ppm": (g - 1.0) * 1e6, "resid_p95_s": resid,
                         "score": int(best[0]), "margin": margin,
                         "ambiguous": margin is not None and margin < READBACK_MIN_MARGIN,
                         "drift": resid is not None and resid > READBACK_MAX_RESID_FRAC * period}
    return out, align


def steer_readback_report(fr: dict, rb: dict, params: dict, info: dict | None = None) -> dict:
    """What the boards fired at, per fired frame, against the host's log, by majority: a frame's
    board slot (location) is the one more than half of the judged expected boards report;
    majority_slot_eq_selected / majority_loc_eq_loc compare it with the stamped slot / the frame's
    location (the stamp's when stamped, else f mod N). Majority, not unanimity, because boards with
    dead receivers return no steering location on any pulse (liver array boards 7 and 17,
    2026-12-05). A frame without a majority (most boards silent or split) fails both and is counted
    in no_majority_frames. Dissent is kept, per board, over fired frames with a majority:
    "no_location" (row not a table row) and "wrong_location" (another table row, or a slot that
    differs or is unresolved); a board in the second is a real fault, and "verdict" names both
    lists. complete: a record from every expected board. Records on withheld frames mean a board
    fired when the host withheld. Frames are found by readback_match (time and fire pattern,
    offset and clock rate per board); its per-board alignment is reported. Only rows of boards
    whose alignment is not ambiguous count, and the majority is of the expected boards less the
    ambiguous ones (fractions None if no frame qualifies; n_ambiguous beside them). With ``info``
    "partial" (page timeout or abort) missing records are not the boards' doing.

    :param fr: frames (Controller.table)
    :type fr: dict
    :param rb: readback rows (run file phases/<phase>/steer_readback)
    :type rb: dict
    :param params: the run's treat params
    :type params: dict
    :param info: the run file's steer_readback attr "info" (mref.readback_info); None = not recorded
    :type info: dict or None
    :returns: JSON-able report
    :rtype: dict
    """
    n_fr = len(fr["frame"])
    fire = np.asarray(fr["fire"], bool)
    exp = np.asarray(params["expected_boards"], int)
    loc_r, slot_r, res = readback_slots(rb, params)
    f_r, align = readback_match(fr, rb)
    b_r = np.asarray(rb["board"], np.int64)
    amb = sorted(b for b, a in align.items() if a["ambiguous"])
    n_vote = int(len(np.setdiff1d(exp, amb)))                                            # boards the majority is of
    need = n_vote // 2 + 1
    m = f_r >= 0
    judged = m & ~np.isin(b_r, amb)                                                       # rows the verdicts count
    maj_slot = np.full(n_fr, -1)                                                          # (n_fr,) -1: no majority
    maj_loc = np.full(n_fr, -1)                                                           # (n_fr,)
    complete = np.zeros(n_fr, bool)
    has_wrong = np.zeros(n_fr, bool)
    dup = 0
    no_loc: dict = {}
    wrong: dict = {}
    slots_of: dict = {}
    locs_of: dict = {}
    n_judged = np.bincount(f_r[judged], minlength=n_fr)                                   # (n_fr,)

    def majority(v: np.ndarray) -> int:
        vals, cnt = np.unique(v[v >= 0], return_counts=True)
        return int(vals[cnt.argmax()]) if cnt.size and cnt.max() >= need else -1

    for f in np.unique(f_r[m]):
        rr = np.flatnonzero(f_r == f)
        bb = b_r[rr]
        dup += len(bb) - len(np.unique(bb))
        complete[f] = np.isin(exp, bb).all()
        rr = rr[judged[rr]]
        if not rr.size:
            continue
        slots_of[int(f)] = {int(b): int(x) for b, x in zip(b_r[rr], slot_r[rr])}         # one vote per board
        locs_of[int(f)] = {int(b): int(x) for b, x in zip(b_r[rr], loc_r[rr])}
        maj_slot[f] = majority(np.fromiter(slots_of[int(f)].values(), int))
        maj_loc[f] = majority(np.fromiter(locs_of[int(f)].values(), int))
        if not fire[f] or maj_slot[f] < 0 or maj_loc[f] < 0:
            continue
        for b, lo in locs_of[int(f)].items():
            if lo < 0:
                no_loc[b] = no_loc.get(b, 0) + 1
            elif lo != maj_loc[f] or slots_of[int(f)][b] != maj_slot[f]:
                wrong[b] = wrong.get(b, 0) + 1
                has_wrong[f] = True
    has = fire & (n_judged > 0)
    eq_sel = (maj_slot >= 0) & (maj_slot == np.asarray(fr["slot"]))                       # (n_fr,)
    eq_loc = (maj_loc >= 0) & (maj_loc == np.asarray(fr["loc"]))                          # (n_fr,)
    no_maj = has & ((maj_slot < 0) | (maj_loc < 0))
    ok = has & eq_sel & eq_loc
    bad = np.flatnonzero(has & (~ok | has_wrong))
    frac = (lambda x: float(x[has].mean()) if has.any() else None)
    info = info or {}
    n_b = len(align)
    if n_b and len(amb) == n_b:
        verdict = (f"NOT JUDGED: every board's alignment is ambiguous ({n_b} boards; nearly every frame fired, so "
                   "the fire pattern cannot place the records). Run the cold hw_loop (about half the frames fire).")
    elif amb:
        verdict = f"judged on {n_b - len(amb)} of {n_b} boards; NOT judged on ambiguous boards {amb}"
    else:
        verdict = f"judged on all {n_b} boards" if n_b else "no readback records"
    if has.any():
        verdict += (f"; majority correct on {int(ok.sum())}/{int(has.sum())} fired frames "
                    f"({int(no_maj.sum())} with no majority of {n_vote} boards); "
                    f"no location from boards {sorted(no_loc)}; wrong location from boards {sorted(wrong)}")
    drift = sorted(b for b, a in align.items() if a["drift"])
    if drift:
        verdict += f"; clock residual over {READBACK_MAX_RESID_FRAC:g} frame on boards {drift}"
    return {"verdict": verdict, "n_ambiguous": len(amb), "records": int(len(b_r)), "records_expected": info.get("expected"),
            "page_timeout": info.get("page_timeout"), "aborted": info.get("aborted"),
            "partial": info.get("partial"), "fired_frames": int(fire.sum()),
            "fired_with_records": int(has.sum()),
            "complete_fraction": float(complete[fire].mean()) if fire.any() else None,
            "majority_of_boards": n_vote, "majority_correct_frames": int(ok.sum()),
            "majority_slot_eq_selected": frac(eq_sel), "majority_loc_eq_loc": frac(eq_loc),
            "no_majority_frames": int(no_maj.sum()),
            "no_location_boards": sorted(no_loc), "wrong_location_boards": sorted(wrong),
            "board_dissent": {b: {"no_location": no_loc.get(b, 0), "wrong_location": wrong.get(b, 0)}
                              for b in sorted(set(no_loc) | set(wrong))},
            "drift_boards": drift,
            "records_on_withheld": int((m & ~fire[np.clip(f_r, 0, None)]).sum()) if n_fr else 0,
            "records_unmatched": int((~m).sum()), "records_duplicate": int(dup),
            "records_not_table_row": int((loc_r < 0).sum()),
            "residual_max_m": float(res[np.isfinite(res)].max()) if np.isfinite(res).any() else None,
            "ambiguous_boards": amb, "alignment": align,
            "first_disagreeing": [{"frame": int(f), "host_slot": int(fr["slot"][f]), "loc": int(fr["loc"][f]),
                                   "majority_slot": int(maj_slot[f]), "majority_loc": int(maj_loc[f]),
                                   "board_slots": slots_of.get(int(f), {}), "board_locs": locs_of.get(int(f), {})}
                                  for f in bad[:READBACK_SHOW]]}


RESUME_MATCH_KEYS = ("site", "arm", "variant", "param_set")                  # must equal the previous run's


def fault_margin(fr: dict, n_locs: int, one_shot: bool) -> np.ndarray:
    """Fires a faulted run may have given that its log does not count (Controller docstring), as an
    upper bound per location: +1 at every fault row's location (late resume: the delayed stamp
    fires there; lost result: the replay fires there), and without the one-shot also +1 at the
    previous row's location when that row logged no fire (late resume on main: the replay fires
    the decision before it there). With board stamps a lost result's frame is not logged at all
    (the next row carries the boards' location), so every location the log skips between the
    previous row and the fault row also gets +1. Over-counts a duplicate, which fires nothing extra.

    :param fr: frame log (Controller.table() or the run file's frames); no "fault" = none
    :type fr: dict
    :param n_locs: locations
    :type n_locs: int
    :param one_shot: the BOARDS were confirmed to clear FIRE (params flags.one_shot_boards_confirmed);
        the host-side flags.one_shot_fire is not enough: an older client ignores the clear (hw_loop.py)
    :type one_shot: bool
    :returns: extra fires per location, (n_locs,) int64
    :rtype: ndarray
    """
    loc = np.asarray(fr.get("loc", np.zeros(0, np.int64)), np.int64)
    fault = np.asarray(fr.get("fault", np.zeros(len(loc), bool)), bool)
    fire = np.asarray(fr.get("fire", np.zeros(len(loc), bool)), bool)
    rows = np.flatnonzero(fault)
    extra = np.bincount(loc[rows], minlength=n_locs).astype(np.int64)
    for i in rows[rows > 0]:
        k = (loc[i - 1] + 1) % n_locs
        while k != loc[i] and k != loc[i - 1]:                                            # locations the log skipped
            extra[k] += 1
            k = (k + 1) % n_locs
    if not one_shot:
        prev = rows[rows > 0] - 1
        prev = prev[~fire[prev]]
        extra += np.bincount(loc[prev], minlength=n_locs)
    return extra


def stop_at_counts(n_fires: int, n_locs: int, pulses_per_loc: int) -> np.ndarray:
    """Seed counts that end an every-frame-fires run (arm "none") after exactly ``n_fires``: the
    location of frame f is f mod N, so the run gives n_fires // N full passes and then the first
    n_fires % N locations once more; seeding pulses_per_loc minus that makes those the last fires.

    :param n_fires: fires to deliver
    :type n_fires: int
    :param n_locs: locations per partition, N
    :type n_locs: int
    :param pulses_per_loc: the parameter set's dose per location
    :type pulses_per_loc: int
    :returns: seed counts, (N,)
    :rtype: ndarray
    :raises ValueError: n_fires < 1 or more than the parameter set's dose
    """
    full, rem = divmod(int(n_fires), int(n_locs))
    give = full + (np.arange(n_locs) < rem).astype(np.int64)                              # (N,) fires per location
    if n_fires < 1 or give.max() > pulses_per_loc:
        raise ValueError(f"--stop-at-fires {n_fires}: needs 1 .. {n_locs * pulses_per_loc} (the parameter set's dose)")
    return (pulses_per_loc - give).astype(np.int64)


def match_dose_counts(path: str, n_locs: int, pulses_per_loc: int) -> tuple[np.ndarray, dict]:
    """Seed counts that make this run deliver, location by location, the fires another run delivered
    (``--match-dose-of``): seed = pulses_per_loc - that run's fires at the location. Two arms then
    get the same dose map and the same total, so their treatment times compare like for like. Reads
    the other file only (h5py mode "r").

    :param path: the treat run file whose delivered dose is matched
    :type path: str
    :param n_locs: this run's locations per partition, N
    :type n_locs: int
    :param pulses_per_loc: this run's dose per location
    :type pulses_per_loc: int
    :returns: (seed counts (N,), record for params["dose_match"])
    :rtype: tuple
    :raises ValueError: no treat phase, another number of locations, or a location over the dose
    """
    with runfile.RunFile(path) as rf:
        if "treat" not in rf.phase_names:
            raise ValueError(f"--match-dose-of: {path} has no treat phase")
        fr = rf.phase("treat").frames
        prev = json.loads(rf.attrs["params"])[EXPERIMENT]
    fire, loc = np.asarray(fr["fire"]).astype(bool), np.asarray(fr["loc"]).astype(np.int64)
    given = np.bincount(loc[fire], minlength=n_locs)                                      # (N,) fires per location there
    if len(given) != n_locs or given.max() > pulses_per_loc:
        raise ValueError(f"--match-dose-of: {path} has {len(given)} locations, up to {int(given.max())} fires each; "
                         f"this run has {n_locs} and a dose of {pulses_per_loc}")
    rec = {"path": os.path.abspath(path), "site": prev.get("site"), "arm": prev.get("arm"),
           "fires": int(given.sum()), "fires_per_loc": given.tolist()}
    return (pulses_per_loc - given).astype(np.int64), rec


def resume_counts(path: str, refs: dict, lay: steering.Layout, run: dict) -> tuple[np.ndarray, dict]:
    """Per-location fires already given by a stopped run (``--resume-from``), so the new run gives
    only the rest. Reads the old file only (h5py mode "r"). Counts = the old run's own seed (if it
    was itself a resume) + its logged fires (frames/fire by loc) + fault_margin. A logged fire on a
    suspect row may not have happened (late resume) and is counted anyway; a fire that happened
    unlogged is covered by the margin. So a chain of resumed runs never exceeds the dose, and can
    fall short by the faults' count.

    :param path: previous treat run file
    :type path: str
    :param refs: this run's I3 dict
    :type refs: dict
    :param lay: this run's steering layout
    :type lay: steering.Layout
    :param run: this run's {"site", "arm", "variant", "param_set"}
    :type run: dict
    :returns: (counts (N,), record for params["resume"])
    :rtype: tuple
    :raises ValueError: another site, arm, variant, parameter set, references or steering layout, or
        a run that never reached RunWriter.close (no closed_utc)
    """
    with runfile.RunFile(path) as rf:
        if rf.attrs.get("abort_reason") == runfile.NOT_CLOSED_REASON or "closed_utc" not in rf.attrs:
            raise ValueError(f"--resume-from: {path} was never closed (killed or crashed): up to LIVE_FLUSH_S of "
                             "fired frames may be missing from its log, so its counts would under-count")
        prev = json.loads(rf.attrs["params"])[EXPERIMENT]
        fr = rf.phase("treat").frames if "treat" in rf.phase_names else {}
    for k in RESUME_MATCH_KEYS:
        if prev.get(k) != run[k]:
            raise ValueError(f"--resume-from: {k} {prev.get(k)!r} there, {run[k]!r} here")
    if prev["refs"]["sha256"] != str(refs.get("sha256", "")) or prev["refs"]["K"] != refs["K"]:
        raise ValueError("--resume-from: the previous run used other references (I3 sha256 differs)")
    here = json.loads(json.dumps(steering.describe(lay)))
    if prev["steering"] != here:
        diff = sorted(k for k in set(here) | set(prev["steering"]) if here.get(k) != prev["steering"].get(k))
        raise ValueError(f"--resume-from: steering layout differs ({diff})")
    seed = np.asarray(prev.get("resume", {}).get("seed_counts", [0] * lay.n_locs), np.int64)
    fire = np.asarray(fr.get("fire", np.zeros(0, bool)), bool)
    loc = np.asarray(fr.get("loc", np.zeros(0, np.int64)), np.int64)
    margin = fault_margin(fr, lay.n_locs, bool(prev.get("flags", {}).get("one_shot_boards_confirmed", False)))  # (N,)
    counts = seed + np.bincount(loc[fire], minlength=lay.n_locs) + margin                 # (N,)
    sus = np.asarray(fr.get("suspect", np.zeros(len(fire), bool)), bool)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    rec = {"from": os.path.abspath(path), "from_sha256": sha, "seed_counts": counts.tolist(),
           "prev_seed_fires": int(seed.sum()), "prev_fires": int(fire.sum()),
           "prev_suspect_fires": int((fire & sus).sum()), "prev_fault_margin": margin.tolist()}
    return counts, rec


def run_channels(devices: session.Devices, calibration_path: str) -> array_io.ChannelMap:
    """The channel map session.run will build for these devices (same calls, session.run).

    :param devices: devices
    :type devices: session.Devices
    :param calibration_path: calibration.json
    :type calibration_path: str
    :returns: channels
    :rtype: ChannelMap
    """
    cal = calibration.load(calibration_path, allow_dry_run=devices.arm_host is None)
    dead = calibration.tx_dead(cal)
    if devices.real_array:
        return array_io.load_channel_map(tx_dead=dead)
    return array_io.load_channel_map(max_channels=devices.n_channels, subset=devices.channel_set,
                                     elements=devices.elements, tx_dead=dead)


def summarize(path: str) -> dict:
    """Read a treatment run file back: dose, time, decisions. For a resumed run the counts include
    the seed (params["resume"]["seed_counts"]) and treatment_time_s is this file's part only.

    :param path: run file
    :type path: str
    :returns: summary
    :rtype: dict
    """
    with runfile.RunFile(path) as rf:
        fr = rf.phase("treat").frames if "treat" in rf.phase_names else {}
        rb = rf.phase("treat").table("steer_readback") if "treat" in rf.phase_names else {}
        rb_info = readback_file_info(rf, "treat")
        aborted = bool(rf.attrs.get("aborted"))
        params = json.loads(rf.attrs["params"])[EXPERIMENT]
    out = {"path": path, "aborted": aborted, "frames": int(len(fr.get("frame", [])))}
    if not out["frames"]:
        return out
    fire, sel = fr["fire"], fr["selected"]
    out.update(fires=int(fire.sum()), fire_fraction=float(fire.mean()), invalid=int((~fr["valid"]).sum()),
               selected_hist=np.bincount(sel[sel >= 0], minlength=params["refs"]["K"]).tolist(),
               frame_rate_hz=float((len(fr["host_t"]) - 1) / (fr["host_t"][-1] - fr["host_t"][0]))
               if len(fr["host_t"]) > 1 else None)
    ppl = params["params"]["pulses_per_loc"]
    n = params["steering"]["n_locs"]
    seed = np.asarray(params.get("resume", {}).get("seed_counts", [0] * n), np.int64)
    counts = seed + np.bincount(fr["loc"][fire], minlength=n)
    sus = fr.get("suspect", np.zeros(len(fire), bool))
    out.update(dose_complete=bool(counts.min() >= ppl), count_min=int(counts.min()), count_max=int(counts.max()),
               seed_fires=int(seed.sum()), suspect_frames=int(sus.sum()), suspect_fires=int((sus & fire).sum()))
    if out["dose_complete"]:
        last = int(np.flatnonzero(fire)[-1])
        out["treatment_time_s"] = float(fr["host_t"][last] - fr["host_t"][0])
    if "steer_readback" in params:
        out["steer_readback"] = steer_readback_report(fr, rb or {"board": np.zeros(0, int), "steering_idx": np.zeros(0, int),
                                                                 "steering_m": np.zeros((0, 3)), "board_t": np.zeros(0)},
                                                      params, rb_info)
    return out


def print_plan(refs: dict, arm: str, variant: str, ps: dict, breaths: int | None) -> None:
    """What the run would do (no device is touched).

    :rtype: None
    """
    ev = array_io.interrogation_event()
    lay = steering.layout(variant, refs["target_A_m"], refs["target_A_m"][0])
    fb = frame_budget(ps)
    n_b = breaths or treat_breaths(arm, ps, lay.n_locs)
    cap = BR.resp_trajectory(cycles=CAPTURE_BREATHS, seed=CAPTURE_VAR_SEED)
    tr = BR.resp_trajectory(cycles=n_b, seed=TREAT_VAR_SEED)
    n_cap = int(cap.duration_s * CAPTURE_PRF_HZ)
    fires = lay.n_locs * ps["pulses_per_loc"]
    print(f"references: K = {refs['K']} from {refs.get('path')}; thresholds {np.round(refs['threshold']).tolist()}")
    print(f"cube: {lay.n_locs} locations, {steering.CUBE_MM.tolist()} mm, pitch {np.round(steering.PITCH_MM, 2).tolist()} mm; "
          f"variant {variant}: {len(lay.locs_m)} uploaded")
    print(f"capture: {CAPTURE_BREATHS} breaths, {cap.duration_s:.1f} s, {n_cap} pulses at {CAPTURE_PRF_HZ:g} Hz "
          f"(board fits {array_io.board_max_iterations([ev])})")
    amp = treat_amplitude(ps)
    print(f"frame: {fb['frame_period_s'] * 1e3:.2f} ms = interrogation {fb['interrog_slot_s'] * 1e3:.2f} ms "
          f"(needs {ev.min_duration_s * 1e3:.2f}) + round-trip budget {fb['rtt_budget_s'] * 1e3:.2f} ms + treatment "
          f"{fb['treat_slot_s'] * 1e3:.2f} ms; longer by any round trip over the budget")
    print("treatment pulse: " + (f"{amp['treat_pressure_mpa']:g} MPa (boards pick the ct per location; checked on "
                                 "the array before the build)" if amp["treat_pressure_mpa"] is not None else
                                 f"ct {amp['treat_ct_s'] * 1e6:.3f} us") + f", {len(ps['treat_elements'])} elements")
    print(f"dose: {ps['pulses_per_loc']} per location, {fires} fires; at {ps['frame_prf_hz']:g} Hz and duty "
          f"{DUTY_GUESS[arm]:g}: ~{fires / ps['frame_prf_hz'] / DUTY_GUESS[arm]:.0f} s")
    print(f"treatment path: {n_b} breaths, {tr.duration_s:.0f} s (x{TIME_MARGIN:g} margin); peak speed "
          f"{tr.meta['peak_speed_m_s'] * 1e3:.1f} mm/s, accel {tr.meta['peak_accel_m_s2']:.3f} m/s^2")
    print(f"param set chosen: {ps['chosen']}")


def main(argv: list[str] | None = None) -> str | None:
    """Run one arm.

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :returns: run-file path (None for --plan)
    :rtype: str or None
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--refs", default=None, help="I3 references file (.npz, references.py)")
    ap.add_argument("--fake-refs", type=int, default=None, metavar="K",
                    help="dry run only: build K references from the synthetic phantom instead of --refs")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--variant", choices=steering.VARIANTS, required=True)
    ap.add_argument("--params", choices=tuple(PARAM_SETS), required=True, help="parameter set (D3)")
    ap.add_argument("--site", default="site", help="label in the file name")
    ap.add_argument("--breaths", type=int, default=None, help="treatment path breaths (default: treat_breaths)")
    ap.add_argument("--out-dir", default=None, help="directory for the run file (default save_data/<day>)")
    ap.add_argument("--plan", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--oneshot-probe", default=None, metavar="JSON",
                    help="hw_oneshot.py record to use (default: newest in SAVE_DIR/checkout/<day> or SAVE_DIR/<day>)")
    ap.add_argument("--resume-from", default=None, metavar="RUN",
                    help="continue a stopped run: seed the per-location counts from its fire log (resume_counts)")
    ap.add_argument("--match-dose-of", default=None, metavar="RUN",
                    help="deliver, per location, the fires another treat run delivered (match_dose_counts); not with --resume-from")
    ap.add_argument("--sub-limit", choices=SUB_LIMITS, default=SUB_LIMIT,
                    help="capture matching: how close a fresh pulse must be to its stored reference (make_match)")
    ap.add_argument("--rule", choices=DECISION_RULES, default=DECISION_RULE,
                    help="decision rule (DECISION_RULES); 'nearest' with --arm comp fires every frame at the nearest reference")
    ap.add_argument("--no-refs", action="store_true",
                    help="arm 'none' only: no I3 file and no reference run; the capture loads NO_REFS_K captured "
                         "pulses unchecked (hw_loop.cold_match), the distances are logged and decide nothing")
    ap.add_argument("--stop-at-fires", type=int, default=None, metavar="N",
                    help="deliver N fires: each location's quota is N // locations, plus one for the first "
                         "N %% locations (stop_at_counts); arm 'none' gives them in that order and stops at fire N, "
                         "the other arms stop when every quota is full; not with --resume-from / --match-dose-of")
    ap.add_argument("--steer-readback", action=argparse.BooleanOptionalAction, default=STEER_READBACK,
                    help="record the steering each board fired at, per fired frame (STEER_READBACK)")
    args = ap.parse_args(argv)
    globals()["SUB_LIMIT"] = args.sub_limit                                               # read by make_match in build_phases
    if args.no_refs and args.arm != "none":
        ap.error("--no-refs is for --arm none (the distances decide nothing there)")
    if args.no_refs and (args.refs is not None or args.fake_refs is not None):
        ap.error("--no-refs with --refs / --fake-refs: give one")
    if not args.no_refs and (args.refs is None) == (args.fake_refs is None):
        ap.error("give exactly one of --refs and --fake-refs")
    if args.fake_refs is not None and (args.array or args.power_supply):
        ap.error("--fake-refs is for the synthetic array only")
    if any(ch in args.site for ch in "_/ "):
        ap.error("--site must not contain '_', '/' or spaces")
    ps = PARAM_SETS[args.params]
    devices = session.devices_from_args(args)
    if devices.real_array and not ps["chosen"]:
        ap.error(f"parameter set {args.params!r} is still PLACEHOLDER (chosen = False at the top of treat.py)")
    if devices.real_array and not mref.one_shot_supported():
        if args.params == "cavitate":
            ap.error("cavitating run refused: the imported sukesChip has no one-shot FIRE "
                     "(beginSyncCmd(clear_user_flag_after=)); a timeout replay could fire an uncounted pulse "
                     "at stale steering (common/mref.py). Use the partition branch.")
        print("WARNING: no one-shot FIRE in the imported sukesChip; a timeout replay can fire one uncounted "
              "no_cavitate pulse at the previous frame's steering (common/mref.py)", flush=True)
    probe = {"confirmed": False, "path": None, "reason": "synthetic array"}
    if devices.real_array:
        day = datetime.datetime.now().strftime("%d%b%y")
        probe = hw_oneshot.probe_status([os.path.join(C.SAVE_DIR, "checkout", day), os.path.join(C.SAVE_DIR, day)],
                                        C.BOARDS, args.oneshot_probe)
        if args.params == "cavitate" and not probe["confirmed"]:
            ap.error(f"cavitating run refused: no hw_oneshot.py record confirms these boards clear FIRE "
                     f"({probe['reason']}; {probe['path']}). Run hw_oneshot.py --array first, today.")
    if treat_amplitude(ps)["treat_pressure_mpa"] is not None:
        if args.variant == "offset":
            ap.error(f"parameter set {args.params!r} fires by pressure: variant 'partition' only (the boards refuse "
                     "fireAt(pressure=) with a live offset)")
        if devices.real_array and not devices.use_power_supply:
            ap.error(f"parameter set {args.params!r} fires by pressure: the boards build fireAt(pressure=) only "
                     "after setPowerSupplyVoltage, so it needs --power-supply --ps-voltage --ps-current "
                     "(no cold supply path in treat.py)")
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": DRY_ARM_NOISE_M}
    if args.refs is not None:
        try:
            refs = load_refs(args.refs, site=args.site)
        except ValueError as exc:
            ap.error(str(exc))
        el = np.asarray(refs.get("element", []), int)
        if not devices.real_array and el.size and np.all(el >= 0) and args.channels is None:
            devices.elements = el                                                         # synthetic: the I3 channels
    channels = run_channels(devices, args.calibration)
    if args.no_refs:
        import hw_loop                                                                    # here: hw_loop imports this module
        refs = hw_loop.cold_references(NO_REFS_K, channels)
        refs["target_A_m"] = np.zeros_like(refs["target_A_m"])                           # every slot's cube at home: arm "none" fires slot 0 only,
                                                                                          #   and the charge-time check covers the whole table
    if args.fake_refs is not None:
        from common.synthetic import SyntheticModel
        if devices.synthetic_model is None:
            el_t = array_io.load_element_table()
            ok = ~el_t["bad_tx"]
            ok[list(channels.tx_dead)] = False
            devices.synthetic_model = SyntheticModel(channels.xyz_m, channels.sync_lag, el_t["xyz_m"], ok,
                                                     seed=devices.seed, scale_event=array_io.interrogation_event())
        refs = fake_references(devices.synthetic_model, channels, args.fake_refs, seed=devices.seed)
    el = np.asarray(refs.get("element", []), int)
    if el.size and np.all(el >= 0) and not np.array_equal(el, channels.element):
        ap.error("the I3 references were recorded on other channels than this run stores")
    if args.plan:
        print_plan(refs, args.arm, args.variant, ps, args.breaths)
        return None
    err = session.out_dir_error(os.path.dirname(args.out) if args.out else args.out_dir)
    if err:
        ap.error(err)
    seed, resume = None, None
    if args.resume_from:
        lay = steering.layout(args.variant, refs["target_A_m"], refs["target_A_m"][0])
        seed, resume = resume_counts(args.resume_from, refs, lay, {"site": args.site, "arm": args.arm,
                                                                   "variant": args.variant, "param_set": args.params})
        print(f"resuming {args.resume_from}: {int(seed.sum())} fires already given "
              f"({resume['prev_suspect_fires']} on suspect frames)", flush=True)
    dose_match = None
    if args.stop_at_fires is not None:
        if args.resume_from or args.match_dose_of:
            ap.error("--stop-at-fires, --match-dose-of and --resume-from all seed the counts: give one")
        lay = steering.layout(args.variant, refs["target_A_m"], refs["target_A_m"][0])
        try:
            seed = stop_at_counts(args.stop_at_fires, lay.n_locs, int(ps["pulses_per_loc"]))
        except ValueError as exc:
            ap.error(str(exc))
        dose_match = {"stop_at_fires": int(args.stop_at_fires), "fires": int(args.stop_at_fires)}
        print(f"stopping at {args.stop_at_fires} fires: {args.stop_at_fires // lay.n_locs} full passes + "
              f"{args.stop_at_fires % lay.n_locs} locations", flush=True)
    if args.match_dose_of:
        if args.resume_from:
            ap.error("--match-dose-of and --resume-from both seed the counts: give one")
        lay = steering.layout(args.variant, refs["target_A_m"], refs["target_A_m"][0])
        seed, dose_match = match_dose_counts(args.match_dose_of, lay.n_locs, int(ps["pulses_per_loc"]))
        print(f"matching the dose of {args.match_dose_of}: {dose_match['fires']} fires to deliver "
              f"({int(seed.sum())} seeded as already given)", flush=True)
    phases, params, ctrl = build_phases(refs, args.arm, args.variant, ps, np.unique(channels.board), args.breaths,
                                        rule=args.rule, initial_counts=seed, boards_confirmed=probe["confirmed"],
                                        readback_elements=readback_elements(channels) if args.steer_readback else (),
                                        ps_voltage=devices.ps_voltage)
    params.update(site=args.site, param_set=args.params, one_shot_probe=probe, sub_limit=args.sub_limit)
    if args.no_refs:
        import dataclasses
        phases[0] = dataclasses.replace(phases[0], program=mref.CaptureProgram(refs["K"], hw_loop.cold_match(refs["K"], ctrl)))
        params["no_refs"] = True
    if resume is not None:
        params["resume"] = resume
    if dose_match is not None:
        params["dose_match"] = dose_match
    tag = f"{args.site}_{args.arm}_{args.variant}_{args.params}"
    if args.out:
        out = args.out
    else:
        out = runfile.new_run_path(EXPERIMENT, tag, directory=args.out_dir)            # --out-dir as given, no day folder
    if os.path.exists(out):
        ap.error(f"{out} exists; run files are never overwritten")
    print(f"{tag}: capture {phases[0].trajectory.duration_s:.0f} s, treatment path {phases[1].trajectory.duration_s:.0f} s "
          f"-> {out}", flush=True)
    params["out_dir"] = os.path.dirname(os.path.abspath(out))
    print(f"[out] {params['out_dir']}", flush=True)
    path = session.run(EXPERIMENT, phases, devices, args.calibration, out, params={EXPERIMENT: params})
    s = {**ctrl.summary(), **summarize(path)}
    print(json.dumps(s, indent=1, default=str), flush=True)
    if "steer_readback" in s:
        print(f"STEER READBACK: {s['steer_readback']['verdict']}", flush=True)
    return path


if __name__ == "__main__":
    main(sys.argv[1:])
