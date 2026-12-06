"""Hardware test: the closed loop without a dose (DESIGN.md 6; treat.py's frame loop, comp arm).

One run file, two session phases on the fake or real arm:

1. ``capture``: treat.py's capture and substitution, unchanged (breathing path, K slots loaded);
   on the cold array run, cold_match instead (below).
2. ``loop``: the comp arm's frame loop while the arm walks a STAIRCASE: home, then the nominal
   breath's pose at each reference's excursion phase (breathing.excursion_pose of I3 ``phase``)
   with a hold of HOLD_S, back home between steps. PULSES_PER_LOC is set past reach, so the
   dose never completes and the loop runs for the whole path.

Afterwards each frame is matched to the arm's logged state at its arrival (arm_log p_m
interpolated at host_t): a frame within HOLD_TOL_M of hold k's pose while the arm holds there
is "at k". Reported per k: frames, fraction selected == k, fraction fired, fraction whose resume
the host wrote with slot k's steering (partition k, or offset k; host-side, see below), and the decision latency; overall: frame
rate, largest gap between results, controller errors. That is what says whether the boards'
distances separate the references on this bench, and how fast the loop turns around.

Parameter set ``no_cavitate`` only. With the supply (treatment_script CLAUDE.md 2.1: ask first,
every run) the selection is meaningful and NOCAV_CHOSEN must be True; it needs --refs (an I3 file).

Cold array run (--array, no --power-supply, ``--fake-refs K``; CLAUDE.md 2.2: the array cannot
transmit, no chosen parameters needed). The boards receive noise, so no I3 reference would pass
make_match's substitution limit (treat.py make_match) and no I3 file exists before the supply is
first on. Instead ``cold_references`` gives an I3-shaped dict with the fake references' phases and
targets (so the staircase and the partition / offset table are those of a K-reference run) and no
waveforms, and the capture's chooser is ``cold_match``: K DISTINCT captured noise pulses spread over
the capture go into slots 0..K-1 with no substitution check. Thresholds are set by that chooser,
from the capture itself: for every captured pulse not loaded, its smallest squared distance to the
K loaded pulses; every slot's threshold is the COLD_FIRE_QUANTILE quantile of those. Under the
argmin rule a frame fires iff its smallest distance is under that one threshold, so on noise like
the capture's about COLD_FIRE_QUANTILE of the frames fire and the rest withhold, at whichever slot
is nearest; fixed thresholds could not do this, since the noise level of a cold bench is unknown
until it is measured. The thresholds can be set after the run is built because Controller.decide
reads ``Controller.thr`` on every frame (treat.py) and the capture's chooser returns before the
loop phase starts; the I3 dict's thresholds (1.0) only pass check_refs and decide no frame. The run
file records ``hw_loop.cold_fake_refs`` in params and the thresholds used under
phases/capture/mref_reference. Board-side, from the result headers: the K loads (finite
distances), the stamps (stamp_flags bit 0, stamp_loop_idx == the location, stamp_count == frame + 1).
Host-side, from the host's own frame log (the ``host_`` fields of ``loop_plumbing``): the FIRE
value and the partition or offset written on each resume, and the switches between them. The
result header cannot say what a board applied (the stamp overlays its steering_loc,
common/mref.py), so with the steering readback (--steer-readback, ON by default for the cold
fake-refs run, off with --no-steer-readback, allowed with the supply) every fired frame's treatment
pulse also records, on one element per board, the table row and location that board fired at
(common/mref.py docstring). ``analyse``'s "steer_readback" (treat.steer_readback_report) then says
from BOARD data whether the slot and location most boards fired (a strict majority) are the
host's slot and the frame's location, which boards reported no location and which a different
one, plus how many fired frames have a record from every board; a board that
fires on a withheld frame shows as a record on a withheld frame, one that skips a FIRE as an
incomplete frame. The readback adds a 2-sample receive inside the treatment slot, so the frame
period is unchanged. The client's inter-command budget grows from 58 to 80 us when a command
receives, but it runs inside the commanded period of any command longer than it (SC
utils/domain/estimate.py:59-79), and the treatment slot is ~6.2 ms at 100 Hz (treat.frame_budget:
10 ms less the interrogation and treat.FRAME_RTT_BUDGET_S); mref.TreatProgram.validate refuses a
slot shorter than the fire, the receive and that budget. ``loop_plumbing`` reports the median frame
period after fired and after withheld frames to measure what is left. Records are placed on frames by time and the fire pattern, with
each board's clock offset and rate fitted (treat.readback_match); a board whose placement is
ambiguous is not judged, and the printout's "STEER READBACK:" line says so. A run where nearly
every frame fires cannot be placed by pattern; this cold run, which fires about half the frames,
is the one that checks the boards' steering. A readback page that timed out or an aborted run is
reported "partial". Also measured: frame rate
(the frame totals 1 / frame_prf_hz when the round trip equals treat.FRAME_RTT_BUDGET_S, 3.6 ms; a
cold round trip of ~5 ms gives ~88 Hz at 100 Hz; the cold run of 2026-12-05, before the budget was
inside the frame, ran 77 Hz), gaps, decision latency. Not judged: selection. Which slot is nearest depends on the noise; a single slot that
is always nearest (e.g. one loaded pulse of much lower energy) would leave the switches untested,
and the chooser's ``nearest_fraction`` (the capture's own prediction) shows it before the loop.

The boards' one-shot FIRE (``clear_user_flag_after``) is confirmed by hw_oneshot.py, not
here: mref.one_shot_supported() checks only the host, and an older client ignores the field.
``analyse`` reports one_shot.boards_confirmed = None for that reason.

    ~/.venvs/vpets_in_vitro/bin/python hw_loop.py --calibration /tmp/cal_dry.json --fake-refs 4 --variant partition
    ~/.venvs/vpets_in_vitro/bin/python hw_loop.py --calibration cal.json --fake-refs 4 --variant partition --array
    ~/.venvs/vpets_in_vitro/bin/python hw_loop.py --calibration cal.json --fake-refs 4 --variant offset --array \\
        --no-steer-readback
    ~/.venvs/vpets_in_vitro/bin/python hw_loop.py --calibration cal.json --refs I3.npz --variant offset \\
        --robot-host <ur> --array --power-supply --ps-voltage <V> --ps-current <A>

The first is the synthetic dry run (synthetic references, selection judged against the phantom);
the second the cold array run (fake arm unless --robot-host; steering readback on), the third the
same without the readback, the last the run with the supply (add --steer-readback for the readback).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np

import breathing as BR
import steering
import treat
from common import array_io, config as C, geometry as G, mref, runfile, session
from common import vpets as V
from common.geometry import R_to_rotvec

EXPERIMENT      = "hw_loop"
PARAMS          = "no_cavitate"
RULE            = "argmin"                  # decision rule of this check: nearest in raw distance, under its own threshold
HOLD_S          = 3.0                       # s, hold at each reference's pose and at home
STEP_SPEED_M_S  = 0.01                      # m/s, arm moves between holds
STEP_ACCEL_M_S2 = 0.05                      # m/s^2
HOLD_TOL_M      = 0.3e-3                    # m, a frame is "at k" within this of hold k's pose
PULSES_PER_LOC  = 10 ** 9                   # never reached: the dose does not end this run
COLD_FIRE_QUANTILE = 0.5                    # cold --fake-refs: fraction of the capture's nearest-slot distances under
                                            #   the threshold (module docstring)


def staircase_path(poses_m: np.ndarray, hold_s: float = HOLD_S, speed_m_s: float = STEP_SPEED_M_S,
                   accel_m_s2: float = STEP_ACCEL_M_S2) -> G.Trajectory:
    """Home, then for each pose: move there, hold, move home, hold. Starts and ends at rest at home.

    :param poses_m: phantom displacements to visit, (k, 3) m
    :type poses_m: ndarray
    :param hold_s: hold time, s
    :type hold_s: float
    :param speed_m_s: move speed, m/s
    :type speed_m_s: float
    :param accel_m_s2: move acceleration, m/s^2
    :type accel_m_s2: float
    :returns: path; meta["holds"] = [{"slot", "p_m", "t0_s", "t1_s"}] (slot 0 = home, the rest reference)
    :rtype: G.Trajectory
    """
    I, home = np.eye(3), np.zeros(3)
    tr = G.hold(home, I, hold_s)
    holds = [{"slot": 0, "p_m": home.tolist(), "t0_s": 0.0, "t1_s": tr.duration_s}]
    for k, p in enumerate(np.asarray(poses_m, float), start=1):
        tr = tr.then(G.move_linear(home, I, p, speed_m_s, accel_m_s2))
        t0 = tr.duration_s
        tr = tr.then(G.hold(p, I, hold_s))
        holds.append({"slot": k, "p_m": p.tolist(), "t0_s": t0, "t1_s": tr.duration_s})
        tr = tr.then(G.move_linear(p, I, home, speed_m_s, accel_m_s2))
        t0 = tr.duration_s
        tr = tr.then(G.hold(home, I, hold_s))
        holds.append({"slot": 0, "p_m": home.tolist(), "t0_s": t0, "t1_s": tr.duration_s})
    tr.meta = {"kind": "hw_loop_staircase", "holds": holds, "hold_s": hold_s, "speed_m_s": speed_m_s,
               "accel_m_s2": accel_m_s2, "duration_s": tr.duration_s}
    return tr


def cold_references(K: int, channels: array_io.ChannelMap, event: array_io.EventSpec | None = None) -> dict:
    """I3-shaped dict for the cold array run: treat.fake_references' phases and targets (slot j at
    excursion phase (j - 0.5) / (K - 1)), no waveforms (zeros: the slots are loaded by cold_match)
    and placeholder thresholds 1.0 that cold_match replaces before the loop (module docstring).

    :param K: references incl. rest, 2..config.MREF_MAX_REFS
    :type K: int
    :param channels: stored channels (the run's)
    :type channels: ChannelMap
    :param event: interrogation (None: array_io.interrogation_event())
    :type event: EventSpec or None
    :returns: I3-shaped dict (treat.check_refs applied), "cold_fake_refs" True
    :rtype: dict
    :raises ValueError: K < 2 (the staircase needs an excursion slot)
    """
    if K < 2:
        raise ValueError(f"--fake-refs {K}: needs K >= 2 (rest + at least one excursion slot)")
    event = event or array_io.interrogation_event()
    phase = np.array([np.nan] + [(j - 0.5) / (K - 1) for j in range(1, K)])            # (K,)
    out = {"wf": np.zeros((K, len(channels.element), event.n_samples), np.int16), "threshold": np.ones(K),
           "phase": phase, "is_rest": np.arange(K) == 0, "target_A_m": BR.excursion_pose(phase),
           "element": channels.element.copy(), "events_json": array_io.events_to_json([event]), "K": K,
           "path": "(cold: captured noise)", "sha256": "", "cold_fake_refs": True}
    return treat.check_refs(out, event)


def cold_match(K: int, ctrl: treat.Controller, quantile: float = COLD_FIRE_QUANTILE):
    """The cold run's capture chooser (mref.CaptureProgram.match): slots 0..K-1 = K distinct captured
    pulses spread evenly over the capture, no substitution check; sets ``ctrl.thr`` in place to the
    ``quantile`` of the non-loaded pulses' smallest squared distance to the loaded ones (module
    docstring). Host int64 distances over the stored channels: what the expected boards' f[] sum.

    :param K: slots
    :type K: int
    :param ctrl: the loop phase's controller; its thresholds are replaced
    :type ctrl: treat.Controller
    :param quantile: fraction of the capture's nearest-slot distances under the threshold, in (0, 1)
    :type quantile: float
    :returns: match(wfs (n, n_ch, ns), board_t, p_m (n, 3) or None, R (n, 3, 3) or None) -> info
    :rtype: callable
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile {quantile} not in (0, 1)")

    def match(wfs: np.ndarray, board_t: np.ndarray, p_m: np.ndarray | None, R: np.ndarray | None) -> dict:
        n = len(wfs)
        if n < 2 * K:
            raise treat.ReferenceMatchError(f"{n} captured pulses for {K} slots and their thresholds")
        idx = np.linspace(0, n - 1, K).round().astype(np.int64)                           # (K,) distinct for n >= K
        loaded = np.asarray(wfs[idx], np.int16)                                           # (K, n_ch, ns)
        D = np.stack([V.sq_distance(wfs, loaded[k]) for k in range(K)])                   # (K, n) counts^2
        same = [(i, j) for i in range(K) for j in range(i + 1, K) if D[j, idx[i]] == 0]
        if same:
            raise treat.ReferenceMatchError(f"cold capture: slots {same} would hold identical pulses (no noise "
                                            "on the boards?): the slots cannot be told apart")
        rest = np.setdiff1d(np.arange(n), idx)                                            # (n - K,)
        d_min = D[:, rest].min(axis=0)                                                    # (n - K,) counts^2
        thr = float(np.quantile(d_min, quantile))
        if not np.isfinite(thr) or thr <= 0:
            raise treat.ReferenceMatchError(f"cold capture: threshold {thr} not > 0")
        ctrl.thr[:] = thr
        near = np.bincount(D[:, rest].argmin(axis=0), minlength=K) / len(rest)           # (K,)
        info = {"indices": idx, "wf": loaded, "n_captured": int(n), "n_unique": int(K), "cold_fake_refs": True,
                "threshold": np.full(K, thr), "cold_fire_quantile": float(quantile), "nearest_fraction": near,
                "d_min_quantiles": np.quantile(d_min, [0.05, 0.5, 0.95])}
        if p_m is not None and R is not None:
            info["p_m"], info["rotvec"] = np.asarray(p_m)[idx], R_to_rotvec(np.asarray(R)[idx])
        print(f"[cold] slots from captured pulses {idx.tolist()}; threshold {thr:.4g} counts^2; capture's "
              f"nearest-slot fractions {np.round(near, 2).tolist()}", flush=True)
        if np.count_nonzero(near) < 2:
            print("WARNING: one slot is nearest to every captured pulse: the loop will not switch "
                  "partition / offset", flush=True)
        return info
    return match


def param_gate(use_power_supply: bool) -> None:
    """The PLACEHOLDER gate: only a run that can transmit needs NOCAV_CHOSEN (CLAUDE.md 2.2).

    :param use_power_supply: the HV supply is requested
    :type use_power_supply: bool
    :raises ValueError: supply requested with the set still PLACEHOLDER
    """
    if use_power_supply and not treat.PARAM_SETS[PARAMS]["chosen"]:
        raise ValueError(f"parameter set {PARAMS!r} is still PLACEHOLDER (treat.py); --array without "
                         "--power-supply runs cold and does not need it (treatment_script CLAUDE.md 2.2)")


def build_phases(refs: dict, variant: str, expected_boards: np.ndarray, cold: bool = False,
                 readback_elements: tuple = ()) -> tuple[list, dict, treat.Controller]:
    """Capture (treat.py's, or cold_match's) and the staircase loop phase.

    :param refs: I3 dict
    :type refs: dict
    :param variant: "partition" or "offset"
    :type variant: str
    :param expected_boards: boards that must answer
    :type expected_boards: ndarray
    :param cold: cold array run (refs from cold_references): the capture loads noise via cold_match,
        which also sets the thresholds
    :type cold: bool
    :param readback_elements: steering readback on these elements, one per board
        (treat.readback_elements); () = off
    :type readback_elements: tuple of int
    :returns: (phases, params, controller)
    :rtype: tuple
    """
    ps = dict(treat.PARAM_SETS[PARAMS], pulses_per_loc=PULSES_PER_LOC)
    phases, params, _ = treat.build_phases(refs, "comp", variant, ps, expected_boards, breaths=1, rule=RULE)
    lay = steering.layout(variant, refs["target_A_m"], refs["target_A_m"][0])
    stamp = mref.stamp_supported()
    ctrl = treat.Controller("comp", lay, np.array(refs["threshold"], float), PULSES_PER_LOC, expected_boards, rule=RULE,
                            stamp=stamp)
    poses = BR.excursion_pose(np.asarray(refs["phase"], float)[1:])                     # (K-1, 3) m
    path = staircase_path(poses)
    fb = treat.frame_budget(ps)
    prog = mref.TreatProgram(array_io.interrogation_event(), lay.n_locs, fb["frame_period_s"], fb["treat_slot_s"],
                             ps["treat_ct_s"], tuple(ps["treat_elements"]), variant == "offset", ctrl,
                             upload=lambda t: steering.upload(t, lay) if t is not None else None,
                             poll=treat.make_poll(ctrl, path, stop_arm_at_dose=False),
                             meta={"arm": "comp", "variant": variant, "hw_loop": True},
                             locs_per_partition=lay.n_locs if variant == "partition" else None,
                             one_shot=mref.one_shot_supported(), stamp=stamp, rtt_budget_s=fb["rtt_budget_s"],
                             readback_elements=tuple(map(int, readback_elements)),
                             steer_table_m=np.asarray(lay.locs_m, float) if readback_elements else None)
    loop = session.PhaseSpec("loop", "test", path, [array_io.interrogation_event()], ps["frame_prf_hz"],
                             reference_phase="capture", mode=C.MODE_MREF, settle_s=treat.SETTLE_S, program=prog)
    params.update(hw_loop={"holds": path.meta["holds"], "hold_tol_m": HOLD_TOL_M, "pulses_per_loc": PULSES_PER_LOC,
                           "cold_fake_refs": bool(cold)})
    if readback_elements:
        params["steer_readback"] = treat.readback_params(prog)
    cap = phases[0]
    if cold:
        cap = dataclasses.replace(cap, program=mref.CaptureProgram(refs["K"], cold_match(refs["K"], ctrl)))
        params["refs"]["threshold"] = None                                              # set at capture
        params["hw_loop"].update(cold_fire_quantile=COLD_FIRE_QUANTILE,
                                 threshold_source="phases/capture/mref_reference/threshold")
    return [cap, loop], params, ctrl


def analyse(path: str) -> dict:
    """Per-hold selection, stamps and timing from a hw_loop run file (module docstring). On a cold
    --fake-refs run the distances are noise: "selection" says "not judged" and the per-hold
    selected_eq_k / steer_eq_k are None; the plumbing ("loop") is reported either way.

    :param path: run file
    :type path: str
    :returns: JSON-able report
    :rtype: dict
    """
    with runfile.RunFile(path) as rf:
        params = json.loads(rf.attrs["params"])[treat.EXPERIMENT]
        fr = rf.phase("loop").frames if "loop" in rf.phase_names else {}
        rb = rf.phase("loop").table("steer_readback") if "loop" in rf.phase_names else {}
        rb_info = treat.readback_file_info(rf, "loop")
        arm = rf.arm_log()
        g = rf.phase("capture").g if "capture" in rf.phase_names else {}
        thr = g["mref_reference"]["threshold"][()].tolist() if "mref_reference" in g and \
            "threshold" in g["mref_reference"] else None
    holds = params["hw_loop"]["holds"]
    cold = bool(params["hw_loop"].get("cold_fake_refs", False))
    n = len(fr.get("frame", []))
    out: dict = {"path": path, "frames": n, "variant": params["variant"], "cold_fake_refs": cold,
                 "selection": "not judged: cold run, the distances are noise" if cold else "judged",
                 "threshold": thr,
                 "one_shot": {"host_built": bool(params.get("flags", {}).get("one_shot_fire", False)),
                              "boards_confirmed": None, "note": "see hw_oneshot.py"}}
    if not n:
        return out
    out["loop"] = loop_plumbing(fr, params)
    if "steer_readback" in params:
        out["steer_readback"] = treat.steer_readback_report(fr, rb or {
            "board": np.zeros(0, int), "steering_idx": np.zeros(0, int), "steering_m": np.zeros((0, 3)),
            "board_t": np.zeros(0)}, params, rb_info)
    if not arm:
        return out
    ht = fr["host_t"]
    p = np.stack([np.interp(ht, arm["host_t"], arm["p_m"][:, i]) for i in range(3)], 1)   # (n, 3) m
    targets = {h["slot"]: np.asarray(h["p_m"]) for h in holds}
    at = np.full(n, -1)
    for k, q in targets.items():
        at[np.linalg.norm(p - q, axis=1) < HOLD_TOL_M] = k
    off = np.asarray(params["steering"]["offsets_mm"] or [], float)
    rows = {}
    for k in sorted(targets):
        m = at == k
        if not m.any():
            rows[k] = {"frames": 0}
            continue
        if params["variant"] == "partition":
            steer_ok = fr["partition"][m] == k
        else:
            steer_ok = np.all(np.abs(fr["offset_mm"][m] - off[k]) < 1e-9, axis=1)
        rows[k] = {"frames": int(m.sum()),
                   "selected_eq_k": None if cold else float((fr["selected"][m] == k).mean()),
                   "selected_none": float((fr["selected"][m] < 0).mean()), "fired": float(fr["fire"][m].mean()),
                   "steer_eq_k": None if cold else float(steer_ok.mean()),
                   "dist_median": np.median(fr["dist"][m], axis=0).tolist()}
    gaps = np.diff(ht)
    out.update(per_hold=rows, frames_in_motion=int((at < 0).sum()),
               frame_rate_hz=float((n - 1) / (ht[-1] - ht[0])) if n > 1 else None,
               gap_max_s=float(gaps.max()) if gaps.size else None,
               gap_p99_s=float(np.percentile(gaps, 99)) if gaps.size else None,
               decide_latency_max_s=float(np.max(fr["decide_t"] - ht)), invalid=int((~fr["valid"]).sum()))
    return out


def loop_plumbing(fr: dict, params: dict) -> dict:
    """What the loop's frames say about the plumbing, whatever the distances: fired / withheld,
    selected slots, board stamps, decision latency, median frame period after fired and after
    withheld frames (the readback receive runs on fired frames only). ``host_`` fields come from the
    host's own log (the FIRE value and steering it wrote on the resume, and the switches); what the
    boards applied is analyse's "steer_readback" (module docstring).

    :param fr: loop frames (treat.Controller.table), n >= 1 rows
    :type fr: dict
    :param params: the run's treat params
    :type params: dict
    :returns: JSON-able report
    :rtype: dict
    """
    fire, sel, slot = fr["fire"].astype(bool), fr["selected"], fr["slot"]
    K = fr["dist"].shape[1]
    fire_flag = fr["flag"] == C.MREF_FIRE_FLAG
    off = np.asarray(params["steering"]["offsets_mm"] or [], float)
    if not fire.any():
        carried = None
    elif params["variant"] == "partition":
        carried = float((fr["partition"][fire] == slot[fire]).mean())
    else:
        carried = float(np.all(np.abs(fr["offset_mm"][fire] - off[slot[fire]]) < 1e-9, axis=1).mean())
    stamped = bool(params.get("flags", {}).get("stamp", False))
    lat = fr["decide_t"] - fr["host_t"]
    per = np.diff(fr["host_t"])                                                           # (n - 1,) s
    after = fire[:-1]
    return {"frame_period_after_fired_median_s": float(np.median(per[after])) if after.any() else None,
            "frame_period_after_withheld_median_s": float(np.median(per[~after])) if (~after).any() else None,"fired": int(fire.sum()), "withheld": int((~fire).sum()),
            "selected_counts": np.bincount(sel[sel >= 0], minlength=K).tolist(),
            "selected_slots": int(np.count_nonzero(np.bincount(sel[sel >= 0], minlength=K))),
            "selected_none": int((sel < 0).sum()),
            "host_flag_eq_fire": float(np.where(fire_flag, fr["flag_value"] == fire, ~fire).mean()),
            "host_steer_commanded": carried, "host_steer_switches": int(np.count_nonzero(np.diff(slot[fire]))),
            "stamp_present": float(fr["stamp_present"].mean()) if stamped else None,
            "stamp_count_in_step": float(((fr["stamp_count_min"] == fr["frame"] + 1)
                                          & (fr["stamp_count_max"] == fr["frame"] + 1)).mean()) if stamped else None,
            "stamp_idx_eq_loc": float(((fr["stamp_idx_min"] == fr["loc"])
                                       & (fr["stamp_idx_max"] == fr["loc"])).mean()) if stamped else None,
            "decide_latency_median_s": float(np.median(lat)), "decide_latency_max_s": float(lat.max())}


def main(argv: list[str] | None = None) -> str:
    """Run the hardware loop test.

    :param argv: command line
    :type argv: list of str or None
    :returns: run-file path
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--refs", default=None, help="I3 references file")
    ap.add_argument("--fake-refs", type=int, default=None, metavar="K",
                    help="synthetic dry run, or with --array the cold run (no --power-supply)")
    ap.add_argument("--variant", choices=steering.VARIANTS, required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--steer-readback", action=argparse.BooleanOptionalAction, default=None,
                    help="record the steering each board fired at (default: on for the cold --fake-refs run only)")
    a = ap.parse_args(argv)
    if (a.refs is None) == (a.fake_refs is None):
        ap.error("give exactly one of --refs and --fake-refs")
    if a.fake_refs is not None and a.power_supply:
        ap.error("--fake-refs runs cold only (synthetic, or --array without --power-supply); "
                 "with the supply give --refs")
    devices = session.devices_from_args(a)
    try:
        param_gate(devices.use_power_supply)
    except ValueError as exc:
        ap.error(str(exc))
    if devices.real_array and not mref.one_shot_supported():
        print("WARNING: no one-shot FIRE in the imported sukesChip; a timeout replay can fire one uncounted "
              "no_cavitate pulse at the previous frame's steering (common/mref.py)", flush=True)
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": treat.DRY_ARM_NOISE_M}
    refs = treat.load_refs(a.refs) if a.refs else None
    if refs is not None and not devices.real_array and a.channels is None:
        el = np.asarray(refs.get("element", []), int)
        if el.size and np.all(el >= 0):
            devices.elements = el
    channels = treat.run_channels(devices, a.calibration)
    cold = refs is None and devices.real_array
    if cold:
        refs = cold_references(a.fake_refs, channels)
    if refs is None:
        from common.synthetic import SyntheticModel
        if devices.synthetic_model is None:
            el_t = array_io.load_element_table()
            ok = ~el_t["bad_tx"]
            ok[list(channels.tx_dead)] = False
            devices.synthetic_model = SyntheticModel(channels.xyz_m, channels.sync_lag, el_t["xyz_m"], ok,
                                                     seed=devices.seed, scale_event=array_io.interrogation_event())
        refs = treat.fake_references(devices.synthetic_model, channels, a.fake_refs, seed=devices.seed)
    readback = cold if a.steer_readback is None else a.steer_readback
    phases, params, ctrl = build_phases(refs, a.variant, np.unique(channels.board), cold=cold,
                                        readback_elements=treat.readback_elements(channels) if readback else ())
    err = session.out_dir_error(os.path.dirname(a.out) if a.out else a.out_dir)
    if err:
        ap.error(err)
    if a.out:
        out = a.out
    else:
        out = runfile.new_run_path(EXPERIMENT, a.variant, directory=a.out_dir)        # --out-dir as given, no day folder
    params["out_dir"] = os.path.dirname(os.path.abspath(out))
    print(f"[out] {params['out_dir']}", flush=True)
    path = session.run(EXPERIMENT, phases, devices, a.calibration, out, params={treat.EXPERIMENT: params})
    rep = analyse(path)
    print(json.dumps(rep, indent=1, default=str), flush=True)
    if "steer_readback" in rep:
        print(f"STEER READBACK: {rep['steer_readback']['verdict']}", flush=True)
    return path


if __name__ == "__main__":
    main(sys.argv[1:])
