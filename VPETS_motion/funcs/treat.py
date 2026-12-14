"""One treatment, start to finish, in one connection: capture, choose, load, treat (README.md).

``run(s, plan)`` is the whole procedure, in the order it happens on the bench; read it top to
bottom. ``run(s, plan, reference_only=True)`` stops after the references are chosen and shown.

The three command trees are written out in the functions that build them:

``build_capture``    N_CAP interrogation pulses at the capture rate, records kept on the boards
                     (``transfer_data="after_loop"``) and sent to the host when the loop ends.
``build_load``       one interrogation whose callback copies captured pulse index[k] into
                     reference slot k on every board (funcs/session.py Recorder). The captured
                     records are still in each board's after_loop buffer: nothing has buffered since,
                     and the slots are only ever written by this message (client rcv_funcs.h:1424-1478
                     reads pulse i at the buffer head + i records; the slots are allocated at connect,
                     subsys_setup_funcs.h:883, and cleared by nothing a command does). The load is
                     issued from inside an executing command's callback, the way it has run on the
                     array, because the backend answers it with a resume broadcast
                     (backend/UserProcMsgHandler.py:189-197) that only a running program expects.
``build_treatment``  the frame loop::

        loop (1)
          while RUN (set on entry), at most max_passes
            for loc in 0..N-1                              endVal = N exactly (partition length)
              sync interrogation  [stamp_loop=loc]         ops 3 / 8: K distances per board; the
                                                           boards hold for the host's resume
              if FIRE and RUN
                sync fire  [clear_user_flag_after=FIRE]    fireAt(loc=loc, pressure=P) at 0
              else
                sync idle                                  same length: the frame period does not
                                                           depend on the decision

   The resume after each interrogation carries ONE user flag (FIRE = 0/1, or RUN = 0 to stop) and
   the steering partition. Every board holds at the interrogation until that resume arrives
   (``allow_bg_rcv_ops=0``), so all fire the same location at the same partition in that frame.
   The location loop advances every frame, fired or not, so frame f is location f mod N and the
   host's per-location dose count is exact. Frame = interrogation (its minimum + margin) + the
   host round trip (budgeted RTT_BUDGET_S; 3.6 ms measured hot on 2026-12-06) + the fire or idle
   slot; a slower round trip lengthens the frame, never shortens a slot.

   One-shot FIRE: the fire sync clears FIRE on the board right after the pulse, so a frame released
   by a resume that does not set FIRE (the backend's bare resume after it drops a stuck pulse) idles
   instead of firing an uncounted pulse at stale steering. The backend sends no resume on an array
   timeout: a late resume holds the array, and 11 timeouts in a row end the session. Whether the boards honour the
   clear is checked by bench/oneshot_check.py; a HOT run requires today's confirmed record.

   Stamps: every board's result carries its loop counter and its count of stamped results. Each
   frame both must equal the host's (f mod N, f + 1) on every answering board; a lag, skip, lost or
   duplicated result is a fault: the run stops (RUN = 0) and the frames around it are marked
   suspect. So is a gap of more than MAX_FRAME_GAP_S between results, and a frame whose board
   values repeat the previous one bit for bit.

Charge time. ``fireAt(pressure=)`` lets each board pick the charge time per location from its
pressure model. Before the build the host asks the same model (``preflightChargeTime``, board 0,
no supply needed) for every row of the uploaded table and refuses: anything outside the boards'
window, the largest >= 3 us always, >= 2 us unless ALLOW_HIGH_CT. What the boards then used per
pulse is not read back.
"""

import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

from funcs import runfile
from funcs import steering as ST
from funcs import vpets as V
from funcs.arm import BreathPath, validate_trajectory
from funcs.session import HOST_OP_FRAME, HOST_OP_LOAD, ask_word, oneshot_confirmed_today

RUN_FLAG            = 3                           # demo user flag (raw 203): the while loop runs while set
FIRE_FLAG           = 4                           # demo user flag (raw 204): this frame fires while set
CH_OPS              = [3]                         # per channel: sum of squared differences vs every live slot
BOARD_OPS           = [8]                         # per board: f[k] = sum over its channels, slot k
STAMP_FLAG_PRESENT  = 0x01                        # result header stamp_flags bit 0: the header carries a stamp
INTERCOMMAND_FIRE_S = 58e-6                       # s, the client's per-sync overhead, paid inside a longer slot
BOARD_BUFFER_B      = 0.5 * (2 ** 29 // 8 - 0x10000)   # B per channel usable by one after_loop loop
PREAMBLE_B          = 36                          # B per record, BULKPulsePreamble_t
FIRST_RESULT_S      = 5.0                         # s, executeCommand -> first frame result, else stopped
FRAMES              = "phases/treat/frames"       # the frame table in the run file


@dataclass(frozen=True)
class Plan:
    """Everything one treatment is built from; run_motion.py fills it from its constants."""
    arm: str                                      # "none", "gated", "comp"
    rule: str                                     # "ratio", "nearest", "argmin"
    pressure_mpa: float                           # MPa, every treatment pulse, fireAt(pressure=)
    pressure_max_mpa: float                       # MPa, ceiling
    pulses_per_loc: int                           # fires per cube location (full dose)
    frame_prf_hz: float                           # Hz, frames
    K: int                                        # references, rest included
    k_thr: float                                  # rest threshold multiplier
    k_thr_motion: float                           # motion threshold multiplier (home floor)
    capture_breaths: int                          # breaths captured for the references
    capture_prf_hz: float                         # Hz, capture pulse rate
    capture_seed: int                             # per-breath draws of the capture path
    treat_seed: int                               # per-breath draws of the treatment path
    breath: BreathPath                            # the arm's breathing path
    targets: str                                  # "path" or a targets JSON
    interrogation: V.Interrogation                # the VPETS pulse
    cube_mm: tuple                                # mm, prescribed cube
    cloud_mm: tuple                               # mm, bubble cloud size
    overlap: float                                # cloud overlap with each neighbour
    cube_seed: int                                # location shuffle
    max_steer_mm: float                           # mm, no row farther from the focus
    dose: str                                     # "full", "stop_at_fires", "match_run"
    stop_at_fires: int | None                     # fires, dose "stop_at_fires"
    match_run: str | None                         # run file whose per-location fires are matched
    duty_guess: dict                              # fraction of frames expected to fire, per arm
    time_margin: float                            # treatment path = expected time x this
    settle_s: float                               # s, arm still at home before capture and treatment
    rtt_budget_s: float                           # s, host round trip inside the frame
    interrog_margin_s: float                      # s, interrogation slot = its minimum + this
    max_frame_gap_s: float                        # s, longer between results is a fault
    tags: dict = field(default_factory=dict)      # free notes stored with the run


# ---- numbers derived from the plan -------------------------------------------------------------------
def frame_budget(plan: Plan) -> dict:
    """:param plan: plan
    :type plan: Plan
    :returns: frame_period_s, interrog_slot_s, rtt_budget_s, treat_slot_s
    :rtype: dict
    """
    T = 1.0 / plan.frame_prf_hz
    ti = plan.interrogation.min_duration_s + plan.interrog_margin_s
    slot = T - ti - plan.rtt_budget_s
    if slot <= 0:
        raise ValueError(f"a {T * 1e3:.2f} ms frame leaves no treatment slot after the interrogation and round trip")
    return {"frame_period_s": T, "interrog_slot_s": ti, "rtt_budget_s": plan.rtt_budget_s, "treat_slot_s": slot}


def dose_seed(plan: Plan, n_locs: int) -> tuple:
    """Fires per location counted as already given, so the run stops at the chosen dose.

    full: none. stop_at_fires N: location i gets N // n_locs + (1 if i < N mod n_locs), so an
    every-frame arm stops exactly at fire N. match_run: each location gets what that run fired
    there (``phases/treat/frames`` fire and loc; this experiment's files or VPETS_motion_comp's).

    :param plan: plan
    :type plan: Plan
    :param n_locs: locations
    :type n_locs: int
    :returns: (seed counts (n_locs,), record for the run file)
    :rtype: tuple
    """
    ppl = plan.pulses_per_loc
    if plan.dose == "full":
        seed, rec = np.zeros(n_locs, np.int64), {"dose": "full", "fires": n_locs * ppl}
    elif plan.dose == "stop_at_fires":
        N = int(plan.stop_at_fires)
        give = N // n_locs + (np.arange(n_locs) < N % n_locs)
        if N < 1 or give.max() > ppl:
            raise ValueError(f"STOP_AT_FIRES {N}: 1 .. {n_locs * ppl}")
        seed, rec = (ppl - give).astype(np.int64), {"dose": "stop_at_fires", "fires": N}
    elif plan.dose == "match_run":
        _check_same_cube(plan, n_locs)
        fr = runfile.read_frames(plan.match_run)
        if not fr:
            raise ValueError(f"MATCH_RUN {plan.match_run}: no treatment frames")
        given = np.bincount(np.asarray(fr["loc"], np.int64)[np.asarray(fr["fire"], bool)], minlength=n_locs)
        if len(given) != n_locs or given.max() > ppl:
            raise ValueError(f"MATCH_RUN has {len(given)} locations (up to {given.max()} fires); this run {n_locs}, {ppl}")
        seed, rec = (ppl - given).astype(np.int64), {"dose": "match_run", "path": os.path.abspath(plan.match_run),
                                                     "fires": int(given.sum()), "fires_per_loc": given.tolist()}
    else:
        raise ValueError(f"DOSE {plan.dose!r}: full, stop_at_fires or match_run")
    if seed.min() >= ppl:
        raise ValueError(f"DOSE {plan.dose!r} leaves every location already full: nothing to give")
    return seed, rec


def _check_same_cube(plan: Plan, n_locs: int) -> None:
    """Refuse MATCH_RUN unless its cube is this run's: same prescription, cloud, overlap, shuffle seed
    and number of locations (location i must be the same phantom point in both). Reads this
    experiment's ``params["treat"]["plan"]`` or VPETS_motion_comp's ``params["treat"]["steering"]``."""
    import h5py
    with h5py.File(plan.match_run, "r") as f:
        p = json.loads(f.attrs.get("params", "{}")).get("treat", {})
    src = p.get("plan") or p.get("steering")
    if not src:
        raise ValueError(f"MATCH_RUN {plan.match_run}: no cube description in its params")
    seed_key = "cube_seed" if "cube_seed" in src else "seed"
    same = (np.allclose(src.get("cube_mm", np.nan), plan.cube_mm) and np.allclose(src.get("cloud_mm", np.nan), plan.cloud_mm)
            and np.isclose(src.get("overlap", np.nan), plan.overlap) and src.get(seed_key) == plan.cube_seed
            and src.get("random_order", True) is True)
    n_other = src.get("n_locs", (p.get("steering") or {}).get("n_locs"))
    if not same or (n_other is not None and int(n_other) != n_locs):
        raise ValueError(f"MATCH_RUN {plan.match_run}: another cube (cube/cloud/overlap/seed/locations differ): refused")


def check_charge_times(s, lay: ST.Layout, plan: Plan) -> dict:
    """The pressure model's charge time at every row of the table (module docstring), printed per
    partition, with the house limits applied.

    :param s: session (array connected)
    :type s: funcs.session.Session
    :param lay: the layout to upload
    :type lay: steering.Layout
    :param plan: plan
    :type plan: Plan
    :returns: ct_min_s, ct_max_s, window_s, per_partition [[min, median, max] s]
    :rtype: dict
    :raises RuntimeError: a refusal
    """
    r = s.t.preflightChargeTime(float(plan.pressure_mpa), float(s.ps_voltage_v), elements=None,
                                locs=np.asarray(lay.locs_m) * 1e3, search="all", verbose=False)
    ct = np.asarray(r["ct"], float)[0]                                                     # (n_rows,) s
    lo, hi = (float(v) for v in r["ct_window"])
    if not np.isfinite(ct).all():
        raise RuntimeError(f"{int((~np.isfinite(ct)).sum())} charge-time queries unanswered")
    per = [[float(c.min()), float(np.median(c)), float(c.max())] for c in ct.reshape(lay.K, lay.n_locs)]
    info = {"pressure_mpa": plan.pressure_mpa, "ps_voltage_v": s.ps_voltage_v, "ct_min_s": float(ct.min()),
            "ct_max_s": float(ct.max()), "window_s": [lo, hi], "per_partition": per}
    print(f"[ct] {plan.pressure_mpa:g} MPa at {s.ps_voltage_v:g} V, {len(ct)} rows; boards' window "
          f"[{lo * 1e6:.2f}, {hi * 1e6:.2f}) us", flush=True)
    for k, (a, m, b) in enumerate(per):
        print(f"[ct]   partition {k}: min {a * 1e6:.3f}  median {m * 1e6:.3f}  max {b * 1e6:.3f} us", flush=True)
    ct_max_us = info["ct_max_s"] * 1e6
    if not (lo <= info["ct_min_s"] and info["ct_max_s"] < hi):
        raise RuntimeError("charge times leave the boards' window: refused")
    if ct_max_us >= 3.0:
        raise RuntimeError(f"largest charge time {ct_max_us:.3f} us >= 3 us: always refused")
    if ct_max_us >= 2.0 and not s.allow_high_ct:
        raise RuntimeError(f"largest charge time {ct_max_us:.3f} us >= 2 us: needs ALLOW_HIGH_CT = True")
    return info


# ---- the host's per-frame decision -------------------------------------------------------------------
@dataclass(frozen=True)
class Stamp:
    """What one resume carries: one demo user flag and, optionally, the steering partition."""
    flag: int
    value: int
    partition: int | None = None

    def apply(self, feedback) -> None:
        """Stamp the pending resume (non-blocking; sukesChip utils/plotting/feedback.py).

        :param feedback: the plotter's ArrayFeedback
        :type feedback: histotripsy ArrayFeedback
        """
        feedback.setUserFlagOnResume(int(self.flag), int(self.value), is_demo_flag=True)
        if self.partition is not None:
            feedback.steerToPartition(int(self.partition))


STOP = Stamp(RUN_FLAG, 0)
FRAME_KEYS = ("host_t", "decide_t", "pls_n", "frame", "pass_idx", "loc", "dist", "valid", "nearest", "selected",
              "want", "fire", "slot", "partition", "flag", "flag_value", "count", "board_vals", "suspect", "fault",
              "stamp_idx_min", "stamp_idx_max", "stamp_count_min", "stamp_count_max", "stamp_present")


class Controller:
    """Frame result -> decision -> stamp, the dose count, and the frame log.

    ``on_frame`` runs where the boards' resume is owed: numpy on (n_boards, 10) values and one list
    append, nothing that waits on the array. Rows are whole tuples, appended once, so the main thread
    can read finished rows while frames arrive.

    :param plan: plan
    :type plan: Plan
    :param refs: the loaded references (threshold, energy)
    :type refs: vpets.References
    :param n_locs: N
    :type n_locs: int
    :param n_partitions: partitions uploaded (K for comp, 1 otherwise)
    :type n_partitions: int
    :param expected_boards: boards that must answer every frame
    :type expected_boards: ndarray
    :param seed_counts: fires counted as given (dose_seed), (N,)
    :type seed_counts: ndarray
    """

    def __init__(self, plan: Plan, refs: V.References, n_locs: int, n_partitions: int, expected_boards: np.ndarray,
                 seed_counts: np.ndarray) -> None:
        self.arm, self.rule = plan.arm, plan.rule
        self.thr, self.energy, self.K = refs.threshold, refs.energy, refs.K
        self.n_locs, self.n_part, self.ppl = int(n_locs), int(n_partitions), int(plan.pulses_per_loc)
        self.expected = np.asarray(expected_boards, int)
        self.max_gap_s = plan.max_frame_gap_s
        self.counts = np.asarray(seed_counts, np.int64).copy()                             # (N,)
        self.seed = self.counts.copy()
        self.rows: list = []
        self.suspect: set = set()
        self.fault_rows: list = []
        self.faults: list = []
        self.n_fired = 0
        self.done = False
        self.stop_reason = ""
        self.run_cleared = False
        self.t_first = self.t_done = np.nan
        self.max_gap_seen_s = 0.0
        self._last = None
        self._suspect_next = 0

    def stop_stamp(self) -> Stamp:
        """:returns: the stamp that ends the loop (RUN = 0)
        :rtype: Stamp
        """
        return STOP

    def request_stop(self, reason: str) -> None:
        """End the run at the next frame (RUN = 0, nothing fires).

        :param reason: stored in the summary
        :type reason: str
        """
        if not self.stop_reason and not self.done:
            self.stop_reason = reason

    def _fault(self, f: int, why: str) -> None:
        self.faults.append(why)
        self.fault_rows.append(f)
        self.suspect.update({f - 1, f})
        self._suspect_next = 1
        self.request_stop(why)

    def on_frame(self, host_t: float, pls_n: int, board_vals: np.ndarray, stamps: tuple, ops: np.ndarray) -> Stamp:
        """One interrogation's result -> the stamp for its resume (module docstring).

        :param host_t: arrival, perf_counter s
        :type host_t: float
        :param pls_n: host pulse counter
        :type pls_n: int
        :param board_vals: per-board f[], (n_boards, 10) float32
        :type board_vals: ndarray
        :param stamps: (stamp_loop_idx, stamp_count, stamp_flags), each (n_boards,), -1 = no header
        :type stamps: tuple
        :param ops: per-board host_data_ops (unused here)
        :type ops: ndarray
        :returns: stamp
        :rtype: Stamp
        """
        f = len(self.rows)
        loc = f % self.n_locs
        bv = np.asarray(board_vals, np.float32)
        idx, cnt, flg = (np.asarray(x, np.int64) for x in stamps)
        e = self.expected[self.expected < len(bv)]
        got = e[cnt[e] >= 0]
        smm = (int(idx[got].min()), int(idx[got].max()), int(cnt[got].min()), int(cnt[got].max())) if got.size \
            else (-1, -1, -1, -1)
        present = bool(got.size) and bool(np.all(flg[got] & STAMP_FLAG_PRESENT))
        if self._suspect_next:
            self.suspect.add(f)
            self._suspect_next = 0
        if not self.faults:
            if not got.size or not present or smm != (loc, loc, f + 1, f + 1):
                self._fault(f, f"frame {f}: board stamps idx {smm[:2]} count {smm[2:]} present {present}, "
                               f"want idx {loc} count {f + 1}: frame/location sync broken")
            elif f and host_t - self._last[0] > self.max_gap_s:
                self._fault(f, f"frame {f}: {host_t - self._last[0]:.3f} s since the previous result")
            elif f and np.array_equal(bv, self._last[1], equal_nan=True):
                self._fault(f, f"frame {f}: board values repeat frame {f - 1}: duplicated result")
        if f == 0:
            self.t_first = host_t
        else:
            self.max_gap_seen_s = max(self.max_gap_seen_s, host_t - self._last[0])
        self._last = (host_t, bv)
        d = V.board_distances(bv, self.K, self.expected)                                   # (K,) counts^2
        want, slot, nearest, selected = V.decide(self.arm, self.rule, d, self.thr, self.energy)
        part = -1
        if self.done or self.stop_reason:
            fire = False
            stamp = Stamp(FIRE_FLAG, 0) if self.run_cleared else STOP
            self.run_cleared = True
        else:
            fire = bool(want and slot >= 0 and self.counts[loc] < self.ppl)
            if fire:
                part = slot if self.n_part > 1 else 0
                self.counts[loc] += 1
                self.n_fired += 1
                if self.counts.min() >= self.ppl:
                    self.done, self.t_done = True, host_t
            stamp = Stamp(FIRE_FLAG, int(fire), part if fire else None)
        self.rows.append((host_t, time.perf_counter(), pls_n, f, f // self.n_locs, loc, d, bool(np.isfinite(d).all()),
                          nearest, selected, bool(want), fire, slot if fire else -1, part, stamp.flag, stamp.value,
                          int(self.counts[loc]), bv, False, False, *smm, present))
        return stamp

    def arrays(self, a: int, b: int) -> dict:
        """Rows a..b-1 as columns (FRAME_KEYS), with suspect / fault as known now.

        :param a: first row
        :type a: int
        :param b: end row
        :type b: int
        :returns: column -> (n, ...) array
        :rtype: dict
        """
        rows = self.rows[a:b]
        out = {}
        for j, key in enumerate(FRAME_KEYS):
            v = [r[j] for r in rows]
            if key == "dist":
                out[key] = np.asarray(v, float).reshape(-1, self.K)
            elif key == "board_vals":
                out[key] = np.asarray(v, np.float32).reshape((-1,) + (rows[0][j].shape if rows else (34, 10)))
            elif key in ("host_t", "decide_t"):
                out[key] = np.asarray(v, float)
            elif key in ("valid", "want", "fire", "suspect", "fault", "stamp_present"):
                out[key] = np.asarray(v, bool)
            else:
                out[key] = np.asarray(v, np.int64)
        out["suspect"] = np.isin(np.arange(a, a + len(rows)), list(self.suspect))
        out["fault"] = np.isin(np.arange(a, a + len(rows)), self.fault_rows)
        return out

    def summary(self) -> dict:
        """:returns: dose, time and fault summary (JSON-able)
        :rtype: dict
        """
        n = len(self.rows)
        sel = np.asarray([r[9] for r in self.rows], int)
        return {"arm": self.arm, "rule": self.rule, "frames": n, "fires": int(self.n_fired),
                "fire_fraction": float(self.n_fired / n) if n else None, "dose_complete": bool(self.done),
                "treatment_time_s": float(self.t_done - self.t_first) if self.done else None,
                "stop_reason": self.stop_reason or ("dose complete" if self.done else ""),
                "count_min": int(self.counts.min()), "count_max": int(self.counts.max()),
                "seed_fires": int(self.seed.sum()), "pulses_per_loc": self.ppl, "n_locs": self.n_locs,
                "selected_hist": np.bincount(sel[sel >= 0], minlength=self.K).tolist() if n else [],
                "faults": list(self.faults), "suspect_frames": len(self.suspect), "max_gap_s": self.max_gap_seen_s}


# ---- command trees -----------------------------------------------------------------------------------
def build_capture(t, name: str, ev: V.Interrogation, n_pls: int, prf_hz: float) -> None:
    """``n_pls`` interrogation pulses at ``prf_hz``, kept on the boards, sent when the loop ends.

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param name: command name
    :type name: str
    :param ev: interrogation pulse
    :type ev: vpets.Interrogation
    :param n_pls: pulses
    :type n_pls: int
    :param prf_hz: Hz
    :type prf_hz: float
    """
    with t.startLoop(name=name, endVal=int(n_pls)) as lp:
        with lp.beginSyncCmd(name=f"{name}__pulse") as s:
            ev.emit(s, transfer_data="after_loop")
            s.set_prf(prf_hz)


def build_load(t, name: str, ev: V.Interrogation, prf_hz: float) -> None:
    """One realtime interrogation the host must answer; its callback loads the slots (Recorder).

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param name: command name
    :type name: str
    :param ev: interrogation pulse
    :type ev: vpets.Interrogation
    :param prf_hz: Hz (sets the sync's length)
    :type prf_hz: float
    """
    with t.startLoop(name=name, endVal=1) as lp:
        with lp.beginSyncCmd(name=f"{name}__pulse") as s:
            ev.emit(s, transfer_data="now", host_data_ops=HOST_OP_LOAD)
            s.set_prf(prf_hz)


def build_treatment(t, name: str, ev: V.Interrogation, n_locs: int, fb: dict, pressure_mpa: float, max_passes: int,
                    readback_elements: tuple = ()) -> str:
    """The frame loop of the module docstring. Partitions must already be uploaded and the boards
    told the supply voltage. ``readback_elements`` (bench only) adds a 2-sample after_loop receive
    on those elements to every fire, whose record says which table row the board fired.

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param name: command name
    :type name: str
    :param ev: interrogation pulse
    :type ev: vpets.Interrogation
    :param n_locs: N, the location loop's endVal
    :type n_locs: int
    :param fb: frame_budget()
    :type fb: dict
    :param pressure_mpa: treatment pressure, MPa
    :type pressure_mpa: float
    :param max_passes: while-loop cap, passes over the cube
    :type max_passes: int
    :param readback_elements: one element per board, or () for none
    :type readback_elements: tuple
    :returns: the location loop's name
    :rtype: str
    """
    import inspect
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    from histotripsy.utils.domain.commands import BlockBuilderMixin
    params = inspect.signature(BlockBuilderMixin.beginSyncCmd).parameters
    if "clear_user_flag_after" not in params or "stamp_loop" not in params:
        raise RuntimeError("the imported sukesChip cannot build one-shot FIRE / board stamps; nothing was built")
    if not getattr(t, "voltageSet", 0):
        raise RuntimeError("the boards were not told the supply voltage: fireAt(pressure=) would be refused")
    run_raw, fire_raw = USER_FLAG_DEMO_BASE + RUN_FLAG, USER_FLAG_DEMO_BASE + FIRE_FLAG
    loc = f"{name}_loc"
    with t.startLoop(name=name, endVal=1) as top:
        keep = t.condUserFlagIsSet(flag_num=run_raw, init_flag_on_loop_entry=1)
        with top.beginWhileLoop(name=f"{name}_passes", conds=keep, maxIters=int(max_passes)) as passes:
            with passes.startLoop(name=loc, endVal=int(n_locs)) as locs:
                with locs.beginSyncCmd(name=f"{name}__interrogation", allow_bg_rcv_ops=0, stamp_loop=loc) as s:
                    ev.emit(s, transfer_data="now", ch_data_ops=CH_OPS, board_data_ops=BOARD_OPS,
                            return_data_type="ch_vals,board_val", host_data_ops=HOST_OP_FRAME)
                    s.at_sec(fb["interrog_slot_s"])
                fire = t.condAnd(t.condUserFlagIsSet(flag_num=fire_raw), t.condUserFlagIsSet(flag_num=run_raw))
                with locs.beginIf(name=f"{name}_if_fire", conds=fire) as br:
                    with br.beginSyncCmd(name=f"{name}__fire", allow_bg_rcv_ops=0, clear_user_flag_after=fire_raw) as s:
                        s.at_usec(0)
                        s.fireAt(loc=loc, pressure=float(pressure_mpa), elements=np.arange(t.nEls, dtype=int))
                        if readback_elements:
                            s.at_sec(50e-6)
                            s.beginDataAcq(reclen=2, sampling_freq=ev.fs_hz, gain=ev.gain_db,
                                           elements=list(map(int, readback_elements)), transfer_data="after_loop",
                                           loop_id=name)
                        s.at_sec(fb["treat_slot_s"])
                with locs.beginElse(name=f"{name}_else_idle") as br:
                    with br.beginSyncCmd(name=f"{name}__idle", allow_bg_rcv_ops=0) as s:
                        s.at_sec(fb["treat_slot_s"])
    return loc


# ---- the procedure -----------------------------------------------------------------------------------
def _open_figure(path: str) -> None:
    """Show a saved PNG in the system viewer (not through Qt: the Transducer owns the Qt app)."""
    if sys.platform == "darwin":
        subprocess.run(["open", path], check=False)


def _capture(s, rf: runfile.RunFile, plan: Plan) -> dict:
    """Arm breathes, the boards keep every interrogation; returns the records and their times."""
    ev = plan.interrogation
    tr = plan.breath.trajectory(plan.capture_breaths, plan.capture_seed)
    n_pls = int(math.ceil(tr.duration_s * plan.capture_prf_hz))
    if n_pls * (2 * ev.n_samples + PREAMBLE_B) > BOARD_BUFFER_B:
        raise ValueError(f"{n_pls} captured pulses do not fit one board buffer")
    name = s.name("capture")
    build_capture(s.t, name, ev, n_pls, plan.capture_prf_hz)
    ask_word(f"Capture: {plan.capture_breaths} breaths, {tr.duration_s:.0f} s of arm motion, {n_pls} interrogation "
             f"pulses at {plan.capture_prf_hz:g} Hz.", "go")
    t0 = time.perf_counter()
    time.sleep(plan.settle_s)
    rf.phase("capture", "capture", tr, s.arm.frames.tcp_from_array(tr.p, tr.R),
             settle={"settle_s": plan.settle_s, "t0": t0, "t1": time.perf_counter()})
    rec = s.rec
    rec.reset(elements=s.channels["element"], n_samples=ev.n_samples)
    s.supply_on("the capture (interrogation pulses only)")
    try:
        s.arm.start(tr)
        h0 = time.perf_counter()
        s.run_command(name, done=lambda: rec.n_bulk >= n_pls and not rec.pages[-1]["more"], poll=s.arm.poll,
                      timeout_s=tr.duration_s * 2 + 120)
        h1 = time.perf_counter()
    finally:
        s.supply_off()
    res = s.arm.wait()
    rf.set_phase_json("capture", "stream_result", res)
    wfs = np.concatenate([p["wfs"] for p in rec.pages])[:n_pls, :, :ev.n_samples]          # (n_pls, n_ch, n_sample)
    bt = np.concatenate([p["board_t"] for p in rec.pages])[:n_pls]                         # (n_pls, n_ch) s
    t_s = V.pulse_times(bt)                                                                # (n_pls,) s
    rf.write("phases/capture/wfs", {"interrogation": wfs})
    rf.write("phases/capture", {"board_t": bt, "t_s": t_s},
             {"n_pls": n_pls, "host_t_before": h0, "host_t_after": h1, "prf_hz": plan.capture_prf_hz})
    print(f"[capture] {len(wfs)} pulses x {wfs.shape[1]} channels", flush=True)
    return {"wfs": wfs, "t_s": t_s}


def run(s, plan: Plan, reference_only: bool = False) -> str:
    """One treatment (module docstring and README.md): capture, choose, then, unless
    ``reference_only``, load and treat. One run file; every refusal before the treatment fires nothing.

    :param s: session with the arm and the array
    :type s: funcs.session.Session
    :param plan: plan
    :type plan: Plan
    :param reference_only: stop after the references are chosen, shown and saved
    :type reference_only: bool
    :returns: run-file path
    :rtype: str
    """
    V.check_arm_rule(plan.arm, plan.rule)
    plan.interrogation.check()
    if not 0 < plan.pressure_mpa <= plan.pressure_max_mpa:
        raise ValueError(f"P_TREAT_MPA {plan.pressure_mpa} outside (0, {plan.pressure_max_mpa}]")
    if not s.arm.at_home():
        raise RuntimeError("arm is not at home: arm.return_home(s.arm) first")
    if s.hot and not reference_only:
        ok = oneshot_confirmed_today(s)
        if not ok["confirmed"]:
            raise RuntimeError(f"HOT treatment refused: no confirmed one-shot record today ({ok['reason']})")
    fb = frame_budget(plan)
    cube = ST.cube_locs(plan.cube_mm, plan.cloud_mm, plan.overlap, plan.cube_seed)          # (N, 3) m
    seed, dose = dose_seed(plan, len(cube))
    left = int((plan.pulses_per_loc - seed).clip(0).sum())                                 # fires still to give
    expect_s = left / (plan.frame_prf_hz * plan.duty_guess[plan.arm])
    n_breaths = max(1, math.ceil(expect_s * plan.time_margin / plan.breath.period_s))
    tr = plan.breath.trajectory(n_breaths, plan.treat_seed)
    tr_cap = plan.breath.trajectory(plan.capture_breaths, plan.capture_seed)
    for path in (tr_cap, tr):                                                              # both paths, before anything moves
        validate_trajectory(path, s.arm.frames, s.arm.env)
    kind = "refs" if reference_only else "treat"
    params = {"site": s.site, "mode": s.mode, "calibration": s.cal_path, "reference_only": reference_only,
              "plan": {**{k: v for k, v in dataclasses.asdict(plan).items() if k not in ("breath", "interrogation")},
                       "breath": dataclasses.asdict(plan.breath), "interrogation": dataclasses.asdict(plan.interrogation)},
              "frame_budget": fb, "dose": dose, "ps_voltage_v": s.ps_voltage_v, "ps_current_a": s.ps_current_a,
              "flags": {"run": RUN_FLAG, "fire": FIRE_FLAG, "one_shot_fire": True, "stamp": True},
              "expected_boards": sorted(set(int(b) for b in s.channels["board"]))}
    stem = f"{kind}_{s.site}" + ("" if reference_only else f"_{plan.arm}")
    rf = runfile.RunFile(runfile.new_path(s.save_dir, stem), kind, {"treat": params}, s.cal,
                         {k: s.channels[k] for k in ("element", "xyz_m", "board")})
    print(f"[run file] {rf.path}", flush=True)
    i0 = s.arm.plog.n_rows()
    st = {"ctrl": None}

    def flush_frames() -> None:
        """Append the rows the file does not have yet, as one block (RunFile.append_rows)."""
        c = st["ctrl"]
        n, n_file = len(c.rows), rf.n_rows(FRAMES)
        if n > n_file:
            rf.append_rows(FRAMES, c.arrays(n_file, n))

    def finish(aborted: bool, reason: str) -> None:
        """Supply off, frames, summary, arm log, close. Also run by Session.close on any exit; safe to
        call again after an interrupted call (it resumes from what the file holds)."""
        s.supply_off()
        if rf.closed:
            s.finish_run = None
            return
        try:
            c = st["ctrl"]
            if c is not None:
                n = len(c.rows)
                flush_frames()
                if n:
                    full = c.arrays(0, n)
                    rf.replace_column(FRAMES, "suspect", full["suspect"])
                    rf.replace_column(FRAMES, "fault", full["fault"])
                rf.set_json("summary", c.summary())
            from funcs.arm import packet_report
            log = s.arm.plog.since(i0)
            rf.write_arm_log(log, s.arm.frames, packet_report(log))
        finally:
            rf.close(aborted, reason)
            s.finish_run = None
            print(f"[run file] closed{' (aborted: ' + reason + ')' if aborted else ''}: {rf.path}", flush=True)

    s.finish_run = finish
    try:
        # 1. capture
        cap = _capture(s, rf, plan)
        # 2. choose the references on the host
        print("[refs] choosing references...", flush=True)
        try:
            refs = V.choose_references(cap["wfs"], cap["t_s"], plan.K, plan.k_thr, plan.k_thr_motion)
        except ValueError as exc:
            if s.hot:
                raise
            print(f"[COLD] no references in a capture of noise ({exc}); using vpets.cold_references", flush=True)
            refs = V.cold_references(cap["wfs"], plan.K)
        V.set_targets(refs, plan.targets, plan.breath)
        rf.write("phases/capture/references",
                 {"index": refs.index, "wf": refs.wf, "threshold": refs.threshold, "energy": refs.energy,
                  "phase": refs.phase, "bin_centre": refs.bin_centre, "n_members": refs.n_members,
                  "target_A_m": refs.target_A_m, "d_rest": refs.d_rest, "in_motion": refs.in_motion,
                  "pulse_phase": refs.pulse_phase},
                 {"k_thr": plan.k_thr, "k_thr_motion": plan.k_thr_motion, "rest_split": refs.rest_split,
                  "n_excursions": refs.n_excursions, "targets_source": refs.targets_source})
        V.print_table(refs)
        fig = V.reference_figure(refs, cap["t_s"], os.path.basename(rf.path))
        png = runfile.save_figure(fig, rf.path[:-3] + "_refs.png")
        plt.close(fig)
        print(f"[refs] figure {png}", flush=True)
        _open_figure(png)
        if reference_only:
            finish(False, "")
            return rf.path
        # 3. steering table and charge times (host side; nothing sent yet)
        n_part = refs.K if plan.arm == "comp" else 1
        lay = ST.partition_layout(refs.target_A_m[:n_part], cube, plan.max_steer_mm)
        ct = check_charge_times(s, lay, plan)
        if ct["ct_max_s"] + INTERCOMMAND_FIRE_S > fb["treat_slot_s"]:
            raise RuntimeError("the treatment slot is shorter than the largest charge time + the client's overhead")
        expected = np.asarray(params["expected_boards"])
        ctrl = Controller(plan, refs, lay.n_locs, n_part, expected, seed)
        n_frames = int(tr.duration_s * plan.frame_prf_hz) + lay.n_locs
        max_passes = math.ceil(n_frames / lay.n_locs)
        rf.set_json("params", {"treat": {**params, "steering": lay.describe(), "treat_ct": ct,
                                         "treat_breaths": n_breaths, "max_passes": max_passes}})
        print(f"[plan] {plan.arm} / {plan.rule}: {lay.K} partition(s) x {lay.n_locs} locations, {left} fires to give "
              f"at {plan.pressure_mpa:g} MPa; ~{expect_s:.0f} s expected; arm path {n_breaths} breaths "
              f"({tr.duration_s:.0f} s); frame {fb['frame_period_s'] * 1e3:.1f} ms", flush=True)
        ask_word("Treat with these references and charge times?", "go")
        # 4. upload, build, load the references by index
        ST.upload(s.t, lay)
        name_load, name_treat = s.name("load"), s.name("treat")
        build_load(s.t, name_load, plan.interrogation, plan.capture_prf_hz)
        build_treatment(s.t, name_treat, plan.interrogation, lay.n_locs, fb, plan.pressure_mpa, max_passes)
        s.rec.reset(load=list(refs.index), n_samples=plan.interrogation.n_samples)
        s.run_command(name_load, done=lambda: s.rec.loaded, timeout_s=30.0)
        print(f"[load] slots 0..{refs.K - 1} <- captured pulses {refs.index.tolist()}", flush=True)
        # 5. treat
        t0 = time.perf_counter()
        time.sleep(plan.settle_s)
        rf.phase("treat", "treat", tr, s.arm.frames.tcp_from_array(tr.p, tr.R),
                 settle={"settle_s": plan.settle_s, "t0": t0, "t1": time.perf_counter()})
        st["ctrl"] = ctrl
        s.t.setUserFlag(FIRE_FLAG, 0, is_demo_flag=True)                                   # nothing armed before frame 0
        s.rec.reset(controller=ctrl)
        last = {"flush": time.perf_counter(), "exec": np.nan}

        def poll() -> None:
            now = time.perf_counter()
            if ctrl.done or ctrl.stop_reason:
                s.supply_off()                                                             # nothing more fires: off now
                if not s.arm.stopping_at_home:
                    s.arm.request_stop_at_home()                                           # stop the arm at the next dwell
            elif ctrl.rows and now - ctrl.rows[-1][0] > plan.max_frame_gap_s or \
                    not ctrl.rows and now - last["exec"] > FIRST_RESULT_S:
                s.supply_off()                                                             # no result: the boards may be stuck
                ctrl.request_stop(f"no frame result for {plan.max_frame_gap_s:g} s")
                raise RuntimeError(f"no frame result for more than {plan.max_frame_gap_s:g} s: run stopped")
            s.arm.poll()
            if s.arm.worker is not None and not s.arm.worker.alive() and not ctrl.done:
                ctrl.request_stop("arm path ended before the dose")
            if now - last["flush"] >= 1.0:
                flush_frames()
                last["flush"] = now

        s.supply_on(f"the treatment ({plan.pressure_mpa:g} MPa, largest ct {ct['ct_max_s'] * 1e6:.2f} us)")
        try:
            s.arm.start(tr)
            last["exec"] = time.perf_counter()
            s.run_command(name_treat, poll=poll, timeout_s=tr.duration_s + 120,
                          on_error=lambda: ctrl.request_stop("aborted"))                   # before the abort's pump
        finally:
            s.supply_off()
        s.arm.request_stop_at_home()
        res = s.arm.wait()
        rf.set_phase_json("treat", "stream_result", res)
        if s.rec.controller_errors:
            ctrl.faults.append(f"controller errors: {s.rec.controller_errors[:3]}")
        sm = ctrl.summary()
        print(json.dumps(sm, indent=1, default=str), flush=True)
        finish(False, "")                                                                  # dose and stop reason: summary
        return rf.path
    except BaseException as exc:
        s.supply_off()
        if st["ctrl"] is not None:
            st["ctrl"].request_stop(f"{type(exc).__name__}")
        s.abort_command()
        s.arm.halt()
        finish(True, f"{type(exc).__name__}: {exc}")
        raise
