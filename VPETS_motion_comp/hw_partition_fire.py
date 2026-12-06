"""Hardware test: treatment pulses over the cube while the host steps through steering partitions.

Empty water tank, no arm. N_PARTITIONS partitions of the 1 cm cube (steering.cube_locs(), N
locations centred on the geometric focus); partition k is the cube shifted by k x
PARTITION_STEP_MM, uploaded as one table of K x N rows (steering.upload, variant "partition"). A
loop-steered fire reads row ``counter + mem_idx0 + active_partition x N`` (SC client
program_execution_handler.h:1092, :1146; steering.py), so the location advances with the loop
counter and a partition switch moves only the offset.

Per frame (VPETS_RATE_HZ), one interrogation (array_io.interrogation_event(), ch op 3 / board op 8:
the K distances to the slots loaded at the start, with the board stamp), the boards' hold for the
host's resume, then PULSES_PER_FRAME treatment pulses at PRF_TREAT_HZ, all elements, each one
location further through the cube. The resume carries RUN = 1 and the partition for the frame's
pulses, chosen by the host's frame timer (frame f: (f // frames_per_partition) mod K, so
PARTITION_DWELL_S per partition, N_CYCLES cycles); the distances are logged and never gate.
After n_frames frames the next resume writes RUN = 0 and nothing more fires.

Program (PartitionFireProgram.build)::

    loop name (1)
      while RUN (set on entry), at most max_passes
        for s_loop in 0..N-1                                         N % PULSES_PER_FRAME == 0
          if s_loop % P == 0 and RUN                                 (condNotModulo)
            sync "interrogation" (interrog_slot_s[, stamp_loop]): pulse, ops 3 / 8, host op FRAME
          if s_loop % P == 0 and RUN
            sync "first" (T - X): fireAt(loc=s_loop, pressure) at 0
          elif RUN
            sync "rest" (T): fireAt(loc=s_loop, pressure) at X
          else
            sync "idle" (T)

with T = 1 / PRF_TREAT_HZ and X = interrog_slot_s + HOST_RTT_BUDGET_S. The fires inside "rest"
slots wait X, and "first" is shorter by X, so the interrogation and the host's round trip sit in
the gap before each frame's first pulse: the spacing is T between every pair of pulses, except
that gap, which is T + (round trip - HOST_RTT_BUDGET_S). The boards' per-command overhead (58 us,
80 us with a receive) runs inside the commanded period of any command longer than it (SC
utils/domain/estimate.py:59-79), so it adds nothing to the 10 ms slots. The client's conditions
have no "counter % P == value" for value != 0 (SC client program_execution_handler.h u32RelationalOp_f), so the frame
is keyed to its first pulse rather than its last. The location loop's endVal is N exactly (a longer
loop reads into the next partition; the backend refuses it); its counter advances on every pulse,
so pulse p is location p mod N whatever the partition, and N must be a multiple of P so the
frames tile every pass.

Only RUN is written (no FIRE): every frame fires, so the one-shot FIRE of treat.py has nothing to
clear. The resume-replay hazard (common/mref.py docstring) therefore fires a replayed frame at
the previous frame's partition (visible in the readback), and a late STOP resume lets one more
frame fire (P extra pulses); max_passes bounds the run either way. A gap over MAX_FRAME_GAP_S or
a stamp that disagrees with the host is logged as a fault and does not stop the run.

Treatment amplitude is P_TREAT_MPA: every treatment pulse is ``fireAt(loc=s_loop,
pressure=P_TREAT_MPA)``, so each board sets the charge time per location from its pressure model,
the supply voltage it was told, and the cached steering-loss sum of the row it fires (partition
offset included: SC client program_execution_handler.h:1144-1160, ct_from_loss_sum). The boards
refuse such a fire when it is BUILT unless setPowerSupplyVoltage reached them after
connectToFpgas (SC server/arrayServer.py:2676-2727, voltageSet), so every --array run informs the
boards of --ps-voltage before the build (below). Before the build the host also queries the same
model (check_treat_ct: Transducer.preflightChargeTime, board 0, no supply needed) at every location
of every partition, prints min / median / max per partition, stores them in the json, and applies
the house limits to the LARGEST: >= 2 us needs --allow-high-ct, >= 3 us is always refused, outside
the boards' window is refused. The query and the boards are the same model, but what the boards
actually used per pulse is not read back.

Supply, per mode (treatment_script CLAUDE.md 2.1: ask first, every run):

- ``--power-supply`` (needs --array, --ps-voltage, --ps-current): array_io.TransducerSource.connect
  connects the supply, disables its output, sets V and A (which also tells the boards V); the
  program is built; the operator types ENABLE; the output is on for the capture and for the
  firing, off after each.
- cold rehearsal, --array without --power-supply (needs --ps-voltage; --ps-current optional): the
  operator types COLD_SUPPLY_WORD at a prompt listing the calls, then cold_supply connects to the
  supply, reads its output state (OUTP:STAT?) and refuses unless it reads off, disables the output
  anyway, sets V (and A if given). enablePowerSupplyOutput is never called, so the array cannot
  transmit; the same program is built and run.
- ``--query-ct`` (needs --array and --ps-voltage, never --power-supply): no supply call; prints
  the check and exits.

Dummy references: N_CAPTURE interrogation pulses are captured (after_loop) and K distinct ones,
spread over the capture, are loaded into slots 0..K-1 (mref.build_capture_program; as
hw_loop.cold_match, without thresholds). Nothing is judged on the distances.

Steering readback (on unless --no-steer-readback; common/mref.py docstring): every treatment
pulse also records, on one element per board, the table row and location that board fired at.
Every pulse fires, so the fire pattern cannot place records (treat.readback_match); they are
placed by order instead: a board's j-th record is pulse j when the board returned exactly as many
records as the host commanded pulses. When every board that returned records has exactly P more,
the cause is one extra frame after the stop (a late STOP resume, above): its pulses come last, so
the first n records are still pulses 0..n-1 and are judged. Any other count is "not judged",
with the cause named. readback_report then says, per pulse, whether a strict majority of the
judged boards fired row partition x N + location, and, at each partition switch, whether all P
pulses of the switch frame were fired at the new partition by that majority.

Writes ``hw_partition_fire_<HHMMSS>.json`` (parameters, the per-frame host log, the charge time,
the report; written also when the process exits from inside the Transducer, runfile.ExitRecord)
and ``.npz`` (frame table with board values, readback rows), both created exclusively.

    ~/.venvs/vpets_in_vitro/bin/python hw_partition_fire.py --out-dir /abs/dir --channels 16
    ~/.venvs/vpets_in_vitro/bin/python hw_partition_fire.py --array --query-ct --ps-voltage <V>
    ~/.venvs/vpets_in_vitro/bin/python hw_partition_fire.py --array --ps-voltage <V> [--ps-current <A>] \\
        --out-dir /abs/dir
    ~/.venvs/vpets_in_vitro/bin/python hw_partition_fire.py --array --power-supply --ps-voltage <V> \\
        --ps-current <A> --out-dir /abs/dir

The first is the synthetic dry run (emulated boards, SYN_CT_CHECK_S stands in for the largest
charge time); the second prints the charge-time check and exits; the third is the cold rehearsal
(supply connected and set, output never enabled); the last fires (ENABLE typed after the check is
printed). Add --allow-high-ct when the largest printed charge time is 2-3 us.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

import steering
import treat
from common import array_io, config as C, mref, runfile, session
from common import vpets as V

EXPERIMENT          = "hw_partition_fire"

# ---- steering partitions
N_PARTITIONS        = 8                                   # partitions; also the dummy reference slots
PARTITION_STEP_MM   = (0.125, 0.125, 0.0)                 # mm, partition k = cube + k x this
PARTITION_DWELL_S   = 1.0                                 # s, each partition active this long (host frame timer)
N_CYCLES            = 3                                   # cycles through partitions 0..K-1

# ---- treatment pulses
P_TREAT_MPA         = 35.0                                # MPa, focal pressure of every treatment pulse
PRF_TREAT_HZ        = 100.0                               # Hz, treatment pulse rate
TREAT_ELEMENTS      = tuple(range(C.N_ELEMENTS))          # every element

# ---- VPETS interrogation
VPETS_RATE_HZ       = 20.0                                # Hz, one interrogation per PRF_TREAT_HZ / this pulses
HOST_RTT_BUDGET_S   = 4.5e-3                              # s, round trip budgeted before a frame's first pulse (board to board)
                                                          #   (cold run 2026-12-06: that gap ran 1.5 ms over a 3.0 ms budget)
N_CAPTURE           = 50                                  # interrogation pulses captured for the dummy references
CAPTURE_PRF_HZ      = 50.0                                # Hz, capture pulse rate
MAX_FRAME_GAP_S     = treat.MAX_FRAME_GAP_S               # s, longer between results: logged as a fault, never stops

# ---- charge-time check and supply
CT_QUERY_SEARCH     = "all"                               # preflightChargeTime: every location of every partition
SYN_CT_CHECK_S      = 1.3e-6                              # s, synthetic only: stands in for the largest queried ct
                                                          #   (1.18-1.47 us measured at 65 V, 2026-12-06)
COLD_SUPPLY_WORD    = "COLD"                              # typed before the cold rehearsal's supply calls

FRAME_KEYS = ("host_t", "decide_t", "pls_n", "frame", "run", "partition", "loc0", "dist", "valid",
              "stamp_idx_min", "stamp_idx_max", "stamp_count_min", "stamp_count_max", "stamp_present", "stamp_ok",
              "fault")


# ---- schedule ------------------------------------------------------------------------------------
def _ratio(a: float, b: float, what: str) -> int:
    """:param a: numerator
    :type a: float
    :param b: denominator
    :type b: float
    :param what: name in the error
    :type what: str
    :returns: a / b, refused unless a positive integer
    :rtype: int
    """
    r = a / b
    if r < 1 or abs(r - round(r)) > 1e-9:
        raise ValueError(f"{what} = {a:g} / {b:g} = {r:g} is not a positive integer")
    return int(round(r))


def schedule() -> dict:
    """The run's counts from the module constants (read at call time, so a test can shorten them).

    :returns: K, pulses_per_frame P, frames_per_partition, n_frames, n_pulses (P x n_frames),
        pulse_period_s, frame_period_s (nominal, P x pulse period)
    :rtype: dict
    """
    P = _ratio(PRF_TREAT_HZ, VPETS_RATE_HZ, "pulses per frame")
    fpp = _ratio(PARTITION_DWELL_S * VPETS_RATE_HZ, 1.0, "frames per partition")
    n_frames = int(N_CYCLES) * int(N_PARTITIONS) * fpp
    return {"K": int(N_PARTITIONS), "pulses_per_frame": P, "frames_per_partition": fpp, "n_frames": n_frames,
            "n_pulses": n_frames * P, "pulse_period_s": 1.0 / PRF_TREAT_HZ, "frame_period_s": P / PRF_TREAT_HZ}


def partition_of_frame(f: np.ndarray | int, frames_per_partition: int, K: int) -> np.ndarray | int:
    """:param f: frame index (or array of them)
    :type f: int or ndarray
    :param frames_per_partition: frames each partition stays active
    :type frames_per_partition: int
    :param K: partitions
    :type K: int
    :returns: the partition frame f's resume writes, (f // frames_per_partition) mod K
    :rtype: int or ndarray
    """
    out = (np.asarray(f, np.int64) // int(frames_per_partition)) % int(K)
    return out if np.ndim(f) else int(out)


def expected_rows(n_pulses: int, n_locs: int, pulses_per_frame: int, frames_per_partition: int,
                  K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The table row each pulse should fire from.

    :param n_pulses: pulses
    :type n_pulses: int
    :param n_locs: N, locations per partition
    :type n_locs: int
    :param pulses_per_frame: P
    :type pulses_per_frame: int
    :param frames_per_partition: frames per partition
    :type frames_per_partition: int
    :param K: partitions
    :type K: int
    :returns: partition (n,), location p mod N (n,), row partition x N + location (n,)
    :rtype: tuple
    """
    p = np.arange(int(n_pulses))
    part = partition_of_frame(p // int(pulses_per_frame), frames_per_partition, K)
    loc = p % int(n_locs)
    return part, loc, part * int(n_locs) + loc


def partition_layout(K: int | None = None, cube_m: np.ndarray | None = None) -> steering.Layout:
    """:param K: partitions (None: N_PARTITIONS)
    :type K: int or None
    :param cube_m: cube locations, (N, 3) m (None: steering.cube_locs())
    :type cube_m: ndarray or None
    :returns: variant "partition" layout, partition k = cube + k x PARTITION_STEP_MM
    :rtype: steering.Layout
    """
    K = int(N_PARTITIONS if K is None else K)
    targets_m = np.arange(K)[:, None] * np.asarray(PARTITION_STEP_MM, float)[None] * 1e-3      # (K, 3) m
    return steering.layout("partition", targets_m, targets_m[0], cube_m)


# ---- charge-time check ------------------------------------------------------------------------------
def check_treat_ct(t, locs_m: np.ndarray, n_locs: int, pressure_mpa: float, ps_voltage: float,
                   elements: tuple = TREAT_ELEMENTS) -> dict:
    """The charge times the boards' pressure model gives ``pressure_mpa`` at ``ps_voltage``, queried
    on the host at every location (Transducer.preflightChargeTime, board 0, no supply needed). A
    CHECK only: the pulses fire with ``pressure=`` and the boards pick their own ct per location
    (module docstring). The house limits are applied to ct_max_s by PartitionFireProgram.validate.

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param locs_m: the partition table, (K x N, 3) m
    :type locs_m: ndarray
    :param n_locs: N, locations per partition
    :type n_locs: int
    :param pressure_mpa: focal pressure, MPa
    :type pressure_mpa: float
    :param ps_voltage: supply voltage the run will use, V
    :type ps_voltage: float
    :param elements: firing elements
    :type elements: tuple of int
    :returns: ct_max_s, ct_min_s, per_partition [{partition, min_s, median_s, max_s}], window_s
        (sukesChip's [min, soft cap) from the boards), pressure_mpa, ps_voltage, n_queried, search
    :rtype: dict
    :raises RuntimeError: a location went unanswered, or any queried ct is outside the boards' window
    """
    els = None if set(map(int, elements)) == set(range(int(t.nEls))) else [int(e) for e in elements]
    r = t.preflightChargeTime(float(pressure_mpa), float(ps_voltage), elements=els,
                              locs=np.asarray(locs_m, float) * 1e3, search=CT_QUERY_SEARCH, verbose=False)
    ct = np.asarray(r["ct"], float)[0]                                                    # (n_query,) s
    q = np.asarray(r["query_idx"], int)                                                   # (n_query,)
    if not np.all(np.isfinite(ct)):
        raise RuntimeError(f"{int((~np.isfinite(ct)).sum())} of {len(ct)} charge-time queries unanswered")
    lo, hi = (float(v) for v in r["ct_window"])
    per = []
    for k in np.unique(q // int(n_locs)):
        c = ct[q // int(n_locs) == k]
        per.append({"partition": int(k), "min_s": float(c.min()), "median_s": float(np.median(c)),
                    "max_s": float(c.max())})
    out = {"ct_max_s": float(ct.max()), "ct_min_s": float(ct.min()), "per_partition": per, "window_s": [lo, hi],
           "pressure_mpa": float(pressure_mpa), "ps_voltage": float(ps_voltage), "n_queried": int(len(ct)),
           "search": CT_QUERY_SEARCH, "source": "preflightChargeTime"}
    if not (lo <= out["ct_min_s"] and out["ct_max_s"] < hi):
        raise RuntimeError(f"charge times {out['ct_min_s'] * 1e6:.3f}-{out['ct_max_s'] * 1e6:.3f} us for "
                           f"{pressure_mpa:g} MPa at {ps_voltage:g} V leave the boards' window "
                           f"[{lo * 1e6:.2f}, {hi * 1e6:.2f}) us")
    return out


def ct_verdict(ct_s: float) -> str:
    """:param ct_s: charge time, s
    :type ct_s: float
    :returns: what the house limits say about it (config.CT_PERMISSION_S / CT_REFUSE_S)
    :rtype: str
    """
    if ct_s >= C.CT_REFUSE_S:
        return f">= {C.CT_REFUSE_S * 1e6:g} us: always refused"
    if ct_s >= C.CT_PERMISSION_S:
        return f">= {C.CT_PERMISSION_S * 1e6:g} us: needs --allow-high-ct"
    return f"< {C.CT_PERMISSION_S * 1e6:g} us: within the default limit"


def print_ct(info: dict) -> None:
    """Print check_treat_ct's result, per partition and the largest.

    :param info: check_treat_ct output
    :type info: dict
    :rtype: None
    """
    print(f"[ct] {info['pressure_mpa']:g} MPa at {info['ps_voltage']:g} V, {info['n_queried']} locations "
          f"({info['source']}, search={info['search']}); boards' window [{info['window_s'][0] * 1e6:.2f}, "
          f"{info['window_s'][1] * 1e6:.2f}) us", flush=True)
    for p in info["per_partition"]:
        print(f"[ct]   partition {p['partition']}: min {p['min_s'] * 1e6:.3f}  median {p['median_s'] * 1e6:.3f}  "
              f"max {p['max_s'] * 1e6:.3f} us", flush=True)
    print(f"[ct] largest {info['ct_max_s'] * 1e6:.3f} us ({ct_verdict(info['ct_max_s'])}); the pulses fire with "
          f"pressure={info['pressure_mpa']:g} MPa, the boards pick the ct per location", flush=True)


# ---- host side ------------------------------------------------------------------------------------
class PartitionFireController:
    """The host's answer to each frame: RUN = 1 and the timer's partition for frames 0..n_frames-1,
    then RUN = 0 (mref.STOP_STAMP). Distances and stamps are logged, never used to decide.

    ``rows`` holds the per-frame log as JSON-able lists (FRAME_KEYS: host_t / decide_t perf_counter
    s, pls_n, frame, run written, partition written (-1 = none), loc0 = the frame's first location
    (P f) mod N, dist (K,) counts^2 (NaN = a board missing), valid, the expected boards' stamp
    min / max (-1 = none), stamp_present, stamp_ok (stamps equal the host's loc0 and f + 1),
    fault (a gap over max_gap_s or a stamp mismatch on this frame)); board values are kept apart.

    :param K: slots (= partitions)
    :type K: int
    :param n_locs: N
    :type n_locs: int
    :param pulses_per_frame: P
    :type pulses_per_frame: int
    :param frames_per_partition: frames per partition
    :type frames_per_partition: int
    :param n_frames: firing frames; frame n_frames writes RUN = 0
    :type n_frames: int
    :param expected_boards: boards whose values make a distance
    :type expected_boards: ndarray
    :param stamp: the interrogation is board-stamped (check the stamps)
    :type stamp: bool
    :param max_gap_s: a longer gap between results is a fault, s
    :type max_gap_s: float
    """

    def __init__(self, K: int, n_locs: int, pulses_per_frame: int, frames_per_partition: int, n_frames: int,
                 expected_boards: np.ndarray, stamp: bool, max_gap_s: float = MAX_FRAME_GAP_S) -> None:
        self.K, self.n_locs, self.P = int(K), int(n_locs), int(pulses_per_frame)
        self.fpp, self.n_frames = int(frames_per_partition), int(n_frames)
        self.expected = np.asarray(expected_boards, int)
        self.stamp, self.max_gap_s = bool(stamp), float(max_gap_s)
        self.rows: dict = {k: [] for k in FRAME_KEYS}
        self._bv: list = []
        self.faults: list = []
        self.n_fired = 0                                                                  # pulses commanded

    @property
    def n_rows(self) -> int:
        """:returns: frames logged
        :rtype: int
        """
        return len(self.rows["frame"])

    def on_frame(self, host_t: float, pls_n: int, board_vals: np.ndarray,
                 stamps: tuple | None = None) -> mref.Stamp:
        """One interrogation's result -> its resume's stamp (and one log row). Runs on the thread
        that owes the boards their resume: numpy on (n_boards, 10) and list appends only.

        :param host_t: arrival, perf_counter s
        :type host_t: float
        :param pls_n: host pulse counter
        :type pls_n: int
        :param board_vals: per-board f[], (n_boards, 10) float32
        :type board_vals: ndarray
        :param stamps: per board (stamp_loop_idx, stamp_count, stamp_flags), each (n_boards,), -1 = no
            header; None = not available
        :type stamps: tuple or None
        :returns: stamp
        :rtype: mref.Stamp
        """
        f = self.n_rows
        loc0 = (self.P * f) % self.n_locs
        bv = np.asarray(board_vals, np.float32)
        nb = len(bv)
        none = np.full(nb, -1, np.int64)
        idx, cnt = (none, none) if stamps is None else (np.asarray(stamps[0], np.int64), np.asarray(stamps[1], np.int64))
        flg = np.asarray(stamps[2], np.int64) if stamps is not None and len(stamps) > 2 else \
            np.full(nb, C.STAMP_FLAG_PRESENT, np.int64)
        e = self.expected[self.expected < nb]
        got = e[cnt[e] >= 0]
        smm = (int(idx[got].min()), int(idx[got].max()), int(cnt[got].min()), int(cnt[got].max())) if got.size \
            else (-1, -1, -1, -1)
        present = bool(got.size) and bool(np.all(flg[got] & C.STAMP_FLAG_PRESENT))
        stamp_ok = present and smm[0] == smm[1] == loc0 and smm[2] == smm[3] == f + 1
        why = []
        if self.stamp and not stamp_ok:
            why.append(f"frame {f}: stamps idx {smm[:2]} count {smm[2:]} present {present}, want idx {loc0} count {f + 1}")
        if f and host_t - self.rows["host_t"][-1] > self.max_gap_s:
            why.append(f"frame {f}: {host_t - self.rows['host_t'][-1]:.3f} s since the previous result")
        self.faults.extend(why)
        d = mref.mref_distances(bv, self.K, self.expected)                               # (K,) counts^2
        if f < self.n_frames:
            part = partition_of_frame(f, self.fpp, self.K)
            st = mref.Stamp(C.MREF_RUN_FLAG, 1, partition=part)
            self.n_fired += self.P
        else:
            part, st = -1, mref.STOP_STAMP
        r = self.rows
        for key, val in (("host_t", float(host_t)), ("decide_t", time.perf_counter()), ("pls_n", int(pls_n)),
                         ("frame", f), ("run", int(st.value)), ("partition", int(part)), ("loc0", int(loc0)),
                         ("dist", [float(v) for v in d]), ("valid", bool(np.isfinite(d).all())),
                         ("stamp_idx_min", smm[0]), ("stamp_idx_max", smm[1]), ("stamp_count_min", smm[2]),
                         ("stamp_count_max", smm[3]), ("stamp_present", present), ("stamp_ok", bool(stamp_ok)),
                         ("fault", bool(why))):
            r[key].append(val)
        self._bv.append(bv)
        return st

    def table(self) -> dict:
        """:returns: every row as arrays (FRAME_KEYS + board_vals (n, n_boards, 10) float32)
        :rtype: dict
        """
        out = {}
        for key in FRAME_KEYS:
            v = self.rows[key]
            if key == "dist":
                out[key] = np.asarray(v, float).reshape(-1, self.K)
            elif key in ("host_t", "decide_t"):
                out[key] = np.asarray(v, float)
            elif key in ("valid", "stamp_present", "stamp_ok", "fault"):
                out[key] = np.asarray(v, bool)
            else:
                out[key] = np.asarray(v, np.int64)
        out["board_vals"] = np.stack(self._bv) if self._bv else np.zeros((0, 34, array_io.N_DPROC_F), np.float32)
        return out


# ---- the frame program ----------------------------------------------------------------------------
@dataclass
class PartitionFireProgram:
    """The frame loop of the module docstring (PhaseSpec-style program for array_io kind "comp":
    TransducerSource.prepare calls ``validate``, ``upload`` and ``build``; run_segment reads
    ``controller`` and ``readback_elements``).

    :ivar interrogation: the VPETS pulse
    :ivar n_locs: N, locations per partition (the location loop's endVal)
    :ivar K: partitions
    :ivar pulses_per_frame: P
    :ivar pulse_period_s: T, s
    :ivar interrog_slot_s: interrogation command duration, s
    :ivar fire_offset_s: X, fire time inside a "rest" slot (interrog_slot_s + HOST_RTT_BUDGET_S), s
    :ivar pressure_mpa: focal pressure of every treatment pulse, MPa (``fireAt(pressure=)``)
    :ivar ct_max_s: largest charge time the pressure model gives over the table, s, the number the
        house limits are applied to (check_treat_ct; None until checked)
    :ivar treat_elements: firing elements
    :ivar controller: PartitionFireController
    :ivar upload: f(t) uploading the partition table (None: t synthetic)
    :ivar stamp: interrogation sync built with stamp_loop = loop_name
    :ivar readback_elements: steering readback on these elements, one per board; () = off
    :ivar steer_table_m: the partition table, (K x N, 3) m
    :ivar loop_name: the location loop's name
    :ivar meta: free-form; "syn_faults" for run_synthetic
    """
    interrogation: array_io.EventSpec
    n_locs: int
    K: int
    pulses_per_frame: int
    pulse_period_s: float
    interrog_slot_s: float
    fire_offset_s: float
    pressure_mpa: float
    ct_max_s: float | None
    treat_elements: tuple
    controller: Any
    upload: Callable | None = None
    stamp: bool = False
    readback_elements: tuple = ()
    steer_table_m: Any = None
    loop_name: str = "s_loop"
    meta: dict = field(default_factory=dict)

    @property
    def first_slot_s(self) -> float:
        """:returns: duration of a frame's first treatment sync (T - X), s
        :rtype: float
        """
        return self.pulse_period_s - self.fire_offset_s

    def max_passes(self, n_frames: int) -> int:
        """:param n_frames: firing frames
        :type n_frames: int
        :returns: passes over the cube covering them and the stop frame after them
        :rtype: int
        """
        return max(1, math.ceil((int(n_frames) * self.pulses_per_frame + 1) / self.n_locs))

    def validate(self, n_elements: int = C.N_ELEMENTS, high_ct_allowed: bool = False, require_ct: bool = False) -> None:
        """Refuse what the boards or the house limits would refuse.

        :param n_elements: valid element indices are 0..n_elements-1
        :type n_elements: int
        :param high_ct_allowed: 2 us <= ct < 3 us permitted (--allow-high-ct)
        :type high_ct_allowed: bool
        :param require_ct: refuse an unchecked charge time (the build); else it is checked once set
        :type require_ct: bool
        :raises ValueError: on any problem
        """
        self.interrogation.validate(n_elements)
        P, N, T = self.pulses_per_frame, self.n_locs, self.pulse_period_s
        if P < 1 or N < P or N % P:
            raise ValueError(f"{N} locations are not a whole number of {P}-pulse frames: frames would not tile a pass")
        if len(np.asarray(self.steer_table_m).reshape(-1, 3)) != self.K * N:
            raise ValueError(f"partition table has {len(np.asarray(self.steer_table_m).reshape(-1, 3))} rows, "
                             f"not K x N = {self.K} x {N}")
        if T <= 0 or 1.0 / T > C.MAX_PRF_HZ:
            raise ValueError(f"treatment rate {1.0 / T:g} Hz outside (0, {C.MAX_PRF_HZ:g}] (sukesChip CLAUDE.md 2)")
        if self.interrog_slot_s < self.interrogation.min_duration_s:
            raise ValueError(f"interrogation needs {self.interrogation.min_duration_s * 1e6:.0f} us, "
                             f"has {self.interrog_slot_s * 1e6:.0f} us")
        tail = mref.READBACK_AT_S + mref.READBACK_RECLEN / self.interrogation.fs_hz + C.EVENT_GUARD_S \
            if self.readback_elements else 0.0
        if self.fire_offset_s <= 0 or self.first_slot_s <= tail or self.fire_offset_s + tail >= T:
            raise ValueError(f"fire offset {self.fire_offset_s * 1e6:.0f} us does not fit a {T * 1e6:.0f} us pulse "
                             f"period (readback tail {tail * 1e6:.0f} us)")
        el = np.asarray(self.treat_elements, int)
        if el.size == 0 or el.min() < 0 or el.max() >= n_elements or len(set(el.tolist())) != el.size:
            raise ValueError("treatment elements must be unique indices in 0..n_elements-1")
        if self.readback_elements:
            rb = np.asarray(self.readback_elements, int)
            if rb.min() < 0 or rb.max() >= n_elements or len(set(rb.tolist())) != rb.size:
                raise ValueError("readback elements must be unique indices in 0..n_elements-1")
        if not self.pressure_mpa > 0:
            raise ValueError("treatment pressure must be > 0 MPa")
        ct = self.ct_max_s
        if ct is None:
            if require_ct:
                raise ValueError("the pressure's charge times were not checked (check_treat_ct)")
            return
        if ct >= C.CT_REFUSE_S:
            raise ValueError(f"largest treatment ct {ct} s >= {C.CT_REFUSE_S} s is always refused")
        if ct <= 0:
            raise ValueError("treatment ct must be > 0")
        if ct >= C.CT_PERMISSION_S and not high_ct_allowed:
            raise ValueError(f"largest treatment ct {ct} s >= {C.CT_PERMISSION_S} s needs --allow-high-ct")

    def build(self, t, name: str, n_frames: int, high_ct_allowed: bool = False) -> None:
        """Build the frame loop (module docstring) on a connected Transducer, partition table
        already uploaded and setPowerSupplyVoltage already sent to the boards (the pressure fires
        are refused at the build otherwise; checked here first on the Transducer's voltageSet).

        :param t: connected Transducer (or fire_clouds.DryTransducer)
        :type t: histotripsy Transducer
        :param name: master loop name
        :type name: str
        :param n_frames: firing frames (the passes cover them and the stop frame)
        :type n_frames: int
        :param high_ct_allowed: 2 us <= ct < 3 us permitted
        :type high_ct_allowed: bool
        :rtype: None
        """
        from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
        self.validate(int(t.nEls), high_ct_allowed, require_ct=True)
        run_raw = USER_FLAG_DEMO_BASE + C.MREF_RUN_FLAG
        if run_raw in C.CLIENT_RESERVED_RAW_FLAGS:
            raise ValueError(f"raw flag {run_raw} collides with the client's mute rule (config.py)")
        dry = getattr(t, "is_dry", False)
        if not dry and not getattr(t, "voltageSet", 0):
            raise ValueError("fireAt(pressure=) needs setPowerSupplyVoltage after connectToFpgas (SC "
                             "server/arrayServer.py:2676): the boards were not told the supply voltage")
        if self.stamp and not dry and not mref.stamp_supported():
            raise ValueError("board stamps need beginSyncCmd(stamp_loop=): not in the imported sukesChip")
        ev, lp, P = self.interrogation, self.loop_name, self.pulses_per_frame
        interrog_kw = {"stamp_loop": lp} if self.stamp else {}
        acq = {"transfer_data": "now", "ch_data_ops": list(C.MREF_CH_OPS), "board_data_ops": list(C.MREF_BOARD_OPS),
               "return_data_type": "ch_vals,board_val", "host_data_ops": C.MREF_HOST_OP_FRAME}
        els = np.asarray(self.treat_elements, dtype=int)

        def treat(blk, sname: str, at_s: float, slot_s: float) -> None:
            with blk.beginSyncCmd(name=f"{name}__{sname}", allow_bg_rcv_ops=0) as s:
                s.at_sec(at_s)
                s.fireAt(loc=lp, pressure=float(self.pressure_mpa), elements=els)
                if self.readback_elements:
                    s.at_sec(at_s + mref.READBACK_AT_S)
                    s.beginDataAcq(reclen=mref.READBACK_RECLEN, sampling_freq=ev.fs_hz, gain=ev.gain_db,
                                   elements=list(map(int, self.readback_elements)), transfer_data="after_loop",
                                   loop_id=name)
                s.at_sec(slot_s)

        with t.startLoop(name=name, endVal=1) as top:
            keep = t.condUserFlagIsSet(flag_num=run_raw, init_flag_on_loop_entry=1)
            with top.beginWhileLoop(name=f"{name}_passes", conds=keep, maxIters=self.max_passes(n_frames)) as passes:
                with passes.startLoop(name=lp, endVal=int(self.n_locs)) as locs:
                    frame_start = t.condAnd(t.condNotModulo(lp, P), t.condUserFlagIsSet(flag_num=run_raw))
                    with locs.beginIf(name=f"{name}_if_frame", conds=frame_start) as br:
                        with br.beginSyncCmd(name=f"{name}__interrogation", allow_bg_rcv_ops=0, **interrog_kw) as s:
                            array_io._emit_event(s, ev, acq, lambda s=s: s.at_sec(self.interrog_slot_s))
                    first = t.condAnd(t.condNotModulo(lp, P), t.condUserFlagIsSet(flag_num=run_raw))
                    with locs.beginIf(name=f"{name}_if_first", conds=first) as br:
                        treat(br, "first", 0.0, self.first_slot_s)
                    with locs.beginElif(name=f"{name}_elif_rest", conds=t.condUserFlagIsSet(flag_num=run_raw)) as br:
                        treat(br, "rest", self.fire_offset_s, self.pulse_period_s)
                    with locs.beginElse(name=f"{name}_else_idle") as br:
                        with br.beginSyncCmd(name=f"{name}__idle", allow_bg_rcv_ops=0) as s:
                            s.at_sec(self.pulse_period_s)

    def run_synthetic(self, src, name: str, n_frames: int, rng: np.random.Generator,
                      poll: Callable[[], None]) -> array_io.SegmentData:
        """The program on array_io.SyntheticSource, in wall time: each interrogation is rendered at
        rest once its result is due, scored against the loaded slots (mref.board_multi_norms) with
        the boards' stamps, handed to the controller, and its stamp applied as the boards would
        (RUN and partition levels, branches as built). The hold includes the render's wall time, so
        the synthetic gap before a frame's first pulse is longer than the array's. Every emulated
        fire leaves one readback row
        per board. ``meta["syn_faults"]``: "readback_skip" {board: pulse} (that board records no
        row for that pulse), "readback_no_loc" [boards] (rows with no table row, steering_idx -1).

        :param src: synthetic source with ``_ref_wfs`` loaded
        :type src: array_io.SyntheticSource
        :param name: loop name
        :type name: str
        :param n_frames: firing frames
        :type n_frames: int
        :param rng: noise generator
        :type rng: numpy Generator
        :param poll: called while waiting (raise to abort)
        :type poll: callable
        :returns: segment; live = {"frames", "steer_readback", "steer_readback_info", "board_fires"}
        :rtype: array_io.SegmentData
        """
        refs = getattr(src, "_ref_wfs", None)
        if refs is None:
            raise RuntimeError("partition fire before the K references were loaded")
        ev, ctrl = self.interrogation, self.controller
        N, P, T, X = self.n_locs, self.pulses_per_frame, self.pulse_period_s, self.fire_offset_s
        first_tx = min(g.at_s for g in ev.tx)
        p0, R0 = np.zeros((1, 3)), np.eye(3)[None]
        faults = self.meta.get("syn_faults") or {}
        skip = {int(b): int(p) for b, p in (faults.get("readback_skip") or {}).items()}
        no_loc = set(int(b) for b in faults.get("readback_no_loc", ()))
        table = np.asarray(self.steer_table_m, float).reshape(-1, 3)
        rb_boards = [int(src.channels.board[np.flatnonzero(src.channels.element == e)[0]])
                     for e in self.readback_elements]
        rb: dict = {"board": [], "pulse": [], "steering_idx": [], "steering_m": [], "board_t": []}
        rb_n: dict = {}
        fires: dict = {"pulse": [], "loc": [], "partition": [], "t": []}
        h0 = h1 = time.perf_counter()
        src.seg_h1 = h1
        t = h1 + src.start_latency_s                                                     # boards' time cursor (host clock)
        run, part, frame, pulse = 1, 0, 0, 0
        for _ in range(self.max_passes(n_frames)):
            for s in range(N):
                start = bool(s % P == 0 and run)
                if start:
                    t_res = t + first_tx + src.result_latency_s
                    while time.perf_counter() < t_res:
                        poll()
                        time.sleep(min(0.002, max(0.0, t_res - time.perf_counter())))
                    w = src.model.render(ev, p0, R0, rng=rng)
                    bv = mref.board_multi_norms(w, refs, src.channels)[0]                  # (n_boards, 10)
                    have = np.isfinite(bv).any(axis=1)
                    stamps = (np.where(have, s, -1), np.where(have, frame + 1, -1),
                              np.where(have, C.STAMP_FLAG_PRESENT, -1))
                    st = ctrl.on_frame(t_res, frame, bv, stamps)
                    run = int(st.value)
                    part = part if st.partition is None else int(st.partition)
                    t = max(t + self.interrog_slot_s, time.perf_counter() + C.MREF_SYN_RESUME_S)
                    frame += 1
                if run:
                    tf = t if start else t + X
                    for key, val in (("pulse", pulse), ("loc", s), ("partition", part), ("t", tf)):
                        fires[key].append(val)
                    for b in rb_boards:
                        if skip.get(b) == pulse:
                            continue
                        idx = -1 if b in no_loc else part * N + s
                        m = table[idx] if idx >= 0 else np.full(3, np.nan)
                        for key, val in (("board", b), ("pulse", rb_n.get(b, 0)), ("steering_idx", idx),
                                         ("steering_m", m), ("board_t", tf + 100.0 * (b + 1))):
                            rb[key].append(val)
                        rb_n[b] = rb_n.get(b, 0) + 1
                    pulse += 1
                    t += self.first_slot_s if start else T
                else:
                    t += T
            if not run:
                break
        while time.perf_counter() < t:
            poll()
            time.sleep(min(0.002, max(0.0, t - time.perf_counter())))
        rows = {k: np.asarray(v, float if k in ("steering_m", "board_t") else np.int64) for k, v in rb.items()}
        rows["steering_m"] = rows["steering_m"].reshape(-1, 3)
        live = {"frames": ctrl.table(), "steer_readback": rows,
                "steer_readback_info": mref.readback_info(len(rb["board"]), ctrl.n_fired * len(rb_boards), False, False),
                "board_fires": {k: np.asarray(v, float if k == "t" else np.int64) for k, v in fires.items()}}
        return array_io.SegmentData(name, [ev.name], frame, {}, np.zeros((0, len(src.channels))), h0, h1,
                                    time.perf_counter(), np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 2)), {},
                                    True, live)


def build_run(channels: array_io.ChannelMap, ct_max_s: float | None, stamp: bool,
              readback: bool) -> tuple[PartitionFireProgram, dict]:
    """The program, its controller and the run's parameters, from the module constants.

    :param channels: stored channels (expected boards, readback elements)
    :type channels: ChannelMap
    :param ct_max_s: largest charge time of the pressure over the table, s (None: checked later on
        the array, check_treat_ct)
    :type ct_max_s: float or None
    :param stamp: board-stamped interrogation
    :type stamp: bool
    :param readback: steering readback on (one element per board)
    :type readback: bool
    :returns: (program, params)
    :rtype: tuple
    """
    sc = schedule()
    lay = partition_layout(sc["K"])
    ev = array_io.interrogation_event()
    expected = np.unique(channels.board)
    ctrl = PartitionFireController(sc["K"], lay.n_locs, sc["pulses_per_frame"], sc["frames_per_partition"],
                                   sc["n_frames"], expected, stamp)
    ti = ev.min_duration_s + treat.INTERROG_MARGIN_S
    rb_el = treat.readback_elements(channels) if readback else ()
    prog = PartitionFireProgram(ev, lay.n_locs, sc["K"], sc["pulses_per_frame"], sc["pulse_period_s"], ti,
                                ti + HOST_RTT_BUDGET_S, P_TREAT_MPA, ct_max_s, tuple(TREAT_ELEMENTS), ctrl,
                                upload=lambda t: steering.upload(t, lay) if t is not None else None,
                                stamp=stamp, readback_elements=tuple(map(int, rb_el)),
                                steer_table_m=np.asarray(lay.locs_m, float))
    params = {**sc, "n_locs": int(lay.n_locs), "n_rows": int(len(lay.locs_m)),
              "partition_step_mm": list(PARTITION_STEP_MM), "partition_dwell_s": PARTITION_DWELL_S,
              "n_cycles": N_CYCLES, "p_treat_mpa": P_TREAT_MPA, "prf_treat_hz": PRF_TREAT_HZ,
              "vpets_rate_hz": VPETS_RATE_HZ, "host_rtt_budget_s": HOST_RTT_BUDGET_S,
              "interrog_slot_s": ti, "fire_offset_s": prog.fire_offset_s, "first_slot_s": prog.first_slot_s,
              "max_passes": prog.max_passes(sc["n_frames"]), "n_capture": N_CAPTURE, "capture_prf_hz": CAPTURE_PRF_HZ,
              "treat_elements": "all" if tuple(TREAT_ELEMENTS) == tuple(range(C.N_ELEMENTS)) else list(TREAT_ELEMENTS),
              "expected_boards": expected.tolist(), "stamp": bool(stamp), "flags": {"run": C.MREF_RUN_FLAG, "fire": None},
              "readback_elements": list(prog.readback_elements),
              "readback_boards": [int(channels.board[np.flatnonzero(channels.element == e)[0]])
                                  for e in prog.readback_elements],
              "steering": steering.describe(lay), "table_m": np.asarray(lay.locs_m, float).tolist(),
              "tol_m": treat.STEER_TOL_M}
    return prog, params


def make_chooser(K: int) -> Callable:
    """The capture's chooser: slots 0..K-1 = K captured pulses spread evenly over the capture
    (as hw_loop.cold_match, no thresholds); refuses two identical loaded pulses.

    :param K: slots
    :type K: int
    :returns: chooser(wfs (n, n_ch, ns), board_t) -> {"indices" (K,), "n_captured"}
    :rtype: callable
    """
    def choose(wfs: np.ndarray, board_t: np.ndarray) -> dict:
        n = len(wfs)
        if n < K:
            raise RuntimeError(f"{n} captured pulses for {K} slots")
        idx = np.linspace(0, n - 1, K).round().astype(np.int64)                           # (K,)
        loaded = np.asarray(wfs[idx], np.int16)                                           # (K, n_ch, ns)
        same = [(i, j) for i in range(K) for j in range(i + 1, K) if V.sq_distance(loaded[j:j + 1], loaded[i])[0] == 0]
        if same:
            raise RuntimeError(f"slots {same} would hold identical pulses (no noise on the boards?)")
        print(f"[refs] slots from captured pulses {idx.tolist()}", flush=True)
        return {"indices": idx, "n_captured": int(n)}
    return choose


# ---- analysis ---------------------------------------------------------------------------------------
def group_counts(counts: dict) -> str:
    """:param counts: board -> record count
    :type counts: dict
    :returns: e.g. "32 boards: 2400; board 7: 0; board 17: 0" (largest group first)
    :rtype: str
    """
    by: dict = {}
    for b, c in counts.items():
        by.setdefault(int(c), []).append(int(b))
    parts = []
    for c, bs in sorted(by.items(), key=lambda kv: (-len(kv[1]), -kv[0])):
        parts.append(f"{len(bs)} boards: {c}" if len(bs) > 1 else f"board {bs[0]}: {c}")
    return "; ".join(parts)


def readback_report(rb: dict, n_pulses: int, params: dict, info: dict | None = None,
                    switch_frames: tuple = ()) -> dict:
    """What the boards fired at, per pulse, against the schedule (module docstring). A board is
    judged when it returned exactly ``n_pulses`` records, or ``n_pulses`` + P when every board that
    returned records has that many (one extra frame after the stop: its records are the last P, so
    the first ``n_pulses`` are judged); its j-th record (transfer order) is pulse j. Any other count
    is not judged, with the cause. Per pulse, the majority holds when more than half of the judged
    boards report row partition x N + location with a fired location within tol_m of that row
    (treat.readback_slots); a switch frame is correct when all its P pulses hold.

    :param rb: readback rows (array_io.readback_rows)
    :type rb: dict
    :param n_pulses: pulses the host commanded
    :type n_pulses: int
    :param params: the run's params (build_run)
    :type params: dict
    :param info: mref.readback_info of the segment (None: not recorded)
    :type info: dict or None
    :param switch_frames: frames whose resume switched the partition
    :type switch_frames: tuple of int
    :returns: JSON-able report; "verdict" one line, "counts" the grouped record counts
    :rtype: dict
    """
    N, P = int(params["n_locs"]), int(params["pulses_per_frame"])
    tp = {"steer_readback": {"table_m": params["table_m"], "tol_m": params["tol_m"]}, "steering": {"n_locs": N},
          "variant": "partition"}
    loc_r, part_r, res = treat.readback_slots(rb, tp)
    b_r = np.asarray(rb["board"], np.int64)
    info = info or {}
    boards = [int(b) for b in params["readback_boards"]]
    counts = {b: int((b_r == b).sum()) for b in boards}
    counting = [c for c in counts.values() if c > 0]
    extra_frame = bool(n_pulses) and bool(counting) and all(c == n_pulses + P for c in counting)
    n_ok = n_pulses + P if extra_frame else n_pulses
    judged = [b for b in boards if counts[b] == n_ok]
    causes = {}
    for b in boards:
        c = counts[b]
        if c == n_ok:
            continue
        if c == 0:
            causes[b] = "no records (no steering readback from this board: dead or masked receiver?)"
        elif c < n_pulses:
            causes[b] = f"{n_pulses - c} records missing" + (" (readback partial: page timeout or abort)"
                                                             if info.get("partial") else "")
        else:
            causes[b] = f"{c - n_pulses} records more than the commanded pulses"
    want_part, want_loc, _ = expected_rows(n_pulses, N, P, params["frames_per_partition"], params["K"])
    nj = len(judged)
    agree = np.zeros((nj, n_pulses), bool)
    noloc = np.zeros((nj, n_pulses), bool)
    bt = np.full((nj, n_pulses), np.nan)
    for i, b in enumerate(judged):
        r = np.flatnonzero(b_r == b)
        r = r[np.argsort(np.asarray(rb["pulse"])[r], kind="stable")][:n_pulses]        # the commanded pulses
        agree[i] = (loc_r[r] == want_loc) & (part_r[r] == want_part)
        noloc[i] = loc_r[r] < 0
        bt[i] = np.asarray(rb["board_t"], float)[r]
    need = nj // 2 + 1
    ok = agree.sum(axis=0) >= need if nj else np.zeros(n_pulses, bool)                     # (n_pulses,)
    no_loc_b = {b: int(noloc[i].sum()) for i, b in enumerate(judged) if noloc[i].any()}
    wrong_b = {b: int((~agree[i] & ~noloc[i]).sum()) for i, b in enumerate(judged) if (~agree[i] & ~noloc[i]).any()}
    sw = [int(f) for f in switch_frames if (int(f) + 1) * P <= n_pulses]
    sw_ok = [f for f in sw if nj and ok[f * P:(f + 1) * P].all()]
    timing: dict = {}
    if nj and n_pulses > 1:
        gaps = np.nanmedian(np.diff(bt, axis=1), axis=0)                                  # (n_pulses - 1,) s
        pos = np.arange(1, n_pulses) % P                                                  # position of the later pulse
        span = np.nanmedian(bt[:, -1] - bt[:, 0])
        timing = {"pulse_rate_hz": float((n_pulses - 1) / span) if span > 0 else None,
                  "gap_max_s": float(np.max(gaps)), "gap_max_before_pulse": int(np.argmax(gaps) + 1),
                  "gap_median_s": float(np.median(gaps)),
                  "gap_before_frame_first_median_s": float(np.median(gaps[pos == 0])) if (pos == 0).any() else None,
                  "gap_within_frame_median_s": float(np.median(gaps[pos != 0])) if (pos != 0).any() else None}
    bad = np.flatnonzero(~ok)
    grouped = group_counts(counts)
    cause = "one extra frame after the stop (late STOP resume)" if extra_frame else ""
    if not nj:
        verdict = f"NOT JUDGED: no board returned {n_pulses} records (records per board: {grouped})"
    else:
        verdict = (f"majority of {nj} judged boards fired the scheduled row on {int(ok.sum())}/{n_pulses} pulses; "
                   f"switch frames correct: {len(sw_ok)}/{len(sw)}; not judged {sorted(causes)}; "
                   f"no location from boards {sorted(no_loc_b)}; wrong row from boards {sorted(wrong_b)}")
    if cause:
        verdict += f"; every counting board has {P} records more: {cause}, first {n_pulses} judged"
    if info.get("partial"):
        verdict += " (PARTIAL: page timeout or abort; missing records are not the boards' doing)"
    return {"verdict": verdict, "counts": grouped, "count_cause": cause or None, "records": int(len(b_r)),
            "records_expected": info.get("expected"), "partial": info.get("partial"), "board_counts": counts,
            "judged_boards": judged, "not_judged_boards": causes, "majority_of_boards": nj,
            "pulses_majority_ok": int(ok.sum()), "pulses": int(n_pulses),
            "switch_frames_correct": f"{len(sw_ok)}/{len(sw)}",
            "switch_frames_bad": [f for f in sw if f not in sw_ok][:treat.READBACK_SHOW],
            "no_location_boards": no_loc_b, "wrong_row_boards": wrong_b,
            "residual_max_m": float(res[np.isfinite(res)].max()) if np.isfinite(res).any() else None,
            "first_bad_pulses": [{"pulse": int(p), "want_partition": int(want_part[p]), "want_loc": int(want_loc[p]),
                                  "agreeing_boards": int(agree[:, p].sum())} for p in bad[:treat.READBACK_SHOW]],
            "board_timing": timing}


def report(fr: dict, params: dict, rb: dict | None = None, rb_info: dict | None = None,
           faults: list | None = None) -> dict:
    """The run's printout: pulses, rates, gaps, host reply time, stamps, partition schedule and
    switches, readback.

    :param fr: frame table (PartitionFireController.table, or its rows)
    :type fr: dict
    :param params: build_run params
    :type params: dict
    :param rb: readback rows (None: off or not recorded)
    :type rb: dict or None
    :param rb_info: mref.readback_info of the segment
    :type rb_info: dict or None
    :param faults: controller faults
    :type faults: list or None
    :returns: JSON-able report
    :rtype: dict
    """
    run = np.asarray(fr["run"], bool)
    n = len(run)
    P = int(params["pulses_per_frame"])
    out: dict = {"frames": int(n), "run_frames": int(run.sum()), "stop_frames": int((~run).sum()),
                 "pulses_commanded": int(run.sum()) * P, "pulses_scheduled": int(params["n_pulses"])}
    if not n:
        return out
    ht = np.asarray(fr["host_t"], float)
    part = np.asarray(fr["partition"], np.int64)
    f = np.arange(n)
    want = partition_of_frame(f, params["frames_per_partition"], params["K"])
    gaps = np.diff(ht)
    sw = f[1:][run[1:] & run[:-1] & (part[1:] != part[:-1])]                             # switch frames
    out.update(frame_rate_hz=float((n - 1) / (ht[-1] - ht[0])) if n > 1 and ht[-1] > ht[0] else None,
               frame_gap_max_s=float(gaps.max()) if gaps.size else None,
               frame_gap_median_s=float(np.median(gaps)) if gaps.size else None,
               host_partition_eq_schedule=float((part[run] == want[run]).mean()) if run.any() else None,
               partition_switches=int(len(sw)))
    reply = np.asarray(fr["decide_t"], float) - ht                                        # (n,) s
    out["host_reply_max_s"] = float(reply.max())                                          # result arrival -> stamp returned
    out["host_reply_max_frame"] = int(reply.argmax())
    out["stamps_ok"] = float(np.mean(fr["stamp_ok"])) if params.get("stamp") else "not stamped"
    out["dist_valid"] = float(np.mean(fr["valid"]))
    out["faults"] = list(faults or [])[:treat.READBACK_SHOW]
    out["n_faults"] = len(faults or [])
    if rb is not None:
        out["steer_readback"] = readback_report(rb, out["pulses_commanded"], params, rb_info, tuple(sw.tolist()))
        out["pulses_fired_boards_median"] = int(np.median(list(out["steer_readback"]["board_counts"].values()) or [0]))
    return out


def print_summary(rep: dict) -> None:
    """The lines an operator reads first, from report().

    :param rep: report() output
    :type rep: dict
    :rtype: None
    """
    print(f"PULSES: commanded {rep['pulses_commanded']} of {rep['pulses_scheduled']} scheduled; frames "
          f"{rep['run_frames']} + {rep['stop_frames']} stop", flush=True)
    if rep.get("frames"):
        print(f"HOST: frame rate {rep['frame_rate_hz']:.2f} Hz, largest frame gap {rep['frame_gap_max_s'] * 1e3:.1f} ms, "
              f"largest host reply {rep['host_reply_max_s'] * 1e3:.2f} ms (frame {rep['host_reply_max_frame']}), "
              f"stamps ok {rep['stamps_ok']}, faults {rep['n_faults']}", flush=True)
    srb = rep.get("steer_readback")
    if srb:
        print(f"READBACK COUNTS: {srb['counts']}" + (f" -> {srb['count_cause']}" if srb["count_cause"] else ""),
              flush=True)
        for b, why in srb["not_judged_boards"].items():
            print(f"  board {b} not judged: {why}", flush=True)
        print(f"SWITCH FRAMES CORRECT: {srb['switch_frames_correct']}", flush=True)
        t = srb["board_timing"]
        if t:
            print(f"BOARD TIMING: pulse rate {t['pulse_rate_hz']:.2f} Hz, largest gap {t['gap_max_s'] * 1e3:.2f} ms "
                  f"(before pulse {t['gap_max_before_pulse']}), gap before a frame's first pulse "
                  f"{t['gap_before_frame_first_median_s'] * 1e3:.2f} ms, within a frame "
                  f"{t['gap_within_frame_median_s'] * 1e3:.2f} ms (medians)", flush=True)
        print(f"STEER READBACK: {srb['verdict']}", flush=True)


def analyse(path: str) -> dict:
    """report() from a run's json (and its npz, when written).

    :param path: the run's .json
    :type path: str
    :returns: JSON-able report
    :rtype: dict
    """
    with open(path) as fh:
        rec = json.load(fh)
    params = rec["params"]
    npz = rec.get("npz")
    rb = None
    if npz and os.path.exists(npz):
        with np.load(npz) as z:
            fr = {k[3:]: z[k] for k in z.files if k.startswith("fr_")}
            if any(k.startswith("rb_") for k in z.files):
                rb = {k[3:]: z[k] for k in z.files if k.startswith("rb_")}
    else:
        fr = rec.get("frames") or {k: [] for k in FRAME_KEYS}
    return report(fr, params, rb, rec.get("steer_readback_info"), rec.get("faults"))


# ---- main ---------------------------------------------------------------------------------------------
def _paths(out_dir: str) -> tuple[str, str]:
    """:param out_dir: output folder (created)
    :type out_dir: str
    :returns: unused (json, npz) paths, hw_partition_fire_<HHMMSS>[_k]
    :rtype: tuple of str
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, EXPERIMENT + "_" + datetime.datetime.now().strftime("%H%M%S"))
    k = 0
    while any(os.path.exists(stem + (f"_{k}" if k else "") + x) for x in (".json", ".npz")):
        k += 1
    s = stem + (f"_{k}" if k else "")
    return s + ".json", s + ".npz"


def query_ct(ps_voltage: float) -> dict:
    """--query-ct: connect to the boards (no supply call), run and print check_treat_ct, close.
    Nothing is uploaded, built or executed.

    :param ps_voltage: supply voltage the run will use, V
    :type ps_voltage: float
    :returns: check_treat_ct output
    :rtype: dict
    """
    session.claim_real_device_run(f"{EXPERIMENT} --query-ct")
    lay = partition_layout()
    src = array_io.TransducerSource(array_io.load_channel_map(), False, None, None)
    try:
        src.connect()
        info = check_treat_ct(src.t, lay.locs_m, lay.n_locs, P_TREAT_MPA, ps_voltage)
    finally:
        src.close()
    print_ct(info)
    return info


def cold_supply_prompt(ps_voltage: float, ps_current: float | None) -> str:
    """:param ps_voltage: V
    :type ps_voltage: float
    :param ps_current: A, or None (not set)
    :type ps_current: float or None
    :returns: the cold rehearsal's prompt, naming every supply call cold_supply makes
    :rtype: str
    """
    cur = f", setPowerSupplyCurrent({ps_current:g})" if ps_current is not None else ""
    return (f"Cold rehearsal: will call connectToPowerSupply(), read the output state (OUTP:STAT?) and refuse "
            f"unless it is OFF, disablePowerSupplyOutput(), setPowerSupplyVoltage({ps_voltage:g}){cur}. "
            "enablePowerSupplyOutput() is never called: the output stays OFF and the array cannot transmit.")


def cold_supply(t, ps_voltage: float, ps_current: float | None) -> dict:
    """The cold rehearsal's supply calls (module docstring): connect, read the output state and
    refuse unless it reads off, disable the output anyway, set V (which also tells the boards V,
    so the pressure fires build) and A if given. Never enables. Once connected, the Transducer
    turns the output off on every exit path (SC server/arrayServer.py _disableSupplyOutputOnExit).

    :param t: Transducer, boards connected (setPowerSupplyVoltage must follow connectToFpgas)
    :type t: histotripsy Transducer
    :param ps_voltage: V
    :type ps_voltage: float
    :param ps_current: A, or None (not set)
    :type ps_current: float or None
    :returns: output_state_before (the supply's raw reply), ps_voltage, ps_current
    :rtype: dict
    :raises RuntimeError: the output did not read off (the caller's cleanup disables it)
    """
    t.connectToPowerSupply()
    raw = str(t.hvps.getOut()).strip()
    if raw.upper() not in ("0", "OFF"):
        raise RuntimeError(f"supply output reads {raw!r} (OUTP:STAT?), not OFF: cold rehearsal refused before "
                           "any setpoint; the output is disabled on the way out")
    t.disablePowerSupplyOutput()
    t.setPowerSupplyVoltage(ps_voltage)
    if ps_current is not None:
        t.setPowerSupplyCurrent(ps_current)
    print(f"[supply] cold: output read {raw!r}, disabled; {ps_voltage:g} V"
          f"{f' / {ps_current:g} A' if ps_current is not None else ''} set; output never enabled", flush=True)
    return {"output_state_before": raw, "ps_voltage": float(ps_voltage),
            "ps_current": None if ps_current is None else float(ps_current)}


def cold_supply_off(t) -> None:
    """Disable the supply output if this process connected to it; never raises.

    :param t: Transducer or None
    :type t: histotripsy Transducer or None
    :rtype: None
    """
    if t is None or getattr(t, "hvps", None) is None or getattr(t, "deleted", False):
        return
    try:
        t.disablePowerSupplyOutput()
    except Exception as exc:
        print(f"[supply] could NOT disable the output ({exc!r}): check the supply", flush=True)


def main(argv: list[str] | None = None, ask: Callable[[str], str] = input) -> str | None:
    """Run the test (or --query-ct); returns the json path (None for --query-ct).

    :param argv: command line
    :type argv: list of str or None
    :param ask: input-like function (COLD_SUPPLY_WORD and ENABLE prompts)
    :type ask: callable
    :returns: record path, or None
    :rtype: str or None
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--array", action="store_true", help="the real array (else synthetic)")
    ap.add_argument("--power-supply", action="store_true", help="HV supply on during the capture and the firing")
    ap.add_argument("--ps-voltage", type=float, default=None,
                    help="V (no default); required with --array: the boards' pressure model runs at it")
    ap.add_argument("--ps-current", type=float, default=None,
                    help="A (no default); required with --power-supply, optional for the cold rehearsal")
    ap.add_argument("--allow-high-ct", action="store_true",
                    help="permit a largest charge time of 2-3 us; >= 3 us always refused")
    ap.add_argument("--query-ct", action="store_true",
                    help="with --array --ps-voltage, no --power-supply: print the charge-time check and exit")
    ap.add_argument("--steer-readback", action=argparse.BooleanOptionalAction, default=True,
                    help="record the row each board fired at (default on)")
    ap.add_argument("--channels", type=int, default=None, help="synthetic: stored channels")
    ap.add_argument("--seed", type=int, default=0, help="synthetic seed")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    if a.power_supply and not (a.array and a.ps_voltage is not None and a.ps_current is not None):
        ap.error("--power-supply needs --array, --ps-voltage and --ps-current (no defaults)")
    if a.query_ct:
        if not a.array or a.ps_voltage is None or a.power_supply:
            ap.error("--query-ct needs --array and --ps-voltage, and never --power-supply")
        query_ct(a.ps_voltage)
        return None
    if a.array and a.ps_voltage is None:
        ap.error("--array needs --ps-voltage: the boards must be told it before the pressure fires build "
                 "(the cold rehearsal sets it on the supply with the output kept off)")
    if not a.array and (a.ps_voltage is not None or a.ps_current is not None):
        ap.error("--ps-voltage / --ps-current are for --array runs")
    if a.channels is not None and a.array:
        ap.error("--channels is for the synthetic source only")
    err = session.out_dir_error(a.out_dir)
    if err:
        ap.error(err)
    sched = schedule()
    js, npz = _paths(a.out_dir or runfile.day_dir(C.SAVE_DIR))
    print(f"[out] {os.path.dirname(os.path.abspath(js))}", flush=True)
    cold = a.array and not a.power_supply
    if cold:
        session.require_word(ask, cold_supply_prompt(a.ps_voltage, a.ps_current), COLD_SUPPLY_WORD)
    if a.array:
        session.claim_real_device_run(f"{EXPERIMENT} -> {js}")
        channels = array_io.load_channel_map()
        src = array_io.TransducerSource(channels, a.power_supply, a.ps_voltage, a.ps_current)
        stamp = mref.stamp_supported()
    else:
        channels = array_io.load_channel_map(max_channels=a.channels)
        src = array_io.SyntheticSource(channels, seed=a.seed)
        stamp = True
    prog, params = build_run(channels, None if a.array else SYN_CT_CHECK_S, stamp, a.steer_readback)
    ctrl = prog.controller
    rec: dict = {"script": "hw_partition_fire.py", "array": bool(a.array), "power_supply": bool(a.power_supply),
                 "ps_voltage": a.ps_voltage, "ps_current": a.ps_current, "allow_high_ct": bool(a.allow_high_ct),
                 "cold_rehearsal": bool(cold), "cold_supply": None, "aborted": None, "stage": "connect",
                 "out_dir": os.path.dirname(os.path.abspath(js)), "sukesChip": runfile.histotripsy_git(),
                 "params": params, "ct": None, "frames": ctrl.rows, "faults": ctrl.faults}
    record = runfile.ExitRecord(js, rec)
    guard = None
    array_io.allow_high_ct(a.allow_high_ct)
    cap_name, fire_name = "pfire_cap", "pfire"
    try:
        rec["connect"] = src.connect()
        guard = session.SigintGuard(on_hard_exit=lambda: (src.hv_off(), cold_supply_off(getattr(src, "t", None))))
        guard.install()                                                          # after: Transducer() replaces SIGINT
        if cold:
            rec["stage"] = "cold supply"
            rec["cold_supply"] = cold_supply(src.t, a.ps_voltage, a.ps_current)
        if a.array:
            rec["stage"] = "charge-time check"
            rec["ct"] = check_treat_ct(src.t, prog.steer_table_m, prog.n_locs, P_TREAT_MPA, a.ps_voltage)
            prog.ct_max_s = rec["ct"]["ct_max_s"]
            print_ct(rec["ct"])
        else:
            rec["ct"] = {"ct_max_s": SYN_CT_CHECK_S, "source": "SYN_CT_CHECK_S (synthetic: no pressure model)"}
        rec["stage"] = "build"
        src.ref_chooser = make_chooser(prog.K)
        src.prepare(cap_name, [prog.interrogation], CAPTURE_PRF_HZ, N_CAPTURE, kind="mref_ref")
        src.prepare(fire_name, [prog.interrogation], VPETS_RATE_HZ, sched["n_frames"], kind="comp", program=prog)
        print(f"[plan] {sched['n_frames']} frames x {sched['pulses_per_frame']} pulses = {sched['n_pulses']} pulses at "
              f"{PRF_TREAT_HZ:g} Hz, {P_TREAT_MPA:g} MPa (largest ct {prog.ct_max_s * 1e6:.3f} us); partition every {sched['frames_per_partition']} "
              f"frames ({PARTITION_DWELL_S:g} s), {N_CYCLES} cycles of {prog.K}", flush=True)
        if a.power_supply:
            session.require_word(ask, f"HV output ON at {a.ps_voltage} V / {a.ps_current} A for the capture and "
                                      f"{sched['n_pulses']} treatment pulses at {P_TREAT_MPA:g} MPa (boards' ct per "
                                      f"location, largest queried {prog.ct_max_s * 1e6:.3f} us).", C.ENABLE_WORD)
        rec["stage"] = "capture"
        src.hv_on()
        try:
            cap = src.run_segment(cap_name, guard.check)
        finally:
            src.hv_off()
        rec["references"] = {"indices": np.asarray(cap.live["mref_reference"]["indices"]).tolist()}
        rec["stage"] = "fire"
        src.hv_on()
        try:
            if a.array:
                seg = src.run_segment(fire_name, guard.check)
            else:
                seg = prog.run_synthetic(src, fire_name, sched["n_frames"], np.random.default_rng((a.seed, 1)),
                                         guard.check)
        finally:
            src.hv_off()
        rec["stage"] = "write"
        live = seg.live
        rec["controller_errors"] = list(live.get("controller_errors", []))
        rec["steer_readback_info"] = live.get("steer_readback_info")
        arrays = {f"fr_{k}": v for k, v in live["frames"].items()}
        if "steer_readback" in live:
            arrays.update({f"rb_{k}": np.asarray(v) for k, v in live["steer_readback"].items()})
        runfile.write_linked(npz, lambda fh: np.savez(fh, **arrays), binary=True)
        rec["npz"] = npz
        rec["report"] = report(live["frames"], params, live.get("steer_readback"), rec["steer_readback_info"],
                               ctrl.faults)
        rec["stage"] = "done"
    except BaseException as exc:
        rec["aborted"] = repr(exc)
        raise
    finally:
        src.hv_off()
        if cold:
            cold_supply_off(getattr(src, "t", None))
        try:
            record.write()
        finally:
            if guard is not None:
                guard.restore()
            src.close()
            array_io.allow_high_ct(False)
    print(json.dumps(rec["report"], indent=1, default=str), flush=True)
    print_summary(rec["report"])
    print(f"[{EXPERIMENT}] {js}", flush=True)
    return js


if __name__ == "__main__":
    main(sys.argv[1:])
