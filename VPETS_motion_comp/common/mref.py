"""Multi-reference VPETS on the boards and the closed treatment loop built on it.

Board side (SC = ~/research/sukesChip/histotripsy). K reference waveforms sit in the boards'
long-term slots 0..K-1. Per pulse, ch op 3 (``perChDataProc3_f``, SC
client/data_processing_funcs.h:644-674) computes for every good channel and every live slot k the
exact int64 sum of squared differences, cast to float32, into ``cur_diff_sq[k]``; board op 8
(``perBoardDataProc8_f``, :1579-1612) adds a board's good channels in float32 into ``f[k]`` of the
board's result header (DATAProcResultHeaderMsg_t, 10 floats: SC client/structure_defs.h:719,
utils/clientObjects/structures.py:1350-1371). So each board returns K numbers per pulse, f[0..K-1],
and the host adds them over boards (``mref_distances``) exactly as array_io.live_score adds f[8]
for the single-reference path. Op 8 writes f[k] for k < ref_wf_count with no bound check, so K is
capped at config.MREF_MAX_REFS = 10 here (16 slots exist, MAX_LONG_TERM_WF_COUNT).

References reach the slots only from the boards' own allocated buffer:
``feedback.loadReferenceWaveform(slot, pulse, reclen, count)`` (SC utils/plotting/feedback.py:254-277)
copies stored pulse ``pulse`` into ``slot`` (client ``rcvSelectLongtermRefWfFromMemory_f``, SC
client/rcv_funcs.h:1423-1476) and sets ``ref_wf_count = count`` on every call. There is no message
that uploads a waveform from the host. A session therefore CAPTURES pulses first (an after_loop loop,
fetched to the host), the host picks K of them, and one realtime "load" pulse makes the host issue
the K loads (``build_capture_program``), as the single-reference live path does for slot 0
(array_io.build_live_reference_program).

Treatment loop (``build_treat_program``), one frame = the interrogation pulse with ops 3 / 8 and a
host op (the boards hold for the host's resume), then the treatment pulse inside
``beginIf(FIRE and RUN)`` at location ``s`` of a for loop over the cube's locations, as
SC demos/games/plate_racquetball.py:695-728 orders its ping before the ball. The host's ``onDataProcRes``
hands the boards' f[] to a controller, which returns a :class:`Stamp`; the stamp rides that
pulse's resume: ONE user flag (FIRE or RUN; the resume carries one flag, SC
utils/clientObjects/structures.py:1403,1416) plus a steering partition or a live offset. The
treatment pulse armed after the resume applies it in the same frame on every board.

That last sentence holds only while every board is held at the interrogation until the stamped
resume arrives. Both syncs are built with ``allow_bg_rcv_ops=0``: with it set, boards run on
into later non-receiving commands before the resume (SC client/program_execution_handler.h:2875),
and could reach the treatment ``if`` on stale flags.

What happens when the stamped resume is late or lost. The interrogation is data-processing only:
its resume is the userproc's reply to CASE_DATA_PROC_RESULTS_TRANSFER_COMPLETE, built from the
stamped reply (SC backend/UserProcMsgHandler.py:140-147), not the realtime path's
``ensureRealtimeResumeIssued`` (ThreadMsgHandler.py:136). Every resume broadcast is stored as
``pending_resume_msg`` with a counter (ArrayAndSocketDefsAndSetupFunctions.py:958-981). A board
waiting for a resume reports a timeout only after >= 2 s (whole seconds, so 2-3 s; client
utils.h:1098-1100), and the backend's array timeout then REPLAYS ``pending_resume_msg``, counter
unchanged (CommSockMsgHandler.py:880-886). A board that missed the latest resume applies
the replay as the original (correct). The hazard is a late userproc: the replay is then the
PREVIOUS frame's resume, which every board has already counted. It releases the hold anyway
(the event bit is set; client enet_message_handler_funcs.h:1748-1753), and the stamped resume,
when it comes, lands on the next frame (at its hold, or latched as ``force_resume_received``,
:1797-1799): from the replay on, each frame runs on the decision made for the frame before it,
at its own loop location.

- sukesChip main (FIRE a level flag): the replay re-applies the previous frame's FIRE and
  steering (:1838-1858), so the replayed frame fires at location s with the last frame's
  partition / offset, a fire the host never decided or counted.
- With the one-shot FIRE (``TreatProgram.one_shot``; sukesChip partition branch): the treatment
  sync is built with ``clear_user_flag_after`` = FIRE, so the board zeroes FIRE right after each
  treatment pulse (client program_execution_handler.h:2994-3006), and a resume the board has
  already counted no longer re-applies its user flag (enet_message_handler_funcs.h:1758, :1885).
  The replayed frame then withholds (idle branch): the frame is lost, not fired.

Lost result (frame f's result never reaches the host): the replay releases frame f, and the next
result the host sees (frame f+1's, logged as row f at location f) is the gap (max_gap_s, well
under the timeout); its stamp is RUN = 0. On main frame f fired the previous decision uncounted at
the location row f is logged at; with the one-shot it withheld.

Late resume (row f decided on time, its resume held up in the backend past the timeout): the
replay of f-1's resume releases frame f (main: fires f-1's decision at location f; one-shot:
withholds), stamp f lands on frame f+1 and fires at location f+1 unlogged, row f+1 sees the gap
and its RUN = 0 lands on frame f+2. So row f's counted fire did not happen as logged, and row
f+1's location got a fire it does not count.

The controller cannot tell these apart. It sets "fault" on the detecting row and marks it, the
row before and the row after "suspect" (treat.Controller); treat.fault_margin bounds the
unlogged fires for --resume-from so a resumed chain cannot exceed the dose.

Without a stamp the result does not say which loop location the boards were at: the data-proc
header's steering_loc is the command's commanded location, copied at arm time (SC client
program_execution_handler.h:1528), so for the fixed-location interrogation it is that fixed
location, not the loop's (board ops 6/7 overwrite it with cav-detect counters, SC client
data_processing_funcs.h:1537, :1573). ``plsN`` follows ``dproc_plsn``, the last LOOP-steered fire's index,
stale on a withheld frame (structure_defs.h:585-592). So frame f = location f mod N is not checked
against the boards; the gap stop is what bounds a shift. With ``TreatProgram.stamp``
(sukesChip partition branch, client with CLIENT_FEATURE_DPROC_STAMP) the interrogation sync is
built with ``stamp_loop``: every board's result header then carries stamp_loop_idx (the location
loop's counter, i.e. the location within the partition) and stamp_count (its stamped results
since executeCommand), overlaid on the header's steering_loc bytes (so a stamped result no longer carries the
commanded location; the bulk preamble BULKPulsePreamble_t still does), and stamp_flags bit 0
(config.STAMP_FLAG_PRESENT) set; the header stays 60 bytes. treat.Controller.check_stamps requires both equal across boards and equal
to the host's f mod N and f + 1, so a lost or duplicated result, a board lagging or skipping a
frame, or a stale counter stops the run on the first mismatched frame. Without it, frame f =
location f mod N is assumed and only the gap stop bounds a shift. No sync built here is ever
modified: on the boards modifySyncCmd(clear_all=1) would drop stamp_loop and
clear_user_flag_after, and sukesChip refuses it on such a sync.

Steering readback (``TreatProgram.readback_elements``, off by default; treat.STEER_READBACK,
hw_loop.py). The treatment sync gets a READBACK_RECLEN-sample receive on one element per board,
buffered (``transfer_data='after_loop'`` tied to the master loop) and fetched once the loop ends.
Each record's bulk preamble (BULKPulsePreamble_t, SC client/structure_defs.h:595-629) carries
steering_idx, the table row the pulse was steered from (loop counter + partition offset, SC client
program_execution_handler.h:1144, :1516-1520), and steering_loc, where it fired in metres, live
offset included (:1506-1513), written when the pulse is armed (rcv_funcs.h:143-144). Only a fired
frame runs the treatment sync, so a withheld frame leaves no record. The host gets them per page
as dataProc.acq_steering_idx / acq_steering_locs (SC utils/plotting/dataProcessor.py:1235-1238);
array_io keeps them as rows (board, pulse, steering_idx, steering_m, board_t) in
``steer_readback``; treat.steer_readback_report matches each row to its frame. If the page has
not arrived READBACK_WAIT_S after the loop completes, or the segment is aborted, the rows that did
arrive are kept and readback_info marks them partial (page_timeout / aborted), so missing rows are
not read as boards that skipped fires. Off, nothing here differs from the program without it.

Untested on hardware: everything here. See DESIGN.md 8 and hw_refs.py / hw_loop.py.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import config as C
from .array_io import (N_DPROC_F, ChannelMap, EventSpec, SegmentData, _emit_event,
                       build_live_reference_program, build_live_test_program)


READBACK_RECLEN = 2                         # samples, steering readback: odd rounds up, 0 drops the receiver (SC client
                                            #   control_struct_modifiers.h:537-543), so 2 is the shortest record
READBACK_AT_S   = 50e-6                     # s, readback receive start after the treatment fire (inside the treat slot)
READBACK_WAIT_S = 10.0                      # s, after the loop completes, for the readback's after_loop page

INTERCOMMAND_FIRE_S = 58e-6                 # s, client's per-sync budget, array mode, run inside the commanded period
INTERCOMMAND_RECV_S = 22e-6                 # s, added when the sync receives (SC utils/domain/estimate.py:59-79)

CT_QUERY_SEARCH = "all"                     # preflightChargeTime: every queried location
SYN_CT_CHECK_S  = 1.3e-6                    # s, synthetic only: stands in for the largest queried ct of a pressure
                                            #   (1.18-1.47 us measured at 65 V for 35 MPa, hw_partition_fire 2026-12-06)


# ---- pressure fires: the host-side charge-time check -----------------------------------------------
def check_pressure_ct(t, locs_m: np.ndarray, group_size: int, pressure_mpa: float, ps_voltage: float,
                      elements: tuple, group: str = "partition") -> dict:
    """The charge times the boards' pressure model gives ``pressure_mpa`` at ``ps_voltage``, queried
    on the host at every row of the steering table (Transducer.preflightChargeTime, board 0, no
    supply needed). A CHECK only: a ``fireAt(loc=, pressure=)`` pulse has each board pick its own
    ct per location from the same model; what the boards used per pulse is not read back. House
    limits go on ct_max_s (check_ct_limits).

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param locs_m: the uploaded table, (n_groups x group_size, 3) m
    :type locs_m: ndarray
    :param group_size: rows per group (N, locations per partition)
    :type group_size: int
    :param pressure_mpa: focal pressure, MPa
    :type pressure_mpa: float
    :param ps_voltage: supply voltage the run uses, V
    :type ps_voltage: float
    :param elements: firing elements
    :type elements: tuple of int
    :param group: what a group is, names the per-group key ("per_" + group)
    :type group: str
    :returns: ct_max_s, ct_min_s, ct_median_s, "per_<group>" [{group: k, min_s, median_s, max_s}],
        group, window_s (the boards' [min, soft cap)), pressure_mpa, ps_voltage, n_queried, search, source
    :rtype: dict
    :raises RuntimeError: a row went unanswered, or a queried ct is outside the boards' window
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
    for k in np.unique(q // int(group_size)):
        c = ct[q // int(group_size) == k]
        per.append({group: int(k), "min_s": float(c.min()), "median_s": float(np.median(c)), "max_s": float(c.max())})
    out = {"ct_max_s": float(ct.max()), "ct_min_s": float(ct.min()), "ct_median_s": float(np.median(ct)),
           f"per_{group}": per, "group": group, "window_s": [lo, hi], "pressure_mpa": float(pressure_mpa),
           "ps_voltage": float(ps_voltage), "n_queried": int(len(ct)), "search": CT_QUERY_SEARCH,
           "source": "preflightChargeTime"}
    if not (lo <= out["ct_min_s"] and out["ct_max_s"] < hi):
        raise RuntimeError(f"charge times {out['ct_min_s'] * 1e6:.3f}-{out['ct_max_s'] * 1e6:.3f} us for "
                           f"{pressure_mpa:g} MPa at {ps_voltage:g} V leave the boards' window "
                           f"[{lo * 1e6:.2f}, {hi * 1e6:.2f}) us")
    return out


def check_ct_limits(ct_s: float, high_ct_allowed: bool, what: str = "treatment ct") -> None:
    """The house limits on a charge time (config.CT_PERMISSION_S / CT_REFUSE_S).

    :param ct_s: charge time, s
    :type ct_s: float
    :param high_ct_allowed: 2 us <= ct < 3 us permitted (explicit operator flag)
    :type high_ct_allowed: bool
    :param what: name in the error
    :type what: str
    :raises ValueError: >= CT_REFUSE_S, <= 0, or >= CT_PERMISSION_S without the flag
    """
    if ct_s >= C.CT_REFUSE_S:
        raise ValueError(f"{what} {ct_s} s >= {C.CT_REFUSE_S} s is always refused")
    if ct_s <= 0:
        raise ValueError(f"{what} must be > 0")
    if ct_s >= C.CT_PERMISSION_S and not high_ct_allowed:
        raise ValueError(f"{what} {ct_s} s >= {C.CT_PERMISSION_S} s needs --allow-high-ct")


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
    """Print check_pressure_ct's result, per group and overall.

    :param info: check_pressure_ct output
    :type info: dict
    :rtype: None
    """
    g = info.get("group", "partition")
    print(f"[ct] {info['pressure_mpa']:g} MPa at {info['ps_voltage']:g} V, {info['n_queried']} locations "
          f"({info['source']}, search={info['search']}); boards' window [{info['window_s'][0] * 1e6:.2f}, "
          f"{info['window_s'][1] * 1e6:.2f}) us", flush=True)
    for p in info[f"per_{g}"]:
        print(f"[ct]   {g} {p[g]}: min {p['min_s'] * 1e6:.3f}  median {p['median_s'] * 1e6:.3f}  "
              f"max {p['max_s'] * 1e6:.3f} us", flush=True)
    med = f", median {info['ct_median_s'] * 1e6:.3f}" if "ct_median_s" in info else ""
    print(f"[ct] all: min {info['ct_min_s'] * 1e6:.3f}{med}, largest {info['ct_max_s'] * 1e6:.3f} us "
          f"({ct_verdict(info['ct_max_s'])}); the pulses fire with pressure={info['pressure_mpa']:g} MPa, "
          "the boards pick the ct per location", flush=True)


def readback_info(records: int, expected: int, page_timeout: bool, aborted: bool) -> dict:
    """:param records: readback rows received
    :type records: int
    :param expected: host-counted fires x boards with a readback element
    :type expected: int
    :param page_timeout: READBACK_WAIT_S ran out before the after_loop page arrived
    :type page_timeout: bool
    :param aborted: the segment was aborted; the rows are those that arrived before
    :type aborted: bool
    :returns: the run file's steer_readback attrs; "partial" when rows may be missing for a reason
        other than the boards (page timeout or abort)
    :rtype: dict
    """
    return {"records": int(records), "expected": int(expected), "page_timeout": bool(page_timeout),
            "aborted": bool(aborted), "partial": bool(page_timeout or aborted)}


# ---- board arithmetic (emulation) and the host's combination --------------------------------
def board_multi_norms(wfs: np.ndarray, refs: np.ndarray, channels: ChannelMap, n_boards: int = 34) -> np.ndarray:
    """What ch op 3 + board op 8 return, emulated: per channel and slot the exact int64 sum of
    squared differences cast to float32 (``(float)perChSumSqDiff_f``), per board f[k] = float32
    running sum over the board's stored channels in register order. f[K..9] are left 0; boards
    with no stored channel are NaN.

    :param wfs: records, (n, n_ch, n_samples) int16
    :type wfs: ndarray
    :param refs: slot waveforms, (K, n_ch, n_samples) int16
    :type refs: ndarray
    :param channels: stored channels (board, reg_idx required)
    :type channels: ChannelMap
    :param n_boards: boards in the result array
    :type n_boards: int
    :returns: per-board f[] arrays, (n, n_boards, 10) float32
    :rtype: ndarray
    """
    w = np.asarray(wfs).astype(np.int64)                                  # (n, n_ch, ns)
    r = np.asarray(refs).astype(np.int64)                                 # (K, n_ch, ns)
    K = len(r)
    if not 1 <= K <= C.MREF_MAX_REFS:
        raise ValueError(f"{K} references: the boards return at most {C.MREF_MAX_REFS} (f[] has {N_DPROC_F} floats)")
    ch = np.empty((len(w), K, w.shape[1]), np.float32)                    # (n, K, n_ch)
    for k in range(K):
        d = w - r[k][None]
        ch[:, k] = np.einsum("ncs,ncs->nc", d, d).astype(np.float32)
    out = np.full((len(w), n_boards, N_DPROC_F), np.nan, np.float32)
    for b in np.unique(channels.board):
        m = np.flatnonzero(channels.board == b)
        m = m[np.argsort(channels.reg_idx[m], kind="stable")]             # the board's channel loop order
        out[:, b, :] = 0.0
        for k in range(K):
            acc = np.zeros(len(w), np.float32)
            for c in m:
                acc = (acc + ch[:, k, c]).astype(np.float32)
            out[:, b, k] = acc
    return out


def mref_distances(board_vals: np.ndarray, K: int, expected_boards: np.ndarray | None = None) -> np.ndarray:
    """The K distances of each pulse: per slot, the sum over boards of f[k], float64. FAILS SAFE
    as array_io.live_score: a pulse missing any expected board's value is NaN in every slot.

    :param board_vals: (n, n_boards, 10) or (n_boards, 10) float32
    :type board_vals: ndarray
    :param K: live slots
    :type K: int
    :param expected_boards: boards that must answer (None: every board that answered at least once)
    :type expected_boards: ndarray or None
    :returns: (n, K) float64 (or (K,) for one pulse), squared-L2 counts^2, NaN = invalid
    :rtype: ndarray
    """
    bv = np.asarray(board_vals)
    one = bv.ndim == 2
    bv = bv[None] if one else bv
    v = bv[:, :, :K].astype(np.float64)                                   # (n, n_boards, K)
    if expected_boards is None:
        expected_boards = np.flatnonzero(np.isfinite(v).all(axis=2).any(axis=0))
    v = v[:, np.asarray(expected_boards, int)]
    out = v.sum(axis=1)                                                   # (n, K)
    out[~np.isfinite(v).all(axis=(1, 2))] = np.nan
    return out[0] if one else out


# ---- what one frame's resume carries ---------------------------------------------------------
@dataclass(frozen=True)
class Stamp:
    """The host's answer to one interrogation pulse, written on its resume.

    :ivar flag: demo user flag written (config.MREF_FIRE_FLAG or MREF_RUN_FLAG); the resume carries one
    :ivar value: its value (0 / 1)
    :ivar partition: steering partition for the next pulse (variant "partition"), None = unchanged
    :ivar offset_mm: absolute live offset (dx, dy, dz) mm (variant "offset"), None = unchanged
    """
    flag: int
    value: int
    partition: int | None = None
    offset_mm: tuple | None = None

    def apply(self, feedback) -> None:
        """Stamp the pending resume (non-blocking; SC utils/plotting/feedback.py).

        :param feedback: the plotter's ArrayFeedback
        :type feedback: histotripsy ArrayFeedback
        :rtype: None
        """
        feedback.setUserFlagOnResume(int(self.flag), int(self.value), is_demo_flag=True)
        if self.partition is not None:
            feedback.steerToPartition(int(self.partition))
        if self.offset_mm is not None:
            dx, dy, dz = (float(v) for v in self.offset_mm)
            feedback.offsetSteering(dx=dx, dy=dy, dz=dz)


STOP_STAMP = Stamp(C.MREF_RUN_FLAG, 0)                                    # ends the frame loop, no fire


# ---- program descriptions ---------------------------------------------------------------------
@dataclass
class CaptureProgram:
    """The reference capture of a K-reference session (PhaseSpec.program of a mode-mref "reference"
    phase). ``match(wfs, board_t, p_m, R)`` picks the K captured pulses that become slots 0..K-1 and
    returns a dict with at least "indices" (K,) int; it may raise to refuse the capture.

    :ivar K: slots to load
    :ivar match: chooser, see above
    """
    K: int
    match: Callable


@dataclass
class TreatProgram:
    """The closed treatment loop (PhaseSpec.program of a mode-mref treatment phase).

    Frame timing: frame_period_s = interrogation command + rtt_budget_s + treatment (or idle)
    command of ``treat_slot_s``. The interrogation command lasts ``interrog_slot_s`` (treat.py sets
    it to the interrogation's minimum); the boards then hold for the host's resume, which takes
    the real round trip, budgeted as rtt_budget_s. So the achieved period is frame_period_s +
    (round trip - rtt_budget_s), measured, not assumed (hw_loop.py), and the same on fired and
    withheld frames.

    Amplitude: exactly one of ``treat_ct_s`` (``fireAt(ct=)``) and ``treat_pressure_mpa``
    (``fireAt(pressure=)``: each board picks the ct per location from its pressure model). A
    pressure fire needs: ``ct_max_s`` set by the host-side check (``preflight``, before the build;
    check_pressure_ct), the house limits holding for it, the boards told the supply voltage
    (setPowerSupplyVoltage after connectToFpgas, SC server/arrayServer.py:2676), and no live
    offset: the client refuses ``live_offset`` with a pressure (SC client
    control_struct_modifiers.h:1345-1347, ERR_LIVE_STEERING_OFFSET_REQUIRES_FIXED_CHARGE_TIME,
    since a ct for the un-offset row would fire at the wrong amplitude).

    :ivar interrogation: the VPETS pulse
    :ivar n_locs: locations per pass (the for loop over the cube; loc index = its counter)
    :ivar frame_period_s: frame period, interrogation + round-trip budget + treatment slot, s
    :ivar treat_slot_s: treatment (or idle) command duration, s
    :ivar treat_ct_s: treatment charge time, s; None with treat_pressure_mpa
    :ivar treat_elements: elements of the treatment pulse
    :ivar live_offset: fire with ``live_offset=True`` (variant "offset")
    :ivar controller: on_frame(host_t, pls_n, board_vals (n_boards, 10)) -> Stamp; request_stop(reason);
        rows_since(n) -> dict (may carry "retro_suspect") or None; table() -> dict; n_rows
    :ivar one_shot: treatment sync built with clear_user_flag_after = FIRE
    :ivar stamp: interrogation sync built with stamp_loop = loop_name (board-reported location)
    :ivar upload: f(t) uploading the steering table (and partition parameters), before the build
    :ivar poll: f(arm_worker) called from the session's pump loop (e.g. stop when the arm ends)
    :ivar loop_name: the location loop's name (``loc=`` of the treatment fire)
    :ivar one_shot: build the treatment sync with ``clear_user_flag_after`` = FIRE (module
        docstring); needs one_shot_supported()
    :ivar locs_per_partition: variant "partition": the N given to setSteeringLocPartitionParams;
        the location loop's endVal must equal it (nothing on the boards bounds a longer loop,
        which reads into the next partition). None: no partitions.
    :ivar readback_elements: steering readback (module docstring): one receive element per board;
        () = off, and the program is the one without readback
    :ivar steer_table_m: the uploaded steering table, (rows, 3) m; the synthetic boards' readback only
    :ivar rtt_budget_s: board-to-board round trip at the interrogation's hold, budgeted in the frame, s
    :ivar treat_pressure_mpa: focal pressure of the treatment pulse, MPa; None with treat_ct_s
    :ivar ct_max_s: pressure only: the largest ct the pressure model gives over the table, s, the
        number the house limits go on (None until checked)
    :ivar preflight: f(t) run by the source after ``upload`` and before the build (t None:
        synthetic), e.g. the pressure's charge-time check that sets ct_max_s
    """
    interrogation: EventSpec
    n_locs: int
    frame_period_s: float
    treat_slot_s: float
    treat_ct_s: float | None
    treat_elements: tuple
    live_offset: bool
    controller: Any
    upload: Callable | None = None
    poll: Callable | None = None
    loop_name: str = "s_loop"
    meta: dict = field(default_factory=dict)
    locs_per_partition: int | None = None
    one_shot: bool = False
    stamp: bool = False
    readback_elements: tuple = ()
    steer_table_m: Any = None
    rtt_budget_s: float = 0.0
    treat_pressure_mpa: float | None = None
    ct_max_s: float | None = None
    preflight: Callable | None = None

    @property
    def interrog_slot_s(self) -> float:
        """:returns: interrogation command duration, s
        :rtype: float
        """
        return self.frame_period_s - self.rtt_budget_s - self.treat_slot_s

    def treat_slot_need_s(self) -> float:
        """What the treatment slot must hold: the fire (from 0, its charge time; a pressure's
        ct_max_s, or CT_REFUSE_S while unchecked), the readback receive if on (READBACK_AT_S +
        record + EVENT_GUARD_S), and the client's inter-command budget, which runs inside the
        commanded period of a sync longer than it and is paid on top of a shorter one (SC
        utils/domain/estimate.py:59-79), so a shorter slot would stretch the frame.

        :returns: shortest treatment slot, s
        :rtype: float
        """
        ct = self.treat_ct_s if self.treat_ct_s is not None else (
            self.ct_max_s if self.ct_max_s is not None else C.CT_REFUSE_S)
        end = float(ct)
        budget = INTERCOMMAND_FIRE_S
        if self.readback_elements:
            end = max(end, READBACK_AT_S + READBACK_RECLEN / self.interrogation.fs_hz + C.EVENT_GUARD_S)
            budget += INTERCOMMAND_RECV_S
        return end + budget

    def max_passes(self, n_frames: int) -> int:
        """:param n_frames: frame cap
        :type n_frames: int
        :returns: passes over the locations covering ``n_frames``
        :rtype: int
        """
        return max(1, math.ceil(int(n_frames) / self.n_locs))

    def validate(self, n_elements: int = C.N_ELEMENTS, high_ct_allowed: bool = False,
                 require_ct: bool = False) -> None:
        """Refuse what the boards or the house limits would refuse.

        :param n_elements: valid element indices are 0..n_elements-1
        :type n_elements: int
        :param high_ct_allowed: 2 us <= ct < 3 us permitted (explicit operator flag)
        :type high_ct_allowed: bool
        :param require_ct: refuse a pressure whose charge times were not checked (the build);
            otherwise ct_max_s is checked once set
        :type require_ct: bool
        :raises ValueError: on any problem
        """
        self.interrogation.validate(n_elements)
        if self.n_locs < 1:
            raise ValueError("no treatment locations")
        if self.locs_per_partition is not None and int(self.locs_per_partition) != int(self.n_locs):
            raise ValueError(f"location loop endVal {self.n_locs} != locs_per_partition {self.locs_per_partition}: "
                             "a longer loop reads into the next partition, a shorter one never fires the rest")
        if self.frame_period_s <= 0 or 1.0 / self.frame_period_s > C.MAX_PRF_HZ:
            raise ValueError(f"frame rate {1.0 / self.frame_period_s:g} Hz outside (0, {C.MAX_PRF_HZ:g}] "
                             "(sukesChip CLAUDE.md 2)")
        if self.rtt_budget_s < 0:
            raise ValueError("round-trip budget must be >= 0")
        if self.interrog_slot_s < self.interrogation.min_duration_s:
            raise ValueError(f"interrogation needs {self.interrogation.min_duration_s * 1e6:.0f} us, "
                             f"the frame leaves it {self.interrog_slot_s * 1e6:.0f} us")
        if self.treat_slot_s <= 0:
            raise ValueError("treatment slot must be > 0")
        el = np.asarray(self.treat_elements, int)
        if el.size == 0 or el.min() < 0 or el.max() >= n_elements or len(set(el.tolist())) != el.size:
            raise ValueError("treatment elements must be unique indices in 0..n_elements-1")
        if (self.treat_ct_s is None) == (self.treat_pressure_mpa is None):
            raise ValueError("give exactly one of a treatment charge time and a treatment pressure")
        if self.treat_ct_s is not None:
            check_ct_limits(float(self.treat_ct_s), high_ct_allowed)
        else:
            if not self.treat_pressure_mpa > 0:
                raise ValueError("treatment pressure must be > 0 MPa")
            if self.live_offset:
                raise ValueError("a pressure fire cannot take a live offset: the boards refuse fireAt(pressure=, "
                                 "live_offset=True) (SC client control_struct_modifiers.h:1345, "
                                 "ERR_LIVE_STEERING_OFFSET_REQUIRES_FIXED_CHARGE_TIME); use variant 'partition' "
                                 "or a charge-time parameter set")
            if self.ct_max_s is None:
                if require_ct:
                    raise ValueError("the pressure's charge times were not checked (check_pressure_ct)")
            else:
                check_ct_limits(float(self.ct_max_s), high_ct_allowed, "largest treatment ct")
        if self.readback_elements:
            rb = np.asarray(self.readback_elements, int)
            if rb.min() < 0 or rb.max() >= n_elements or len(set(rb.tolist())) != rb.size:
                raise ValueError("readback elements must be unique indices in 0..n_elements-1")
        need = self.treat_slot_need_s()
        if need > self.treat_slot_s:
            rb_txt = " with the steering readback" if self.readback_elements else ""
            raise ValueError(f"treatment slot {self.treat_slot_s * 1e6:.0f} us is shorter than the {need * 1e6:.0f} us "
                             f"its fire{rb_txt} and the client's inter-command budget need (treat_slot_need_s)")


# ---- programs on the real array -----------------------------------------------------------------
def build_capture_program(t, name: str, event: EventSpec, prf_hz: float, n_cap: int) -> None:
    """``n_cap`` interrogation pulses buffered (after_loop) then one realtime load pulse tagged
    config.MREF_HOST_OP_LOAD: array_io.build_live_reference_program with another host op.

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param name: master loop name
    :type name: str
    :param event: the interrogation event
    :type event: EventSpec
    :param prf_hz: rate, Hz
    :type prf_hz: float
    :param n_cap: captured pulses (must fit one board buffer)
    :type n_cap: int
    :rtype: None
    """
    build_live_reference_program(t, name, event, prf_hz, n_cap, host_op=C.MREF_HOST_OP_LOAD)


def build_check_program(t, name: str, event: EventSpec, prf_hz: float, n_iter: int) -> None:
    """Check pulses: ops 3 / 8 against the live slots, distances only (no waveforms), host op
    config.MREF_HOST_OP_CHECK (array_io.build_live_test_program with these ops). A realtime pulse
    returns distances or waveforms, never both: with "raw_wf,ch_vals,board_val" every board's
    client exits (liver array, 2026-12-05).

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param name: loop name
    :type name: str
    :param event: the interrogation event
    :type event: EventSpec
    :param prf_hz: rate, Hz
    :type prf_hz: float
    :param n_iter: pulses
    :type n_iter: int
    :rtype: None
    """
    build_live_test_program(t, name, event, prf_hz, n_iter, ch_ops=C.MREF_CH_OPS,
                            board_ops=C.MREF_BOARD_OPS, host_op=C.MREF_HOST_OP_CHECK)


def one_shot_supported() -> bool:
    """Whether the imported sukesChip builds a one-shot user flag: ``beginSyncCmd`` takes
    ``clear_user_flag_after`` (the partition branch; not main as of 2026-12-03).

    :returns: supported
    :rtype: bool
    """
    import inspect
    from histotripsy.utils.domain.commands import BlockBuilderMixin
    return "clear_user_flag_after" in inspect.signature(BlockBuilderMixin.beginSyncCmd).parameters


def stamp_supported() -> bool:
    """Whether the imported sukesChip builds board result stamps: ``beginSyncCmd`` takes
    ``stamp_loop``. The boards' client is checked by sukesChip when the command is built
    (CLIENT_FEATURE_DPROC_STAMP, CommandValidationError), so an old client refuses there.

    :returns: supported
    :rtype: bool
    """
    import inspect
    from histotripsy.utils.domain.commands import BlockBuilderMixin
    return "stamp_loop" in inspect.signature(BlockBuilderMixin.beginSyncCmd).parameters


def build_treat_program(t, name: str, prog: TreatProgram, n_frames: int, high_ct_allowed: bool = False) -> None:
    """The frame loop (module docstring). Structure::

        loop name (1)
          while RUN (set on entry), at most max_passes(n_frames)
            for s_loop in 0..n_locs-1
              sync "interrogation" (interrog_slot_s, its minimum[, stamp_loop=s_loop]): pulse, ops 3 / 8,
                host op FRAME
              (boards hold for the host's resume: the round trip, budgeted as rtt_budget_s)
              if FIRE and RUN
                sync "treat" (treat_slot_s[, clear_user_flag_after=FIRE]): fireAt(loc=s_loop, ct= or
                  pressure=, elements[, live_offset]) at 0
              else
                sync "idle" (treat_slot_s): nothing, so a withheld frame lasts as long as a fired one

    The interrogation slot is the event's minimum, so the treatment pulse follows the measurement
    as closely as the host turnaround allows; the treatment slot is what is left of frame_period_s
    after the interrogation and the round-trip budget (TreatProgram docstring). The stop frame
    (RUN = 0) takes the else branch.

    The idle branch is an ``else``, not a second ``if`` on FIRE: with the one-shot the board zeroes
    FIRE right after the treatment pulse, before it evaluates the next conditional (SC client
    program_execution_handler.h:2994-3006), so ``if not FIRE`` would run after every fired frame
    too and stretch it to interrog_slot_s + 2 * treat_slot_s.

    RUN is re-read only at a pass boundary, so a cleared RUN ends the loop within one pass; the
    ``if`` also tests RUN so no treatment pulse fires after the clear.

    The location loop has endVal == n_locs exactly (a longer loop reads into the next partition
    unchecked) and holds the interrogation, so its counter advances on every frame, fired or
    withheld: frame f is location f mod n_locs whatever the host decided, which is what keeps the
    host's per-location dose count exact. The ``if`` decides only whether that location fires.

    :param t: connected Transducer (steering already uploaded)
    :type t: histotripsy Transducer
    :param name: master loop name (``executeCommand(name)``)
    :type name: str
    :param prog: program description
    :type prog: TreatProgram
    :param n_frames: frame cap (rounded up to whole passes)
    :type n_frames: int
    :param high_ct_allowed: 2 us <= ct < 3 us permitted (array_io.allow_high_ct, --allow-high-ct)
    :type high_ct_allowed: bool
    :rtype: None
    """
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    prog.validate(int(t.nEls), high_ct_allowed, require_ct=True)
    dry = getattr(t, "is_dry", False)
    if prog.treat_pressure_mpa is not None and not dry and not getattr(t, "voltageSet", 0):
        raise ValueError("fireAt(pressure=) needs setPowerSupplyVoltage after connectToFpgas (SC "
                         "server/arrayServer.py:2676): the boards were not told the supply voltage")
    run_raw, fire_raw = USER_FLAG_DEMO_BASE + C.MREF_RUN_FLAG, USER_FLAG_DEMO_BASE + C.MREF_FIRE_FLAG
    if {run_raw, fire_raw} & set(C.CLIENT_RESERVED_RAW_FLAGS):
        raise ValueError(f"raw flags {run_raw}, {fire_raw} collide with the client's mute rule (config.py)")
    if prog.one_shot and not dry and not one_shot_supported():
        raise ValueError("one-shot FIRE needs beginSyncCmd(clear_user_flag_after=): not in the imported sukesChip")
    if prog.stamp and not dry and not stamp_supported():
        raise ValueError("board stamps need beginSyncCmd(stamp_loop=): not in the imported sukesChip")
    treat_kw = {"clear_user_flag_after": fire_raw} if prog.one_shot else {}
    interrog_kw = {"stamp_loop": prog.loop_name} if prog.stamp else {}
    ev = prog.interrogation
    acq = {"transfer_data": "now", "ch_data_ops": list(C.MREF_CH_OPS), "board_data_ops": list(C.MREF_BOARD_OPS),
           "return_data_type": "ch_vals,board_val", "host_data_ops": C.MREF_HOST_OP_FRAME}
    with t.startLoop(name=name, endVal=1) as top:
        keep = t.condUserFlagIsSet(flag_num=run_raw, init_flag_on_loop_entry=1)
        with top.beginWhileLoop(name=f"{name}_passes", conds=keep, maxIters=prog.max_passes(n_frames)) as passes:
            end_val = int(prog.n_locs)
            if prog.locs_per_partition is not None and end_val != int(prog.locs_per_partition):
                raise ValueError(f"location loop endVal {end_val} != locs_per_partition {prog.locs_per_partition}")
            with passes.startLoop(name=prog.loop_name, endVal=end_val) as locs:
                with locs.beginSyncCmd(name=f"{name}__interrogation", allow_bg_rcv_ops=0, **interrog_kw) as s:
                    _emit_event(s, ev, acq, lambda s=s: s.at_sec(prog.interrog_slot_s))
                fire = t.condAnd(t.condUserFlagIsSet(flag_num=fire_raw), t.condUserFlagIsSet(flag_num=run_raw))
                with locs.beginIf(name=f"{name}_if_fire", conds=fire) as br:
                    with br.beginSyncCmd(name=f"{name}__treat", allow_bg_rcv_ops=0, **treat_kw) as s:
                        s.at_usec(0)
                        kw = {"live_offset": True} if prog.live_offset else {}
                        if prog.treat_pressure_mpa is not None:
                            kw["pressure"] = float(prog.treat_pressure_mpa)
                        else:
                            kw["ct"] = float(prog.treat_ct_s)
                        s.fireAt(loc=prog.loop_name, elements=np.asarray(prog.treat_elements, dtype=int), **kw)
                        if prog.readback_elements:
                            s.at_sec(READBACK_AT_S)
                            s.beginDataAcq(reclen=READBACK_RECLEN, sampling_freq=ev.fs_hz, gain=ev.gain_db,
                                           elements=list(map(int, prog.readback_elements)),
                                           transfer_data="after_loop", loop_id=name)
                        s.at_sec(prog.treat_slot_s)
                with locs.beginElse(name=f"{name}_else_idle") as br:
                    with br.beginSyncCmd(name=f"{name}__idle", allow_bg_rcv_ops=0) as s:
                        s.at_sec(prog.treat_slot_s)


def init_flags(t) -> None:
    """FIRE cleared before the treatment executes (comm-socket write, safe while nothing runs;
    RUN is set by the while loop on entry).

    :param t: connected Transducer, not executing
    :type t: histotripsy Transducer
    :rtype: None
    """
    t.setUserFlag(C.MREF_FIRE_FLAG, 0, is_demo_flag=True)


# ---- synthetic counterparts -------------------------------------------------------------------
def _syn_stamps(bv: np.ndarray, s: int, frame: int, prog: TreatProgram, lag: dict, stale: dict,
                bcount: dict, bare: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One frame's emulated board stamps (stamp_loop_idx, stamp_count, stamp_flags), -1 = no
    header, 0 / 0 / 0 when the program is unstamped. ``lag`` {board: f0}: from frame f0 the board
    reports the previous frame's stamp; ``stale`` {board: f0}: its counter does not advance at
    frame f0; ``bare`` {board: f0}: its header at frame f0 is unstamped (stamp_flags 0)."""
    nb = len(bv)
    have = np.isfinite(np.asarray(bv, float)).any(axis=1)
    idx, cnt = np.full(nb, -1, np.int64), np.full(nb, -1, np.int64)
    flg = np.where(have, C.STAMP_FLAG_PRESENT, -1).astype(np.int64)
    for b in np.flatnonzero(have):
        b = int(b)
        if stale.get(b) != frame:
            bcount[b] = bcount.get(b, 0) + 1
        late = b in lag and frame >= lag[b]
        idx[b] = ((s - 1) % prog.n_locs) if late else s
        cnt[b] = bcount.get(b, 0) - (1 if late else 0)
        if (bare or {}).get(b) == frame:
            idx[b], cnt[b], flg[b] = 0, 0, 0
    if not prog.stamp:
        idx[have], cnt[have], flg[have] = 0, 0, 0
    return idx, cnt, flg


def run_comp_synthetic(src, name: str, prog: TreatProgram, n_frames: int, rng: np.random.Generator,
                       poll: Callable[[], None], live_sink: Callable | None = None) -> SegmentData:
    """The treatment loop on array_io.SyntheticSource, in wall time and causal: frame f fires at
    max(previous frame end, host decision + MREF_SYN_RESUME_S); its interrogation is rendered at the
    pose of its fire time once the result is due, scored against the loaded slots
    (board_multi_norms), handed to the controller, and its stamp applied the way the boards would
    (flags level, the ``if`` reading FIRE and RUN, RUN re-read at a pass end). What the emulated
    boards fired is kept apart from the controller's own log ("board_fires") so a test can compare.

    Resumes are a FIFO: each frame's hold consumes the oldest unconsumed stamp. Faults, from
    ``prog.meta["syn_faults"]`` = {"lose": frames, "duplicate": frames, "late_resume": frames}
    (board frame indices), "stamp_lag", "stamp_stale" and "stamp_unflagged" {board: frame} (_syn_stamps);
    with ``prog.readback_elements``, "readback_stale" {board: frame} (from that frame the board fires
    with the partition or offset of its previous fire, at its own current location, as if it
    applied one resume late), "readback_skip" {board: frame} (the board does not fire its first
    fire at or after that frame), "readback_loc_ahead" {board: frame} (from that frame the board
    fires one location ahead, (s + 1) mod N) and "readback_extra" {board: frame} (the board fires on
    its first withheld frame at or after that frame).
    A late resume: the result reaches the controller on time but its stamp
    is held up past the timeout, so the replay releases that frame (levels unchanged) and the stamp
    lands on the next frame's hold, as does every later one.
    a lost result never reaches the controller, the boards wait MREF_SYN_ARRAY_TIMEOUT_S and the
    backend's replay leaves every level as it was (module docstring; with ``prog.one_shot`` FIRE
    was zeroed after the last treatment pulse, so the replayed frame withholds); a duplicated result is
    handed to the controller twice, and its second resume is latched by the boards for the next
    frame, so from then on each frame runs on the previous frame's stamp.

    Branches as build_treat_program builds them: ``if FIRE and RUN`` treat (one-shot: FIRE zeroed
    after the pulse), ``else`` idle, each one treat slot. extra["board_frame_s"] is the program's
    own duration of each frame (interrogation + branch) and extra["hold_s"] the wait at the
    interrogation for the resume; the wall-clock frame is their sum (the synthetic's render time
    lands in the hold).

    :param src: synthetic source with ``_ref_wfs`` loaded
    :type src: array_io.SyntheticSource
    :param name: loop name
    :type name: str
    :param prog: program description
    :type prog: TreatProgram
    :param n_frames: frame cap (whole passes)
    :type n_frames: int
    :param rng: noise generator
    :type rng: numpy Generator
    :param poll: called while waiting (raise to abort)
    :type poll: callable
    :param live_sink: frames_sink(chunk) at most every config.LIVE_FLUSH_S and after an abort
    :type live_sink: callable or None
    :returns: segment; live = {"frames": controller table, "board_fires": emulated board fires
        [, "steer_readback": rows as array_io's, plus "syn_frame", the frame each row fired on]}
    :rtype: SegmentData
    """
    refs = getattr(src, "_ref_wfs", None)
    if refs is None:
        raise RuntimeError("treatment before the K references were loaded")
    ev, ctrl = prog.interrogation, prog.controller
    first_tx = min(g.at_s for g in ev.tx)
    h0 = h1 = time.perf_counter()
    src.seg_h1 = h1
    flags = {C.MREF_RUN_FLAG: 1, C.MREF_FIRE_FLAG: 0}
    part, off = 0, (0.0, 0.0, 0.0)
    fires: dict = {"frame": [], "loc": [], "partition": [], "offset_mm": [], "host_t": []}
    t_fire, true_p, true_R, frame_s, hold_s = [], [], [], [], []
    st = {"flushed": 0, "t_flush": time.perf_counter()}

    def flush() -> None:
        if live_sink is None:
            return
        chunk = ctrl.rows_since(st["flushed"])
        if chunk is not None:
            live_sink({**chunk, "host_t_before": h0, "host_t_after": h1})
            st["flushed"] = ctrl.n_rows

    t_next = h1 + src.start_latency_s
    frame = 0
    faults = prog.meta.get("syn_faults") or {}
    lose, dup = set(faults.get("lose", ())), set(faults.get("duplicate", ()))
    late = set(faults.get("late_resume", ()))
    lag = {int(b): int(f0) for b, f0 in (faults.get("stamp_lag") or {}).items()}       # board -> from frame
    stale = {int(b): int(f0) for b, f0 in (faults.get("stamp_stale") or {}).items()}   # board -> at frame
    bare = {int(b): int(f0) for b, f0 in (faults.get("stamp_unflagged") or {}).items()}  # board -> at frame
    bcount: dict = {}
    pending: list = []
    rb_on = bool(prog.readback_elements)
    rb_boards = np.unique(src.channels.board) if rb_on else np.zeros(0, int)
    rb_stale = {int(b): int(f0) for b, f0 in (faults.get("readback_stale") or {}).items()}
    rb_skip = {int(b): int(f0) for b, f0 in (faults.get("readback_skip") or {}).items()}
    rb_ahead = {int(b): int(f0) for b, f0 in (faults.get("readback_loc_ahead") or {}).items()}
    rb_extra = {int(b): int(f0) for b, f0 in (faults.get("readback_extra") or {}).items()}
    rb: dict = {"board": [], "pulse": [], "steering_idx": [], "steering_m": [], "board_t": [], "syn_frame": []}
    rb_prev: dict = {}                                                    # board -> its previous fire's (partition, offset_mm)
    rb_n: dict = {}                                                       # board -> records so far

    def rb_emit(b: int, use: tuple, s: int, frame: int, t_b: float) -> None:
        """One emulated readback record: board b fired at (partition, offset_mm) ``use``, location s."""
        if b in rb_ahead and frame >= rb_ahead[b]:
            s = (s + 1) % prog.n_locs
        idx = use[0] * prog.n_locs + s if prog.locs_per_partition is not None else s
        m = np.asarray(prog.steer_table_m, float)[idx] + np.asarray(use[1], float) * 1e-3   # (3,) m
        for key, val in (("board", b), ("pulse", rb_n.get(b, 0)), ("steering_idx", idx), ("steering_m", m),
                         ("board_t", t_b + 100.0 * (b + 1)), ("syn_frame", frame)):
            rb[key].append(val)
        rb_n[b] = rb_n.get(b, 0) + 1

    def rb_live(aborted: bool) -> dict:
        rows = {k: np.asarray(v, float if k in ("steering_m", "board_t") else np.int64) for k, v in rb.items()}
        rows["steering_m"] = rows["steering_m"].reshape(-1, 3)
        return {"steer_readback": rows,
                "steer_readback_info": readback_info(len(rb["board"]), ctrl.n_fired * len(rb_boards), False, aborted)}
    stalls = src.loop_stalls
    stalls.begin()
    try:
        for _ in range(prog.max_passes(n_frames)):
            for s in range(prog.n_locs):
                tf = t_next + first_tx
                t_res = tf + src.result_latency_s
                while time.perf_counter() < t_res:
                    stalls.tick()
                    poll()
                    time.sleep(min(0.002, max(0.0, t_res - time.perf_counter())))
                p, R = src._states(np.array([tf]))
                w = src.model.render(ev, p, R, rng=rng)
                bv = board_multi_norms(w, refs, src.channels)[0]
                bst = _syn_stamps(bv, s, frame, prog, lag, stale, bcount, bare)
                if frame not in lose:
                    pending.append(ctrl.on_frame(t_res, frame, bv, bst))
                    if frame in dup:
                        pending.append(ctrl.on_frame(time.perf_counter(), frame, bv, bst))
                if pending and frame not in late:
                    stamp = pending.pop(0)
                    flags[stamp.flag] = int(stamp.value)
                    if stamp.partition is not None:
                        part = int(stamp.partition)
                    if stamp.offset_mm is not None:
                        off = tuple(float(v) for v in stamp.offset_mm)
                    t_free = max(t_next + prog.interrog_slot_s, time.perf_counter() + C.MREF_SYN_RESUME_S)
                else:                                                     # array timeout, replay: levels unchanged
                    if frame in late:
                        late.discard(frame)                                    # its stamp stays queued: lands next frame
                    t_free = t_res + C.MREF_SYN_ARRAY_TIMEOUT_S
                    while time.perf_counter() < t_free:
                        poll()
                        time.sleep(min(0.002, max(0.0, t_free - time.perf_counter())))
                if flags[C.MREF_FIRE_FLAG] and flags[C.MREF_RUN_FLAG]:
                    for key, val in (("frame", frame), ("loc", s), ("partition", part), ("offset_mm", off),
                                     ("host_t", t_free)):
                        fires[key].append(val)
                    for b in rb_boards:
                        b = int(b)
                        if b in rb_skip and frame >= rb_skip[b]:
                            del rb_skip[b]
                            continue
                        use = (part, off)
                        if b in rb_stale and frame >= rb_stale[b]:
                            use = rb_prev.get(b, use)
                        rb_prev[b] = (part, off)
                        rb_emit(b, use, s, frame, t_free)
                    if prog.one_shot:
                        flags[C.MREF_FIRE_FLAG] = 0                            # cleared after the pulse, board-side
                else:
                    for b in [b for b, f0 in rb_extra.items() if frame >= f0]:
                        del rb_extra[b]
                        rb_emit(b, (part, off), s, frame, t_free)
                t_next = t_free + prog.treat_slot_s                        # treat or else-idle: one slot either way
                frame_s.append(prog.interrog_slot_s + prog.treat_slot_s)
                hold_s.append(t_free - prog.interrog_slot_s - (tf - first_tx))
                t_fire.append(tf)
                true_p.append(p[0])
                true_R.append(R[0])
                frame += 1
                if time.perf_counter() - st["t_flush"] >= C.LIVE_FLUSH_S:
                    flush()
                    st["t_flush"] = time.perf_counter()
            if not flags[C.MREF_RUN_FLAG]:
                break
    except BaseException:
        stalls.end()
        flush()
        if rb_on and live_sink is not None:
            live_sink(rb_live(True))                                    # rows so far, marked partial
        raise
    stalls.end()
    h2 = time.perf_counter()
    board_fires = {"frame": np.asarray(fires["frame"], np.int64), "loc": np.asarray(fires["loc"], np.int64),
                   "partition": np.asarray(fires["partition"], np.int64),
                   "offset_mm": np.asarray(fires["offset_mm"], float).reshape(-1, 3),
                   "host_t": np.asarray(fires["host_t"], float)}
    extra = {"true_host_fire_t": np.asarray(t_fire, float), "true_p": np.asarray(true_p, float).reshape(-1, 3),
             "true_R": np.asarray(true_R, float).reshape(-1, 3, 3), "board_frame_s": np.asarray(frame_s, float),
             "hold_s": np.asarray(hold_s, float)}
    live = {"frames": ctrl.table(), "board_fires": board_fires}
    if rb_on:
        live.update(rb_live(False))
    return SegmentData(name, [ev.name], frame, {}, np.zeros((0, len(src.channels))), h0, h1, h2,
                       np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 2)), extra, True, live)


def run_check_synthetic(src, name: str, ev: EventSpec, n_iter: int, prf_hz: float, rng: np.random.Generator,
                        poll: Callable[[], None]) -> SegmentData:
    """Check pulses on the synthetic source (not paced): rendered at the current pose, scored against
    the loaded slots; distances only, as the real check program (build_check_program).

    :param src: synthetic source with ``_ref_wfs`` loaded
    :type src: array_io.SyntheticSource
    :param name: loop name
    :type name: str
    :param ev: the interrogation event
    :type ev: EventSpec
    :param n_iter: pulses
    :type n_iter: int
    :param prf_hz: rate, Hz
    :type prf_hz: float
    :param rng: noise generator
    :type rng: numpy Generator
    :param poll: called once per block
    :type poll: callable
    :returns: segment; live = {"host_t", "pls_n", "board_vals"}
    :rtype: SegmentData
    """
    refs = getattr(src, "_ref_wfs", None)
    if refs is None:
        raise RuntimeError("check before the K references were loaded")
    h0 = h1 = time.perf_counter()
    t_fire = h1 + src.start_latency_s + np.arange(n_iter) / prf_hz
    p, R = src._states(t_fire)
    w = src.model.render(ev, p, R, rng=rng)
    poll()
    bv = board_multi_norms(w, refs, src.channels)
    live = {"host_t": t_fire + src.result_latency_s, "pls_n": np.arange(n_iter, dtype=np.int64), "board_vals": bv}
    return SegmentData(name, [ev.name], n_iter, {}, np.zeros((0, len(src.channels))), h0, h1, time.perf_counter(),
                       np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 2)),
                       {"true_host_fire_t": t_fire, "true_p": p, "true_R": R}, True, live)


__all__ = ["CaptureProgram", "STOP_STAMP", "Stamp", "TreatProgram", "board_multi_norms",
           "build_capture_program", "check_ct_limits", "check_pressure_ct", "ct_verdict", "print_ct", "build_check_program", "build_treat_program", "init_flags", "mref_distances",
           "run_check_synthetic", "run_comp_synthetic"]
