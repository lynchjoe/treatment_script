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

    Frame timing: the interrogation command lasts ``frame_period_s - treat_slot_s`` (treat.py sets
    it to the interrogation's minimum), then the treatment command, or on a withheld frame an idle
    command, of ``treat_slot_s``. The boards add the host's turnaround after every interrogation
    (they hold for the resume), so the frame rate is at most 1 / frame_period_s and is measured,
    not assumed (hw_loop.py).

    :ivar interrogation: the VPETS pulse
    :ivar n_locs: locations per pass (the for loop over the cube; loc index = its counter)
    :ivar frame_period_s: nominal frame period with a fire, s
    :ivar treat_slot_s: treatment command duration, s
    :ivar treat_ct_s: treatment charge time, s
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
    """
    interrogation: EventSpec
    n_locs: int
    frame_period_s: float
    treat_slot_s: float
    treat_ct_s: float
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

    @property
    def interrog_slot_s(self) -> float:
        """:returns: interrogation command duration, s
        :rtype: float
        """
        return self.frame_period_s - self.treat_slot_s

    def max_passes(self, n_frames: int) -> int:
        """:param n_frames: frame cap
        :type n_frames: int
        :returns: passes over the locations covering ``n_frames``
        :rtype: int
        """
        return max(1, math.ceil(int(n_frames) / self.n_locs))

    def validate(self, n_elements: int = C.N_ELEMENTS, high_ct_allowed: bool = False) -> None:
        """Refuse what the boards or the house limits would refuse.

        :param n_elements: valid element indices are 0..n_elements-1
        :type n_elements: int
        :param high_ct_allowed: 2 us <= ct < 3 us permitted (explicit operator flag)
        :type high_ct_allowed: bool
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
        if self.interrog_slot_s < self.interrogation.min_duration_s:
            raise ValueError(f"interrogation needs {self.interrogation.min_duration_s * 1e6:.0f} us, "
                             f"the frame leaves it {self.interrog_slot_s * 1e6:.0f} us")
        if self.treat_slot_s <= 0:
            raise ValueError("treatment slot must be > 0")
        el = np.asarray(self.treat_elements, int)
        if el.size == 0 or el.min() < 0 or el.max() >= n_elements or len(set(el.tolist())) != el.size:
            raise ValueError("treatment elements must be unique indices in 0..n_elements-1")
        if self.treat_ct_s >= C.CT_REFUSE_S:
            raise ValueError(f"treatment ct {self.treat_ct_s} s >= {C.CT_REFUSE_S} s is always refused")
        if self.treat_ct_s <= 0:
            raise ValueError("treatment ct must be > 0")
        if self.treat_ct_s >= C.CT_PERMISSION_S and not high_ct_allowed:
            raise ValueError(f"treatment ct {self.treat_ct_s} s >= {C.CT_PERMISSION_S} s needs --allow-high-ct")
        if self.readback_elements:
            rb = np.asarray(self.readback_elements, int)
            if rb.min() < 0 or rb.max() >= n_elements or len(set(rb.tolist())) != rb.size:
                raise ValueError("readback elements must be unique indices in 0..n_elements-1")
            end = READBACK_AT_S + READBACK_RECLEN / self.interrogation.fs_hz + C.EVENT_GUARD_S
            if end > self.treat_slot_s:
                raise ValueError(f"steering readback needs {end * 1e6:.0f} us of the treat slot, "
                                 f"it has {self.treat_slot_s * 1e6:.0f} us")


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
              if FIRE and RUN
                sync "treat" (treat_slot_s[, clear_user_flag_after=FIRE]): fireAt(loc=s_loop, ct,
                  elements[, live_offset]) at 0
              else
                sync "idle" (treat_slot_s): nothing, so a withheld frame lasts as long as a fired one

    The interrogation slot is the event's minimum, so the treatment pulse follows the measurement
    as closely as the host turnaround allows; the rest of the frame period is after the fire (or
    idle). The stop frame (RUN = 0) takes the else branch.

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
    prog.validate(int(t.nEls), high_ct_allowed)
    run_raw, fire_raw = USER_FLAG_DEMO_BASE + C.MREF_RUN_FLAG, USER_FLAG_DEMO_BASE + C.MREF_FIRE_FLAG
    if {run_raw, fire_raw} & set(C.CLIENT_RESERVED_RAW_FLAGS):
        raise ValueError(f"raw flags {run_raw}, {fire_raw} collide with the client's mute rule (config.py)")
    if prog.one_shot and not getattr(t, "is_dry", False) and not one_shot_supported():
        raise ValueError("one-shot FIRE needs beginSyncCmd(clear_user_flag_after=): not in the imported sukesChip")
    if prog.stamp and not getattr(t, "is_dry", False) and not stamp_supported():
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
                        s.fireAt(loc=prog.loop_name, ct=float(prog.treat_ct_s),
                                 elements=np.asarray(prog.treat_elements, dtype=int), **kw)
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
           "build_capture_program", "build_check_program", "build_treat_program", "init_flags", "mref_distances",
           "run_check_synthetic", "run_comp_synthetic"]
