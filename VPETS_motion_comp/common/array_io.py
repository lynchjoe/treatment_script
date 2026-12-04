"""Array acquisition: generic "pulse kinds", program building, buffered after_loop segments,
TTL trigger out, board-stamp capture, and a synthetic source with the same interface.

One loop iteration is an ordered list of :class:`EventSpec`. Each event is ONE sync
command (one receive per command): any number of transmit groups (element set, fire time,
charge time, focus point or unsteered, optional per-element delays), an optional TTL, and
a receive window on ALL elements, buffered on the boards (``transfer_data='after_loop'``)
and fetched when the loop ends. A run is split into segments (one loop execution each)
small enough for board memory and host RAM (:func:`segment_plan`).

Real-device code is :class:`TransducerSource` and :func:`build_program` only, and mirrors
the user's pig scripts (TF = ~/research/treatment_script/pig/17_19Nov2026/treatment_funcs.py,
TS = .../TREATMENTScript_20261117.py, both as refactored 2026-11-13; BENCH = .../dylan_bench_test.py,
DF = .../dylan_funcs.py)
and sukesChip (SC = ~/research/sukesChip/histotripsy). None of it has run here.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import config as C

logger = logging.getLogger(__name__)

CT_MAX_S = C.CT_PERMISSION_S   # s; ct >= this needs allow_high_ct (sukesChip CLAUDE.md 2: permission at >= 2 us)
_HIGH_CT_ALLOWED = False       # set only through allow_high_ct() by an explicit operator flag


def allow_high_ct(allowed: bool) -> None:
    """Permit 2 us <= ct < 3 us for this process (explicit operator flag only); ct >= 3 us is always refused.

    :param allowed: permission
    :type allowed: bool
    """
    global _HIGH_CT_ALLOWED
    _HIGH_CT_ALLOWED = bool(allowed)
CT_MIN_S = 120e-9          # s; liver minimum, enforced only in the GUI (claude-docs/arrays/liver.md)
AC_DELAY_MAX_S = 0xFFFE / 100e6   # s, setAberrationCorrectionDelays maximum (SC utils/domain/commands.py:262-265)


# ---- array geometry from the config CSV -----------------------------------------------
def _read_dev_table(csv_path: str) -> dict:
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    i = next(k for k, r in enumerate(rows) if r and r[0] == "devIdx")
    hdr = rows[i]
    data = [r[:len(hdr)] for r in rows[i + 1:] if r and r[0].strip()]
    arr = np.array([[float(x) if x.strip() else np.nan for x in r] for r in data])
    return dict(zip(hdr, arr.T))


def load_element_table(csv_path: str = C.LIVER_CONFIG_CSV) -> dict:
    """Every positioned element of the array config, indexed by devIdx.

    :param csv_path: liverArrayConfig.csv
    :type csv_path: str
    :returns: xyz_m (n_el, 3), board (n_el,), bad_tx, bad_rx (n_el,) bool, sync_lag (n_el,) ticks,
        reg_idx (n_el,) receive register (= slot of the board's data-proc f[] array)
    :rtype: dict
    """
    d = _read_dev_table(csv_path)
    el = (d["RXDev"] == 1) & (d["TXDev"] == 1) & np.isfinite(d["X"])
    idx = d["devIdx"][el].astype(int)
    n = idx.max() + 1
    if not np.array_equal(np.sort(idx), np.arange(n)):
        raise ValueError("element devIdx values are not 0..n-1")
    o = np.argsort(idx)
    pick = lambda k: d[k][el][o]
    return {"xyz_m": np.column_stack([pick("X"), pick("Y"), pick("Z")]), "board": pick("boardN").astype(int),
            "bad_tx": pick("BadTxDev") == 1, "bad_rx": pick("BadRxDev") == 1,
            "sync_lag": pick("SyncLagCorr").astype(int), "reg_idx": pick("RXRegIdx").astype(int)}


@dataclass(frozen=True)
class ChannelMap:
    """The stored receive channels (rows of every waveform array).

    :ivar element: global element number (devIdx) of each row, (n_ch,)
    :ivar xyz_m: position in A, (n_ch, 3) m
    :ivar board: board number, (n_ch,)
    :ivar sync_lag: SyncLagCorr, (n_ch,) ticks; record offset = SYNC_LAG_S_PER_TICK x this
    """
    element: np.ndarray
    xyz_m: np.ndarray
    board: np.ndarray
    sync_lag: np.ndarray
    reg_idx: np.ndarray | None = None      # receive register on its board (f[] slot of live results)
    tx_dead: tuple = ()                    # elements that do not transmit although not BadTxDev (calibration)

    def __len__(self) -> int:
        return len(self.element)

    def rx_offset_s(self) -> np.ndarray:
        """Each record starts this much EARLIER relative to its own transmit (liver, sync-lag
        compensation on; claude-docs/findings/acquisition/receive-sync-lag-correction-opposite-sign.md).
        Shift by it before any coherent use across channels.

        :returns: offsets, (n_ch,) s
        :rtype: ndarray
        """
        return C.SYNC_LAG_S_PER_TICK * self.sync_lag.astype(float)


RIM_N_CLUSTERS = 8         # rim-cluster rule, same as common/speckle_events.py (spec C.1)
RIM_N_SUB = 7
RIM_FRAC = 0.85


def rim_cluster_elements(k: int, tx_dead: tuple = C.TX_DEAD_ELEMENTS, csv_path: str = C.LIVER_CONFIG_CSV,
                         n_rim: int = RIM_N_CLUSTERS, n_sub: int = RIM_N_SUB, rim_frac: float = RIM_FRAC) -> np.ndarray:
    """The speckle rim-cluster rule (speckle_spec_final.md C.1, as in common/speckle_events.py):
    the ``n_sub`` elements nearest, in projected x-y, to rim_frac x (AX cos phi, AY sin phi),
    phi = 2 pi k / n_rim, among elements that transmit and receive (not BadTx/BadRx/dead).

    :param k: cluster index
    :type k: int
    :param tx_dead: non-transmitting elements
    :type tx_dead: tuple of int
    :returns: devIdx, nearest first
    :rtype: ndarray (n_sub,)
    """
    t = load_element_table(csv_path)
    xy = t["xyz_m"][:, :2]
    ok = ~t["bad_tx"] & ~t["bad_rx"]
    ok[list(tx_dead)] = False
    ax, ay = np.abs(xy).max(axis=0)
    phi = 2 * np.pi * k / n_rim
    pt = rim_frac * np.array([ax * np.cos(phi), ay * np.sin(phi)])
    idx = np.flatnonzero(ok)
    return idx[np.argsort(np.linalg.norm(xy[idx] - pt, axis=1), kind="stable")[:n_sub]]


def load_channel_map(csv_path: str = C.LIVER_CONFIG_CSV, max_channels: int | None = None, subset: str = "even",
                     elements: np.ndarray | None = None, tx_dead: tuple = C.TX_DEAD_ELEMENTS) -> ChannelMap:
    """Usable receive channels: elements not marked BadRxDev (238 on the liver array).

    Subsets (synthetic runs and tests): ``elements`` (explicit devIdx list, must be usable),
    else ``max_channels`` chosen by ``subset``: "even" = evenly spaced in devIdx (breaks the
    7-element rim clusters), "rim" = every rim-cluster element (56) first, the rest evenly.

    :param csv_path: liverArrayConfig.csv
    :type csv_path: str
    :param max_channels: number of channels to keep (None = all)
    :type max_channels: int or None
    :param subset: "even" or "rim"
    :type subset: str
    :param elements: explicit element list (overrides max_channels/subset)
    :type elements: array-like or None
    :param tx_dead: non-transmitting elements (calibration.tx_dead), stored on the map
    :type tx_dead: tuple of int
    :returns: channel map
    :rtype: ChannelMap
    """
    t = load_element_table(csv_path)
    usable = np.flatnonzero(~t["bad_rx"])
    if elements is not None:
        el = np.unique(np.asarray(elements, int))
        bad = np.setdiff1d(el, usable)
        if bad.size:
            raise ValueError(f"elements {bad.tolist()} are not usable receive channels")
    elif max_channels is None or max_channels >= len(usable):
        el = usable
    elif subset == "even":
        el = usable[np.linspace(0, len(usable) - 1, max_channels).round().astype(int)]
    elif subset == "rim":
        rim = np.unique(np.concatenate([rim_cluster_elements(k, tx_dead, csv_path) for k in range(RIM_N_CLUSTERS)]))
        if max_channels < len(rim):
            raise ValueError(f"the rim subset needs >= {len(rim)} channels")
        rest = np.setdiff1d(usable, rim)
        extra = rest[np.linspace(0, len(rest) - 1, max_channels - len(rim)).round().astype(int)] \
            if max_channels > len(rim) else np.zeros(0, int)
        el = np.union1d(rim, extra)
    else:
        raise ValueError(f"subset {subset!r} not 'even' or 'rim'")
    return ChannelMap(el, t["xyz_m"][el], t["board"][el], t["sync_lag"][el], t["reg_idx"][el], tuple(tx_dead))


# ---- events -------------------------------------------------------------------------------
@dataclass(frozen=True)
class TxGroup:
    """One fireAt: these elements fire together.

    :ivar elements: global element indices (a set; order only matters for ``delays_s``)
    :ivar at_s: time-cursor of the fire from the event's time zero, s
    :ivar ct_s: charge time, s
    :ivar focus_m: steering focus in A (m), or None = unsteered (``memidx=0``, zero phase delay)
    :ivar delays_s: extra per-element transmit delay in ``elements`` order, s, or None
    """
    elements: tuple
    at_s: float
    ct_s: float
    focus_m: tuple | None = None
    delays_s: tuple | None = None

    def to_dict(self) -> dict:
        return {"elements": list(map(int, self.elements)), "at_s": self.at_s, "ct_s": self.ct_s,
                "focus_m": None if self.focus_m is None else list(self.focus_m),
                "delays_s": None if self.delays_s is None else list(self.delays_s)}

    @classmethod
    def from_dict(cls, d: dict) -> "TxGroup":
        return cls(tuple(d["elements"]), float(d["at_s"]), float(d["ct_s"]),
                   None if d["focus_m"] is None else tuple(d["focus_m"]),
                   None if d["delays_s"] is None else tuple(d["delays_s"]))


@dataclass(frozen=True)
class EventSpec:
    """One pulse kind: one sync command, receiving on all usable elements.

    :ivar name: unique within an iteration; used in program and dataset names
    :ivar tx: transmit groups
    :ivar rx_start_s: receive start from the event's time zero, s
    :ivar rx_duration_s: receive length, s
    :ivar fs_hz: sampling rate, Hz (50 MHz / integer)
    :ivar gain_db: ADC gain, dB
    :ivar trigger: emit the TTL (trig TRIG_NUM) at ``trigger_at_s``
    :ivar trigger_at_s: TTL cursor, s (> 0)
    :ivar realtime_marker: also send each record realtime (``transfer_data=['now','after_loop']``) so
        the host stamps its arrival; UNTESTED on hardware, ~2 ms host turnaround per pulse
    :ivar rx_apply_user_ac: let per-element transmit delays also shift the receive start
        (``dont_apply_user_ac`` not set); default keeps every event on the same receive time base
    """
    name: str
    tx: tuple
    rx_start_s: float = C.RX_START_S
    rx_duration_s: float = C.RX_DURATION_S
    fs_hz: float = C.RX_FS_HZ
    gain_db: float = C.INTERROG_GAIN_DB
    trigger: bool = False
    trigger_at_s: float = C.TRIG_AT_S
    realtime_marker: bool = False
    rx_apply_user_ac: bool = False

    @property
    def n_samples(self) -> int:
        """:returns: samples per record
        :rtype: int
        """
        return int(round(self.rx_duration_s * self.fs_hz))

    @property
    def min_duration_s(self) -> float:
        """:returns: shortest sync-command duration: receive end + EVENT_GUARD_S, s
        :rtype: float
        """
        last = max([g.at_s for g in self.tx] + [self.trigger_at_s if self.trigger else 0.0])
        return max(self.rx_start_s + self.rx_duration_s, last) + C.EVENT_GUARD_S

    @property
    def has_delays(self) -> bool:
        return any(g.delays_s is not None for g in self.tx)

    def record_bytes(self) -> int:
        """:returns: board-buffer bytes per channel per pulse (samples + preamble)
        :rtype: int
        """
        return 2 * self.n_samples + C.BULK_PREAMBLE_BYTES

    def validate(self, n_elements: int = C.N_ELEMENTS) -> None:
        """Refuse events the boards would refuse or that break the house limits.

        :param n_elements: valid element indices are 0..n_elements-1
        :type n_elements: int
        :raises ValueError: on any problem
        """
        div = 50e6 / self.fs_hz
        if abs(div - round(div)) > 1e-9 or round(div) < 1:
            raise ValueError(f"{self.name}: fs {self.fs_hz} Hz is not 50 MHz / integer")
        if not 0 < self.n_samples <= 32767:
            raise ValueError(f"{self.name}: {self.n_samples} samples outside (0, 32767]")
        if not self.tx:
            raise ValueError(f"{self.name}: no transmit group")
        seen: set = set()
        for g in self.tx:
            el = np.asarray(g.elements, int)
            if el.size == 0 or el.min() < 0 or el.max() >= n_elements:
                raise ValueError(f"{self.name}: element index outside 0..{n_elements - 1}")
            if len(set(el.tolist())) != el.size:
                raise ValueError(f"{self.name}: repeated element in a group")
            if seen & set(el.tolist()):
                raise ValueError(f"{self.name}: groups overlap; one fire per element per event")
            seen |= set(el.tolist())
            if g.ct_s >= C.CT_REFUSE_S:
                raise ValueError(f"{self.name}: ct {g.ct_s} s >= {C.CT_REFUSE_S} s is always refused")
            if g.ct_s < CT_MIN_S:
                raise ValueError(f"{self.name}: ct {g.ct_s} s below the liver minimum {CT_MIN_S} s")
            if g.ct_s >= C.CT_PERMISSION_S and not _HIGH_CT_ALLOWED:
                raise ValueError(f"{self.name}: ct {g.ct_s} s >= {C.CT_PERMISSION_S} s needs the explicit "
                                 "--allow-high-ct override (permission at >= 2 us)")
            if g.at_s < 0:
                raise ValueError(f"{self.name}: negative fire time")
            if g.focus_m is not None and (len(g.focus_m) != 3 or np.max(np.abs(g.focus_m)) > 0.327):
                raise ValueError(f"{self.name}: focus must be 3 numbers within +/-327 mm")
            if g.delays_s is not None:
                d = np.asarray(g.delays_s, float)
                if d.shape != el.shape or d.min() < 0 or d.max() > AC_DELAY_MAX_S:
                    raise ValueError(f"{self.name}: delays_s must match elements and lie in [0, {AC_DELAY_MAX_S}] s")
        if self.trigger and self.trigger_at_s <= 0:
            raise ValueError(f"{self.name}: TTL cursor must be > 0 (two edges at cursor 0 collide)")
        if self.rx_start_s < 0:
            raise ValueError(f"{self.name}: negative receive start")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["tx"] = [g.to_dict() for g in self.tx]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EventSpec":
        d = dict(d)
        d["tx"] = tuple(TxGroup.from_dict(g) for g in d["tx"])
        return cls(**d)


def interrogation_event(name: str = "interrogation", ct_s: float = C.INTERROG_CT_S,
                        rx_start_s: float = C.RX_START_S, rx_duration_s: float = C.RX_DURATION_S,
                        fs_hz: float = C.RX_FS_HZ, gain_db: float = C.INTERROG_GAIN_DB,
                        trigger: bool = True) -> EventSpec:
    """The current pig interrogation pulse: 8 interleaved groups (every 8th element), each
    steered to its own focus and fired 0-1.21 us apart (TF:686-711, commands TF:123-136).

    :param name: event name
    :type name: str
    :param ct_s: charge time, s (pig 0.4 us)
    :type ct_s: float
    :param rx_start_s: receive start, s
    :type rx_start_s: float
    :param rx_duration_s: receive length, s
    :type rx_duration_s: float
    :param fs_hz: sampling rate, Hz
    :type fs_hz: float
    :param gain_db: ADC gain, dB
    :type gain_db: float
    :param trigger: TTL per pulse (DF:73-75)
    :type trigger: bool
    :returns: event
    :rtype: EventSpec
    """
    groups = tuple(TxGroup(tuple(range(m, C.N_ELEMENTS, C.INTERROG_N_GROUPS)), float(C.INTERROG_FIRE_US[m]) * 1e-6,
                           ct_s, tuple(C.INTERROG_LOC_MM[m] * 1e-3)) for m in range(C.INTERROG_N_GROUPS))
    return EventSpec(name, groups, rx_start_s, rx_duration_s, fs_hz, gain_db, trigger)


def iteration_layout(events: list[EventSpec], prf_hz: float) -> list[float]:
    """Sync-command durations so one iteration lasts 1/prf: each event gets its minimum,
    the last one the remainder. The boards add a per-command overhead on top (~58 us, +32
    with a receive; claude-docs/findings/timing/intercommand-budget-retune.md), so the
    achieved iteration period is slightly longer; the board stamps record the truth.

    :param events: events in firing order
    :type events: list of EventSpec
    :param prf_hz: iteration rate
    :type prf_hz: float, Hz
    :returns: durations, s
    :rtype: list of float
    """
    names = [e.name for e in events]
    if len(set(names)) != len(names):
        raise ValueError("event names must be unique")
    mins = [e.min_duration_s for e in events]
    T = 1.0 / prf_hz
    if sum(mins) > T:
        raise ValueError(f"events need {sum(mins) * 1e3:.3f} ms > 1/PRF = {T * 1e3:.3f} ms")
    return mins[:-1] + [T - sum(mins[:-1])]


def segment_plan(events: list[EventSpec], n_iter_total: int, n_ch: int, host_limit: bool = True) -> tuple[int, int]:
    """Iterations per segment and segment count.

    Board limit: the loop's records per channel must fit BOARD_FILL_FRACTION of the 64 MiB
    per-channel partition less the buffer-full margin (config.PARTITION_BYTES_CH,
    FULL_MARGIN_BYTES), because the liver client hangs if the buffer fills inside a loop.
    Host limit (``host_limit``, in-memory segments only): MAX_SEGMENT_HOST_BYTES of int16
    waveforms. Streamed raw segments (session) pass ``host_limit=False``. Equal lengths.

    :param events: events per iteration
    :type events: list of EventSpec
    :param n_iter_total: iterations wanted
    :type n_iter_total: int
    :param n_ch: stored channels
    :type n_ch: int
    :param host_limit: also bound by host RAM
    :type host_limit: bool
    :returns: (iterations per segment, number of segments)
    :rtype: tuple of int
    """
    cap = board_max_iterations(events)
    if host_limit:
        cap = min(cap, int(C.MAX_SEGMENT_HOST_BYTES // (n_ch * sum(2 * e.n_samples for e in events))))
    cap = max(1, cap)
    n_seg = max(1, math.ceil(n_iter_total / cap))
    return math.ceil(n_iter_total / n_seg), n_seg


def board_max_iterations(events: list[EventSpec]) -> int:
    """:param events: events per iteration
    :type events: list of EventSpec
    :returns: iterations one after_loop segment may hold under the board-fill cap
    :rtype: int
    """
    per_iter_board = sum(e.record_bytes() for e in events)
    return int(C.BOARD_FILL_FRACTION * (C.PARTITION_BYTES_CH - C.FULL_MARGIN_BYTES) // per_iter_board)


def segment_report(events: list[EventSpec], prf_hz: float, n_ch: int = 238) -> dict:
    """Planning numbers for a raw event list: the longest board-limited segment and its transfer.

    Transfer at BULK_RATE_BYTES_S (all 260 receive channels travel, liver bench 308 Mb/s);
    disk at DISK_WRITE_BYTES_S for the stored channels. Both are estimates.

    :param events: events per iteration
    :type events: list of EventSpec
    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param n_ch: stored channels
    :type n_ch: int
    :returns: iterations, seconds of acquisition, bytes per iteration (board, per channel),
        segment bytes over the wire, transfer seconds, disk seconds, duty (acq / (acq + transfer))
    :rtype: dict
    """
    n_it = board_max_iterations(events)
    per_ch = sum(e.record_bytes() for e in events)
    wire = n_it * per_ch * C.N_ELEMENTS
    disk = n_it * n_ch * sum(2 * e.n_samples for e in events)
    acq = n_it / prf_hz
    xfer = wire / C.BULK_RATE_BYTES_S
    return {"prf_hz": prf_hz, "events": len(events), "iterations": n_it, "acq_s": acq, "bytes_per_iter_per_ch": per_ch,
            "wire_bytes": wire, "transfer_s": xfer, "disk_s": disk / C.DISK_WRITE_BYTES_S,
            "duty": acq / (acq + xfer)}


# ---- segment data -----------------------------------------------------------------
@dataclass
class SegmentData:
    """One loop execution, pulses in firing order (iteration-major, then event).

    :ivar program: loop name
    :ivar event_names: events per iteration, in order
    :ivar n_iter: iterations
    :ivar wfs: event name -> (n_iter, n_ch, n_samples) int16; EMPTY when the records were
        streamed to a sink (``extra["streamed"]``) or the segment is live-mode scores
    :ivar board_t: per-channel CLOCK_MONOTONIC stamp of each record, (n_pulses, n_ch) s (raw);
        (0, n_ch) when streamed or live test
    :ivar host_t_before: perf_counter just before executeCommand, s
    :ivar host_t_after: perf_counter just after executeCommand returned, s
    :ivar host_t_done: perf_counter when completion and every page were in, s
    :ivar page_host_t: perf_counter at each page's onData, (n_pages,) s
    :ivar page_n: pulses per page, (n_pages,)
    :ivar marks: realtime-marker arrivals: (k, 2) [host perf_counter s, pulse index]
    :ivar extra: per-pulse board metadata (reclens, gain_db, steering_m) and flags
    :ivar complete: every expected pulse arrived
    :ivar live: live mode only. Test: {"host_t" (n,), "pls_n" (n,), "board_vals" (n, n_boards, 10)
        float32, "ch_vals" (n, n_ch) float32, "score" (n,) float64}. Reference: {"reference": dict
        from the reference chooser}
    """
    program: str
    event_names: list
    n_iter: int
    wfs: dict
    board_t: np.ndarray
    host_t_before: float
    host_t_after: float
    host_t_done: float
    page_host_t: np.ndarray
    page_n: np.ndarray
    marks: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    extra: dict = field(default_factory=dict)
    complete: bool = True
    live: dict | None = None

    @property
    def n_pulses(self) -> int:
        return self.n_iter * len(self.event_names)

    def event_index(self) -> np.ndarray:
        """:returns: event index of each pulse, (n_pulses,)
        :rtype: ndarray
        """
        return np.tile(np.arange(len(self.event_names)), self.n_iter)


def split_pulses(stack: np.ndarray, events: list[EventSpec]) -> dict:
    """Pulse-ordered records (n_pulses, n_ch, n_max) -> per-event arrays trimmed to each
    event's own length (the bulk buffer pads every record to the longest).

    :param stack: records in firing order
    :type stack: ndarray (n_iter * K, n_ch, >= max n_samples) int16
    :param events: events per iteration
    :type events: list of EventSpec
    :returns: name -> (n_iter, n_ch, n_samples) int16
    :rtype: dict
    """
    K = len(events)
    return {e.name: np.ascontiguousarray(stack[k::K, :, :e.n_samples]) for k, e in enumerate(events)}


# ---- live-mode arithmetic (board emulation and mapping) ------------------------------
N_DPROC_F = 10                 # floats in a board's DATAProcResultHeaderMsg_t (SC utils/clientObjects/structures.py:1344-1353)
BOARD_SUM_SLOT = 8             # f[8] = per-board sum (DPF:1245-1256, RGH:245)


def board_norms(wfs: np.ndarray, ref: np.ndarray, channels: ChannelMap, n_boards: int = 34) -> np.ndarray:
    """What ch op 6 + board op 0 return, emulated: per channel the exact int64 sum of squared
    differences cast to float32 (perChSumSqDiff_f -> (float), DPF:628-636, 756-775), placed at
    f[register]; per board f[8] = float32 running sum over its channels (DPF:1245-1256).
    Boards with no stored channel are NaN.

    :param wfs: records, (n, n_ch, n_samples) int16
    :type wfs: ndarray
    :param ref: reference record, (n_ch, n_samples) int16
    :type ref: ndarray
    :param channels: stored channels (reg_idx required)
    :type channels: ChannelMap
    :param n_boards: boards in the result array
    :type n_boards: int
    :returns: per-board f[] arrays, (n, n_boards, 10) float32
    :rtype: ndarray
    """
    d = np.asarray(wfs).astype(np.int64) - np.asarray(ref).astype(np.int64)[None]
    ch = np.einsum("ncs,ncs->nc", d, d).astype(np.float32)               # (n, n_ch)
    out = np.full((len(ch), n_boards, N_DPROC_F), np.nan, np.float32)
    for b in np.unique(channels.board):
        m = np.flatnonzero(channels.board == b)
        out[:, b, :] = 0.0
        out[:, b, channels.reg_idx[m]] = ch[:, m]
        acc = np.zeros(len(ch), np.float32)
        for slot in range(8):
            acc = (acc + out[:, b, slot]).astype(np.float32)
        out[:, b, BOARD_SUM_SLOT] = acc
    return out


def live_ch_vals(board_vals: np.ndarray, channels: ChannelMap) -> np.ndarray:
    """Per-channel values of the stored channels out of per-board f[] arrays.

    Slot = the element's receive register (liverArrayConfig.csv RXRegIdx): ASSUMED to be the
    board's channel index in the data-proc loop; hw_checkout.py "live_check" verifies it.

    :param board_vals: (n, n_boards, 10) float32
    :type board_vals: ndarray
    :param channels: stored channels
    :type channels: ChannelMap
    :returns: (n, n_ch) float32
    :rtype: ndarray
    """
    return board_vals[:, channels.board, channels.reg_idx]


def live_score(board_vals: np.ndarray, expected_boards: np.ndarray | None = None) -> np.ndarray:
    """Sum of the per-board f[8] values (RGH:242-245), float64. FAILS SAFE: a pulse missing any
    expected board's value is NaN (invalid), and every decision in vpets treats NaN as "not in
    reference" and counts it (vpets.n_invalid). A silent board would otherwise add 0 and pull the
    score toward "in reference".

    :param board_vals: (n, n_boards, 10) float32
    :type board_vals: ndarray
    :param expected_boards: boards that must answer (None: every board that answered at least once)
    :type expected_boards: ndarray or None
    :returns: (n,) float64, NaN for invalid pulses
    :rtype: ndarray
    """
    v = board_vals[:, :, BOARD_SUM_SLOT].astype(np.float64)
    if expected_boards is None:
        expected_boards = np.flatnonzero(np.isfinite(v).any(axis=0))
    v = v[:, np.asarray(expected_boards, int)]
    out = v.sum(axis=1)
    out[~np.isfinite(v).all(axis=1)] = np.nan
    return out


def live_chunk(host_t: np.ndarray, pls_n: np.ndarray, board_vals: np.ndarray, channels: ChannelMap) -> dict:
    """Live results in the layout of SegmentData.live (and runfile.RunWriter.live_sink).

    :param host_t: arrival perf_counter, (n,) s
    :type host_t: ndarray
    :param pls_n: board pulse numbers, (n,)
    :type pls_n: ndarray
    :param board_vals: (n, n_boards, 10) float32
    :type board_vals: ndarray
    :param channels: stored channels
    :type channels: ChannelMap
    :returns: {"host_t", "pls_n", "board_vals", "ch_vals", "score"}
    :rtype: dict
    """
    bv = np.asarray(board_vals, np.float32)
    if bv.ndim != 3:
        bv = np.zeros((0, 34, N_DPROC_F), np.float32)
    return {"host_t": np.asarray(host_t, float), "pls_n": np.asarray(pls_n, np.int64), "board_vals": bv,
            "ch_vals": live_ch_vals(bv, channels), "score": live_score(bv, np.unique(channels.board))}


# ---- real hardware ------------------------------------------------------------------------
def _emit_event(s, e: EventSpec, acq: dict, close_cursor: Callable[[], None]) -> None:
    """One event's commands inside an open sync block (TF:123-136, DF:73-76)."""
    if e.has_delays:
        el = np.concatenate([np.asarray(g.elements, int) for g in e.tx if g.delays_s is not None])
        dl = np.concatenate([np.asarray(g.delays_s, float) for g in e.tx if g.delays_s is not None])
        s.setAberrationCorrectionDelays(ac_delays=list(dl), elements=list(map(int, el)))
    for g in e.tx:
        s.at_usec(g.at_s * 1e6)                                                            # TF:125
        if g.focus_m is None:
            s.fireAt(memidx=0, ct=g.ct_s, elements=np.asarray(g.elements, dtype=int))
        else:
            s.fireAt(loc=tuple(float(v) * 1e3 for v in g.focus_m),                        # mm, as TF:126
                     ct=g.ct_s, elements=np.asarray(g.elements, dtype=int))               # TF:127-128
    if e.trigger:
        s.at_usec(e.trigger_at_s * 1e6)                                                    # DF:73-74
        s.setTrig(trig_num=C.TRIG_NUM, duration=C.TRIG_DURATION_S)                         # DF:75
    s.at_usec(e.rx_start_s * 1e6)                                                          # TF:129
    kw = dict(duration=e.rx_duration_s, sampling_freq=e.fs_hz, gain=e.gain_db, **acq)      # TF:130-135
    if e.has_delays and not e.rx_apply_user_ac:
        kw["dont_apply_user_ac"] = True
    s.beginDataAcq(**kw)
    close_cursor()


def build_program(t, name: str, events: list[EventSpec], prf_hz: float, n_iter: int) -> None:
    """Upload one loop of ``n_iter`` iterations of ``events`` (raw mode).

    Mirrors the pig reference loop TF:121-136 (startLoop / beginSyncCmd / at_usec + fireAt
    per group / at_usec + beginDataAcq(after_loop) / set_prf) and the TTL of DF:73-75.
    Multi-event iterations close each command with ``at_sec(duration)`` (DF:76) instead
    of ``set_prf``. Per-element delays use ``setAberrationCorrectionDelays`` (UNTESTED here).

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param name: loop name
    :type name: str
    :param events: events per iteration
    :type events: list of EventSpec
    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param n_iter: iterations
    :type n_iter: int
    """
    durations = iteration_layout(events, prf_hz)
    for e in events:
        e.validate(int(t.nEls))
    with t.startLoop(name=name, endVal=int(n_iter)) as lp:                                    # TF:122
        for e, dur in zip(events, durations):
            with lp.beginSyncCmd(name=f"{name}__{e.name}") as s:                               # TF:123
                acq = {"transfer_data": ["now", "after_loop"] if e.realtime_marker else "after_loop"}
                close = (lambda s=s: s.set_prf(prf_hz)) if len(events) == 1 else (lambda s=s, d=dur: s.at_sec(d))
                _emit_event(s, e, acq, close)                                                  # TF:136 / DF:76


def build_live_reference_program(t, name: str, event: EventSpec, prf_hz: float, n_ref: int,
                                 host_op: int = C.LIVE_HOST_OP_IDENTIFY) -> None:
    """Live mode, reference part: TF:116-152 without the file handling.

    A master loop of one iteration holding (1) a loop of ``n_ref`` interrogation pulses whose
    waveforms are buffered (after_loop) and fetched at its end, then (2) ONE realtime pulse
    whose ``host_data_ops`` makes the host pick the reference and load it into the boards'
    long-term slot 0 (RGH:169-202). Executing the master runs both.

    :param t: connected Transducer
    :type t: histotripsy Transducer
    :param name: master loop name (``executeCommand(name)``)
    :type name: str
    :param event: the interrogation event
    :type event: EventSpec
    :param prf_hz: rate, Hz
    :type prf_hz: float
    :param n_ref: reference pulses
    :type n_ref: int
    :param host_op: host_data_ops tag of the realtime pulse (mref.build_capture_program: MREF_HOST_OP_LOAD)
    :type host_op: int
    """
    event.validate(int(t.nEls))
    with t.startLoop(name=name, endVal=1) as parent:                                          # TF:121
        with parent.startLoop(name=f"{name}_ref", endVal=int(n_ref)) as it:                   # TF:122
            with it.beginSyncCmd(name=f"{name}__ref") as s:                                    # TF:123
                _emit_event(s, event, {"transfer_data": "after_loop"}, lambda: s.set_prf(prf_hz))   # TF:124-136
        with parent.beginSyncCmd(name=f"{name}__identify") as s:                               # TF:139
            _emit_event(s, event, {"transfer_data": "now", "host_data_ops": host_op},          # TF:140-151
                        lambda: s.set_prf(prf_hz))                                             # TF:152


def build_live_test_program(t, name: str, event: EventSpec, prf_hz: float, n_iter: int,
                            with_waveforms: bool = False, ch_ops: list | None = None, board_ops: list | None = None,
                            host_op: int = C.LIVE_HOST_OP_SCORE) -> None:
    """Live mode, test part: the pig gate command TF:216-243 as a plain for loop (no while
    loop, no breakLoopIf): per pulse ch op 6 + board op 0 against long-term slot 0, numbers
    only (``return_data_type="ch_vals,board_val"``), host op = LIVE_HOST_OP_SCORE so the host
    stamps every result. ``with_waveforms`` adds "raw_wf" (results AND waveforms realtime;
    hw_checkout live check only; that return type has no script history: UNTESTED).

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
    :param with_waveforms: also return the waveforms
    :type with_waveforms: bool
    :param ch_ops: per-channel ops (None: config.LIVE_CH_OPS; mref.build_check_program: MREF_CH_OPS)
    :type ch_ops: list of int or None
    :param board_ops: per-board ops (None: config.LIVE_BOARD_OPS)
    :type board_ops: list of int or None
    :param host_op: host_data_ops tag
    :type host_op: int
    """
    event.validate(int(t.nEls))
    ch_ops = list(C.LIVE_CH_OPS if ch_ops is None else ch_ops)
    board_ops = list(C.LIVE_BOARD_OPS if board_ops is None else board_ops)
    rdt = "raw_wf,ch_vals,board_val" if with_waveforms else "ch_vals,board_val"
    with t.startLoop(name=name, endVal=int(n_iter)) as lp:
        with lp.beginSyncCmd(name=f"{name}__score") as s:                                     # TF:216
            _emit_event(s, event, {"transfer_data": "now", "ch_data_ops": ch_ops,              # TF:226-235
                                   "board_data_ops": board_ops, "return_data_type": rdt,
                                   "host_data_ops": host_op},
                        lambda: s.set_prf(prf_hz))                                             # TF:243


def _make_recorder_class():
    """Defined lazily so importing this module never imports histotripsy (and Qt)."""
    from histotripsy import NoPlotter
    from histotripsy.utils.clientObjects.enums import USER_PROC_MSG_CASE
    from histotripsy.utils.clientObjects.structures import FMSG_t
    from histotripsy.utils.domain.models import TransferType

    class BulkRecorder(NoPlotter):
        """Receives after_loop pages, live reference identification and live scores.

        Bulk: onBulkSave is a no-op (the default writes ``outdata<N>.npz`` beside sys.argv[0],
        SC utils/plotting/base.py:518-560); each page is handed to ``sink`` in WRITE_CHUNK_PULSES
        blocks (streamed raw mode) or kept (``keep``). Page contract: SC
        utils/plotting/base.py:569-597; the boards wait for onData.
        Live: identify pulse -> RGH:169-202 + the manual resume RGH:152-167; scores ->
        onDataProcRes as RGH:299-313 (returns True: no waveforms).
        Multi-reference (common/mref.py): the capture's load pulse (MREF_HOST_OP_LOAD) loads K slots
        and resumes by hand once; with a ``controller`` every result is handed to it and its Stamp
        rides that pulse's resume.
        """
        maxPlotHz = 0  # every realtime delivery must reach onData (SC utils/plotting/base.py:44)

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.reset([])

        def reset(self, elements, sink=None, keep: bool = True, chooser=None, n_samples: int = 0,
                  channels=None, controller=None) -> None:
            self.controller = controller
            self.controller_errors: list = []
            self.elements = np.asarray(elements, int)
            self.sink, self.keep, self.chooser, self.n_samples = sink, keep, chooser, n_samples
            self.channels = channels
            self.pages: list = []
            self.marks: list = []
            self.results: list = []          # (host_t, plsN, board f[] (n_boards, 10))
            self.rt_wfs: list = []           # realtime waveforms (live check)
            self.live_ref = None
            self.n_bulk = 0

        def onBulkSave(self) -> None:
            pass

        def _resumeAfterRefWfLoad(self) -> None:
            """Copied from RGH:152-167: setLongtermRefWf inside a host-reply callback makes
            the backend drop the realtime resume; send it by hand or executeCommand hangs."""
            msg = FMSG_t()
            msg.u8[0] = USER_PROC_MSG_CASE.CASE_DATA_PROC_RESULTS_TRANSFER_COMPLETE_WAIT_FOR_FULL_WFS
            self.dataProc._notifyBackend(msg)

        def _identify(self) -> None:
            """RGH:169-202 with this layer's chooser (medoid, widened arithmetic)."""
            stack = np.concatenate([p["wfs"] for p in self.pages])[..., :self.n_samples]
            bt = np.concatenate([p["board_t"] for p in self.pages])
            info = self.chooser(stack, bt)
            self.dataProc.setLongtermRefWf(0, int(info["index"]), int(self.n_samples))      # RGH:201
            self._resumeAfterRefWfLoad()                                                       # RGH:202
            self.live_ref = info

        def _identify_multi(self) -> None:
            """K slots from the capture (common/mref.py): the chooser returns "indices" (K,), slot k
            = captured pulse indices[k]; count = K on every call (feedback.py:254-277). One manual
            resume after the K loads, as _identify after its one (RGH:152-167)."""
            stack = np.concatenate([p["wfs"] for p in self.pages])[..., :self.n_samples]
            bt = np.concatenate([p["board_t"] for p in self.pages])
            info = self.chooser(stack, bt)
            idx = np.asarray(info["indices"], int)
            for k, i in enumerate(idx):
                self.dataProc.feedback.loadReferenceWaveform(slot=k, pulse=int(i), reclen=int(self.n_samples),
                                                             count=len(idx))
            self._resumeAfterRefWfLoad()
            self.live_ref = info

        def onData(self) -> None:
            dp = self.dataProc
            now = time.perf_counter()
            if dp.currentTransferType == TransferType.REALTIME:
                op = dp.commandSyncHeader[0].host_data_ops if dp.headers is not None else -1   # RGH:318
                if (self.chooser is not None and self.live_ref is None and op == C.LIVE_HOST_OP_IDENTIFY
                        and dp.checkIfServerReplyRequired()):                                  # RGH:319-321
                    self._identify()
                elif (self.chooser is not None and self.live_ref is None and op == C.MREF_HOST_OP_LOAD
                        and dp.checkIfServerReplyRequired()):
                    self._identify_multi()
                elif op in (C.LIVE_HOST_OP_SCORE, C.MREF_HOST_OP_CHECK):
                    self.rt_wfs.append((now, np.array(dp.data[self.elements, :self.n_samples], np.int16)))
                else:
                    self.marks.append((now, int(dp.plsN)))
                return
            if dp.currentTransferType != TransferType.BULK:
                return
            n = dp.data.shape[1]
            el = self.elements
            meta = {"host_t": now, "page_idx": int(dp.bulkPageIdx), "more": bool(dp.bulkMorePages), "n": n,
                    "reclen": np.asarray(dp.reclens)[el, :n].T.copy(),
                    "gain_db": np.asarray(dp.acq_adc_gain_db)[el, :n].T.copy(),
                    "steering_m": np.asarray(dp.acq_steering_locs)[el, :n].transpose(1, 0, 2).copy(),
                    "steering_idx": np.asarray(dp.acq_steering_idx, np.int64)[el, :n].T.copy(),
                    "board_t": np.array(np.asarray(dp.acq_timestamps)[el, :n].T, np.float64),   # (n, n_ch)
                    "rcv_missing": np.setdiff1d(el, np.asarray(dp.rcvIdx))}
            if self.sink is not None:
                for s0 in range(0, n, C.WRITE_CHUNK_PULSES):
                    blk = np.ascontiguousarray(np.swapaxes(dp.data[el, s0:s0 + C.WRITE_CHUNK_PULSES], 0, 1))
                    sl = slice(s0, s0 + len(blk))
                    self.sink(blk, meta["board_t"][sl], {"reclen": meta["reclen"][sl], "gain_db": meta["gain_db"][sl],
                                                         "steering_m": meta["steering_m"][sl]})
            if self.keep:
                meta["wfs"] = np.ascontiguousarray(np.swapaxes(dp.data[el], 0, 1))            # (n, n_ch, reclen)
            self.n_bulk += n
            self.pages.append(meta)

        def onDataProcRes(self) -> bool:
            """RGH:299-313: one result per pulse; record and let the boards go (True = no waveforms).
            A controller with ``on_result`` also gets each board's header host_data_ops (-1 = no
            header): the tag of the sync that produced the result (hw_oneshot.py)."""
            now = time.perf_counter()
            dp = self.dataProc
            vals = np.full((len(dp.cliProcHeaders), N_DPROC_F), np.nan, np.float32)
            ops = np.full(len(dp.cliProcHeaders), -1, np.int64)
            sidx, scnt, sflg = ops.copy(), ops.copy(), ops.copy()
            for b, h in enumerate(dp.cliProcHeaders):
                if h is not None and h.header_subcase != 0:
                    vals[b] = np.frombuffer(bytes(h.f), np.float32, N_DPROC_F)
                    ops[b] = int(h.host_data_ops)
                    sidx[b] = int(getattr(h, "stamp_loop_idx", -1))                  # overlay steering_loc (mref.py)
                    scnt[b] = int(getattr(h, "stamp_count", -1))
                    sflg[b] = int(getattr(h, "stamp_flags", 0))
            self.results.append((now, int(dp.plsN), vals))
            if self.controller is not None:
                from .mref import STOP_STAMP
                try:
                    if hasattr(self.controller, "on_result"):
                        stamp = self.controller.on_result(now, int(dp.plsN), vals, ops)
                    else:
                        stamp = self.controller.on_frame(now, int(dp.plsN), vals, (sidx, scnt, sflg))
                except Exception as exc:                  # never fire on a failed decision; end the loop
                    self.controller_errors.append(repr(exc))
                    stamp = STOP_STAMP
                stamp.apply(self.feedback)
            return True
    return BulkRecorder


def readback_rows(pages: list, channels: ChannelMap, elements: tuple) -> dict:
    """The steering readback's records (common/mref.py docstring) as rows, one per board and pulse
    in transfer order; a record of reclen 0 (no receive on that pulse) is skipped.

    :param pages: BulkRecorder pages ("reclen", "steering_idx", "steering_m", "board_t", (n, n_ch))
    :type pages: list of dict
    :param channels: stored channels (the pages' columns)
    :type channels: ChannelMap
    :param elements: readback elements, one per board
    :type elements: tuple of int
    :returns: board, pulse (index in that board's records), steering_idx (raw table row, or a
        BULK_STEERING_IDX sentinel), steering_m (3,) m, board_t (board clock, s), each (n,)
    :rtype: dict
    """
    out: dict = {"board": [], "pulse": [], "steering_idx": [], "steering_m": [], "board_t": []}
    cols = [int(np.flatnonzero(channels.element == e)[0]) for e in elements if np.any(channels.element == e)]
    for j in cols:
        b = int(channels.board[j])
        rl = np.concatenate([p["reclen"][:, j] for p in pages]) if pages else np.zeros(0)
        ok = np.flatnonzero(rl > 0)
        if not ok.size:
            continue
        for key, src in (("steering_idx", "steering_idx"), ("steering_m", "steering_m"), ("board_t", "board_t")):
            out[key].append(np.concatenate([p[src][:, j] for p in pages])[ok])
        out["board"].append(np.full(ok.size, b, np.int64))
        out["pulse"].append(np.arange(ok.size, dtype=np.int64))
    shapes = {"steering_m": (0, 3)}
    return {k: np.concatenate(v) if v else np.zeros(shapes.get(k, (0,))) for k, v in out.items()}


class LoopStallLog:
    """Main-thread pump-loop iterations longer than ``threshold_s``, kept for the whole run.

    One ``tick()`` per iteration of a source's run_segment loop; an iteration is the time from
    one tick to the next, so it covers poll(), pumpEvents, the live flush and the sleep.
    Storage is preallocated (``max_n`` rows); later stalls only raise ``n_total`` / ``max_s``.
    Lives on the source rather than the segment so an aborted segment's stalls still reach the
    file (session.run writes them in its cleanup). Compared with the arm log's host_t gaps it
    separates a whole-process stall (both stop) from one of the arm path alone.

    :param threshold_s: record iterations longer than this, s
    :type threshold_s: float
    :param max_n: stalls stored
    :type max_n: int
    """

    def __init__(self, threshold_s: float = C.LOOP_STALL_S, max_n: int = C.LOOP_STALL_MAX) -> None:
        self.threshold_s = float(threshold_s)
        self.t0 = np.full(int(max_n), np.nan)
        self.dur = np.full(int(max_n), np.nan)
        self.n = 0
        self.n_total = 0
        self.n_iter = 0
        self.max_s = 0.0
        self._prev: float | None = None

    def begin(self) -> None:
        """Start timing (top of a loop); the time since the previous loop is not counted."""
        self._prev = time.perf_counter()

    def tick(self) -> None:
        """End the current iteration and start the next."""
        now = time.perf_counter()
        if self._prev is not None:
            d = now - self._prev
            self.n_iter += 1
            if d > self.threshold_s:
                self.n_total += 1
                self.max_s = max(self.max_s, d)
                if self.n < len(self.t0):
                    self.t0[self.n], self.dur[self.n] = self._prev, d
                    self.n += 1
        self._prev = now

    def end(self) -> None:
        """Stop timing until the next begin()."""
        self._prev = None

    def table(self) -> dict:
        """:returns: host_t (k,) iteration start, perf_counter s; dur_s (k,) s; attrs threshold_s,
            n_total (stalls incl. unstored), n_iterations, max_s
        :rtype: dict
        """
        return {"host_t": self.t0[:self.n].copy(), "dur_s": self.dur[:self.n].copy(),
                "attrs": {"threshold_s": self.threshold_s, "n_total": self.n_total, "n_iterations": self.n_iter,
                          "max_s": self.max_s, "max_stored": len(self.t0)}}


class TransducerSource:
    """The real array, cold unless ``use_power_supply`` (then voltage and current are required).

    Setup mirrors BENCH:96-113: Transducer(user class), connectToFpgas(boards=BOARDS),
    clearStartupErrorMsgs, supply calls only under USE_POWER_SUPPLY, setActiveTransducers
    (all), setVarAttenRestLvl(1), setAdcReferenceVals(gain=0). Segment execution mirrors
    robot-arm-control examples/histotripsy_bridge.py:356-436 (executeCommand(return_now=1),
    pumpEvents on the main thread until ``t.completed``).

    Program kinds (``prepare(kind=)``): "raw" (build_program), "live_ref"
    (build_live_reference_program; needs ``ref_chooser``), "live_test" (build_live_test_program),
    "live_check" (live test returning waveforms too).

    :param channels: stored channels
    :type channels: ChannelMap
    :param use_power_supply: connect and enable the HV supply
    :type use_power_supply: bool
    :param ps_voltage: supply voltage, V (required with the supply)
    :type ps_voltage: float or None
    :param ps_current: supply current limit, A (required with the supply)
    :type ps_current: float or None
    :param boards: boards to connect
    :type boards: ndarray
    """

    real = True

    def __init__(self, channels: ChannelMap, use_power_supply: bool = C.USE_POWER_SUPPLY,
                 ps_voltage: float | None = C.PS_VOLTAGE, ps_current: float | None = C.PS_CURRENT,
                 boards: np.ndarray = C.BOARDS) -> None:
        if use_power_supply and (ps_voltage is None or ps_current is None):
            raise ValueError("power supply requested without an explicit voltage and current")
        self.channels = channels
        self.use_ps = bool(use_power_supply)
        self.ps_voltage, self.ps_current = ps_voltage, ps_current
        self.boards = boards
        self.t = None
        self.rec = None
        self.ref_chooser: Callable | None = None
        self.seg_h1 = np.nan
        self.hv_live = False
        self.loop_stalls = LoopStallLog()
        self._events: dict = {}

    def connect(self) -> dict:
        """Connect and configure; returns what the boards reported.

        The client's mute rule reads demo flags 0-2 (raw 200-202) on every pulse and zeroes them only
        when the client starts, not on connect (config.py CLIENT_RESERVED_RAW_FLAGS), so a value left
        by an earlier session would silence pulses at x <= 0. They are written 0 here, array side,
        before anything is built. The supply, when used: output disabled first, then V and A set, so
        a supply left enabled by an earlier session never sees a new setpoint while live.

        :returns: nEls, coordinate check, supply state, the mute flags zeroed (raw indices)
        :rtype: dict
        """
        import os
        os.environ.setdefault("HISTO_BULK_PAGE_BYTES", str(int(C.RAW_PAGE_BYTES_CH)))  # bound each page copy (SC constants.py:179-197)
        from histotripsy import Transducer
        self.rec = _make_recorder_class()()
        self.t = t = Transducer(self.rec)                                                   # BENCH:96-99
        t.connectToFpgas(boards=self.boards)                                                 # BENCH:101
        t.clearStartupErrorMsgs()                                                            # BENCH:102
        mute = [r - C.USER_FLAG_DEMO_BASE_RAW for r in C.CLIENT_RESERVED_RAW_FLAGS]          # demo 0-2 = raw 200-202
        for n in mute:
            t.setUserFlag(n, 0, is_demo_flag=True)
        if self.use_ps:                                                                      # BENCH:105-108
            t.connectToPowerSupply()                                                         # output stays OFF:
            # connectToPowerSupply does not reset the output (SC server/arrayServer.py:3207); disable before any
            # setpoint, raising if it fails (hv_off swallows errors). hv_on() just before an acquisition.
            t.disablePowerSupplyOutput()
            self.hv_live = False
            t.setPowerSupplyVoltage(self.ps_voltage)
            t.setPowerSupplyCurrent(self.ps_current)
            print(f"[supply] connected, {self.ps_voltage} V / {self.ps_current} A set, output forced OFF "
                  f"(Transducer reports output on: {getattr(t, '_hvps_output_on', 'unknown')})")
        t.setActiveTransducers(np.arange(0, t.nEls, 1).astype(int))                          # BENCH:111
        t.setVarAttenRestLvl(1)                                                              # BENCH:112
        t.setAdcReferenceVals(gain=0)                                                        # BENCH:113
        t.hostDataProcFuncs = {"identifyRefWf": C.LIVE_HOST_OP_IDENTIFY,                      # TS:67, RGH:360-366
                               "detectRespMotionFast": C.LIVE_HOST_OP_SCORE}
        xyz = np.asarray(t.arrayCoords)[self.channels.element]
        err = float(np.abs(xyz - self.channels.xyz_m).max())
        if err > 1e-6:
            raise RuntimeError(f"t.arrayCoords differ from {C.LIVER_CONFIG_CSV} by {err} m: wrong array?")
        return {"nEls": int(t.nEls), "coord_err_m": err, "power_supply": self.use_ps,
                "ps_voltage": self.ps_voltage, "ps_current": self.ps_current,
                "bulk_page_bytes": os.environ.get("HISTO_BULK_PAGE_BYTES"),
                "mute_flags_zeroed_raw": [C.USER_FLAG_DEMO_BASE_RAW + n for n in mute]}

    def prepare(self, name: str, events: list[EventSpec], prf_hz: float, n_iter: int, kind: str = "raw",
                program=None) -> None:
        """:param name: loop name
        :type name: str
        :param events: events per iteration (live kinds: the interrogation event only)
        :type events: list of EventSpec
        :param prf_hz: iteration rate, Hz
        :type prf_hz: float
        :param n_iter: iterations per execution (kind "comp": frame cap)
        :type n_iter: int
        :param kind: "raw", "live_ref", "live_test", "live_check", or the multi-reference kinds
            "mref_ref" (capture + load), "mref_check", "comp" (common/mref.py)
        :type kind: str
        :param program: kind "comp": mref.TreatProgram (its upload runs here, before the build)
        :type program: mref.TreatProgram or None
        """
        _check_kind(kind, events)
        if kind in MREF_KINDS:
            from . import mref
            if kind == "mref_ref":
                mref.build_capture_program(self.t, name, events[0], prf_hz, n_iter)
            elif kind == "mref_check":
                mref.build_check_program(self.t, name, events[0], prf_hz, n_iter)
            else:
                program.validate(int(self.t.nEls), _HIGH_CT_ALLOWED)
                if program.upload is not None:
                    program.upload(self.t)
                mref.build_treat_program(self.t, name, program, n_iter, _HIGH_CT_ALLOWED)
            self._events[name] = (list(events), prf_hz, n_iter, kind, program)
            return
        if kind == "raw" and len({e.n_samples for e in events}) > 1:
            # SC utils/plotting/dataProcessor.py:1324 cuts a bulk page at maxDataLen // maxPulses
            raise ValueError(f"{name}: raw events must share one record length, got "
                             f"{ {e.name: e.n_samples for e in events} }")
        if kind == "raw":
            build_program(self.t, name, events, prf_hz, n_iter)
        elif kind == "live_ref":
            build_live_reference_program(self.t, name, events[0], prf_hz, n_iter)
        else:
            build_live_test_program(self.t, name, events[0], prf_hz, n_iter, with_waveforms=kind == "live_check")
        self._events[name] = (list(events), prf_hz, n_iter, kind)

    def run_segment(self, name: str, poll: Callable[[], None], timeout_s: float | None = None,
                    sink: Callable | None = None, live_sink: Callable | None = None) -> SegmentData:
        """Execute loop ``name`` once and return its records (or scores). Main thread only.

        Live test kinds hand the results that arrived since the last call to ``live_sink`` at
        most every config.LIVE_FLUSH_S from the pump loop, and once more after an abort, so an
        aborted segment's results reach the file. Work per call is proportional to the results
        since the previous one (<= PRF x LIVE_FLUSH_S rows). Pump iterations longer than
        config.LOOP_STALL_S are recorded in ``self.loop_stalls`` (LoopStallLog).

        :param name: loop prepared with :meth:`prepare`
        :type name: str
        :param poll: called every pump (raise from it to abort, e.g. KeyboardInterrupt)
        :type poll: callable
        :param timeout_s: give up after (default: run time x 2 + transfer estimate + 30 s)
        :type timeout_s: float or None
        :param sink: raw mode: ``sink(stack (n, n_ch, L) int16, board_t (n, n_ch), extra)`` per
            block in firing order; the waveforms are then not kept
        :type sink: callable or None
        :param live_sink: live test: ``live_sink(chunk)``, chunk as live_chunk + host_t_before/after
        :type live_sink: callable or None
        :returns: segment
        :rtype: SegmentData
        """
        events, prf, n_iter, kind, *rest = self._events[name]
        program = rest[0] if rest else None
        K = len(events)
        nbytes = n_iter * C.N_ELEMENTS * sum(e.record_bytes() for e in events)
        timeout_s = timeout_s or (2.0 * n_iter / prf + nbytes / C.BULK_RATE_BYTES_S + 30.0)
        if kind in ("live_ref", "mref_ref") and self.ref_chooser is None:
            raise RuntimeError(f"{kind} needs ref_chooser")
        ref_kind = kind in ("live_ref", "mref_ref")
        self.rec.reset(self.channels.element, sink=sink if (kind == "raw" or ref_kind) else None,
                       keep=(sink is None) or ref_kind, chooser=self.ref_chooser if ref_kind else None,
                       n_samples=events[0].n_samples if kind != "raw" else 0, channels=self.channels,
                       controller=program.controller if kind == "comp" else None)
        t = self.t
        if kind == "comp":
            from .mref import init_flags
            init_flags(t)
        h0 = time.perf_counter()
        t.executeCommand(name, return_now=1)                                                 # bridge:371
        h1 = self.seg_h1 = time.perf_counter()
        rec = self.rec
        live = {"n": 0, "t": h1}
        if kind not in ("live_test", "live_check", "comp"):
            live_sink = None

        def flush_live() -> None:
            if kind == "comp":
                chunk = None if live_sink is None else program.controller.rows_since(live["n"])
                if chunk is not None:
                    live_sink({**chunk, "host_t_before": h0, "host_t_after": h1})
                    live["n"] = program.controller.n_rows
                return
            n = len(rec.results)
            if live_sink is None or n <= live["n"]:
                return
            part = rec.results[live["n"]:n]
            ch = live_chunk(np.array([r[0] for r in part]), np.array([r[1] for r in part]),
                            np.stack([r[2] for r in part]), self.channels)
            live_sink({**ch, "host_t_before": h0, "host_t_after": h1})
            live["n"] = n

        readback = kind == "comp" and bool(program.readback_elements)
        t_completed: list = []
        rb_state = {"timeout": False}

        def readback_live(aborted: bool) -> dict:
            rows = readback_rows(rec.pages, self.channels, program.readback_elements)
            from .mref import readback_info
            exp = program.controller.n_fired * len(program.readback_elements)
            return {"steer_readback": rows,
                    "steer_readback_info": readback_info(len(rows["board"]), exp, rb_state["timeout"], aborted)}
        stalls = self.loop_stalls
        stalls.begin()
        try:
            while True:
                stalls.tick()
                poll()
                t.pumpEvents(0)                                                              # bridge:384
                if live_sink is not None and time.perf_counter() - live["t"] >= C.LIVE_FLUSH_S:
                    flush_live()
                    live["t"] = time.perf_counter()
                more = bool(rec.pages) and rec.pages[-1]["more"]
                if kind == "raw":
                    done = rec.n_bulk >= n_iter * K and not more
                elif kind in ("live_ref", "mref_ref"):
                    done = rec.n_bulk >= n_iter and not more and rec.live_ref is not None
                elif kind == "comp":
                    done = True                                                      # ends on the RUN flag / pass cap
                    if readback and t.completed:                                     # + the readback's after_loop page
                        from .mref import READBACK_WAIT_S
                        t_completed = t_completed or [time.perf_counter()]
                        rb_state["timeout"] = time.perf_counter() - t_completed[0] > READBACK_WAIT_S
                        done = (bool(rec.pages) and not more) or rb_state["timeout"]
                        if rb_state["timeout"]:
                            logger.error("%s: no complete steering readback page %.0f s after the loop", name,
                                         READBACK_WAIT_S)
                else:
                    done = len(rec.results) >= n_iter
                if t.completed and done:                                                     # bridge:392
                    break
                if getattr(t, "deleted", False):
                    raise RuntimeError("Transducer tore itself down (see its report)")
                if time.perf_counter() - h0 > timeout_s:
                    raise TimeoutError(f"{name}: incomplete after {timeout_s:.0f} s "
                                       f"(bulk {rec.n_bulk}, results {len(rec.results)})")
                time.sleep(0.0002)
        except BaseException:
            stalls.end()
            self.abort()
            try:
                flush_live()                                  # results up to the abort, incl. those pumped by abort()
                if readback and live_sink is not None:
                    live_sink(readback_live(True))            # rows that arrived before the abort, marked partial
            except Exception:
                logger.exception("writing the live results of the aborted segment failed")
            raise
        stalls.end()
        h2 = time.perf_counter()
        if kind in ("live_test", "live_check", "mref_check"):
            return self._assemble_live(name, events, n_iter, h0, h1, h2)
        if kind == "comp":
            seg = self._assemble_live(name, events, len(rec.results), h0, h1, h2)
            seg.live = {"frames": program.controller.table(), "controller_errors": list(rec.controller_errors)}
            if readback:
                seg.live.update(readback_live(False))
            return seg
        seg = self._assemble(name, events, n_iter, h0, h1, h2, streamed=sink is not None and kind == "raw")
        if kind == "live_ref":
            seg.live = {"reference": rec.live_ref}
        elif kind == "mref_ref":
            seg.live = {"mref_reference": rec.live_ref}
        return seg

    def _assemble(self, name, events, n_iter, h0, h1, h2, streamed: bool = False) -> SegmentData:
        pages = self.rec.pages
        if not pages:
            raise RuntimeError(f"{name}: execution completed without any after_loop page")
        n_got = int(sum(p["n"] for p in pages))
        n_exp = n_iter * len(events)
        complete = n_got == n_exp
        if not complete:
            logger.error("%s: %d pulses, expected %d", name, n_got, n_exp)
        reclen = np.concatenate([p["reclen"] for p in pages])
        want = np.tile([e.n_samples for e in events], n_iter)[:len(reclen)]
        extra = {"reclen": reclen, "gain_db": np.concatenate([p["gain_db"] for p in pages]),
                 "steering_m": np.concatenate([p["steering_m"] for p in pages]),
                 "reclen_mismatch": int(np.sum(np.any(reclen[:len(want)] != want[:, None], axis=1))),
                 "rcv_missing": np.unique(np.concatenate([p["rcv_missing"] for p in pages]))}
        if extra["reclen_mismatch"]:
            logger.error("%s: %d pulses whose record length does not match their event: order assumption broken",
                         name, extra["reclen_mismatch"])
        n_full = (n_got // len(events)) * len(events)
        board_t = np.concatenate([p["board_t"] for p in pages])[:n_full]
        if streamed:
            extra = {"streamed": True, "reclen_mismatch": extra["reclen_mismatch"], "rcv_missing": extra["rcv_missing"]}
            wfs, bt = {}, np.zeros((0, len(self.channels)))
        else:
            wfs, bt = split_pulses(np.concatenate([p["wfs"] for p in pages])[:n_full], events), board_t
        return SegmentData(name, [e.name for e in events], n_full // len(events), wfs, bt, h0, h1, h2,
                           np.array([p["host_t"] for p in pages]), np.array([p["n"] for p in pages]),
                           np.array(self.rec.marks, float).reshape(-1, 2), extra, complete)

    def _assemble_live(self, name, events, n_iter, h0, h1, h2) -> SegmentData:
        res = self.rec.results
        bv = np.stack([r[2] for r in res]) if res else np.zeros((0, 34, N_DPROC_F), np.float32)
        live = live_chunk(np.array([r[0] for r in res]), np.array([r[1] for r in res], np.int64), bv, self.channels)
        if self.rec.rt_wfs:
            live["check_wfs"] = np.stack([w for _, w in self.rec.rt_wfs])
        return SegmentData(name, [events[0].name], len(res), {}, np.zeros((0, len(self.channels))), h0, h1, h2,
                           np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 2)), {}, len(res) == n_iter, live)

    def abort(self) -> None:
        """End the running execution (every board at once) and wait briefly; kill if it hangs
        (robot-arm-control examples/histotripsy_bridge.py:675-745)."""
        t = self.t
        if t is None or getattr(t, "deleted", False):
            return
        try:
            t.endCurrentExecutionAndGenerateCommandCompletionEvent()                         # SC server/arrayServer.py:2023
        except Exception:
            logger.exception("endCurrentExecution failed")
        t0 = time.perf_counter()
        while not t.completed and time.perf_counter() - t0 < 5.0:
            try:
                t.pumpEvents(0)
            except BaseException:
                break
            time.sleep(0.0005)
        if not t.completed:
            self.close(kill=True)

    def hv_on(self) -> None:
        """Enable the supply output (BENCH:109); call only right before an acquisition, after every
        check and prompt. No-op without the supply."""
        if self.use_ps:
            self.t.enablePowerSupplyOutput()
            self.hv_live = True

    def hv_off(self) -> None:
        """Disable the supply output; safe to call any time, never raises."""
        if self.use_ps and self.t is not None and not getattr(self.t, "deleted", False):
            try:
                self.t.disablePowerSupplyOutput()
            except Exception:
                logger.exception("disablePowerSupplyOutput failed")
        self.hv_live = False

    def close(self, kill: bool = False) -> None:
        """Supply output off (if used), then terminateProgram (SC server/arrayServer.py:3834).

        :param kill: terminateProgram(kill=True)
        :type kill: bool
        """
        t = self.t
        if t is None or getattr(t, "deleted", False):
            return
        if self.use_ps:
            try:
                t.disablePowerSupplyOutput()
            except Exception:
                logger.exception("disablePowerSupplyOutput failed")
        try:
            t.terminateProgram(kill=kill)
        except SystemExit:
            pass


MREF_KINDS = ("mref_ref", "mref_check", "comp")     # multi-reference kinds (common/mref.py)


def _check_kind(kind: str, events: list[EventSpec]) -> None:
    if kind not in ("raw", "live_ref", "live_test", "live_check") + MREF_KINDS:
        raise ValueError(f"unknown program kind {kind!r}")
    if kind != "raw" and len(events) != 1:
        raise ValueError("live mode runs the interrogation event alone")


# ---- synthetic source ---------------------------------------------------------------
class SyntheticSource:
    """Same interface as TransducerSource; records come from synthetic.SyntheticModel at the
    phantom state returned by ``pose_at`` at each pulse's actual FIRE time (iteration start +
    the event's command offset + its first group's ``at_s``).

    Timing: with ``realtime`` the segment runs in wall time (pulses at h1 + ``start_latency_s``
    + i/PRF on perf_counter, ``poll`` called while waiting) so the fake arm moves underneath
    it; rendering happens after the loop, like a bulk transfer. Board stamps are simulated per
    board: boot offset, +/-SYN_BOARD_SKEW_PPM skew, jitter. Live kinds emulate the boards'
    arithmetic (``board_norms``) on rendered records and keep only the numbers; live results
    "arrive" ``result_latency_s`` after their fire.

    :param channels: stored channels
    :type channels: ChannelMap
    :param pose_at: host perf_counter times (n,) -> (p (n, 3), R (n, 3, 3)) phantom states
    :type pose_at: callable or None (set before run_segment)
    :param realtime: pace pulses in wall time
    :type realtime: bool
    :param seed: RNG seed (scatterers, clocks, noise)
    :type seed: int
    :param model: a prebuilt model (default builds one from the CSV)
    :type model: synthetic.SyntheticModel or None
    :param start_latency_s: TRUE simulated executeCommand -> first fire, s
    :type start_latency_s: float
    :param result_latency_s: TRUE simulated fire -> live result arrival, s
    :type result_latency_s: float
    """

    real = False

    def __init__(self, channels: ChannelMap, pose_at: Callable | None = None, realtime: bool = True,
                 seed: int = 0, model=None, start_latency_s: float = C.SYN_START_LATENCY_S,
                 result_latency_s: float = C.SYN_RESULT_LATENCY_S) -> None:
        self.channels = channels
        self.pose_at = pose_at
        self.realtime = realtime
        self.seed = seed
        self.model = model
        self.start_latency_s = start_latency_s
        self.result_latency_s = result_latency_s
        self.ref_chooser: Callable | None = None
        self.seg_h1 = np.nan
        self.hv_log: list = []
        self.hv_live = False
        self.loop_stalls = LoopStallLog()
        self._ref_wf: np.ndarray | None = None
        self._ref_wfs: np.ndarray | None = None      # (K, n_ch, ns), kind "mref_ref"
        self._events: dict = {}
        self._n_seg = 0
        rng = np.random.default_rng(seed + 1000)
        boards = np.unique(channels.board)
        self.board_boot = dict(zip(boards, rng.uniform(1000.0, 1000.23, len(boards))))
        self.board_skew = dict(zip(boards, rng.uniform(-1, 1, len(boards)) * C.SYN_BOARD_SKEW_PPM * 1e-6))
        self._h_origin = time.perf_counter()
        self._virtual_t = self._h_origin

    def connect(self) -> dict:
        """:returns: description
        :rtype: dict
        """
        if self.model is None:
            from .synthetic import SyntheticModel
            el = load_element_table()
            ok = ~el["bad_tx"]
            ok[list(self.channels.tx_dead)] = False
            self.model = SyntheticModel(self.channels.xyz_m, self.channels.sync_lag, el["xyz_m"], ok,
                                        seed=self.seed, scale_event=interrogation_event())
        return {"synthetic": True, "n_ch": len(self.channels), "seed": self.seed,
                "true_start_latency_s": self.start_latency_s, "true_result_latency_s": self.result_latency_s}

    def prepare(self, name: str, events: list[EventSpec], prf_hz: float, n_iter: int, kind: str = "raw",
                program=None) -> None:
        """See TransducerSource.prepare."""
        _check_kind(kind, events)
        iteration_layout(events, prf_hz)
        for e in events:
            e.validate()
        if kind == "comp":
            program.validate(C.N_ELEMENTS, _HIGH_CT_ALLOWED)
            if program.upload is not None:
                program.upload(None)                      # synthetic: the steering table is not sent anywhere
        self._events[name] = (list(events), prf_hz, n_iter, kind, program)

    def board_clock(self, host_t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Simulated per-channel board stamps for fire times on the host clock.

        :param host_t: fire times, (n,) s perf_counter
        :type host_t: ndarray
        :param rng: jitter generator
        :type rng: numpy Generator
        :returns: stamps, (n, n_ch) s
        :rtype: ndarray
        """
        rel = np.asarray(host_t)[:, None] - self._h_origin
        boot = np.array([self.board_boot[b] for b in self.channels.board])[None, :]
        skew = np.array([self.board_skew[b] for b in self.channels.board])[None, :]
        return boot + rel * (1.0 + skew) + rng.normal(0.0, C.SYN_STAMP_JITTER_S, (len(host_t), 1))

    def fire_times(self, events: list[EventSpec], prf_hz: float, t_iter: np.ndarray) -> np.ndarray:
        """Actual fire time of every pulse: iteration start + command offset + first-group at_s.

        :returns: (n_iter * K,) s, firing order
        :rtype: ndarray
        """
        durs = iteration_layout(events, prf_hz)
        offs = np.concatenate([[0.0], np.cumsum(durs)[:-1]]) + np.array([min(g.at_s for g in e.tx) for e in events])
        return (np.asarray(t_iter)[:, None] + offs[None, :]).ravel()

    def run_segment(self, name: str, poll: Callable[[], None], timeout_s: float | None = None,
                    sink: Callable | None = None, live_sink: Callable | None = None) -> SegmentData:
        """See TransducerSource.run_segment. Realtime live kinds render each pulse once its result
        is due (fire + result latency) and hand them to ``live_sink`` like the real array. The
        realtime waiting loops tick ``self.loop_stalls``; the render after a raw wait does not."""
        events, prf, n_iter, kind, program = self._events[name]
        rng = np.random.default_rng((self.seed, self._n_seg))
        self._n_seg += 1
        if kind in ("comp", "mref_check"):
            from . import mref
            if kind == "comp":
                return mref.run_comp_synthetic(self, name, program, n_iter, rng, poll, live_sink)
            return mref.run_check_synthetic(self, name, events[0], n_iter, prf, rng, poll)
        if self.realtime:
            h0 = time.perf_counter()
            h1 = time.perf_counter()
        else:
            h0 = h1 = self._virtual_t
        self.seg_h1 = h1
        t_iter = h1 + self.start_latency_s + np.arange(n_iter) / prf
        t_fire = self.fire_times(events, prf, t_iter)
        if self.realtime and kind in ("live_test", "live_check"):
            return self._run_live_test_rt(name, events[0], n_iter, t_fire, h0, h1, rng, poll, kind == "live_check",
                                          live_sink)
        if self.realtime:
            self.loop_stalls.begin()
            try:
                for ti in t_iter:
                    while time.perf_counter() < ti:
                        self.loop_stalls.tick()
                        poll()
                        time.sleep(min(0.002, max(0.0, ti - time.perf_counter())))
            finally:
                self.loop_stalls.end()
        else:
            poll()
        if kind in ("live_test", "live_check"):
            seg = self._run_live_test(name, events[0], n_iter, t_fire, h0, h1, rng, poll, kind == "live_check")
        else:
            seg = self._run_raw(name, events, n_iter, t_fire, h0, h1, rng, poll, sink if kind == "raw" else None)
            if kind == "live_ref":
                if self.ref_chooser is None:
                    raise RuntimeError("live reference needs ref_chooser")
                wfs = seg.wfs[events[0].name]
                info = self.ref_chooser(wfs, seg.board_t)
                self._ref_wf = np.array(wfs[int(info["index"])], np.int16)
                seg.live = {"reference": info}
            elif kind == "mref_ref":
                if self.ref_chooser is None:
                    raise RuntimeError("mref_ref needs ref_chooser")
                wfs = seg.wfs[events[0].name]
                info = self.ref_chooser(wfs, seg.board_t)
                self._ref_wfs = np.array(wfs[np.asarray(info["indices"], int)], np.int16)   # (K, n_ch, ns)
                seg.live = {"mref_reference": info}
        if not self.realtime:
            self._virtual_t = seg.host_t_done + 0.5
        return seg

    def _states(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.pose_at is None:
            return np.zeros((len(t), 3)), np.repeat(np.eye(3)[None], len(t), 0)
        return self.pose_at(t)

    def _run_raw(self, name, events, n_iter, t_fire, h0, h1, rng, poll, sink) -> SegmentData:
        K = len(events)
        Lmax = max(e.n_samples for e in events)
        board_t = self.board_clock(t_fire, rng)
        wfs = {e.name: [] for e in events}
        true_p, true_R = [], []
        step = C.WRITE_CHUNK_PULSES
        for i0 in range(0, n_iter, step):
            i1 = min(n_iter, i0 + step)
            sl = slice(i0 * K, i1 * K)
            p, R = self._states(t_fire[sl])
            true_p.append(p)
            true_R.append(R)
            blk = {e.name: self.model.render(e, p[k::K], R[k::K], rng=rng) for k, e in enumerate(events)}
            poll()
            if sink is None:
                for e in events:
                    wfs[e.name].append(blk[e.name])
            else:
                stack = np.zeros(((i1 - i0) * K, len(self.channels), Lmax), np.int16)
                for k, e in enumerate(events):
                    stack[k::K, :, :e.n_samples] = blk[e.name]
                sink(stack, board_t[sl], {"true_host_fire_t": t_fire[sl], "true_p": p, "true_R": R})
        h2 = time.perf_counter() if self.realtime else t_fire[-1] + 0.05
        if sink is None:
            return SegmentData(name, [e.name for e in events], n_iter, {k: np.concatenate(v) for k, v in wfs.items()},
                               board_t, h0, h1, h2, np.array([h2]), np.array([len(t_fire)]), np.zeros((0, 2)),
                               {"true_host_fire_t": t_fire, "true_p": np.concatenate(true_p),
                                "true_R": np.concatenate(true_R)}, True)
        return SegmentData(name, [e.name for e in events], n_iter, {}, np.zeros((0, len(self.channels))), h0, h1, h2,
                           np.array([h2]), np.array([len(t_fire)]), np.zeros((0, 2)), {"streamed": True}, True)

    def _run_live_test(self, name, ev, n_iter, t_fire, h0, h1, rng, poll, keep_wfs) -> SegmentData:
        if self._ref_wf is None:
            raise RuntimeError("live test before a live reference was loaded")
        bvs, true_p, true_R, wkeep = [], [], [], []
        for i0 in range(0, n_iter, C.WRITE_CHUNK_PULSES):
            sl = slice(i0, min(n_iter, i0 + C.WRITE_CHUNK_PULSES))
            p, R = self._states(t_fire[sl])
            w = self.model.render(ev, p, R, rng=rng)
            bvs.append(board_norms(w, self._ref_wf, self.channels))
            true_p.append(p)
            true_R.append(R)
            if keep_wfs:
                wkeep.append(w)
            poll()
        bv = np.concatenate(bvs)
        live = {"host_t": t_fire + self.result_latency_s, "pls_n": np.arange(n_iter, dtype=np.int64),
                "board_vals": bv, "ch_vals": live_ch_vals(bv, self.channels), "score": live_score(bv, np.unique(self.channels.board))}
        if keep_wfs:
            live["check_wfs"] = np.concatenate(wkeep)
        h2 = time.perf_counter() if self.realtime else t_fire[-1] + 0.05
        return SegmentData(name, [ev.name], n_iter, {}, np.zeros((0, len(self.channels))), h0, h1, h2,
                           np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 2)),
                           {"true_host_fire_t": t_fire, "true_p": np.concatenate(true_p),
                            "true_R": np.concatenate(true_R)}, True, live)

    def _run_live_test_rt(self, name, ev, n_iter, t_fire, h0, h1, rng, poll, keep_wfs, live_sink) -> SegmentData:
        """Realtime live test: results become available at fire + result latency, rendered in
        blocks as they fall due; ``live_sink`` gets them every LIVE_FLUSH_S and after an abort."""
        if self._ref_wf is None:
            raise RuntimeError("live test before a live reference was loaded")
        res_t = t_fire + self.result_latency_s
        st = {"done": 0, "flushed": 0, "blk": 0, "t_flush": time.perf_counter(), "t_render": time.perf_counter()}
        bvs, true_p, true_R, wkeep = [], [], [], []

        def render_to(k: int) -> None:
            while st["done"] < k:
                sl = slice(st["done"], min(k, st["done"] + C.WRITE_CHUNK_PULSES))
                p, R = self._states(t_fire[sl])
                w = self.model.render(ev, p, R, rng=rng)
                bvs.append(board_norms(w, self._ref_wf, self.channels))
                true_p.append(p)
                true_R.append(R)
                if keep_wfs:
                    wkeep.append(w)
                st["done"] = sl.stop

        def flush() -> None:
            # only the blocks rendered since the last flush (each flush takes every rendered block)
            a, b = st["flushed"], st["done"]
            if live_sink is None or b <= a:
                return
            bv = np.concatenate(bvs[st["blk"]:])
            live_sink({**live_chunk(res_t[a:b], np.arange(a, b), bv, self.channels), "host_t_before": h0,
                       "host_t_after": h1})
            st["flushed"], st["blk"] = b, len(bvs)

        stalls = self.loop_stalls
        stalls.begin()
        try:
            while st["done"] < n_iter:
                stalls.tick()
                now = time.perf_counter()
                k = int(np.searchsorted(res_t, now, side="right"))
                if k - st["done"] >= C.WRITE_CHUNK_PULSES or (k > st["done"] and (k == n_iter or now - st["t_render"] >= 0.25)):
                    render_to(k)
                    st["t_render"] = now
                if live_sink is not None and now - st["t_flush"] >= C.LIVE_FLUSH_S:
                    flush()
                    st["t_flush"] = now
                poll()
                if st["done"] < n_iter:
                    time.sleep(0.002)
        except BaseException:
            stalls.end()
            try:
                flush()
            except Exception:
                logger.exception("writing the live results of the aborted segment failed")
            raise
        stalls.end()
        bv = np.concatenate(bvs)
        live = live_chunk(res_t, np.arange(n_iter), bv, self.channels)
        if keep_wfs:
            live["check_wfs"] = np.concatenate(wkeep)
        h2 = time.perf_counter()
        return SegmentData(name, [ev.name], n_iter, {}, np.zeros((0, len(self.channels))), h0, h1, h2,
                           np.zeros(0), np.zeros(0, np.int64), np.zeros((0, 2)),
                           {"true_host_fire_t": t_fire, "true_p": np.concatenate(true_p),
                            "true_R": np.concatenate(true_R)}, True, live)

    def hv_on(self) -> None:
        """Synthetic: records the call (tests check when HV would be live)."""
        self.hv_log.append(("on", time.perf_counter()))
        self.hv_live = True

    def hv_off(self) -> None:
        self.hv_log.append(("off", time.perf_counter()))
        self.hv_live = False

    def abort(self) -> None:
        pass

    def close(self, kill: bool = False) -> None:
        pass



def events_to_json(events: list[EventSpec]) -> str:
    """:param events: events
    :type events: list of EventSpec
    :returns: JSON text
    :rtype: str
    """
    return json.dumps([e.to_dict() for e in events])


def events_from_json(text: str) -> list[EventSpec]:
    """:param text: JSON from events_to_json
    :type text: str
    :returns: events
    :rtype: list of EventSpec
    """
    return [EventSpec.from_dict(d) for d in json.loads(text)]
