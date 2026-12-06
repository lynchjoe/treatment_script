"""The run skeleton shared by all four experiments.

One code path for real and fake devices: the arm is a UR (``--robot-host``) or
arm_io.FakeURArm; the array is the real Transducer (``--array``) or the synthetic source.
Threading (robot-arm-control examples/histotripsy_experiment.py:366-423 and
examples/histotripsy_bridge.py "Threading"): the MAIN thread owns the Transducer and pumps
Qt (inside the source's run_segment); the arm streams on a worker thread; the pose logger
records every packet on its own thread.

Per phase (normally a reference phase, then a test phase with the same motion; exp1 live
staircases end with a ROLE_DRIFT hold whose waveforms are fetched like a raw phase): validate
the trajectory against the envelope and the measured pose, wait ``PhaseSpec.settle_s`` with the
arm still at home and nothing commanded (exp1 still reference / drift), start the arm stream, run the
array segments back to back while it streams, write each segment as it arrives, wait for
the stream to end. The array and the arm are not hardware-synchronised: the arm starts
first and the array follows; both are timestamped and aligned offline (common/sync.py).

A phase with a ``move_plan`` (exp1 staircases, STAIR_MOVE_MODE "move_pose"; never run on
hardware) runs arm_io.MoveSequenceWorker instead of the stream: blocking move_pose calls and
holds on a worker thread, a monitor thread as the runtime fence; an empty plan sends no motion
command. The array program is sized from the plan's duration bound and always runs its full
count; an arm that is not done when it ends is recorded (moves/ attrs) and waited for. The
approach home before such a run is a blocking move too.

Ctrl-C (SigintGuard, copied from robot-arm-control examples/histotripsy_bridge.py:173-238):
first press stops the stream (stop_event), ends the array execution and closes the file
marked aborted; a second press stops the arm and falls through to the Transducer's own
handler (HV off, boards told to exit).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from . import arm_io, array_io, calibration, config as C, runfile, settings
from .geometry import (EnvelopeError, Frames, R_to_rotvec, RuntimeFence, Trajectory, approach, rot_angle,
                       validate_move, validate_trajectory)
from .sync import interp_pose

logger = logging.getLogger(__name__)

ARM_START_TIMEOUT_S = 3.0      # first setpoint must be written within this
ARM_JOIN_EXTRA_S = 10.0        # wait for the stream beyond its nominal end
HOME_EXACT_M = 2e-4            # closer than this to home: no approach move
HOME_EXACT_RAD = np.deg2rad(0.05)

_REAL_RUN_CLAIMED: str | None = None   # one real-device session per process (a second Transducer has never run)


class RunAborted(KeyboardInterrupt):
    """A run ended early (Ctrl-C, an unconfirmed prompt). Raised AFTER cleanup (supply off, arm
    stopped, file closed as aborted) so no caller loop can carry on into the next run by accident.
    A KeyboardInterrupt subclass: ``except Exception`` does not catch it.

    :ivar path: the partial run file (may be None if nothing was written)
    :ivar reason: why
    """

    def __init__(self, path: str | None, reason: str) -> None:
        super().__init__(f"run aborted ({reason}); partial file: {path}")
        self.path, self.reason = path, reason


def claim_real_device_run(what: str) -> None:
    """Refuse a second real-device session in this process (one run per invocation with a real
    arm or array; loops are fine with fakes).

    :param what: description stored for the error message
    :type what: str
    :raises RuntimeError: a real-device session already ran in this process
    """
    global _REAL_RUN_CLAIMED
    if _REAL_RUN_CLAIMED is not None:
        raise RuntimeError(f"one real-device run per invocation: {_REAL_RUN_CLAIMED!r} already ran in this process; "
                           "start the script again for the next run")
    _REAL_RUN_CLAIMED = what


def require_word(ask: Callable[[str], str], prompt: str, word: str = C.GO_WORD) -> None:
    """Ask and require the exact typed ``word``; anything else (Enter, "n", EOF) aborts.

    :param ask: input-like function
    :type ask: callable
    :param prompt: question (the required word is appended)
    :type prompt: str
    :param word: required answer
    :type word: str
    :raises KeyboardInterrupt: not confirmed
    """
    try:
        ans = ask(f"{prompt} Type '{word}' to proceed (anything else aborts): ")
    except EOFError:
        ans = ""
    if ans.strip() != word:
        raise KeyboardInterrupt(f"not confirmed: {prompt}")


def out_dir_error(out_dir: str | None) -> str | None:
    """Why a run that writes must not start, or None. Without VPETS_SETTINGS (the master sets
    it) the in-file SAVE_DIR is VPETS_motion_comp/save_data, inside the code tree: a child run
    started by hand there would scatter data, so it needs an explicit absolute --out-dir.

    :param out_dir: the run's --out-dir (None: not given)
    :type out_dir: str or None
    :returns: error message, or None to proceed
    :rtype: str or None
    """
    if os.environ.get(settings.ENV_VAR):
        return None
    if out_dir is None or not os.path.isabs(out_dir):
        return (f"{settings.ENV_VAR} is not set (run_motion_comp.py sets it): refusing to write under the in-file "
                f"SAVE_DIR {C.SAVE_DIR}; give --out-dir as an absolute path")
    return None


def confirm_supply_off(ask: Callable[[str], str]) -> None:
    """The operator's typed statement that the HV supply output is off, for a real-array run
    without --power-supply. The supply is not connected to check: any supply call needs
    permission per run (treatment_script CLAUDE.md 2.1), and connectToPowerSupply does not reset
    the output (SC server/arrayServer.py:3207), so a supply left enabled would make a "cold" run
    transmit.

    :param ask: input-like function
    :type ask: callable
    :raises KeyboardInterrupt: not confirmed
    """
    require_word(ask, "Array without --power-supply: is the HV supply output OFF (front panel)?", C.SUPPLY_OFF_WORD)


class SigintGuard:
    """Ctrl-C routing once a Transducer exists (it installs a handler that tears down and
    exits, SC server/arrayServer.py:406). First Ctrl-C raises KeyboardInterrupt, or sets
    ``pending`` inside ``deferring()``; the second calls ``on_hard_exit`` then the previous
    handler. Copied from robot-arm-control examples/histotripsy_bridge.py:173-238.
    """

    def __init__(self, on_hard_exit: Callable[[], None] | None = None) -> None:
        self.on_hard_exit = on_hard_exit
        self.count = 0
        self.pending = False
        self._depth = 0
        self._prev: Any = None
        self._installed = False

    def install(self) -> "SigintGuard":
        if threading.current_thread() is threading.main_thread():
            self._prev = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle)
            self._installed = True
        return self

    def restore(self) -> None:
        if self._installed:
            signal.signal(signal.SIGINT, self._prev)
            self._installed = False

    @contextlib.contextmanager
    def deferring(self) -> Iterator[None]:
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1

    def check(self) -> None:
        if self.pending:
            self.pending = False
            raise KeyboardInterrupt

    def _handle(self, signum: int, frame: Any) -> None:
        self.count += 1
        if self.count == 1:
            if self._depth:
                self.pending = True
                return
            raise KeyboardInterrupt
        if self.on_hard_exit is not None:
            with contextlib.suppress(Exception):
                self.on_hard_exit()
        if callable(self._prev):
            self._prev(signum, frame)
        else:
            raise KeyboardInterrupt


@dataclass
class PhaseSpec:
    """One phase: a motion and the events fired during it.

    :ivar name: phase name (HDF5 group, loop name prefix)
    :ivar role: "reference", "test", config.ROLE_DRIFT, or another label
    :ivar trajectory: phantom states; must start and end at home (p = 0, R = I)
    :ivar events: events per iteration
    :ivar prf_hz: iteration rate, Hz
    :ivar reference_phase: for a test or drift phase, the phase holding its reference set
    :ivar move_plan: blocking moves instead of streaming ``trajectory`` (which then is the
        servo-equivalent nominal path, validated and stored but never sent); [] steps = arm still
    :ivar settle_s: s the arm is left still at home, no motion command and the supply off, right
        before this phase's arm start and acquisition (after its prompts), so that post-move joint
        hops of whatever brought the arm home do not land in the recording; 0 = none. The wait
        is logged in arm_log and its bracket stored in the phase attr ``settle``
    :ivar mode: "raw" (every waveform of every event, streamed to disk) or "live" (interrogation
        event only; a live "reference" phase saves its waveforms and loads the chosen reference
        into the boards; a live "test" phase returns board norms only; a live ROLE_DRIFT phase
        fetches its interrogation waveforms like a raw phase, no board norms, so the host can
        score them against the stored reference); or config.MODE_MREF (common/mref.py: role
        "reference" = capture + load K slots, role "check" = K distances with waveforms, any other
        role = the closed treatment loop)
    :ivar program: mode MODE_MREF only: mref.CaptureProgram (reference) or mref.TreatProgram (treatment)
    """
    name: str
    role: str
    trajectory: Trajectory
    events: list
    prf_hz: float
    reference_phase: str = ""
    mode: str = C.MODE_RAW
    move_plan: arm_io.MovePlan | None = None
    settle_s: float = 0.0
    program: Any = None

    @property
    def move_mode(self) -> str:
        """:returns: "move_pose" (blocking moves, ``move_plan``) or "servo" (``trajectory`` streamed)
        :rtype: str
        """
        return "servo" if self.move_plan is None else "move_pose"

    @property
    def acq_duration_s(self) -> float:
        """:returns: array program length: the move plan's duration bound, else the trajectory's duration, s
        :rtype: float
        """
        return self.trajectory.duration_s if self.move_plan is None else self.move_plan.duration_bound_s

    @property
    def kind(self) -> str:
        """:returns: program kind for the array source: "raw" (raw mode, and every ROLE_DRIFT
            phase), "live_ref", "live_test", or "none" (C.MODE_ARM_ONLY: no array program)
        :rtype: str
        """
        if self.mode == C.MODE_ARM_ONLY:
            return "none"
        if self.mode == C.MODE_MREF:
            return {"reference": "mref_ref", "check": "mref_check"}.get(self.role, "comp")
        if self.mode == C.MODE_RAW or self.role == C.ROLE_DRIFT:
            return "raw"
        return "live_ref" if self.role == "reference" else "live_test"


@dataclass
class Devices:
    """Which devices are real. Hardware paths need explicit flags and a calibration.

    :ivar arm_host: UR address, or None for the fake arm
    :ivar real_array: use the Transducer (else the synthetic source)
    :ivar use_power_supply: enable the HV supply (real array only)
    :ivar ps_voltage: V, required with the supply
    :ivar ps_current: A, required with the supply
    :ivar n_channels: synthetic only: stored-channel subset
    :ivar seed: synthetic seed
    :ivar fake_arm: FakeURArm keyword arguments
    :ivar synthetic_model: prebuilt SyntheticModel (tests)
    :ivar channel_set: synthetic subset rule with n_channels: "even" or "rim" (keeps the speckle clusters)
    :ivar elements: synthetic: explicit stored-element list (overrides n_channels)
    :ivar start_latency_s: ASSUMED executeCommand -> first fire written to the file (None: real
        array config.START_LATENCY_S, synthetic = the simulated value, so the file is consistent)
    :ivar syn_start_latency_s: synthetic: TRUE simulated start latency (None: SYN_START_LATENCY_S)
    :ivar live_ref_rule: acquisition-time reference rule for live phases
    """
    arm_host: str | None = None
    real_array: bool = False
    use_power_supply: bool = C.USE_POWER_SUPPLY
    ps_voltage: float | None = C.PS_VOLTAGE
    ps_current: float | None = C.PS_CURRENT
    n_channels: int | None = None
    seed: int = 0
    fake_arm: dict = field(default_factory=dict)
    synthetic_model: Any = None
    channel_set: str = "even"
    elements: Any = None
    start_latency_s: float | None = None
    syn_start_latency_s: float | None = None
    live_ref_rule: str = C.LIVE_REF_RULE
    allow_old_calibration: bool = False
    allow_high_ct: bool = False

    @property
    def real(self) -> bool:
        """:returns: a real arm or a real array is involved
        :rtype: bool
        """
        return self.arm_host is not None or self.real_array

    def describe(self) -> dict:
        return {"arm": self.arm_host or "fake", "array": "real" if self.real_array else "synthetic",
                "power_supply": self.use_power_supply, "ps_voltage": self.ps_voltage, "ps_current": self.ps_current,
                "n_channels": self.n_channels, "seed": self.seed, "channel_set": self.channel_set,
                "elements": None if self.elements is None else [int(e) for e in self.elements],
                "live_ref_rule": self.live_ref_rule}

    def timing(self) -> dict:
        """:returns: latencies this run assumes (stored in the file, read by sync), and the true
            simulated ones for synthetic runs
        :rtype: dict
        """
        true_start = C.SYN_START_LATENCY_S if self.syn_start_latency_s is None else self.syn_start_latency_s
        if self.real_array:
            start = C.START_LATENCY_S if self.start_latency_s is None else self.start_latency_s
            return {"start_latency_s": start, "result_latency_s": C.RESULT_LATENCY_S}
        start = true_start if self.start_latency_s is None else self.start_latency_s
        return {"start_latency_s": start, "result_latency_s": C.SYN_RESULT_LATENCY_S,
                "synthetic_true_start_latency_s": true_start, "synthetic_true_result_latency_s": C.SYN_RESULT_LATENCY_S}


def add_device_args(ap: argparse.ArgumentParser) -> None:
    """Flags every experiment script shares.

    :param ap: parser
    :type ap: argparse.ArgumentParser
    """
    ap.add_argument("--calibration", required=True, help="calibration.json (required, no default)")
    ap.add_argument("--allow-old-calibration", action="store_true",
                    help="accept a calibration not made today (real arm); the operator still confirms it")
    ap.add_argument("--allow-high-ct", action="store_true",
                    help="permit charge times 2-3 us (sukesChip: permission at >= 2 us); >= 3 us always refused")
    ap.add_argument("--robot-host", default=None, help="UR address; omit for the fake arm")
    ap.add_argument("--array", action="store_true", help="use the real array (else synthetic)")
    ap.add_argument("--power-supply", action="store_true", help="enable the HV supply (needs --array, V, A)")
    ap.add_argument("--ps-voltage", type=float, default=None, help="V (no default)")
    ap.add_argument("--ps-current", type=float, default=None, help="A (no default)")
    ap.add_argument("--channels", type=int, default=None, help="synthetic: number of stored channels")
    ap.add_argument("--seed", type=int, default=0, help="synthetic seed")
    ap.add_argument("--channel-set", choices=("even", "rim"), default="even",
                    help="synthetic --channels rule: even spacing, or every speckle rim-cluster element first")
    ap.add_argument("--assumed-start-latency", type=float, default=None,
                    help="s, executeCommand -> first fire written to the file (default: config / synthetic value)")
    ap.add_argument("--live-ref-rule", choices=("medoid", "home_medoid"), default=C.LIVE_REF_RULE,
                    help="live-mode reference rule at acquisition")
    ap.add_argument("--out", default=None, help="run-file path (default save_data/<day>/...)")


def devices_from_args(args: argparse.Namespace, confirm: Callable[[str], str] = input) -> Devices:
    """Build Devices, refusing inconsistent hardware flags. The supply's typed ENABLE is asked by
    session.run itself, once per run, right before the output is enabled.

    :param args: parsed arguments
    :type args: argparse.Namespace
    :param confirm: prompt function
    :type confirm: callable
    :returns: devices
    :rtype: Devices
    """
    if args.power_supply:
        if not args.array:
            raise SystemExit("--power-supply needs --array")
        if args.ps_voltage is None or args.ps_current is None:
            raise SystemExit("--power-supply needs --ps-voltage and --ps-current (no defaults)")
    if args.channels is not None and args.array:
        raise SystemExit("--channels is for the synthetic source only")
    n_rim = array_io.RIM_N_CLUSTERS * array_io.RIM_N_SUB
    if getattr(args, "channel_set", "even") == "rim" and args.channels is not None and args.channels < n_rim:
        raise SystemExit(f"--channel-set rim keeps all {n_rim} rim-cluster elements: use --channels >= {n_rim} "
                         "or omit --channels")
    return Devices(arm_host=args.robot_host, real_array=bool(args.array), use_power_supply=bool(args.power_supply),
                   ps_voltage=args.ps_voltage, ps_current=args.ps_current, n_channels=args.channels, seed=args.seed,
                   channel_set=getattr(args, "channel_set", "even"),
                   start_latency_s=getattr(args, "assumed_start_latency", None),
                   live_ref_rule=getattr(args, "live_ref_rule", C.LIVE_REF_RULE),
                   allow_old_calibration=bool(getattr(args, "allow_old_calibration", False)),
                   allow_high_ct=bool(getattr(args, "allow_high_ct", False)))


def _at_home(tr: Trajectory) -> bool:
    return (np.linalg.norm(tr.p[0]) < 1e-9 and np.linalg.norm(tr.p[-1]) < 1e-9
            and rot_angle(tr.R[0]) < 1e-9 and rot_angle(tr.R[-1]) < 1e-9)


def pose_provider(plog: arm_io.PoseLogger, frames: Frames) -> Callable:
    """Phantom state at host times from the pose log (synthetic source ground truth).

    Reads only the rows around the query (``PoseLogger.window``, O(log n + window)). Copying
    the whole log here, once per synthetic render, held the GIL for 16-162 ms at 10k-100k rows
    and starved armctl's reader (9 % of packets lost in an 859 s move_pose run).

    :param plog: running logger
    :type plog: arm_io.PoseLogger
    :param frames: frames
    :type frames: Frames
    :returns: f(host_t (n,)) -> (p (n, 3), R (n, 3, 3)); nearest end state outside the log
    :rtype: callable
    """
    def f(t: np.ndarray):
        tq = np.asarray(t, float)
        log = _log_window(plog, tq)
        p, R = frames.array_from_tcp(log.actual)
        tq = np.clip(tq, log.host_t[0], log.host_t[-1])
        return interp_pose(tq, log.host_t, p, R_to_rotvec(R))
    return f


def _log_window(plog: arm_io.PoseLogger, t: np.ndarray) -> arm_io.PoseLog:
    """The pose-log rows bracketing the non-NaN query times ``t`` (a NaN query interpolates to
    NaN on any rows, so it does not widen the window).

    :param plog: running logger
    :type plog: arm_io.PoseLogger
    :param t: query times, (n,) host perf_counter s
    :type t: ndarray
    :returns: rows (empty only when the log is empty)
    :rtype: arm_io.PoseLog
    """
    tv = t[~np.isnan(t)]
    if tv.size == 0:
        return plog.window(np.inf, np.inf)
    return plog.window(float(tv.min()), float(tv.max()))


def plan(phases: list[PhaseSpec], n_ch: int, streamed: bool = True) -> dict:
    """Iterations and segments per phase.

    Raw phases (and ROLE_DRIFT phases, which run as raw): board-fill-limited segments (host RAM
    is no limit when streamed). Live reference: one segment (the boards must hold the whole set
    to load the reference by index); refused if it does not fit. Live test: one execution.

    :param phases: phases
    :type phases: list of PhaseSpec
    :param n_ch: stored channels
    :type n_ch: int
    :param streamed: raw records are streamed to disk
    :type streamed: bool
    :returns: name -> {"n_iter", "n_per", "n_seg", "program", "kind", "mode"}
    :rtype: dict
    """
    out = {}
    for ph in phases:
        kind = ph.kind
        if kind == "none":
            out[ph.name] = {"n_iter": 0, "n_per": 0, "n_seg": 0, "program": "", "kind": kind, "mode": ph.mode}
            continue
        n_iter = max(1, int(ph.acq_duration_s * ph.prf_hz))
        if kind == "raw":
            n_per, n_seg = array_io.segment_plan(ph.events, n_iter, n_ch, host_limit=not streamed)
        elif kind in ("live_ref", "mref_ref"):
            if n_iter > array_io.board_max_iterations(ph.events):
                raise ValueError(f"live reference {ph.name}: {n_iter} pulses do not fit one board buffer "
                                 f"({array_io.board_max_iterations(ph.events)})")
            n_per, n_seg = n_iter, 1
        else:
            n_per, n_seg = n_iter, 1
        out[ph.name] = {"n_iter": n_iter, "n_per": n_per, "n_seg": n_seg, "program": f"{ph.name}_loop",
                        "kind": kind, "mode": ph.mode}
    return out


def _check_phases(phases: list[PhaseSpec]) -> None:
    names = [p.name for p in phases]
    if len(set(names)) != len(names):
        raise ValueError("phase names must be unique")
    loaded = None                                  # the live reference currently held on the boards
    arm_only = [ph.mode == C.MODE_ARM_ONLY for ph in phases]
    if any(arm_only) and not all(arm_only):
        raise ValueError("arm-only phases cannot be mixed with array phases in one run")
    for ph in phases:
        if ph.mode == C.MODE_ARM_ONLY:
            if ph.events or ph.reference_phase or ph.move_plan is not None:
                raise ValueError(f"arm-only phase {ph.name}: no events, no reference phase, streamed motion only")
            continue
        if ph.mode == C.MODE_MREF:
            if len(ph.events) != 1 or ph.move_plan is not None:
                raise ValueError(f"mref phase {ph.name}: the interrogation event alone, streamed motion only")
            if ph.kind == "mref_ref":
                if ph.program is None:
                    raise ValueError(f"mref reference phase {ph.name}: needs a CaptureProgram")
                loaded = ("mref", ph.name)
            elif loaded != ("mref", ph.reference_phase):
                raise ValueError(f"mref {ph.role} {ph.name}: reference_phase must be the most recent mref reference "
                                 f"phase; the boards hold one reference set")
            elif ph.kind == "comp" and ph.program is None:
                raise ValueError(f"mref treatment phase {ph.name}: needs a TreatProgram")
            continue
        if ph.mode not in C.MODES:
            raise ValueError(f"phase {ph.name}: mode {ph.mode!r} not in {C.MODES}")
        if ph.mode == C.MODE_LIVE:
            if len(ph.events) != 1:
                raise ValueError(f"live phase {ph.name}: the interrogation event alone")
            if ph.kind == "live_ref":
                loaded = ph.name
            elif ph.reference_phase != loaded or loaded is None:
                raise ValueError(f"live {ph.role} {ph.name}: reference_phase must be the most recent live reference "
                                 f"phase ({loaded!r}); the boards hold one reference")


def _prepare_out(out_path: str) -> str:
    """Create the output folder and refuse an existing file, before any device is touched."""
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; run files are never overwritten")
    if not os.access(os.path.dirname(out_path), os.W_OK):
        raise PermissionError(f"cannot write in {os.path.dirname(out_path)}")
    return out_path


def reference_chooser(rule: str, plog: arm_io.PoseLogger, frames: Frames, source, start_latency_s: float,
                      max_n: int = C.LIVE_REF_MAX_PULSES) -> Callable:
    """The live-mode acquisition-time reference rule as a callback for the array source.

    Poses of the reference pulses are estimated from their board stamps, the segment's
    executeCommand stamp (``source.seg_h1``) + ``start_latency_s`` and the pose log; the
    chosen pulse's estimated pose is always returned.

    :param rule: "medoid" or "home_medoid"
    :type rule: str
    :param plog: running pose logger
    :type plog: arm_io.PoseLogger
    :param frames: frames
    :type frames: Frames
    :param source: array source (provides seg_h1)
    :type source: TransducerSource or SyntheticSource
    :param start_latency_s: assumed start latency, s
    :type start_latency_s: float
    :param max_n: subsample limit for the medoid
    :type max_n: int
    :returns: f(wfs (n, n_ch, ns) int16, board_t (n, n_ch)) -> info dict
    :rtype: callable
    """
    from . import sync, vpets

    def choose(wfs: np.ndarray, board_t: np.ndarray) -> dict:
        p = R = None
        try:
            bc = sync.fit_board_clocks(board_t, source.channels.board)
            t = source.seg_h1 + start_latency_s + (bc["ref_t"] - bc["ref_t"][0])
            log = _log_window(plog, np.asarray(t, float))      # not plog.log(): O(n) GIL hold mid-run
            pl, Rl = frames.array_from_tcp(log.actual)
            p, R = interp_pose(np.clip(t, log.host_t[0], log.host_t[-1]), log.host_t, pl, R_to_rotvec(Rl))
        except Exception:
            logger.exception("reference pose estimate failed")
            if rule == "home_medoid":
                raise
        ref = vpets.choose_reference(wfs, rule, p, R, C.LIVE_HOME_TOL_M, C.LIVE_HOME_TOL_RAD, max_n=max_n)
        info = {"index": ref.index, "rule": ref.rule, "set_idx": ref.set_idx, "d_set": ref.d_set, "wf": ref.wf,
                "n_set": int(len(wfs)), "subsampled": bool(len(ref.set_idx) < len(wfs)),
                "n_candidates": ref.n_candidates}
        if p is not None:
            info["p_m"], info["rotvec"] = p[ref.index], R_to_rotvec(R[ref.index])
        return info
    return choose


def mref_chooser(match: Callable, plog: arm_io.PoseLogger, frames: Frames, source, start_latency_s: float
                 ) -> Callable:
    """A mode-mref capture's chooser for the array source: the captured pulses' poses estimated as
    in reference_chooser (board stamps, the segment's executeCommand stamp, the pose log), then
    ``match(wfs, board_t, p_m, R)`` (mref.CaptureProgram.match) picks the K slots. A failed pose
    estimate passes p_m = R = None.

    :param match: the capture program's chooser
    :type match: callable
    :param plog: running pose logger
    :type plog: arm_io.PoseLogger
    :param frames: frames
    :type frames: Frames
    :param source: array source (provides seg_h1, channels)
    :type source: TransducerSource or SyntheticSource
    :param start_latency_s: assumed start latency, s
    :type start_latency_s: float
    :returns: f(wfs (n, n_ch, ns) int16, board_t (n, n_ch)) -> info dict with "indices" (K,)
    :rtype: callable
    """
    from . import sync

    def choose(wfs: np.ndarray, board_t: np.ndarray) -> dict:
        p = R = None
        try:
            bc = sync.fit_board_clocks(board_t, source.channels.board)
            t = source.seg_h1 + start_latency_s + (bc["ref_t"] - bc["ref_t"][0])
            log = _log_window(plog, np.asarray(t, float))
            pl, Rl = frames.array_from_tcp(log.actual)
            p, R = interp_pose(np.clip(t, log.host_t[0], log.host_t[-1]), log.host_t, pl, R_to_rotvec(Rl))
        except Exception:
            logger.exception("capture pose estimate failed")
        return match(wfs, board_t, p, R)
    return choose


def run(experiment: str, phases: list[PhaseSpec], devices: Devices, calibration_path: str,
        out_path: str | None = None, params: dict | None = None, confirm: Callable[[str], str] | None = None) -> str:
    """Run the phases and write one run file; returns its path. See DESIGN.md "Safety model".

    Refuses before touching any device if: the calibration is missing/invalid (or a dry-run
    file with a real arm, its robot_host differs, it is not from today without
    ``allow_old_calibration``, or the operator does not type CONFIRM_WORD after its summary); a
    phase does not start and end at home; any trajectory leaves the envelope or ServoLimits; the
    modes are inconsistent; a charge time needs permission; the output file exists; another
    real-device run already happened in this process. Motion needs GO_WORD typed (real arm);
    the HV output needs ENABLE_WORD typed once per run and is on only from just before a
    phase's acquisition (arm at home) until that acquisition ends.

    :raises RunAborted: Ctrl-C or an unconfirmed prompt, after cleanup (carries the partial file)
    :param experiment: experiment name stored in the file
    :type experiment: str
    :param phases: phases in order
    :type phases: list of PhaseSpec
    :param devices: devices
    :type devices: Devices
    :param calibration_path: calibration.json
    :type calibration_path: str
    :param out_path: run-file path (default runfile.new_run_path)
    :type out_path: str or None
    :param params: extra parameters stored in the file
    :type params: dict or None
    :param confirm: prompt function (None = input when a real device is involved)
    :type confirm: callable or None
    :returns: run-file path
    :rtype: str
    """
    real_arm = devices.arm_host is not None
    if confirm is None and devices.real:
        confirm = input
    cal = calibration.load(calibration_path, allow_dry_run=not real_arm)
    if real_arm and cal["robot_host"] != devices.arm_host:
        raise calibration.CalibrationError(f"calibration is for {cal['robot_host']}, not {devices.arm_host}")
    if real_arm:
        calibration.check_fresh(cal, allow_old=devices.allow_old_calibration)
        if not cal.get("axes_confirmed"):
            raise calibration.CalibrationError("the calibration's axes were not confirmed by the guided move "
                                               "(session_calibration.py); refused for a real arm")
    if devices.use_power_supply and not devices.real_array:
        raise ValueError("power supply without the real array")
    arm_only = bool(phases) and all(ph.mode == C.MODE_ARM_ONLY for ph in phases)
    if arm_only and (devices.real_array or devices.use_power_supply):
        raise ValueError("arm-only run with the array or the power supply requested; refused (no array is used)")
    frames, env = calibration.frames(cal), calibration.envelope(cal)
    limits = arm_io.default_limits()
    _check_phases(phases)
    array_io.allow_high_ct(devices.allow_high_ct)
    tcps = {}
    for ph in phases:
        if not _at_home(ph.trajectory):
            raise EnvelopeError(f"phase {ph.name}: trajectory must start and end at home")
        validate_trajectory(ph.trajectory, frames, env, limits)
        if ph.move_plan is not None:
            arm_io.validate_plan(ph.move_plan, frames, env, limits)
        tcps[ph.name] = frames.tcp_from_array(ph.trajectory.p, ph.trajectory.R)
        for e in ph.events:
            e.validate()
        if not arm_only:
            array_io.iteration_layout(ph.events, ph.prf_hz)

    dead = calibration.tx_dead(cal)
    if devices.real_array:
        channels = array_io.load_channel_map(tx_dead=dead)
    else:
        channels = array_io.load_channel_map(max_channels=devices.n_channels, subset=devices.channel_set,
                                             elements=devices.elements, tx_dead=dead)
    plans = plan(phases, len(channels))
    timing = {"arm_only": True} if arm_only else devices.timing()
    dev_desc = devices.describe()
    if arm_only:
        dev_desc.update(array="none (arm only)", power_supply=False, n_channels=None)
    out_path = _prepare_out(out_path or runfile.new_run_path(experiment))
    if real_arm:
        calibration.confirm_for_invocation(cal, confirm)            # typed, every invocation, before any device
    if devices.real_array and not devices.use_power_supply:
        confirm_supply_off(confirm)
        dev_desc["supply_off_confirmed"] = True
    if devices.real:
        claim_real_device_run(f"{experiment} -> {out_path}")
    run_params = {"phases": {ph.name: {"role": ph.role, "prf_hz": ph.prf_hz, **plans[ph.name]} for ph in phases},
                  **(params or {}), "settings": settings.active()}
    writer = runfile.RunWriter(out_path, experiment=experiment, params=run_params, calibration=cal,
                               channels=channels, devices=dev_desc)
    writer.set_json_attr("timing", timing)
    if arm_only:
        source = NullSource()
    elif devices.real_array:
        os.environ.setdefault("HISTO_SKIP_DONE_DIALOG", "1")  # else the script never exits (sukesChip CLAUDE.md 3)
        source = array_io.TransducerSource(channels, devices.use_power_supply, devices.ps_voltage, devices.ps_current)
    else:
        source = array_io.SyntheticSource(channels, realtime=True, seed=devices.seed, model=devices.synthetic_model,
                                          start_latency_s=timing["synthetic_true_start_latency_s"])
    guard = None
    workers: dict = {}
    aborted, reason, interrupted = True, "did not finish", False
    plog = None
    try:
        array_info = source.connect()                                 # supply connected (output OFF) if requested
        guard = SigintGuard().install()
        for ph in phases:
            pl = plans[ph.name]
            if pl["kind"] != "none":
                kw = {"program": ph.program} if ph.program is not None else {}
                source.prepare(pl["program"], ph.events, ph.prf_hz, pl["n_per"], kind=pl["kind"], **kw)
        writer.set_json_attr("params", run_params)                    # a program's preflight may add to params
        with arm_io.open_arm(devices.arm_host, fake_kwargs=devices.fake_arm) as arm:
            guard.on_hard_exit = lambda: (source.hv_off(), arm.stop())
            try:
                pre = arm_io.preflight(arm)
                setpoints = arm_io.SetpointBox()
                plog = arm_io.PoseLogger(arm, setpoints).start()
                fence = RuntimeFence(frames, env)
                if not devices.real_array and not arm_only:
                    source.pose_at = pose_provider(plog, frames)
                if not arm_only:
                    source.ref_chooser = reference_chooser(devices.live_ref_rule, plog, frames, source,
                                                           timing["start_latency_s"])
                writer.set_json_attr("array_info", {**array_info, "preflight": pre})
                stream_kw = dict(arm=arm, fence=fence, plog=plog, setpoints=setpoints, limits=limits)
                move_kw = dict(frames=frames, env=env, fence=fence, plog=plog, limits=limits)
                if phases[0].move_plan is None:
                    _go_home(stream_kw, frames, env, limits, real_arm, confirm, workers)
                else:
                    _go_home_move(arm, move_kw, real_arm, confirm, workers, guard)
                hv_confirmed = False
                for ph in phases:
                    cur = _measured(plog)
                    validate_trajectory(ph.trajectory, frames, env, limits, current_tcp=cur)
                    if real_arm:
                        require_word(confirm, _phase_prompt(ph))
                    if devices.use_power_supply and not hv_confirmed:
                        require_word(confirm, f"HV output ON at {devices.ps_voltage} V / {devices.ps_current} A "
                                     f"for this run's acquisitions.", C.ENABLE_WORD)
                        hv_confirmed = True
                    pl = plans[ph.name]
                    settled = _settle_still(ph.settle_s, plog) if ph.settle_s > 0 else None
                    writer.begin_phase(ph.name, ph.role, ph.events, ph.prf_hz, pl["program"], pl["n_per"],
                                       pl["n_seg"], ph.trajectory, tcps[ph.name], ph.reference_phase, mode=ph.mode,
                                       move_mode=ph.move_mode, settle=settled)
                    source.hv_on()                                    # arm at home, every check and prompt done
                    try:
                        if ph.move_plan is None:
                            worker = arm_io.ArmWorker(tcp_poses=tcps[ph.name], **stream_kw)
                        else:
                            worker = arm_io.MoveSequenceWorker(arm, ph.move_plan, **move_kw)
                            worker.phase_name = ph.name
                        workers["phase"] = worker.start()
                        if not worker.started.wait(ARM_START_TIMEOUT_S) or "exc" in worker.box:
                            raise RuntimeError(f"arm did not start: {worker.box.get('exc')!r}") from worker.box.get("exc")

                        hook = getattr(ph.program, "poll", None)

                        def poll() -> None:
                            guard.check()
                            if "exc" in worker.box:
                                raise RuntimeError(f"arm failed: {worker.box['exc']!r}") from worker.box["exc"]
                            if hook is not None:
                                hook(worker)
                        if pl["kind"] == "mref_ref":
                            source.ref_chooser = mref_chooser(ph.program.match, plog, frames, source,
                                                              timing["start_latency_s"])

                        for _ in range(pl["n_seg"]):
                            sink = writer.pulse_sink(ph.name, ph.events) if pl["kind"] == "raw" else None
                            kw = {"live_sink": writer.live_sink(ph.name)} if pl["kind"] == "live_test" else {}
                            if pl["kind"] == "comp":
                                kw = {"live_sink": writer.frames_sink(ph.name)}
                            with guard.deferring():
                                seg = source.run_segment(pl["program"], poll, sink=sink, **kw)
                            writer.add_segment(ph.name, seg)          # tables of a streamed segment, in order
                            guard.check()
                    finally:
                        source.hv_off()                               # acquisition (incl. transfer) has ended
                    if ph.move_plan is None:
                        deadline = time.perf_counter() + ph.trajectory.duration_s + ARM_JOIN_EXTRA_S
                        while worker.alive() and time.perf_counter() < deadline:
                            poll()
                            time.sleep(0.01)
                        res = worker.join(timeout=1.0).__dict__
                    else:
                        res = _finish_moves(worker, writer, poll)
                    writer.end_phase(ph.name, res)
                    workers.pop("phase", None)
            finally:
                source.hv_off()
                for w in workers.values():
                    if w.alive():
                        w.request_stop()                              # move_pose in flight: arm.stop(), retried
                        w.wait(3.0)
                    if isinstance(w, arm_io.MoveSequenceWorker) and w.phase_name and not w.written:
                        try:
                            writer.write_moves(w.phase_name, w.record(), array_end_t=np.nan,
                                               arm_finished_before_array_end=None, aborted=True)
                            w.written = True
                        except Exception:
                            logger.exception("writing the move table of the aborted phase failed")
        aborted, reason = False, ""
    except KeyboardInterrupt as exc:
        aborted, reason, interrupted = True, f"interrupted: {exc}" if str(exc) else "Ctrl-C", True
        logger.error("run aborted (%s): supply off, arm stopped", reason)
    except BaseException as exc:
        aborted, reason = True, f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # safety first: nothing below may skip the supply-off or the program teardown
        with contextlib.suppress(Exception):
            source.hv_off()
        with contextlib.suppress(Exception):
            if aborted:
                source.abort()
        with contextlib.suppress(Exception):
            source.close()
        try:
            if plog is not None:
                log = plog.stop()
                writer.write_arm_log(log, frames, arm_io.packet_report(log))
        except Exception:
            logger.exception("writing the arm log failed")
        try:
            if getattr(source, "loop_stalls", None) is not None:
                writer.write_loop_stalls(source.loop_stalls.table())
        except Exception:
            logger.exception("writing the main-loop stalls failed")
        try:
            writer.close(aborted, reason)
        except Exception:
            logger.exception("closing the run file failed")
        if guard is not None:
            guard.restore()
        array_io.allow_high_ct(False)
    if interrupted:
        raise RunAborted(out_path, reason)
    return out_path


class NullSource:
    """Stand-in for the array in an arm-only run (C.MODE_ARM_ONLY): connects to nothing, fires
    nothing, has no supply. Its phases have n_seg = 0, so run_segment is never called; the run
    file gets empty wfs/segments groups and array_info {"arm_only": True}."""
    loop_stalls = None

    def connect(self) -> dict:
        return {"arm_only": True, "note": "no array connected: this file holds no waveforms and no board norms"}

    def prepare(self, *a, **k) -> None:
        raise RuntimeError("NullSource: an arm-only run has no array program")

    def run_segment(self, *a, **k):
        raise RuntimeError("NullSource: an arm-only run has no array program")

    def hv_on(self) -> None:
        pass

    def hv_off(self) -> None:
        pass

    def abort(self) -> None:
        pass

    def close(self, kill: bool = False) -> None:
        pass


def _settle_still(settle_s: float, plog: arm_io.PoseLogger) -> dict:
    """Leave the arm still at home for ``settle_s`` (no command is sent; the pose logger keeps
    logging). A first Ctrl-C raises KeyboardInterrupt from the sleep (no Transducer program runs).

    :param settle_s: wait
    :type settle_s: float, s
    :param plog: running pose logger
    :type plog: arm_io.PoseLogger
    :returns: {"settle_s", "t0", "t1"}; t0 / t1 host perf_counter, the clock of arm_log and live
    :rtype: dict
    :raises RuntimeError: the pose logger stopped during the wait
    """
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < settle_s:
        if plog.error is not None:
            raise RuntimeError(f"pose logger stopped during the settle wait: {plog.error!r}")
        time.sleep(0.02)
    return {"settle_s": float(settle_s), "t0": t0, "t1": time.perf_counter()}


def _measured(plog: arm_io.PoseLogger) -> np.ndarray:
    row = plog.latest()
    return np.asarray(row[3:9], float)


def _phase_prompt(ph: PhaseSpec) -> str:
    """The operator's "go" prompt text for one phase."""
    if ph.settle_s > 0:
        return (f"[{ph.settle_s:g} s settle at home, arm still, before recording] "
                + _phase_prompt(dataclasses.replace(ph, settle_s=0.0)))
    mp = ph.move_plan
    if mp is None:
        return (f"Phase {ph.name} ({ph.mode}): {ph.trajectory.duration_s:.1f} s of motion "
                f"({ph.trajectory.meta.get('kind', '?')}).")
    if not mp.steps:
        return f"Phase {ph.name} ({ph.mode}): arm still at home for {mp.duration_bound_s:.1f} s, no motion command."
    return (f"Phase {ph.name} ({ph.mode}): {len(mp.steps)} BLOCKING moves at {mp.speed_m_s * 1e3:.1f} mm/s with "
            f"{mp.steps[0].hold_s:g} s holds ({ph.trajectory.meta.get('kind', '?')}); array runs "
            f"{mp.duration_bound_s:.0f} s (upper bound), the arm then waits at home.")


def _finish_moves(worker: arm_io.MoveSequenceWorker, writer: runfile.RunWriter, poll: Callable[[], None]) -> dict:
    """After a move_pose phase's acquisition: record whether the arm sequence finished before
    the array program, wait for it (bounded by what remains of its duration bound +
    ARM_JOIN_EXTRA_S, polling the fence), write the move table, and return the result.

    :param worker: the phase's worker
    :type worker: arm_io.MoveSequenceWorker
    :param writer: run-file writer
    :type writer: runfile.RunWriter
    :param poll: raises on Ctrl-C or a worker exception
    :type poll: callable
    :returns: worker.finish()
    :rtype: dict
    """
    t_end = time.perf_counter()
    early = worker.sequence_done()
    if not early:
        n = int(np.sum(np.isfinite(worker.rec["t_return"])))
        logger.warning("phase %s: the array program ended before the arm sequence (%d of %d moves returned); the "
                       "remaining moves have no pulses. Recorded in moves/ (arm_finished_before_array_end = False)",
                       worker.phase_name, n, len(worker.plan.steps))
    deadline = time.perf_counter() + worker.remaining_bound_s() + ARM_JOIN_EXTRA_S
    while not worker.sequence_done() and time.perf_counter() < deadline:
        poll()
        time.sleep(0.01)
    try:
        return worker.finish(timeout=1.0)
    finally:
        writer.write_moves(worker.phase_name, worker.record(), array_end_t=t_end, arm_finished_before_array_end=early)
        worker.written = True


def _go_home_move(arm, move_kw: dict, real_arm: bool, confirm, workers: dict, guard: SigintGuard) -> None:
    """Blocking-move counterpart of _go_home: within HOME_TOL_M / HOME_TOL_RAD, one movel to home at
    HOME_MOVE_SPEED_M_S / HOME_MOVE_ACCEL_M_S2 (validated from the measured pose, "go" on a real
    arm, monitored like a phase); refuse if farther. The worker sits in ``workers["home"]``."""
    frames, env, plog, limits = move_kw["frames"], move_kw["env"], move_kw["plog"], move_kw["limits"]
    cur = _measured(plog)
    p, R = frames.array_from_tcp(cur)
    d, a = float(np.linalg.norm(p)), float(rot_angle(R))
    if d < HOME_EXACT_M and a < HOME_EXACT_RAD:
        return
    if d > C.HOME_TOL_M or a > C.HOME_TOL_RAD:
        raise EnvelopeError(f"arm is {d * 1e3:.1f} mm / {np.rad2deg(a):.2f} deg from home; jog it closer "
                            f"(<= {C.HOME_TOL_M * 1e3:.0f} mm / {np.rad2deg(C.HOME_TOL_RAD):.1f} deg)")
    v, acc = C.HOME_MOVE_SPEED_M_S, C.HOME_MOVE_ACCEL_M_S2
    home = frames.tcp_from_array(np.zeros(3), np.eye(3))
    validate_move(frames, env, limits, cur, home, v, acc)
    if real_arm:
        require_word(confirm, f"Blocking move home ({d * 1e3:.2f} mm, {np.rad2deg(a):.2f} deg) at {v * 1e3:.0f} mm/s.")
    step = arm_io.MoveStep(np.zeros(3), np.eye(3), 0.0, 0.0, "home")
    plan = arm_io.MovePlan([step], v, acc, 0.0, arm_io.move_time_bound(d, a, v, acc))
    w = workers["home"] = arm_io.MoveSequenceWorker(arm, plan, **move_kw).start()
    deadline = time.perf_counter() + plan.duration_bound_s + ARM_JOIN_EXTRA_S
    while not w.sequence_done() and time.perf_counter() < deadline:
        guard.check()
        if "exc" in w.box:
            break
        time.sleep(0.01)
    w.finish(timeout=1.0)
    workers.pop("home", None)


def _go_home(stream_kw: dict, frames: Frames, env, limits, real_arm: bool, confirm,
             workers: dict | None = None) -> None:
    """Servo slowly to home if within HOME_TOL_M / HOME_TOL_RAD; refuse if farther. The worker is
    put in ``workers["home"]`` so the caller's cleanup can stop it."""
    plog = stream_kw["plog"]
    cur = _measured(plog)
    p, R = frames.array_from_tcp(cur)
    d, a = float(np.linalg.norm(p)), float(rot_angle(R))
    if d < HOME_EXACT_M and a < HOME_EXACT_RAD:
        return
    if d > C.HOME_TOL_M or a > C.HOME_TOL_RAD:
        raise EnvelopeError(f"arm is {d * 1e3:.1f} mm / {np.rad2deg(a):.2f} deg from home; jog it closer "
                            f"(<= {C.HOME_TOL_M * 1e3:.0f} mm / {np.rad2deg(C.HOME_TOL_RAD):.1f} deg)")
    tr = approach(p, R)
    validate_trajectory(tr, frames, env, limits, current_tcp=cur)
    if real_arm:
        require_word(confirm, f"Approach home ({d * 1e3:.2f} mm, {np.rad2deg(a):.2f} deg) slowly.")
    w = arm_io.ArmWorker(tcp_poses=frames.tcp_from_array(tr.p, tr.R), **stream_kw).start()
    if workers is not None:
        workers["home"] = w
    w.join(tr.duration_s + ARM_JOIN_EXTRA_S)
    if workers is not None:
        workers.pop("home", None)
