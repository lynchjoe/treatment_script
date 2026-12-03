"""UR5 access: connect, preflight, per-packet pose logger, trajectory streaming on a worker
thread, and a fake arm that publishes 125 Hz packets with a ~115 ms tracking lag.

Real-device calls used here (AC = ~/robot-arm-control/src/armctl):

- ``connect_arm("ur", host=...)`` as a context manager (AC factory.py:37, core/base.py:229-247)
- ``arm.speed_fraction() / safety_mode() / program_state()`` (AC backends/universal_robots/driver.py:470-580)
- ``arm.begin_servo(servo_params, period_s=) / servo_pose / end_servo / stop`` (driver.py:795-904)
- ``ServoGuard`` (AC core/base.py:21-54), ``ServoLimits`` (AC core/types.py:107-138)
- PRIVATE: ``arm._states`` (``_StateBuffer``, driver.py:161-238) and its ``_cv/_state/_stamp/_seq``,
  read atomically so the pose and its host stamp come from the same packet. armctl has
  no public per-packet read; the scout's suggested ``wait_state()`` does not exist yet.

Streaming mirrors ``RobotArm.stream_poses`` (AC core/base.py:135-172) with three changes:
a stop_event, the runtime fence before every setpoint, and a settle that warns instead of
raising (base settle's 1e-3 rad/s threshold is below actual_qd noise and raises
MotionError after good streams, docs/hardware_tests.md:152,155).

"Commanded pose" per packet is the setpoint this process last wrote before the packet's
host receipt. The controller's own target_TCP_pose is not in armctl's recipe
(backends/universal_robots/recipes.xml) and adding it needs an armctl change. During
blocking moves (MoveSequenceWorker) no setpoint is in effect, so it is NaN.

Blocking moves (exp1 staircases with STAIR_MOVE_MODE "move_pose"; never run on hardware):

- ``arm.move_pose(Pose, MotionParams(velocity, acceleration, blend_radius=0.0), settle=True)``
  (AC driver.py:562-573): one movel through armctl.urp's register handshake on the same RTDE
  connection as servo (AC docs/ur_driver_notes.md:614-643); blocks until done_seq, then
  armctl's settle (|qd| < 1e-3 rad/s for 4 packets, or warns after 2 s, AC driver.py:1006-1027).
  Raises URTimeoutError (arm already stopped) past ``move_timeout`` (AC driver.py:154-158).
- Stop: ``arm.stop()`` from another thread writes IDLE; the script kills the motion thread and
  runs stopl at its hard-coded 3 m/s^2 (AC polyscope/armctl_lib.script:57-58, 121-130); the
  blocked move_pose then raises MotionError "interrupted" (hardware-verified in armctl
  2026-11-04, ~40 ms). A stop written in the window between move_pose's mode write and its seq
  write can be lost (AC driver.py:968-975, unlocked); MoveSequenceWorker._halt repeats stop()
  every 50 ms while a move is in flight to cover it.
"""

from __future__ import annotations

import bisect
import contextlib
import logging
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Iterator

import numpy as np
from armctl import JointState, MotionParams, Pose, ServoLimits
from armctl.core.base import RobotArm, ServoGuard
from armctl.core.exceptions import ArmConnectionError, MotionError, SafetyError
from armctl.backends.universal_robots.driver import SETTLE_TIMEOUT_S as AC_SETTLE_TIMEOUT_S
from armctl.backends.universal_robots.driver import _StateBuffer, move_timeout, trapezoid_time

from . import config as C
from .geometry import (FenceViolation, Frames, RuntimeFence, R_to_rotvec, point_segment_distance, rot_angle,
                       rotvec_to_R, trapezoid_profile, validate_move)

logger = logging.getLogger(__name__)

FAKE_HOME_TCP = (0.40, -0.35, 0.45, np.pi, 0.0, 0.0)  # tool z down; exercises the rotvec flip near pi
LOG_COLS = 1 + 1 + 1 + 6 + 6 + 1 + 6                  # host_t, ctrl_t, seq, actual, commanded, cmd_valid, qd


class PreflightError(RuntimeError):
    """The robot is not in a state to stream (slider, safety mode, program)."""


def default_limits() -> ServoLimits:
    """ServoLimits used for every stream in these experiments (tighter than armctl's).

    :returns: limits
    :rtype: armctl.ServoLimits
    """
    return ServoLimits(max_first_step_m=C.SERVO_FIRST_STEP_M, max_speed_mps=C.SERVO_MAX_SPEED_M_S,
                       max_first_step_rad=C.SERVO_FIRST_STEP_RAD, max_ang_speed_rps=C.SERVO_MAX_ANG_RAD_S)


def servo_params():
    """:returns: URServoParams at the measured defaults (driver.py:116-127)
    :rtype: URServoParams
    """
    from armctl.backends.universal_robots.driver import URServoParams
    return URServoParams(lookahead_time=C.SERVO_LOOKAHEAD_S, gain=C.SERVO_GAIN)


@contextlib.contextmanager
def open_arm(host: str | None, *, read_only: bool = False, fake_kwargs: dict | None = None) -> Iterator[RobotArm]:
    """Connect to the UR (``host``) or build a FakeURArm (``host`` None); stop + disconnect on exit.

    ``read_only`` connects without pressing Play and leaves the pendant program alone on
    exit, so the operator can jog on the pendant while poses are read (used only by
    session_calibration.py; URConfig start/stop flags, AC backends/universal_robots/config.py:42-55).

    :param host: robot IP, or None for the fake arm
    :type host: str or None
    :param read_only: do not start/stop the pendant program
    :type read_only: bool
    :param fake_kwargs: FakeURArm keyword arguments
    :type fake_kwargs: dict or None
    :returns: connected arm
    :rtype: contextmanager of RobotArm
    """
    if host is None:
        arm = FakeURArm(**(fake_kwargs or {}))
    else:
        from armctl import connect_arm
        kw = {"start_program_on_connect": False, "stop_program_on_disconnect": False} if read_only else {}
        arm = connect_arm("ur", host=host, **kw)
    with arm:
        yield arm


def preflight(arm: RobotArm) -> dict:
    """Refuse to stream unless the pendant slider is 100 %, safety is NORMAL and armctl.urp plays.

    :param arm: connected arm
    :type arm: RobotArm
    :returns: what was read
    :rtype: dict
    :raises PreflightError: any check fails
    """
    out = {"speed_fraction": float(arm.speed_fraction()), "safety_mode": arm.safety_mode(),
           "program_state": arm.program_state()[0]}
    if out["speed_fraction"] < C.MIN_SPEED_FRACTION:
        raise PreflightError(f"pendant speed slider {out['speed_fraction'] * 100:.0f} %; set it to 100 %")
    if out["safety_mode"] != "NORMAL":
        raise PreflightError(f"safety mode {out['safety_mode']}; clear it on the pendant")
    if out["program_state"] != "PLAYING":
        raise PreflightError(f"pendant program {out['program_state']}; armctl.urp must be playing")
    return out


# ---- setpoint box and pose logger -----------------------------------------------------
class SetpointBox:
    """The last setpoint written by the streaming thread, read by the logger thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pose: np.ndarray | None = None
        self._t = np.nan

    def set(self, pose: np.ndarray) -> None:
        """:param pose: TCP pose just written, (6,)
        :type pose: ndarray
        """
        with self._lock:
            self._pose = np.asarray(pose, float)
            self._t = time.perf_counter()

    def clear(self) -> None:
        """Mark "no setpoint in effect" (outside servo mode)."""
        with self._lock:
            self._pose = None

    def get(self) -> np.ndarray | None:
        """:returns: setpoint in effect or None
        :rtype: ndarray (6,) or None
        """
        with self._lock:
            return self._pose


@dataclass
class PoseLog:
    """Every RTDE packet the logger saw.

    :ivar host_t: host perf_counter at receipt (reader thread stamp), (n,) s
    :ivar ctrl_t: controller timestamp from the same packet, (n,) s
    :ivar seq: reader-thread packet counter, (n,)
    :ivar actual: actual_TCP_pose, (n, 6)
    :ivar commanded: setpoint in effect at receipt, NaN if none, (n, 6)
    :ivar qd: actual_qd, (n, 6) rad/s
    :ivar logger_lag_s: per row, perf_counter when the logger copied the packet minus host_t
        (what ``arm.get_state_age()`` returned at that moment), (n,) float32 s; None when not
        recorded (windows, slices, older files)
    """
    host_t: np.ndarray
    ctrl_t: np.ndarray
    seq: np.ndarray
    actual: np.ndarray
    commanded: np.ndarray
    qd: np.ndarray
    logger_lag_s: np.ndarray | None = None

    @classmethod
    def from_rows(cls, rows: np.ndarray) -> "PoseLog":
        """:param rows: logger rows, (n, LOG_COLS)
        :type rows: ndarray
        :returns: log
        :rtype: PoseLog
        """
        r = np.asarray(rows, float).reshape(-1, LOG_COLS)
        cmd = r[:, 9:15].copy()
        cmd[r[:, 15] == 0] = np.nan
        return cls(r[:, 0], r[:, 1], r[:, 2].astype(np.int64), r[:, 3:9], cmd, r[:, 16:22])


class PoseLogger:
    """Records every RTDE packet on its own thread.

    Waits on the driver's state buffer and copies (state, stamp, seq) under its lock,
    so the pose and its host time are from the same packet (fixes the race the scout
    found in PoseTrace, robot-arm-control examples/histotripsy_experiment.py:184-198).
    The work per packet is one tuple append (plus one float for the logger lag).

    Mid-run readers must not convert the whole log: ``log()`` is one GIL-holding numpy call
    over every row (~45 ms at 100k rows), and armctl's reader keeps only the newest packet,
    so any hold > 8 ms drops packets. Use ``latest()``, ``window(t0, t1)`` or ``since(i0)``;
    ``log()`` / ``stop()`` are for after the run. Rows are append-only and sorted by host_t
    (the reader's perf_counter stamp at publish).

    Not recorded: the packet's age when the reader published it and armctl's skipped-packet
    count. armctl exposes neither publicly (the RTDE object's ``skipped_package_count`` sits
    on the private ``URArm._con``); skips show as ctrl_t steps (packet_report ``ctrl_dropped``).

    :param arm: connected arm (URArm or FakeURArm)
    :type arm: RobotArm
    :param setpoints: setpoint box written by the streaming thread
    :type setpoints: SetpointBox
    """

    def __init__(self, arm: RobotArm, setpoints: SetpointBox) -> None:
        self.arm = arm
        self.setpoints = setpoints
        self._rows: list[tuple] = []
        self._lag: list[float] = []          # appended before its row, so len(_lag) >= len(_rows) mid-run
        self._stop = threading.Event()
        self._latest: tuple | None = None
        self._latest_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="vpets-pose-logger", daemon=True)
        self.error: BaseException | None = None

    def start(self) -> "PoseLogger":
        """:returns: self, after the first packet is logged
        :rtype: PoseLogger
        """
        self._thread.start()
        t0 = time.perf_counter()
        while self.latest() is None:
            if self.error is not None or time.perf_counter() - t0 > 2.0:
                raise ArmConnectionError(f"pose logger saw no packet: {self.error!r}")
            time.sleep(0.001)
        return self

    def stop(self) -> PoseLog:
        """:returns: everything logged
        :rtype: PoseLog
        """
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.log()

    def log(self) -> PoseLog:
        """Snapshot of the whole log. O(n) with the GIL held: after the run only (class docstring).

        :returns: every row so far, with logger_lag_s
        :rtype: PoseLog
        """
        rows = list(self._rows)
        n = len(rows)
        lag = np.array(self._lag[:n], np.float32)
        log = PoseLog.from_rows(np.array(rows) if rows else np.zeros((0, LOG_COLS)))
        log.logger_lag_s = lag if len(lag) == n else None
        return log

    def window(self, t0: float, t1: float) -> PoseLog:
        """Rows with host_t in [t0, t1], plus one row either side, and at least two rows when the
        log has two, so interpolation and clipping to the window ends give the same result as on
        the whole log. Cost O(log n + window): binary search, then only the slice is converted.

        :param t0: window start, host perf_counter s
        :type t0: float
        :param t1: window end, host perf_counter s (swapped with t0 if smaller)
        :type t1: float
        :returns: the rows (empty only when the log is empty); logger_lag_s None
        :rtype: PoseLog
        """
        rows = self._rows
        n = len(rows)
        if n == 0:
            return PoseLog.from_rows(np.zeros((0, LOG_COLS)))
        t0, t1 = (t0, t1) if t0 <= t1 else (t1, t0)
        key = lambda r: r[0]  # noqa: E731
        i0 = max(0, bisect.bisect_left(rows, t0, 0, n, key=key) - 1)
        i0 = bisect.bisect_left(rows, rows[i0][0], 0, i0 + 1, key=key)     # first of equal stamps (interp_pose keeps it)
        i1 = min(n, bisect.bisect_right(rows, t1, 0, n, key=key) + 1)
        if i1 - i0 < 2:
            i0 = max(0, min(i0, n - 2))
            i1 = min(n, i0 + 2)
        return PoseLog.from_rows(np.array(rows[i0:i1]))

    def since(self, i0: int) -> PoseLog:
        """Rows from index ``i0`` (a previous ``n_rows()``) to now. Cost O(rows since i0).

        :param i0: first row
        :type i0: int
        :returns: the rows; logger_lag_s None
        :rtype: PoseLog
        """
        part = self._rows[i0:]
        return PoseLog.from_rows(np.array(part) if part else np.zeros((0, LOG_COLS)))

    def n_rows(self) -> int:
        """:returns: packets logged so far
        :rtype: int
        """
        return len(self._rows)

    def latest(self) -> tuple | None:
        """:returns: newest row (see LOG_COLS) or None
        :rtype: tuple or None
        """
        with self._latest_lock:
            return self._latest

    def _run(self) -> None:
        buf = self.arm._states  # private _StateBuffer (driver.py:161-238)
        last = None
        nan6 = (np.nan,) * 6
        while not self._stop.is_set():
            try:
                with buf._cv:
                    buf._cv.wait_for(lambda: buf._seq != last or buf._error is not None or buf._closed
                                     or self._stop.is_set(), 0.5)
                    if buf._error is not None or buf._closed:
                        break
                    if buf._seq == last or buf._state is None:
                        continue
                    st, stamp, last = buf._state, buf._stamp, buf._seq
                    lag = time.perf_counter() - stamp                    # = buf.age() = arm.get_state_age() now
                cmd = self.setpoints.get()
                row = (stamp, float(st.timestamp), float(last), *map(float, st.actual_TCP_pose),
                       *(nan6 if cmd is None else map(float, cmd)), 0.0 if cmd is None else 1.0,
                       *map(float, st.actual_qd))
                self._lag.append(lag)
                self._rows.append(row)
                with self._latest_lock:
                    self._latest = row
            except BaseException as exc:  # never let the logger die silently
                self.error = exc
                logger.exception("pose logger stopped")
                break


def packet_report(log: PoseLog, period_s: float = 1.0 / C.RTDE_RATE_HZ) -> dict:
    """Packet-loss summary of a pose log.

    ``ctrl_gaps``: controller-time steps > 1.5 periods (RTDE ``receive()`` keeps only the
    newest packet, so a late reader drops packets silently; rtde/rtde.py:210-213).
    ``seq_gaps``: reader packets the logger thread did not see.

    :param log: pose log
    :type log: PoseLog
    :param period_s: nominal packet period
    :type period_s: float, s
    :returns: counts and timing statistics
    :rtype: dict
    """
    n = len(log.host_t)
    if n < 2:
        return {"n_packets": n}
    dct = np.diff(log.ctrl_t)
    dseq = np.diff(log.seq)
    dh = np.diff(log.host_t)
    missing_ctrl = int(np.sum(np.maximum(np.round(dct / period_s) - 1, 0)))
    return {"n_packets": n, "duration_s": float(log.ctrl_t[-1] - log.ctrl_t[0]),
            "ctrl_dropped": missing_ctrl, "ctrl_gap_events": int(np.sum(dct > 1.5 * period_s)),
            "logger_missed": int(np.sum(dseq - 1)), "host_dt_p50_ms": float(np.median(dh) * 1e3),
            "host_dt_p99_ms": float(np.percentile(dh, 99) * 1e3), "host_dt_max_ms": float(dh.max() * 1e3)}


def tracking_report(log: PoseLog, frames, lags_s: np.ndarray = np.arange(0.0, 0.301, 0.004)) -> dict:
    """Delay and error between commanded and measured phantom point over the packets that
    had a setpoint in effect.

    :param log: pose log
    :type log: PoseLog
    :param frames: calibration frames
    :type frames: geometry.Frames
    :param lags_s: candidate delays, s
    :type lags_s: ndarray
    :returns: best_lag_s, rms error at that lag and at zero lag (m), max |error| at zero lag (m),
        max measured phantom-point displacement from home (m) and rotation (rad)
    :rtype: dict
    """
    from .geometry import rot_angle
    ok = np.all(np.isfinite(log.commanded), axis=1)
    if ok.sum() < 10:
        return {"n": int(ok.sum())}
    pa, Ra = frames.array_from_tcp(log.actual[ok])
    pc, _ = frames.array_from_tcp(log.commanded[ok])
    t = log.ctrl_t[ok]
    rms = []
    for lag in lags_s:
        pcl = np.stack([np.interp(t - lag, t, pc[:, k]) for k in range(3)], axis=1)
        rms.append(np.sqrt(np.mean(np.sum((pa - pcl) ** 2, axis=1))))
    i = int(np.argmin(rms))
    err0 = np.linalg.norm(pa - pc, axis=1)
    return {"n": int(ok.sum()), "best_lag_s": float(lags_s[i]), "rms_err_at_lag_m": float(rms[i]),
            "rms_err_zero_lag_m": float(rms[0]), "max_err_zero_lag_m": float(err0.max()),
            "max_disp_m": float(np.linalg.norm(pa, axis=1).max()), "max_rot_rad": float(rot_angle(Ra).max())}


# ---- streaming ------------------------------------------------------------------------
@dataclass
class StreamResult:
    """Outcome of one stream.

    :ivar n_sent: setpoints written
    :ivar n_total: setpoints in the trajectory
    :ivar reason: "done", "stop_event", or the exception text
    :ivar settled: the settle check passed
    :ivar t_first: host perf_counter after the first setpoint, s
    :ivar t_last: host perf_counter after the last setpoint, s
    """
    n_sent: int
    n_total: int
    reason: str
    settled: bool
    t_first: float
    t_last: float


def settle(arm: RobotArm, plog: PoseLogger, qd_thresh: float = C.SETTLE_QD_RAD_S,
           n_quiet: int = C.SETTLE_PACKETS, timeout_s: float = C.SETTLE_TIMEOUT_S) -> bool:
    """Wait for ``n_quiet`` consecutive logged packets with every |qd| < ``qd_thresh``; warn
    on timeout (never raises; replaces RobotArm.settle, AC core/base.py:174-193).

    :param arm: arm (unused, kept for symmetry with armctl's settle)
    :type arm: RobotArm
    :param plog: running pose logger
    :type plog: PoseLogger
    :param qd_thresh: joint-speed threshold, rad/s
    :type qd_thresh: float
    :param n_quiet: consecutive quiet packets
    :type n_quiet: int
    :param timeout_s: give up after, s
    :type timeout_s: float
    :returns: settled
    :rtype: bool
    """
    t0 = time.perf_counter()
    seen = plog.n_rows()
    quiet = 0
    while time.perf_counter() - t0 < timeout_s:
        n = plog.n_rows()
        for row in plog._rows[seen:n]:
            quiet = quiet + 1 if max(abs(v) for v in row[16:22]) < qd_thresh else 0
        seen = n
        if quiet >= n_quiet:
            return True
        time.sleep(0.004)
    log = logger.debug if isinstance(arm, FakeURArm) else logger.warning   # the fake's settle says nothing about a robot
    log("arm did not settle (|qd| < %.3g rad/s for %d packets) within %.1f s", qd_thresh, n_quiet, timeout_s)
    return False


def stream_trajectory(arm: RobotArm, tcp_poses: np.ndarray, *, fence: RuntimeFence, plog: PoseLogger,
                      setpoints: SetpointBox, stop_event: threading.Event, limits: ServoLimits | None = None,
                      rate_hz: float = C.RTDE_RATE_HZ, on_first: Callable[[], None] | None = None) -> StreamResult:
    """Stream a validated TCP trajectory, one setpoint per RTDE packet.

    Mirrors RobotArm.stream_poses (AC core/base.py:147-172): ServoGuard on the first
    pose before servo mode and on every step, begin_servo(period_s = 1/rate), servo_pose
    per item (blocks for the next packet), settle, end_servo in ``finally``. Added: the
    fence checks the target and the newest measured packet before each write (a packet older
    than POSE_STALE_S, or a dead logger, is a violation); a fence or
    guard violation calls ``arm.stop()`` and re-raises; ``stop_event`` ends the stream
    (end_servo -> controlled stop) without raising.

    :param arm: connected, preflighted arm
    :type arm: RobotArm
    :param tcp_poses: setpoints, (n, 6), first within ServoLimits of the measured pose
    :type tcp_poses: ndarray
    :param fence: runtime fence
    :type fence: RuntimeFence
    :param plog: running pose logger (fence input, settle)
    :type plog: PoseLogger
    :param setpoints: written after each servo_pose
    :type setpoints: SetpointBox
    :param stop_event: set to stop early
    :type stop_event: threading.Event
    :param limits: ServoLimits (default_limits() if None)
    :type limits: ServoLimits or None
    :param rate_hz: setpoint rate = RTDE rate
    :type rate_hz: float, Hz
    :param on_first: called once after the first setpoint is written
    :type on_first: callable or None
    :returns: what happened
    :rtype: StreamResult
    """
    limits = limits or default_limits()
    guard = ServoGuard(arm, limits, rate_hz)
    poses = [Pose.from_vec(p) for p in np.asarray(tcp_poses, float)]
    guard.check(poses[0])
    fence.check_target(np.asarray(tcp_poses[0]))
    params = servo_params() if not isinstance(arm, FakeURArm) else None
    arm.begin_servo(params, period_s=1.0 / rate_hz)
    n_sent, reason, settled = 0, "done", False
    t_first = t_last = np.nan
    try:
        for i, target in enumerate(poses):
            if stop_event.is_set():
                reason = "stop_event"
                break
            if i:
                guard.check(target)
            tv = np.asarray(tcp_poses[i], float)
            fence.check_target(tv)
            row = plog.latest()
            if plog.error is not None:
                raise FenceViolation(f"pose logger stopped: {plog.error!r}")
            if row is None or (i and time.perf_counter() - row[0] > C.POSE_STALE_S):
                raise FenceViolation("measured pose is stale (no logged packet within "
                                     f"{C.POSE_STALE_S * 1e3:.0f} ms): the fence cannot see the arm")
            cmd = None if row[15] == 0 else np.asarray(row[9:15])
            fence.check_measured(np.asarray(row[3:9]), cmd)
            arm.servo_pose(target)
            setpoints.set(tv)
            n_sent += 1
            t_last = time.perf_counter()
            if i == 0:
                t_first = t_last
                if on_first is not None:
                    on_first()
        if reason == "done":
            settled = settle(arm, plog)
    except (FenceViolation, SafetyError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        with contextlib.suppress(Exception):
            arm.stop()
        raise
    finally:
        try:
            arm.end_servo()
        finally:
            setpoints.clear()
    return StreamResult(n_sent, len(poses), reason, settled, t_first, t_last)


class ArmWorker:
    """Runs stream_trajectory on a daemon thread; the result or exception lands in ``box``.

    Same hand-off as robot-arm-control examples/histotripsy_experiment.py:366-423 (worker
    + stop_event + box), so the main thread can own the Transducer and pump Qt.

    :param kwargs: stream_trajectory arguments (arm, tcp_poses, fence, plog, setpoints, ...)
    :type kwargs: dict
    """

    def __init__(self, **kwargs) -> None:
        self.stop_event = kwargs.setdefault("stop_event", threading.Event())
        self.started = threading.Event()
        self.t_first = np.nan                     # perf_counter at the first setpoint (path time 0), s
        kwargs["on_first"] = self._on_first
        self.kwargs = kwargs
        self.box: dict = {}
        self.thread = threading.Thread(target=self._run, name="vpets-arm-stream", daemon=True)

    def _on_first(self) -> None:
        self.t_first = time.perf_counter()
        self.started.set()

    def _run(self) -> None:
        try:
            self.box["result"] = stream_trajectory(**self.kwargs)
        except BaseException as exc:
            self.box["exc"] = exc
        finally:
            self.started.set()  # never leave a waiter hanging

    def start(self) -> "ArmWorker":
        """:returns: self
        :rtype: ArmWorker
        """
        self.thread.start()
        return self

    def alive(self) -> bool:
        """:returns: thread still streaming
        :rtype: bool
        """
        return self.thread.is_alive()

    def request_stop(self) -> None:
        """End the stream early (end_servo -> controlled stop), same call as MoveSequenceWorker's."""
        self.stop_event.set()

    def wait(self, timeout: float) -> None:
        """:param timeout: join timeout, s (never raises)
        :type timeout: float
        """
        self.thread.join(timeout)

    def join(self, timeout: float | None = None) -> StreamResult:
        """Join and return the result, re-raising the worker's exception.

        :param timeout: seconds, None = forever
        :type timeout: float or None
        :returns: result
        :rtype: StreamResult
        """
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise TimeoutError("arm worker still running")
        if "exc" in self.box:
            raise self.box["exc"]
        return self.box["result"]


# ---- blocking moves -------------------------------------------------------------------
@dataclass
class MoveStep:
    """One blocking linear move, then a hold timed from the moment the move returns.

    :ivar target_p_m: phantom-point target in A, (3,) m
    :ivar target_R: phantom rotation target relative to home, (3, 3)
    :ivar hold_s: hold after the move returns, s
    :ivar level: staircase level this move goes to (m or rad; 0 for a return home)
    :ivar label: "step" (out to a level) or "home"
    """
    target_p_m: np.ndarray
    target_R: np.ndarray
    hold_s: float
    level: float = 0.0
    label: str = "step"


@dataclass
class MovePlan:
    """The arm side of a blocking-move phase: an initial hold where the arm is, then the steps.
    ``steps == []`` is an arm-still phase: no motion command at all, logger and fence only.

    :ivar steps: moves in order, list of MoveStep
    :ivar speed_m_s: movel velocity of every step, m/s
    :ivar accel_m_s2: movel acceleration of every step, m/s^2
    :ivar initial_hold_s: hold before the first move, s
    :ivar duration_bound_s: upper bound of the whole sequence (plan_duration_bound; the array
        program length of the phase), s
    :ivar bound_note: how the bound was formed (stored in the file)
    """
    steps: list
    speed_m_s: float
    accel_m_s2: float
    initial_hold_s: float
    duration_bound_s: float
    bound_note: str = ""

    def meta(self) -> dict:
        """:returns: JSON-able description
        :rtype: dict
        """
        return {"n_steps": len(self.steps), "speed_m_s": self.speed_m_s, "accel_m_s2": self.accel_m_s2,
                "initial_hold_s": self.initial_hold_s, "duration_bound_s": self.duration_bound_s,
                "bound_note": self.bound_note, "settle": True}


def move_time_bound(dist_m: float, angle_rad: float, v: float, a: float) -> float:
    """Upper bound of one blocking move from issue to return.

    armctl's own timeout at slider 100 % (preflight enforces the slider), past which
    move_pose stops the arm and raises (AC driver.py:154-158, 991-1004); + armctl's settle
    timeout, after which it warns and returns (AC driver.py:1006-1027); + C.MOVE_OVERHEAD_S for
    the per-move validation and packet waits. The timeout is floored at 3 s, so a sub-mm step
    is bounded at ~5.5 s although it takes well under 1 s nominally.

    :param dist_m: TCP translation (= phantom translation for a pure translation), m
    :type dist_m: float
    :param angle_rad: TCP rotation, rad
    :type angle_rad: float
    :param v: movel velocity, m/s
    :type v: float
    :param a: movel acceleration, m/s^2
    :type a: float
    :returns: bound, s
    :rtype: float
    """
    est = max(trapezoid_time(dist_m, v, a), trapezoid_time(angle_rad, v, a))
    return move_timeout(est, 1.0) + AC_SETTLE_TIMEOUT_S + C.MOVE_OVERHEAD_S


def plan_duration_bound(steps: list, v: float, a: float, initial_hold_s: float,
                        start_p: np.ndarray = np.zeros(3), start_R: np.ndarray = np.eye(3)) -> float:
    """Upper bound of a move sequence: initial hold + sum over steps of move_time_bound + hold.
    Distances are phantom distances, equal to TCP distances for translations at fixed R.

    :param steps: moves, list of MoveStep
    :type steps: list
    :param v: movel velocity, m/s
    :type v: float
    :param a: movel acceleration, m/s^2
    :type a: float
    :param initial_hold_s: hold before the first move, s
    :type initial_hold_s: float
    :param start_p: phantom position before the first move, (3,) m
    :type start_p: ndarray
    :param start_R: phantom rotation before the first move, (3, 3)
    :type start_R: ndarray
    :returns: bound, s
    :rtype: float
    """
    total, p, R = float(initial_hold_s), np.asarray(start_p, float), np.asarray(start_R, float)
    for st in steps:
        d = float(np.linalg.norm(np.asarray(st.target_p_m) - p))
        ang = float(rot_angle(R.T @ np.asarray(st.target_R)))
        total += move_time_bound(d, ang, v, a) + st.hold_s
        p, R = np.asarray(st.target_p_m, float), np.asarray(st.target_R, float)
    return total


def validate_plan(plan: MovePlan, frames: Frames, env, limits: ServoLimits | None) -> None:
    """Check every move of a plan from home along its nominal targets (geometry.validate_move),
    before any device is touched; the sequence must end at home.

    :param plan: plan
    :type plan: MovePlan
    :param frames: calibration frames
    :type frames: Frames
    :param env: envelope
    :type env: geometry.Envelope
    :param limits: ServoLimits
    :type limits: armctl.ServoLimits or None
    :raises geometry.EnvelopeError: a move fails, or the last target is not home
    """
    from .geometry import EnvelopeError
    prev = frames.tcp_from_array(np.zeros(3), np.eye(3))
    for k, st in enumerate(plan.steps):
        tgt = frames.tcp_from_array(np.asarray(st.target_p_m, float), np.asarray(st.target_R, float))
        try:
            validate_move(frames, env, limits, prev, tgt, plan.speed_m_s, plan.accel_m_s2)
        except EnvelopeError as exc:
            raise EnvelopeError(f"move {k} ({st.label}, level {st.level:.6g}): {exc}") from exc
        prev = tgt
    if plan.steps:
        last = plan.steps[-1]
        if np.linalg.norm(last.target_p_m) > 1e-9 or rot_angle(np.asarray(last.target_R)) > 1e-9:
            raise EnvelopeError("a move plan must end at home")


class MoveSequenceWorker:
    """Runs a MovePlan's blocking moves off the main thread, with a monitor thread as the
    runtime fence.

    Mover thread: initial hold, then per step: fresh measured pose (else FenceViolation),
    geometry.validate_move from that pose (EnvelopeError before anything is sent),
    fence.check_target, ``arm.move_pose(..., settle=True)``, hold of ``step.hold_s`` from the
    return. Monitor thread, every C.MOVE_MONITOR_PERIOD_S until finish(): the stale-pose and
    dead-logger checks of stream_trajectory, fence.check_measured, and a tracking check (the
    measured phantom point within env.max_tracking_error_m of the commanded segment: measured
    start -> target while a move is in flight, the target while holding). A violation, or an
    exception in either thread, lands in ``box["exc"]`` (first one wins; the session's poll()
    raises it), sets ``stop_event`` and halts the arm (_halt). No setpoints are written, so
    the logger's commanded column stays NaN.

    :param arm: connected, preflighted arm
    :type arm: RobotArm
    :param plan: moves
    :type plan: MovePlan
    :param frames: calibration frames
    :type frames: Frames
    :param env: envelope
    :type env: geometry.Envelope
    :param fence: runtime fence
    :type fence: RuntimeFence
    :param plog: running pose logger
    :type plog: PoseLogger
    :param limits: ServoLimits (TCP speed and step caps of validate_move)
    :type limits: armctl.ServoLimits or None
    """

    def __init__(self, arm: RobotArm, plan: MovePlan, *, frames: Frames, env, fence: RuntimeFence,
                 plog: PoseLogger, limits: ServoLimits | None = None) -> None:
        self.arm, self.plan, self.frames, self.env, self.fence, self.plog = arm, plan, frames, env, fence, plog
        self.limits = limits or default_limits()
        self.stop_event = threading.Event()
        self.started = threading.Event()
        self.box: dict = {}
        self.phase_name = ""
        self.written = False
        self._monitor_stop = threading.Event()
        self._in_move = False
        self._stop_requested = False
        n = len(plan.steps)
        if n:
            self.targets_tcp = frames.tcp_from_array(np.stack([np.asarray(s.target_p_m, float) for s in plan.steps]),
                                                     np.stack([np.asarray(s.target_R, float) for s in plan.steps]))
        else:
            self.targets_tcp = np.zeros((0, 6))
        nan = np.full(n, np.nan)
        self.rec = {"t_issue": nan.copy(), "t_return": nan.copy(), "hold_t0": nan.copy(), "hold_t1": nan.copy(),
                    "start_tcp": np.full((n, 6), np.nan)}
        self.initial_hold = [np.nan, np.nan]
        self.t_start = self.t_done = np.nan
        self.outcome = "not started"
        self._seg = (np.zeros(3), np.zeros(3))
        self._mover = threading.Thread(target=self._run_moves, name="vpets-arm-moves", daemon=True)
        self._monitor = threading.Thread(target=self._run_monitor, name="vpets-arm-monitor", daemon=True)

    # -- threads --
    def _fresh_row(self) -> tuple:
        row = self.plog.latest()
        if self.plog.error is not None:
            raise FenceViolation(f"pose logger stopped: {self.plog.error!r}")
        if row is None or time.perf_counter() - row[0] > C.POSE_STALE_S:
            raise FenceViolation("measured pose is stale (no logged packet within "
                                 f"{C.POSE_STALE_S * 1e3:.0f} ms): the fence cannot see the arm")
        return row

    def _halt(self) -> None:
        """arm.stop(), repeated every 50 ms while a move is in flight (a stop written before the
        robot picked up the command can be lost, AC driver.py:968-975)."""
        for _ in range(C.MOVE_STOP_REPEATS):
            with contextlib.suppress(Exception):
                self.arm.stop()
            if not self._in_move:
                return
            time.sleep(0.05)

    def _fail(self, exc: BaseException) -> None:
        self.box.setdefault("exc", exc)
        self.stop_event.set()
        self._halt()

    def _run_moves(self) -> None:
        params = MotionParams(velocity=self.plan.speed_m_s, acceleration=self.plan.accel_m_s2, blend_radius=0.0)
        r = self.rec
        try:
            self.t_start = self.initial_hold[0] = time.perf_counter()
            self.stop_event.wait(self.plan.initial_hold_s)
            self.initial_hold[1] = time.perf_counter()
            for i, st in enumerate(self.plan.steps):
                self._in_move = True                          # before the stop check: _halt then retries
                if self.stop_event.is_set():
                    break
                cur = np.asarray(self._fresh_row()[3:9], float)
                tgt = self.targets_tcp[i]
                validate_move(self.frames, self.env, self.limits, cur, tgt, self.plan.speed_m_s, self.plan.accel_m_s2)
                self.fence.check_target(tgt)
                self._seg = (self.frames.array_from_tcp(cur)[0], np.asarray(st.target_p_m, float))
                r["start_tcp"][i] = cur
                if self.stop_event.is_set():
                    break
                r["t_issue"][i] = time.perf_counter()
                self.arm.move_pose(Pose.from_vec(tgt), params, settle=True)
                t = time.perf_counter()
                self._in_move = False
                self._seg = (np.asarray(st.target_p_m, float),) * 2
                r["t_return"][i] = r["hold_t0"][i] = t
                self.stop_event.wait(st.hold_s)
                r["hold_t1"][i] = time.perf_counter()
                if self.stop_event.is_set():
                    break
            self._in_move = False
            done = bool(np.all(np.isfinite(r["hold_t1"])))
            self.outcome = "done" if done else "stopped"
        except BaseException as exc:
            self._in_move = False
            if self._stop_requested and isinstance(exc, MotionError):
                self.outcome = "stopped"                      # our own stop interrupted the move
            else:
                self._fail(exc)
                self.outcome = f"{type(self.box['exc']).__name__}: {self.box['exc']}"
        finally:
            self._in_move = False
            self.t_done = time.perf_counter()

    def _run_monitor(self) -> None:
        lim = self.env.max_tracking_error_m
        try:
            while not self._monitor_stop.is_set():
                row = self._fresh_row()
                tcp = np.asarray(row[3:9], float)
                self.fence.check_measured(tcp, None)
                p = self.frames.array_from_tcp(tcp)[0]
                a, b = self._seg
                err = point_segment_distance(p, a, b)
                if err > lim:
                    raise FenceViolation(f"tracking error {err * 1e3:.2f} mm from the commanded move > {lim * 1e3:.2f} mm")
                self.started.set()
                self._monitor_stop.wait(C.MOVE_MONITOR_PERIOD_S)
        except BaseException as exc:
            self._fail(exc)
            if self.outcome in ("not started", "done"):
                self.outcome = f"{type(self.box['exc']).__name__}: {self.box['exc']}"
        finally:
            self.started.set()                                # never leave a waiter hanging

    # -- control --
    def start(self) -> "MoveSequenceWorker":
        """Start the monitor, then the mover (the commanded segment starts at the measured pose).

        :returns: self
        :rtype: MoveSequenceWorker
        """
        row = self.plog.latest()
        if row is not None:
            p = self.frames.array_from_tcp(np.asarray(row[3:9], float))[0]
            self._seg = (p, p)
        self._monitor.start()
        self._mover.start()
        return self

    def request_stop(self) -> None:
        """Abort: end holds, halt any move in flight (its move_pose raises MotionError, recorded as
        "stopped"). Safe from any thread."""
        self._stop_requested = True
        self.stop_event.set()
        self._halt()

    def sequence_done(self) -> bool:
        """:returns: the mover thread has ended (sequence complete, stopped or failed)
        :rtype: bool
        """
        return self._mover.ident is not None and not self._mover.is_alive()

    def alive(self) -> bool:
        """:returns: either thread still running
        :rtype: bool
        """
        return self._mover.is_alive() or self._monitor.is_alive()

    def wait(self, timeout: float) -> None:
        """Stop the monitor and join both threads (cleanup paths; never raises).

        :param timeout: per thread, s
        :type timeout: float
        """
        self._monitor_stop.set()
        for th in (self._mover, self._monitor):
            if th.ident is not None:
                th.join(timeout)

    def remaining_bound_s(self) -> float:
        """:returns: plan.duration_bound_s minus the time since the mover started, >= 0, s
        :rtype: float
        """
        if not np.isfinite(self.t_start):
            return self.plan.duration_bound_s
        return max(0.0, self.plan.duration_bound_s - (time.perf_counter() - self.t_start))

    def finish(self, timeout: float = 1.0) -> dict:
        """Stop the monitor, join, re-raise a worker exception; returns result().

        :param timeout: per thread, s
        :type timeout: float
        :returns: result()
        :rtype: dict
        :raises TimeoutError: a thread is still running
        """
        self.wait(timeout)
        if self.alive():
            raise TimeoutError("arm move worker still running")
        if "exc" in self.box:
            raise self.box["exc"]
        return self.result()

    def result(self) -> dict:
        """:returns: outcome summary (stored as the phase's stream_result)
        :rtype: dict
        """
        return {"move_mode": "move_pose", "n_planned": len(self.plan.steps),
                "n_returned": int(np.sum(np.isfinite(self.rec["t_return"]))), "reason": self.outcome,
                "t_start": self.t_start, "t_done": self.t_done, "duration_bound_s": self.plan.duration_bound_s}

    def record(self) -> dict:
        """:returns: per-move arrays (runfile.RunWriter.write_moves input) and attributes
        :rtype: dict
        """
        steps = self.plan.steps
        n = len(steps)
        tR = np.stack([np.asarray(s.target_R, float) for s in steps]) if n else np.zeros((0, 3, 3))
        return {"target_tcp": self.targets_tcp,
                "target_p_m": np.stack([np.asarray(s.target_p_m, float) for s in steps]) if n else np.zeros((0, 3)),
                "target_rotvec": R_to_rotvec(tR) if n else np.zeros((0, 3)),
                "level": np.array([s.level for s in steps], float), "hold_s": np.array([s.hold_s for s in steps], float),
                "label": np.array([s.label for s in steps], dtype=object),
                **{k: v.copy() for k, v in self.rec.items()},
                "attrs": {**self.plan.meta(), **self.result(), "initial_hold_t0": self.initial_hold[0],
                          "initial_hold_t1": self.initial_hold[1]}}


# ---- fake arm -------------------------------------------------------------------------
class FakeURArm(RobotArm):
    """A UR stand-in for dry runs: 125 Hz packets from a thread into armctl's own
    _StateBuffer, controller timestamps on a skewed clock, the actual pose = setpoint
    delayed by ``lag_s`` plus noise, optional dropped packets and an injectable offset.

    servo_pose blocks for the next packet, like URArm.servo_pose (driver.py:835-849).

    :param home_tcp: initial TCP pose, (6,)
    :type home_tcp: sequence
    :param lag_s: tracking delay (pure delay, whole packets)
    :type lag_s: float, s
    :param noise_m: position noise std on the actual pose
    :type noise_m: float, m
    :param skew_ppm: host-vs-controller clock skew
    :type skew_ppm: float
    :param ctrl_t0: controller timestamp of the first packet
    :type ctrl_t0: float, s
    :param drop_prob: probability a packet is not published
    :type drop_prob: float
    :param seed: RNG seed
    :type seed: int
    :param freeze_after_moves: stop publishing packets once this many move_pose calls were
        issued (stale-pose tests); None never
    :type freeze_after_moves: int or None
    """

    paces_servo_on_feedback = True
    feedback_period_s = 1.0 / C.RTDE_RATE_HZ

    def __init__(self, home_tcp=FAKE_HOME_TCP, lag_s: float = C.TRACKING_LAG_S, noise_m: float = 1e-6,
                 skew_ppm: float = 30.0, ctrl_t0: float = 5000.0, drop_prob: float = 0.0, seed: int = 0,
                 freeze_after_moves: int | None = None) -> None:
        self.period = 1.0 / C.RTDE_RATE_HZ
        self.lag_ticks = int(round(lag_s / self.period))
        self.noise_m = noise_m
        self.skew = skew_ppm * 1e-6
        self.ctrl_t0 = ctrl_t0
        self.drop_prob = drop_prob
        self.rng = np.random.default_rng(seed)
        self._states = _StateBuffer()
        self._lock = threading.Lock()
        self._setp = np.asarray(home_tcp, float)
        self._hist: list[np.ndarray] = [self._setp.copy()] * (self.lag_ticks + 1)
        self._actual = self._setp.copy()
        self.inject_offset_m = np.zeros(3)   # added to the actual position (base frame), for fence tests
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._servo_active = False
        self.commands: list[np.ndarray] = []
        self.moves: list[tuple] = []          # (target (6,), velocity, acceleration) per move_pose call
        self.n_stop = 0
        self.frozen = False
        self.freeze_after_moves = freeze_after_moves
        self._move_stop = threading.Event()

    # -- lifecycle --
    def connect(self) -> None:
        self._stop.clear()
        self._states = _StateBuffer()
        self._thread = threading.Thread(target=self._publish_loop, name="FakeUR-publisher", daemon=True)
        self._thread.start()
        self._states.wait_fresh(1.0)
        self._connected = True

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def enable(self) -> None:
        pass

    def disable(self) -> None:
        pass

    def _publish_loop(self) -> None:
        k = 0
        t0 = time.perf_counter()
        prev = self._actual.copy()  # noise-free previous pose: qd proxy without noise, so the fake settles
        while not self._stop.is_set():
            target = t0 + k * self.period * (1.0 + self.skew)
            dt = target - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            with self._lock:
                self._hist.append(self._setp.copy())
                if len(self._hist) > self.lag_ticks + 1:
                    self._hist.pop(0)
                clean = self._hist[0].copy()
            act = clean.copy()
            act[:3] += self.inject_offset_m + self.rng.normal(0.0, self.noise_m, 3)
            # proxy joint speeds: TCP speed x 5 /m and the relative rotation rate (rotvec components can flip near pi)
            v = 5.0 * np.linalg.norm(clean[:3] - prev[:3]) / self.period
            w = float(rot_angle(rotvec_to_R(prev[3:]).T @ rotvec_to_R(clean[3:]))) / self.period
            prev = clean
            self._actual = act
            st = SimpleNamespace(timestamp=self.ctrl_t0 + k * self.period, actual_TCP_pose=list(act),
                                 actual_qd=[v, v, v, w, w, w], actual_q=[0.0] * 6, safety_mode=1,
                                 runtime_state=2, robot_mode=7, target_speed_fraction=1.0,
                                 output_int_register_0=0, output_int_register_1=0, output_int_register_2=0,
                                 output_int_register_3=0)
            if not self.frozen and (self.drop_prob <= 0 or self.rng.random() >= self.drop_prob):
                self._states.publish(st)
            k += 1
        self._states.close()

    # -- state --
    def get_pose(self) -> Pose:
        st = self._states.latest()
        return Pose.from_vec(st.actual_TCP_pose)

    def get_joint_state(self) -> JointState:
        st = self._states.latest()
        return JointState(positions=tuple(st.actual_q), velocities=tuple(st.actual_qd))

    def get_state_age(self) -> float | None:
        return self._states.age()

    def speed_fraction(self) -> float:
        return 1.0

    def safety_mode(self) -> str:
        return "NORMAL"

    def program_state(self) -> tuple[str, str]:
        return ("PLAYING", "armctl.urp")

    # -- motion --
    def move_joints(self, target: JointState, params) -> None:
        raise NotImplementedError("servo streaming only (decisions)")

    def move_pose(self, target: Pose, params: MotionParams, settle: bool = True) -> None:
        """Blocking linear move like URArm.move_pose (AC driver.py:562-573): trapezoidal
        profile (geometry.trapezoid_profile) on the longer of distance and angle, one setpoint
        per packet, then, with ``settle``, until the delayed actual pose has arrived. stop()
        from another thread makes it raise MotionError "interrupted", as on the robot. Refused
        in servo mode (armctl does not guard that, AC driver.py:562).
        """
        if self._servo_active:
            raise MotionError("move_pose while in servo mode; call end_servo() first")
        t1 = np.asarray(tuple(target), float)
        self.moves.append((t1.copy(), float(params.velocity), float(params.acceleration)))
        if self.freeze_after_moves is not None and len(self.moves) >= self.freeze_after_moves:
            self.frozen = True
        self._move_stop.clear()
        with self._lock:
            t0 = self._setp.copy()
        R0 = rotvec_to_R(t0[3:])
        rv = R_to_rotvec(R0.T @ rotvec_to_R(t1[3:]))
        d, ang = float(np.linalg.norm(t1[:3] - t0[:3])), float(np.linalg.norm(rv))
        x = trapezoid_profile(max(d, ang), params.velocity, params.acceleration, self.period)
        for s in (x / x[-1] if x[-1] > 0 else np.ones(1))[1:]:
            if self._move_stop.is_set():
                raise MotionError("command was interrupted (stop() or a newer command)")
            self._states.wait_fresh(1.0)
            pose = np.concatenate([t0[:3] + s * (t1[:3] - t0[:3]), R_to_rotvec(R0 @ rotvec_to_R(s * rv))])
            with self._lock:
                self._setp = pose
        with self._lock:
            self._setp = t1.copy()
        for _ in range(self.lag_ticks + 2 if settle else 0):
            if self._move_stop.is_set():
                raise MotionError("command was interrupted (stop() or a newer command)")
            self._states.wait_fresh(1.0)

    def begin_servo(self, servo_params=None, *, period_s: float | None = None) -> None:
        if self._servo_active:
            raise MotionError("already in servo mode; call end_servo() first")
        self._servo_active = True

    def end_servo(self) -> None:
        self._servo_active = False

    def servo_joints(self, target: JointState) -> None:
        raise NotImplementedError

    def servo_pose(self, target: Pose) -> None:
        self._require_servo("servo_pose")
        self._states.wait_fresh(1.0)
        with self._lock:
            self._setp = np.asarray(tuple(target), float)
        self.commands.append(self._setp.copy())

    def stop(self) -> None:
        self.n_stop += 1
        self._servo_active = False
        self._move_stop.set()
        with self._lock:
            self._setp = self._actual.copy()  # stop where the arm is (stopj stand-in)

    def level_treatment_head(self, params) -> None:
        raise NotImplementedError

    def set_digital_output(self, index: int, value: bool) -> None:
        raise NotImplementedError  # also unimplemented on URArm (driver.py:881-885)

    def get_digital_input(self, index: int) -> bool:
        raise NotImplementedError

    # -- dry-run helpers --
    def teleport(self, tcp: np.ndarray) -> None:
        """Set setpoint and delay history to ``tcp`` at once (simulated pendant jog).

        :param tcp: TCP pose, (6,)
        :type tcp: ndarray
        """
        with self._lock:
            self._setp = np.asarray(tcp, float)
            self._hist = [self._setp.copy()] * (self.lag_ticks + 1)
        self._states.wait_fresh(1.0)
        self._states.wait_fresh(1.0)
