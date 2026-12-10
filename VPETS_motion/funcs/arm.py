"""The UR5 side: calibration, envelope and fence, the breathing path, streaming, stopping, one-way
moves, and the arm-only runs (motion imaging, lesion sweep).

Frames (right-handed, metres, radians). B: robot base; armctl reports and takes installed-TCP poses
in B as (x, y, z, rx, ry, rz). P: the phantom point (a fiducial in the phantom) placed at the array
focus. A: the array frame of liverArrayConfig.csv, origin = the phantom point at home, +z along the
acoustic axis away from the array. A phantom state is (p, R): position in A and rotation relative
to home. The calibration file is the only place the mount geometry lives (``R_BA``, home TCP pose,
TCP -> phantom point offset, the envelope, the robot host).

Guards, in the order they act. (1) ``load_calibration`` refuses a calibration not made today, for
another robot, or whose axes were not confirmed by the guided move; the operator types ``confirm``
after its summary. (2) ``validate_trajectory`` checks a whole path against the envelope (per-axis
excursion, radius, clearance to the array face, speed, acceleration, TCP step vs armctl's servo
limits, first pose vs the measured one) before anything is sent. (3) ``RuntimeFence`` checks every
target and the newest measured packet before every setpoint; a stale pose (no packet within
POSE_STALE_S) is a violation. Streamed paths of a treatment start and end at home.

Stopping, and why it is done here and not by letting the process end. The pendant program
(armctl.urp) arms a firmware RTDE watchdog: about 1 s without a heartbeat packet from Python and the
controller raises PROTECTIVE STOP C207A0, which an operator must unlock on the pendant (robot-arm-
control polyscope/armctl_lib.script header, docs/hardware_tests.md 2026-11-04). The heartbeat is a
thread of this process, so any exit that does not first stop the program trips it, mid-move or not.
On 2026-12-06 every refused or failed run left the arm protective-stopped for that reason: the
process ended (often from inside a Qt slot, where no ``finally`` runs) with the stream thread still
writing setpoints. The rules here:

- ``ArmLink.halt()`` ends a stream at once: the stream thread sees its stop event within one packet
  (8 ms), leaves servo mode (``end_servo`` writes IDLE; the robot script kills the servo thread and
  decelerates with stopj at 3 rad/s^2), and is joined; if it does not end in HALT_JOIN_S,
  ``arm.stop()`` forces IDLE. Then the arm is left to settle where it is.
- ``ArmLink.request_stop_at_home()`` is the gentle form used when a run ends normally or the boards
  stop: the stream is ended inside the next dwell at home, so the arm stops at rest, at home.
- ``ArmLink.close()`` = halt, then armctl's ``disconnect``, which stops the pendant program through
  the Dashboard BEFORE the heartbeat ends, so the watchdog never trips. It is idempotent and is
  called by ``Session.close``, which runs on every exit path: the end of the script, an exception,
  and ``atexit`` (sukesChip's ``sys.exit`` in a Qt slot and its Ctrl-C ``os._exit`` both run the
  atexit hooks first; the latter under a 5 s watchdog, which halt + disconnect fit inside).
- The arm is never moved home automatically after an abort: ``return_home`` is an operator step
  (typed ``go``) and works from anywhere inside the envelope.

Not covered: ``kill -9`` or a power cut (the watchdog trips, by design), and heartbeat starvation:
the heartbeat is a Python thread, so a main-thread computation that holds the GIL for more than
about 1 s trips it too (seen once at 0.3 s starvation, docs/hardware_tests.md). The reference
choice (funcs/vpets.py) is numpy matrix work that releases the GIL.

Copied from VPETS_motion_comp common/geometry.py, common/arm_io.py, common/calibration.py,
breathing.py and vpets_in_vitro_2026/session_calibration.py, without the fake arm, the blocking-move
sequences, rotations other than the home correction, and the CLI. ``PoseLogger`` reads armctl's
private ``arm._states`` (armctl has no public per-packet read with its host stamp).
"""

import contextlib
import dataclasses
import datetime
import json
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

# ---- robot and streaming (armctl = ~/robot-arm-control/src/armctl) ------------------------------------
RTDE_RATE_HZ        = 125.0                       # Hz, CB3 RTDE rate = setpoint rate
SERVO_LOOKAHEAD_S   = 0.1                         # s, URServoParams default (armctl driver.py:116-127)
SERVO_GAIN          = 300                         # URServoParams default
SERVO_MAX_SPEED_M_S = 0.05                        # m/s, ServoGuard TCP speed cap
SERVO_MAX_ANG_RAD_S = np.deg2rad(10.0)            # rad/s
SERVO_FIRST_STEP_M  = 0.001                       # m, first setpoint vs the measured pose
SERVO_FIRST_STEP_RAD = np.deg2rad(0.5)            # rad
STEP_MARGIN         = 1.5                         # validated per-step motion <= ServoGuard step limit / this
MIN_SPEED_FRACTION  = 0.999                       # pendant speed slider must be 100 %
POSE_STALE_S        = 0.5                         # s, newest packet older than this at a setpoint: stop
SETTLE_QD_RAD_S     = 5e-3                        # rad/s; armctl's 1e-3 sits below actual_qd noise
SETTLE_PACKETS      = 8                           # consecutive quiet packets
SETTLE_TIMEOUT_S    = 3.0                         # s, then warn (never raise)
HALT_JOIN_S         = 2.0                         # s, wait for the stream thread to leave servo mode
DWELL_STOP_MARGIN_S = 0.3                         # s, stop only this far inside a dwell (tracking lag ~0.12 s)
HOME_EXACT_M        = 2e-4                        # m, closer than this to home: no return move
HOME_EXACT_RAD      = np.deg2rad(0.05)            # rad
HOME_ROT_MAX_RAD    = np.deg2rad(0.5)             # rad, return_home corrects translation only
HOME_SPEED_M_S      = 0.005                       # m/s, return home and approaches
HOME_ACCEL_M_S2     = 0.02                        # m/s^2

# ---- hard caps no calibration envelope may exceed -----------------------------------------------------
HARD_MAX_EXCURSION_M     = 0.05                   # m, any axis
HARD_MAX_ROT_RAD         = np.deg2rad(15.0)       # rad
HARD_MAX_SPEED_M_S       = 0.05                   # m/s
HARD_MAX_ANG_RAD_S       = np.deg2rad(15.0)       # rad/s
HARD_MAX_ACCEL_M_S2      = 0.5                    # m/s^2
HARD_MAX_ANG_ACCEL_RAD_S2 = np.deg2rad(90.0)      # rad/s^2
HARD_MAX_TCP_EXCURSION_M = 0.10                   # m
HARD_MAX_FENCE_MARGIN_M  = 0.005                  # m
HARD_MAX_FENCE_MARGIN_RAD = np.deg2rad(2.0)       # rad
HARD_MAX_TRACKING_ERR_M  = 0.010                  # m
HARD_MAX_CLEARANCE_M     = 0.20                   # m, phantom-to-array gap at home along -z
CLEARANCE_MARGIN_M       = 0.005                  # m, gap always kept

# ---- calibration file --------------------------------------------------------------------------------
CAL_SCHEMA          = "vpets_in_vitro_2026/calibration/1"   # same files as VPETS_motion_comp
CAL_OPTIONAL_KEYS   = ("phantom_sound_speed_m_s", "speckle_t_sys_s", "tx_dead_elements", "mount", "axes_confirmed",
                       "phantom_corners_m", "phantom_face_toward_array", "axes_source", "axes_base")
BASE_DIRS           = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0),
                       "+z": (0, 0, 1), "-z": (0, 0, -1)}
STATED_JOG_M        = 0.020                       # m, virtual jog along a stated base axis (taught-pose form)
AXIS_CHECK_M        = 0.003                       # m, guided axis check move
AXIS_CHECK_SPEED_M_S = 0.002                      # m/s
AXIS_CHECK_ACCEL_M_S2 = 0.02                      # m/s^2
AXIS_CHECK_HOLD_S   = 1.5                         # s, at the far point
CAL_AVERAGE_S       = 0.5                         # s of packets averaged into a recorded pose
SHIFT_MAX_M         = 0.080                       # m, largest one-way shift to a new site
SHIFT_ACCEL_M_S2    = 0.02                        # m/s^2, movel of a shift


class EnvelopeError(ValueError):
    """A path or pose is outside the envelope; nothing was sent."""


class FenceViolation(RuntimeError):
    """A measured or commanded pose left the envelope during motion."""


class CalibrationError(ValueError):
    """calibration.json is missing, malformed, stale, for another robot, or unconfirmed."""


# ---- rotations and poses -----------------------------------------------------------------------------
def rotvec_to_R(rv: np.ndarray) -> np.ndarray:
    """:param rv: rotation vectors, (..., 3) rad
    :type rv: ndarray
    :returns: rotation matrices, (..., 3, 3)
    :rtype: ndarray
    """
    rv = np.asarray(rv, float)
    return Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(rv.shape[:-1] + (3, 3))


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    """:param R: rotation matrices, (..., 3, 3)
    :type R: ndarray
    :returns: rotation vectors, (..., 3) rad, angle in [0, pi]
    :rtype: ndarray
    """
    R = np.asarray(R, float)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def rot_angle(R: np.ndarray) -> np.ndarray:
    """:param R: rotation matrices, (..., 3, 3)
    :type R: ndarray
    :returns: rotation angles, (...) rad (atan2 form, exact at small angles)
    :rtype: ndarray
    """
    R = np.asarray(R, float)
    s = 0.5 * np.linalg.norm(np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                                       R[..., 1, 0] - R[..., 0, 1]], axis=-1), axis=-1)
    return np.arctan2(s, 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0))


def pose_to_T(pose: np.ndarray) -> np.ndarray:
    """:param pose: UR poses (x, y, z, rx, ry, rz), (..., 6) m, rad
    :type pose: ndarray
    :returns: homogeneous transforms, (..., 4, 4)
    :rtype: ndarray
    """
    pose = np.asarray(pose, float)
    T = np.zeros(pose.shape[:-1] + (4, 4))
    T[..., :3, :3] = rotvec_to_R(pose[..., 3:])
    T[..., :3, 3] = pose[..., :3]
    T[..., 3, 3] = 1.0
    return T


def T_to_pose(T: np.ndarray) -> np.ndarray:
    """:param T: homogeneous transforms, (..., 4, 4)
    :type T: ndarray
    :returns: UR poses, (..., 6)
    :rtype: ndarray
    """
    T = np.asarray(T, float)
    return np.concatenate([T[..., :3, 3], R_to_rotvec(T[..., :3, :3])], axis=-1)


def T_inv(T: np.ndarray) -> np.ndarray:
    """:param T: rigid transforms, (..., 4, 4)
    :type T: ndarray
    :returns: inverses, (..., 4, 4)
    :rtype: ndarray
    """
    T = np.asarray(T, float)
    Ri = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Ri
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Ri, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


# ---- envelope and frames -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Envelope:
    """Motion envelope about home in the array frame, stated by the operator (calibration.json).
    Speeds and accelerations are of the phantom point; the TCP is checked against armctl's limits."""
    max_excursion_m: tuple                        # (3,) m, |p . e_k| per array axis
    max_radius_m: float                           # m, |p|
    max_rotation_rad: float                       # rad
    max_speed_m_s: float                          # m/s
    max_ang_speed_rad_s: float                    # rad/s
    max_accel_m_s2: float                         # m/s^2
    max_ang_accel_rad_s2: float                   # rad/s^2
    max_tcp_excursion_m: float                    # m, installed TCP from the home TCP
    fence_margin_m: float                         # m, runtime slack on measured poses
    fence_margin_rad: float                       # rad
    max_tracking_error_m: float                   # m, |measured - commanded| phantom point at runtime
    clearance_m: float | None = None              # m, phantom-to-array gap at home along -z
    phantom_corners_m: tuple | None = None        # 8 corners (A at home, re the phantom point); None = point only

    def toward_array_limit_m(self) -> float:
        """:returns: largest allowed approach toward the array (-z), m
        :rtype: float
        """
        lim = np.inf if self.clearance_m is None else self.clearance_m - CLEARANCE_MARGIN_M
        return min(self.max_excursion_m[2], lim)

    def approach_m(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """:param p: positions, (n, 3) or (3,) m
        :type p: ndarray
        :param R: rotations, (n, 3, 3) or (3, 3)
        :type R: ndarray
        :returns: approach toward the array of the nearest corner (or of the point), (n,) m
        :rtype: ndarray
        """
        p = np.asarray(p, float)
        if self.phantom_corners_m is None:
            return -p[..., 2]
        c = np.asarray(self.phantom_corners_m, float)                                      # (8, 3) m
        z = np.einsum("...j,kj->...k", np.asarray(R)[..., 2, :], c) + p[..., 2:3]          # (..., 8) m
        return c[:, 2].min() - z.min(axis=-1)

    @classmethod
    def from_dict(cls, d: dict) -> "Envelope":
        """:param d: the calibration's envelope section (SI)
        :type d: dict
        :returns: envelope
        :rtype: Envelope
        """
        names = {f.name for f in dataclasses.fields(cls)}
        need = names - {"clearance_m", "phantom_corners_m"}
        if not need <= set(d) or set(d) - names:
            raise CalibrationError(f"envelope keys {sorted((need - set(d)) | (set(d) - names))} missing or unknown")
        kw = {k: (v if k in ("max_excursion_m", "phantom_corners_m") or v is None else float(v)) for k, v in d.items()}
        kw["max_excursion_m"] = tuple(float(v) for v in d["max_excursion_m"])
        return cls(**kw)

    def to_dict(self) -> dict:
        """:returns: JSON-ready envelope section (corners live at the calibration's top level)
        :rtype: dict
        """
        d = dataclasses.asdict(self)
        d["max_excursion_m"] = list(self.max_excursion_m)
        d.pop("phantom_corners_m")
        return d


def envelope_from_mm(d: dict) -> Envelope:
    """An Envelope from operator units (run_motion.py ENVELOPE): mm, mm/s, mm/s^2, deg, deg/s, deg/s^2.

    :param d: keys excursion_mm (3,), radius_mm, rotation_deg, speed_mm_s, ang_speed_deg_s,
        accel_mm_s2, ang_accel_deg_s2, tcp_excursion_mm, fence_margin_mm, fence_margin_deg,
        tracking_error_mm, clearance_mm
    :type d: dict
    :returns: envelope (SI)
    :rtype: Envelope
    """
    mm, dg = 1e-3, np.pi / 180
    return Envelope(tuple(float(v) * mm for v in d["excursion_mm"]), d["radius_mm"] * mm, d["rotation_deg"] * dg,
                    d["speed_mm_s"] * mm, d["ang_speed_deg_s"] * dg, d["accel_mm_s2"] * mm, d["ang_accel_deg_s2"] * dg,
                    d["tcp_excursion_mm"] * mm, d["fence_margin_mm"] * mm, d["fence_margin_deg"] * dg,
                    d["tracking_error_mm"] * mm, d["clearance_mm"] * mm)


class Frames:
    """Conversions between installed-TCP poses in B and phantom states in A.

    :param R_BA: array axes in the base frame, columns = A x, y, z, (3, 3)
    :type R_BA: ndarray
    :param p_BA: phantom point at home in B, (3,) m
    :type p_BA: ndarray
    :param T_TP: installed TCP -> phantom point, (4, 4)
    :type T_TP: ndarray
    :param home_tcp: installed-TCP pose at home, (6,)
    :type home_tcp: ndarray
    """

    def __init__(self, R_BA: np.ndarray, p_BA: np.ndarray, T_TP: np.ndarray, home_tcp: np.ndarray) -> None:
        self.R_BA, self.p_BA = np.asarray(R_BA, float), np.asarray(p_BA, float)
        self.T_TP = np.asarray(T_TP, float)
        self.T_PT = T_inv(self.T_TP)
        self.home_tcp = np.asarray(home_tcp, float)
        self.R_BP0 = (pose_to_T(self.home_tcp) @ self.T_TP)[:3, :3]

    @classmethod
    def from_calibration(cls, cal: dict) -> "Frames":
        """:param cal: validated calibration
        :type cal: dict
        :returns: frames
        :rtype: Frames
        """
        tp = cal["tcp_to_phantom_point"]
        T_TP = np.eye(4)
        T_TP[:3, :3] = rotvec_to_R(np.asarray(tp["rotvec_rad"], float))
        T_TP[:3, 3] = np.asarray(tp["translation_m"], float)
        return cls(cal["R_BA"], cal["array_origin_in_base_m"], T_TP, cal["home_tcp_pose"])

    def array_from_tcp(self, tcp: np.ndarray) -> tuple:
        """:param tcp: TCP poses, (..., 6)
        :type tcp: ndarray
        :returns: (p (..., 3) m, R (..., 3, 3)) phantom states in A
        :rtype: tuple
        """
        T_BP = pose_to_T(tcp) @ self.T_TP
        p = np.einsum("ji,...j->...i", self.R_BA, T_BP[..., :3, 3] - self.p_BA)
        R = self.R_BA.T @ T_BP[..., :3, :3] @ self.R_BP0.T @ self.R_BA
        return p, R

    def tcp_from_array(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """:param p: phantom positions, (..., 3) m
        :type p: ndarray
        :param R: phantom rotations, (..., 3, 3)
        :type R: ndarray
        :returns: TCP poses to command, (..., 6)
        :rtype: ndarray
        """
        p = np.asarray(p, float)
        T_BP = np.zeros(p.shape[:-1] + (4, 4))
        T_BP[..., :3, :3] = self.R_BA @ R @ self.R_BA.T @ self.R_BP0
        T_BP[..., :3, 3] = self.p_BA + np.einsum("ij,...j->...i", self.R_BA, p)
        T_BP[..., 3, 3] = 1.0
        return T_to_pose(T_BP @ self.T_PT)


# ---- trajectories ------------------------------------------------------------------------------------
MARK_HOLD = 0
MARK_MOVE = 1


@dataclass
class Trajectory:
    """Phantom states at ``rate_hz``; sample i is at i / rate_hz s.

    :ivar p: positions in A, (n, 3) m
    :ivar R: rotations relative to home, (n, 3, 3)
    :ivar mark: MARK_HOLD / MARK_MOVE per sample, (n,) uint8
    :ivar rate_hz: Hz
    :ivar meta: what built it, JSON-able (breath paths: kind "resp", segments, breaths)
    """
    p: np.ndarray
    R: np.ndarray
    mark: np.ndarray
    rate_hz: float = RTDE_RATE_HZ
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.p)

    @property
    def duration_s(self) -> float:
        """:returns: time of the last sample, s
        :rtype: float
        """
        return (len(self.p) - 1) / self.rate_hz

    @property
    def rotvec(self) -> np.ndarray:
        """:returns: rotation vectors, (n, 3) rad
        :rtype: ndarray
        """
        return R_to_rotvec(self.R)

    def then(self, other: "Trajectory") -> "Trajectory":
        """Concatenate; ``other`` must start where this ends (its first sample is dropped). Meta is self's.

        :param other: next piece
        :type other: Trajectory
        :returns: joined path
        :rtype: Trajectory
        """
        if np.linalg.norm(other.p[0] - self.p[-1]) > 1e-9 or rot_angle(other.R[0].T @ self.R[-1]) > 1e-9:
            raise ValueError("path pieces are not continuous")
        return Trajectory(np.concatenate([self.p, other.p[1:]]), np.concatenate([self.R, other.R[1:]]),
                          np.concatenate([self.mark, other.mark[1:]]), self.rate_hz, dict(self.meta))


def hold(p: np.ndarray, duration_s: float, rate_hz: float = RTDE_RATE_HZ) -> Trajectory:
    """Constant position, no rotation, for ``duration_s`` (at least 2 samples).

    :param p: position, (3,) m
    :type p: ndarray
    :param duration_s: hold time, s
    :type duration_s: float
    :param rate_hz: Hz
    :type rate_hz: float
    :returns: path
    :rtype: Trajectory
    """
    n = max(int(round(duration_s * rate_hz)) + 1, 2)
    return Trajectory(np.repeat(np.asarray(p, float)[None], n, 0), np.repeat(np.eye(3)[None], n, 0),
                      np.full(n, MARK_HOLD, np.uint8), rate_hz, {"kind": "hold", "duration_s": duration_s})


def smooth_ramp(dist: float, v_max: float, a_max: float, dt: float) -> np.ndarray:
    """Rest-to-rest 1-D profile 0 -> dist, raised-cosine acceleration (peak a_max, continuous),
    cruise at v_max when there is room. The last sample is exactly dist.

    :param dist: signed distance, m
    :type dist: float
    :param v_max: peak speed, m/s
    :type v_max: float
    :param a_max: peak acceleration, m/s^2
    :type a_max: float
    :param dt: sample period, s
    :type dt: float
    :returns: positions, (n,) m
    :rtype: ndarray
    """
    d = abs(float(dist))
    if d == 0.0:
        return np.zeros(1)
    v = min(v_max, np.sqrt(2.0 * a_max * d / np.pi))
    Ta = np.pi * v / (2.0 * a_max)
    Tc = max(d - v * Ta, 0.0) / v
    T = 2.0 * Ta + Tc
    t = np.minimum(np.arange(0.0, T + dt, dt), T)
    x = np.empty_like(t)
    m1, m3 = t <= Ta, t >= Ta + Tc
    m2 = ~(m1 | m3)
    x[m1] = 0.5 * v * (t[m1] - Ta / np.pi * np.sin(np.pi * t[m1] / Ta))
    x[m2] = 0.5 * v * Ta + v * (t[m2] - Ta)
    td = T - t[m3]
    x[m3] = d - 0.5 * v * (td - Ta / np.pi * np.sin(np.pi * td / Ta))
    x[-1] = d
    return np.sign(dist) * x


def move_linear(p0: np.ndarray, p1: np.ndarray, v_max: float, a_max: float, rate_hz: float = RTDE_RATE_HZ) -> Trajectory:
    """Straight translation p0 -> p1, no rotation, smooth rest to rest.

    :param p0: start, (3,) m
    :type p0: ndarray
    :param p1: end, (3,) m
    :type p1: ndarray
    :param v_max: peak speed, m/s
    :type v_max: float
    :param a_max: peak acceleration, m/s^2
    :type a_max: float
    :param rate_hz: Hz
    :type rate_hz: float
    :returns: path
    :rtype: Trajectory
    """
    p0, d = np.asarray(p0, float), np.asarray(p1, float) - np.asarray(p0, float)
    L = float(np.linalg.norm(d))
    s = smooth_ramp(L, v_max, a_max, 1.0 / rate_hz)                                        # (n,) m
    u = d / L if L > 0 else np.zeros(3)
    n = len(s)
    return Trajectory(p0 + s[:, None] * u, np.repeat(np.eye(3)[None], n, 0), np.full(n, MARK_MOVE, np.uint8), rate_hz,
                      {"kind": "move_linear", "to": np.asarray(p1, float).tolist(), "v_max": v_max})


def validate_trajectory(tr: Trajectory, frames: Frames, env: Envelope, current_tcp: np.ndarray | None = None) -> dict:
    """Check a whole path before anything is sent; EnvelopeError on the first violation.

    Checks: finite; at rest at both ends; per-axis excursion, radius, rotation, approach to the
    array face; speed, angular speed, accelerations; TCP distance from home; TCP per-step motion
    under armctl's ServoGuard step limits / STEP_MARGIN; first pose within the first-step limits
    of ``current_tcp``.

    :param tr: path
    :type tr: Trajectory
    :param frames: calibration frames
    :type frames: Frames
    :param env: envelope
    :type env: Envelope
    :param current_tcp: measured TCP pose now, (6,); None skips the first-step check
    :type current_tcp: ndarray or None
    :returns: the maxima checked
    :rtype: dict
    """
    p, R, dt = tr.p, tr.R, 1.0 / tr.rate_hz
    if len(tr) < 2 or not (np.isfinite(p).all() and np.isfinite(R).all()):
        raise EnvelopeError("path is empty or not finite")

    def fail(what: str, vals: np.ndarray, lim: float) -> None:
        i = int(np.argmax(vals))
        raise EnvelopeError(f"{what} {vals[i]:.6g} > limit {lim:.6g} at t = {i * dt:.3f} s; nothing was sent")

    rep = {}
    for k in range(3):
        v = np.abs(p[:, k])
        rep[f"max_abs_{'xyz'[k]}_m"] = float(v.max())
        if v.max() > env.max_excursion_m[k] + 1e-12:
            fail(f"|p.{'xyz'[k]}| (m)", v, env.max_excursion_m[k])
    appr = env.approach_m(p, R)                                                             # (n,) m
    if appr.max() > env.toward_array_limit_m():
        fail("approach toward the array (m)", appr, env.toward_array_limit_m())
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt                                     # (n-1,) m/s
    w = rot_angle(np.swapaxes(R[:-1], -1, -2) @ R[1:]) / dt                                 # (n-1,) rad/s
    acc = np.linalg.norm(np.diff(p, 2, axis=0), axis=1) / dt ** 2 if len(p) > 2 else np.zeros(1)
    alpha = np.linalg.norm(np.diff(R_to_rotvec(R), 2, axis=0), axis=1) / dt ** 2 if len(p) > 2 else np.zeros(1)
    for name, vals, lim in (("|p| (m)", np.linalg.norm(p, axis=1), env.max_radius_m),
                            ("rotation (rad)", rot_angle(R), env.max_rotation_rad),
                            ("speed (m/s)", v, env.max_speed_m_s), ("angular speed (rad/s)", w, env.max_ang_speed_rad_s),
                            ("acceleration (m/s^2)", acc, env.max_accel_m_s2),
                            ("angular acceleration (rad/s^2)", alpha, env.max_ang_accel_rad_s2)):
        rep[name] = float(vals.max())
        if vals.max() > lim * (1 + 1e-9) + 1e-12:
            fail(name, vals, lim)
    if v[0] > 1e-9 or v[-1] > 1e-9:
        raise EnvelopeError("path must start and end at rest")
    tcp = frames.tcp_from_array(p, R)                                                       # (n, 6)
    d_home = np.linalg.norm(tcp[:, :3] - frames.home_tcp[:3], axis=1)
    rep["tcp_excursion_m"] = float(d_home.max())
    if d_home.max() > env.max_tcp_excursion_m:
        fail("TCP distance from home (m)", d_home, env.max_tcp_excursion_m)
    Rt = rotvec_to_R(tcp[:, 3:])
    step = np.linalg.norm(np.diff(tcp[:, :3], axis=0), axis=1)
    rstep = rot_angle(np.swapaxes(Rt[:-1], -1, -2) @ Rt[1:])
    if step.max() > SERVO_MAX_SPEED_M_S / tr.rate_hz / STEP_MARGIN:
        fail("TCP step (m)", step, SERVO_MAX_SPEED_M_S / tr.rate_hz / STEP_MARGIN)
    if rstep.max() > SERVO_MAX_ANG_RAD_S / tr.rate_hz / STEP_MARGIN:
        fail("TCP step rotation (rad)", rstep, SERVO_MAX_ANG_RAD_S / tr.rate_hz / STEP_MARGIN)
    if current_tcp is not None:
        d0 = float(np.linalg.norm(tcp[0, :3] - np.asarray(current_tcp)[:3]))
        a0 = float(rot_angle(rotvec_to_R(np.asarray(current_tcp)[3:]).T @ Rt[0]))
        if d0 > SERVO_FIRST_STEP_M or a0 > SERVO_FIRST_STEP_RAD:
            raise EnvelopeError(f"the path starts {d0 * 1e3:.2f} mm / {np.rad2deg(a0):.2f} deg from where the arm is "
                                f"(limit {SERVO_FIRST_STEP_M * 1e3:.1f} mm); nothing was sent")
    return rep


class RuntimeFence:
    """Every commanded target and every measured pose during a stream, against the envelope (measured
    poses get fence_margin of slack) and the tracking-error limit.

    :param frames: calibration frames
    :type frames: Frames
    :param env: envelope
    :type env: Envelope
    """

    def __init__(self, frames: Frames, env: Envelope) -> None:
        self.frames, self.env = frames, env

    def _check(self, tcp: np.ndarray, margin_m: float, margin_rad: float, what: str) -> np.ndarray:
        p, R = self.frames.array_from_tcp(np.asarray(tcp, float))
        e = self.env
        for k in range(3):
            if abs(p[k]) > e.max_excursion_m[k] + margin_m:
                raise FenceViolation(f"{what}: |p.{'xyz'[k]}| = {abs(p[k]) * 1e3:.2f} mm outside the envelope")
        if np.linalg.norm(p) > e.max_radius_m + margin_m:
            raise FenceViolation(f"{what}: |p| = {np.linalg.norm(p) * 1e3:.2f} mm outside the envelope")
        if float(e.approach_m(p, R)) > e.toward_array_limit_m() + min(margin_m, 0.5 * CLEARANCE_MARGIN_M):
            raise FenceViolation(f"{what}: too close to the array face (clearance {e.clearance_m})")
        if float(rot_angle(R)) > e.max_rotation_rad + margin_rad:
            raise FenceViolation(f"{what}: rotation outside the envelope")
        if np.linalg.norm(np.asarray(tcp)[:3] - self.frames.home_tcp[:3]) > e.max_tcp_excursion_m + margin_m:
            raise FenceViolation(f"{what}: TCP outside its excursion limit")
        return p

    def check_target(self, tcp: np.ndarray) -> None:
        """:param tcp: commanded TCP pose, (6,)
        :type tcp: ndarray
        """
        self._check(tcp, 0.0, 0.0, "commanded pose")

    def check_measured(self, tcp: np.ndarray, commanded_tcp: np.ndarray | None) -> None:
        """:param tcp: measured TCP pose, (6,)
        :type tcp: ndarray
        :param commanded_tcp: setpoint in effect, (6,) or None
        :type commanded_tcp: ndarray or None
        """
        p = self._check(tcp, self.env.fence_margin_m, self.env.fence_margin_rad, "measured pose")
        if commanded_tcp is not None:
            err = float(np.linalg.norm(p - self.frames.array_from_tcp(np.asarray(commanded_tcp, float))[0]))
            if err > self.env.max_tracking_error_m:
                raise FenceViolation(f"tracking error {err * 1e3:.2f} mm > {self.env.max_tracking_error_m * 1e3:.2f} mm")


# ---- the breathing path ------------------------------------------------------------------------------
@dataclass(frozen=True)
class BreathPath:
    """A planar ellipse through home (end-exhale), dwell at home each breath, per-breath variation.

    Per array axis i the displacement is s_i r_i [cos(lag_i) - cos(phi - lag_i)], r_i = extent_i / 2,
    phi = pi (1 - cos(pi s)) over the motion part of each breath (rest at both ends), then a dwell
    of ``dwell_frac`` of the breath at home. Breath k is scaled in displacement and in period by
    draws uniform in ``amp_range`` / ``period_range`` from numpy default_rng(seed): all amplitude
    draws first, then all period draws, so a seed gives the same breaths whatever else changes.
    (lo, hi) = (1, 1) gives identical breaths (motion imaging: pigMotion aligns clips at their
    start and assumes the same breath at every angle). Copied from VPETS_motion_comp breathing.py.
    """
    extent_mm: tuple = (4.0, 13.0, 5.0)           # mm, peak to peak along array x, y, z
    sign: tuple = (1.0, 1.0, -1.0)                # direction at inhale per axis
    lag_deg: tuple = (0.0, 0.0, 30.0)             # deg, per-axis lag re the loop phase
    period_s: float = 4.0                         # s, one nominal breath, motion + dwell
    dwell_frac: float = 0.4                       # of the period, held at home
    amp_range: tuple = (0.9, 1.1)                 # per-breath displacement scale (lo, hi)
    period_range: tuple = (0.9, 1.1)              # per-breath period scale (lo, hi)

    def coefficients(self) -> tuple:
        """:returns: (A (3,), B (3,)) m, p(phi) = A (1 - cos phi) + B sin phi
        :rtype: tuple
        """
        r = np.asarray(self.extent_mm, float) * 1e-3 / 2.0
        sg, lag = np.asarray(self.sign, float), np.deg2rad(np.asarray(self.lag_deg, float))
        return sg * r * np.cos(lag), -sg * r * np.sin(lag)

    def trajectory(self, n_breaths: int, seed: int, rate_hz: float = RTDE_RATE_HZ) -> Trajectory:
        """Lead-in dwell at home, then n_breaths x (inhale, exhale, dwell). Ends at rest at home.

        meta: kind "resp", segments [{label, kind (dwell/inhale/exhale), i0, i1, t0_s, t1_s}],
        breaths [{amp_scale, period_scale, start_s, dwell_start_s, end_s}], move_s (nominal
        motion part), breath_variation, peak_speed_m_s, peak_accel_m_s2, and the parameters.

        :param n_breaths: breaths
        :type n_breaths: int
        :param seed: per-breath draws
        :type seed: int
        :param rate_hz: Hz
        :type rate_hz: float
        :returns: path
        :rtype: Trajectory
        """
        A, B = self.coefficients()
        rng = np.random.default_rng(int(seed))
        amp = rng.uniform(*self.amp_range, n_breaths)                                       # (n_breaths,)
        per = rng.uniform(*self.period_range, n_breaths)                                    # (n_breaths,)
        z = np.zeros(3)
        tr = hold(z, self.period_s * self.dwell_frac, rate_hz)
        segments = [{"label": "lead_in", "kind": "dwell", "i0": 0, "i1": len(tr) - 1}]
        breaths = []
        for k in range(n_breaths):
            Tk = self.period_s * per[k]
            n_move = int(round(Tk * (1.0 - self.dwell_frac) * rate_hz))
            s = np.arange(n_move + 1) / n_move
            phi = np.pi * (1.0 - np.cos(np.pi * s))
            loop = ((1.0 - np.cos(phi))[:, None] * A + np.sin(phi)[:, None] * B) * amp[k]  # (n_move + 1, 3) m
            loop[-1] = 0.0
            i0 = len(tr) - 1
            tr = tr.then(Trajectory(loop, np.repeat(np.eye(3)[None], len(loop), 0),
                                    np.full(len(loop), MARK_MOVE, np.uint8), rate_hz))
            ip = i0 + n_move // 2
            i_dw = len(tr) - 1
            tr = tr.then(hold(z, Tk * self.dwell_frac, rate_hz))
            segments += [{"label": f"c{k + 1:02d}_inhale", "kind": "inhale", "i0": i0, "i1": ip},
                         {"label": f"c{k + 1:02d}_exhale", "kind": "exhale", "i0": ip, "i1": i_dw},
                         {"label": f"c{k + 1:02d}_dwell", "kind": "dwell", "i0": i_dw, "i1": len(tr) - 1}]
            breaths.append({"index": k + 1, "amp_scale": float(amp[k]), "period_scale": float(per[k]),
                            "start_s": i0 / rate_hz, "end_inhale_s": ip / rate_hz, "dwell_start_s": i_dw / rate_hz,
                            "end_s": (len(tr) - 1) / rate_hz})
        for g in segments:
            g.update(t0_s=g["i0"] / rate_hz, t1_s=g["i1"] / rate_hz)
        dt = 1.0 / rate_hz
        tr.meta = {"kind": "resp", **dataclasses.asdict(self), "cycles": int(n_breaths), "seed": int(seed),
                   "move_s": self.period_s * (1.0 - self.dwell_frac), "segments": segments, "breaths": breaths,
                   "breath_variation": bool(np.ptp(amp) > 0 or np.ptp(per) > 0), "duration_s": tr.duration_s,
                   "peak_speed_m_s": float((np.linalg.norm(np.diff(tr.p, axis=0), axis=1) / dt).max()),
                   "peak_accel_m_s2": float((np.linalg.norm(np.diff(tr.p, 2, axis=0), axis=1) / dt ** 2).max())}
        return tr

    def excursion_pose(self, phase: np.ndarray) -> np.ndarray:
        """Displacement of the nominal breath (scales 1) at excursion phase ``phase`` (0 = leaving
        rest, 1 = back at rest, time-normalised over the motion part). NaN maps to home.

        :param phase: phases, (n,) in [0, 1] or NaN
        :type phase: ndarray
        :returns: positions in A, (n, 3) m
        :rtype: ndarray
        """
        nominal = dataclasses.replace(self, amp_range=(1.0, 1.0), period_range=(1.0, 1.0))
        tr = nominal.trajectory(1, 0)
        b = tr.meta["breaths"][0]
        i0, i1 = round(b["start_s"] * tr.rate_hz), round(b["dwell_start_s"] * tr.rate_hz)
        ph = np.atleast_1d(np.asarray(phase, float))
        out = np.zeros((len(ph), 3))
        ok = np.isfinite(ph)
        out[ok] = tr.p[np.rint(i0 + np.clip(ph[ok], 0.0, 1.0) * (i1 - i0)).astype(int)]
        return out


def dwell_windows(tr: Trajectory, margin_s: float = DWELL_STOP_MARGIN_S) -> list:
    """:param tr: a breath path (meta "segments")
    :type tr: Trajectory
    :param margin_s: stay this far inside each dwell, s
    :type margin_s: float
    :returns: [(t0, t1)] path-time windows, s, in which the arm is still at home
    :rtype: list
    """
    return [(g["t0_s"] + margin_s, g["t1_s"] - margin_s) for g in tr.meta.get("segments", [])
            if g["kind"] == "dwell" and g["t1_s"] - g["t0_s"] > 2 * margin_s]


# ---- calibration -------------------------------------------------------------------------------------
def axes_from_taught(home_tcp: np.ndarray, axial_tcp: np.ndarray, lateral_tcp: np.ndarray, T_TP: np.ndarray) -> tuple:
    """Array axes and origin from three TCP poses: z along home -> axial, x = home -> lateral made
    orthogonal to z, y = z x x.

    :param home_tcp: TCP pose at home, (6,)
    :type home_tcp: ndarray
    :param axial_tcp: TCP pose after a +A z move, (6,)
    :type axial_tcp: ndarray
    :param lateral_tcp: TCP pose after a +A x move, (6,)
    :type lateral_tcp: ndarray
    :param T_TP: installed TCP -> phantom point, (4, 4)
    :type T_TP: ndarray
    :returns: (R_BA (3, 3), origin (3,) m)
    :rtype: tuple
    """
    T = [pose_to_T(np.asarray(q, float)) @ T_TP for q in (home_tcp, axial_tcp, lateral_tcp)]
    o = T[0][:3, 3]
    dz, dx = T[1][:3, 3] - o, T[2][:3, 3] - o
    if min(np.linalg.norm(dz), np.linalg.norm(dx)) < 0.005:
        raise CalibrationError("taught axis moves shorter than 5 mm")
    z = dz / np.linalg.norm(dz)
    x = dx - np.dot(dx, z) * z
    if np.linalg.norm(x) < 0.5 * np.linalg.norm(dx):
        raise CalibrationError("lateral move within 30 deg of the axial move")
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z]), o


def validate_calibration(cal: dict) -> None:
    """Refuse a malformed or inconsistent calibration (same schema as VPETS_motion_comp).

    :param cal: calibration dict
    :type cal: dict
    :raises CalibrationError: any problem
    """
    need = {"schema", "created_utc", "dry_run", "robot_host", "tcp_to_phantom_point", "taught_tcp_poses",
            "R_BA", "array_origin_in_base_m", "home_tcp_pose", "envelope", "notes"}
    got = set(cal) if isinstance(cal, dict) else set()
    if not need <= got or got - need - set(CAL_OPTIONAL_KEYS):
        raise CalibrationError(f"keys missing/unknown: {sorted((need - got) | (got - need - set(CAL_OPTIONAL_KEYS)))}")
    if cal["schema"] != CAL_SCHEMA:
        raise CalibrationError(f"schema {cal['schema']!r} != {CAL_SCHEMA!r}")
    try:
        R = np.asarray(cal["R_BA"], float).reshape(3, 3)
        o = np.asarray(cal["array_origin_in_base_m"], float).reshape(3)
        home = np.asarray(cal["home_tcp_pose"], float).reshape(6)
        tp = cal["tcp_to_phantom_point"]
        taught = {k: np.asarray(cal["taught_tcp_poses"][k], float).reshape(6) for k in ("home", "axial", "lateral_x")}
        env = Envelope.from_dict(cal["envelope"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"malformed field: {exc}") from exc
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-6 or np.linalg.det(R) < 0:
        raise CalibrationError("R_BA is not a proper rotation")
    if np.abs(home - taught["home"]).max() > 0:
        raise CalibrationError("home_tcp_pose differs from taught_tcp_poses.home")
    T_TP = np.eye(4)
    T_TP[:3, :3] = rotvec_to_R(np.asarray(tp["rotvec_rad"], float))
    T_TP[:3, 3] = np.asarray(tp["translation_m"], float)
    R2, o2 = axes_from_taught(taught["home"], taught["axial"], taught["lateral_x"], T_TP)
    if np.abs(R2 - R).max() > 1e-6 or np.abs(o2 - o).max() > 1e-6:
        raise CalibrationError("R_BA / origin inconsistent with the taught poses")
    caps = [(max(env.max_excursion_m), HARD_MAX_EXCURSION_M, "max_excursion_m"),
            (env.max_radius_m, HARD_MAX_EXCURSION_M * np.sqrt(3), "max_radius_m"),
            (env.max_rotation_rad, HARD_MAX_ROT_RAD, "max_rotation_rad"),
            (env.max_speed_m_s, HARD_MAX_SPEED_M_S, "max_speed_m_s"),
            (env.max_ang_speed_rad_s, HARD_MAX_ANG_RAD_S, "max_ang_speed_rad_s"),
            (env.max_accel_m_s2, HARD_MAX_ACCEL_M_S2, "max_accel_m_s2"),
            (env.max_ang_accel_rad_s2, HARD_MAX_ANG_ACCEL_RAD_S2, "max_ang_accel_rad_s2"),
            (env.max_tcp_excursion_m, HARD_MAX_TCP_EXCURSION_M, "max_tcp_excursion_m"),
            (env.fence_margin_m, HARD_MAX_FENCE_MARGIN_M, "fence_margin_m"),
            (env.fence_margin_rad, HARD_MAX_FENCE_MARGIN_RAD, "fence_margin_rad"),
            (env.max_tracking_error_m, HARD_MAX_TRACKING_ERR_M, "max_tracking_error_m")]
    for val, cap, name in caps:
        if not 0 <= val <= cap:
            raise CalibrationError(f"envelope {name} = {val} outside [0, {cap}] (SI units)")
    if env.clearance_m is None or not CLEARANCE_MARGIN_M <= env.clearance_m <= HARD_MAX_CLEARANCE_M:
        raise CalibrationError(f"envelope clearance_m {env.clearance_m} missing or outside "
                               f"[{CLEARANCE_MARGIN_M}, {HARD_MAX_CLEARANCE_M}] m")
    if not cal["robot_host"]:
        raise CalibrationError("robot_host is empty")


def load_calibration(path: str, robot_host: str) -> dict:
    """Read a calibration and refuse it unless it is valid, made today (local date), for this robot,
    not a dry run, and its axes were confirmed by the guided move.

    :param path: calibration.json
    :type path: str
    :param robot_host: the robot this session drives
    :type robot_host: str
    :returns: calibration dict
    :rtype: dict
    :raises CalibrationError: any refusal
    """
    if not path or not os.path.isfile(path):
        raise CalibrationError(f"no calibration file at {path!r}")
    with open(path) as f:
        cal = json.load(f)
    validate_calibration(cal)
    made = datetime.datetime.fromisoformat(cal["created_utc"]).astimezone().date()
    if made != datetime.date.today():
        raise CalibrationError(f"{path} was made {made}, not today: calibrate again (arm.calibrate / shift_phantom)")
    if cal["robot_host"] != robot_host:
        raise CalibrationError(f"{path} is for robot {cal['robot_host']}, not {robot_host}")
    if cal["dry_run"]:
        raise CalibrationError(f"{path} was written with a fake arm")
    if not cal.get("axes_confirmed"):
        raise CalibrationError(f"{path}: axes not confirmed by the guided axis check")
    return cal


def envelope_of(cal: dict) -> Envelope:
    """:param cal: validated calibration
    :type cal: dict
    :returns: its envelope, with the phantom corners when it has them
    :rtype: Envelope
    """
    env = Envelope.from_dict(cal["envelope"])
    if cal.get("phantom_corners_m") is not None:
        env = dataclasses.replace(env, phantom_corners_m=tuple(tuple(map(float, c)) for c in cal["phantom_corners_m"]))
    return env


def calibration_summary(cal: dict) -> str:
    """:param cal: calibration
    :type cal: dict
    :returns: the text shown before the typed confirm
    :rtype: str
    """
    e = envelope_of(cal)
    return "\n".join([
        f"  made {cal['created_utc']} for robot {cal['robot_host']}; mount: {cal.get('mount', '(not recorded)')}",
        f"  axes confirmed: {cal.get('axes_confirmed', False)}; axes {cal.get('axes_source', '?')} "
        f"{cal.get('axes_base', '')}; notes: {cal.get('notes', '')}",
        f"  home TCP pose: {np.round(cal['home_tcp_pose'], 5).tolist()}",
        f"  envelope: +/-{np.round(np.asarray(e.max_excursion_m) * 1e3, 1).tolist()} mm, {e.max_speed_m_s * 1e3:.1f} mm/s, "
        f"clearance {(e.clearance_m or np.nan) * 1e3:.1f} mm, tracking {e.max_tracking_error_m * 1e3:.1f} mm",
        "  phantom corners known: clearance checked on the nearest corner" if e.phantom_corners_m is not None else
        "  !!! phantom corners NOT known: clearance is checked on the phantom point only; check corners by eye"])


def confirm_calibration(cal: dict) -> None:
    """Print the summary and require the typed word ``confirm`` (every session).

    :param cal: calibration
    :type cal: dict
    """
    from funcs.session import ask_word
    print("Calibration:\n" + calibration_summary(cal))
    ask_word("Does this match the bench as it is now?", "confirm")


def _write_calibration(cal: dict, path: str) -> str:
    """Validate and write a calibration exclusively (never over an existing file)."""
    from funcs.runfile import write_exclusive
    validate_calibration(cal)
    return write_exclusive(path, lambda f: f.write(json.dumps(cal, indent=2)), binary=False)


# ---- the pose logger and the stream ------------------------------------------------------------------
LOG_COLS = 22                                     # host_t, ctrl_t, seq, actual (6), commanded (6), cmd_valid, qd (6)


@dataclass
class PoseLog:
    """RTDE packets as logged.

    :ivar host_t: host perf_counter at receipt, (n,) s
    :ivar ctrl_t: controller timestamp, (n,) s
    :ivar seq: reader packet counter, (n,)
    :ivar actual: actual_TCP_pose, (n, 6)
    :ivar commanded: setpoint in effect at receipt, NaN if none, (n, 6)
    :ivar qd: actual_qd, (n, 6) rad/s
    """
    host_t: np.ndarray
    ctrl_t: np.ndarray
    seq: np.ndarray
    actual: np.ndarray
    commanded: np.ndarray
    qd: np.ndarray

    @classmethod
    def from_rows(cls, rows: list) -> "PoseLog":
        """:param rows: logger rows
        :type rows: list of tuple
        :returns: log
        :rtype: PoseLog
        """
        r = np.asarray(rows, float).reshape(-1, LOG_COLS)
        cmd = r[:, 9:15].copy()
        cmd[r[:, 15] == 0] = np.nan
        return cls(r[:, 0], r[:, 1], r[:, 2].astype(np.int64), r[:, 3:9], cmd, r[:, 16:22])


class SetpointBox:
    """The last setpoint written by the stream thread, read by the logger thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pose = None

    def set(self, pose: np.ndarray | None) -> None:
        """:param pose: TCP pose just written, (6,), or None (no setpoint in effect)
        :type pose: ndarray or None
        """
        with self._lock:
            self._pose = None if pose is None else np.asarray(pose, float)

    def get(self) -> np.ndarray | None:
        """:returns: setpoint in effect or None
        :rtype: ndarray or None
        """
        with self._lock:
            return self._pose


class PoseLogger:
    """Every RTDE packet, on its own thread, with the pose and its host stamp taken from the same
    packet under armctl's state-buffer lock. Mid-run readers use ``latest`` / ``since``; converting
    the whole log holds the GIL for tens of ms, and armctl's reader drops packets if starved.

    :param arm: connected armctl arm
    :type arm: armctl RobotArm
    :param setpoints: setpoint box of the stream thread
    :type setpoints: SetpointBox
    """

    def __init__(self, arm, setpoints: SetpointBox) -> None:
        self.arm, self.setpoints = arm, setpoints
        self._rows: list = []
        self._latest = None
        self._stop = threading.Event()
        self.error = None
        self._thread = threading.Thread(target=self._run, name="arm-pose-logger", daemon=True)

    def start(self) -> "PoseLogger":
        """:returns: self, once the first packet is logged
        :rtype: PoseLogger
        """
        self._thread.start()
        t0 = time.perf_counter()
        while self._latest is None:
            if self.error is not None or time.perf_counter() - t0 > 2.0:
                raise RuntimeError(f"pose logger saw no packet: {self.error!r}")
            time.sleep(0.001)
        return self

    def stop(self) -> None:
        """Stop logging (rows are kept)."""
        self._stop.set()
        self._thread.join(timeout=2.0)

    def n_rows(self) -> int:
        """:returns: packets logged so far
        :rtype: int
        """
        return len(self._rows)

    def since(self, i0: int) -> PoseLog:
        """:param i0: first row (an earlier n_rows())
        :type i0: int
        :returns: rows from i0 to now
        :rtype: PoseLog
        """
        return PoseLog.from_rows(self._rows[i0:])

    def latest(self) -> tuple | None:
        """:returns: newest row (LOG_COLS values) or None
        :rtype: tuple or None
        """
        return self._latest

    def _run(self) -> None:
        buf = self.arm._states                                          # armctl private _StateBuffer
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
                cmd = self.setpoints.get()
                row = (stamp, float(st.timestamp), float(last), *map(float, st.actual_TCP_pose),
                       *(nan6 if cmd is None else map(float, cmd)), 0.0 if cmd is None else 1.0,
                       *map(float, st.actual_qd))
                self._rows.append(row)
                self._latest = row
            except BaseException as exc:                                # never die silently
                self.error = exc
                break


def packet_report(log: PoseLog) -> dict:
    """:param log: pose log
    :type log: PoseLog
    :returns: packets, controller-time gaps (dropped packets), host spacing percentiles
    :rtype: dict
    """
    if len(log.host_t) < 2:
        return {"n_packets": int(len(log.host_t))}
    dct, dh = np.diff(log.ctrl_t), np.diff(log.host_t)
    period = 1.0 / RTDE_RATE_HZ
    return {"n_packets": int(len(log.host_t)), "ctrl_dropped": int(np.sum(np.maximum(np.round(dct / period) - 1, 0))),
            "host_dt_p99_ms": float(np.percentile(dh, 99) * 1e3), "host_dt_max_ms": float(dh.max() * 1e3)}


def settle(plog: PoseLogger, timeout_s: float = SETTLE_TIMEOUT_S) -> bool:
    """Wait for SETTLE_PACKETS consecutive packets with every |qd| < SETTLE_QD_RAD_S; warn on timeout.

    :param plog: running logger
    :type plog: PoseLogger
    :param timeout_s: give up after, s
    :type timeout_s: float
    :returns: settled
    :rtype: bool
    """
    t0, seen, quiet = time.perf_counter(), plog.n_rows(), 0
    while time.perf_counter() - t0 < timeout_s:
        n = plog.n_rows()
        for row in plog._rows[seen:n]:
            quiet = quiet + 1 if max(abs(v) for v in row[16:22]) < SETTLE_QD_RAD_S else 0
        seen = n
        if quiet >= SETTLE_PACKETS:
            return True
        time.sleep(0.004)
    print(f"[arm] WARNING: not settled within {timeout_s:.1f} s", flush=True)
    return False


class PathWorker:
    """Streams one validated path on a daemon thread, one setpoint per RTDE packet (the main thread
    owns the Transducer and pumps Qt). Before every setpoint: the fence on the target and on the
    newest measured packet. The result or the exception lands in ``box``.

    :param link: the arm link
    :type link: ArmLink
    :param tcp: setpoints, (n, 6)
    :type tcp: ndarray
    """

    def __init__(self, link: "ArmLink", tcp: np.ndarray) -> None:
        self.link, self.tcp = link, np.asarray(tcp, float)
        self.stop_event = threading.Event()
        self.started = threading.Event()
        self.t_first = np.nan                     # host perf_counter at the first setpoint = path time 0, s
        self.box: dict = {}
        self.thread = threading.Thread(target=self._run, name="arm-stream", daemon=True)

    def alive(self) -> bool:
        """:returns: still streaming
        :rtype: bool
        """
        return self.thread.is_alive()

    def _run(self) -> None:
        from armctl import Pose
        from armctl.backends.universal_robots.driver import URServoParams
        lk = self.link
        arm, n_sent, reason = lk.arm, 0, "done"
        try:
            arm.begin_servo(URServoParams(lookahead_time=SERVO_LOOKAHEAD_S, gain=SERVO_GAIN), period_s=1.0 / RTDE_RATE_HZ)
            try:
                for i, tv in enumerate(self.tcp):
                    if self.stop_event.is_set():
                        reason = "stopped"
                        break
                    lk.fence.check_target(tv)
                    row = lk.plog.latest()
                    if lk.plog.error is not None or row is None or time.perf_counter() - row[0] > POSE_STALE_S:
                        raise FenceViolation("measured pose is stale or the logger stopped: the fence cannot see the arm")
                    lk.fence.check_measured(np.asarray(row[3:9]), None if row[15] == 0 else np.asarray(row[9:15]))
                    arm.servo_pose(Pose.from_vec(tv))
                    lk.setpoints.set(tv)
                    n_sent += 1
                    if i == 0:
                        self.t_first = time.perf_counter()
                        self.started.set()
            finally:
                arm.end_servo()                                         # IDLE: the robot decelerates (stopj)
                lk.setpoints.set(None)
            self.box["result"] = {"n_sent": n_sent, "n_total": len(self.tcp), "reason": reason,
                                  "t_first": self.t_first, "t_last": time.perf_counter()}
        except BaseException as exc:
            with contextlib.suppress(Exception):
                arm.stop()
            self.box["exc"] = exc
            self.box["result"] = {"n_sent": n_sent, "n_total": len(self.tcp), "reason": f"{type(exc).__name__}: {exc}",
                                  "t_first": self.t_first, "t_last": time.perf_counter()}
        finally:
            self.started.set()


class ArmLink:
    """The connected arm for a session: armctl connection (pendant program playing), the pose logger
    from connect to close, the frames, envelope and fence of the calibration, and at most one
    streaming path at a time.

    :param host: UR address
    :type host: str
    :param cal: loaded, confirmed calibration
    :type cal: dict
    """

    def __init__(self, host: str, cal: dict) -> None:
        from armctl import connect_arm
        self.host, self.cal = host, cal
        self.frames, self.env = Frames.from_calibration(cal), envelope_of(cal)
        self.fence = RuntimeFence(self.frames, self.env)
        self.setpoints = SetpointBox()
        self.worker: PathWorker | None = None
        self.check = None                                               # Session.check_interrupt: a deferred Ctrl-C
        self.path: Trajectory | None = None
        self.stopping_at_home = False
        self._closed = False
        self.arm = connect_arm("ur", host=host)
        self.arm.__enter__()                                            # connect, heartbeat, press Play
        try:
            pre = {"speed_fraction": float(self.arm.speed_fraction()), "safety_mode": self.arm.safety_mode(),
                   "program_state": self.arm.program_state()[0]}
            if pre["speed_fraction"] < MIN_SPEED_FRACTION:
                raise RuntimeError(f"pendant speed slider {pre['speed_fraction'] * 100:.0f} %; set it to 100 %")
            if pre["safety_mode"] != "NORMAL":
                raise RuntimeError(f"safety mode {pre['safety_mode']}; clear it on the pendant")
            if pre["program_state"] != "PLAYING":
                raise RuntimeError(f"pendant program {pre['program_state']}; armctl.urp must be playing")
            self.preflight = pre
            self.plog = PoseLogger(self.arm, self.setpoints).start()
        except BaseException:
            with contextlib.suppress(Exception):
                self.arm.__exit__(None, None, None)
            raise

    def state(self) -> tuple:
        """:returns: (tcp (6,), p (3,) m, R (3, 3)) newest measured
        :rtype: tuple
        """
        tcp = np.asarray(self.plog.latest()[3:9], float)
        p, R = self.frames.array_from_tcp(tcp)
        return tcp, p, R

    def at_home(self) -> bool:
        """:returns: within HOME_EXACT_M / HOME_EXACT_RAD of home
        :rtype: bool
        """
        _, p, R = self.state()
        return float(np.linalg.norm(p)) < HOME_EXACT_M and float(rot_angle(R)) < HOME_EXACT_RAD

    def start(self, tr: Trajectory) -> PathWorker:
        """Validate ``tr`` against the envelope and the measured pose, then stream it on a thread.
        Returns once the first setpoint is written.

        :param tr: path
        :type tr: Trajectory
        :returns: the worker
        :rtype: PathWorker
        """
        if self.worker is not None and self.worker.alive():
            raise RuntimeError("a path is already streaming")
        tcp_now = self.state()[0]
        validate_trajectory(tr, self.frames, self.env, current_tcp=tcp_now)
        self.path, self.stopping_at_home = tr, False
        self.worker = PathWorker(self, self.frames.tcp_from_array(tr.p, tr.R))
        self.worker.thread.start()
        if not self.worker.started.wait(3.0) or "exc" in self.worker.box:
            raise RuntimeError(f"arm did not start: {self.worker.box.get('exc')!r}")
        return self.worker

    def request_stop_at_home(self) -> None:
        """End the stream inside the next dwell at home (``poll`` does it); immediate if the path has none."""
        self.stopping_at_home = True

    def poll(self) -> None:
        """Call often from the main thread while a path streams: raises the stream's exception, and
        ends the stream at a dwell once request_stop_at_home was called.
        """
        w = self.worker
        if w is None:
            return
        if "exc" in w.box:
            exc = w.box.pop("exc")
            raise RuntimeError(f"arm stream failed: {exc!r}") from exc
        if self.stopping_at_home and w.alive() and np.isfinite(w.t_first):
            wins = dwell_windows(self.path)
            e = time.perf_counter() - w.t_first
            if not wins or any(a <= e <= b for a, b in wins):
                w.stop_event.set()

    def wait(self, poll=None, extra_s: float = 10.0) -> dict:
        """Wait for the stream to end (path done or stopped), then for the arm to settle.

        :param poll: called every 10 ms (raise to abort), e.g. the Transducer pump
        :type poll: callable or None
        :param extra_s: allowed beyond the path's duration, s
        :type extra_s: float
        :returns: stream result {n_sent, n_total, reason, t_first, t_last} and "settled"
        :rtype: dict
        """
        w = self.worker
        if w is None:
            return {}
        deadline = time.perf_counter() + self.path.duration_s + extra_s
        while w.alive():
            if self.check is not None:
                self.check()
            self.poll()
            if poll is not None:
                poll()
            if time.perf_counter() > deadline:
                raise TimeoutError("arm path did not end in time")
            time.sleep(0.01)
        self.poll()
        return {**w.box.get("result", {}), "settled": settle(self.plog)}

    def halt(self) -> dict:
        """End any stream now (decelerate and hold where it is), join, settle. Never raises.

        :returns: the stream result, {} if nothing was streaming
        :rtype: dict
        """
        w = self.worker
        if w is None or not w.alive():
            return {} if w is None else w.box.get("result", {})
        w.stop_event.set()
        w.thread.join(HALT_JOIN_S)
        if w.thread.is_alive():
            with contextlib.suppress(Exception):
                self.arm.stop()                                         # force IDLE
            w.thread.join(1.0)
        with contextlib.suppress(Exception):
            settle(self.plog, timeout_s=1.5)
        print("[arm] stream halted", flush=True)
        return w.box.get("result", {})

    def run(self, tr: Trajectory, poll=None) -> dict:
        """Stream ``tr`` to the end (blocking), Ctrl-C or any error halts it.

        :param tr: path
        :type tr: Trajectory
        :param poll: called every 10 ms while it runs
        :type poll: callable or None
        :returns: wait()'s result
        :rtype: dict
        """
        self.start(tr)
        try:
            return self.wait(poll)
        except BaseException:
            self.halt()
            raise

    def close(self) -> None:
        """End any stream (0.5 s for the thread to leave servo mode, then a forced IDLE), stop the
        logger without waiting for it, disconnect (pendant program stopped through the Dashboard before
        the heartbeat ends, so the watchdog does not protective-stop the arm). Fast: this runs first on
        every exit path, inside sukesChip's 5 s exit-hook watchdog. Idempotent, never raises.
        """
        if self._closed:
            return
        self._closed = True
        w = self.worker
        if w is not None and w.alive():                                 # end the stream; no settle wait here
            w.stop_event.set()
            w.thread.join(0.5)
            if w.thread.is_alive():
                with contextlib.suppress(Exception):
                    self.arm.stop()                                     # force IDLE
        self.plog._stop.set()                                           # rows kept for the run file; no join
        try:
            self.arm.__exit__(None, None, None)
            print("[arm] disconnected (pendant program stopped)", flush=True)
        except Exception as exc:
            print(f"[arm] disconnect failed ({exc!r}): check the pendant", flush=True)


# ---- operator steps ----------------------------------------------------------------------------------
def return_home(link: ArmLink) -> None:
    """Move slowly back to home from wherever a halted run left the arm (translation only, inside the
    envelope; typed ``go``).

    :param link: connected arm
    :type link: ArmLink
    """
    from funcs.session import ask_word
    _, p, R = link.state()
    d, a = float(np.linalg.norm(p)), float(rot_angle(R))
    if d < HOME_EXACT_M and a < HOME_EXACT_RAD:
        print("[arm] already at home", flush=True)
        return
    if a > HOME_ROT_MAX_RAD:
        raise EnvelopeError(f"arm is rotated {np.rad2deg(a):.2f} deg from home: jog it on the pendant")
    tr = hold(p, 0.2).then(move_linear(p, np.zeros(3), HOME_SPEED_M_S, HOME_ACCEL_M_S2)).then(hold(np.zeros(3), 0.5))
    tr.meta = {"kind": "return_home", "from_p_m": p.tolist()}
    ask_word(f"Return home: {d * 1e3:.1f} mm at {HOME_SPEED_M_S * 1e3:.0f} mm/s.", "go")
    link.run(tr)
    print("[arm] at home", flush=True)


def _mean_pose(link_or_plog, seconds: float = CAL_AVERAGE_S) -> np.ndarray:
    """Mean measured TCP pose over the next ``seconds``."""
    plog = link_or_plog.plog if isinstance(link_or_plog, ArmLink) else link_or_plog
    n0 = plog.n_rows()
    time.sleep(seconds)
    act = plog.since(n0).actual
    if len(act) < 3:
        raise RuntimeError("too few packets to average")
    return np.concatenate([act[:, :3].mean(axis=0), Rotation.from_rotvec(act[:, 3:]).mean().as_rotvec()])


def calibrate(out_path: str, robot_host: str, offset_mm: tuple, axes_base: tuple, envelope_mm: dict, mount: str,
              phantom_size_mm: tuple | None = None, phantom_centre_mm: tuple = (0.0, 0.0, 0.0),
              phantom_face: str = "", notes: str = "") -> str:
    """Make today's calibration at the first site: record HOME (the fiducial jogged to the focus on
    the pendant, read-only connection), take the array axes as stated robot-base directions, then a
    guided check (3 mm along +A z and +A x and back, the operator types what was seen). Written
    exclusively; refused unless both answers match.

    :param out_path: calibration file to create
    :type out_path: str
    :param robot_host: UR address
    :type robot_host: str
    :param offset_mm: phantom point in the installed-TCP frame, (3,) mm
    :type offset_mm: tuple
    :param axes_base: (array +z, array +x) as base directions, e.g. ("-y", "-x")
    :type axes_base: tuple of str
    :param envelope_mm: envelope in operator units (envelope_from_mm)
    :type envelope_mm: dict
    :param mount: description of the mount, shown every session
    :type mount: str
    :param phantom_size_mm: phantom edges along A x, y, z at home, mm; None = corners unknown
    :type phantom_size_mm: tuple or None
    :param phantom_centre_mm: phantom centre minus phantom point, (3,) mm
    :type phantom_centre_mm: tuple
    :param phantom_face: which face is toward the array
    :type phantom_face: str
    :param notes: free text
    :type notes: str
    :returns: out_path
    :rtype: str
    """
    from armctl import connect_arm
    from funcs.session import ask_word
    if os.path.lexists(out_path):
        raise FileExistsError(f"{out_path} exists; calibrations are never overwritten")
    with connect_arm("ur", host=robot_host, start_program_on_connect=False, stop_program_on_disconnect=False) as arm:
        plog = PoseLogger(arm, SetpointBox()).start()
        try:
            input("[home] Jog the fiducial to the array focus on the pendant (no rotation). Press Enter to record. ")
            home = _mean_pose(plog)
        finally:
            plog.stop()
    taught = {"home": home, "axial": home.copy(), "lateral_x": home.copy()}
    taught["axial"][:3] += STATED_JOG_M * np.asarray(BASE_DIRS[axes_base[0]], float)
    taught["lateral_x"][:3] += STATED_JOG_M * np.asarray(BASE_DIRS[axes_base[1]], float)
    T_TP = np.eye(4)
    T_TP[:3, 3] = np.asarray(offset_mm, float) * 1e-3
    R_BA, o = axes_from_taught(taught["home"], taught["axial"], taught["lateral_x"], T_TP)
    env = envelope_from_mm(envelope_mm)
    cal = {"schema": CAL_SCHEMA, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "dry_run": False, "robot_host": robot_host,
           "tcp_to_phantom_point": {"translation_m": (np.asarray(offset_mm, float) * 1e-3).tolist(), "rotvec_rad": [0.0] * 3},
           "taught_tcp_poses": {k: v.tolist() for k, v in taught.items()}, "R_BA": R_BA.tolist(),
           "array_origin_in_base_m": o.tolist(), "home_tcp_pose": taught["home"].tolist(), "envelope": env.to_dict(),
           "notes": notes, "mount": mount, "axes_confirmed": False, "axes_source": "stated", "axes_base": list(axes_base)}
    if phantom_size_mm is not None:
        h, c = np.asarray(phantom_size_mm, float) / 2e3, np.asarray(phantom_centre_mm, float) * 1e-3
        cal["phantom_corners_m"] = [(c + h * np.array(s)).tolist() for s in
                                    np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
        cal["phantom_face_toward_array"] = phantom_face
    validate_calibration(cal)
    print(f"Array axes in base (columns x y z):\n{np.round(R_BA, 4)}\n" + calibration_summary(cal))
    link = ArmLink(robot_host, cal)                                     # normal connection: Play pressed
    try:
        for axis, expect, choices in (("z", "away", "away / toward"), ("x", "same", f"same / opposite as base {axes_base[1]}")):
            u = np.eye(3)["xyz".index(axis)] * AXIS_CHECK_M
            z = np.zeros(3)
            tr = hold(z, 0.3).then(move_linear(z, u, AXIS_CHECK_SPEED_M_S, AXIS_CHECK_ACCEL_M_S2)).then(
                hold(u, AXIS_CHECK_HOLD_S)).then(move_linear(u, z, AXIS_CHECK_SPEED_M_S, AXIS_CHECK_ACCEL_M_S2)).then(hold(z, 0.3))
            tr.meta = {"kind": "axis_check", "axis": axis}
            ask_word(f"Guided move {AXIS_CHECK_M * 1e3:.0f} mm along +A {axis} and back.", "go")
            res = link.run(tr)
            if res.get("reason") != "done":
                raise RuntimeError(f"axis {axis} check did not finish: {res}")
            ans = input(f"Which way did the phantom move? type {choices}: ").strip().lower()
            if ans != expect:
                raise CalibrationError(f"axis {axis}: operator saw {ans!r}, the stated axes expect {expect!r}; NOT SAVED")
    finally:
        link.close()
    cal["axes_confirmed"] = True
    _write_calibration(cal, out_path)
    print(f"[calibrate] wrote {out_path}", flush=True)
    return out_path


def shift_phantom(link: ArmLink, shift_mm: tuple, out_path: str, speed_mm_s: float, site: str) -> str:
    """Move the phantom by ``shift_mm`` (array frame) from this calibration's home and write the new
    site's calibration: same axes and envelope, home = the pose measured after the move, notes saying
    where it came from. One blocking linear move at ``speed_mm_s`` (typed ``go``); refused beyond
    SHIFT_MAX_M or closer to the array face than the clearance allows. The session's link keeps the
    OLD calibration: start a new session with the new file.

    :param link: connected arm at home of its calibration
    :type link: ArmLink
    :param shift_mm: displacement of the phantom in the array frame, (3,) mm
    :type shift_mm: tuple
    :param out_path: new calibration file
    :type out_path: str
    :param speed_mm_s: move speed, mm/s
    :type speed_mm_s: float
    :param site: name of the new site (notes)
    :type site: str
    :returns: out_path
    :rtype: str
    """
    from armctl import MotionParams, Pose
    from funcs.session import ask_word
    if os.path.lexists(out_path):
        raise FileExistsError(f"{out_path} exists; calibrations are never overwritten")
    d_A = np.asarray(shift_mm, float) * 1e-3                                                # (3,) m
    if np.linalg.norm(d_A) > SHIFT_MAX_M:
        raise EnvelopeError(f"shift {np.linalg.norm(d_A) * 1e3:.1f} mm > {SHIFT_MAX_M * 1e3:.0f} mm")
    if -d_A[2] > link.env.toward_array_limit_m():
        raise EnvelopeError(f"shift moves {-d_A[2] * 1e3:.1f} mm toward the array, past the clearance")
    if not link.at_home():
        raise EnvelopeError("arm is not at home of the current calibration: return_home first")
    tcp0 = link.state()[0]
    target = tcp0.copy()
    target[:3] += link.frames.R_BA @ d_A                                                    # pure translation in base
    ask_word(f"Shift the phantom {np.round(d_A * 1e3, 1).tolist()} mm (array frame) at {speed_mm_s:g} mm/s to {site}.", "go")
    try:
        link.arm.move_pose(Pose.from_vec(target), MotionParams(velocity=speed_mm_s * 1e-3, acceleration=SHIFT_ACCEL_M_S2,
                                                               blend_radius=0.0), settle=True)
    except BaseException:
        with contextlib.suppress(Exception):
            link.arm.stop()
        raise
    new_home = _mean_pose(link)
    moved = new_home[:3] - tcp0[:3]
    print(f"[shift] measured move {np.round(link.frames.R_BA.T @ moved * 1e3, 2).tolist()} mm (array frame)", flush=True)
    cal = json.loads(json.dumps(link.cal))
    old_home = np.asarray(cal["taught_tcp_poses"]["home"], float)
    for k in cal["taught_tcp_poses"]:                                   # same offsets from home, the measured rotation
        q = np.asarray(cal["taught_tcp_poses"][k], float)
        cal["taught_tcp_poses"][k] = np.concatenate([new_home[:3] + q[:3] - old_home[:3], new_home[3:]]).tolist()
    cal["home_tcp_pose"] = cal["taught_tcp_poses"]["home"]
    T_TP = np.eye(4)
    T_TP[:3, 3] = np.asarray(cal["tcp_to_phantom_point"]["translation_m"], float)
    T_TP[:3, :3] = rotvec_to_R(np.asarray(cal["tcp_to_phantom_point"]["rotvec_rad"], float))
    t = cal["taught_tcp_poses"]
    R_BA, o = axes_from_taught(np.asarray(t["home"]), np.asarray(t["axial"]), np.asarray(t["lateral_x"]), T_TP)
    cal.update(R_BA=R_BA.tolist(), array_origin_in_base_m=o.tolist(),
               created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               notes=f"{site}: derived from the calibration made {link.cal['created_utc']} by a commanded shift of "
                     f"{np.round(d_A * 1e3, 2).tolist()} mm (array frame); axes as confirmed there. {link.cal.get('notes', '')}")
    _write_calibration(cal, out_path)
    print(f"[shift] wrote {out_path}; start a new session with it", flush=True)
    return out_path


# ---- arm-only runs with the GE imager -----------------------------------------------------------------
def _arm_run_file(s, stem: str, params: dict):
    """An arm-only run file in the session's day folder (kind "arm")."""
    from funcs import runfile
    path = runfile.new_path(s.save_dir, stem)
    rf = runfile.RunFile(path, "arm", {"arm": params}, s.cal)
    rf.log_i0 = s.arm.plog.n_rows()
    s.finish_run = lambda aborted, reason: _close_arm_run(s, rf, aborted, reason)   # Session.close on any exit
    print(f"[run file] {path}", flush=True)
    return rf


def _close_arm_run(s, rf, aborted: bool, reason: str) -> None:
    """Arm log of the run, then close the file (idempotent through RunFile.close)."""
    s.finish_run = None
    if rf.closed:
        return
    try:
        log = s.arm.plog.since(rf.log_i0)
        rf.write_arm_log(log, s.arm.frames, packet_report(log))
    finally:
        rf.close(aborted, reason)


def _clip_report(call_return_t: float, latency_s: float, clip_s: float, motion: tuple, info: dict) -> None:
    """Print the expected clip window against the arm's motion (host perf_counter, s from the call)."""
    c0, c1 = latency_s, latency_s + clip_s
    m0, m1 = motion[0] - call_return_t, motion[1] - call_return_t
    ok = c0 <= m0 and m1 <= c1
    print(f"[clip] expected clip {c0:.1f} .. {c1:.1f} s, arm motion {m0:.1f} .. {m1:.1f} s after the start call: "
          f"{'covered' if ok else 'NOT covered'} (start latency assumed {latency_s:g} s)", flush=True)
    timing = {k: v for k, v in (info or {}).items() if any(w in k for w in ("utc", "start", "end", "_s"))}
    if timing:
        print(f"[clip] imager reported: {timing}", flush=True)


def _imager(imager: dict):
    """funcs.imaging with its ssh settings taken from run_motion.py (imported here, so this file
    imports without it).

    :param imager: {"capture_host", "remote_repo", "remote_python"}
    :type imager: dict
    :returns: the funcs.imaging module
    :rtype: module
    """
    from funcs import imaging
    imaging.CAPTURE_HOST = imager["capture_host"]
    imaging.REMOTE_REPO = imager["remote_repo"]
    imaging.REMOTE_PYTHON = imager["remote_python"]
    return imaging


def image_breath(s, imager: dict, breath: BreathPath, angle_deg: float, n_breaths: int, settle_s: float,
                 tail_s: float, clip_start_latency_s: float, clip_margin_s: float) -> str:
    """Motion imaging at one probe angle: identical breaths (no variation), a GE clip started over ssh
    on the Linux machine so that it covers them. The operator sets the probe and types the angle.

    Order: arm still at home ``settle_s``; the clip is started (the call returns at once; the clip
    begins about ``clip_start_latency_s`` later); the arm holds until the clip has started plus
    ``clip_margin_s``, breathes, holds ``tail_s``; then the clip is waited for. Run file kind "arm",
    phase "breath" with trajectory_meta kind "resp" and params angle_deg.

    :param s: session (arm connected)
    :type s: funcs.session.Session
    :param imager: ssh settings of the GE capture machine (_imager)
    :type imager: dict
    :param breath: the breathing path; its ranges are forced to (1, 1)
    :type breath: BreathPath
    :param angle_deg: probe angle, deg (typed back by the operator)
    :type angle_deg: float
    :param n_breaths: breaths in the clip
    :type n_breaths: int
    :param settle_s: still at home before anything, s
    :type settle_s: float
    :param tail_s: still at home after the breaths, s
    :type tail_s: float
    :param clip_start_latency_s: start call return -> first frame, s (measured)
    :type clip_start_latency_s: float
    :param clip_margin_s: still frames wanted before and after the motion, s
    :type clip_margin_s: float
    :returns: run-file path
    :rtype: str
    """
    from funcs.session import ask_word
    imaging = _imager(imager)
    same = dataclasses.replace(breath, amp_range=(1.0, 1.0), period_range=(1.0, 1.0))
    br = same.trajectory(n_breaths, 0)
    lead_s = clip_start_latency_s + clip_margin_s
    tr = hold(np.zeros(3), lead_s).then(br).then(hold(np.zeros(3), tail_s))
    tr.meta = {**br.meta, "lead_hold_s": lead_s, "armonly_tail_s": tail_s, "breaths_start_s": lead_s,
               "duration_s": tr.duration_s}
    for g in tr.meta["segments"]:                                       # segments in this path's time
        g.update(t0_s=g["t0_s"] + lead_s, t1_s=g["t1_s"] + lead_s)
    clip_s = clip_margin_s + br.duration_s + min(tail_s, clip_margin_s)
    ask_word(f"Set the probe to {angle_deg:g} deg.", f"{angle_deg:g}")
    rf = _arm_run_file(s, f"image_{s.site}_a{int(round(angle_deg)):03d}",
                       {"site": s.site, "angle_deg": float(angle_deg), "n_breaths": n_breaths, "clip_s": clip_s,
                        "clip_start_latency_s": clip_start_latency_s})
    aborted, reason = True, "did not finish"
    try:
        ask_word(f"{n_breaths} identical breath(s), {tr.duration_s:.0f} s of arm path, GE clip {clip_s:.0f} s.", "go")
        offsets = [os.path.basename(imaging.measure_clock_offset(s.save_dir, imager["capture_host"]))]
        rf.set_json("clock_offset_files", offsets)
        t0 = time.perf_counter()
        time.sleep(settle_s)
        st = {"settle_s": settle_s, "t0": t0, "t1": time.perf_counter()}
        rf.phase("breath", "breath", tr, s.arm.frames.tcp_from_array(tr.p, tr.R), settle=st)
        handle = imaging.start_remote_clip(f"{s.site}_a{int(round(angle_deg)):03d}", angle_deg, clip_s)
        t_call = time.perf_counter()
        res = s.arm.run(tr)
        info = imaging.wait_remote_clip(handle, timeout_s=clip_s + clip_start_latency_s + 120.0)
        info["local_folder"] = imaging.fetch_clip(info, s.save_dir)
        rf.set_phase_json("breath", "stream_result", res)
        rf.set_json("clip", info)
        offsets.append(os.path.basename(imaging.measure_clock_offset(s.save_dir, imager["capture_host"])))
        rf.set_json("clock_offset_files", offsets)
        b0 = res["t_first"] + lead_s
        _clip_report(t_call, clip_start_latency_s, clip_s, (b0, b0 + br.duration_s), info)
        aborted, reason = False, ""
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        s.arm.halt()
        raise
    finally:
        _close_arm_run(s, rf, aborted, reason)
    return rf.path


def lesion_sweep(s, imager: dict, angle_deg: float, label: str, axis: str, half_range_mm: float, speed_mm_s: float,
                 lead_s: float, tail_s: float, approach_speed_mm_s: float, accel_mm_s2: float,
                 clip_start_latency_s: float, clip_margin_s: float) -> str:
    """B-mode sweep of the phantom through the fixed GE plane: home -> -half range (no clip), clip
    started during the hold there, the constant-speed sweep to +half range with still holds either
    side, clip waited for, then back home. The clip holds neither the approach nor the return. Needs
    a calibration whose envelope allows the range (a "scan" calibration).

    :param s: session (arm connected)
    :type s: funcs.session.Session
    :param imager: ssh settings of the GE capture machine (_imager)
    :type imager: dict
    :param angle_deg: probe angle, deg
    :type angle_deg: float
    :param label: "pre" or "post" (file name and params)
    :type label: str
    :param axis: array axis of the sweep, "x", "y" or "z"
    :type axis: str
    :param half_range_mm: sweep from -this to +this, mm
    :type half_range_mm: float
    :param speed_mm_s: sweep speed, mm/s
    :type speed_mm_s: float
    :param lead_s: still at the start inside the clip, s
    :type lead_s: float
    :param tail_s: still at the end inside the clip, s
    :type tail_s: float
    :param approach_speed_mm_s: home <-> ends, mm/s
    :type approach_speed_mm_s: float
    :param accel_mm_s2: acceleration of every move, mm/s^2
    :type accel_mm_s2: float
    :param clip_start_latency_s: start call return -> first frame, s
    :type clip_start_latency_s: float
    :param clip_margin_s: extra still before the lead and after the tail, s
    :type clip_margin_s: float
    :returns: run-file path
    :rtype: str
    """
    from funcs.session import ask_word
    imaging = _imager(imager)
    u = np.eye(3)["xyz".index(axis)]
    a, b, z = -half_range_mm * 1e-3 * u, half_range_mm * 1e-3 * u, np.zeros(3)
    acc = accel_mm_s2 * 1e-3
    approach = hold(z, 0.3).then(move_linear(z, a, approach_speed_mm_s * 1e-3, acc)).then(hold(a, 0.3))
    approach.meta = {"kind": "approach"}
    pre_s = clip_start_latency_s + clip_margin_s + lead_s
    move = move_linear(a, b, speed_mm_s * 1e-3, acc)
    sweep = hold(a, pre_s).then(move).then(hold(b, tail_s + clip_margin_s + 1.0))
    sweep.meta = {"kind": "lesion_scan", "label": label, "axis": axis, "axis_unit": u.tolist(), "half_range_m": half_range_mm * 1e-3,
                  "speed_m_s": speed_mm_s * 1e-3, "lead_s": lead_s, "tail_s": tail_s, "pre_hold_s": pre_s,
                  "sweep_start_s": pre_s, "sweep_s": move.duration_s, "duration_s": sweep.duration_s}
    back = hold(b, 0.3).then(move_linear(b, z, approach_speed_mm_s * 1e-3, acc)).then(hold(z, 0.5))
    back.meta = {"kind": "return"}
    clip_s = clip_margin_s + lead_s + move.duration_s + tail_s
    for tr in (approach, sweep, back):                                  # whole sequence checked before any motion
        validate_trajectory(tr, s.arm.frames, s.arm.env)
    rf = _arm_run_file(s, f"sweep_{s.site}_{label}_a{int(round(angle_deg)):03d}",
                       {"site": s.site, "label": label, "angle_deg": float(angle_deg), "clip_s": clip_s,
                        "clip_start_latency_s": clip_start_latency_s, **sweep.meta})
    aborted, reason = True, "did not finish"
    try:
        ask_word(f"Sweep ({label}): to {-half_range_mm:g} mm along {axis}, sweep at {speed_mm_s:g} mm/s, back home "
                 f"({approach.duration_s + sweep.duration_s + back.duration_s:.0f} s); GE clip {clip_s:.0f} s.", "go")
        offsets = [os.path.basename(imaging.measure_clock_offset(s.save_dir, imager["capture_host"]))]
        rf.set_json("clock_offset_files", offsets)
        for name, tr in (("approach", approach), ("sweep", sweep), ("return", back)):
            rf.phase(name, name, tr, s.arm.frames.tcp_from_array(tr.p, tr.R))
            if name == "sweep":
                handle = imaging.start_remote_clip(f"{s.site}_scan{label}_a{int(round(angle_deg)):03d}", angle_deg, clip_s)
                t_call = time.perf_counter()
            res = s.arm.run(tr)
            rf.set_phase_json(name, "stream_result", res)
            if name == "sweep":
                info = imaging.wait_remote_clip(handle, timeout_s=clip_s + clip_start_latency_s + 120.0)
                info["local_folder"] = imaging.fetch_clip(info, s.save_dir)
                rf.set_json("clip", info)
                offsets.append(os.path.basename(imaging.measure_clock_offset(s.save_dir, imager["capture_host"])))
                rf.set_json("clock_offset_files", offsets)
                m0 = res["t_first"] + pre_s
                _clip_report(t_call, clip_start_latency_s, clip_s, (m0 - lead_s, m0 + move.duration_s + tail_s), info)
        aborted, reason = False, ""
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        s.arm.halt()
        raise
    finally:
        _close_arm_run(s, rf, aborted, reason)
    return rf.path
