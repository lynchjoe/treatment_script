"""Frames, poses, trajectories, envelope validation and the runtime motion fence.

Frames (all right-handed, metres, radians):

- B: robot base. armctl reports and accepts INSTALLED-TCP poses in B as
  (x, y, z, rx, ry, rz), rotation vector in UR convention (AC core/types.py:31-82).
- T: the installed TCP. P: the phantom point, a point inside the phantom placed at the
  array focus. T_TP (translation + rotation) comes from calibration.json and is applied
  here only; nothing on the pendant changes (decisions "Physical setup").
- A: the array frame = the liverArrayConfig.csv element frame (elements at z < 0,
  radius 0.142 m about the origin). Its origin is the phantom point at the taught home
  pose and its axes are the taught array axes (R_BA, columns = array x, y, z in B).
  +z is the acoustic axis pointing away from the array.

A phantom state is (p, R): p = phantom-point position in A; R = rotation of the phantom
relative to its home orientation, expressed in A. A point fixed in the phantom at
home-array position q is at ``R @ q + p``. Home is (0, I).

Trajectories are phantom states sampled at the RTDE rate (125 Hz). They are converted to
installed-TCP poses only when streamed. armctl has no envelope of its own and the
sukesChip envelope hook does not see armctl calls, so :func:`validate_trajectory` (before
anything is sent) and :class:`RuntimeFence` (on every measured packet) are the only
motion guards.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from . import config as C

STEP_MARGIN = 1.5  # validated per-step motion <= ServoGuard step limit / this


class EnvelopeError(ValueError):
    """A trajectory or a pose is outside the session envelope; nothing was sent."""


class FenceViolation(RuntimeError):
    """A measured or commanded pose left the envelope during motion."""


# ---- rotations / poses ------------------------------------------------------------
def rotvec_to_R(rv: np.ndarray) -> np.ndarray:
    """Rotation vector(s) -> matrix(es).

    :param rv: rotation vectors
    :type rv: ndarray (..., 3), rad
    :returns: rotation matrices
    :rtype: ndarray (..., 3, 3)
    """
    rv = np.asarray(rv, dtype=float)
    return Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(rv.shape[:-1] + (3, 3))


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Matrix(es) -> rotation vector(s), angle in [0, pi].

    :param R: rotation matrices
    :type R: ndarray (..., 3, 3)
    :returns: rotation vectors
    :rtype: ndarray (..., 3), rad
    """
    R = np.asarray(R, dtype=float)
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def rot_angle(R: np.ndarray) -> np.ndarray:
    """Rotation angle of matrix(es); atan2 form, exact for small angles.

    :param R: rotation matrices
    :type R: ndarray (..., 3, 3)
    :returns: angles
    :rtype: ndarray (...), rad in [0, pi]
    """
    R = np.asarray(R, dtype=float)
    s = 0.5 * np.linalg.norm(np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                                       R[..., 1, 0] - R[..., 0, 1]], axis=-1), axis=-1)
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0)
    return np.arctan2(s, c)


def axis_angle_R(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotation(s) by ``angle`` about a fixed unit ``axis``.

    :param axis: rotation axis (normalised here)
    :type axis: ndarray (3,)
    :param angle: angle(s)
    :type angle: float or ndarray (n,), rad
    :returns: rotation matrices
    :rtype: ndarray (3, 3) or (n, 3, 3)
    """
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    a = np.asarray(angle, dtype=float)
    return rotvec_to_R(a[..., None] * k)


def pose_to_T(pose: np.ndarray) -> np.ndarray:
    """(x, y, z, rx, ry, rz) -> homogeneous transform(s).

    :param pose: UR pose(s)
    :type pose: ndarray (..., 6), m and rad
    :returns: transforms
    :rtype: ndarray (..., 4, 4)
    """
    pose = np.asarray(pose, dtype=float)
    T = np.zeros(pose.shape[:-1] + (4, 4))
    T[..., :3, :3] = rotvec_to_R(pose[..., 3:])
    T[..., :3, 3] = pose[..., :3]
    T[..., 3, 3] = 1.0
    return T


def T_to_pose(T: np.ndarray) -> np.ndarray:
    """Homogeneous transform(s) -> (x, y, z, rx, ry, rz).

    :param T: transforms
    :type T: ndarray (..., 4, 4)
    :returns: UR pose(s)
    :rtype: ndarray (..., 6)
    """
    T = np.asarray(T, dtype=float)
    return np.concatenate([T[..., :3, 3], R_to_rotvec(T[..., :3, :3])], axis=-1)


def T_inv(T: np.ndarray) -> np.ndarray:
    """Inverse of rigid transform(s).

    :param T: transforms
    :type T: ndarray (..., 4, 4)
    :returns: inverses
    :rtype: ndarray (..., 4, 4)
    """
    T = np.asarray(T, dtype=float)
    Ri = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Ri
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Ri, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def rotate_about_point(p: np.ndarray, R: np.ndarray, Rd: np.ndarray, c: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Apply rotation ``Rd`` about point ``c`` (both in A) to phantom state(s).

    :param p: phantom-point position(s)
    :type p: ndarray (..., 3), m
    :param R: phantom rotation(s) relative to home
    :type R: ndarray (..., 3, 3)
    :param Rd: rotation(s) to apply
    :type Rd: ndarray (..., 3, 3)
    :param c: centre of rotation in A
    :type c: ndarray (3,), m
    :returns: (p', R')
    :rtype: tuple of ndarray
    """
    p2 = c + np.einsum("...ij,...j->...i", Rd, np.asarray(p) - c)
    return p2, Rd @ R


# ---- envelope -------------------------------------------------------------------------
@dataclass(frozen=True)
class Envelope:
    """User-stated motion envelope, about home, in the array frame (calibration.json).

    Speeds and accelerations are of the phantom point; the TCP speed is checked
    separately against armctl's ServoLimits.
    """
    max_excursion_m: tuple[float, float, float]   # |p . e_k| per array axis
    max_radius_m: float                           # |p|
    max_rotation_rad: float                       # angle of R
    max_speed_m_s: float
    max_ang_speed_rad_s: float
    max_accel_m_s2: float
    max_ang_accel_rad_s2: float
    max_tcp_excursion_m: float                    # installed-TCP distance from home TCP
    fence_margin_m: float                         # runtime fence slack on measured poses
    fence_margin_rad: float
    max_tracking_error_m: float                   # |measured - commanded| phantom point, runtime
    clearance_m: float | None = None              # phantom-to-array gap at home along -z; the phantom point
                                                  # may not go below z = -(clearance_m - CLEARANCE_MARGIN_M)
    phantom_corners_m: tuple | None = None        # 8 corner offsets (A at home, re the phantom point), from the
                                                  # calibration's phantom_corners_m: clearance then applies to the
                                                  # nearest corner, not the point (None: point only, by-eye check)

    def min_z_m(self) -> float:
        """:returns: lowest allowed phantom-point z (toward the array), m; -inf without clearance
        :rtype: float
        """
        return -np.inf if self.clearance_m is None else -(self.clearance_m - C.CLEARANCE_MARGIN_M)

    def toward_array_limit_m(self) -> float:
        """:returns: largest allowed displacement toward the array (-z) of the phantom point or, with
            ``phantom_corners_m``, of its nearest corner: min(max_excursion z, clearance - margin), m
        :rtype: float
        """
        return min(self.max_excursion_m[2], -self.min_z_m())

    def corner_approach_m(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """How far the phantom has moved toward the array (-z), per state: of its NEAREST corner
        when ``phantom_corners_m`` is known (the face nearest the array at home), else of the point.

        :param p: positions, (n, 3) or (3,) m
        :type p: ndarray
        :param R: rotations, (n, 3, 3) or (3, 3)
        :type R: ndarray
        :returns: approach, (n,) or scalar m (positive = toward the array)
        :rtype: ndarray
        """
        p = np.asarray(p, float)
        if self.phantom_corners_m is None:
            return -p[..., 2]
        c = np.asarray(self.phantom_corners_m, float)                          # (8, 3), A at home, re phantom point
        z = np.einsum("...j,kj->...k", np.asarray(R)[..., 2, :], c) + p[..., 2:3]   # corner z now, (..., 8)
        zmin_home = c[:, 2].min()                                                  # face toward the array at home
        return zmin_home - z.min(axis=-1)

    @classmethod
    def from_dict(cls, d: dict) -> "Envelope":
        """Build from the calibration dict, refusing unknown or missing keys.

        :param d: envelope section of calibration.json
        :type d: dict
        :returns: envelope
        :rtype: Envelope
        """
        names = {f.name for f in dataclasses.fields(cls)}
        need = names - {"clearance_m", "phantom_corners_m"}
        if not need <= set(d) or set(d) - names:
            raise ValueError(f"envelope keys {sorted((need - set(d)) | (set(d) - names))} missing or unknown")
        kw = dict(d)
        kw["max_excursion_m"] = tuple(float(v) for v in d["max_excursion_m"])
        kw = {k: (v if k in ("max_excursion_m", "phantom_corners_m") or v is None else float(v)) for k, v in kw.items()}
        if kw.get("phantom_corners_m") is not None:
            kw["phantom_corners_m"] = tuple(tuple(float(x) for x in c) for c in kw["phantom_corners_m"])
        return cls(**kw)

    def to_dict(self) -> dict:
        """:returns: JSON-ready dict
        :rtype: dict
        """
        d = dataclasses.asdict(self)
        d["max_excursion_m"] = list(self.max_excursion_m)
        d.pop("phantom_corners_m")             # stored at the calibration's top level, not in the envelope
        return d


# ---- frames ---------------------------------------------------------------------------
class Frames:
    """Conversions between installed-TCP poses in B and phantom states in A.

    :param R_BA: array axes in the base frame (columns = A x, y, z)
    :type R_BA: ndarray (3, 3)
    :param p_BA: array-frame origin (phantom point at home) in B
    :type p_BA: ndarray (3,), m
    :param T_TP: installed TCP -> phantom point
    :type T_TP: ndarray (4, 4)
    :param home_tcp: installed-TCP pose at home
    :type home_tcp: ndarray (6,)
    """

    def __init__(self, R_BA: np.ndarray, p_BA: np.ndarray, T_TP: np.ndarray,
                 home_tcp: np.ndarray) -> None:
        self.R_BA = np.asarray(R_BA, dtype=float)
        self.p_BA = np.asarray(p_BA, dtype=float)
        self.T_TP = np.asarray(T_TP, dtype=float)
        self.T_PT = T_inv(self.T_TP)
        self.home_tcp = np.asarray(home_tcp, dtype=float)
        T_BP0 = pose_to_T(self.home_tcp) @ self.T_TP
        self.R_BP0 = T_BP0[:3, :3]
        # Rotation of a phantom state, expressed in B, acting before R_BP0: R_BP = R_BA R R_BA^T R_BP0.
        self._home_pp_err = float(np.linalg.norm(T_BP0[:3, 3] - self.p_BA))

    @classmethod
    def from_calibration(cls, cal: dict) -> "Frames":
        """:param cal: validated calibration dict (calibration.load)
        :type cal: dict
        :returns: frames
        :rtype: Frames
        """
        tp = cal["tcp_to_phantom_point"]
        T_TP = np.eye(4)
        T_TP[:3, :3] = rotvec_to_R(np.asarray(tp["rotvec_rad"], float))
        T_TP[:3, 3] = np.asarray(tp["translation_m"], float)
        return cls(np.asarray(cal["R_BA"], float), np.asarray(cal["array_origin_in_base_m"], float),
                   T_TP, np.asarray(cal["home_tcp_pose"], float))

    def tcp_to_pp(self, tcp: np.ndarray) -> np.ndarray:
        """Installed-TCP pose(s) -> phantom-point transform(s) in B.

        :param tcp: TCP pose(s)
        :type tcp: ndarray (..., 6)
        :returns: T_BP
        :rtype: ndarray (..., 4, 4)
        """
        return pose_to_T(tcp) @ self.T_TP

    def array_from_tcp(self, tcp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Installed-TCP pose(s) -> phantom state(s) (p, R) in A.

        :param tcp: TCP pose(s)
        :type tcp: ndarray (..., 6)
        :returns: (p (..., 3) m, R (..., 3, 3))
        :rtype: tuple of ndarray
        """
        T_BP = self.tcp_to_pp(tcp)
        p = np.einsum("ji,...j->...i", self.R_BA, T_BP[..., :3, 3] - self.p_BA)
        R = self.R_BA.T @ T_BP[..., :3, :3] @ self.R_BP0.T @ self.R_BA
        return p, R

    def tcp_from_array(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Phantom state(s) in A -> installed-TCP pose(s) to command.

        :param p: phantom-point position(s)
        :type p: ndarray (..., 3), m
        :param R: phantom rotation(s) relative to home
        :type R: ndarray (..., 3, 3)
        :returns: TCP pose(s)
        :rtype: ndarray (..., 6)
        """
        p = np.asarray(p, dtype=float)
        T_BP = np.zeros(p.shape[:-1] + (4, 4))
        T_BP[..., :3, :3] = self.R_BA @ R @ self.R_BA.T @ self.R_BP0
        T_BP[..., :3, 3] = self.p_BA + np.einsum("ij,...j->...i", self.R_BA, p)
        T_BP[..., 3, 3] = 1.0
        return T_to_pose(T_BP @ self.T_PT)


# ---- smooth profiles ------------------------------------------------------------------
def smooth_ramp(dist: float, v_max: float, a_max: float, dt: float) -> np.ndarray:
    """Rest-to-rest 1-D profile from 0 to ``dist`` with raised-cosine acceleration.

    Velocity rises as v(1 - cos(pi t / Ta))/2 with Ta = pi v / (2 a_max), so the peak
    acceleration is a_max and acceleration is continuous; cruise at v_max if there is
    room, else v is lowered to sqrt(2 a_max d / pi). The last sample is exactly ``dist``.

    :param dist: signed distance or angle
    :type dist: float, m or rad
    :param v_max: peak speed
    :type v_max: float > 0
    :param a_max: peak acceleration
    :type a_max: float > 0
    :param dt: sample period
    :type dt: float, s
    :returns: positions at 0, dt, 2 dt, ...
    :rtype: ndarray (n,)
    """
    d = abs(float(dist))
    if d == 0.0:
        return np.zeros(1)
    v = min(v_max, np.sqrt(2.0 * a_max * d / np.pi))
    Ta = np.pi * v / (2.0 * a_max)
    Tc = max(d - v * Ta, 0.0) / v
    T = 2.0 * Ta + Tc
    t = np.arange(0.0, T + dt, dt)
    t = np.minimum(t, T)
    x = np.empty_like(t)
    m1 = t <= Ta
    m3 = t >= Ta + Tc
    m2 = ~(m1 | m3)
    x[m1] = 0.5 * v * (t[m1] - Ta / np.pi * np.sin(np.pi * t[m1] / Ta))
    x[m2] = 0.5 * v * Ta + v * (t[m2] - Ta)
    td = T - t[m3]
    x[m3] = d - 0.5 * v * (td - Ta / np.pi * np.sin(np.pi * td / Ta))
    x[-1] = d
    return np.sign(dist) * x


# ---- trajectories -----------------------------------------------------------------
MARK_HOLD = 0
MARK_MOVE = 1


@dataclass
class Trajectory:
    """Phantom states sampled at ``rate_hz``; sample i is at ``i / rate_hz`` s.

    :ivar p: phantom-point positions in A, (n, 3) m
    :ivar R: phantom rotations relative to home in A, (n, 3, 3)
    :ivar mark: per-sample MARK_HOLD / MARK_MOVE, (n,) uint8
    :ivar rate_hz: sample rate, Hz
    :ivar meta: generator parameters, JSON-able
    """
    p: np.ndarray
    R: np.ndarray
    mark: np.ndarray
    rate_hz: float = C.RTDE_RATE_HZ
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.p)

    @property
    def t(self) -> np.ndarray:
        """:returns: sample times from the first sample, (n,) s
        :rtype: ndarray
        """
        return np.arange(len(self.p)) / self.rate_hz

    @property
    def duration_s(self) -> float:
        """:returns: time of the last sample, s
        :rtype: float
        """
        return (len(self.p) - 1) / self.rate_hz

    @property
    def rotvec(self) -> np.ndarray:
        """:returns: rotation vectors of R, (n, 3) rad
        :rtype: ndarray
        """
        return R_to_rotvec(self.R)

    def end(self) -> tuple[np.ndarray, np.ndarray]:
        """:returns: last state (p (3,), R (3, 3))
        :rtype: tuple
        """
        return self.p[-1].copy(), self.R[-1].copy()

    def then(self, other: "Trajectory") -> "Trajectory":
        """Concatenate; ``other`` must start where this ends (its first sample is dropped).

        :param other: next piece
        :type other: Trajectory
        :returns: joined trajectory
        :rtype: Trajectory
        """
        if other.rate_hz != self.rate_hz:
            raise ValueError("rate mismatch")
        if (np.linalg.norm(other.p[0] - self.p[-1]) > 1e-9
                or rot_angle(other.R[0].T @ self.R[-1]) > 1e-9):
            raise ValueError("pieces are not continuous")
        meta = dict(self.meta)
        meta.setdefault("pieces", [])
        meta["pieces"] = list(meta["pieces"]) + [other.meta]
        return Trajectory(np.concatenate([self.p, other.p[1:]]), np.concatenate([self.R, other.R[1:]]),
                          np.concatenate([self.mark, other.mark[1:]]), self.rate_hz, meta)


def hold(p: np.ndarray, R: np.ndarray, duration_s: float, rate_hz: float = C.RTDE_RATE_HZ
         ) -> Trajectory:
    """Constant state for ``duration_s`` (inclusive end sample).

    :param p: position, (3,) m
    :type p: ndarray
    :param R: rotation, (3, 3)
    :type R: ndarray
    :param duration_s: hold time
    :type duration_s: float, s
    :param rate_hz: sample rate
    :type rate_hz: float, Hz
    :returns: trajectory
    :rtype: Trajectory
    """
    n = max(int(round(duration_s * rate_hz)) + 1, 2)  # >= 2 so a trajectory always starts/ends at rest
    return Trajectory(np.repeat(np.asarray(p, float)[None], n, 0), np.repeat(np.asarray(R, float)[None], n, 0),
                      np.full(n, MARK_HOLD, np.uint8), rate_hz, {"kind": "hold", "duration_s": duration_s})


def move_linear(p0: np.ndarray, R0: np.ndarray, p1: np.ndarray, v_max: float, a_max: float,
                rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Straight-line translation p0 -> p1 at fixed orientation, smooth rest to rest.

    :param p0: start position, (3,) m
    :type p0: ndarray
    :param R0: orientation held, (3, 3)
    :type R0: ndarray
    :param p1: end position, (3,) m
    :type p1: ndarray
    :param v_max: peak speed, m/s
    :type v_max: float
    :param a_max: peak acceleration, m/s^2
    :type a_max: float
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory
    :rtype: Trajectory
    """
    p0 = np.asarray(p0, float)
    d = np.asarray(p1, float) - p0
    L = float(np.linalg.norm(d))
    s = smooth_ramp(L, v_max, a_max, 1.0 / rate_hz)
    u = d / L if L > 0 else np.zeros(3)
    p = p0 + s[:, None] * u
    return Trajectory(p, np.repeat(np.asarray(R0, float)[None], len(s), 0), np.full(len(s), MARK_MOVE, np.uint8),
                      rate_hz, {"kind": "move_linear", "to": np.asarray(p1).tolist(), "v_max": v_max})


def rotate(p0: np.ndarray, R0: np.ndarray, axis: np.ndarray, angle: float, center: np.ndarray,
           w_max: float, alpha_max: float, rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Rotation by ``angle`` about an A-frame ``axis`` through ``center``, smooth rest to rest.

    With ``center`` = the phantom point this is a pivot: p stays fixed.

    :param p0: start position, (3,) m
    :type p0: ndarray
    :param R0: start rotation, (3, 3)
    :type R0: ndarray
    :param axis: rotation axis in A, (3,)
    :type axis: ndarray
    :param angle: signed angle, rad
    :type angle: float
    :param center: point on the axis in A, (3,) m
    :type center: ndarray
    :param w_max: peak angular speed, rad/s
    :type w_max: float
    :param alpha_max: peak angular acceleration, rad/s^2
    :type alpha_max: float
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory
    :rtype: Trajectory
    """
    th = smooth_ramp(angle, w_max, alpha_max, 1.0 / rate_hz)
    Rd = axis_angle_R(axis, th)
    p, R = rotate_about_point(np.broadcast_to(np.asarray(p0, float), (len(th), 3)),
                              np.broadcast_to(np.asarray(R0, float), (len(th), 3, 3)), Rd,
                              np.asarray(center, float))
    return Trajectory(np.array(p), np.array(R), np.full(len(th), MARK_MOVE, np.uint8), rate_hz,
                      {"kind": "rotate", "axis": np.asarray(axis).tolist(), "angle_rad": angle,
                       "center": np.asarray(center).tolist()})


def excursion(axis: np.ndarray, dist_m: float = C.EXCURSION_M, speed_m_s: float = C.EXCURSION_SPEED_M_S,
              accel_m_s2: float = C.MOVE_ACCEL_M_S2, hold_s: float = C.HOLD_S, repeats: int = C.N_REPEATS,
              rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Home -> +dist along an array axis -> home, ``repeats`` times, holding at home before,
    between and after.

    :param axis: direction in A, (3,)
    :type axis: ndarray
    :param dist_m: excursion, m
    :type dist_m: float
    :param speed_m_s: cruise speed, m/s
    :type speed_m_s: float
    :param accel_m_s2: peak acceleration, m/s^2
    :type accel_m_s2: float
    :param hold_s: hold at home, s
    :type hold_s: float
    :param repeats: number of excursions
    :type repeats: int
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory starting and ending at home
    :rtype: Trajectory
    """
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    z, I = np.zeros(3), np.eye(3)
    tr = hold(z, I, hold_s, rate_hz)
    for _ in range(repeats):
        tr = tr.then(move_linear(z, I, dist_m * u, speed_m_s, accel_m_s2, rate_hz))
        tr = tr.then(move_linear(dist_m * u, I, z, speed_m_s, accel_m_s2, rate_hz))
        tr = tr.then(hold(z, I, hold_s, rate_hz))
    tr.meta.update(kind="excursion", axis=u.tolist(), dist_m=dist_m, speed_m_s=speed_m_s, repeats=repeats)
    return tr


def rotation_excursion(axis: np.ndarray = (0, 0, 1), angle_rad: float = C.ROT_EXCURSION_RAD,
                       w_max: float = C.ROT_SPEED_RAD_S, alpha_max: float = C.ROT_ACCEL_RAD_S2,
                       hold_s: float = C.HOLD_S, repeats: int = C.N_REPEATS,
                       rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Rotate about an A-frame axis through the phantom point and back, ``repeats`` times.

    Default axis is the acoustic axis (A z).

    :param axis: rotation axis in A, (3,)
    :type axis: ndarray
    :param angle_rad: amplitude, rad
    :type angle_rad: float
    :param w_max: peak angular speed, rad/s
    :type w_max: float
    :param alpha_max: peak angular acceleration, rad/s^2
    :type alpha_max: float
    :param hold_s: hold at home, s
    :type hold_s: float
    :param repeats: number of excursions
    :type repeats: int
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory
    :rtype: Trajectory
    """
    z, I = np.zeros(3), np.eye(3)
    tr = hold(z, I, hold_s, rate_hz)
    for _ in range(repeats):
        out = rotate(z, I, axis, angle_rad, z, w_max, alpha_max, rate_hz)
        tr = tr.then(out)
        tr = tr.then(rotate(*out.end(), axis, -angle_rad, z, w_max, alpha_max, rate_hz))
        tr = tr.then(hold(z, I, hold_s, rate_hz))
    tr.meta.update(kind="rotation_excursion", axis=list(map(float, axis)), angle_rad=angle_rad, repeats=repeats)
    return tr


def staircase(axis: np.ndarray, levels_m: np.ndarray = C.STAIR_LEVELS_M, hold_s: float = C.STAIR_HOLD_S,
              speed_m_s: float = C.STAIR_SPEED_M_S, accel_m_s2: float = C.MOVE_ACCEL_M_S2,
              rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Visit offsets ``levels_m`` along an axis in order with holds, then return home.

    :param axis: direction in A, (3,)
    :type axis: ndarray
    :param levels_m: offsets from home visited in order, (k,) m
    :type levels_m: ndarray
    :param hold_s: hold at each level and at home, s
    :type hold_s: float
    :param speed_m_s: step speed, m/s
    :type speed_m_s: float
    :param accel_m_s2: peak acceleration, m/s^2
    :type accel_m_s2: float
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory
    :rtype: Trajectory
    """
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    I = np.eye(3)
    cur = np.zeros(3)
    tr = hold(cur, I, hold_s, rate_hz)
    for lv in list(levels_m) + [0.0]:
        nxt = float(lv) * u
        tr = tr.then(move_linear(cur, I, nxt, speed_m_s, accel_m_s2, rate_hz)).then(hold(nxt, I, hold_s, rate_hz))
        cur = nxt
    tr.meta.update(kind="staircase", axis=u.tolist(), levels_m=list(map(float, levels_m)))
    return tr


def tilted_ellipse(u1: np.ndarray, u2: np.ndarray, a_m: float = C.ELLIPSE_A_M, b_m: float = C.ELLIPSE_B_M,
                   period_s: float = C.ELLIPSE_PERIOD_S, dwell_frac: float = C.ELLIPSE_DWELL_FRAC,
                   n_cycles: int = 10, rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Closed elliptical loop with a dwell at end-exhale (home), respiration-like timing.

    p(phi) = a u1 (1 - cos phi) + b u2 sin phi, so home is the end-exhale point and the
    peak-to-peak excursion along u1 is 2a. Each cycle holds for ``dwell_frac * period_s``
    then traverses phi = pi (1 - cos(pi s)), s in [0, 1], which starts and ends at rest.
    The plane's tilt is set by u1, u2 (A frame; u2 is orthogonalised against u1).

    :param u1: major-axis direction in A, (3,)
    :type u1: ndarray
    :param u2: minor-axis direction in A, (3,)
    :type u2: ndarray
    :param a_m: major semi-axis, m
    :type a_m: float
    :param b_m: minor semi-axis, m
    :type b_m: float
    :param period_s: cycle period, s
    :type period_s: float
    :param dwell_frac: fraction of the period held at home
    :type dwell_frac: float in [0, 1)
    :param n_cycles: cycles
    :type n_cycles: int
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory starting and ending at home
    :rtype: Trajectory
    """
    e1 = np.asarray(u1, float) / np.linalg.norm(u1)
    e2 = np.asarray(u2, float) - np.dot(u2, e1) * e1
    e2 /= np.linalg.norm(e2)
    I, z = np.eye(3), np.zeros(3)
    n_move = int(round(period_s * (1.0 - dwell_frac) * rate_hz))
    s = np.arange(n_move + 1) / n_move
    phi = np.pi * (1.0 - np.cos(np.pi * s))
    loop = a_m * (1.0 - np.cos(phi))[:, None] * e1 + b_m * np.sin(phi)[:, None] * e2
    loop[-1] = 0.0
    piece = Trajectory(loop, np.repeat(I[None], len(loop), 0), np.full(len(loop), MARK_MOVE, np.uint8), rate_hz,
                       {"kind": "ellipse_cycle"})
    tr = hold(z, I, period_s * dwell_frac, rate_hz)
    for k in range(n_cycles):
        tr = tr.then(piece)
        tr = tr.then(hold(z, I, period_s * dwell_frac, rate_hz))
    tr.meta = {"kind": "tilted_ellipse", "u1": e1.tolist(), "u2": e2.tolist(), "a_m": a_m, "b_m": b_m,
               "period_s": period_s, "dwell_frac": dwell_frac, "n_cycles": n_cycles}
    return tr


def ellipse_loop(A_m: np.ndarray, B_m: np.ndarray, period_s: float, dwell_frac: float, n_cycles: int,
                 rate_hz: float = C.RTDE_RATE_HZ, amp_scales=None, period_scales=None) -> Trajectory:
    """Closed loop p(phi) = A (1 - cos phi) + B sin phi with the timing of ``tilted_ellipse``.

    The general form of tilted_ellipse: A and B need not be orthogonal, so any same-frequency
    per-axis sinusoids that start at home (d_i = c_i (1 - cos phi) + s_i sin phi) are expressible.
    Dwell of ``dwell_frac * period_s`` at home, then per cycle phi = pi (1 - cos(pi s)), s in [0, 1]
    (rest at both ends), then the dwell again. B = 0 is a straight line out and back. Cycle k may
    be scaled: every displacement by amp_scales[k] (still starts and ends at home) and its whole
    period, motion and following dwell alike, by period_scales[k]; the lead-in dwell stays nominal.
    Scales of exactly 1.0 give the unscaled samples bit for bit.

    :param A_m: (1 - cos phi) coefficient in A, (3,) m (p(pi) = 2 A)
    :type A_m: ndarray
    :param B_m: sin phi coefficient in A, (3,) m
    :type B_m: ndarray
    :param period_s: nominal cycle period (motion + dwell), s
    :type period_s: float
    :param dwell_frac: fraction of the period held at home
    :type dwell_frac: float in [0, 1)
    :param n_cycles: cycles
    :type n_cycles: int
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :param amp_scales: per-cycle displacement scale, (n_cycles,); None = all 1
    :type amp_scales: sequence of float or None
    :param period_scales: per-cycle period scale, (n_cycles,); None = all 1
    :type period_scales: sequence of float or None
    :returns: trajectory starting and ending at rest at home; meta["n_move"], meta["n_dwell"] = nominal
        samples per motion part and per dwell after joining (the lead-in dwell is n_dwell),
        meta["n_move_k"], meta["n_dwell_k"] = the same per cycle
    :rtype: Trajectory
    :raises ValueError: a motion part shorter than 2 samples, or scales of the wrong length
    """
    A, B = np.asarray(A_m, float), np.asarray(B_m, float)
    I, z = np.eye(3), np.zeros(3)
    amp = np.ones(n_cycles) if amp_scales is None else np.asarray(amp_scales, float)       # (n_cycles,)
    per = np.ones(n_cycles) if period_scales is None else np.asarray(period_scales, float)  # (n_cycles,)
    if amp.shape != (n_cycles,) or per.shape != (n_cycles,):
        raise ValueError(f"amp_scales and period_scales need {n_cycles} values")

    def cycle(Tk: float, ak: float) -> tuple[Trajectory, Trajectory]:
        n_move = int(round(Tk * (1.0 - dwell_frac) * rate_hz))
        if n_move < 2:
            raise ValueError(f"motion part {Tk * (1 - dwell_frac):.4f} s is under 2 samples at {rate_hz:g} Hz")
        s = np.arange(n_move + 1) / n_move
        phi = np.pi * (1.0 - np.cos(np.pi * s))
        loop = (1.0 - np.cos(phi))[:, None] * A + np.sin(phi)[:, None] * B  # (n_move + 1, 3) m
        loop[-1] = 0.0
        loop = loop * ak
        piece = Trajectory(loop, np.repeat(I[None], len(loop), 0), np.full(len(loop), MARK_MOVE, np.uint8), rate_hz,
                           {"kind": "ellipse_loop_cycle"})
        return piece, hold(z, I, Tk * dwell_frac, rate_hz)

    nom_piece, dwell = cycle(period_s, 1.0)
    tr, n_move_k, n_dwell_k = dwell, [], []
    for k in range(n_cycles):
        piece, dk = cycle(period_s * per[k], amp[k])
        tr = tr.then(piece).then(dk)
        n_move_k.append(len(piece) - 1)
        n_dwell_k.append(len(dk) - 1)
    tr.meta = {"kind": "ellipse_loop", "A_m": A.tolist(), "B_m": B.tolist(), "period_s": period_s,
               "dwell_frac": dwell_frac, "n_cycles": n_cycles, "n_move": len(nom_piece) - 1,
               "n_dwell": len(dwell) - 1, "n_move_k": n_move_k, "n_dwell_k": n_dwell_k,
               "amp_scales": amp.tolist(), "period_scales": per.tolist()}
    return tr


def cone_frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cone axis and the azimuth reference of ``cone_pivot``: a = unit axis, e1 = A z orthogonalised
    against a (A x when a is within 1e-6 rad of A z), e2 = a x e1.

    :param axis: cone axis in A, (3,), any length > 0
    :type axis: ndarray
    :returns: (a, e1, e2), unit vectors (3,)
    :rtype: tuple of ndarray
    :raises ValueError: zero or non-finite axis
    """
    a = np.asarray(axis, float)
    n = float(np.linalg.norm(a))
    if not np.isfinite(n) or n == 0.0:
        raise ValueError(f"cone axis must be a finite non-zero vector, got {axis!r}")
    a = a / n
    ref = np.array([0.0, 0.0, 1.0]) if np.linalg.norm(np.cross(a, [0.0, 0.0, 1.0])) > 1e-6 else np.array([1.0, 0.0, 0.0])
    e1 = ref - np.dot(ref, a) * a
    e1 /= np.linalg.norm(e1)
    return a, e1, np.cross(a, e1)


def cone_pivot(axis: np.ndarray, half_angle_rad: float, period_s: float, revs: int, ramp_s: float,
               direction: int = 1, rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Pivot about the phantom point so that the body axis ``axis`` sweeps a cone about its home direction.

    R(t) = rotation by theta(t) about u(phi) = a x l(phi), l(phi) = cos(phi) e1 + sin(phi) e2 (cone_frame),
    so R a = cos(theta) a + sin(theta) l: the axis leans by theta toward azimuth phi. u is perpendicular to
    a, so there is no twist about a (swing only; rotvec . a = 0 exactly). p stays 0 (rotation about the
    phantom point). phi advances at the constant rate direction 2 pi / period from the first motion sample
    (phi = 0 there) to the last; theta = half_angle (s - sin(2 pi s) / (2 pi)) over the ramp out
    (s = 0..1), half_angle for ``revs`` revolutions, then the mirror image (spiral in). theta' and theta''
    are zero at both ends of each ramp, so angular velocity and acceleration are continuous and the path
    starts and ends at rest (one repeated home sample at each end, as validate_trajectory requires).

    Per sample: tilt = |rotvec| and lean = (rotvec / tilt) x a, azimuth = atan2(lean . e2, lean . e1); or
    exactly from the meta alone with cone_angles (phi unwrapped, defined also where tilt = 0).

    :param axis: cone axis in A (body axis at home), (3,)
    :type axis: ndarray
    :param half_angle_rad: cone half-angle (tilt at full lean), rad > 0
    :type half_angle_rad: float
    :param period_s: s per azimuth revolution (rounded to whole samples)
    :type period_s: float
    :param revs: revolutions at the full half-angle
    :type revs: int >= 1
    :param ramp_s: spiral-out time (and spiral-in time), s (rounded to whole samples)
    :type ramp_s: float
    :param direction: +1 or -1, sense of phi about a (right hand)
    :type direction: int
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory; meta: kind "cone_pivot", axis, e1, e2, half_angle_rad, period_s, revs, ramp_s,
        direction, azimuth_rate_rad_s, n_ramp, n_rev, i_motion0, i_motion1, segments (ramp_out, rev_NN,
        ramp_in with i0 / i1 / t0_s / t1_s), duration_s
    :rtype: Trajectory
    :raises ValueError: non-positive angle, period or ramp, revs < 1, direction not +-1, ramp or period
        under 2 samples
    """
    a, e1, e2 = cone_frame(axis)
    n_ramp, n_rev = int(round(ramp_s * rate_hz)), int(round(period_s * rate_hz))
    if half_angle_rad <= 0 or revs < 1 or direction not in (1, -1) or n_ramp < 2 or n_rev < 2:
        raise ValueError(f"cone needs half-angle > 0, revs >= 1, direction +-1, ramp and period >= 2 samples "
                         f"(got {half_angle_rad}, {revs}, {direction}, {n_ramp}, {n_rev})")
    n_mot = 2 * n_ramp + revs * n_rev
    i = np.arange(n_mot + 1)                                                   # (n_mot + 1,) motion samples
    s_out = np.clip(i / n_ramp, 0.0, 1.0)
    s_in = np.clip((n_mot - i) / n_ramp, 0.0, 1.0)
    prof = lambda x: x - np.sin(2 * np.pi * x) / (2 * np.pi)                   # noqa: E731
    theta = half_angle_rad * np.minimum(prof(s_out), prof(s_in))               # (n_mot + 1,) rad
    theta[[0, -1]] = 0.0
    phi = direction * 2 * np.pi * i / n_rev                                    # (n_mot + 1,) rad
    lean = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2              # (n_mot + 1, 3)
    rv = theta[:, None] * np.cross(a, lean)                                    # (n_mot + 1, 3) rad
    R = rotvec_to_R(rv)
    R[[0, -1]] = np.eye(3)
    motion = Trajectory(np.zeros((n_mot + 1, 3)), R, np.full(n_mot + 1, MARK_MOVE, np.uint8), rate_hz,
                        {"kind": "cone_motion"})
    tr = hold(np.zeros(3), np.eye(3), 0.0, rate_hz).then(motion)              # one repeated sample: starts at rest
    tr = tr.then(hold(np.zeros(3), np.eye(3), 0.0, rate_hz))                  # ends at rest
    i0 = 1                                                                     # first motion sample (phi = 0)
    bounds = [("ramp_out", "ramp_out", None, 0, n_ramp)]
    bounds += [(f"rev_{k:02d}", "rev", k, n_ramp + (k - 1) * n_rev, n_ramp + k * n_rev) for k in range(1, revs + 1)]
    bounds.append(("ramp_in", "ramp_in", None, n_mot - n_ramp, n_mot))
    segments = [{"label": lab, "kind": kind, "rev": k, "i0": i0 + j0, "i1": i0 + j1, "t0_s": (i0 + j0) / rate_hz,
                 "t1_s": (i0 + j1) / rate_hz} for lab, kind, k, j0, j1 in bounds]
    tr.meta = {"kind": "cone_pivot", "axis": a.tolist(), "e1": e1.tolist(), "e2": e2.tolist(),
               "half_angle_rad": float(half_angle_rad), "period_s": n_rev / rate_hz, "revs": int(revs),
               "ramp_s": n_ramp / rate_hz, "direction": int(direction),
               "azimuth_rate_rad_s": direction * 2 * np.pi * rate_hz / n_rev, "n_ramp": n_ramp, "n_rev": n_rev,
               "i_motion0": i0, "i_motion1": i0 + n_mot, "center_m": [0.0, 0.0, 0.0], "segments": segments,
               "duration_s": tr.duration_s}
    return tr


def cone_angles(meta: dict, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Commanded tilt and azimuth of every sample of a ``cone_pivot`` trajectory, from its meta alone.

    :param meta: the trajectory's meta (trajectory_meta in the run file)
    :type meta: dict
    :param n_samples: samples in the trajectory
    :type n_samples: int
    :returns: (theta (n,) rad, phi (n,) rad, unwrapped; 0 on the rest samples before the motion and
        held at its last value after it)
    :rtype: tuple of ndarray
    """
    j = np.clip(np.arange(n_samples) - meta["i_motion0"], 0, meta["i_motion1"] - meta["i_motion0"])
    n_mot, n_ramp = meta["i_motion1"] - meta["i_motion0"], meta["n_ramp"]
    prof = lambda x: x - np.sin(2 * np.pi * x) / (2 * np.pi)                   # noqa: E731
    theta = meta["half_angle_rad"] * np.minimum(prof(np.clip(j / n_ramp, 0, 1)), prof(np.clip((n_mot - j) / n_ramp, 0, 1)))
    theta[(j == 0) | (j == n_mot)] = 0.0
    return theta, meta["direction"] * 2 * np.pi * j / meta["n_rev"]


def pivot(axes: tuple = ((1, 0, 0), (0, 1, 0)), angle_rad: float = C.PIVOT_MAX_RAD,
          w_max: float = C.PIVOT_SPEED_RAD_S, alpha_max: float = C.ROT_ACCEL_RAD_S2,
          hold_s: float = C.HOLD_S, rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Re-orient about the phantom point: for each axis 0 -> +a -> -a -> 0 with holds.

    The phantom point does not translate (command); the measured residual translation is
    reported by the analysis.

    :param axes: rotation axes in A, normally the two lateral axes
    :type axes: tuple of (3,) sequences
    :param angle_rad: amplitude, rad
    :type angle_rad: float
    :param w_max: ramp angular speed, rad/s
    :type w_max: float
    :param alpha_max: peak angular acceleration, rad/s^2
    :type alpha_max: float
    :param hold_s: hold at each extreme and at home, s
    :type hold_s: float
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory
    :rtype: Trajectory
    """
    z = np.zeros(3)
    tr = hold(z, np.eye(3), hold_s, rate_hz)
    for ax in axes:
        for ang in (angle_rad, -2 * angle_rad, angle_rad):
            r = rotate(*tr.end(), ax, ang, z, w_max, alpha_max, rate_hz)
            tr = tr.then(r).then(hold(*r.end(), hold_s, rate_hz))
    tr.R[-1] = np.eye(3)  # remove round-off so the run ends exactly at home
    tr.meta.update(kind="pivot", axes=[list(map(float, a)) for a in axes], angle_rad=angle_rad)
    return tr


def approach(p0: np.ndarray, R0: np.ndarray, v_max: float = 0.005, w_max: float = np.deg2rad(2.0),
             a_max: float = 0.02, rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """Slow move from a measured state to home (rotation about the phantom point, then
    translation), used instead of movel (decisions: all motion by servo streaming).

    :param p0: current position in A, (3,) m
    :type p0: ndarray
    :param R0: current rotation, (3, 3)
    :type R0: ndarray
    :param v_max: speed, m/s
    :type v_max: float
    :param w_max: angular speed, rad/s
    :type w_max: float
    :param a_max: acceleration (also used as rad/s^2), m/s^2
    :type a_max: float
    :param rate_hz: sample rate, Hz
    :type rate_hz: float
    :returns: trajectory ending exactly at home
    :rtype: Trajectory
    """
    rv = R_to_rotvec(R0.T)
    ang = float(np.linalg.norm(rv))
    tr = hold(p0, R0, 0.2, rate_hz)
    if ang > 1e-9:
        tr = tr.then(rotate(p0, R0, rv / ang, ang, p0, w_max, a_max, rate_hz))
    tr.R[-1] = np.eye(3)
    tr = tr.then(move_linear(tr.p[-1], np.eye(3), np.zeros(3), v_max, a_max, rate_hz))
    tr = tr.then(hold(np.zeros(3), np.eye(3), 0.5, rate_hz))
    tr.meta = {"kind": "approach", "from_p": np.asarray(p0).tolist(), "from_angle_rad": ang}
    return tr


def trajectory_hash(tr: Trajectory) -> str:
    """SHA-256 of the commanded path (positions rounded to 1 nm, rotations to 1e-12, rate):
    equal for a LIVE and a RAW run of the identical trajectory.

    :param tr: trajectory
    :type tr: Trajectory
    :returns: hex digest
    :rtype: str
    """
    import hashlib
    h = hashlib.sha256()
    h.update(np.round(np.asarray(tr.p, float), 9).tobytes())
    h.update(np.round(np.asarray(tr.R, float), 12).tobytes())
    h.update(np.float64(tr.rate_hz).tobytes())
    return h.hexdigest()


# ---- validation -------------------------------------------------------------------
def validate_trajectory(tr: Trajectory, frames: Frames, env: Envelope, limits=None,
                        current_tcp: np.ndarray | None = None, start_tol_m: float | None = None) -> dict:
    """Check a whole trajectory before anything is sent; raise EnvelopeError on the first
    violation.

    Checks: finite; at rest at both ends; per-axis excursion, radius and rotation within
    ``env``; phantom-point speed, angular speed and their accelerations; installed-TCP
    excursion from home; TCP per-step translation/rotation <= armctl ServoGuard limits /
    STEP_MARGIN (AC core/base.py:21-54); first TCP pose vs ``current_tcp`` within the
    ServoLimits first-step limits.

    :param tr: trajectory
    :type tr: Trajectory
    :param frames: calibration frames
    :type frames: Frames
    :param env: envelope
    :type env: Envelope
    :param limits: armctl ServoLimits used for streaming; None skips the TCP step checks
    :type limits: armctl.ServoLimits or None
    :param current_tcp: measured TCP pose before streaming; None skips the first-step check
    :type current_tcp: ndarray (6,) or None
    :param start_tol_m: override of the first-step translation limit
    :type start_tol_m: float or None
    :returns: maxima of every checked quantity
    :rtype: dict
    """
    p, R, rate = tr.p, tr.R, tr.rate_hz
    dt = 1.0 / rate
    if len(tr) < 2 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(R))):
        raise EnvelopeError("trajectory is empty or not finite")

    def fail(what: str, vals: np.ndarray, lim: float) -> None:
        i = int(np.argmax(vals))
        raise EnvelopeError(f"{what} {vals[i]:.6g} > limit {lim:.6g} at sample {i} (t = {i * dt:.3f} s); "
                            "nothing was sent")

    rep = {}
    for k in range(3):
        v = np.abs(p[:, k])
        rep[f"max_abs_{'xyz'[k]}_m"] = float(v.max())
        if v.max() > env.max_excursion_m[k] + 1e-12:
            fail(f"|p.{'xyz'[k]}| (m)", v, env.max_excursion_m[k])
    if env.clearance_m is not None:
        what = "nearest phantom corner" if env.phantom_corners_m is not None else "phantom point"
        appr = env.corner_approach_m(p, R)
        if appr.max() > env.toward_array_limit_m():
            fail(f"approach toward the array of the {what} (m)", appr, env.toward_array_limit_m())
    for name, vals, lim in [("|p| (m)", np.linalg.norm(p, axis=1), env.max_radius_m),
                            ("rotation (rad)", rot_angle(R), env.max_rotation_rad)]:
        rep[name] = float(vals.max())
        if vals.max() > lim + 1e-12:
            fail(name, vals, lim)
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    w = rot_angle(np.swapaxes(R[:-1], -1, -2) @ R[1:]) / dt
    acc = np.linalg.norm(np.diff(p, 2, axis=0), axis=1) / dt**2 if len(p) > 2 else np.zeros(1)
    rv = R_to_rotvec(R)
    alpha = np.linalg.norm(np.diff(rv, 2, axis=0), axis=1) / dt**2 if len(p) > 2 else np.zeros(1)
    for name, vals, lim in [("speed (m/s)", v, env.max_speed_m_s), ("angular speed (rad/s)", w, env.max_ang_speed_rad_s),
                            ("acceleration (m/s^2)", acc, env.max_accel_m_s2),
                            ("angular acceleration (rad/s^2)", alpha, env.max_ang_accel_rad_s2)]:
        rep[name] = float(vals.max())
        if vals.max() > lim * (1 + 1e-9):
            fail(name, vals, lim)
    if v[0] > 1e-9 or v[-1] > 1e-9 or w[0] > 1e-9 or w[-1] > 1e-9:
        raise EnvelopeError("trajectory must start and end at rest (repeat the first/last sample)")
    tcp = frames.tcp_from_array(p, R)
    dt_home = np.linalg.norm(tcp[:, :3] - frames.home_tcp[:3], axis=1)
    rep["tcp_excursion_m"] = float(dt_home.max())
    if dt_home.max() > env.max_tcp_excursion_m:
        fail("TCP distance from home (m)", dt_home, env.max_tcp_excursion_m)
    if limits is not None:
        Rt = rotvec_to_R(tcp[:, 3:])
        step = np.linalg.norm(np.diff(tcp[:, :3], axis=0), axis=1)
        rstep = rot_angle(np.swapaxes(Rt[:-1], -1, -2) @ Rt[1:])
        lm, lr = limits.step_limit_m(rate) / STEP_MARGIN, limits.step_limit_rad(rate) / STEP_MARGIN
        rep["tcp_step_m"], rep["tcp_step_rad"] = float(step.max()), float(rstep.max())
        if step.max() > lm:
            fail("TCP step (m)", step, lm)
        if rstep.max() > lr:
            fail("TCP step rotation (rad)", rstep, lr)
        if current_tcp is not None:
            d0 = float(np.linalg.norm(tcp[0, :3] - np.asarray(current_tcp)[:3]))
            a0 = float(rot_angle(rotvec_to_R(np.asarray(current_tcp)[3:]).T @ Rt[0]))
            lim0 = limits.max_first_step_m if start_tol_m is None else start_tol_m
            if d0 > lim0 or a0 > limits.max_first_step_rad:
                raise EnvelopeError(f"first pose is {d0 * 1e3:.2f} mm / {np.rad2deg(a0):.2f} deg from the arm "
                                    f"(limits {lim0 * 1e3:.2f} mm / {np.rad2deg(limits.max_first_step_rad):.2f} deg)")
    return rep


def trapezoid_profile(dist: float, v: float, a: float, dt: float) -> np.ndarray:
    """Rest-to-rest 1-D trapezoidal (or triangular) profile from 0 to ``dist``: constant
    acceleration ``a`` to speed ``v``, the profile a UR movel follows (armctl's
    ``trapezoid_time``, AC backends/universal_robots/driver.py:137-146, assumes the same).

    :param dist: distance or angle, >= 0
    :type dist: float, m or rad
    :param v: cruise speed
    :type v: float > 0
    :param a: acceleration
    :type a: float > 0
    :param dt: sample period
    :type dt: float, s
    :returns: positions at 0, dt, 2 dt, ...; the last sample is exactly ``dist``
    :rtype: ndarray (n,)
    """
    d = abs(float(dist))
    if d == 0.0:
        return np.zeros(1)
    vp = min(v, np.sqrt(a * d))
    Ta = vp / a
    Tc = d / vp - Ta
    T = 2.0 * Ta + Tc
    t = np.minimum(np.arange(0.0, T + dt, dt), T)
    x = np.where(t <= Ta, 0.5 * a * t**2,
                 np.where(t <= Ta + Tc, 0.5 * a * Ta**2 + vp * (t - Ta), d - 0.5 * a * (T - t) ** 2))
    x[-1] = d
    return x


def movel_model(frames: Frames, from_tcp: np.ndarray, to_tcp: np.ndarray, v: float, a: float,
                rate_hz: float = C.RTDE_RATE_HZ) -> Trajectory:
    """The phantom path of one blocking linear move, as validate_trajectory input.

    Model of movel: TCP position on the straight line, orientation interpolated on the
    geodesic, both on one trapezoidal profile whose duration is the longer of the distance
    and the angle timed with the same (v, a), as armctl's own estimate assumes (AC
    driver.py:595-602). How the controller really parameterises a combined
    translation + rotation is unverified; only translation staircases and small home
    corrections use it. One rest sample is added at each end.

    :param frames: calibration frames
    :type frames: Frames
    :param from_tcp: start TCP pose (measured), (6,)
    :type from_tcp: ndarray
    :param to_tcp: target TCP pose, (6,)
    :type to_tcp: ndarray
    :param v: movel speed, m/s (rad/s for a rotation-dominated move)
    :type v: float
    :param a: movel acceleration, m/s^2 (rad/s^2)
    :type a: float
    :param rate_hz: sample rate
    :type rate_hz: float, Hz
    :returns: phantom states in A
    :rtype: Trajectory
    """
    t0, t1 = np.asarray(from_tcp, float), np.asarray(to_tcp, float)
    R0, R1 = rotvec_to_R(t0[3:]), rotvec_to_R(t1[3:])
    rv = R_to_rotvec(R0.T @ R1)
    d, ang = float(np.linalg.norm(t1[:3] - t0[:3])), float(np.linalg.norm(rv))
    x = trapezoid_profile(d if d >= ang else ang, v, a, 1.0 / rate_hz)
    s = x / x[-1] if x[-1] > 0 else np.zeros(1)
    s = np.concatenate([[0.0], s, [s[-1]]])                                  # at rest at both ends
    tcp = np.empty((len(s), 6))
    tcp[:, :3] = t0[:3] + s[:, None] * (t1[:3] - t0[:3])
    tcp[:, 3:] = R_to_rotvec(R0 @ rotvec_to_R(s[:, None] * rv))
    p, R = frames.array_from_tcp(tcp)
    return Trajectory(p, R, np.full(len(s), MARK_MOVE, np.uint8), rate_hz,
                      {"kind": "movel_model", "v": v, "a": a, "dist_m": d, "angle_rad": ang})


def validate_move(frames: Frames, env: Envelope, limits, from_tcp: np.ndarray, to_tcp: np.ndarray,
                  v: float, a: float) -> dict:
    """Check one blocking linear move before it is sent; raise EnvelopeError on a violation.

    The same limits as a streamed trajectory: validate_trajectory on movel_model (excursion,
    radius, rotation, clearance, phantom speed and acceleration, TCP excursion, TCP step vs
    ServoLimits, first pose vs the measured pose), plus the movel arguments themselves:
    v <= env.max_speed_m_s and <= ServoLimits.max_speed_mps, a <= env.max_accel_m_s2.

    :param frames: calibration frames
    :type frames: Frames
    :param env: envelope
    :type env: Envelope
    :param limits: armctl ServoLimits (TCP speed cap); None skips the TCP checks
    :type limits: armctl.ServoLimits or None
    :param from_tcp: measured TCP pose now, (6,)
    :type from_tcp: ndarray
    :param to_tcp: target TCP pose, (6,)
    :type to_tcp: ndarray
    :param v: movel speed, m/s
    :type v: float
    :param a: movel acceleration, m/s^2
    :type a: float
    :returns: validate_trajectory's maxima
    :rtype: dict
    """
    if not (np.all(np.isfinite(to_tcp)) and v > 0 and a > 0):
        raise EnvelopeError(f"move target not finite or v={v}, a={a} not positive; nothing was sent")
    if v > env.max_speed_m_s * (1 + 1e-9):
        raise EnvelopeError(f"move speed {v:.6g} m/s > envelope {env.max_speed_m_s:.6g} m/s; nothing was sent")
    if a > env.max_accel_m_s2 * (1 + 1e-9):
        raise EnvelopeError(f"move acceleration {a:.6g} m/s^2 > envelope {env.max_accel_m_s2:.6g}; nothing was sent")
    if limits is not None and v > limits.max_speed_mps:
        raise EnvelopeError(f"move speed {v:.6g} m/s > ServoLimits {limits.max_speed_mps:.6g} m/s; nothing was sent")
    return validate_trajectory(movel_model(frames, from_tcp, to_tcp, v, a), frames, env, limits, current_tcp=from_tcp)


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """:returns: distance from point ``p`` to the segment a-b (a point if a == b), m
    :rtype: float
    """
    p, a, b = (np.asarray(x, float) for x in (p, a, b))
    ab = b - a
    L2 = float(ab @ ab)
    s = 0.0 if L2 == 0.0 else min(max(float((p - a) @ ab) / L2, 0.0), 1.0)
    return float(np.linalg.norm(p - (a + s * ab)))


class RuntimeFence:
    """Checks every commanded target and every measured pose during streaming.

    Measured poses get ``env.fence_margin_m/_rad`` of slack over the static envelope and
    must stay within ``env.max_tracking_error_m`` of the commanded phantom point.

    :param frames: calibration frames
    :type frames: Frames
    :param env: envelope
    :type env: Envelope
    """

    def __init__(self, frames: Frames, env: Envelope) -> None:
        self.frames = frames
        self.env = env

    def _check(self, tcp: np.ndarray, margin_m: float, margin_rad: float, what: str) -> np.ndarray:
        p, R = self.frames.array_from_tcp(np.asarray(tcp, float))
        e = self.env
        for k in range(3):
            if abs(p[k]) > e.max_excursion_m[k] + margin_m:
                raise FenceViolation(f"{what}: |p.{'xyz'[k]}| = {abs(p[k]) * 1e3:.2f} mm > "
                                     f"{(e.max_excursion_m[k] + margin_m) * 1e3:.2f} mm")
        if np.linalg.norm(p) > e.max_radius_m + margin_m:
            raise FenceViolation(f"{what}: |p| = {np.linalg.norm(p) * 1e3:.2f} mm outside the envelope")
        # clearance: half the clearance margin may be eaten by measured slack, never more
        if e.clearance_m is not None:
            appr = float(e.corner_approach_m(p, R))
            if appr > e.toward_array_limit_m() + min(margin_m, 0.5 * C.CLEARANCE_MARGIN_M):
                raise FenceViolation(f"{what}: {appr * 1e3:.2f} mm toward the array "
                                     f"({'nearest corner' if e.phantom_corners_m is not None else 'phantom point'}), "
                                     f"clearance {e.clearance_m * 1e3:.1f} mm")
        a = float(rot_angle(R))
        if a > e.max_rotation_rad + margin_rad:
            raise FenceViolation(f"{what}: rotation {np.rad2deg(a):.2f} deg outside the envelope")
        if np.linalg.norm(np.asarray(tcp)[:3] - self.frames.home_tcp[:3]) > e.max_tcp_excursion_m + margin_m:
            raise FenceViolation(f"{what}: TCP outside its excursion limit")
        return p

    def check_target(self, tcp: np.ndarray) -> None:
        """:param tcp: commanded TCP pose, (6,)
        :type tcp: ndarray
        :raises FenceViolation: outside the envelope
        """
        self._check(tcp, 0.0, 0.0, "commanded pose")

    def check_measured(self, tcp: np.ndarray, commanded_tcp: np.ndarray | None = None) -> None:
        """:param tcp: measured TCP pose, (6,)
        :type tcp: ndarray
        :param commanded_tcp: the setpoint in effect, (6,) or None
        :type commanded_tcp: ndarray or None
        :raises FenceViolation: outside envelope + margin, or tracking error too large
        """
        p = self._check(tcp, self.env.fence_margin_m, self.env.fence_margin_rad, "measured pose")
        if commanded_tcp is not None:
            pc, _ = self.frames.array_from_tcp(np.asarray(commanded_tcp, float))
            err = float(np.linalg.norm(p - pc))
            if err > self.env.max_tracking_error_m:
                raise FenceViolation(f"tracking error {err * 1e3:.2f} mm > {self.env.max_tracking_error_m * 1e3:.2f} mm")
