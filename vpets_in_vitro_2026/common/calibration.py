"""calibration.json: schema, load/validate/save, and the geometry derived from taught poses.

The file is the only place the mount geometry lives (decisions "Physical setup"): array
axes in the robot base, the home pose with the phantom point at the focus, the
installed-TCP -> phantom-point offset, the user-stated envelope and the robot host.
Every experiment refuses to run without a file that passes :func:`validate`.

Schema (``schema`` = SCHEMA)::

    schema                  str
    created_utc             str, ISO 8601
    dry_run                 bool, true when written with the fake arm (refused by real-arm paths)
    robot_host              str
    tcp_to_phantom_point    {"translation_m": [3], "rotvec_rad": [3]}   in the installed-TCP frame
    taught_tcp_poses        {"home": [6], "axial": [6], "lateral_x": [6]}  installed-TCP poses in B
    R_BA                    [[3],[3],[3]] row-major; COLUMNS are array x, y, z in B
    array_origin_in_base_m  [3]  phantom point at home (= focus)
    home_tcp_pose           [6]  = taught_tcp_poses.home
    envelope                geometry.Envelope fields
    notes                   str
  optional (absent = unknown / default):
    phantom_sound_speed_m_s float, measured phantom sound speed (exp4 tilt bias); 1300-1800
    speckle_t_sys_s         float, fixed electronic + transmit latency of the speckle gate, |x| < 1 ms
    tx_dead_elements        [int], elements that do not transmit although not BadTxDev
                            (default config.TX_DEAD_ELEMENTS; exposed as ChannelMap.tx_dead)
    mount                   str, operator's description of the array + phantom mount (required by
                            session_calibration.py; printed at every real-arm confirmation)
    axes_confirmed          bool, the guided axis check passed (session_calibration.py / hw_checkout "axes")
    axes_source             "taught" (jogged on the pendant) or "stated" (axial/lateral_x poses synthesized
                            from home along stated base directions; session_calibration.py --axes-base)
    axes_base               [str, str], the stated base directions of array +z and +x, e.g. ["+y", "-x"]
    phantom_corners_m       [[3] x 8], phantom corners in A at home relative to the phantom point: the
                            clearance then limits the NEAREST corner under rotation (corners_from_box)
    phantom_face_toward_array str, operator's description of the face toward the array
  envelope.clearance_m is required (phantom-to-array gap at home along -z).
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os

import numpy as np

from . import config as C
from .geometry import Envelope, Frames, pose_to_T, rot_angle, rotvec_to_R

SCHEMA = "vpets_in_vitro_2026/calibration/1"
MIN_TEACH_DIST_M = 0.005      # taught axis moves shorter than this are refused
MAX_TEACH_ROT_RAD = np.deg2rad(0.5)  # orientation change allowed between taught poses
CONSISTENCY_TOL_M = 1e-6      # stored vs recomputed geometry
ORTHO_TOL = 1e-6


OPTIONAL_KEYS = ("phantom_sound_speed_m_s", "speckle_t_sys_s", "tx_dead_elements", "mount", "axes_confirmed",
                 "phantom_corners_m", "phantom_face_toward_array", "axes_source", "axes_base")


class CalibrationError(ValueError):
    """calibration.json is missing, malformed or inconsistent."""


def axes_from_taught(home_tcp: np.ndarray, axial_tcp: np.ndarray, lateral_tcp: np.ndarray,
                     T_TP: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Array axes and origin from three taught TCP poses.

    The phantom point is jogged from home (at the focus) along +A z (away from the
    array, acoustic axis) and, separately, along +A x (the liverArrayConfig.csv X
    direction) without re-orienting. z is the first direction; x is the second made
    orthogonal to z; y = z x x.

    :param home_tcp: TCP pose at home, (6,)
    :type home_tcp: ndarray
    :param axial_tcp: TCP pose after the +z jog, (6,)
    :type axial_tcp: ndarray
    :param lateral_tcp: TCP pose after the +x jog, (6,)
    :type lateral_tcp: ndarray
    :param T_TP: installed TCP -> phantom point, (4, 4)
    :type T_TP: ndarray
    :returns: (R_BA (3, 3) columns = A axes in B, origin (3,) m)
    :rtype: tuple of ndarray
    """
    poses = [np.asarray(p, float) for p in (home_tcp, axial_tcp, lateral_tcp)]
    T = [pose_to_T(p) @ T_TP for p in poses]
    o = T[0][:3, 3]
    dz, dx = T[1][:3, 3] - o, T[2][:3, 3] - o
    for name, d in (("axial", dz), ("lateral", dx)):
        if np.linalg.norm(d) < MIN_TEACH_DIST_M:
            raise CalibrationError(f"{name} jog {np.linalg.norm(d) * 1e3:.1f} mm < {MIN_TEACH_DIST_M * 1e3:.0f} mm")
    for name, Tk in (("axial", T[1]), ("lateral", T[2])):
        a = float(rot_angle(T[0][:3, :3].T @ Tk[:3, :3]))
        if a > MAX_TEACH_ROT_RAD:
            raise CalibrationError(f"{name} pose re-oriented by {np.rad2deg(a):.2f} deg; jog without rotating")
    z = dz / np.linalg.norm(dz)
    x = dx - np.dot(dx, z) * z
    if np.linalg.norm(x) < 0.5 * np.linalg.norm(dx):
        raise CalibrationError("lateral jog is within 30 deg of the axial jog")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z]), o


def build(robot_host: str, tcp_to_pp_m: np.ndarray, taught: dict, envelope: Envelope,
          tcp_to_pp_rotvec: np.ndarray = (0.0, 0.0, 0.0), dry_run: bool = False, notes: str = "",
          optional: dict | None = None) -> dict:
    """Assemble and validate a calibration dict from taught poses.

    :param robot_host: robot IP
    :type robot_host: str
    :param tcp_to_pp_m: phantom point in the installed-TCP frame, (3,) m
    :type tcp_to_pp_m: ndarray
    :param taught: {"home", "axial", "lateral_x"} -> TCP pose (6,)
    :type taught: dict
    :param envelope: user-stated envelope
    :type envelope: Envelope
    :param tcp_to_pp_rotvec: phantom-frame rotation in the TCP frame, (3,) rad
    :type tcp_to_pp_rotvec: ndarray
    :param dry_run: written with the fake arm
    :type dry_run: bool
    :param notes: free text
    :param optional: any of OPTIONAL_KEYS
    :type optional: dict or None
    :type notes: str
    :returns: calibration dict
    :rtype: dict
    """
    T_TP = np.eye(4)
    T_TP[:3, :3] = rotvec_to_R(np.asarray(tcp_to_pp_rotvec, float))
    T_TP[:3, 3] = np.asarray(tcp_to_pp_m, float)
    R_BA, o = axes_from_taught(taught["home"], taught["axial"], taught["lateral_x"], T_TP)
    cal = {
        "schema": SCHEMA,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "robot_host": str(robot_host),
        "tcp_to_phantom_point": {"translation_m": list(map(float, tcp_to_pp_m)),
                                 "rotvec_rad": list(map(float, tcp_to_pp_rotvec))},
        "taught_tcp_poses": {k: list(map(float, v)) for k, v in taught.items()},
        "R_BA": R_BA.tolist(),
        "array_origin_in_base_m": o.tolist(),
        "home_tcp_pose": list(map(float, taught["home"])),
        "envelope": envelope.to_dict(),
        "notes": notes,
        **(optional or {}),
    }
    validate(cal)
    return cal


def validate(cal: dict) -> None:
    """Refuse a malformed or internally inconsistent calibration.

    :param cal: calibration dict
    :type cal: dict
    :raises CalibrationError: on any problem
    """
    need = {"schema", "created_utc", "dry_run", "robot_host", "tcp_to_phantom_point", "taught_tcp_poses",
            "R_BA", "array_origin_in_base_m", "home_tcp_pose", "envelope", "notes"}
    got = set(cal) if isinstance(cal, dict) else set()
    if not isinstance(cal, dict) or not need <= got or got - need - set(OPTIONAL_KEYS):
        raise CalibrationError(f"keys missing/unknown: {sorted((need - got) | (got - need - set(OPTIONAL_KEYS)))}")
    _validate_optional(cal)
    if cal["schema"] != SCHEMA:
        raise CalibrationError(f"schema {cal['schema']!r} != {SCHEMA!r}")
    try:
        R = np.asarray(cal["R_BA"], float).reshape(3, 3)
        o = np.asarray(cal["array_origin_in_base_m"], float).reshape(3)
        home = np.asarray(cal["home_tcp_pose"], float).reshape(6)
        tp = cal["tcp_to_phantom_point"]
        t = np.asarray(tp["translation_m"], float).reshape(3)
        rv = np.asarray(tp["rotvec_rad"], float).reshape(3)
        taught = {k: np.asarray(cal["taught_tcp_poses"][k], float).reshape(6) for k in ("home", "axial", "lateral_x")}
        env = Envelope.from_dict(cal["envelope"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"malformed field: {exc}") from exc
    for name, arr in (("R_BA", R), ("origin", o), ("home", home), ("offset", t), ("rotvec", rv)):
        if not np.all(np.isfinite(arr)):
            raise CalibrationError(f"{name} is not finite")
    if np.abs(R.T @ R - np.eye(3)).max() > ORTHO_TOL or np.linalg.det(R) < 0:
        raise CalibrationError("R_BA is not a proper rotation")
    if np.abs(home - taught["home"]).max() > 0:
        raise CalibrationError("home_tcp_pose differs from taught_tcp_poses.home")
    T_TP = np.eye(4)
    T_TP[:3, :3] = rotvec_to_R(rv)
    T_TP[:3, 3] = t
    R2, o2 = axes_from_taught(taught["home"], taught["axial"], taught["lateral_x"], T_TP)
    if np.abs(R2 - R).max() > CONSISTENCY_TOL_M or np.abs(o2 - o).max() > CONSISTENCY_TOL_M:
        raise CalibrationError("R_BA / origin are inconsistent with the taught poses and the TCP offset")
    if np.linalg.norm(t) > 1.0:
        raise CalibrationError("TCP -> phantom-point offset > 1 m; units?")
    for val, lo, cap, name in envelope_caps(env):
        ok = (lo <= val <= cap) if name.startswith(("fence_margin", "clearance")) else (lo < val <= cap)
        if not ok:
            raise CalibrationError(f"envelope {name} = {val} outside the range ({lo}, {cap}]; "
                                   "values are SI (m, rad); rejected, not clamped")
    if not cal["robot_host"]:
        raise CalibrationError("robot_host is empty")


def envelope_caps(env: Envelope) -> list:
    """(value, lower bound, hard maximum, name) for every safety-relevant envelope field. Strictly
    above the lower bound, except fence margins (>= 0) and clearance (>= CLEARANCE_MARGIN_M).

    :param env: envelope
    :type env: Envelope
    :returns: rows
    :rtype: list of tuple
    """
    return [(max(env.max_excursion_m), 0, C.HARD_MAX_EXCURSION_M, "max_excursion_m"),
            (min(env.max_excursion_m), 0, C.HARD_MAX_EXCURSION_M, "max_excursion_m (min)"),
            (env.max_radius_m, 0, C.HARD_MAX_EXCURSION_M * np.sqrt(3), "max_radius_m"),
            (env.max_rotation_rad, 0, C.HARD_MAX_ROT_RAD, "max_rotation_rad"),
            (env.max_speed_m_s, 0, C.HARD_MAX_SPEED_M_S, "max_speed_m_s"),
            (env.max_ang_speed_rad_s, 0, C.HARD_MAX_ANG_RAD_S, "max_ang_speed_rad_s"),
            (env.max_accel_m_s2, 0, C.HARD_MAX_ACCEL_M_S2, "max_accel_m_s2"),
            (env.max_ang_accel_rad_s2, 0, C.HARD_MAX_ANG_ACCEL_RAD_S2, "max_ang_accel_rad_s2"),
            (env.max_tcp_excursion_m, 0, C.HARD_MAX_TCP_EXCURSION_M, "max_tcp_excursion_m"),
            (env.fence_margin_m, 0.0, C.HARD_MAX_FENCE_MARGIN_M, "fence_margin_m"),
            (env.fence_margin_rad, 0.0, C.HARD_MAX_FENCE_MARGIN_RAD, "fence_margin_rad"),
            (env.max_tracking_error_m, 0, C.HARD_MAX_TRACKING_ERR_M, "max_tracking_error_m"),
            (np.nan if env.clearance_m is None else env.clearance_m, C.CLEARANCE_MARGIN_M,
             C.HARD_MAX_CLEARANCE_M, "clearance_m")]


def _validate_optional(cal: dict) -> None:
    c = cal.get("phantom_sound_speed_m_s")
    if c is not None and not (isinstance(c, (int, float)) and 1300.0 <= c <= 1800.0):
        raise CalibrationError(f"phantom_sound_speed_m_s {c!r} outside [1300, 1800] m/s")
    t = cal.get("speckle_t_sys_s")
    if t is not None and not (isinstance(t, (int, float)) and abs(t) < 1e-3):
        raise CalibrationError(f"speckle_t_sys_s {t!r} not a time below 1 ms")
    d = cal.get("tx_dead_elements")
    if d is not None and (not isinstance(d, list) or not all(isinstance(i, int) and 0 <= i < C.N_ELEMENTS for i in d)):
        raise CalibrationError("tx_dead_elements must be a list of element indices 0..259")
    pc = cal.get("phantom_corners_m")
    if pc is not None:
        c = np.asarray(pc, float)
        if c.shape != (8, 3) or not np.all(np.isfinite(c)) or np.abs(c).max() > 0.3:
            raise CalibrationError("phantom_corners_m must be 8 finite (x, y, z) offsets within 0.3 m")
        if not (c[:, 2].min() < 0 < c[:, 2].max()):
            raise CalibrationError("phantom_corners_m must enclose the phantom point along A z")
    m = cal.get("mount")
    if m is not None and (not isinstance(m, str) or not m.strip()):
        raise CalibrationError("mount must be a non-empty description")
    if cal.get("axes_source") not in (None, "taught", "stated"):
        raise CalibrationError(f"axes_source {cal['axes_source']!r} is not 'taught' or 'stated'")
    ab = cal.get("axes_base")
    if ab is not None and (not isinstance(ab, list) or len(ab) != 2 or not all(isinstance(s, str) for s in ab)):
        raise CalibrationError("axes_base must be two direction strings, e.g. ['+y', '-x']")


def corners_from_box(size_m: np.ndarray, center_offset_m: np.ndarray) -> list:
    """8 corners of a cuboid phantom, A axes at home, relative to the phantom point.

    :param size_m: edge lengths along A x, y, z at home, (3,) m
    :type size_m: ndarray
    :param center_offset_m: phantom centre minus phantom point, (3,) m
    :type center_offset_m: ndarray
    :returns: [[x, y, z]] * 8
    :rtype: list
    """
    h = np.asarray(size_m, float) / 2
    c = np.asarray(center_offset_m, float)
    return [(c + h * np.array(sg)).tolist() for sg in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]


def tx_dead(cal: dict | None) -> tuple:
    """:param cal: calibration (None -> default)
    :type cal: dict or None
    :returns: elements that do not transmit although not BadTxDev
    :rtype: tuple of int
    """
    if cal is None or cal.get("tx_dead_elements") is None:
        return tuple(C.TX_DEAD_ELEMENTS)
    return tuple(int(i) for i in cal["tx_dead_elements"])


def age_days(cal: dict) -> int:
    """:param cal: calibration
    :type cal: dict
    :returns: whole local days between the file's creation and today (0 = made today)
    :rtype: int
    """
    made = datetime.datetime.fromisoformat(cal["created_utc"]).astimezone().date()
    return (datetime.datetime.now().astimezone().date() - made).days


def check_fresh(cal: dict, max_age_days: int = C.CAL_MAX_AGE_DAYS, allow_old: bool = False) -> None:
    """Refuse a calibration older than ``max_age_days`` (default: not from today) unless ``allow_old``.

    :raises CalibrationError: too old
    """
    a = age_days(cal)
    if a < 0:
        raise CalibrationError(f"calibration created_utc {cal['created_utc']} is in the future; refused")
    if a > max_age_days and not allow_old:
        raise CalibrationError(f"calibration is {a} day(s) old (limit {max_age_days}); re-run session_calibration.py "
                               "or pass the explicit old-calibration override")


def summary(cal: dict) -> str:
    """Text shown to the operator before every real-arm invocation.

    :param cal: calibration
    :type cal: dict
    :returns: multi-line text
    :rtype: str
    """
    e = envelope(cal)
    t = cal["tcp_to_phantom_point"]
    return "\n".join([
        f"  calibration made {cal['created_utc']} ({age_days(cal)} day(s) ago) for robot {cal['robot_host']}",
        f"  mount: {cal.get('mount', '(not recorded)')}; axes confirmed by guided move: {cal.get('axes_confirmed', False)}",
        ("  array axes: stated as base directions, A z = base {}, A x = base {}".format(*cal["axes_base"])
         if cal.get("axes_source") == "stated" and cal.get("axes_base") else
         "  array axes: taught by jogging" if cal.get("axes_source") == "taught" else
         "  array axes: source not recorded"),
        f"  tool -> phantom point offset (TCP frame): {np.round(np.asarray(t['translation_m']) * 1e3, 2).tolist()} mm, "
        f"rotvec {np.round(np.rad2deg(t['rotvec_rad']), 3).tolist()} deg",
        f"  home TCP pose: {np.round(cal['home_tcp_pose'], 5).tolist()}",
        f"  envelope: +/-{np.round(np.asarray(e.max_excursion_m) * 1e3, 1).tolist()} mm (x y z), |p| {e.max_radius_m * 1e3:.1f} mm, "
        f"rot {np.rad2deg(e.max_rotation_rad):.2f} deg, {e.max_speed_m_s * 1e3:.1f} mm/s, "
        f"{np.rad2deg(e.max_ang_speed_rad_s):.2f} deg/s, TCP {e.max_tcp_excursion_m * 1e3:.1f} mm, "
        f"clearance {(e.clearance_m or np.nan) * 1e3:.1f} mm, fence +{e.fence_margin_m * 1e3:.1f} mm / "
        f"tracking {e.max_tracking_error_m * 1e3:.1f} mm",
        (f"  phantom corners known (face toward the array: {cal.get('phantom_face_toward_array', '?')}): "
         "clearance is checked on the nearest corner" if cal.get("phantom_corners_m") is not None else
         "  !!! WARNING: phantom corners NOT known: clearance is checked on the phantom POINT only; under rotation\n"
         "  !!! a face or corner can approach the array unseen. VERIFY CORNER CLEARANCE BY EYE.")])


def confirm_for_invocation(cal: dict, ask) -> None:
    """Print the calibration summary and require the typed CONFIRM_WORD (real arm, every invocation).

    :param cal: calibration
    :type cal: dict
    :param ask: input-like function
    :type ask: callable
    :raises KeyboardInterrupt: not confirmed (no motion)
    """
    print("Calibration for this invocation:\n" + summary(cal))
    try:
        ans = ask(f"Type '{C.CONFIRM_WORD}' if this matches the bench as it is now: ")
    except EOFError:
        ans = ""
    if ans.strip() != C.CONFIRM_WORD:
        raise KeyboardInterrupt("calibration not confirmed")


def load(path: str, *, allow_dry_run: bool = False) -> dict:
    """Read and validate calibration.json.

    :param path: file path
    :type path: str
    :param allow_dry_run: accept a file written with the fake arm (fake devices only)
    :type allow_dry_run: bool
    :returns: calibration dict
    :rtype: dict
    :raises CalibrationError: missing, invalid, or a dry-run file where a real one is needed
    """
    if not path or not os.path.isfile(path):
        raise CalibrationError(f"no calibration file at {path!r}; run session_calibration.py first")
    with open(path) as f:
        try:
            cal = json.load(f)
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"{path}: not JSON ({exc})") from exc
    validate(cal)
    if cal["dry_run"] and not allow_dry_run:
        raise CalibrationError(f"{path} was written with the fake arm (dry_run); refused for real hardware")
    return cal


def save(cal: dict, path: str, *, overwrite: bool = False) -> None:
    """Validate and write; never replaces an existing file unless ``overwrite``.

    :param cal: calibration dict
    :type cal: dict
    :param path: destination
    :type path: str
    :param overwrite: allow replacing an existing file
    :type overwrite: bool
    """
    validate(cal)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; choose another path or pass overwrite")
    with open(path, "w") as f:
        json.dump(cal, f, indent=2)


def frames(cal: dict) -> Frames:
    """:param cal: validated calibration
    :type cal: dict
    :returns: frames for pose conversion
    :rtype: Frames
    """
    return Frames.from_calibration(cal)


def envelope(cal: dict) -> Envelope:
    """:param cal: validated calibration
    :type cal: dict
    :returns: envelope, with the phantom corners when the calibration has them
    :rtype: Envelope
    """
    env = Envelope.from_dict(cal["envelope"])
    if cal.get("phantom_corners_m") is not None:
        env = dataclasses.replace(env, phantom_corners_m=tuple(tuple(map(float, c)) for c in cal["phantom_corners_m"]))
    return env


def default_envelope() -> Envelope:
    """A conservative envelope for DRY RUNS ONLY (fake arm). Never a default for a real session:
    movement extents are stated by the operator each session (sukesChip CLAUDE.md 2).

    :returns: envelope
    :rtype: Envelope
    """
    return Envelope(max_excursion_m=(0.025, 0.025, 0.025), max_radius_m=0.03, max_rotation_rad=np.deg2rad(6.0),
                    max_speed_m_s=0.03, max_ang_speed_rad_s=np.deg2rad(8.0), max_accel_m_s2=0.15,
                    max_ang_accel_rad_s2=np.deg2rad(40.0), max_tcp_excursion_m=0.06, fence_margin_m=0.004,
                    clearance_m=0.05,
                    fence_margin_rad=np.deg2rad(1.0), max_tracking_error_m=0.005)


def fake_calibration(host: str = "fake") -> dict:
    """A dry-run calibration consistent with arm_io.FakeURArm's default home.

    Array axes: A z = base -y, A x = base +z (array facing sideways, X up).

    :param host: label stored as robot_host
    :type host: str
    :returns: calibration dict with dry_run True
    :rtype: dict
    """
    from .arm_io import FAKE_HOME_TCP  # local: arm_io imports this module
    home = np.asarray(FAKE_HOME_TCP, float)
    off = np.array([0.0, 0.0, 0.20])

    def jog(d_base: np.ndarray) -> np.ndarray:
        p = home.copy()
        p[:3] += d_base  # pure translation moves the phantom point by the same vector
        return p
    taught = {"home": home, "axial": jog(np.array([0.0, -0.01, 0.0])), "lateral_x": jog(np.array([0.0, 0.0, 0.01]))}
    return build(host, off, taught, default_envelope(), dry_run=True, notes="fake arm dry run",
                 optional={"mount": "fake arm dry run", "axes_confirmed": True})
