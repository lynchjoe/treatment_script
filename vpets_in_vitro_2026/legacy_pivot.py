"""Legacy pivot (formerly experiment 3; never run on the phantom, superseded by exp3_cone_pivot.py): pivot about the focus. Re-orient the phantom about the point placed at the array
focus, so material at the focus does not translate while material at distance r from it
moves r * theta.

Conditions (each one a ``<unit>_ref`` reference phase then a ``<unit>_test`` test phase of
the same motion; ``<axis>`` is x, y or z of the array frame A):

- ``pivot_<axis>``  slow ramps 0 -> +a -> 0 -> -a -> 0 about an axis through the phantom
  point, holds at home and at each extreme, repeated. z (the acoustic axis) is a control.
- ``stair_<axis>``  small-angle staircase about the same axis, holds at each level.
- ``match_<axis>``  control (a): pure translation with the SAME time course as the ramps,
  amplitude r * a, along the direction on-axis material at distance r on the array side moves
  in ``pivot_<axis>`` (axis x (0, 0, -1)); one unit per r in MATCH_DISTANCES_M
  (``match_<axis>_<r>mm``), so every phase stays short.
- ``misset_<axis>`` control (b): the ``pivot_<axis>`` ramps about a centre MISSET_OFFSET_M
  from the phantom point along MISSET_OFFSET_AXIS, so the focal point translates by
  (R - I)(-c), a known amount; this is what a tool-offset error of -c would do.

Two acquisition modes (decisions "REVISION 2"; DESIGN.md section 10). One run file per unit
(one condition's reference + test phases) and rate, named by runfile.paired_run_path with the
unit's runfile.motion_id, so a LIVE and a RAW run of the same unit pair up whatever subset of
conditions each invocation ran. With a real arm or array, one run per invocation (one unit,
one rate):

- ``--mode live`` (default): interrogation pulse only, boards return norms against the
  reference chosen at acquisition; rates config.LIVE_PRFS_HZ. Detection versus angle at the
  operating rate, for every condition.
- ``--mode raw``: every waveform of the interrogation and speckle events (E9 included);
  rates config.RAW_PRFS_HZ (10 Hz is the main one: the ramps are slow). Needed for the gate
  split and the full-aperture analysis. Every raw phase must fit ONE board segment (a second
  segment means minutes of transfer gap mid-motion): the script refuses otherwise
  (``--allow-segments`` overrides).

Nothing is scored here (legacy_pivot_analysis.py reads the run files). Dry run by default (fake arm,
synthetic array); ``--calibration`` is required and the hardware paths need the shared
layer's explicit flags (common/session.py add_device_args).
"""

import argparse
import os

import numpy as np

from common import arm_io, array_io, calibration, config as C, events, geometry as G, runfile, session

EXPERIMENT         = "legacy_pivot"                           # run-file prefix, params key and master folder
MODE               = C.MODE_LIVE                              # default acquisition mode; rates from events.rates(mode)
CONDITIONS         = ("pivot_x", "pivot_y", "stair_x", "stair_y", "match_x", "match_y",
                      "misset_x", "misset_y")                 # run in this order; pivot_z is the optional control
AXES               = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}   # A frame

RAMP_ANGLE_RAD     = C.PIVOT_MAX_RAD                          # rad, ramp amplitude (3 deg)
RAMP_SPEED_RAD_S   = C.PIVOT_SPEED_RAD_S                      # rad/s, cruise angular speed (1 deg/s)
RAMP_ACCEL_RAD_S2  = C.ROT_ACCEL_RAD_S2                       # rad/s^2, peak of the raised-cosine ramps
RAMP_HOLD_S        = C.HOLD_S                                 # s, hold at home and at each extreme
RAMP_SIGNS         = (1, -1)                                  # out to +a, back, out to -a, back
TEST_REPEATS       = C.N_REPEATS                              # ramp cycles in a test phase
REF_REPEATS        = 1                                        # ramp cycles in a reference phase

STAIR_ANGLES_RAD   = np.deg2rad([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])   # rad, staircase levels
STAIR_HOLD_S       = 2.0                                      # s, at each level and at home
STAIR_MODE         = "from_home"                              # "from_home": home -> level -> home, shuffled; "cumulative": levels in order
STAIR_REPEATS      = 1                                        # passes over the levels (from_home only)
STAIR_SEED         = 0                                        # level order of the from_home passes

MATCH_DISTANCES_M  = (0.01, 0.02, 0.04)                       # m, lever arms r whose r * a the translation reproduces

MISSET_OFFSET_M    = 0.003                                    # m, deliberate pivot error
MISSET_OFFSET_AXIS = (0.0, 0.0, 1.0)                          # A frame; must not be parallel to the rotation axis

RECORD_SPECKLE     = None                                     # None: common/events.py RECORD_SPECKLE_EVENTS
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "legacy_pivot")



def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _snap(tr: G.Trajectory, p: np.ndarray, R: np.ndarray) -> G.Trajectory:
    """Set the last sample exactly to (p, R) (removes round-off so pieces join and phases end at home)."""
    tr.p[-1], tr.R[-1] = p, R
    return tr


def match_direction(axis) -> np.ndarray:
    """Direction in which on-axis material on the array side (z < 0) moves for a positive
    rotation about ``axis``: axis x (0, 0, -1).

    :param axis: rotation axis in A, (3,)
    :type axis: sequence
    :returns: unit vector, (3,)
    :rtype: ndarray
    """
    d = np.cross(_unit(axis), [0.0, 0.0, -1.0])
    if np.linalg.norm(d) < 1e-9:
        raise ValueError("rotation about the acoustic axis does not move on-axis material; no matched translation")
    return _unit(d)


def ramps(axis, angle_rad: float = RAMP_ANGLE_RAD, w_max: float = RAMP_SPEED_RAD_S,
          alpha_max: float = RAMP_ACCEL_RAD_S2, hold_s: float = RAMP_HOLD_S, repeats: int = TEST_REPEATS,
          signs: tuple = RAMP_SIGNS, center=(0.0, 0.0, 0.0)) -> G.Trajectory:
    """Rotation ramps out and back about ``axis`` through ``center``, holds at home and at each
    extreme. ``center`` = 0 is the pivot about the phantom point; otherwise the phantom point
    moves by (R - I)(-center).

    :param axis: rotation axis in A, (3,)
    :type axis: sequence
    :param angle_rad: amplitude, rad
    :type angle_rad: float
    :param w_max: cruise angular speed, rad/s
    :type w_max: float
    :param alpha_max: peak angular acceleration, rad/s^2
    :type alpha_max: float
    :param hold_s: hold, s
    :type hold_s: float
    :param repeats: cycles over ``signs``
    :type repeats: int
    :param signs: excursion signs per cycle
    :type signs: tuple of +-1
    :param center: rotation centre in A, (3,) m
    :type center: sequence
    :returns: trajectory starting and ending at home
    :rtype: G.Trajectory
    """
    z, I, c = np.zeros(3), np.eye(3), np.asarray(center, float)
    tr = G.hold(z, I, hold_s)
    for _ in range(repeats):
        for s in signs:
            out = G.rotate(z, I, axis, s * angle_rad, c, w_max, alpha_max)
            tr = tr.then(out).then(G.hold(*out.end(), hold_s))
            back = _snap(G.rotate(*out.end(), axis, -s * angle_rad, c, w_max, alpha_max), z, I)
            tr = tr.then(back).then(G.hold(z, I, hold_s))
    return tr


def translation_ramps(direction, distances_m=MATCH_DISTANCES_M, angle_rad: float = RAMP_ANGLE_RAD,
                      w_max: float = RAMP_SPEED_RAD_S, alpha_max: float = RAMP_ACCEL_RAD_S2,
                      hold_s: float = RAMP_HOLD_S, repeats: int = TEST_REPEATS,
                      signs: tuple = RAMP_SIGNS) -> G.Trajectory:
    """Translation ramps of amplitude r * angle for each r, with speed r * w_max and
    acceleration r * alpha_max, so each has the time course of the rotation ramps
    (geometry.smooth_ramp scales exactly with r).

    :param direction: translation direction in A, (3,)
    :type direction: sequence
    :param distances_m: lever arms r, m
    :type distances_m: sequence of float
    :param angle_rad: rotation amplitude being matched, rad
    :type angle_rad: float
    :param w_max: rotation cruise speed being matched, rad/s
    :type w_max: float
    :param alpha_max: rotation peak acceleration being matched, rad/s^2
    :type alpha_max: float
    :param hold_s: hold, s
    :type hold_s: float
    :param repeats: cycles over ``signs`` per distance
    :type repeats: int
    :param signs: excursion signs
    :type signs: tuple of +-1
    :returns: trajectory starting and ending at home
    :rtype: G.Trajectory
    """
    z, I, u = np.zeros(3), np.eye(3), _unit(direction)
    tr = G.hold(z, I, hold_s)
    for r in distances_m:
        for _ in range(repeats):
            for s in signs:
                tgt = s * r * angle_rad * u
                out = G.move_linear(z, I, tgt, r * w_max, r * alpha_max)
                tr = tr.then(out).then(G.hold(tgt, I, hold_s))
                back = _snap(G.move_linear(tgt, I, z, r * w_max, r * alpha_max), z, I)
                tr = tr.then(back).then(G.hold(z, I, hold_s))
    return tr


def stair_levels(angles_rad=STAIR_ANGLES_RAD, mode: str = STAIR_MODE, repeats: int = STAIR_REPEATS,
                 seed: int = STAIR_SEED) -> list[float]:
    """Order in which the staircase visits its levels.

    :param angles_rad: levels, rad
    :type angles_rad: sequence of float
    :param mode: "from_home" (each level from home and back, shuffled per pass) or "cumulative"
    :type mode: str
    :param repeats: passes (from_home only)
    :type repeats: int
    :param seed: shuffle seed
    :type seed: int
    :returns: levels in visiting order, rad
    :rtype: list of float
    """
    if mode == "cumulative":
        return [float(a) for a in angles_rad]
    if mode != "from_home":
        raise ValueError(f"STAIR_MODE {mode!r}: use 'from_home' or 'cumulative'")
    rng = np.random.default_rng(seed)
    return [float(a) for _ in range(repeats) for a in rng.permutation(np.asarray(angles_rad, float))]


def staircase(axis, angles_rad=STAIR_ANGLES_RAD, mode: str = STAIR_MODE, repeats: int = STAIR_REPEATS,
              hold_s: float = STAIR_HOLD_S, w_max: float = RAMP_SPEED_RAD_S,
              alpha_max: float = RAMP_ACCEL_RAD_S2, seed: int = STAIR_SEED) -> G.Trajectory:
    """Small-angle staircase about ``axis`` through the phantom point, holds at each level.

    :param axis: rotation axis in A, (3,)
    :type axis: sequence
    :param angles_rad: levels, rad
    :type angles_rad: sequence of float
    :param mode: see stair_levels
    :type mode: str
    :param repeats: see stair_levels
    :type repeats: int
    :param hold_s: hold, s
    :type hold_s: float
    :param w_max: angular speed, rad/s
    :type w_max: float
    :param alpha_max: angular acceleration, rad/s^2
    :type alpha_max: float
    :param seed: see stair_levels
    :type seed: int
    :returns: trajectory starting and ending at home
    :rtype: G.Trajectory
    """
    z, I = np.zeros(3), np.eye(3)
    tr = G.hold(z, I, hold_s)
    cur = 0.0
    for lv in stair_levels(angles_rad, mode, repeats, seed):
        if mode == "from_home":
            out = G.rotate(z, I, axis, lv, z, w_max, alpha_max)
            tr = tr.then(out).then(G.hold(*out.end(), hold_s))
            tr = tr.then(_snap(G.rotate(*out.end(), axis, -lv, z, w_max, alpha_max), z, I)).then(G.hold(z, I, hold_s))
        else:
            step = G.rotate(*tr.end(), axis, lv - cur, z, w_max, alpha_max)
            tr = tr.then(step).then(G.hold(*step.end(), hold_s))
            cur = lv
    if mode == "cumulative":
        tr = tr.then(_snap(G.rotate(*tr.end(), axis, -cur, z, w_max, alpha_max), z, I)).then(G.hold(z, I, hold_s))
    return tr


def build_condition(name: str, repeats: int, angle_rad: float = RAMP_ANGLE_RAD, w_max: float = RAMP_SPEED_RAD_S,
                    hold_s: float = RAMP_HOLD_S, match_m=MATCH_DISTANCES_M, misset_m: float = MISSET_OFFSET_M,
                    stair_rad=STAIR_ANGLES_RAD) -> G.Trajectory:
    """Trajectory of one condition, its parameters in ``meta`` (read by legacy_pivot_analysis.py).

    :param name: "<pivot|stair|match|misset>_<x|y|z>"
    :type name: str
    :param repeats: ramp cycles (staircase: passes over the levels)
    :type repeats: int
    :param angle_rad: ramp amplitude, rad
    :type angle_rad: float
    :param w_max: ramp angular speed, rad/s
    :type w_max: float
    :param hold_s: holds, s
    :type hold_s: float
    :param match_m: matched lever arms, m
    :type match_m: sequence of float
    :param misset_m: pivot error of the misset condition, m
    :type misset_m: float
    :param stair_rad: staircase levels, rad
    :type stair_rad: sequence of float
    :returns: trajectory starting and ending at home
    :rtype: G.Trajectory
    """
    kind, _, ax = name.partition("_")
    if ax not in AXES:
        raise ValueError(f"condition {name!r}: axis must be one of {list(AXES)}")
    axis = np.asarray(AXES[ax])
    meta = {"kind": "legacy_pivot", "condition": name, "type": kind, "axis": axis.tolist(), "angle_rad": float(angle_rad),
            "w_max_rad_s": float(w_max), "accel_rad_s2": float(RAMP_ACCEL_RAD_S2), "hold_s": float(hold_s),
            "repeats": int(repeats), "signs": list(RAMP_SIGNS), "center_m": [0.0, 0.0, 0.0]}
    if kind == "pivot":
        tr = ramps(axis, angle_rad, w_max, RAMP_ACCEL_RAD_S2, hold_s, repeats)
    elif kind == "misset":
        c = misset_m * _unit(MISSET_OFFSET_AXIS)
        if np.linalg.norm(np.cross(axis, c)) < 1e-6 * max(misset_m, 1e-12):
            raise ValueError(f"{name}: MISSET_OFFSET_AXIS is parallel to the rotation axis, the focus would not move")
        tr = ramps(axis, angle_rad, w_max, RAMP_ACCEL_RAD_S2, hold_s, repeats, center=c)
        meta["center_m"] = c.tolist()
    elif kind == "match":
        u = match_direction(axis)
        tr = translation_ramps(u, match_m, angle_rad, w_max, RAMP_ACCEL_RAD_S2, hold_s, repeats)
        meta.update(direction=u.tolist(), match_distances_m=[float(r) for r in match_m])
    elif kind == "stair":
        lv = stair_levels(stair_rad, STAIR_MODE, repeats)
        tr = staircase(axis, stair_rad, STAIR_MODE, repeats, STAIR_HOLD_S, w_max, RAMP_ACCEL_RAD_S2)
        meta.update(stair_angles_rad=[float(a) for a in stair_rad], stair_order_rad=lv, stair_mode=STAIR_MODE,
                    hold_s=float(STAIR_HOLD_S))
    else:
        raise ValueError(f"condition {name!r}: kind must be pivot, stair, match or misset")
    tr.meta = meta
    return tr


def units(conditions, match_m=MATCH_DISTANCES_M) -> list[tuple[str, str, dict]]:
    """Phase units: (unit name, condition, build_condition overrides). ``match_<axis>`` gives one
    unit per lever arm so each phase stays within one raw segment.

    :param conditions: condition names
    :type conditions: sequence of str
    :param match_m: lever arms of the match conditions, m
    :type match_m: sequence of float
    :returns: units in run order
    :rtype: list of tuple
    """
    out = []
    for c in conditions:
        if c.startswith("match_"):
            out += [(f"{c}_{r * 1e3:g}mm", c, {"match_m": (float(r),)}) for r in match_m]
        else:
            out.append((c, c, {}))
    return out


def build_phases(prf_hz: float, conditions=CONDITIONS, ref_repeats: int = REF_REPEATS,
                 test_repeats: int = TEST_REPEATS, mode: str = MODE, speckle: bool | None = RECORD_SPECKLE,
                 **kw) -> list[session.PhaseSpec]:
    """``<unit>_ref`` then ``<unit>_test`` for every unit, at one PRF and mode. The phase list
    does not depend on the mode, so live and raw runs of the same arguments pair up.

    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param conditions: condition names
    :type conditions: sequence of str
    :param ref_repeats: reference-phase cycles
    :type ref_repeats: int
    :param test_repeats: test-phase cycles
    :type test_repeats: int
    :param mode: "live" or "raw"
    :type mode: str
    :param speckle: raw only: record the speckle events (None = events.RECORD_SPECKLE_EVENTS)
    :type speckle: bool or None
    :param kw: forwarded to build_condition
    :type kw: dict
    :returns: phases
    :rtype: list of session.PhaseSpec
    """
    return [ph for u in units(conditions, kw.get("match_m", MATCH_DISTANCES_M))
            for ph in unit_phases(prf_hz, u, ref_repeats, test_repeats, mode, speckle, **kw)]


def unit_phases(prf_hz: float, unit: tuple, ref_repeats: int = REF_REPEATS, test_repeats: int = TEST_REPEATS,
                mode: str = MODE, speckle: bool | None = RECORD_SPECKLE, **kw) -> list[session.PhaseSpec]:
    """``<unit>_ref`` and ``<unit>_test`` of one unit (see units): the content of one run file,
    the thing a LIVE and a RAW run pair on.

    :param unit: (unit name, condition, build_condition overrides) from units()
    :type unit: tuple
    :returns: two phases
    :rtype: list of session.PhaseSpec
    """
    name, c, over = unit
    ev = events.event_list(prf_hz, mode, speckle=speckle)
    stair = c.startswith("stair")
    args = {**kw, **over}
    ref = build_condition(c, STAIR_REPEATS if stair else ref_repeats, **args)
    test = build_condition(c, STAIR_REPEATS if stair else test_repeats, **args)
    test.meta["unit"] = ref.meta["unit"] = name
    return [session.PhaseSpec(f"{name}_ref", "reference", ref, ev, prf_hz, mode=mode),
            session.PhaseSpec(f"{name}_test", "test", test, ev, prf_hz, reference_phase=f"{name}_ref", mode=mode)]


def unit_motion_id(unit_name: str, phases: list) -> str:
    """runfile.motion_id of one unit: its name without "_" plus the hash of its commanded paths.

    :param unit_name: e.g. "match_x_20mm"
    :type unit_name: str
    :param phases: the unit's phases
    :type phases: list of session.PhaseSpec
    :returns: motion id, e.g. "matchx20mm-1a2b3c4d"
    :rtype: str
    """
    return runfile.motion_id(unit_name.replace("_", "").replace(".", "p"), [ph.trajectory for ph in phases])


def validate_units(cal_path: str, unit_list: list, prf_hz: float, **kw) -> None:
    """Check every unit against the calibration's envelope (including its clearance) before any
    run, naming the unit that fails; session.run repeats the check (and every other refusal).

    :raises SystemExit: a unit leaves the envelope
    """
    try:
        cal = calibration.load(cal_path, allow_dry_run=True)
    except calibration.CalibrationError:
        return                                                    # session.run reports it
    frames, env, lim = calibration.frames(cal), calibration.envelope(cal), arm_io.default_limits()
    for u in unit_list:
        for ph in unit_phases(prf_hz, u, mode=C.MODE_LIVE, **kw):
            try:
                G.validate_trajectory(ph.trajectory, frames, env, lim)
            except G.EnvelopeError as e:
                raise SystemExit(f"{ph.name}: {e}. Reduce --angle-deg / --match-mm / --misset-mm, or check the "
                                 f"calibration's envelope and clearance ({env.clearance_m} m).") from e


def check_plan(phases: list, n_ch: int, allow_segments: bool = False) -> dict:
    """Print the plan; refuse a raw phase that needs more than one segment (session.plan).

    :param phases: phases
    :type phases: list of session.PhaseSpec
    :param n_ch: stored channels
    :type n_ch: int
    :param allow_segments: only warn
    :type allow_segments: bool
    :returns: session.plan output
    :rtype: dict
    """
    plan = session.plan(phases, n_ch)
    bad = []
    for ph in phases:
        pl = plan[ph.name]
        print(f"{ph.name:22s} {ph.mode:4s} {ph.trajectory.duration_s:6.1f} s  {pl['n_iter']:6d} iterations  "
              f"{pl['n_seg']} segment(s)")
        if ph.mode == C.MODE_RAW and pl["n_seg"] > 1:
            bad.append(f"{ph.name} ({ph.trajectory.duration_s:.0f} s, {pl['n_seg']} segments, "
                       f"{pl['n_per'] / ph.prf_hz:.0f} s per segment)")
    if bad:
        msg = ("raw phases longer than one segment (transfer gaps of minutes mid-motion): " + "; ".join(bad)
               + ". Lower --repeats / --hold-s, split the conditions, or pass --allow-segments.")
        if not allow_segments:
            raise SystemExit(msg)
        print("WARNING: " + msg)
    return plan


def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--mode", choices=C.MODES, default=MODE, help="live (board norms) or raw (all waveforms)")
    ap.add_argument("--prf", type=float, nargs="+", default=None, help="Hz; default events.rates(mode); one file each")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), help="e.g. pivot_x match_x misset_x")
    ap.add_argument("--angle-deg", type=float, default=float(np.rad2deg(RAMP_ANGLE_RAD)), help="ramp amplitude")
    ap.add_argument("--speed-deg-s", type=float, default=float(np.rad2deg(RAMP_SPEED_RAD_S)), help="ramp speed")
    ap.add_argument("--hold-s", type=float, default=RAMP_HOLD_S)
    ap.add_argument("--repeats", type=int, default=TEST_REPEATS, help="test-phase ramp cycles")
    ap.add_argument("--ref-repeats", type=int, default=REF_REPEATS, help="reference-phase ramp cycles")
    ap.add_argument("--match-mm", type=float, nargs="+", default=[r * 1e3 for r in MATCH_DISTANCES_M])
    ap.add_argument("--misset-mm", type=float, default=MISSET_OFFSET_M * 1e3)
    ap.add_argument("--stair-deg", type=float, nargs="+", default=list(np.rad2deg(STAIR_ANGLES_RAD)))
    ap.add_argument("--no-speckle", action="store_true", help="raw mode: interrogation pulse only")
    ap.add_argument("--allow-segments", action="store_true", help="raw: only warn when a phase needs >1 segment")
    ap.add_argument("--save-dir", default=C.SAVE_DIR, help="root of save_data/<day>/ for the paired run names")
    args = ap.parse_args(argv)
    kw = dict(angle_rad=np.deg2rad(args.angle_deg), w_max=np.deg2rad(args.speed_deg_s), hold_s=args.hold_s,
              match_m=[m * 1e-3 for m in args.match_mm], misset_m=args.misset_mm * 1e-3,
              stair_rad=np.deg2rad(args.stair_deg))
    prfs = args.prf or list(events.rates(args.mode))
    unit_list = units(args.conditions, kw["match_m"])
    runs = [(u, prf) for u in unit_list for prf in prfs]          # one run file each
    if (args.robot_host or args.array) and len(runs) > 1:
        raise SystemExit(f"real devices: one run per invocation, this would start {len(runs)} "
                         f"({len(unit_list)} unit(s) {[u[0] for u in unit_list]} x {len(prfs)} rate(s) {prfs}). "
                         "Pass one --prf and one condition (match: one --match-mm).")
    dev = session.devices_from_args(args)
    speckle = False if args.no_speckle else RECORD_SPECKLE
    validate_units(args.calibration, unit_list, prfs[0], **kw)
    n_ch = len(array_io.load_channel_map(max_channels=args.channels, subset=args.channel_set)) \
        if not args.array else len(array_io.load_channel_map())
    plans = [(u, prf, unit_phases(prf, u, args.ref_repeats, args.repeats, args.mode, speckle, **kw)) for u, prf in runs]
    for _, _, phases in plans:
        check_plan(phases, n_ch, args.allow_segments)
    paths = []
    for u, prf, phases in plans:                                  # session.RunAborted (Ctrl-C) propagates
        mid = unit_motion_id(u[0], phases)
        out = args.out
        if out and len(runs) > 1:
            stem, ext = os.path.splitext(out)
            out = f"{stem}_{u[0]}_{prf:g}hz{ext}"
        out = out or runfile.paired_run_path(EXPERIMENT, mid, args.mode, prf, base=args.save_dir)
        params = {EXPERIMENT: {"mode": args.mode, "prf_hz": prf, "motion_id": mid, "unit": u[0], "condition": u[1],
                           "ref_repeats": args.ref_repeats, "test_repeats": args.repeats,
                           "ramp_angle_rad": kw["angle_rad"], "ramp_speed_rad_s": kw["w_max"],
                           "ramp_accel_rad_s2": RAMP_ACCEL_RAD_S2, "hold_s": args.hold_s,
                           "match_distances_m": kw["match_m"], "misset_offset_m": kw["misset_m"],
                           "misset_axis": list(MISSET_OFFSET_AXIS), "stair_angles_rad": list(kw["stair_rad"]),
                           "stair_mode": STAIR_MODE}}
        path = session.run(EXPERIMENT, phases, dev, args.calibration, out, params)
        print(path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    main()
