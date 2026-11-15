"""Experiment 1, motion regimes: does VPETS call the phantom "home" only when it is home?

One invocation = one regime in one acquisition mode at one PRF = one run file (reference
phase, then test phase; live staircases end with a drift phase). Regimes, in the array frame A
(+z = acoustic axis, away from the array; common/geometry.py docstring):

    axial, lateral_x, lateral_y   excursions home -> +EXCURSION_M -> home along A z / x / y,
                                  N_EXCURSIONS times, HOLD_S at home before, between, after
    rotation                      the same about the acoustic axis through the phantom point,
                                  ROT_EXCURSION_RAD (PLACEHOLDER amplitude and speed)
    stair_axial, stair_lateral_x, small steps (STAIR_STEPS_M / STAIR_STEPS_RAD) with holds;
    stair_lateral_y, stair_rotation  STAIR_MODE "from_home" (each step out from home and back,
                                  STAIR_REPEATS times, order shuffled with STAIR_SEED + repeat - 1),
                                  "cumulative" (offsets visited in increasing order, then home) or
                                  "sweep" (servo only: home -> -SWEEP_EXTENT_M, then SWEEP_CYCLES x
                                  (-extent -> +extent -> -extent) at SWEEP_SPEED_M_S with no holds, then
                                  home; home is crossed at cruise speed 2 x SWEEP_CYCLES times;
                                  stair_rotation pivots about ROT_AXIS_A through the phantom point by
                                  +-SWEEP_EXTENT_RAD at SWEEP_ROT_SPEED_RAD_S instead. Labelled segments
                                  in the test phase's trajectory_meta; motion id "<regime>-sweep-r<n>";
                                  see sweep_trajectory)

The reference phase is REF_CYCLES excursions of the same regime. For staircases (which measure
resolution) it is, by STAIR_REF_MOTION:

    "still"      (default) REF_STILL_S at home, arm holding: the stationary set. Its medoid is
                 the reference; the other pulses' distances to it (live_reference/d_set) are the
                 idealised noise floor
    "excursion"  the full-amplitude excursion along the same axis (the protocol the gating code
                 would use before treatment)
    "staircase"  the staircase itself, one visit per step

Staircase motion, by STAIR_MOVE_MODE (translation staircases; never run on hardware):

    "move_pose"  every step is one BLOCKING linear move (armctl move_pose, movel) to the
                 target at STAIR_SPEED_M_S / EXCURSION_ACCEL_M_S2, then STAIR_HOLD_S timed from the
                 moment the move returns, with nothing sent during holds. The still reference and
                 drift phases send no motion command at all; the approach home is a blocking move.
                 The test phase's pulse count comes from an upper bound of the sequence duration
                 (arm_io.plan_duration_bound: armctl's own move timeout + its settle timeout +
                 config.MOVE_OVERHEAD_S per move, plus the holds); the array runs that full count
                 and the arm waits at home once done. stair_rotation is refused in this mode (how
                 movel times a rotation about the phantom point is unverified), as is a reference
                 other than "still"
    "servo"      the precomputed trajectory streamed at 125 Hz, holds included (the comparison)

Live staircases end with a "drift" phase (config.ROLE_DRIFT): DRIFT_STILL_S at home with the
interrogation waveforms fetched (no board norms), scored against the stored reference in
analysis to show whether the stationary noise floor held over the run. A still reference and the
drift phase each start recording only after STILL_SETTLE_S with the arm still at home and nothing
commanded (PhaseSpec.settle_s, stored as the phase attr "settle"): after a move the arm makes
0.1-0.25 mm joint hops for up to ~2.5 s, which must not land in a still set. Each staircase visit is
home -> step -> hold -> home -> hold, so returned-home holds are in the test phase itself. The
threshold is not chosen here: every score is stored, and params["ref_motion"] tells
exp1_analysis.py which rule applies (noise floor for "still", upper cluster otherwise).

Acquisition modes (decisions REVISION 2; DESIGN.md 10). Each motion is run twice along the
identical commanded path:

    live   interrogation pulse only; the reference phase is saved and the boards are given
           its medoid; the test phase returns board norms only; the drift phase (staircases)
           is saved. Rates events.rates("live").
    raw    every waveform of the interrogation and speckle events, streamed to disk. Rates
           events.rates("raw"). Each raw phase must fit ONE board segment (a second segment
           would leave a transfer gap of minutes inside the motion): checked with
           session.plan in --plan and before anything starts. A staircase with STAIR_REPEATS
           = 10 does not fit at 50 Hz and is refused (raw staircases are deferred).

Runs are named with runfile.paired_run_path; the motion id is runfile.motion_id("<regime>-r<repeat>",
commanded paths), e.g. exp1_axial-r1-1a2b3c4d_live_100hz_HHMMSS.h5, so only runs of identical
commanded paths share an id. The paths depend only on the constants and the repeat number
(staircase order seed), not on mode or rate; the one exception is the drift phase, which only
live staircases have, so a live and a raw staircase run never share an id.

Dry run (fake arm, synthetic array; nothing physical)::

    ~/.venvs/vpets_in_vitro/bin/python session_calibration.py --dry-run --yes --offset-mm 0 0 200 --out /tmp/cal_dry.json
    ~/.venvs/vpets_in_vitro/bin/python exp1_motion_regimes.py --calibration /tmp/cal_dry.json --regime axial --mode live --rate 100 --channels 32
    ~/.venvs/vpets_in_vitro/bin/python exp1_motion_regimes.py --calibration /tmp/cal_dry.json --regime axial --mode raw --rate 50 --channels 32 --channel-set rim
    ~/.venvs/vpets_in_vitro/bin/python exp1_motion_regimes.py --calibration /tmp/cal_dry.json --all --channels 32 --out-dir /tmp/exp1
    ~/.venvs/vpets_in_vitro/bin/python exp1_motion_regimes.py --all --plan

Hardware needs ``--robot-host`` (real calibration for that host) and/or ``--array``; the HV
supply only the layer's flags (--power-supply --ps-voltage --ps-current, typed ENABLE inside
the run; DESIGN.md 11), the same in all four experiments. With any real device: ONE run per
invocation (--all and multi-run loops are refused; the layer also refuses a second real run in
one process); every motion needs the typed "go". Ctrl-C raises session.RunAborted after the
layer's cleanup, which ends this script.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from common import arm_io, array_io, config as C, events as EV, geometry as G, runfile, session

EXPERIMENT          = "exp1"

# ---- modes and PRFs: events.rates(mode) = config.LIVE_PRFS_HZ (100, 10) / RAW_PRFS_HZ (50, 10)
MODES               = (C.MODE_LIVE, C.MODE_RAW)

# ---- excursions (translation) --------------------------------------------------------
EXCURSION_M         = C.EXCURSION_M                                   # m, 22.5 mm from home
EXCURSION_SPEED_M_S = C.EXCURSION_SPEED_M_S                           # m/s, cruise speed
EXCURSION_ACCEL_M_S2 = C.MOVE_ACCEL_M_S2                              # m/s^2, peak of the raised-cosine ramp
HOLD_S              = C.HOLD_S                                        # s, at home before, between and after excursions
N_EXCURSIONS        = C.N_REPEATS                                     # excursions per test phase (>= 3)
REF_CYCLES          = C.REF_CYCLES                                    # excursions in the reference phase

# ---- rotation about the acoustic axis: PLACEHOLDERS, set before the hardware run -----
ROT_EXCURSION_RAD   = C.ROT_EXCURSION_RAD                             # rad, 5 deg placeholder (DESIGN.md open question 3)
ROT_SPEED_RAD_S     = C.ROT_SPEED_RAD_S                               # rad/s, 5 deg/s placeholder
ROT_ACCEL_RAD_S2    = C.ROT_ACCEL_RAD_S2                              # rad/s^2
ROT_AXIS_A          = (0.0, 0.0, 1.0)                                 # acoustic axis

# ---- staircase -----------------------------------------------------------------------
STAIR_MODE          = "from_home"                                     # "from_home" | "cumulative" | "sweep"
STAIR_STEPS_M       = np.array([0.25, 0.5, 1.0, 2.0, 3.0]) * 1e-3        # m
STAIR_STEPS_RAD     = np.deg2rad([0.1, 0.25, 0.5, 1.0, 2.0, 4.0])     # rad, PLACEHOLDER rotation analogue
STAIR_REPEATS       = 10                                              # visits per step per run ("from_home"); a raw staircase then needs > 1 segment and is refused
STAIR_SEED          = 1                                               # order seed of repeat 1 (repeat r uses STAIR_SEED + r - 1); order stored in the file
STAIR_HOLD_S        = C.STAIR_HOLD_S                                  # s, at each step and at home
STAIR_SPEED_M_S     = C.STAIR_SPEED_M_S                               # m/s
STAIR_ROT_SPEED_RAD_S = np.deg2rad(2.0)                               # rad/s
STAIR_REF_MOTION    = "still"                                         # "still" | "excursion" | "staircase"
STAIR_MOVE_MODE     = "servo"                                         # "move_pose" (blocking movel per step) | "servo" (streamed)
REF_STILL_S         = 10.0                                            # s, stationary reference set ("still")
DRIFT_STILL_S       = 10.0                                            # s, drift set at home after the test phase (live staircases)
STILL_SETTLE_S      = 5.0                                             # s, arm commanded still at home before a still reference / drift records

# ---- sweep (STAIR_MODE "sweep", staircase regimes, servo only) -------------------------
SWEEP_EXTENT_M      = 3e-3                                            # m, half-extent: the sweep spans -extent .. +extent about home
SWEEP_SPEED_M_S     = 0.005                                           # m/s, cruise speed (home is crossed at this speed)
SWEEP_CYCLES        = 10                                              # cycles of -extent -> +extent -> -extent
SWEEP_EXTENT_RAD    = np.deg2rad(2.0)                                 # rad, stair_rotation half-angle about ROT_AXIS_A
SWEEP_ROT_SPEED_RAD_S = np.deg2rad(2.0)                               # rad/s, stair_rotation cruise angular speed (ramps: ROT_ACCEL_RAD_S2)

# ---- dry runs --------------------------------------------------------------------------
DRY_ARM_NOISE_M     = 10e-6                                           # m, fake-arm pose noise (FakeURArm default is 1 um)
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "exp1_motion_regimes")


AXES_A = {"axial": (0.0, 0.0, 1.0), "lateral_x": (1.0, 0.0, 0.0), "lateral_y": (0.0, 1.0, 0.0),
          "rotation": ROT_AXIS_A}
REGIMES = ("axial", "lateral_x", "lateral_y", "rotation",
           "stair_axial", "stair_lateral_x", "stair_lateral_y", "stair_rotation")


def regime_info(regime: str) -> dict:
    """:param regime: one of REGIMES
    :type regime: str
    :returns: {"base": axial|lateral_x|lateral_y|rotation, "dof": translation|rotation, "staircase": bool, "axis"}
    :rtype: dict
    """
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; choose from {REGIMES}")
    base = regime.removeprefix("stair_")
    return {"base": base, "dof": "rotation" if base == "rotation" else "translation",
            "staircase": regime.startswith("stair_"), "axis": AXES_A[base]}


def excursion_trajectory(regime: str, repeats: int) -> G.Trajectory:
    """Full-amplitude excursions (or rotations) of ``regime``'s base axis.

    :param regime: regime name (a staircase regime gives its base excursion)
    :type regime: str
    :param repeats: excursions
    :type repeats: int
    :returns: trajectory starting and ending at home
    :rtype: G.Trajectory
    """
    info = regime_info(regime)
    if info["dof"] == "rotation":
        return G.rotation_excursion(info["axis"], ROT_EXCURSION_RAD, ROT_SPEED_RAD_S, ROT_ACCEL_RAD_S2,
                                    HOLD_S, repeats)
    return G.excursion(info["axis"], EXCURSION_M, EXCURSION_SPEED_M_S, EXCURSION_ACCEL_M_S2, HOLD_S, repeats)


def _out_and_back(dof: str, axis: tuple, level: float) -> G.Trajectory:
    """Home -> level -> hold -> home -> hold (one staircase visit)."""
    z, I = np.zeros(3), np.eye(3)
    if dof == "rotation":
        out = G.rotate(z, I, axis, level, z, STAIR_ROT_SPEED_RAD_S, ROT_ACCEL_RAD_S2)
        back = G.rotate(*out.end(), axis, -level, z, STAIR_ROT_SPEED_RAD_S, ROT_ACCEL_RAD_S2)
        back.R[-1] = I  # remove round-off so the next piece joins exactly at home
    else:
        u = np.asarray(axis, float)
        out = G.move_linear(z, I, level * u, STAIR_SPEED_M_S, EXCURSION_ACCEL_M_S2)
        back = G.move_linear(level * u, I, z, STAIR_SPEED_M_S, EXCURSION_ACCEL_M_S2)
    return out.then(G.hold(*out.end(), STAIR_HOLD_S)).then(back).then(G.hold(z, I, STAIR_HOLD_S))


def staircase_trajectory(regime: str, mode: str | None = None, repeats: int | None = None,
                         seed: int | None = None) -> G.Trajectory:
    """Small-step staircase along (or about) ``regime``'s axis.

    "from_home": every step is a separate visit from home and back, each step STAIR_REPEATS
    times, order shuffled (so drift and hysteresis do not line up with step size).
    "cumulative": offsets visited in increasing order, then home (common.geometry.staircase).

    :param regime: a stair_* regime
    :type regime: str
    :param mode: STAIR_MODE override
    :type mode: str or None
    :param repeats: STAIR_REPEATS override
    :type repeats: int or None
    :param seed: STAIR_SEED override
    :type seed: int or None
    :returns: trajectory; meta["levels"] (m or rad), meta["order"] = visit sequence
    :rtype: G.Trajectory
    """
    info = regime_info(regime)
    mode = STAIR_MODE if mode is None else mode
    repeats = STAIR_REPEATS if repeats is None else repeats
    seed = STAIR_SEED if seed is None else seed
    levels = np.asarray(STAIR_STEPS_RAD if info["dof"] == "rotation" else STAIR_STEPS_M, float)
    z, I = np.zeros(3), np.eye(3)
    if mode == "from_home":
        order = np.random.default_rng(seed).permutation(np.repeat(levels, repeats))
        tr = G.hold(z, I, STAIR_HOLD_S)
        for lv in order:
            tr = tr.then(_out_and_back(info["dof"], info["axis"], float(lv)))
    elif mode == "cumulative":
        order = np.sort(levels)
        if info["dof"] == "translation":
            tr = G.staircase(info["axis"], order, STAIR_HOLD_S, STAIR_SPEED_M_S, EXCURSION_ACCEL_M_S2)
        else:
            tr, cur = G.hold(z, I, STAIR_HOLD_S), 0.0
            for lv in list(order) + [0.0]:
                r = G.rotate(*tr.end(), info["axis"], lv - cur, z, STAIR_ROT_SPEED_RAD_S, ROT_ACCEL_RAD_S2)
                tr, cur = tr.then(r).then(G.hold(*r.end(), STAIR_HOLD_S)), lv
            tr.R[-1] = I
    elif mode == "sweep":
        raise ValueError("STAIR_MODE 'sweep' is built by sweep_trajectory, not staircase_trajectory")
    else:
        raise ValueError(f"STAIR_MODE {mode!r}: use 'from_home', 'cumulative' or 'sweep'")
    tr.meta = {"kind": f"staircase_{mode}", "dof": info["dof"], "axis": list(info["axis"]),
               "levels": levels.tolist(), "order": [float(v) for v in order], "repeats": repeats, "seed": seed}
    return tr


def sweep_trajectory(regime: str, extent_m: float | None = None, speed_m_s: float | None = None,
                     cycles: int | None = None, extent_rad: float | None = None,
                     speed_rad_s: float | None = None) -> G.Trajectory:
    """Continuous sweep through home along (or about) ``regime``'s axis (STAIR_MODE "sweep").

    Home -> -extent (lead-in), ``cycles`` x (-extent -> +extent -> -extent), -extent -> home
    (return). Translation: every piece is a rest-to-rest geometry.move_linear at the cruise speed
    with EXCURSION_ACCEL_M_S2 ramps. stair_rotation: every piece is a geometry.rotate about
    ROT_AXIS_A through the phantom point (p stays at home, a pivot) at the cruise angular speed with
    ROT_ACCEL_RAD_S2 ramps, each piece starting from the exact rotation at its start angle so
    round-off does not accumulate. No holds, so home is crossed at cruise speed 2 x ``cycles``
    times; the only stops are the ramps at +-extent. One repeated home sample (1 / RTDE rate) at
    each end, since geometry.validate_trajectory requires a path to start and end at rest.

    meta["segments"] labels each piece: "lead_in", "c<NN>_plus" / "c<NN>_minus" (cycle NN from
    1, toward +extent / toward -extent), "return_home"; i0 / i1 are inclusive sample indices and
    t0_s / t1_s the times from the first sample (the first setpoint, stream_result t_first).
    meta["home_crossings_s"] are the times (same origin) at which each pass crosses home (p = 0,
    or angle = 0), interpolated between samples. Translation keys are in m (extent_m, speed_m_s,
    accel_m_s2, from_m / to_m); rotation keys in rad (extent_rad, speed_rad_s, accel_rad_s2,
    from_rad / to_rad, angle signed about meta["axis"]), never both.

    :param regime: stair_axial, stair_lateral_x, stair_lateral_y or stair_rotation
    :type regime: str
    :param extent_m: SWEEP_EXTENT_M override, half-extent (translation only)
    :type extent_m: float or None, m
    :param speed_m_s: SWEEP_SPEED_M_S override, cruise speed (translation only)
    :type speed_m_s: float or None, m/s
    :param cycles: SWEEP_CYCLES override
    :type cycles: int or None
    :param extent_rad: SWEEP_EXTENT_RAD override, half-angle (stair_rotation only)
    :type extent_rad: float or None, rad
    :param speed_rad_s: SWEEP_ROT_SPEED_RAD_S override, cruise angular speed (stair_rotation only)
    :type speed_rad_s: float or None, rad/s
    :returns: trajectory starting and ending at home; MARK_MOVE except the rest samples at the ends
    :rtype: G.Trajectory
    :raises ValueError: not a staircase regime, an override of the other dof, or a non-positive parameter
    """
    info = regime_info(regime)
    if not info["staircase"]:
        raise ValueError(f"STAIR_MODE 'sweep' is built for the stair_* regimes, not {regime}")
    rot = info["dof"] == "rotation"
    if (rot and (extent_m is not None or speed_m_s is not None)) or \
            (not rot and (extent_rad is not None or speed_rad_s is not None)):
        raise ValueError(f"{regime} is a {info['dof']}: pass extent/speed in {'rad' if rot else 'm'}")
    if rot:
        extent = SWEEP_EXTENT_RAD if extent_rad is None else extent_rad
        speed = SWEEP_ROT_SPEED_RAD_S if speed_rad_s is None else speed_rad_s
        accel, unit = ROT_ACCEL_RAD_S2, "rad"
    else:
        extent = SWEEP_EXTENT_M if extent_m is None else extent_m
        speed = SWEEP_SPEED_M_S if speed_m_s is None else speed_m_s
        accel, unit = EXCURSION_ACCEL_M_S2, "m"
    extent, speed, accel = float(extent), float(speed), float(accel)
    cycles = SWEEP_CYCLES if cycles is None else int(cycles)
    if extent <= 0 or speed <= 0 or cycles < 1:
        raise ValueError(f"sweep needs extent > 0, speed > 0, cycles >= 1 (got {extent}, {speed}, {cycles})")
    u, z, I = np.asarray(info["axis"], float), np.zeros(3), np.eye(3)

    def piece(a: float, b: float) -> G.Trajectory:
        if rot:
            return G.rotate(z, G.axis_angle_R(u, a), u, b - a, z, speed, accel)
        return G.move_linear(a * u, I, b * u, speed, accel)

    legs = [("lead_in", 0.0, -extent, None)]
    for c in range(1, cycles + 1):
        legs += [(f"c{c:02d}_plus", -extent, extent, c), (f"c{c:02d}_minus", extent, -extent, c)]
    legs.append(("return_home", -extent, 0.0, None))
    tr, segments, crossings = G.hold(z, I, 0.0), [], []  # one repeated sample: starts at rest
    for label, a, b, c in legs:
        i0 = len(tr) - 1
        tr = tr.then(piece(a, b))
        i1 = len(tr) - 1
        segments.append({"label": label, "kind": "pass" if c else label, "cycle": c, "direction": int(np.sign(b - a)),
                         f"from_{unit}": a, f"to_{unit}": b, "i0": i0, "i1": i1, "t0_s": i0 / tr.rate_hz,
                         "t1_s": i1 / tr.rate_hz})
        if c:
            s = (tr.rotvec[i0:i1 + 1] if rot else tr.p[i0:i1 + 1]) @ u  # (n,) rad about / m along the axis
            k = int(np.flatnonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0])
            crossings.append(float((i0 + k + s[k] / (s[k] - s[k + 1])) / tr.rate_hz))
    tr.p[-1], tr.R[-1] = 0.0, I  # remove round-off so the phase ends exactly at home
    tr = tr.then(G.hold(z, I, 0.0))  # one repeated sample: ends at rest
    tr.meta = {"kind": "sweep", "dof": info["dof"], "axis": list(info["axis"]), f"extent_{unit}": extent,
               f"speed_{unit}_s": speed, f"accel_{unit}_s2": accel, "cycles": cycles,
               "segments": segments, "home_crossings_s": crossings, "duration_s": tr.duration_s}
    if rot:
        tr.meta["center_m"] = [0.0, 0.0, 0.0]
    return tr


def still_trajectory(duration_s: float, kind: str) -> G.Trajectory:
    """Arm holding at home; it is still streamed so the pose is logged.

    :param duration_s: hold time
    :type duration_s: float, s
    :param kind: trajectory_meta "kind" ("reference_still" or "drift_still")
    :type kind: str
    :returns: pure hold at p = 0, R = I
    :rtype: G.Trajectory
    """
    tr = G.hold(np.zeros(3), np.eye(3), duration_s)
    tr.meta = {"kind": kind, "duration_s": duration_s}
    return tr


def staircase_moves(regime: str, order: list, mode: str | None = None) -> list:
    """The blocking moves of a translation staircase: "from_home" = out to each level of
    ``order`` and back home, "cumulative" = each level in turn, then home; STAIR_HOLD_S after each.

    :param regime: a translation stair_* regime
    :type regime: str
    :param order: levels in visit order (staircase_trajectory meta["order"]), m
    :type order: list of float
    :param mode: STAIR_MODE override
    :type mode: str or None
    :returns: moves
    :rtype: list of arm_io.MoveStep
    """
    info = regime_info(regime)
    if info["dof"] != "translation":
        raise ValueError(f"{regime}: blocking-move staircases are translations only")
    mode = STAIR_MODE if mode is None else mode
    u, I = np.asarray(info["axis"], float), np.eye(3)
    home = lambda: arm_io.MoveStep(np.zeros(3), I, STAIR_HOLD_S, 0.0, "home")  # noqa: E731
    steps = []
    for lv in order:
        steps.append(arm_io.MoveStep(float(lv) * u, I, STAIR_HOLD_S, float(lv), "step"))
        if mode == "from_home":
            steps.append(home())
    if mode == "cumulative":
        steps.append(home())
    return steps


def move_plans(regime: str, test: G.Trajectory, ref: G.Trajectory, drift: bool) -> dict:
    """Blocking-move plans of a staircase in "move_pose" mode: test = the staircase's moves
    (initial hold STAIR_HOLD_S at home, as the servo path); reference and drift = no motion.

    :param regime: stair_* regime
    :type regime: str
    :param test: the staircase trajectory (its meta["order"] gives the visits)
    :type test: G.Trajectory
    :param ref: the still reference trajectory
    :type ref: G.Trajectory
    :param drift: a drift phase follows
    :type drift: bool
    :returns: phase name -> arm_io.MovePlan
    :rtype: dict
    """
    if regime_info(regime)["dof"] == "rotation":
        raise ValueError(f"{regime} with STAIR_MOVE_MODE 'move_pose' is not built: how movel times a rotation about "
                         "the phantom point (one velocity for translation and rotation) is unverified; set "
                         "STAIR_MOVE_MODE = 'servo' (EXP1_STAIR_MOVE_MODE)")
    if STAIR_REF_MOTION != "still":
        raise ValueError(f"STAIR_MOVE_MODE 'move_pose' needs STAIR_REF_MOTION 'still' (got {STAIR_REF_MOTION!r}); a moving "
                         "reference would be streamed, mixing modes in one run")
    v, a = STAIR_SPEED_M_S, EXCURSION_ACCEL_M_S2
    steps = staircase_moves(regime, test.meta["order"])
    bound = arm_io.plan_duration_bound(steps, v, a, STAIR_HOLD_S)
    note = (f"{len(steps)} moves x (armctl move_timeout at slider 100 % + armctl settle timeout "
            f"{arm_io.AC_SETTLE_TIMEOUT_S:g} s + MOVE_OVERHEAD_S {C.MOVE_OVERHEAD_S:g} s) + holds; nominal servo "
            f"path {test.duration_s:.1f} s")
    still = lambda tr: arm_io.MovePlan([], v, a, 0.0, tr.duration_s, "arm still, no motion command")  # noqa: E731
    plans = {"test": arm_io.MovePlan(steps, v, a, STAIR_HOLD_S, bound, note), "reference": still(ref)}
    if drift:
        plans["drift"] = still(still_trajectory(DRIFT_STILL_S, "drift_still"))
    return plans


def build_phases(regime: str, prf_hz: float, events: list, mode: str = C.MODE_LIVE,
                 repeat: int = 1) -> tuple[list[session.PhaseSpec], dict]:
    """Reference and test phases (and, for live staircases, the drift phase) for one regime at
    one PRF in one mode, plus the parameters stored in the file. The reference and test
    trajectories do not depend on mode or PRF (pairing).

    :param regime: one of REGIMES
    :type regime: str
    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param events: events per iteration (events.event_list(prf_hz, mode))
    :type events: list of EventSpec
    :param mode: "live" or "raw"
    :type mode: str
    :param repeat: run repeat number (staircase order seed)
    :type repeat: int
    :returns: (phases, params["exp1"])
    :rtype: tuple
    """
    info = regime_info(regime)
    seed = STAIR_SEED + repeat - 1
    sweep = info["staircase"] and STAIR_MODE == "sweep"
    if sweep:
        if STAIR_MOVE_MODE != "servo":
            raise ValueError(f"STAIR_MODE 'sweep' needs STAIR_MOVE_MODE 'servo' (got {STAIR_MOVE_MODE!r}): a continuous "
                             "sweep is one streamed path, not blocking moves (EXP1_STAIR_MOVE_MODE)")
        if STAIR_REF_MOTION == "staircase":
            raise ValueError("STAIR_MODE 'sweep' with STAIR_REF_MOTION 'staircase' is not built; use 'still' or "
                             "'excursion'")
        test = sweep_trajectory(regime)
    elif info["staircase"]:
        test = staircase_trajectory(regime, seed=seed)
    if info["staircase"]:
        if STAIR_REF_MOTION == "still":
            ref = still_trajectory(REF_STILL_S, "reference_still")
        elif STAIR_REF_MOTION == "excursion":
            ref = excursion_trajectory(regime, REF_CYCLES)
        elif STAIR_REF_MOTION == "staircase":
            ref = staircase_trajectory(regime, repeats=1, seed=seed + 1000)
        else:
            raise ValueError(f"STAIR_REF_MOTION {STAIR_REF_MOTION!r}")
    else:
        test, ref = excursion_trajectory(regime, N_EXCURSIONS), excursion_trajectory(regime, REF_CYCLES)
    ref_motion = STAIR_REF_MOTION if info["staircase"] else "excursion"
    drift = info["staircase"] and mode == C.MODE_LIVE
    move_mode = STAIR_MOVE_MODE if info["staircase"] else "servo"
    if move_mode not in ("move_pose", "servo"):
        raise ValueError(f"STAIR_MOVE_MODE {move_mode!r}: use 'move_pose' or 'servo'")
    plans = move_plans(regime, test, ref, drift) if move_mode == "move_pose" else {}
    ref_settle = STILL_SETTLE_S if ref.meta.get("kind") == "reference_still" else 0.0
    phases = [session.PhaseSpec("reference", "reference", ref, events, prf_hz, mode=mode,
                                move_plan=plans.get("reference"), settle_s=ref_settle),
              session.PhaseSpec("test", "test", test, events, prf_hz, reference_phase="reference", mode=mode,
                                move_plan=plans.get("test"))]
    if drift:
        phases.append(session.PhaseSpec("drift", C.ROLE_DRIFT, still_trajectory(DRIFT_STILL_S, "drift_still"), events,
                                        prf_hz, reference_phase="reference", mode=mode, move_plan=plans.get("drift"),
                                        settle_s=STILL_SETTLE_S))
    params = {"regime": regime, **info, "prf_hz": prf_hz, "mode": mode, "repeat": repeat,
              "excursion_m": EXCURSION_M, "excursion_speed_m_s": EXCURSION_SPEED_M_S,
              "excursion_accel_m_s2": EXCURSION_ACCEL_M_S2, "hold_s": HOLD_S, "n_excursions": N_EXCURSIONS,
              "ref_cycles": REF_CYCLES, "rot_excursion_rad": ROT_EXCURSION_RAD, "rot_speed_rad_s": ROT_SPEED_RAD_S,
              "rot_accel_rad_s2": ROT_ACCEL_RAD_S2, "stair_mode": STAIR_MODE,
              "stair_steps_m": STAIR_STEPS_M.tolist(), "stair_steps_rad": np.asarray(STAIR_STEPS_RAD).tolist(),
              "stair_repeats": STAIR_REPEATS, "stair_seed": seed, "stair_hold_s": STAIR_HOLD_S,
              "stair_speed_m_s": STAIR_SPEED_M_S, "stair_rot_speed_rad_s": STAIR_ROT_SPEED_RAD_S,
              "stair_ref_motion": STAIR_REF_MOTION, "ref_motion": ref_motion, "ref_still_s": REF_STILL_S,
              "drift_still_s": DRIFT_STILL_S, "drift_phase": drift, "events": [e.name for e in events],
              "stair_move_mode": move_mode, "stair_accel_m_s2": EXCURSION_ACCEL_M_S2,
              "move_plans": {k: v.meta() for k, v in plans.items()}, "still_settle_s": STILL_SETTLE_S,
              "settle_s": {p.name: p.settle_s for p in phases}, "sweep": sweep}
    if sweep and info["dof"] == "rotation":
        params.update(sweep_dof="rotation", sweep_extent_rad=SWEEP_EXTENT_RAD, sweep_speed_rad_s=SWEEP_ROT_SPEED_RAD_S,
                      sweep_cycles=SWEEP_CYCLES, sweep_accel_rad_s2=ROT_ACCEL_RAD_S2, sweep_axis=list(info["axis"]))
    elif sweep:
        params.update(sweep_dof="translation", sweep_extent_m=SWEEP_EXTENT_M, sweep_speed_m_s=SWEEP_SPEED_M_S,
                      sweep_cycles=SWEEP_CYCLES, sweep_accel_m_s2=EXCURSION_ACCEL_M_S2, sweep_axis=list(info["axis"]))
    return phases, params


def motion_id(regime: str, repeat: int, phases: list[session.PhaseSpec]) -> str:
    """:returns: the paired-run motion id, runfile.motion_id("<regime>-r<repeat>", paths), e.g.
        "stair-lateral-x-r1-1a2b3c4d" (identical for the live and raw runs of these paths); with
        blocking moves "<regime>-movepose-r<repeat>-...", since its trajectories (the nominal servo
        path) equal the servo run's and must not pair with it; a continuous sweep (STAIR_MODE
        "sweep") "<regime>-sweep-r<repeat>-...", so a sweep is told from a stepped run by name
    :rtype: str
    """
    mp = "-movepose" if any(p.move_plan is not None for p in phases) else ""
    sw = "-sweep" if any(p.trajectory.meta.get("kind") == "sweep" for p in phases) else ""
    return runfile.motion_id(f"{regime.replace('_', '-')}{sw}{mp}-r{repeat}", [p.trajectory for p in phases])


def check_plan(phases: list[session.PhaseSpec]) -> tuple[dict, list[str]]:
    """session.plan at the full stored channel count; problems = raw phases needing > 1 segment.

    The board-fill limit is per channel, so the channel count does not change the segment
    length of a streamed raw phase (array_io.segment_plan).

    :param phases: phases
    :type phases: list of session.PhaseSpec
    :returns: (plan, problems)
    :rtype: tuple
    """
    pl = session.plan(phases, len(array_io.load_channel_map()))
    problems = []
    for ph in phases:
        p = pl[ph.name]
        if p["kind"] == "raw" and p["n_seg"] > 1:
            problems.append(f"raw phase {ph.name}: {ph.acq_duration_s:.1f} s at {ph.prf_hz:g} Hz needs "
                            f"{p['n_seg']} segments (one holds {p['n_per'] / ph.prf_hz:.0f} s); shorten the motion "
                            "(STAIR_REPEATS, N_EXCURSIONS, HOLD_S, REF_STILL_S, DRIFT_STILL_S) or lower the rate")
    return pl, problems


def print_plan(regime: str, mode: str, prf_hz: float, events: list, repeat: int) -> list[str]:
    """Durations, iterations and segments of each phase (no device is touched); returns problems."""
    phases, _ = build_phases(regime, prf_hz, events, mode, repeat)
    pl, problems = check_plan(phases)
    for ph in phases:
        p = pl[ph.name]
        warn = "  <- MORE THAN ONE SEGMENT" if p["kind"] == "raw" and p["n_seg"] > 1 else ""
        warn += f"  (+ {ph.settle_s:g} s settle at home before recording)" if ph.settle_s else ""
        how = "" if ph.move_plan is None else (f"  move_pose: {len(ph.move_plan.steps)} moves, bound (nominal servo path "
                                                f"{ph.trajectory.duration_s:.1f} s)" if ph.move_plan.steps else
                                                "  move_pose: arm still")
        print(f"{runfile.paired_tag(motion_id(regime, repeat, phases), mode, prf_hz):<50} {ph.name:<10} "
              f"{p['kind']:<9} {ph.acq_duration_s:6.1f} s {p['n_iter']:7d} iter  "
              f"{p['n_seg']} x {p['n_per']}{warn}{how}")
    return problems


def main(argv: list[str] | None = None) -> list[str]:
    """Run one regime in one mode at one PRF (or, for dry runs, everything).

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :returns: run-file paths written
    :rtype: list of str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--regime", choices=REGIMES)
    ap.add_argument("--mode", choices=MODES, help="live (board norms) or raw (all waveforms)")
    ap.add_argument("--rate", type=float, help="PRF, Hz (protocol: events.rates(mode))")
    ap.add_argument("--repeat", type=int, default=1, help="run repeat number (motion id <regime>_r<repeat>)")
    ap.add_argument("--all", action="store_true", help="every regime, both modes, their rates (dry runs only)")
    ap.add_argument("--out-dir", default=None, help="directory for the run files (default save_data/<day>)")
    ap.add_argument("--no-speckle", action="store_true", help="raw mode: interrogation pulse only (dry runs)")
    ap.add_argument("--plan", action="store_true", help="print phase durations and segments, run nothing")
    args = ap.parse_args(argv)

    events_for = lambda prf, mode: EV.event_list(prf, mode, speckle=False if args.no_speckle else None)  # noqa: E731
    if args.all:
        if args.robot_host or args.array or args.power_supply:
            ap.error("--all is for dry runs only; run hardware regimes one at a time")
        if args.out:
            ap.error("--all writes several files: use --out-dir")
        jobs = [(r, m, prf) for m in MODES for prf in EV.rates(m) for r in REGIMES]
    else:
        if args.regime is None or args.rate is None or args.mode is None:
            ap.error("--regime, --mode and --rate are required (or --all for a dry run)")
        if args.rate not in EV.rates(args.mode):
            print(f"note: {args.rate:g} Hz is not a protocol rate for {args.mode} mode {EV.rates(args.mode)}")
        jobs = [(args.regime, args.mode, args.rate)]
    if args.plan:
        problems = []
        for regime, mode, prf in jobs:
            try:
                problems += print_plan(regime, mode, prf, events_for(prf, mode), args.repeat)
            except ValueError as exc:
                problems.append(f"{regime}: {exc}")
        for p in problems:
            print("PROBLEM:", p)
        return []
    if (args.robot_host or args.array) and len(jobs) > 1:
        ap.error("with a real arm or array run ONE regime/mode/rate per invocation (--regime --mode --rate)")
    if args.out and args.out_dir:
        ap.error("use --out or --out-dir, not both")
    built = []
    for regime, mode, prf in jobs:
        events = events_for(prf, mode)
        try:
            phases, params = build_phases(regime, prf, events, mode, args.repeat)
        except ValueError as exc:
            ap.error(f"{regime}: {exc}")
        _, problems = check_plan(phases)
        if problems:
            ap.error("; ".join(problems))
        built.append((regime, mode, prf, phases, params))
    devices = session.devices_from_args(args)
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": DRY_ARM_NOISE_M}

    paths = []
    for regime, mode, prf, phases, params in built:
        mid = motion_id(regime, args.repeat, phases)
        tag = runfile.paired_tag(mid, mode, prf)
        if args.out:
            out = args.out
        elif args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            out = os.path.join(args.out_dir, f"{EXPERIMENT}_{tag}.h5")
        else:
            out = runfile.paired_run_path(EXPERIMENT, mid, mode, prf)
        if os.path.exists(out):
            ap.error(f"{out} exists; run files are never overwritten")
        print(f"{tag}: " + ", ".join(f"{p.name} {p.acq_duration_s:.1f} s" for p in phases) + f" -> {out}",
              flush=True)
        paths.append(session.run(EXPERIMENT, phases, devices, args.calibration, out,
                                 params={"exp1": {**params, "motion_id": mid, "run_tag": tag}}))
        print(paths[-1], flush=True)
    return paths


if __name__ == "__main__":
    main(sys.argv[1:])
