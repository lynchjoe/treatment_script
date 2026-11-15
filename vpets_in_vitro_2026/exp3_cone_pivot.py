"""Experiment 3, cone pivot about the fiducial: the phantom tilts through every azimuth about the
calibrated phantom point (the fiducial, at the array focus) without translating there.

Mental model: the phantom hangs from a rod whose home direction is CONE_AXIS_A (array y, bench
vertical). The fiducial stays fixed while the rod's axis sweeps a cone of half-angle CONE_HALF_ANGLE_RAD
about its home direction, so the flange moves round a small circle and the phantom leans toward every
azimuth in turn, with no spin about the rod (geometry.cone_pivot). The tilt spirals out over CONE_RAMP_S
while the azimuth already advances, stays at the half-angle for CONE_REVS revolutions of CONE_PERIOD_S,
then spirals in; the path starts and ends at rest at home.

One invocation = one mode (at one PRF unless arm only) = one run file. Phases as experiment 2:
STILL_SETTLE_S with the arm still at home, REF_STILL_S still reference at home (full waveforms; live:
its medoid goes to the boards), the cone (live: one board norm per pulse; raw: full waveforms), then in
live mode STILL_SETTLE_S + DRIFT_STILL_S still at home with the interrogation waveforms fetched (role
config.ROLE_DRIFT). Mode "armonly" (external imager): one phase, STILL_SETTLE_S still, the cone,
ARMONLY_TAIL_S held at home; no array and no supply are ever connected (session.NullSource) and the file
holds no waveforms or board norms.

Runs: motion id runfile.motion_id("cone-r<repeat>", paths); files exp3_cone-r<n>-<hash>_<mode>_<rate>hz_HHMMSS.h5
(arm only: exp3_cone-r<n>-<hash>_armonly_HHMMSS.h5). The commanded tilt and azimuth of every sample are
geometry.cone_angles(trajectory_meta, n), or follow from trajectory/rotvec (tilt = |rotvec|). The arm log
holds the actual and commanded tool pose and the logged phantom point (p_m, rotvec), for scoring against
the LOGGED tilt and azimuth with the logged fiducial displacement as a covariate. Each raw phase must fit
ONE board segment (check_plan); RAW_NO_SPECKLE or --no-speckle records the interrogation pulse only.

Dry run (fake arm, synthetic array; nothing physical)::

    ~/.venvs/vpets_in_vitro/bin/python exp3_cone_pivot.py --calibration /tmp/cal_dry.json --mode live --rate 10 --channels 32
    ~/.venvs/vpets_in_vitro/bin/python exp3_cone_pivot.py --calibration /tmp/cal_dry.json --mode raw --rate 100 --no-speckle --channels 32
    ~/.venvs/vpets_in_vitro/bin/python exp3_cone_pivot.py --calibration /tmp/cal_dry.json --mode armonly --plan

Hardware needs --robot-host (real calibration for that host) and/or --array; the HV supply only the
layer's flags (--power-supply --ps-voltage --ps-current, typed ENABLE inside the run; DESIGN.md 11).
One run per invocation; every motion needs the typed "go". The pivot experiment that used to be
experiment 3 is legacy_pivot.py.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from common import array_io, config as C, events as EV, geometry as G, runfile, session

EXPERIMENT          = "exp3"
REGIME              = "cone"                                          # motion id prefix: "cone-r<repeat>-<hash>"
MODES               = (C.MODE_LIVE, C.MODE_RAW, C.MODE_ARM_ONLY)        # armonly: the cone on the arm, no array, no supply

# ---- cone (geometry.cone_pivot); every value a PLACEHOLDER pending the operator --------
CONE_HALF_ANGLE_RAD = np.deg2rad(1.0)                                 # rad, tilt of the rod from home at full lean
CONE_AXIS_A         = (0.0, 1.0, 0.0)                                 # unit vector in A: the rod's home direction (array y, bench vertical)
CONE_PERIOD_S       = 20.0                                            # s per azimuth revolution
CONE_REVS           = 3                                               # revolutions at the full half-angle
CONE_RAMP_S         = 5.0                                             # s, spiral out (tilt 0 -> half-angle while the azimuth advances); the same in
CONE_DIRECTION      = 1                                               # +1 / -1, sense of the azimuth about CONE_AXIS_A (right hand)

# ---- still sets ----------------------------------------------------------------------
REF_STILL_S         = 10.0                                            # s, still reference at home before the cone
DRIFT_STILL_S       = 10.0                                            # s, still set at home after the cone (live only)
STILL_SETTLE_S      = 5.0                                             # s, arm still at home, nothing commanded, before each still set records
ARMONLY_TAIL_S      = 3.0                                             # s, arm-only run: hold at home after the cone (streamed)

# ---- acquisition ---------------------------------------------------------------------
RAW_NO_SPECKLE      = False                                           # raw runs record the interrogation pulse only (as --no-speckle)
DRY_ARM_NOISE_M     = 10e-6                                           # m, fake-arm pose noise (FakeURArm default is 1 um)
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "exp3_cone_pivot")


def cone_trajectory(half_angle_rad: float | None = None, axis=None, period_s: float | None = None,
                    revs: int | None = None, ramp_s: float | None = None, direction: int | None = None
                    ) -> G.Trajectory:
    """The cone pivot of the test phase (geometry.cone_pivot), with its peaks added to the meta.

    The phantom point stays at home; R(t) tilts the body axis by theta toward azimuth phi with no twist
    about it. peak_ang_speed_rad_s / peak_ang_accel_rad_s2 are the finite-difference maxima
    geometry.validate_trajectory checks (angle of R_i^T R_(i+1) per sample; second difference of rotvec).

    :param half_angle_rad: CONE_HALF_ANGLE_RAD override
    :type half_angle_rad: float or None, rad
    :param axis: CONE_AXIS_A override (normalised by geometry.cone_frame)
    :type axis: sequence of 3 float or None
    :param period_s: CONE_PERIOD_S override, s per revolution
    :type period_s: float or None, s
    :param revs: CONE_REVS override
    :type revs: int or None
    :param ramp_s: CONE_RAMP_S override
    :type ramp_s: float or None, s
    :param direction: CONE_DIRECTION override, +1 / -1
    :type direction: int or None
    :returns: trajectory starting and ending at rest at home; meta from geometry.cone_pivot plus
        peak_ang_speed_rad_s, peak_ang_accel_rad_s2
    :rtype: G.Trajectory
    :raises ValueError: bad parameters (geometry.cone_pivot)
    """
    tr = G.cone_pivot(CONE_AXIS_A if axis is None else axis,
                      float(CONE_HALF_ANGLE_RAD if half_angle_rad is None else half_angle_rad),
                      float(CONE_PERIOD_S if period_s is None else period_s), int(CONE_REVS if revs is None else revs),
                      float(CONE_RAMP_S if ramp_s is None else ramp_s),
                      int(CONE_DIRECTION if direction is None else direction))
    dt = 1.0 / tr.rate_hz
    w = G.rot_angle(np.swapaxes(tr.R[:-1], -1, -2) @ tr.R[1:]) / dt            # (n - 1,) rad/s
    alpha = np.linalg.norm(np.diff(tr.rotvec, 2, axis=0), axis=1) / dt**2      # (n - 2,) rad/s^2
    tr.meta.update(peak_ang_speed_rad_s=float(w.max()), peak_ang_accel_rad_s2=float(alpha.max()))
    return tr


CONE_PARAM_KEYS = ("kind", "axis", "e1", "e2", "half_angle_rad", "period_s", "revs", "ramp_s", "direction",
                   "azimuth_rate_rad_s", "n_ramp", "n_rev", "i_motion0", "i_motion1", "segments", "duration_s",
                   "peak_ang_speed_rad_s", "peak_ang_accel_rad_s2")   # trajectory_meta keys copied to params as cone_<key>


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


def build_phases(prf_hz: float, events: list, mode: str = C.MODE_LIVE, repeat: int = 1
                 ) -> tuple[list[session.PhaseSpec], dict]:
    """Still reference, cone, and (live) still drift phase at one PRF in one mode, plus params["exp3"].

    The reference and test trajectories do not depend on mode or PRF (pairing). The still phases
    carry settle_s = STILL_SETTLE_S (session waits that long, arm still at home, before recording).

    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param events: events per iteration (events.event_list(prf_hz, mode))
    :type events: list of EventSpec
    :param mode: "live" or "raw"
    :type mode: str
    :param repeat: run repeat number (motion id "cone-r<repeat>")
    :type repeat: int
    :returns: (phases, params["exp3"])
    :rtype: tuple
    """
    if mode not in (C.MODE_LIVE, C.MODE_RAW):
        raise ValueError(f"mode {mode!r}: build_phases is for live / raw (arm only: build_armonly_phases)")
    test, ref = cone_trajectory(), still_trajectory(REF_STILL_S, "reference_still")
    drift = mode == C.MODE_LIVE
    phases = [session.PhaseSpec("reference", "reference", ref, events, prf_hz, mode=mode, settle_s=STILL_SETTLE_S),
              session.PhaseSpec("test", "test", test, events, prf_hz, reference_phase="reference", mode=mode)]
    if drift:
        phases.append(session.PhaseSpec("drift", C.ROLE_DRIFT, still_trajectory(DRIFT_STILL_S, "drift_still"), events,
                                        prf_hz, reference_phase="reference", mode=mode, settle_s=STILL_SETTLE_S))
    m = test.meta
    params = {"regime": REGIME, "cone": True, "dof": "rotation", "prf_hz": prf_hz, "mode": mode, "repeat": repeat,
              "ref_motion": "still", "ref_still_s": REF_STILL_S, "drift_still_s": DRIFT_STILL_S, "drift_phase": drift,
              "still_settle_s": STILL_SETTLE_S, "settle_s": {p.name: p.settle_s for p in phases},
              "events": [e.name for e in events]}
    params.update({f"cone_{k}": m[k] for k in CONE_PARAM_KEYS})
    return phases, params


def build_armonly_phases(repeat: int = 1) -> tuple[list[session.PhaseSpec], dict]:
    """The arm-only run: one phase "test" in C.MODE_ARM_ONLY, STILL_SETTLE_S still at home (settle_s),
    the cone, then ARMONLY_TAIL_S held at home, no events and no array program.

    :param repeat: run repeat number (motion id "cone-r<repeat>")
    :type repeat: int
    :returns: (phases, params["exp3"])
    :rtype: tuple
    """
    cone = cone_trajectory()
    tr = cone.then(G.hold(np.zeros(3), np.eye(3), ARMONLY_TAIL_S))
    tr.meta = {**cone.meta, "armonly_tail_s": ARMONLY_TAIL_S, "cone_duration_s": cone.duration_s,
               "duration_s": tr.duration_s}
    phases = [session.PhaseSpec("test", "test", tr, [], 0.0, mode=C.MODE_ARM_ONLY, settle_s=STILL_SETTLE_S)]
    m = tr.meta
    params = {"regime": REGIME, "cone": True, "dof": "rotation", "prf_hz": None, "mode": C.MODE_ARM_ONLY,
              "repeat": repeat, "arm_only": True, "ref_motion": None, "drift_phase": False,
              "still_settle_s": STILL_SETTLE_S, "armonly_tail_s": ARMONLY_TAIL_S, "settle_s": {"test": STILL_SETTLE_S},
              "events": []}
    params.update({f"cone_{k}": m[k] for k in CONE_PARAM_KEYS})
    return phases, params


def motion_id(repeat: int, phases: list[session.PhaseSpec]) -> str:
    """:returns: runfile.motion_id("cone-r<repeat>", commanded paths), e.g. "cone-r1-1a2b3c4d"
    :rtype: str
    """
    return runfile.motion_id(f"{REGIME}-r{repeat}", [p.trajectory for p in phases])


def check_plan(phases: list[session.PhaseSpec]) -> tuple[dict, list[str]]:
    """session.plan at the full stored channel count; problems = raw phases needing > 1 segment
    (a second segment would leave a transfer gap of minutes inside the cone).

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
                            "(CONE_REVS, CONE_PERIOD_S, CONE_RAMP_S, REF_STILL_S), turn the speckle "
                            "events off (RAW_NO_SPECKLE) or lower the rate")
    return pl, problems


def print_plan(mode: str, prf_hz: float | None, events: list, repeat: int) -> list[str]:
    """Durations, iterations and segments of each phase (no device is touched); returns problems."""
    if mode == C.MODE_ARM_ONLY:
        phases, _ = build_armonly_phases(repeat)
    else:
        phases, _ = build_phases(prf_hz, events, mode, repeat)
    pl, problems = check_plan(phases)
    for ph in phases:
        p = pl[ph.name]
        tag = run_tag(motion_id(repeat, phases), mode, prf_hz)
        warn = "  <- MORE THAN ONE SEGMENT" if p["kind"] == "raw" and p["n_seg"] > 1 else ""
        warn += f"  (+ {ph.settle_s:g} s settle at home before recording)" if ph.settle_s else ""
        print(f"{tag:<40} {ph.name:<10} {p['kind']:<9} {ph.acq_duration_s:6.1f} s {p['n_iter']:7d} iter  "
              f"{p['n_seg']} x {p['n_per']}  {len(ph.events)} event(s){warn}")
    return problems


def run_tag(mid: str, mode: str, prf_hz: float | None) -> str:
    """:returns: file-name tag: runfile.paired_tag for live / raw, "<motion id>_armonly" for an arm-only run
    :rtype: str
    """
    return f"{mid}_{C.MODE_ARM_ONLY}" if mode == C.MODE_ARM_ONLY else runfile.paired_tag(mid, mode, prf_hz)


def main(argv: list[str] | None = None) -> list[str]:
    """Run the cone pivot in one mode (at one PRF unless arm only).

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :returns: run-file paths written
    :rtype: list of str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--mode", choices=MODES, required=True,
                    help="live (board norms), raw (all waveforms) or armonly (arm motion only, no array)")
    ap.add_argument("--rate", type=float, default=None, help="PRF, Hz (live / raw; protocol: events.rates(mode))")
    ap.add_argument("--repeat", type=int, default=1, help="run repeat number (motion id cone-r<repeat>)")
    ap.add_argument("--out-dir", default=None, help="directory for the run file (default save_data/<day>)")
    ap.add_argument("--no-speckle", action="store_true", help="raw mode: interrogation pulse only (also RAW_NO_SPECKLE)")
    ap.add_argument("--plan", action="store_true", help="print phase durations and segments, run nothing")
    args = ap.parse_args(argv)

    arm_only = args.mode == C.MODE_ARM_ONLY
    if arm_only:
        bad = [f for f, on in (("--rate", args.rate is not None), ("--array", args.array),
                               ("--power-supply", args.power_supply), ("--no-speckle", args.no_speckle)) if on]
        if bad:
            ap.error(f"--mode armonly never uses the array or the supply: drop {' '.join(bad)}")
        events = []
    else:
        if args.rate is None:
            ap.error("--rate is required for live and raw")
        if args.rate not in EV.rates(args.mode):
            print(f"note: {args.rate:g} Hz is not a protocol rate for {args.mode} mode {EV.rates(args.mode)}")
        events = EV.event_list(args.rate, args.mode, speckle=False if (args.no_speckle or RAW_NO_SPECKLE) else None)
    if args.plan:
        try:
            problems = print_plan(args.mode, args.rate, events, args.repeat)
        except ValueError as exc:
            problems = [str(exc)]
        for p in problems:
            print("PROBLEM:", p)
        return []
    if args.out and args.out_dir:
        ap.error("use --out or --out-dir, not both")
    try:
        phases, params = (build_armonly_phases(args.repeat) if arm_only else
                          build_phases(args.rate, events, args.mode, args.repeat))
    except ValueError as exc:
        ap.error(str(exc))
    _, problems = check_plan(phases)
    if problems:
        ap.error("; ".join(problems))
    devices = session.devices_from_args(args)
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": DRY_ARM_NOISE_M}
    mid = motion_id(args.repeat, phases)
    tag = run_tag(mid, args.mode, args.rate)
    if args.out:
        out = args.out
    elif args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out = os.path.join(args.out_dir, f"{EXPERIMENT}_{tag}.h5")
    else:
        out = runfile.new_run_path(EXPERIMENT, tag)
    if os.path.exists(out):
        ap.error(f"{out} exists; run files are never overwritten")
    print(f"{tag}: " + ", ".join(f"{p.name} {p.acq_duration_s:.1f} s" for p in phases) + f" -> {out}", flush=True)
    path = session.run(EXPERIMENT, phases, devices, args.calibration, out,
                       params={EXPERIMENT: {**params, "motion_id": mid, "run_tag": tag}})
    print(path, flush=True)
    return [path]


if __name__ == "__main__":
    main(sys.argv[1:])
