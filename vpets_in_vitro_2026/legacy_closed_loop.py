"""Legacy closed loop (formerly experiment 2; never run on hardware, superseded by exp2_respiration.py): closed respiration-like loop, multi-configuration classification.

The phantom point follows a tilted elliptical hysteresis loop (common/geometry.py
tilted_ellipse: dwell at end-exhale = home, then inhale and exhale on different branches)
while the stationary array fires. One run file per PRF, each with a ``reference`` phase (a
few cycles) and a ``test`` phase (more cycles) of the same loop.

Two acquisition modes (DESIGN.md section 10), run along the identical commanded path:
- raw: every waveform of the interrogation and speckle events, streamed to disk; what the
  multi-configuration analysis needs. A raw phase must fit ONE board segment (a second
  segment means a transfer gap of minutes), checked with session.plan before anything runs.
- live: interrogation pulse only; the boards hold one reference (medoid of the reference
  phase) and return its norm per pulse: the single-reference dwell result at the real rate.
References for the raw analysis are chosen offline (legacy_closed_loop_analysis.py).

Dry run by default (fake arm, synthetic array): ``--calibration`` is required and the
hardware paths need the shared layer's explicit flags (common/session.py add_device_args).
"""

import argparse

import numpy as np

from common import array_io, config as C, events, geometry as G, runfile, session

EXPERIMENT       = "legacy_loop"                      # file prefix, params key and master folder
MOTION_NAME      = "loop"                             # label; runfile.motion_id appends a hash of the commanded paths

LOOP_PERIOD_S    = C.ELLIPSE_PERIOD_S                 # s, 4 s respiration-like cycle
LOOP_DWELL_FRAC  = C.ELLIPSE_DWELL_FRAC               # of the period, held at end-exhale (home)
LOOP_A_M         = C.ELLIPSE_A_M                      # m, major semi-axis (peak-to-peak 2a along the major axis)
LOOP_B_M         = C.ELLIPSE_B_M                      # m, minor semi-axis (inhale/exhale branch separation 2b)
LOOP_PLANE_E1    = (1.0, 0.0, 0.0)                    # A frame, first in-plane axis (array lateral x)
LOOP_PLANE_E2    = (0.0, 0.0, 1.0)                    # A frame, second in-plane axis (acoustic axis)
LOOP_TILT_RAD    = np.deg2rad(30.0)                   # rad, major axis rotated from E1 toward E2

REF_CYCLES       = C.REF_CYCLES                       # cycles in the reference phase
TEST_CYCLES      = 18                                 # cycles in the test phase, both modes (73.6 s: one raw segment at 50 Hz)

RECORD_SPECKLE   = None                               # raw mode: None -> common/events.py RECORD_SPECKLE_EVENTS
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "legacy_closed_loop")



def loop_axes(plane_e1: tuple = LOOP_PLANE_E1, plane_e2: tuple = LOOP_PLANE_E2,
              tilt_rad: float = LOOP_TILT_RAD) -> tuple[np.ndarray, np.ndarray]:
    """Major (u1) and minor (u2) axes of the loop: the plane basis rotated by the tilt.

    :param plane_e1: first in-plane axis, A frame
    :type plane_e1: tuple (3,)
    :param plane_e2: second in-plane axis, A frame (orthogonalised against e1)
    :type plane_e2: tuple (3,)
    :param tilt_rad: rotation of the major axis from e1 toward e2, rad
    :type tilt_rad: float
    :returns: (u1, u2), unit vectors (3,)
    :rtype: tuple of ndarray
    """
    e1 = np.asarray(plane_e1, float) / np.linalg.norm(plane_e1)
    e2 = np.asarray(plane_e2, float) - np.dot(plane_e2, e1) * e1
    e2 /= np.linalg.norm(e2)
    c, s = np.cos(tilt_rad), np.sin(tilt_rad)
    return c * e1 + s * e2, -s * e1 + c * e2


def loop(n_cycles: int) -> G.Trajectory:
    """The respiration-like loop with this module's constants.

    :param n_cycles: cycles
    :type n_cycles: int
    :returns: trajectory starting and ending at home
    :rtype: G.Trajectory
    """
    u1, u2 = loop_axes()
    return G.tilted_ellipse(u1, u2, a_m=LOOP_A_M, b_m=LOOP_B_M, period_s=LOOP_PERIOD_S,
                            dwell_frac=LOOP_DWELL_FRAC, n_cycles=n_cycles)


def build_phases(prf_hz: float, mode: str, ref_cycles: int = REF_CYCLES, test_cycles: int = TEST_CYCLES,
                 speckle: bool | None = RECORD_SPECKLE) -> list[session.PhaseSpec]:
    """Reference then test phase of the loop at one PRF and mode.

    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param mode: "raw" or "live"
    :type mode: str
    :param ref_cycles: reference-phase cycles
    :type ref_cycles: int
    :param test_cycles: test-phase cycles
    :type test_cycles: int
    :param speckle: raw mode: record the speckle events (None = events.RECORD_SPECKLE_EVENTS)
    :type speckle: bool or None
    :returns: phases
    :rtype: list of session.PhaseSpec
    """
    ev = events.event_list(prf_hz, mode, speckle=speckle)
    return [session.PhaseSpec("reference", "reference", loop(ref_cycles), ev, prf_hz, mode=mode),
            session.PhaseSpec("test", "test", loop(test_cycles), ev, prf_hz, reference_phase="reference", mode=mode)]


def check_segments(phases: list[session.PhaseSpec], n_ch: int) -> dict:
    """Refuse raw phases that need more than one board segment (session.plan decides).

    :param phases: phases
    :type phases: list of session.PhaseSpec
    :param n_ch: stored channels
    :type n_ch: int
    :returns: the plan
    :rtype: dict
    :raises ValueError: a raw phase spans several segments
    """
    pl = session.plan(phases, n_ch)
    for ph in phases:
        p = pl[ph.name]
        if p["kind"] == "raw" and p["n_seg"] > 1:
            raise ValueError(f"raw phase {ph.name} at {ph.prf_hz:g} Hz: {ph.trajectory.duration_s:.1f} s needs "
                             f"{p['n_seg']} segments (one holds {p['n_per']} iterations = "
                             f"{p['n_per'] / ph.prf_hz:.0f} s); use fewer cycles (each {LOOP_PERIOD_S:g} s) "
                             f"or --allow-multi-segment")
    return pl


def params(prf_hz: float, mode: str, ref_cycles: int, test_cycles: int, motion: str = "") -> dict:
    """Loop parameters stored in the run file (legacy_closed_loop_analysis.py reads ``params[EXPERIMENT]``).

    :returns: JSON-able dict
    :rtype: dict
    """
    u1, u2 = loop_axes()
    return {EXPERIMENT: {"prf_hz": prf_hz, "mode": mode, "motion_id": motion, "period_s": LOOP_PERIOD_S,
                     "dwell_frac": LOOP_DWELL_FRAC, "a_m": LOOP_A_M, "b_m": LOOP_B_M, "u1": u1.tolist(),
                     "u2": u2.tolist(), "plane_e1": list(LOOP_PLANE_E1), "plane_e2": list(LOOP_PLANE_E2),
                     "tilt_rad": float(LOOP_TILT_RAD), "ref_cycles": ref_cycles, "test_cycles": test_cycles}}


def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--mode", choices=C.MODES, required=True, help="raw (all waveforms) or live (board norms)")
    ap.add_argument("--prf", type=float, nargs="+", default=None, help="Hz; default events.rates(mode); one file each")
    ap.add_argument("--ref-cycles", type=int, default=REF_CYCLES)
    ap.add_argument("--test-cycles", type=int, default=TEST_CYCLES, help="keep equal across a live/raw pair")
    ap.add_argument("--no-speckle", action="store_true", help="raw mode: interrogation pulse only")
    ap.add_argument("--allow-multi-segment", action="store_true", help="raw mode: accept transfer gaps")
    args = ap.parse_args(argv)
    dev = session.devices_from_args(args)
    prfs = args.prf or list(events.rates(args.mode))
    if (args.robot_host is not None or args.array) and len(prfs) > 1:
        # the layer allows one real-device run per process (DESIGN.md section 11)
        raise SystemExit(f"with a real arm or array, run one rate per invocation: pass a single --prf "
                         f"(e.g. --prf {prfs[0]:g}, then invoke again for the next)")
    speckle = False if args.no_speckle else RECORD_SPECKLE
    n_ch = len(array_io.load_channel_map(max_channels=None if args.array else args.channels))
    runs = []
    for prf in prfs:
        phases = build_phases(prf, args.mode, args.ref_cycles, args.test_cycles, speckle)
        if not args.allow_multi_segment:
            check_segments(phases, n_ch)
        # only runs of the identical commanded loop share this id; session.RunAborted (Ctrl-C) propagates
        motion = runfile.motion_id(MOTION_NAME, [ph.trajectory for ph in phases])
        out = args.out
        if out:
            # keep the paired tag in the name so legacy_closed_loop_analysis.py can pair live and raw runs
            out = out.removesuffix(".h5") + f"_{runfile.paired_tag(motion, args.mode, prf)}.h5"
        out = out or runfile.paired_run_path(EXPERIMENT, motion, args.mode, prf)
        path = session.run(EXPERIMENT, phases, dev, args.calibration, out,
                           params(prf, args.mode, args.ref_cycles, args.test_cycles, motion))
        print(path)
        runs.append(path)
    return runs


if __name__ == "__main__":
    main()
