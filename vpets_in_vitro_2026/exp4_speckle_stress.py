"""exp4: speckle-tracking stress acquisition. Plain driver script; constants at the top.

Most exp4 comparison data come from experiments 1-3 (their RAW runs hold the speckle events;
their LIVE runs hold the classifier as used). This script adds only what they do not produce
(speckle_spec_final.md C.6, C.9): a speed sweep along the acoustic axis and a lateral axis,
from below to above the RF aliasing limit (lambda/4 along-beam per interval = ~6 mm/s axial at
10 Hz), recorded RAW at 10 Hz so the repeat pulses exist and every mode is reported with and
without the velocity doublet. Each test phase is preceded by its own reference phase of the
same motion (decisions "References"). Every raw phase must fit one board segment (no transfer
gap inside a phase); the script refuses otherwise.

``--mode live`` records the SAME commanded phases as a live run (classifier on the boards,
interrogation pulse only) for the paired comparison; both runs are named with
runfile.paired_run_path(experiment, runfile.motion_id(...), mode, prf) so the analysis can match
them. One run per invocation: run the raw and the live run as two separate commands.

Dry run (fake arm, synthetic array; nothing physical):

    ~/.venvs/vpets_in_vitro/bin/python session_calibration.py --dry-run --yes --offset-mm 0 0 200 --out /tmp/cal_dry.json
    ~/.venvs/vpets_in_vitro/bin/python exp4_speckle_stress.py --calibration /tmp/cal_dry.json --speeds-mm-s 25 --axes z --channel-set rim
    ~/.venvs/vpets_in_vitro/bin/python exp4_speckle_stress.py --calibration /tmp/cal_dry.json --speeds-mm-s 25 --axes z --mode live
"""

from __future__ import annotations

import argparse
import sys

from common import config as C, events as EV, geometry as G, runfile, session

EXPERIMENT      = "exp4"
PRF_HZ          = {C.MODE_RAW: 10.0, C.MODE_LIVE: 10.0}   # Hz per mode; the stress is aliasing at the slow rate
AXES            = {"z": (0, 0, 1), "x": (1, 0, 0), "y": (0, 1, 0)}   # array axes available
DEFAULT_AXES    = ("z", "x")                            # acoustic axis; x = worst monostatic decorrelation (SPEC A)
SPEEDS_M_S      = (0.005, 0.010, 0.025)                 # m/s, below / near / far above the RF aliasing limit
DIST_M          = 0.010                                 # m, excursion from home
ACCEL_M_S2      = C.MOVE_ACCEL_M_S2                     # m/s^2
HOLD_S          = 1.0                                   # s, hold at home before, between and after
REF_CYCLES      = C.REF_CYCLES                          # cycles in each reference phase
TEST_REPEATS    = 1                                     # excursions per test phase
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "exp4_speckle_stress")



def motion_id(axes: tuple, speeds: tuple, ph: list) -> str:
    """:returns: runfile.motion_id of the commanded paths (identical for the live and raw runs),
        e.g. "stress-zx-5-25mms-1a2b3c4d"
    :rtype: str
    """
    name = f"stress-{''.join(axes)}-{'-'.join(f'{v * 1e3:g}' for v in speeds)}mms".replace(".", "p")
    return runfile.motion_id(name, [p.trajectory for p in ph])


def phases(axes: tuple, speeds: tuple, mode: str) -> list:
    """Reference then test phase per (axis, speed), all at PRF_HZ[mode].

    :returns: phases
    :rtype: list of session.PhaseSpec
    """
    prf = PRF_HZ[mode]
    if prf not in EV.rates(mode):
        raise ValueError(f"{prf} Hz is not a {mode} rate {EV.rates(mode)}")
    events = EV.event_list(prf, mode)
    out = []
    for a in axes:
        for v in speeds:
            tag = f"{a}_{v * 1e3:g}mm_s"
            mk = lambda reps: G.excursion(AXES[a], dist_m=DIST_M, speed_m_s=v, accel_m_s2=ACCEL_M_S2, hold_s=HOLD_S,
                                          repeats=reps)
            out.append(session.PhaseSpec(f"ref_{tag}", "reference", mk(REF_CYCLES), events, prf, mode=mode))
            out.append(session.PhaseSpec(f"test_{tag}", "test", mk(TEST_REPEATS), events, prf,
                                         reference_phase=f"ref_{tag}", mode=mode))
    return out


def check_one_segment(ph: list, n_ch: int) -> dict:
    """Refuse raw phases that need more than one board segment (minutes of transfer gap).

    :returns: session.plan output
    :rtype: dict
    """
    pl = session.plan(ph, n_ch)
    for p in ph:
        if pl[p.name]["kind"] == "raw" and pl[p.name]["n_seg"] > 1:
            raise SystemExit(f"{p.name}: {pl[p.name]['n_iter']} iterations need {pl[p.name]['n_seg']} segments; "
                             "shorten the motion")
    return pl


_REAL_RUNS_IN_PROCESS = 0     # one real-device run per invocation (DESIGN.md 11)


def main(argv: list | None = None) -> int:
    """One run (one mode, all phases) per call. session.RunAborted (Ctrl-C) propagates.

    :returns: 0
    :rtype: int
    """
    global _REAL_RUNS_IN_PROCESS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--mode", choices=C.MODES, default=C.MODE_RAW, help="raw (speckle + waveforms) or live (paired)")
    ap.add_argument("--axes", default=",".join(DEFAULT_AXES), help="comma list of x, y, z")
    ap.add_argument("--speeds-mm-s", type=float, nargs="+", default=[v * 1e3 for v in SPEEDS_M_S])
    args = ap.parse_args(argv)
    axes = tuple(a.strip() for a in args.axes.split(","))
    if any(a not in AXES for a in axes):
        raise SystemExit(f"axes must be from {list(AXES)}")
    speeds = tuple(v * 1e-3 for v in args.speeds_mm_s)
    dev = session.devices_from_args(args)
    real = bool(dev.arm_host) or bool(dev.real_array)
    if real and _REAL_RUNS_IN_PROCESS:
        raise SystemExit("one real-device run per invocation: run the live and the raw run as two separate commands")
    ph = phases(axes, speeds, args.mode)
    check_one_segment(ph, C.N_ELEMENTS)
    mid = motion_id(axes, speeds, ph)
    out = args.out or runfile.paired_run_path(EXPERIMENT, mid, args.mode, PRF_HZ[args.mode])
    params = {"exp4": {"motion_id": mid, "axes": axes, "speeds_m_s": speeds, "dist_m": DIST_M, "hold_s": HOLD_S,
                       "ref_cycles": REF_CYCLES, "mode": args.mode}}
    _REAL_RUNS_IN_PROCESS += int(real)
    print(session.run(EXPERIMENT, ph, dev, args.calibration, out, params=params))   # RunAborted propagates
    return 0


if __name__ == "__main__":
    sys.exit(main())
