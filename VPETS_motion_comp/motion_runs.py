"""S2 and S3: the two arm runs of one site that no other script covers (DESIGN.md S2, S3).

One invocation = one stage = one run file (common/runfile.py layout), as
``vpets_in_vitro_2026/exp2_respiration.py``, from which the phase building is copied.

``s2`` (motion imaging, one run per probe angle). ``--angle`` (deg, the holder tick the probe is
set to for this run) is required: it goes into the run's params (``angle_deg``) and its name, and
ge_capture.check_arm_link / targets.check_clips refuse a clip whose angle differs. Arm only: no array and no supply are ever
connected (session.NullSource, as exp2 ``armonly``). One phase "test" in config.MODE_ARM_ONLY:
STILL_SETTLE_S still at home (settle_s), the S2_BREATHS identical breaths of
``breathing.imaging_trajectory_no_variation``, then ARMONLY_TAIL_S held at home. The phase's
``trajectory_meta`` is the breathing meta (kind "resp", ``breath_variation`` False, ``move_s`` =
one excursion), which is what ``ge_capture.arm_run_breathing`` reads into a clip's sidecar and
``targets.check_clips`` refuses on (variation on, or a marked breath far from ``move_s``). The run
file goes straight into the day folder, so the bare name typed at ge_capture's "arm-run file"
prompt resolves (``ge_capture.resolve_arm_run`` looks in the clip folder and its parent). The
name is printed before the arm moves and again after.

``s3`` (reference run). Raw, interrogation pulse only (as exp2 ``raw --no-speckle``), two phases:
"reference" (role "reference"): STILL_SETTLE_S settle, then REF_STILL_S still at home (the D9
comparison set); "test" (role "test"): the S3_BREATHS breaths of ``breathing.resp_trajectory``
with its per-breath variation (seed S3_VAR_SEED). ``references.load_reference_run`` takes the only
raw "test" phase as the recording and the only raw "reference" phase as the still set, both on
event "interrogation". Each raw phase must fit ONE board segment (check_plan): a second segment
would leave a transfer gap of minutes inside the breaths. Both stages check every phase's path
against the calibration's envelope (check_envelope) before any device, and in --plan, which exits 1
on any PROBLEM.

Every run prints the resolved SAVE_DIR first (VPETS_SETTINGS or the in-file default) and records
it in its params (``save_dir``, ``settings_file``).

Names: ``s2_<site>_a<angle>_resp-r<n>-<hash>_armonly_HHMMSS.h5`` (angle as ge_capture.angle_label) and
``s3_<site>_resp-r<n>-<hash>_raw_<rate>hz_HHMMSS.h5`` (hash = runfile.motion_id of the commanded paths).

Dry run (fake arm, synthetic array; nothing physical)::

    ~/.venvs/vpets_in_vitro/bin/python motion_runs.py s2 --site site1 --angle 30 --calibration /tmp/cal_dry.json
    ~/.venvs/vpets_in_vitro/bin/python motion_runs.py s3 --site site1 --rate 100 --calibration /tmp/cal_dry.json --channels 32
    ~/.venvs/vpets_in_vitro/bin/python motion_runs.py s3 --site site1 --rate 100 --calibration /tmp/cal_dry.json --plan

Hardware needs --robot-host (real calibration for that host) and, for s3, --array; the HV supply
only through the layer's flags (--power-supply --ps-voltage --ps-current, typed ENABLE inside the
run; treatment_script CLAUDE.md 2.1: ask Joseph first, every run). s2 refuses --array and
--power-supply. Every motion needs the typed "go" of session.run.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys

import numpy as np

import breathing as BR
import ge_capture as GE
from common import arm_io, array_io, calibration, config as C, events as EV, geometry as G, runfile, session

STAGES              = ("s2", "s3")
REGIME              = "resp"                                          # motion id prefix: "resp-r<repeat>-<hash>"

# ---- S2 motion imaging (arm only) ---------------------------------------------------------
S2_BREATHS          = 5                                               # breaths per angle; the GE clip (ge_capture.CLIP_S) is taken inside them, PLACEHOLDER
ARMONLY_TAIL_S      = 3.0                                             # s, hold at home after the last breath (streamed)

# ---- S3 reference run (raw, interrogation only) ---------------------------------------------
S3_BREATHS          = 10                                              # breaths of the reference recording, PLACEHOLDER (DESIGN.md S3 REF_BREATHS)
S3_VAR_SEED         = 3                                               # per-breath draws (treat.py uses 11 / 12), PLACEHOLDER
REF_STILL_S         = 10.0                                            # s, still reference at home before the breaths (D9 comparison)

# ---- both ------------------------------------------------------------------------------------
STILL_SETTLE_S      = 5.0                                             # s, arm still at home, nothing commanded, before a phase records
DRY_ARM_NOISE_M     = 10e-6                                           # m, fake-arm pose noise
SYNTHETIC_ONLY_FLAGS = {"--channels", "--seed", "--channel-set"}      # synthetic-array flags s2 refuses (it has no array)


def build_s2_phases(breaths: int | None = None, repeat: int = 1) -> tuple[list[session.PhaseSpec], dict]:
    """The S2 arm-only run: one phase "test", settle, identical breaths, tail at home.

    Built as exp2 ``build_armonly_phases`` with the breaths from
    ``breathing.imaging_trajectory_no_variation``; the phase meta keeps the breathing meta's keys
    (kind "resp", breath_variation, move_s) at top level, where ge_capture.arm_run_breathing reads them.

    :param breaths: breaths (None: S2_BREATHS)
    :type breaths: int or None
    :param repeat: run repeat number (motion id "resp-r<repeat>")
    :type repeat: int
    :returns: (phases, params for the run file)
    :rtype: tuple
    """
    n = int(S2_BREATHS if breaths is None else breaths)
    br = BR.imaging_trajectory_no_variation(n)
    tr = br.then(G.hold(np.zeros(3), np.eye(3), ARMONLY_TAIL_S))
    tr.meta = {**br.meta, "armonly_tail_s": ARMONLY_TAIL_S, "breaths_duration_s": br.duration_s,
               "duration_s": tr.duration_s}
    phases = [session.PhaseSpec("test", "test", tr, [], 0.0, mode=C.MODE_ARM_ONLY, settle_s=STILL_SETTLE_S)]
    params = {"stage": "s2", "regime": REGIME, "resp": True, "dof": "translation", "prf_hz": None,
              "mode": C.MODE_ARM_ONLY, "repeat": repeat, "arm_only": True, "ref_motion": None,
              "still_settle_s": STILL_SETTLE_S, "armonly_tail_s": ARMONLY_TAIL_S,
              "settle_s": {"test": STILL_SETTLE_S}, "events": [], "breaths": n,
              "path_function": "breathing.imaging_trajectory_no_variation"}
    params.update({f"resp_{k}": tr.meta[k] for k in BR.RESP_PARAM_KEYS})
    return phases, params


def build_s3_phases(prf_hz: float, events: list, breaths: int | None = None, repeat: int = 1
                    ) -> tuple[list[session.PhaseSpec], dict]:
    """The S3 reference run: still reference at home, then the varied breaths, both raw.

    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param events: events per iteration (interrogation only: events.event_list(prf, "raw", speckle=False))
    :type events: list of EventSpec
    :param breaths: breaths (None: S3_BREATHS)
    :type breaths: int or None
    :param repeat: run repeat number (motion id "resp-r<repeat>")
    :type repeat: int
    :returns: (phases, params for the run file)
    :rtype: tuple
    """
    n = int(S3_BREATHS if breaths is None else breaths)
    test = BR.resp_trajectory(cycles=n, seed=S3_VAR_SEED)
    ref = BR.still_trajectory(REF_STILL_S, "reference_still")
    phases = [session.PhaseSpec("reference", "reference", ref, events, prf_hz, mode=C.MODE_RAW,
                                settle_s=STILL_SETTLE_S),
              session.PhaseSpec("test", "test", test, events, prf_hz, reference_phase="reference", mode=C.MODE_RAW)]
    params = {"stage": "s3", "regime": REGIME, "resp": True, "dof": "translation", "prf_hz": prf_hz,
              "mode": C.MODE_RAW, "repeat": repeat, "ref_motion": "still", "ref_still_s": REF_STILL_S,
              "still_settle_s": STILL_SETTLE_S, "settle_s": {p.name: p.settle_s for p in phases},
              "events": [e.name for e in events], "breaths": n, "var_seed": S3_VAR_SEED,
              "path_function": "breathing.resp_trajectory"}
    params.update({f"resp_{k}": test.meta[k] for k in BR.RESP_PARAM_KEYS})
    return phases, params


def motion_id(repeat: int, phases: list[session.PhaseSpec]) -> str:
    """Motion id of the commanded paths.

    :param repeat: run repeat number
    :type repeat: int
    :param phases: phases
    :type phases: list of session.PhaseSpec
    :returns: runfile.motion_id("resp-r<repeat>", commanded paths), e.g. "resp-r1-1a2b3c4d"
    :rtype: str
    """
    return runfile.motion_id(f"{REGIME}-r{repeat}", [p.trajectory for p in phases])


def run_tag(site: str, mid: str, stage: str, prf_hz: float | None, angle_deg: float | None = None) -> str:
    """File-name tag after the stage.

    :param site: site name
    :type site: str
    :param mid: motion_id output
    :type mid: str
    :param stage: "s2" or "s3"
    :type stage: str
    :param prf_hz: s3 rate, Hz; None for s2
    :type prf_hz: float or None
    :param angle_deg: s2 probe angle, deg (required for s2)
    :type angle_deg: float or None
    :returns: "<site>_a<angle>_<motion id>_armonly" (s2) or "<site>_<runfile.paired_tag>" (s3)
    :rtype: str
    """
    if stage == "s2":
        return f"{site}_a{GE.angle_label(angle_deg)}_{mid}_{C.MODE_ARM_ONLY}"
    return f"{site}_{runfile.paired_tag(mid, C.MODE_RAW, prf_hz)}"


def check_plan(phases: list[session.PhaseSpec]) -> tuple[dict, list[str]]:
    """session.plan at the full stored channel count; problems = raw phases needing > 1 segment.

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
            problems.append(f"raw phase {ph.name}: {ph.acq_duration_s:.1f} s at {ph.prf_hz:g} Hz needs {p['n_seg']} "
                            f"segments (one holds {p['n_per'] / ph.prf_hz:.0f} s); fewer breaths or a lower rate")
    return pl, problems


def check_envelope(phases: list[session.PhaseSpec], calibration_path: str, real_arm: bool) -> list[str]:
    """Every phase's path against the session envelope of the calibration (geometry.validate_trajectory
    with arm_io.default_limits, as session.run does), before any device: the D10 breaths with
    per-breath variation peak near the envelope's speed limit.

    :param phases: phases
    :type phases: list of session.PhaseSpec
    :param calibration_path: calibration.json
    :type calibration_path: str
    :param real_arm: a real arm is named (a dry-run calibration is then refused)
    :type real_arm: bool
    :returns: problems, one per refused phase
    :rtype: list of str
    """
    cal = calibration.load(calibration_path, allow_dry_run=not real_arm)
    frames, env, limits = calibration.frames(cal), calibration.envelope(cal), arm_io.default_limits()
    problems = []
    for ph in phases:
        try:
            G.validate_trajectory(ph.trajectory, frames, env, limits)
        except G.EnvelopeError as exc:
            problems.append(f"phase {ph.name} outside the session envelope of {calibration_path}: {exc}")
    return problems


def print_plan(stage: str, phases: list[session.PhaseSpec], tag: str) -> list[str]:
    """Durations, iterations and segments of each phase (no device is touched).

    :param stage: "s2" or "s3"
    :type stage: str
    :param phases: phases
    :type phases: list of session.PhaseSpec
    :param tag: run_tag output
    :type tag: str
    :returns: problems
    :rtype: list of str
    """
    pl, problems = check_plan(phases)
    for ph in phases:
        p = pl[ph.name]
        warn = "  <- MORE THAN ONE SEGMENT" if p["kind"] == "raw" and p["n_seg"] > 1 else ""
        warn += f"  (+ {ph.settle_s:g} s settle at home before recording)" if ph.settle_s else ""
        print(f"{stage} {tag:<44} {ph.name:<10} {p['kind']:<9} {ph.acq_duration_s:6.1f} s {p['n_iter']:7d} iter  "
              f"{p['n_seg']} x {p['n_per']}  {len(ph.events)} event(s){warn}")
    m = phases[-1].trajectory.meta
    print(f"{stage} breaths: {m['cycles']}, excursion (move_s) {m['move_s']:.2f} s, period {m['period_s']:g} s, "
          f"variation {m['breath_variation']}, peak speed {m['peak_speed_m_s'] * 1e3:.1f} mm/s")
    return problems


def fresh_path(out_dir: str, stem: str) -> str:
    """``<out_dir>/<stem>_HHMMSS.h5`` (``_<k>`` added if taken): S2 repeats one path per angle, so the
    motion id alone would collide.

    :param out_dir: directory, created if missing
    :type out_dir: str
    :param stem: name before the time
    :type stem: str
    :returns: a path that does not exist
    :rtype: str
    """
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"{stem}_{datetime.datetime.now().strftime('%H%M%S')}")
    path, k = base + ".h5", 1
    while os.path.exists(path):
        path, k = f"{base}_{k}.h5", k + 1
    return path


def _banner(text: str) -> None:
    print("=" * 78 + f"\n{text}\n" + "=" * 78, flush=True)


def main(argv: list[str] | None = None) -> list[str]:
    """Run one S2 or S3 arm run (module docstring).

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :returns: run-file paths written ([] for --plan)
    :rtype: list of str
    :raises SystemExit: a refused argument, or (exit 1) --plan reported a PROBLEM
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=STAGES, help="s2: motion imaging, arm only; s3: reference run, raw")
    session.add_device_args(ap)
    ap.add_argument("--site", required=True, help="site name (no '_', '/' or spaces)")
    ap.add_argument("--rate", type=float, default=None, help="s3: PRF, Hz (s2 takes none)")
    ap.add_argument("--angle", type=float, default=None, help="s2 (required): probe angle of this run, deg")
    ap.add_argument("--breaths", type=int, default=None, help="breaths (default S2_BREATHS / S3_BREATHS)")
    ap.add_argument("--repeat", type=int, default=1, help="run repeat number (motion id resp-r<repeat>)")
    ap.add_argument("--out-dir", default=None, help="directory for the run file itself (default save_data/<day>)")
    ap.add_argument("--plan", action="store_true", help="print phase durations and segments, run nothing")
    argv = sys.argv[1:] if argv is None else list(argv)
    args = ap.parse_args(argv)
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})",
          flush=True)
    if any(ch in args.site for ch in "_/ ") or not args.site:
        ap.error("--site must be non-empty without '_', '/' or spaces")
    if args.breaths is not None and args.breaths < 1:
        ap.error("--breaths must be >= 1")

    if args.stage == "s2":
        given = {a.split("=")[0] for a in argv if a.startswith("--")}
        bad = [f for f, on in (("--rate", args.rate is not None), ("--array", args.array),
                               ("--power-supply", args.power_supply)) if on]
        bad += sorted(SYNTHETIC_ONLY_FLAGS & given)
        if bad:
            ap.error(f"s2 is arm only and never uses the array or the supply: drop {' '.join(bad)}")
        if args.angle is None:
            ap.error("s2 needs --angle (the probe angle this run is imaged at)")
        try:
            GE.angle_label(args.angle)
        except ValueError as exc:
            ap.error(str(exc))
        events: list = []
    else:
        if args.angle is not None:
            ap.error("--angle is for s2 only")
        if args.rate is None:
            ap.error("s3 needs --rate")
        if args.rate not in EV.rates(C.MODE_RAW):
            print(f"note: {args.rate:g} Hz is not a protocol raw rate {EV.rates(C.MODE_RAW)} "
                  "(fine with the interrogation pulse only)")
        events = EV.event_list(args.rate, C.MODE_RAW, speckle=False)
    try:
        phases, params = (build_s2_phases(args.breaths, args.repeat) if args.stage == "s2" else
                          build_s3_phases(args.rate, events, args.breaths, args.repeat))
    except ValueError as exc:
        ap.error(str(exc))
    mid = motion_id(args.repeat, phases)
    tag = run_tag(args.site, mid, args.stage, args.rate, args.angle)
    if args.plan:
        problems = print_plan(args.stage, phases, tag)
        try:
            env_problems = check_envelope(phases, args.calibration, args.robot_host is not None)
            print(f"{args.stage} envelope: " + ("REFUSED" if env_problems else "within") + f" ({args.calibration})")
        except (OSError, ValueError) as exc:
            env_problems = [f"envelope not checked: {args.calibration}: {exc}"]
        for p in problems + env_problems:
            print("PROBLEM:", p)
        if problems or env_problems:
            raise SystemExit(1)
        return []
    if args.out and args.out_dir:
        ap.error("use --out or --out-dir, not both")
    _, problems = check_plan(phases)
    problems += check_envelope(phases, args.calibration, args.robot_host is not None)
    if problems:
        ap.error("; ".join(problems))
    devices = session.devices_from_args(args)
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": DRY_ARM_NOISE_M}
    if args.out:
        out = args.out
    elif args.out_dir:
        out = fresh_path(args.out_dir, f"{args.stage}_{tag}")
    else:
        out = runfile.new_run_path(args.stage, tag)
    if os.path.exists(out):
        ap.error(f"{out} exists; run files are never overwritten")
    if args.stage == "s2":
        _banner(f"S2 ARM-RUN FILE (type this at ge_capture's 'arm-run file' prompt):\n    {os.path.basename(out)}\n"
                f"in {os.path.dirname(os.path.abspath(out))}\nStart the GE take once the breaths have begun; "
                f"mark ONE breath in pigMotion (excursion {phases[0].trajectory.meta['move_s']:.2f} s).")
    print(f"{args.stage} {tag}: " + ", ".join(f"{p.name} {p.acq_duration_s:.1f} s" for p in phases) + f" -> {out}",
          flush=True)
    params.update(site=args.site, motion_id=mid, run_tag=tag, save_dir=C.SAVE_DIR,
                  settings_file=os.environ.get("VPETS_SETTINGS"))
    if args.stage == "s2":
        params["angle_deg"] = float(args.angle)
    path = session.run(args.stage, phases, devices, args.calibration, out, params={args.stage: params})
    if args.stage == "s2":
        _banner(f"S2 ARM-RUN FILE written:\n    {os.path.basename(path)}")
    print(path, flush=True)
    return [path]


if __name__ == "__main__":
    main(sys.argv[1:])
