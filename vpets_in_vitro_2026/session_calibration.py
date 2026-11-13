"""Record taught poses and write calibration.json for the VPETS in vitro experiments.

Connects to the UR READ-ONLY (does not press Play, does not stop the program on exit) so
the operator jogs on the pendant; this script only reads poses. With ``--dry-run`` it uses
the fake arm and simulated jogs instead.

Steps: (1) the installed-TCP -> phantom-point offset is given on the command line (measured
on the mount; nothing is changed on the pendant); (2) HOME: jog until the phantom point is
at the array focus; (3) AXIAL: jog the phantom +A z (away from the array along its acoustic
axis) by >= 10 mm without rotating; (4) LATERAL: from home, jog along +A x (the
liverArrayConfig.csv X direction) by >= 10 mm without rotating; (5) the envelope (user-stated;
``--envelope-json`` or prompted, NO defaults; includes the clearance to the array face);
(6) a guided check: the arm moves the phantom 3 mm along +A z and +A x and back and the operator
types which way it moved (a reversed jog aborts; nothing is saved). The file records when it was
made, the robot and ``--mount``. Each recorded pose is the mean
of 0.5 s of logged packets. Refuses to overwrite an existing file unless ``--overwrite``.

    ~/.venvs/vpets_in_vitro/bin/python session_calibration.py --robot-host 192.168.1.12 \
        --offset-mm 0 0 200 --mount 'liver array + phantom v1' --out calibration.json
    ~/.venvs/vpets_in_vitro/bin/python session_calibration.py --dry-run --yes --mount dry --offset-mm 0 0 200 --out /tmp/cal.json
"""

import argparse
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from armctl.core.exceptions import ArmError

from common import arm_io, calibration, checks, config as C, session
from common.geometry import EnvelopeError, Envelope, FenceViolation, RuntimeFence, rot_angle, rotvec_to_R


def scripted_ask(prompt: str) -> str:
    """Dry-run answers: the required word of a prompt, the expected axis answer, else Enter."""
    print(prompt)
    for word in (C.GO_WORD, "write"):
        if f"'{word}'" in prompt:
            return word
    if "away / toward" in prompt:
        return "away"
    if "same / opposite" in prompt:
        return "same"
    return ""

AVERAGE_S        = 0.5                       # s of packets averaged per taught pose
DRY_AXIAL_BASE   = np.array([0.0, -0.015, 0.0])   # m, simulated +A z jog in the fake base frame
DRY_LATERAL_BASE = np.array([0.0, 0.0, 0.015])    # m, simulated +A x jog
DRY_RETURN_JOGS_M = (DRY_LATERAL_BASE, np.array([0.0, 0.0, 0.002]))  # m: first "return" not done yet, then 2 mm off
DRY_PHANTOM      = {"phantom_corners_m": calibration.corners_from_box(np.array([0.2, 0.2, 0.1]), np.zeros(3)),
                    "phantom_face_toward_array": "dry run"}
ENVELOPE_PROMPTS = [  # (field, unit label, scale from unit to SI)
    ("max_excursion_m", "mm (x y z)", 1e-3), ("max_radius_m", "mm", 1e-3), ("max_rotation_rad", "deg", np.pi / 180),
    ("max_speed_m_s", "mm/s", 1e-3), ("max_ang_speed_rad_s", "deg/s", np.pi / 180),
    ("max_accel_m_s2", "mm/s^2", 1e-3), ("max_ang_accel_rad_s2", "deg/s^2", np.pi / 180),
    ("max_tcp_excursion_m", "mm", 1e-3), ("fence_margin_m", "mm", 1e-3), ("fence_margin_rad", "deg", np.pi / 180),
    ("max_tracking_error_m", "mm", 1e-3),
    ("clearance_m", "mm (phantom-to-array gap at home, measured along the acoustic axis)", 1e-3)]


def mean_pose(plog: arm_io.PoseLogger, seconds: float = AVERAGE_S) -> np.ndarray:
    """Mean of the actual TCP poses logged over the next ``seconds``.

    :param plog: running pose logger
    :type plog: arm_io.PoseLogger
    :param seconds: averaging time
    :type seconds: float, s
    :returns: TCP pose, (6,)
    :rtype: ndarray
    """
    n0 = plog.n_rows()
    time.sleep(seconds)
    act = plog.log().actual[n0:]
    if len(act) < 3:
        raise RuntimeError("too few packets to average")
    rot = Rotation.from_rotvec(act[:, 3:]).mean()
    return np.concatenate([act[:, :3].mean(axis=0), rot.as_rotvec()])


def prompt_envelope(ask) -> Envelope:
    """Ask for every envelope field. There is NO default: an empty answer is asked again
    (sukesChip CLAUDE.md 2: movement extents have no operating default and are stated per
    session). Values are checked against the hard caps by calibration.validate.

    :param ask: input-like function
    :type ask: callable
    :returns: envelope
    :rtype: Envelope
    """
    out = {}
    for name, unit, scale in ENVELOPE_PROMPTS:
        n_val = 3 if name == "max_excursion_m" else 1
        while True:
            try:
                txt = ask(f"  {name} [{unit}]{' (x y z)' if n_val == 3 else ''}: ").strip()
            except EOFError:
                raise SystemExit("envelope not stated")
            try:
                vals = np.array([float(v) for v in txt.split()])
            except ValueError:
                vals = np.zeros(0)
            if len(vals) == n_val:
                break
            print(f"    need {n_val} number(s); there is no default")
        out[name] = (vals * scale).tolist() if n_val == 3 else float(vals[0] * scale)
    return Envelope.from_dict(out)


def main(argv=None) -> int:
    """:param argv: arguments (default sys.argv[1:])
    :type argv: list or None
    :returns: exit code
    :rtype: int
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--robot-host", help="UR address (read-only connection)")
    g.add_argument("--dry-run", action="store_true", help="fake arm and simulated jogs")
    ap.add_argument("--out", required=True, help="calibration file to write (no default)")
    ap.add_argument("--mount", required=True, help="description of the array + phantom mount (stored, shown each run)")
    ap.add_argument("--offset-mm", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                    help="phantom point in the installed-TCP frame, mm")
    ap.add_argument("--offset-rotvec-deg", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    help="phantom frame rotation in the TCP frame, rotation vector in deg")
    ap.add_argument("--envelope-json", default=None, help="file with the envelope dict (SI units)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--yes", action="store_true", help="scripted answers (dry run only): go, expected axis answers, "
                                                        "dry-run envelope")
    args = ap.parse_args(argv)
    if args.yes and not args.dry_run:
        raise SystemExit("--yes is only allowed with --dry-run")
    ask = scripted_ask if args.yes else input

    print(__doc__.split("\n\n")[1])
    try:
        return _calibrate(args, ask)
    except (checks.CheckFailed, KeyboardInterrupt, EnvelopeError, FenceViolation, arm_io.PreflightError,
            calibration.CalibrationError, ArmError) as exc:
        print(f"NOT SAVED: {type(exc).__name__}: {exc}")
        return 1


def _wait_home(arm, plog: arm_io.PoseLogger, home: np.ndarray, ask, dry_jogs: list | None) -> None:
    """Ask the operator to jog back to the taught HOME on the pendant; continue only when the
    measured pose is within HOME_TOL_M / HOME_TOL_RAD of it (re-prompt with the distance otherwise)."""
    while True:
        if dry_jogs is not None:                                      # simulated pendant jog (dry run)
            pose = home.copy()
            pose[:3] += dry_jogs.pop(0) if dry_jogs else 0.0
            arm.teleport(pose)
        try:
            ask("[return] Jog the phantom point back to HOME on the pendant (no rotation). Press Enter to measure. ")
        except EOFError:
            raise KeyboardInterrupt("teaching interrupted")
        cur = mean_pose(plog)
        d = float(np.linalg.norm(cur[:3] - home[:3]))
        a = float(rot_angle(rotvec_to_R(home[3:]).T @ rotvec_to_R(cur[3:])))
        print(f"  {d * 1e3:.2f} mm / {np.rad2deg(a):.2f} deg from the taught home "
              f"(needed <= {C.HOME_TOL_M * 1e3:.0f} mm / {np.rad2deg(C.HOME_TOL_RAD):.1f} deg)")
        if d <= C.HOME_TOL_M and a <= C.HOME_TOL_RAD:
            return


def prompt_phantom(ask) -> dict:
    """Phantom size and placement, NO default: sizes along A x, y, z at home (mm), phantom centre
    minus phantom point (mm), and which face is toward the array. Typing 'unknown' at the size
    prompt leaves the corners out (the calibration summary then warns at every run).

    :returns: optional calibration keys
    :rtype: dict
    """
    def numbers(prompt: str, n: int):
        while True:
            try:
                txt = ask(prompt).strip()
            except EOFError:
                raise KeyboardInterrupt("phantom geometry not stated")
            if txt.lower() == "unknown":
                return None
            try:
                v = np.array([float(x) for x in txt.split()])
            except ValueError:
                v = np.zeros(0)
            if len(v) == n:
                return v
            print(f"    need {n} numbers (or 'unknown'); there is no default")
    size = numbers("  phantom edge lengths along A x, A y, A z at home [mm] (or 'unknown'): ", 3)
    if size is None:
        return {}
    cen = numbers("  phantom centre minus phantom point, A x y z [mm]: ", 3)
    if cen is None:
        return {}
    while True:
        try:
            face = ask("  which phantom face is toward the array (e.g. '20 x 20 cm face, rod side up')? ").strip()
        except EOFError:
            raise KeyboardInterrupt("phantom geometry not stated")
        if face:
            break
    return {"phantom_corners_m": calibration.corners_from_box(size * 1e-3, cen * 1e-3),
            "phantom_face_toward_array": face}


def _calibrate(args, ask) -> int:
    host = None if args.dry_run else args.robot_host
    off = np.asarray(args.offset_mm) * 1e-3
    taught = {}
    fake = arm_io.FakeURArm() if args.dry_run else None              # ONE fake arm: it stays where it was jogged
    teach_arm = fake if fake is not None else arm_io.open_arm(host, read_only=True)
    with teach_arm as arm:
        plog = arm_io.PoseLogger(arm, arm_io.SetpointBox()).start()
        home0 = np.asarray(arm.get_pose(), float)
        steps = [("home", "Jog the phantom point to the array focus (HOME).", None),
                 ("axial", "From HOME, jog the phantom >= 10 mm along +A z (away from the array), no rotation.",
                  DRY_AXIAL_BASE),
                 ("lateral_x", "Back at HOME, jog >= 10 mm along +A x (array-config X direction), no rotation.",
                  DRY_LATERAL_BASE)]
        for name, text, dry_jog in steps:
            if args.dry_run:
                pose = home0.copy()
                if dry_jog is not None:
                    pose[:3] += dry_jog
                arm.teleport(pose)
            try:
                ask(f"[{name}] {text} Press Enter to record. ")
            except EOFError:
                raise KeyboardInterrupt("teaching interrupted")
            taught[name] = mean_pose(plog)
            print(f"  recorded {name}: {np.round(taught[name], 5).tolist()}")
        # the guided check below only approaches home from <= HOME_TOL: the operator jogs back first
        _wait_home(arm, plog, taught["home"], ask, list(DRY_RETURN_JOGS_M) if args.dry_run else None)
        plog.stop()

    if args.envelope_json:
        with open(args.envelope_json) as f:
            env = Envelope.from_dict(json.load(f))
    elif args.yes:
        env = calibration.default_envelope()                          # dry run only
    else:
        print("Envelope about home, in the array frame (no defaults):")
        env = prompt_envelope(ask)
    print("Phantom geometry (for the corner clearance check; no defaults):")
    phantom = dict(DRY_PHANTOM) if args.yes else prompt_phantom(ask)
    cal = calibration.build(args.robot_host or "fake", off, taught, env,
                            np.deg2rad(np.asarray(args.offset_rotvec_deg)), dry_run=args.dry_run, notes=args.notes,
                            optional={"mount": args.mount, "axes_confirmed": False, **phantom})
    R = np.asarray(cal["R_BA"])
    print("Array axes in the base frame (columns x, y, z):")
    print(np.round(R, 4))
    print(f"Array origin (phantom point at home) in base: {np.round(cal['array_origin_in_base_m'], 5)} m")
    print(calibration.summary(cal))
    # guided axis check: the arm must now run armctl.urp (normal connection, Play pressed)
    session.require_word(ask, "Guided axis check: the arm will move the phantom 3 mm along +A z and +A x and "
                              "back (armctl.urp will be started).")
    with (fake if fake is not None else arm_io.open_arm(host)) as arm:
        arm_io.preflight(arm)
        sp = arm_io.SetpointBox()
        plog = arm_io.PoseLogger(arm, sp).start()
        try:
            fr, env_ = calibration.frames(cal), calibration.envelope(cal)
            session._go_home({"arm": arm, "fence": RuntimeFence(fr, env_), "plog": plog, "setpoints": sp,
                              "limits": arm_io.default_limits()}, fr, env_, arm_io.default_limits(), True, ask)
            res = checks.guided_axis_check(arm, fr, env_, plog, sp, ask, session.require_word)
        finally:
            plog.stop()
    cal["axes_confirmed"] = bool(res["ok"])
    session.require_word(ask, f"Write {args.out}?", "write")
    calibration.save(cal, args.out, overwrite=args.overwrite)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
