"""VPETS in vitro 2026: the one script to edit and run.

1. Set the constants in SETTINGS. 2. Uncomment the lines you want in RUNS. 3. Run:

    ~/.venvs/vpets_in_vitro/bin/python run_vpets.py                  # dispatch the uncommented runs
    ~/.venvs/vpets_in_vitro/bin/python run_vpets.py --print-settings # every setting and who uses it

Each run is its own process (one real-device run per process is a hard rule of the layer); the
child's own prompts (confirm, go, ENABLE, calibration) reach you unchanged. With REAL_ARM,
REAL_ARRAY and USE_POWER_SUPPLY all False everything runs against fakes (dry run).
Settings reach every child through one JSON file (common/settings.py), saved next to its output
and recorded in each run file.
"""

import numpy as np

# =====================================================================================
# SETTINGS
# =====================================================================================
# ---- devices (all False = dry run on fakes) ----
REAL_ARM            = True
REAL_ARRAY          = True 
USE_POWER_SUPPLY    = False                               # needs REAL_ARRAY, PS_VOLTAGE, PS_CURRENT; each run asks ENABLE
ROBOT_HOST          = "192.168.1.12"
PS_VOLTAGE          = 60                                   # V, no default
PS_CURRENT          = 5                                    # A, no default
ALLOW_HIGH_CT       = False                                # True permits 2-3 us charge times (never >= 3 us)

# ---- paths ----
SAVE_ROOT           = "/Volumes/T7/VPETS_invitro"   # expN/<day>/, calibration/, checkout/<day>/
CALIBRATION_FILE    = "/Volumes/T7/VPETS_invitro/calibration/calibration_15Nov26_phantom_33mms.json"   # None = <SAVE_ROOT>/calibration/calibration_<ddMonyy>.json (today's)
CAL_MOUNT           = "phantom 17.5 x 19 x 6 cm on rod, fiducial 360 mm from flange on the rod axis, in tank, ~50 mm gap; tilt 0.92 deg not levelled"   # description stored in the calibration
CAL_OFFSET_MM       = (-88.9, 0.0, -140.7)                  # mm (x, y, z), installed TCP -> phantom point (tool frame). flange (0, 0, 360) mm (fiducial), pendant TCP (-88.9, 0, 219.3) mm, RY pi
CAL_AXES_BASE       = ("+y", "+x")                         # (array +z, array +x) as robot-base directions, e.g. ("+y", "-x"); None = teach by jogging

# ---- acquisition (common/config.py) ----
RX_START_S          = 120e-6                               # s, receive start after the fire; window ends 200 us, focal echo ~192 us
RX_DURATION_S       = 80e-6                                # s, receive length (400 samples)
RX_FS_HZ            = 5e6                                  # Hz, 50 MHz / integer
INTERROG_CT_S       = 0.4e-6                               # s, interrogation charge time
INTERROG_GAIN_DB    = 6.0                                  # dB
RAW_FAST_HZ         = 50.0                                 # Hz, raw high rate (raw rates = this and 10 Hz)
LIVE_PRFS_HZ        = (100.0, 10.0)                        # Hz, live rates
LIVE_REF_RULE       = "medoid"                             # "medoid" or "home_medoid"
LIVE_HOME_TOL_M     = 0.25e-3                              # m, home_medoid tolerance
LIVE_HOME_TOL_RAD   = np.deg2rad(0.1)                      # rad
BOARD_FILL_FRACTION = 0.5                                  # of the 64 MiB per-channel board buffer
START_LATENCY_S     = 0.0                                  # s, assumed executeCommand -> first fire (hw_checkout latency)
RESULT_LATENCY_S    = 2.0e-3                               # s, assumed fire -> live result
BULK_RATE_BYTES_S   = 37e6                                 # B/s, after_loop transfer (hw_checkout transfer)

# ---- speckle pulses (common/speckle_events.py, events.py) ----
RECORD_SPECKLE_EVENTS = True                               # raw mode records E1-E9 (+ repeats)
CT_SPECKLE_S        = 0.4e-6                               # s, rim clusters
CT_FULL_S           = 0.12e-6                              # s, E9 full aperture
GAIN_SPECKLE_DB     = 6.0                                  # dB
GAIN_FULL_DB        = 6.0                                  # dB
DELTA_EV_S          = None                                 # s, fire-to-fire spacing; None = layer minimum (hw_checkout reverb)
INCLUDE_FULL        = True                                 # E9
REPEAT_PRFS_HZ      = (10.0,)                              # Hz, raw rates that get the 10 ms diagonal repeats
REPEAT_DELAY_S      = 10e-3                                # s
SPECKLE_RX_START_S  = 120e-6                               # s after each speckle event's fire
SPECKLE_RX_DURATION_S = 80e-6                              # s, must equal RX_DURATION_S: one record length per raw transfer

# ---- motion (common/config.py; experiments derive from these) ----
EXCURSION_M         = 0.0225                               # m, excursion from home
EXCURSION_SPEED_M_S = 0.025                                # m/s
MOVE_ACCEL_M_S2     = 0.1                                  # m/s^2
ROT_EXCURSION_RAD   = np.deg2rad(5.0)                      # rad, PLACEHOLDER rotation amplitude
ROT_SPEED_RAD_S     = np.deg2rad(5.0)                      # rad/s, PLACEHOLDER
ROT_ACCEL_RAD_S2    = np.deg2rad(10.0)                     # rad/s^2
HOLD_S              = 2.0                                  # s, hold at home
N_REPEATS           = 3                                    # excursions per test phase
REF_CYCLES          = 3                                    # cycles in a reference phase
STAIR_HOLD_S        = 15.0                                 # s
STAIR_SPEED_M_S     = 0.001                                # m/s
ELLIPSE_A_M         = 0.0075                               # m, loop major semi-axis (15 mm p-p)
ELLIPSE_B_M         = 0.0025                               # m, loop minor semi-axis
ELLIPSE_PERIOD_S    = 4.0                                  # s
ELLIPSE_DWELL_FRAC  = 0.4                                  # of the period at end-exhale
PIVOT_MAX_RAD       = np.deg2rad(3.0)                      # rad, legacy pivot ramp amplitude
PIVOT_SPEED_RAD_S   = np.deg2rad(1.0)                      # rad/s
EXP1_STAIR_MODE     = "from_home"                          # "from_home" | "cumulative" | "sweep" (continuous through home; translation, "servo" only)
EXP1_STAIR_STEPS_M  = (-0.4e-3, -0.3e-3, -0.2e-3, -0.1e-3, 0.1e-3, 0.2e-3, 0.3e-3, 0.4e-3)   # m, signed offsets from home (still holds)
EXP1_STAIR_STEPS_RAD = tuple(np.deg2rad([-0.3, -0.2, -0.1, 0.1, 0.2, 0.3]))   # rad, signed angles from home (still holds)
EXP1_STAIR_REPEATS  = 3                                    # visits per step per run
EXP1_REF_STILL_S    = 10.0                                 # s, stationary reference set (staircases)
EXP1_DRIFT_STILL_S  = 10.0                                 # s, drift set at home after a live staircase
EXP1_STAIR_MOVE_MODE = "servo"                             # "move_pose" (blocking move per step, nothing sent in holds) | "servo"; stair_rotation needs "servo"
EXP1_STILL_SETTLE_S = 5.0                                  # s, arm still at home before a still reference / drift records
EXP1_SWEEP_EXTENT_M = 1e-3                                 # m, sweep half-extent (-extent .. +extent about home)
EXP1_SWEEP_SPEED_M_S = 0.0002                               # m/s, sweep cruise speed
EXP1_SWEEP_CYCLES   = 10                                   # cycles of -extent -> +extent -> -extent
EXP1_SWEEP_EXTENT_RAD = np.deg2rad(0.5)                    # rad, stair_rotation sweep half-angle about the acoustic axis
EXP1_SWEEP_ROT_SPEED_RAD_S = np.deg2rad(0.2)               # rad/s, stair_rotation sweep cruise angular speed
EXP2_RESP_EXTENT_M  = (0.004, 0.015, 0.005)                # m, peak-to-peak per array axis (x, y, z)
EXP2_RESP_SIGN      = (1.0, 1.0, -1.0)                     # +-1 per array axis at inhale: +x, +y (bench down), -z = toward the array
EXP2_RESP_LAG_RAD   = (0.0, 0.0, np.deg2rad(30.0))         # rad, per-axis phase lag (y = reference); z 30 deg is a PLACEHOLDER
EXP2_RESP_PERIOD_S  = 4.0                                  # s, one breath
EXP2_RESP_DWELL_FRAC = 0.4                                 # of the period, held at home (end-exhale)
EXP2_RESP_CYCLES    = 15                                   # breaths per test phase
EXP2_RESP_AMP_SCALE_RANGE = (0.85, 1.08)                     # (lo, hi), per-breath displacement scale; (1, 1) = identical breaths
EXP2_RESP_PERIOD_SCALE_RANGE = (1.0, 1.1)                  # (lo, hi), per-breath period scale (motion and dwell)
EXP2_RESP_VAR_SEED  = 2                                    # seed of the per-breath draws
EXP2_RAW_NO_SPECKLE = True                                # True: exp2 raw runs get --no-speckle (interrogation pulse only)
EXP2_REF_STILL_S    = 10.0                                 # s, still reference at home before the breaths
EXP2_DRIFT_STILL_S  = 10.0                                 # s, still set at home after the breaths (live)
EXP2_STILL_SETTLE_S = 5.0                                  # s, arm still at home before each still set (and before an arm-only run's breaths)
EXP2_ARMONLY_TAIL_S = 3.0                                  # s, arm-only run: hold at home after the last breath
EXP3_CONE_HALF_ANGLE_RAD = np.deg2rad(1.0)                 # rad, cone half-angle (tilt of the rod from home); PLACEHOLDER
EXP3_CONE_AXIS_A    = (0.0, 1.0, 0.0)                      # unit vector in the array frame: the rod's home direction (array y); PLACEHOLDER
EXP3_CONE_PERIOD_S  = 20.0                                 # s per revolution of the azimuth; PLACEHOLDER
EXP3_CONE_REVS      = 3                                    # full revolutions at the half-angle; PLACEHOLDER
EXP3_CONE_RAMP_S    = 5.0                                  # s, spiral out (and in): tilt 0 -> half-angle while the azimuth advances; PLACEHOLDER
EXP3_CONE_DIRECTION = 1                                    # +1 / -1, sense of the azimuth about the cone axis; PLACEHOLDER
EXP3_RAW_NO_SPECKLE = True                                # True: exp3 raw runs get --no-speckle (interrogation pulse only)
EXP3_REF_STILL_S    = 10.0                                 # s, still reference at home before the cone
EXP3_DRIFT_STILL_S  = 10.0                                 # s, still set at home after the cone (live)
EXP3_STILL_SETTLE_S = 5.0                                  # s, arm still at home before each still set (and before an arm-only run's cone)
EXP3_ARMONLY_TAIL_S = 3.0                                  # s, arm-only run: hold at home after the cone
LEGACY_LOOP_TEST_CYCLES = 18                               # legacy closed loop (formerly exp2): loop cycles per test phase
LEGACY_LOOP_TILT_RAD = np.deg2rad(30.0)                    # rad, legacy closed loop
LEGACY_PIVOT_TEST_REPEATS   = 3                                    # ramp cycles per test phase
LEGACY_PIVOT_REF_REPEATS    = 1
LEGACY_PIVOT_STAIR_ANGLES_RAD = tuple(np.deg2rad([0.05, 0.1, 0.2, 0.5, 1.0, 2.0]))   # rad
LEGACY_PIVOT_STAIR_HOLD_S   = 2.0                                  # s
LEGACY_PIVOT_MATCH_DISTANCES_M = (0.01, 0.02, 0.04)                # m, matched-translation lever arms
LEGACY_PIVOT_MISSET_OFFSET_M = 0.003                               # m, deliberate pivot error
EXP4_SPEEDS_M_S     = (0.005, 0.010, 0.025)                # m/s
EXP4_DIST_M         = 0.010                                # m
EXP4_HOLD_S         = 1.0                                  # s

# ---- analysis conventions ----
EXP1_HOME_TOL_M     = 0.10e-3                              # m
EXP1_HOME_TOL_RAD   = np.deg2rad(0.04)                     # rad
EXP1_SPECS          = (0.95, 0.99)                         # matched specificities
LEGACY_LOOP_TOL_M   = 1.0e-3                               # m, legacy closed-loop analysis: distance to a configuration's pose
LEGACY_LOOP_MATCHED_SPEC = (0.95, 0.99)                    # legacy closed-loop analysis
LEGACY_PIVOT_HOME_TOL_M     = 0.25e-3                              # m
LEGACY_PIVOT_HOME_TOL_RAD   = np.deg2rad(0.02)                     # rad
LEGACY_PIVOT_SPEC_TARGET    = 0.95
EXP4_HOME_TOL_M     = 0.05e-3                              # m
EXP4_HOME_TOL_RAD   = np.deg2rad(0.05)                     # rad
EXP4_SPECS          = (0.95, 0.99)


# =====================================================================================
# RUNS: uncomment what to run, in order. Analyses take "today", a "ddMonyy" day, or files.
# =====================================================================================
def RUNS():
    return [
        # ---- 0. calibration (today) ----
        # calibrate(),
        # ---- 1. arm only ----
        # checkout("arm_packets"),
        # checkout("arm_axes"),
        # checkout("arm_rotation"),
        # checkout("arm_speed"),
        # checkout("arm_long"),
        # ---- 2. array only ----
        # checkout("array_cold"),
        # checkout("trigger"),
        # checkout("transfer"),
        # checkout("live_check"),
        # checkout("array_hv"),
        # checkout("reverb"),
        # ---- 3. combined ----
        # checkout("latency"),
        # checkout("pivot_offset"),
        # live_view(),                                  # e.g. live_view("--event", "rim3", "--rate", "5")
        # ---- exp1: motion regimes ----
        # exp1("axial", "live", 100),
        # exp1("axial", "live", 10),
        # exp1("axial", "raw", 50),
        # exp1("axial", "raw", 10),
        # exp1("lateral_x", "live", 100),
        # exp1("lateral_x", "live", 10),
        # exp1("lateral_x", "raw", 50),
        # exp1("lateral_x", "raw", 10),
        # exp1("lateral_y", "live", 100),
        # exp1("lateral_y", "live", 10),
        # exp1("lateral_y", "raw", 50),
        # exp1("lateral_y", "raw", 10),
        # exp1("rotation", "live", 100),
        # exp1("rotation", "live", 10),
        # exp1("rotation", "raw", 50),
        # exp1("rotation", "raw", 10),
        # exp1("stair_axial", "live", 100),
        # exp1("stair_axial", "live", 10),
        # exp1("stair_axial", "raw", 50),
        # exp1("stair_axial", "raw", 10),
        # exp1("stair_lateral_x", "live", 100),
        # exp1("stair_lateral_x", "live", 10),
        # exp1("stair_lateral_x", "raw", 50),
        # exp1("stair_lateral_x", "raw", 10),
        # exp1("stair_lateral_y", "live", 100),
        # exp1("stair_lateral_y", "live", 10),
        # exp1("stair_lateral_y", "raw", 50),
        # exp1("stair_lateral_y", "raw", 10),
        # exp1("stair_rotation", "live", 100),
        # exp1("stair_rotation", "live", 10),
        # exp1("stair_rotation", "raw", 50),
        # exp1("stair_rotation", "raw", 10),
        # ---- exp2: breathing motion (resp) ----
        # exp2("armonly"),                              # arm only (external imager): no array, no supply
        # exp2("live", 10),
        # exp2("live", 100),
        # exp2("raw", 100),                             # off-protocol rate; meant with EXP2_RAW_NO_SPECKLE = True
        # exp2("raw", 50),
        # exp2("raw", 10),
        # ---- exp3: cone pivot about the fiducial ----
        # exp3("armonly"),                              # arm only (external imager): no array, no supply
        # exp3("live", 100),
        # exp3("live", 10),
        # exp3("raw", 100),                             # off-protocol rate; meant with EXP3_RAW_NO_SPECKLE = True
        # exp3("raw", 50),
        # exp3("raw", 10),
        # ---- exp4: speckle stress (10 Hz) ----
        # exp4("raw"),
        # exp4("live"),
        # ---- legacy closed loop (formerly exp2; never run on hardware) ----
        # legacy_closed_loop("live", 100),
        # legacy_closed_loop("live", 10),
        # legacy_closed_loop("raw", 50),
        # legacy_closed_loop("raw", 10),
        # ---- legacy pivot about the focus (formerly exp3; never run on the phantom) ----
        # legacy_pivot("pivot_x", "live", 100),
        # legacy_pivot("pivot_x", "live", 10),
        # legacy_pivot("pivot_x", "raw", 50),
        # legacy_pivot("pivot_x", "raw", 10),
        # legacy_pivot("pivot_y", "live", 100),
        # legacy_pivot("pivot_y", "live", 10),
        # legacy_pivot("pivot_y", "raw", 50),
        # legacy_pivot("pivot_y", "raw", 10),
        # legacy_pivot("stair_x", "live", 100),
        # legacy_pivot("stair_x", "live", 10),
        # legacy_pivot("stair_x", "raw", 50),
        # legacy_pivot("stair_x", "raw", 10),
        # legacy_pivot("stair_y", "live", 100),
        # legacy_pivot("stair_y", "live", 10),
        # legacy_pivot("stair_y", "raw", 50),
        # legacy_pivot("stair_y", "raw", 10),
        # legacy_pivot("match_x", "live", 100, match_mm=10),
        # legacy_pivot("match_x", "live", 100, match_mm=20),
        # legacy_pivot("match_x", "live", 100, match_mm=40),
        # legacy_pivot("match_x", "live", 10, match_mm=10),
        # legacy_pivot("match_x", "live", 10, match_mm=20),
        # legacy_pivot("match_x", "live", 10, match_mm=40),
        # legacy_pivot("match_x", "raw", 50, match_mm=10),
        # legacy_pivot("match_x", "raw", 50, match_mm=20),
        # legacy_pivot("match_x", "raw", 50, match_mm=40),
        # legacy_pivot("match_x", "raw", 10, match_mm=10),
        # legacy_pivot("match_x", "raw", 10, match_mm=20),
        # legacy_pivot("match_x", "raw", 10, match_mm=40),
        # legacy_pivot("match_y", "live", 100, match_mm=10),
        # legacy_pivot("match_y", "live", 100, match_mm=20),
        # legacy_pivot("match_y", "live", 100, match_mm=40),
        # legacy_pivot("match_y", "live", 10, match_mm=10),
        # legacy_pivot("match_y", "live", 10, match_mm=20),
        # legacy_pivot("match_y", "live", 10, match_mm=40),
        # legacy_pivot("match_y", "raw", 50, match_mm=10),
        # legacy_pivot("match_y", "raw", 50, match_mm=20),
        # legacy_pivot("match_y", "raw", 50, match_mm=40),
        # legacy_pivot("match_y", "raw", 10, match_mm=10),
        # legacy_pivot("match_y", "raw", 10, match_mm=20),
        # legacy_pivot("match_y", "raw", 10, match_mm=40),
        # legacy_pivot("misset_x", "live", 100),
        # legacy_pivot("misset_x", "live", 10),
        # legacy_pivot("misset_x", "raw", 50),
        # legacy_pivot("misset_x", "raw", 10),
        # legacy_pivot("misset_y", "live", 100),
        # legacy_pivot("misset_y", "live", 10),
        # legacy_pivot("misset_y", "raw", 50),
        # legacy_pivot("misset_y", "raw", 10),
        # ---- analyses (experiments 2 and 3 have none yet) ----
        # analyze(1, "today"),
        # analyze(4, "today"),
        # analyze_legacy_closed_loop("today"),
        # analyze_legacy_pivot("today"),
        # view_data("exp1"),                            # today's exp1 folder; or "checkout", or any path
    ]


# =====================================================================================
# dispatcher (nothing to edit below)
# =====================================================================================
import argparse          # noqa: E402
import datetime          # noqa: E402
import glob              # noqa: E402
import os                # noqa: E402
import shlex             # noqa: E402
import shutil            # noqa: E402
import subprocess        # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from dataclasses import dataclass, field   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CHILD_GRACE_S = 30.0          # s, after Ctrl-C the child gets this long to clean up (HV off, arm stop) before SIGTERM
FREE_MARGIN = 1.2             # free disk must exceed planned raw bytes x this
FREE_EXTRA_B = 5e9            # B, plus this


@dataclass
class Entry:
    """One queued run: a script and its arguments; the master adds device flags and paths."""
    label: str
    script: str
    args: list
    folder: str                    # "exp1".."exp4", "calibration", "checkout"
    arm: bool = False              # touches the arm
    array: bool = False            # touches the array
    raw_bytes: float = 0.0         # planned disk use (raw acquisitions)
    plan_flag: bool = False        # the script supports --plan
    optional_script: bool = False  # script may not exist yet (live_view, view_data)
    files_from: str | None = None  # analyses: "expN:<day>"
    extra: dict = field(default_factory=dict)


def _today() -> str:
    return datetime.datetime.now().strftime("%d%b%y")


def calibrate() -> Entry:
    return Entry("calibrate", "session_calibration.py", [], "calibration", arm=True)


ARM_STEPS = ("arm_packets", "arm_axes", "arm_rotation", "arm_speed", "arm_long")
ARRAY_STEPS = ("array_cold", "trigger", "transfer", "live_check", "array_hv", "reverb")


def checkout(step: str) -> Entry:
    arm = step in ARM_STEPS or step in ("latency", "pivot_offset")
    array = step in ARRAY_STEPS or step in ("latency", "pivot_offset")
    return Entry(f"checkout {step}", "hw_checkout.py", ["--steps", step], "checkout", arm=arm, array=array)


def _raw_bytes(mode: str, prf: float, phases: int = 2, speckle: bool = True) -> float:
    if mode != "raw":
        return 0.0
    sys.path.insert(0, HERE)
    from common import array_io, events
    ev = events.event_list(prf, "raw", speckle=None if speckle else False)
    r = array_io.segment_report(ev, prf)
    return phases * r["iterations"] * 238 * sum(2 * e.n_samples for e in ev)


def exp1(regime: str, mode: str, rate: float) -> Entry:
    return Entry(f"exp1 {regime} {mode} {rate:g} Hz", "exp1_motion_regimes.py",
                 ["--regime", regime, "--mode", mode, "--rate", f"{rate:g}"], "exp1", True, True,
                 _raw_bytes(mode, rate), plan_flag=True)


def exp2(mode: str, rate: float | None = None) -> Entry:
    """One experiment 2 (breathing motion) run: exp2("live", 10), exp2("raw", 100), or exp2("armonly")
    (the breaths on the arm only: never --array or --power-supply, whatever REAL_ARRAY /
    USE_POWER_SUPPLY say). A raw run gets --no-speckle when EXP2_RAW_NO_SPECKLE is True."""
    if mode == "armonly":
        if rate is not None:
            raise SystemExit('exp2("armonly") takes no rate: the array is not used')
        return Entry("exp2 resp armonly", "exp2_respiration.py", ["--mode", "armonly"], "exp2", arm=True, array=False,
                     plan_flag=True)
    if rate is None:
        raise SystemExit(f'exp2("{mode}") needs a rate, e.g. exp2("{mode}", 10)')
    nosp = mode == "raw" and EXP2_RAW_NO_SPECKLE
    return Entry(f"exp2 resp {mode} {rate:g} Hz" + (" no speckle" if nosp else ""), "exp2_respiration.py",
                 ["--mode", mode, "--rate", f"{rate:g}"] + (["--no-speckle"] if nosp else []),
                 "exp2", True, True, _raw_bytes(mode, rate, speckle=not nosp), plan_flag=True)


def legacy_closed_loop(mode: str, rate: float) -> Entry:
    """Legacy closed loop (formerly experiment 2, never run on hardware): legacy_closed_loop.py, files
    in <SAVE_ROOT>/legacy_loop/<day>/."""
    return Entry(f"legacy closed loop {mode} {rate:g} Hz", "legacy_closed_loop.py",
                 ["--mode", mode, "--prf", f"{rate:g}"], "legacy_loop", True, True, _raw_bytes(mode, rate))


def exp3(mode: str, rate: float | None = None) -> Entry:
    """One experiment 3 (cone pivot about the fiducial) run: exp3("live", 10), exp3("raw", 100), or
    exp3("armonly") (the cone on the arm only: never --array or --power-supply, whatever REAL_ARRAY /
    USE_POWER_SUPPLY say). A raw run gets --no-speckle when EXP3_RAW_NO_SPECKLE is True."""
    if mode == "armonly":
        if rate is not None:
            raise SystemExit('exp3("armonly") takes no rate: the array is not used')
        return Entry("exp3 cone armonly", "exp3_cone_pivot.py", ["--mode", "armonly"], "exp3", arm=True, array=False,
                     plan_flag=True)
    if rate is None:
        raise SystemExit(f'exp3("{mode}") needs a rate, e.g. exp3("{mode}", 10)')
    nosp = mode == "raw" and EXP3_RAW_NO_SPECKLE
    return Entry(f"exp3 cone {mode} {rate:g} Hz" + (" no speckle" if nosp else ""), "exp3_cone_pivot.py",
                 ["--mode", mode, "--rate", f"{rate:g}"] + (["--no-speckle"] if nosp else []),
                 "exp3", True, True, _raw_bytes(mode, rate, speckle=not nosp), plan_flag=True)


def legacy_pivot(condition: str, mode: str, rate: float, match_mm: float | None = None) -> Entry:
    """One legacy pivot run (formerly experiment 3, never run on the phantom; files in
    <SAVE_ROOT>/legacy_pivot/<day>/). A ``match_<axis>`` condition expands to one unit per lever arm in the script
    (legacy_pivot.units), and real devices allow one unit per invocation, so a match entry
    names its single lever arm and passes it as ``--match-mm``.

    :param condition: legacy pivot condition, e.g. "pivot_x" or "match_x"
    :type condition: str
    :param mode: "live" or "raw"
    :type mode: str
    :param rate: iteration rate, Hz
    :type rate: float
    :param match_mm: matched-translation lever arm, mm; required for match_*, None otherwise
    :type match_mm: float or None, one of LEGACY_PIVOT_MATCH_DISTANCES_M
    :returns: queue entry
    :rtype: Entry
    :raises SystemExit: match_mm missing on a match condition, given on any other, or not a
        listed distance
    """
    call = f'legacy_pivot("{condition}", "{mode}", {rate:g}' + (f", match_mm={match_mm:g})" if match_mm is not None else ")")
    avail = ", ".join(f"{r * 1e3:g}" for r in LEGACY_PIVOT_MATCH_DISTANCES_M)
    if condition.startswith("match_") and match_mm is None:
        raise SystemExit(f"{call}: a match condition needs match_mm=<mm>, one line per lever arm "
                         f"(LEGACY_PIVOT_MATCH_DISTANCES_M: {avail} mm)")
    if not condition.startswith("match_") and match_mm is not None:
        raise SystemExit(f"{call}: match_mm applies to match_* conditions only")
    # tolerance of 1 um: mm and m forms of one distance differ in the last float bit
    if match_mm is not None and not any(abs(match_mm * 1e-3 - r) < 1e-6 for r in LEGACY_PIVOT_MATCH_DISTANCES_M):
        raise SystemExit(f"{call}: {match_mm:g} mm is not in LEGACY_PIVOT_MATCH_DISTANCES_M ({avail} mm); "
                         f"add it there first")
    args =["--mode", mode, "--prf", f"{rate:g}", "--conditions", condition]
    label = f"legacy pivot {condition} {mode} {rate:g} Hz"
    if match_mm is not None:
        args += ["--match-mm", f"{match_mm:g}"]
        label = f"legacy pivot {condition} {match_mm:g} mm {mode} {rate:g} Hz"
    return Entry(label, "legacy_pivot.py", args, "legacy_pivot", True, True, _raw_bytes(mode, rate))


def exp4(mode: str) -> Entry:
    return Entry(f"exp4 stress {mode} 10 Hz", "exp4_speckle_stress.py", ["--mode", mode], "exp4", True, True,
                 _raw_bytes(mode, 10.0, phases=4))


ANALYSIS = {1: "exp1_analysis.py", 4: "exp4_speckle_analysis.py"}   # experiments 2 and 3: none yet
LEGACY_ANALYSIS = "legacy_closed_loop_analysis.py"
LEGACY_PIVOT_ANALYSIS = "legacy_pivot_analysis.py"


def analyze(n: int, *what: str) -> Entry:
    """Analysis of experiment n: what = "today", a "ddMonyy" day, or explicit run files."""
    if n not in ANALYSIS:
        raise SystemExit(f"analyze({n}): there is no analysis for experiment {n}"
                         + {2: " (breathing motion) yet; the legacy closed-loop analysis does not read its files",
                            3: " (cone pivot) yet; the legacy pivot analysis does not read its files"}.get(n, ""))
    what = what or ("today",)
    files = [w for w in what if w.endswith(".h5")]
    day = next((w for w in what if not w.endswith(".h5")), None)
    return Entry(f"analysis exp{n} {' '.join(what)}", ANALYSIS[n], files, f"exp{n}",
                 files_from=None if files else f"exp{n}:{_today() if day == 'today' else day}")


def analyze_legacy_closed_loop(*what: str) -> Entry:
    """Analysis of legacy closed-loop runs (<SAVE_ROOT>/legacy_loop/<day>/): "today", a "ddMonyy" day, or files."""
    what = what or ("today",)
    files = [w for w in what if w.endswith(".h5")]
    day = next((w for w in what if not w.endswith(".h5")), None)
    return Entry(f"analysis legacy closed loop {' '.join(what)}", LEGACY_ANALYSIS, files, "legacy_loop",
                 files_from=None if files else f"legacy_loop:{_today() if day == 'today' else day}")


def analyze_legacy_pivot(*what: str) -> Entry:
    """Analysis of legacy pivot runs (<SAVE_ROOT>/legacy_pivot/<day>/): "today", a "ddMonyy" day, or files."""
    what = what or ("today",)
    files = [w for w in what if w.endswith(".h5")]
    day = next((w for w in what if not w.endswith(".h5")), None)
    return Entry(f"analysis legacy pivot {' '.join(what)}", LEGACY_PIVOT_ANALYSIS, files, "legacy_pivot",
                 files_from=None if files else f"legacy_pivot:{_today() if day == 'today' else day}")


def live_view(*args: str) -> Entry:
    """Live receive view. args are live_view.py flags, e.g. live_view("--event", "rim3", "--rate", "5").
    Array and supply flags follow REAL_ARRAY / USE_POWER_SUPPLY; the arm is never touched."""
    return Entry("live_view " + " ".join(args), "live_view.py", list(args), "checkout", arm=False, array=True,
                 optional_script=True)


def view_data(path: str = "exp1") -> Entry:
    """Viewer. path = "exp1".."exp4" or "checkout" (today's folder under SAVE_ROOT), or any file/folder path."""
    return Entry(f"view_data {path}", "view_data.py", [path], "exp1", optional_script=True)


# ---- master logic ----------------------------------------------------------------------
def user_settings() -> dict:
    """Every REGISTRY setting from this file's constants (validated by common/settings.py)."""
    sys.path.insert(0, HERE)
    from common import settings as S
    g = globals()
    out = {}
    for name in S.REGISTRY:
        if name in S.INTERNAL:
            continue
        if name not in g:
            raise SystemExit(f"run_vpets.py is missing the setting {name}")
        v = g[name]
        out[name] = list(map(float, v)) if isinstance(v, (tuple, list, np.ndarray)) else \
            (float(v) if isinstance(v, np.floating) else v)
        S.convert(name, out[name])
    return out


def print_settings() -> None:
    sys.path.insert(0, HERE)
    from common import settings as S
    vals = user_settings()
    print(f"{'setting':26s} {'value':34s} consumed by")
    for name, (mod, attr, kind, _, note) in S.REGISTRY.items():
        if name in S.INTERNAL:
            print(f"{name:26s} {'(set by the master per run)':34s} {mod}.{attr}")
            continue
        print(f"{name:26s} {str(vals[name])[:34]:34s} {mod}.{attr}  {note}")
    print("master only: REAL_ARM, REAL_ARRAY, USE_POWER_SUPPLY, ROBOT_HOST, PS_VOLTAGE, PS_CURRENT, ALLOW_HIGH_CT, "
          "SAVE_ROOT, CALIBRATION_FILE, CAL_MOUNT, CAL_OFFSET_MM, CAL_AXES_BASE (passed as command-line flags)")


def calibration_path(root: str) -> str:
    return CALIBRATION_FILE or os.path.join(root, "calibration", f"calibration_{_today()}.json")


def out_dir(root: str, e: Entry) -> str:
    if e.folder == "calibration":
        return os.path.join(root, "calibration")
    return os.path.join(root, e.folder, _today())


def command(e: Entry, root: str) -> list:
    """The child's command line: script args + device flags + paths. No hardware flag when the
    corresponding device constant is False."""
    dry_arm, dry_array = not REAL_ARM, not REAL_ARRAY
    cal = calibration_path(root)
    dev = []
    if e.script == "session_calibration.py":
        dev = ["--dry-run", "--yes"] if dry_arm else ["--robot-host", ROBOT_HOST]
        if CAL_OFFSET_MM is None and not dry_arm:
            raise SystemExit("CAL_OFFSET_MM is None: measure the installed-TCP -> phantom-point offset "
                             "and set it in SETTINGS before calibrating with the real arm")
        offset = CAL_OFFSET_MM if CAL_OFFSET_MM is not None else (0.0, 0.0, 200.0)   # dry run only
        if CAL_AXES_BASE is not None:
            dev.append("--axes-base=" + ",".join(CAL_AXES_BASE))   # '=' form: a leading '-' would parse as a flag
        os.makedirs(os.path.join(root, "calibration"), exist_ok=True)
        return [PY, os.path.join(HERE, e.script), *dev, "--mount", CAL_MOUNT, "--offset-mm",
                *[f"{v:g}" for v in offset], "--out", cal]
    if e.script == "hw_checkout.py":
        needs_real = (e.arm and not dry_arm) or (e.array and not dry_array)
        needs_fake = (e.arm and dry_arm) or (e.array and dry_array)
        if needs_real and needs_fake:
            raise SystemExit(f"{e.label}: needs both arm and array, set REAL_ARM and REAL_ARRAY the same")
        if needs_fake:
            dev = ["--dry-run", "--yes"]
        else:
            if e.arm:
                dev += ["--robot-host", ROBOT_HOST, "--hardware"]
            if e.array:
                dev += ["--array"]
        if e.arm:
            dev += ["--calibration", cal]
        if e.array and not dry_array and USE_POWER_SUPPLY:
            dev += ["--power-supply", "--ps-voltage", f"{PS_VOLTAGE:g}", "--ps-current", f"{PS_CURRENT:g}"]
        if ALLOW_HIGH_CT:
            dev += ["--allow-high-ct"]
        return [PY, os.path.join(HERE, e.script), *e.args, *dev, "--out-dir", os.path.join(root, "checkout")]
    if e.script == "live_view.py":
        if not dry_array:
            dev += ["--array"]
            if USE_POWER_SUPPLY:
                dev += ["--power-supply", "--ps-voltage", f"{PS_VOLTAGE:g}", "--ps-current", f"{PS_CURRENT:g}"]
        if ALLOW_HIGH_CT:
            dev += ["--allow-high-ct"]
        return [PY, os.path.join(HERE, e.script), *e.args, *dev]
    if e.script == "view_data.py":
        path = e.args[0]
        if path in ("exp1", "exp2", "exp3", "exp4", "legacy_loop", "legacy_pivot", "checkout"):   # today's folder on the drive
            path = os.path.join(root, path, _today())
        return [PY, os.path.join(HERE, e.script), path]
    if e.script in ANALYSIS.values() or e.script in (LEGACY_ANALYSIS, LEGACY_PIVOT_ANALYSIS) or e.optional_script:
        files = list(e.args)
        if e.files_from:
            folder, day = e.files_from.split(":")
            files = sorted(glob.glob(os.path.join(root, folder, day, "*.h5")))
            if not files:
                raise SystemExit(f"{e.label}: no run files in {os.path.join(root, folder, day)}")
        return [PY, os.path.join(HERE, e.script), *files]
    # acquisitions (an arm-only entry, e.array False, never gets --array or --power-supply)
    if not dry_arm:
        dev += ["--robot-host", ROBOT_HOST]
    if e.array and not dry_array:
        dev += ["--array"]
        if USE_POWER_SUPPLY:
            dev += ["--power-supply", "--ps-voltage", f"{PS_VOLTAGE:g}", "--ps-current", f"{PS_CURRENT:g}"]
    if ALLOW_HIGH_CT:
        dev += ["--allow-high-ct"]
    return [PY, os.path.join(HERE, e.script), *e.args, "--calibration", cal, *dev]


def write_settings(e: Entry, root: str, values: dict) -> str:
    sys.path.insert(0, HERE)
    from common import settings as S
    d = out_dir(root, e)
    os.makedirs(d, exist_ok=True)
    tag = "".join(c if c.isalnum() else "_" for c in e.label)[:60]
    path = os.path.join(d, f"settings_{datetime.datetime.now().strftime('%H%M%S')}_{tag}.json")
    save = os.path.join(root, e.folder) if e.folder != "calibration" else os.path.join(root, "checkout")
    return S.write(path, {**values, "SAVE_DIR": save})


def _run_child(cmd: list, env: dict) -> int:
    """Child in the foreground with the terminal passed through. Ctrl-C reaches the child too (same
    process group); the master waits CHILD_GRACE_S for its cleanup, then terminates/kills it."""
    p = subprocess.Popen(cmd, env=env, cwd=HERE)
    try:
        return p.wait()
    except KeyboardInterrupt:
        print(f"\n[master] Ctrl-C: waiting up to {CHILD_GRACE_S:.0f} s for the child to clean up (HV off, arm stop)")
        try:
            return p.wait(CHILD_GRACE_S)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        raise


def _new_files(d: str, before: set) -> list:
    now = set(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isdir(d) else set()
    return sorted(f for f in now - before if os.path.isfile(f))


def main(argv=None, ask=input, runs=None) -> int:
    """Dispatch the uncommented RUNS. Returns 0 if every run completed, 1 if the queue stopped."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-settings", action="store_true")
    ap.add_argument("--save-root", default=None, help="override SAVE_ROOT (tests)")
    args = ap.parse_args(argv)
    if args.print_settings:
        print_settings()
        return 0
    root = args.save_root or SAVE_ROOT
    if not os.path.isdir(root):
        raise SystemExit(f"SAVE_ROOT {root} does not exist (drive not mounted?); refusing, nothing written")
    if USE_POWER_SUPPLY and (not REAL_ARRAY or PS_VOLTAGE is None or PS_CURRENT is None):
        raise SystemExit("USE_POWER_SUPPLY needs REAL_ARRAY and explicit PS_VOLTAGE / PS_CURRENT")
    values = user_settings()
    queue = runs if runs is not None else RUNS()
    dry = not (REAL_ARM or REAL_ARRAY or USE_POWER_SUPPLY)
    print("=" * 78)
    if dry:
        print("DRY RUN: REAL_ARM, REAL_ARRAY and USE_POWER_SUPPLY are all False -> fake arm, synthetic array")
    print(f"REAL_ARM={REAL_ARM} ({ROBOT_HOST})  REAL_ARRAY={REAL_ARRAY}  USE_POWER_SUPPLY={USE_POWER_SUPPLY} "
          f"({PS_VOLTAGE} V, {PS_CURRENT} A)")
    print(f"save root: {root}\ncalibration: {calibration_path(root)}")
    print(f"queued ({len(queue)}):")
    for i, e in enumerate(queue, 1):
        print(f"  {i:2d}. {e.label}")
    print("=" * 78)
    if not queue:
        print("nothing uncommented in RUNS")
        return 0
    for i, e in enumerate(queue, 1):
        script = os.path.join(HERE, e.script)
        if e.optional_script and not os.path.exists(script):
            print(f"\n[{i}] {e.label}: {e.script} does not exist yet; skipped")
            continue
        try:
            cmd = command(e, root)
        except SystemExit as exc:
            print(f"\n[{i}] {e.label}: {exc}; queue stopped")
            return 1
        d = out_dir(root, e)
        print(f"\n[{i}/{len(queue)}] {e.label}\n  command: {shlex.join(cmd)}\n  output:  {d}")
        if e.raw_bytes:
            free = shutil.disk_usage(root).free
            print(f"  planned raw data <= {e.raw_bytes / 1e9:.1f} GB, free {free / 1e9:.1f} GB")
            if free < e.raw_bytes * FREE_MARGIN + FREE_EXTRA_B:
                print("  NOT ENOUGH FREE SPACE; queue stopped")
                return 1
        env = {**os.environ, "VPETS_SETTINGS": write_settings(e, root, values)}
        print(f"  settings: {env['VPETS_SETTINGS']}")
        if e.plan_flag:
            subprocess.run([*cmd, "--plan"], cwd=HERE, env=env)
        try:
            ans = ask("  go = run, s = skip, q = quit: ").strip()
        except EOFError:
            ans = "q"
        if ans == "s":
            continue
        if ans != "go":
            print("  quit")
            return 1
        before = set(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isdir(d) else set()
        t0 = time.time()
        try:
            rc = _run_child(cmd, env)
        except KeyboardInterrupt:
            print("[master] interrupted; queue stopped")
            return 1
        print(f"\n[{i}] {e.label}: exit {rc} after {time.time() - t0:.0f} s; new files:")
        for f in _new_files(d, before):
            print(f"    {f}")
        if rc != 0:
            try:
                more = ask(f"  run {i} failed or was aborted (exit {rc}). Type 'continue' to go on, anything else stops: ")
            except EOFError:
                more = ""
            if more.strip() != "continue":
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
