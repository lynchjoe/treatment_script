"""VPETS motion experiment: the parameters and the steps. Edit, uncomment a step, run.

    ~/.venvs/vpets_in_vitro/bin/python run_motion.py

What lives where (README.md has the mental model and the run-file layout):

  funcs/session.py   setup(), Session, the supply guard, typed operator words, close()
  funcs/treat.py     treat.run(): capture -> choose references -> load -> treat
  funcs/vpets.py     decision rules (top of file), interrogation pulse, reference choice
  funcs/arm.py       calibration, breathing path, streaming, stop, shift, return home, imaging runs
  funcs/steering.py  the cube and its partitions
  funcs/runfile.py   the HDF5 run file
  funcs/imaging.py   the GE capture over ssh (its ssh settings are set from IMAGER below)
  bench/             cold checks, run on their own; they read their parameters from this file

MODE = "COLD" never connects the supply and nothing transmits; "HOT" fires. Every HOT run needs
Joseph's permission first (treatment_script CLAUDE.md 2.1). Typed words on the way: confirm (the
calibration), COLD or SUPPLY (the supply guard), go (every motion), ENABLE (HOT: output on, once for
the capture and once for the treatment, after the charge times are printed).

One session per launch. A new site means a new calibration: shift_phantom writes it, then set SITE
and CALIBRATION here and relaunch.
"""

import numpy as np

from funcs import arm, treat                     # noqa: F401  (arm: the commented steps below)
from funcs.arm import BreathPath
from funcs.session import setup
from funcs.vpets import Interrogation

# ========== Session ==========
MODE                = "COLD"                      # "COLD" (nothing transmits) or "HOT"
SITE                = "site1"                     # site name: file names; no "_", "/" or spaces
SAVE_ROOT           = "/Volumes/T7/VPETS_motion"  # data root; the day's folder <ddMonyy> is made under it
CALIBRATION         = "/Volumes/T7/VPETS_motion/calibration/calibration_site1_10Dec26.json"   # today's, this site
ROBOT_HOST          = "192.168.1.12"              # UR5
USE_ARRAY           = True                        # False: arm-only session (calibration shift, imaging, sweep)

# ========== Power supply ==========
PS_VOLTAGE_V        = 65                          # V
PS_CURRENT_A        = 5                           # A
SUPPLY_V_MAX_V      = 80                          # V, ceiling on PS_VOLTAGE_V
SUPPLY_A_MAX_A      = 9                           # A, ceiling on PS_CURRENT_A
ALLOW_HIGH_CT       = False                       # True permits a largest charge time of 2-3 us; >= 3 us always refused

# ========== Array ==========
BOARDS              = np.arange(34)               # liver array: receive boards 0-32, trigger board 33
ADC_GAIN_DB         = 0                           # dB, default receive gain
VAR_ATTEN_REST_LVL  = 1                           # variable attenuator rest level

# ========== Interrogation (VPETS) pulse ==========
INTERROG_CT_US      = 0.4                         # us, charge time of each element group
INTERROG_GAIN_DB    = 6.0                         # dB, receive gain
RX_START_US         = 120.0                       # us, receive window start (focal echo ~192 us)
RX_DURATION_US      = 80.0                        # us, 400 samples at 5 MHz
RX_FS_HZ            = 5e6                         # Hz, 50 MHz / integer

# ========== Treatment ==========
ARM                 = "comp"                      # "none" (every frame), "gated" (rest only), "comp" (selected partition)
DECISION_RULE       = "ratio"                     # "ratio", "nearest" (comp only), "argmin": funcs/vpets.py top
P_TREAT_MPA         = 35.0                        # MPa, every treatment pulse (boards pick the ct per location)
P_MAX_MPA           = 40.0                        # MPa, ceiling on P_TREAT_MPA
PULSES_PER_LOC      = 50                          # fires per cube location, full dose
FRAME_PRF_HZ        = 100.0                       # Hz, one VPETS decision per frame

DOSE                = "full"                      # "full", "stop_at_fires", "match_run"
STOP_AT_FIRES       = 11791                       # fires, DOSE "stop_at_fires" (2026-12-06's common dose)
MATCH_RUN           = ""                          # run file whose per-location fires are matched, DOSE "match_run"

DUTY_GUESS          = {"none": 1.0, "gated": 0.3, "comp": 0.8}   # fraction of frames expected to fire: sizes the path
TIME_MARGIN         = 1.5                         # treatment path = expected treatment time x this

# ========== References ==========
K_REFS              = 8                           # references incl. rest (<= 10)
K_THR               = 3.0                         # rest threshold = mean + this x std of the dwell distances
K_THR_MOTION        = 10.0                        # motion thresholds: home floor (mean + this x std) x reference energy
CAPTURE_BREATHS     = 6                           # breaths captured before choosing (2 were too few on 2026-12-06)
CAPTURE_PRF_HZ      = 100.0                       # Hz, capture pulse rate
CAPTURE_SEED        = 11                          # per-breath draws of the capture path
TREAT_SEED          = 12                          # per-breath draws of the treatment path
TARGETS             = "path"                      # "path" (nominal breath of the arm) or a targets JSON (tools/make_targets.py)

# ========== Frame timing and faults ==========
RTT_BUDGET_S        = 3.6e-3                      # s, host round trip inside the frame (3.6 ms measured hot, 2026-12-06)
INTERROG_MARGIN_S   = 20e-6                       # s, interrogation slot = its minimum + this
MAX_FRAME_GAP_S     = 0.5                         # s, longer between results is a fault (the run stops)
SETTLE_S            = 2.0                         # s, arm still at home before the capture and before the treatment

# ========== Treatment cube ==========
CUBE_MM             = (10.0, 10.0, 10.0)          # mm, prescribed cube (lattice spans ~8.7 mm)
CLOUD_MM            = (2.0, 2.0, 4.0)             # mm, bubble cloud x / y / z
OVERLAP             = 0.33                        # of a cloud, shared with each neighbour
CUBE_SEED           = 42                          # location shuffle
MAX_STEER_MM        = 25.0                        # mm, no steering row farther from the focus

# ========== Breathing path (array frame) ==========
BREATH = BreathPath(
    extent_mm       = (4.0, 13.0, 5.0),           # mm, peak to peak along x, y, z
    sign            = (1.0, 1.0, -1.0),           # inhale direction per axis (-z = toward the array)
    lag_deg         = (0.0, 0.0, 30.0),           # deg, per-axis lag
    period_s        = 4.0,                        # s, one nominal breath incl. dwell
    dwell_frac      = 0.4,                        # of the period at home
    amp_range       = (0.9, 1.1),                 # per-breath displacement scale
    period_range    = (0.9, 1.1),                 # per-breath period scale
)

# ========== Calibration (arm.calibrate, first site of the day) ==========
OFFSET_MM           = (-88.9, 0.0, -140.7)        # mm, phantom point in the installed-TCP frame (17.5 cm rod, fiducial 90 mm
                                                  #   past its tip; the value used 2026-12-06). Check it when the mount changes
AXES_BASE           = ("-y", "-x")                # (array +z, array +x) as robot-base directions (stated 2026-12-06)
MOUNT               = "liver array in tank, gel phantom on a 17.5 cm rod"   # shown at every session
PHANTOM_SIZE_MM     = None                        # mm, phantom edges along array x, y, z at home; None = unknown
PHANTOM_CENTRE_MM   = (0.0, 0.0, 0.0)             # mm, phantom centre minus phantom point
PHANTOM_FACE        = ""                          # which face is toward the array
ENVELOPE = {                                      # stated by the operator each session (no defaults in the code)
    "excursion_mm":     (25.0, 25.0, 25.0),       # mm, per array axis (the breath is 4 / 13 / 5 peak to peak, x1.1)
    "radius_mm":        30.0,                     # mm
    "rotation_deg":     6.0,                      # deg
    "speed_mm_s":       35.0,                     # mm/s (varied breaths peak at 31.4)
    "ang_speed_deg_s":  6.0,                      # deg/s
    "accel_mm_s2":      200.0,                    # mm/s^2 (varied breaths peak at 160)
    "ang_accel_deg_s2": 25.0,                     # deg/s^2
    "tcp_excursion_mm": 35.0,                     # mm
    "fence_margin_mm":  3.0,                      # mm
    "fence_margin_deg": 1.0,                      # deg
    "tracking_error_mm": 5.0,                     # mm
    "clearance_mm":     15.0,                     # mm, kept between the phantom point and the array face (2026-12-06's value;
                                                  #   the phantom face was 50 mm from the array). Re-state it for a new mount
}

# ========== Shift to a new site (arm.shift_phantom) ==========
SHIFT_MM            = (0.0, 0.0, 15.0)            # mm, phantom displacement in the array frame
SHIFT_SPEED_MM_S    = 5.0                         # mm/s
NEW_SITE            = "site2"                     # the site the shift reaches
NEW_CALIBRATION     = "/Volumes/T7/VPETS_motion/calibration/calibration_site2_10Dec26.json"

# ========== GE imaging over ssh (funcs/imaging.py reads these through IMAGER) ==========
IMAGER = {
    "capture_host":  "liverarray@192.168.1.91",                                      # ssh target, key auth
    "remote_repo":   "/media/liverarray/storage2/Joseph/VPETS_motion/treatment_script",   # its treatment_script checkout
    "remote_python": "python3",                                                      # SET ME: interpreter with numpy + PyAppAPI
}
CLIP_START_LATENCY_S = 15.0                       # s, start call -> first frame (about 9 s through the old route); measure
CLIP_MARGIN_S       = 3.0                         # s, still frames wanted before and after the motion
PROBE_ANGLES_DEG    = (0.0, 45.0, 90.0, 135.0)    # deg, motion imaging: one clip per angle
IMAGE_BREATHS       = 1                           # identical breaths per clip
IMAGE_SETTLE_S      = 5.0                         # s, still at home before each clip's run
IMAGE_TAIL_S        = 3.0                         # s, still at home after the breaths

# ========== Lesion sweep (needs a calibration whose envelope allows the range) ==========
SCAN_CALIBRATION    = "/Volumes/T7/VPETS_motion/calibration/calibration_site2_scan_10Dec26.json"
SCAN_ANGLE_DEG      = 0.0                         # deg, probe angle during the sweep
SCAN_AXIS           = "y"                         # array axis of the sweep
SCAN_HALF_RANGE_MM  = 30.0                        # mm, sweep from -this to +this
SCAN_SPEED_MM_S     = 2.0                         # mm/s
SCAN_LEAD_S         = 3.0                         # s, still at the start, inside the clip
SCAN_TAIL_S         = 3.0                         # s, still at the end, inside the clip
SCAN_APPROACH_MM_S  = 10.0                        # mm/s, home <-> sweep ends
SCAN_ACCEL_MM_S2    = 20.0                        # mm/s^2

PLAN = treat.Plan(
    arm=ARM, rule=DECISION_RULE, pressure_mpa=P_TREAT_MPA, pressure_max_mpa=P_MAX_MPA,
    pulses_per_loc=PULSES_PER_LOC, frame_prf_hz=FRAME_PRF_HZ, K=K_REFS, k_thr=K_THR, k_thr_motion=K_THR_MOTION,
    capture_breaths=CAPTURE_BREATHS, capture_prf_hz=CAPTURE_PRF_HZ, capture_seed=CAPTURE_SEED, treat_seed=TREAT_SEED,
    breath=BREATH, targets=TARGETS,
    interrogation=Interrogation(INTERROG_CT_US, INTERROG_GAIN_DB, RX_START_US, RX_DURATION_US, RX_FS_HZ),
    cube_mm=CUBE_MM, cloud_mm=CLOUD_MM, overlap=OVERLAP, cube_seed=CUBE_SEED, max_steer_mm=MAX_STEER_MM,
    dose=DOSE, stop_at_fires=STOP_AT_FIRES, match_run=MATCH_RUN or None, duty_guess=DUTY_GUESS,
    time_margin=TIME_MARGIN, settle_s=SETTLE_S, rtt_budget_s=RTT_BUDGET_S, interrog_margin_s=INTERROG_MARGIN_S,
    max_frame_gap_s=MAX_FRAME_GAP_S)


def session(calibration: str = CALIBRATION, use_array: bool = USE_ARRAY):
    """setup() with this file's parameters.

    :param calibration: calibration file
    :type calibration: str
    :param use_array: connect the array
    :type use_array: bool
    :returns: the session
    :rtype: funcs.session.Session
    """
    return setup(mode=MODE, site=SITE, save_root=SAVE_ROOT, calibration_path=calibration, robot_host=ROBOT_HOST,
                 use_array=use_array, ps_voltage_v=PS_VOLTAGE_V, ps_current_a=PS_CURRENT_A,
                 supply_v_max_v=SUPPLY_V_MAX_V, supply_a_max_a=SUPPLY_A_MAX_A, allow_high_ct=ALLOW_HIGH_CT,
                 boards=BOARDS, adc_gain_db=ADC_GAIN_DB, var_atten_rest_lvl=VAR_ATTEN_REST_LVL)


if __name__ == "__main__":

    # ---- 0. first site of the day, arm only, before any session (then comment out) ----
    # arm.calibrate(CALIBRATION, ROBOT_HOST, OFFSET_MM, AXES_BASE, ENVELOPE, MOUNT, PHANTOM_SIZE_MM,
    #               PHANTOM_CENTRE_MM, PHANTOM_FACE)

    s = session()                                 # session(SCAN_CALIBRATION, use_array=False) for step 6
    try:
        # ---- clock offset of the GE machine, at the start and end of a session (the imaging steps also
        #      measure it before and after every clip) ----
        # from funcs import imaging; arm._imager(IMAGER); imaging.measure_clock_offset(s.save_dir, IMAGER["capture_host"])

        # ---- 1. a new site: shift, write its calibration; then set SITE / CALIBRATION and relaunch ----
        # arm.shift_phantom(s.arm, SHIFT_MM, NEW_CALIBRATION, SHIFT_SPEED_MM_S, NEW_SITE)

        # ---- 2. motion imaging: one clip per probe angle (USE_ARRAY = False is enough) ----
        # for angle in PROBE_ANGLES_DEG:
        #     arm.image_breath(s, IMAGER, BREATH, angle, IMAGE_BREATHS, IMAGE_SETTLE_S, IMAGE_TAIL_S,
        #                      CLIP_START_LATENCY_S, CLIP_MARGIN_S)

        # ---- 3. cold checks: run bench/oneshot_check.py and bench/partition_rehearsal.py on their own ----

        # ---- 4. look at the references only (capture, choose, figure; nothing fires) ----
        # treat.run(s, PLAN, reference_only=True)

        # ---- 5. treat (COLD: the full rehearsal; HOT: ask Joseph first) ----
        # treat.run(s, PLAN)

        # ---- 6. lesion sweep, before and after the treatments (scan calibration, no array) ----
        # arm.lesion_sweep(s, IMAGER, SCAN_ANGLE_DEG, "pre", SCAN_AXIS, SCAN_HALF_RANGE_MM, SCAN_SPEED_MM_S,
        #                  SCAN_LEAD_S, SCAN_TAIL_S, SCAN_APPROACH_MM_S, SCAN_ACCEL_MM_S2,
        #                  CLIP_START_LATENCY_S, CLIP_MARGIN_S)

        # ---- 7. after an abort that left the arm away from home ----
        # arm.return_home(s.arm)
        pass
    except BaseException as exc:
        s.close(f"{type(exc).__name__}: {exc}")
        raise
    s.close()
