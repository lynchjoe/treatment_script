"""Module-scope constants shared by the four VPETS in vitro experiments.

Everything is SI unless the name says otherwise. Experiment scripts import these and
override per run by passing values explicitly; nothing here is mutated at runtime.
Sources for the hardware numbers are cited inline as file:line (paths relative to the
imported ``histotripsy`` package = SC, the imported ``armctl`` package = AC).

Checkouts are located through the packages this interpreter would import
(``importlib.util.find_spec``: nothing is imported, so importing this module has no side
effects), never through a fixed home-directory path: the element table then always comes from
the sukesChip checkout whose code runs (a worktree such as sukesChip-partitions included), on
any machine.
"""

import importlib.util
import os

import numpy as np

# ---- files -------------------------------------------------------------------------
EXP_DIR             = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_DIR            = os.path.join(EXP_DIR, "save_data")              # one subfolder per day, see runfile.day_dir
CALIBRATION_PATH    = os.path.join(EXP_DIR, "calibration.json")       # a suggestion only: every script takes --calibration explicitly


def package_dir(name: str) -> str | None:
    """Directory of the top-level package ``name`` as this interpreter would import it, without importing it.

    :param name: top-level package name
    :type name: str
    :returns: the package directory; None if the package is not importable
    :rtype: str or None
    """
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.realpath(list(spec.submodule_search_locations)[0])


def checkout_of(path: str) -> str:
    """Nearest directory at or above ``path`` holding ``.git`` (a directory, or a worktree's file).

    :param path: a directory inside a checkout
    :type path: str
    :returns: the checkout root; ``path`` itself when no ``.git`` is found (an installed, non-git
        copy, or a placeholder: git_info then reports no commit)
    :rtype: str
    """
    if not os.path.isdir(path):
        return path
    d = path
    while True:
        if os.path.exists(os.path.join(d, ".git")):
            return d
        up = os.path.dirname(d)
        if up == d:
            return path
        d = up


HISTOTRIPSY_DIR     = package_dir("histotripsy") or "<histotripsy not importable>"   # placeholder fails at first use, not at import
SUKESCHIP_REPO      = checkout_of(HISTOTRIPSY_DIR)                    # the checkout histotripsy imports from, worktree included
ARMCTL_REPO         = checkout_of(package_dir("armctl") or "<armctl not importable>")   # run file's git record only
LIVER_CONFIG_CSV    = os.path.join(HISTOTRIPSY_DIR, "config_file_gen", "array_conf_files", "liverArrayConfig.csv")

# ---- acoustics / array -------------------------------------------------------------
SOUND_SPEED_M_S     = 1482.0                                          # m/s, Transducer.setSoundSpeed default (SC server/arrayServer.py:2575)
F0_HZ               = 750e3                                           # Hz, liver halfPeriodClockCycle 0.667 us (liverArrayConfig.csv DEV DATA)
ARRAY_RADIUS_M      = 0.142                                           # m, liverArrayConfig.csv ref_radius
N_ELEMENTS          = 260                                             # receive elements 0..259 (claude-docs/arrays/liver.md)
TRIGGER_BOARD       = 33                                              # dedicated trigger board, no elements
BOARDS              = np.arange(34)                                   # 0-32 receive + 33 trigger, as dylan_bench_test.py:30
ADC_FULL_SCALE      = 2047                                            # counts, 12-bit signed ADC (int16 container)
SYNC_LAG_S_PER_TICK = 20e-9                                           # s per SyncLagCorr tick of record offset vs own transmit
                                                                      # (claude-docs/findings/acquisition/receive-sync-lag-correction-opposite-sign.md)

# ---- interrogation pulse (pig 17_19Nov2026 treatment_funcs.py:686-711) ----
INTERROG_CT_S       = 0.4e-6                                          # s, charge time (TF:689). NOT the 3 us of dylan_funcs.py:45
INTERROG_GAIN_DB    = 6.0                                             # dB, ADC gain (TF:711)
INTERROG_FIRE_US    = np.array([0, 0.2, 0.3, 0.5, 0.7, 1.1, 1.3, 1.7]) * 0.5e6 / 700e3   # us, per group (TF:703)
INTERROG_LOC_MM     = np.array([[0, 0, 0], [-3, -11, -5], [3, 11, 5], [-5, -5, -7],
                                [5, 5, 7], [-7, -3, -5], [7, 3, 5], [-11, 7, 3]],
                               dtype=float)                           # mm, (x, y, z) per group (TF:704-706)
INTERROG_N_GROUPS   = 8                                               # group m = elements m, m+8, ... (TF:707-709)

# ---- receive window (decisions: constants, easy to change) ------------------------
RX_START_S          = 120e-6                                          # s after the event's time zero; window 120-200 us, focal echo ~192 us (142 mm)
RX_DURATION_S       = 80e-6                                           # s -> 400 samples at 5 MHz (~9-15 cm)
RX_FS_HZ            = 5e6                                             # Hz, must be 50 MHz / integer (SC utils/domain/commands.py beginDataAcq doc)

# ---- trigger out (dylan_funcs.py:39-40, 73-75) -------------------------------------
TRIG_NUM            = 0                                               # output trigger index
TRIG_AT_S           = 27.5e-6                                         # s, cursor of the TTL edge; > 0 (two edges at cursor 0 collide)
TRIG_DURATION_S     = 10e-6                                           # s, TTL high time

# ---- PRFs ----------------------------------------------------------------------------
PRF_SLOW_HZ         = 10.0                                            # Hz
PRF_FAST_HZ         = 100.0                                           # Hz

# ---- acquisition modes (decisions REVISION 2) -------------------------------------
# live: interrogation pulse only; boards return per-channel / per-board squared-difference
#       norms against a reference held on the boards (the pig gating path). raw: every
#       waveform of every event buffered on the boards (after_loop) and streamed to disk.
MODE_LIVE           = "live"
MODE_RAW            = "raw"
MODES               = (MODE_RAW, MODE_LIVE)
MODE_ARM_ONLY       = "armonly"                                       # arm motion only: no array, no supply, no waveforms (session.NullSource); not in MODES
ROLE_DRIFT          = "drift"                                         # phase role: interrogation waveforms fetched at home at the end of a live run (session.PhaseSpec.kind)
RAW_FAST_HZ         = 50.0                                            # Hz, raw-mode high rate; LOWER IT if the hardware cannot keep up
LIVE_PRFS_HZ        = (100.0, 10.0)                                   # Hz, live-mode rates (the pig gate ran 100 Hz on liver)
RAW_PRFS_HZ         = (RAW_FAST_HZ, 10.0)                             # Hz, raw-mode rates
LIVE_REF_RULE       = "medoid"                                        # "medoid" (as used in vivo) or "home_medoid" (candidates within LIVE_HOME_TOL_*)
LIVE_HOME_TOL_M     = 0.25e-3                                         # m, home tolerance of the "home_medoid" rule
LIVE_HOME_TOL_RAD   = np.deg2rad(0.1)                                 # rad
LIVE_REF_MAX_PULSES = 2000                                            # reference pulses used for the medoid at acquisition (even subsample above)
LIVE_CH_OPS         = [6]                                             # per-channel op: sum of squared difference vs long-term slot 0 (TF:231)
LIVE_BOARD_OPS      = [0]                                             # per-board op: float sum of the channel values -> f[8] (TF:232)
LIVE_HOST_OP_IDENTIFY = 0                                             # host_data_ops id of the reference-identify pulse (RGH:360, "identifyRefWf")
LIVE_HOST_OP_SCORE  = 2                                               # host_data_ops id of each live test pulse (RGH:362, "detectRespMotionFast")
RESULT_LATENCY_S    = 2.0e-3                                          # s, fire -> live result at the host; ~1.9 ms realtime turnaround (claude-docs/findings/timing/realtime-turnaround-decomposition-2026-10-20.md), Linux host; UNMEASURED here

# ---- multi-reference closed loop (VPETS_motion_comp; common/mref.py) -----------------------
MODE_MREF           = "mref"                                          # phases of the K-reference closed loop: role "reference" = capture + load, else treatment / check
MREF_CH_OPS         = [3]                                             # per-channel op: sum sq diff vs every live slot 0..ref_wf_count-1 (SC client/data_processing_funcs.h:644-674)
MREF_BOARD_OPS      = [8]                                             # per-board op: f[k] = sum over the board's good channels for slot k (SC client/data_processing_funcs.h:1579-1612)
MREF_MAX_REFS       = 10                                              # f[] holds 10 floats (SC client/structure_defs.h:719, utils/clientObjects/structures.py:1359); op 8 writes f[k] unchecked
MREF_HOST_OP_LOAD   = 4                                               # host_data_ops tag of the capture's load pulse (the host loads the K slots)
MREF_HOST_OP_FRAME  = 5                                               # host_data_ops tag of each treatment-frame interrogation
MREF_HOST_OP_CHECK  = 6                                               # host_data_ops tag of a check pulse (K distances, no waveforms, hw_refs.py)
PROBE_HOST_OP_ARM   = 7                                               # hw_oneshot.py: the result whose resume sets FIRE
PROBE_HOST_OP_CTRL_SET = 8                                            # hw_oneshot.py: control branch, FIRE read set (before the clear)
PROBE_HOST_OP_CTRL_UNSET = 9                                          # hw_oneshot.py: control branch, FIRE read clear (set never landed)
PROBE_HOST_OP_SET   = 10                                              # hw_oneshot.py: probe branch, FIRE still set after the clearing sync
PROBE_HOST_OP_CLEARED = 11                                            # hw_oneshot.py: probe branch, FIRE cleared by clear_user_flag_after
# Demo user flags are raw USER_FLAG_DEMO_BASE (200) + n. Raw 200-202 are NOT free: the client reads
# cond_vals[200] (mute rule: 1 = silence elements of pulses steered at x <= 0), [201] (percentage of
# those elements that still fire) and [202] (per-pulse percentage) on EVERY pulse
# (SC client/program_execution_handler.h:1263-1340). As 0 / 1 here, RUN = 1 would mute every pulse at
# x <= 0, the interrogation at x = 0 included. Nothing else in the client reads a fixed index.
USER_FLAG_DEMO_BASE_RAW = 200                                         # SC utils/clientObjects/constants.py:66 USER_FLAG_DEMO_BASE
CLIENT_RESERVED_RAW_FLAGS = (200, 201, 202)                           # read by the client's mute rule, never written by this experiment
MREF_RUN_FLAG       = 3                                               # demo user flag (raw 203): frame while loop runs while set
MREF_FIRE_FLAG      = 4                                               # demo user flag (raw 204): the frame's treatment pulse fires while set
assert not {USER_FLAG_DEMO_BASE_RAW + f for f in (MREF_RUN_FLAG, MREF_FIRE_FLAG)} & set(CLIENT_RESERVED_RAW_FLAGS), \
    "a script flag collides with the client's mute-rule flags (raw 200-202)"
try:                                                                  # sukesChip constants.py DPROC_STAMP_FLAG_SET, where the imported sukesChip has it
    from histotripsy.utils.clientObjects.constants import DPROC_STAMP_FLAG_SET as STAMP_FLAG_PRESENT
except ImportError:
    STAMP_FLAG_PRESENT = 0x01                                         # result header stamp_flags bit 0: the header carries a stamp
MREF_SYN_RESUME_S   = 0.5e-3                                          # s, synthetic: host decision -> next fire allowed (resume to the boards)
MREF_SYN_ARRAY_TIMEOUT_S = 2.0                                        # s, synthetic: no resume this long -> backend replays the last one (client >= 2 s, SC client/utils.h:1098-1100)
EVENT_GUARD_S       = 20e-6                                           # s, minimum time after a receive window ends before the next event

# ---- power supply: never a default voltage (decisions; treatment_script CLAUDE.md 2.1)
USE_POWER_SUPPLY    = False
PS_VOLTAGE          = None                                            # V; None -> refuse to enable
PS_CURRENT          = None                                            # A; None -> refuse to enable

# ---- board memory and segment sizing -----------------------------------------------
BOARD_MEM_BYTES     = 0x20000000                                      # B per board, MAX_RECV_MEM_ALLOCD (SC client/defined_vals_and_macros.h:323)
CH_PER_BOARD_SLOTS  = 8                                               # MAX_RX_DEVICES_PER_BOARD (SC client/defined_vals_and_macros.h:194)
PARTITION_BYTES_CH  = BOARD_MEM_BYTES // CH_PER_BOARD_SLOTS           # 64 MiB per channel (SC client/update_subsystem_default_settings_vals.h:1350-1356)
FULL_MARGIN_BYTES   = 0x8000 * 2                                      # B, buffer counts as FULL within MAX_RECLEN*2 of the end (SC client/rcv_funcs.h:245-247)
BULK_PREAMBLE_BYTES = 36                                              # B per record, BULKPulsePreamble_t (SC utils/clientObjects/structures.py:1480-1508)
BOARD_FILL_FRACTION = 0.5                                             # of the partition; the liver client predates the in-loop flush fix
                                                                      # (claude-docs/findings/acquisition/after-loop-buffer-full-flush-never-resumes.md)
MAX_SEGMENT_HOST_BYTES = 1.5e9                                        # B of int16 waveforms held in host RAM per segment (in-memory segments only;
                                                                      #   streamed raw segments are limited by the board fill only)
RAW_PAGE_BYTES_CH   = 4 * 2**20                                       # B per channel per bulk page (HISTO_BULK_PAGE_BYTES): bounds the SDK's page copy
                                                                      #   to ~1 GB on this 18 GB host (default slot ~16 MB/ch -> ~4 GB copies)
DISK_WRITE_BYTES_S  = 400e6                                           # B/s, assumed sustained HDF5 write rate (planning estimate only)
BULK_RATE_BYTES_S   = 37e6                                            # B/s, after_loop transfer on the liver bench (308 Mb/s, scout_array Q2)
WRITE_CHUNK_PULSES  = 64                                              # pulses per HDF5 write call (keeps each GIL hold short)
LIVE_FLUSH_S        = 1.0                                             # s, live results appended + flushed to the run file at least this often
LOOP_STALL_S        = 0.020                                           # s, run_segment pump-loop iterations longer than this are recorded (/diagnostics)
LOOP_STALL_MAX      = 20000                                           # stalls stored per run; later ones are counted only

# ---- robot ---------------------------------------------------------------------------
RTDE_RATE_HZ        = 125.0                                           # Hz, CB3 RTDE / servo rate (AC backends/universal_robots/config.py:11)
SERVO_LOOKAHEAD_S   = 0.1                                             # s, URServoParams default (AC backends/universal_robots/driver.py:116-127)
SERVO_GAIN          = 300                                             # URServoParams default
SERVO_MAX_SPEED_M_S = 0.05                                            # m/s -> ServoGuard step 0.6 mm at 125 Hz (AC core/types.py:107-138)
SERVO_MAX_ANG_RAD_S = np.deg2rad(10.0)                                # rad/s -> ServoGuard step 2.1 mrad at 125 Hz
SERVO_FIRST_STEP_M  = 0.001                                           # m, first setpoint vs measured pose
SERVO_FIRST_STEP_RAD = np.deg2rad(0.5)                                # rad
SETTLE_QD_RAD_S     = 5e-3                                            # rad/s; armctl's 1e-3 is below actual_qd noise (docs/hardware_tests.md:152,155)
SETTLE_PACKETS      = 8                                               # consecutive quiet packets
SETTLE_TIMEOUT_S    = 3.0                                             # s, then warn (never raise)
TRACKING_LAG_S      = 0.115                                           # s, measured servoj delay at slider 100 % (docs/ur_driver_notes.md:725-744)
MIN_SPEED_FRACTION  = 0.999                                           # pendant slider must be 100 %
HOME_TOL_M          = 0.005                                           # m, refuse to approach home from farther than this
HOME_TOL_RAD        = np.deg2rad(2.0)                                 # rad
HOME_MOVE_SPEED_M_S = 0.005                                           # m/s, blocking move home (same speed as geometry.approach)
HOME_MOVE_ACCEL_M_S2 = 0.02                                           # m/s^2
MOVE_OVERHEAD_S     = 0.5                                             # s per blocking move in the duration bound, beyond armctl's timeout + settle
MOVE_MONITOR_PERIOD_S = 0.004                                         # s, fence / stale-pose check period during blocking-move phases
MOVE_STOP_REPEATS   = 5                                               # arm.stop() retries 50 ms apart while a blocking move is still in flight

# ---- default motions (experiment writers override) ---------------------------------
EXCURSION_M         = 0.0225                                          # m, excursion from home
EXCURSION_SPEED_M_S = 0.025                                           # m/s
MOVE_ACCEL_M_S2     = 0.1                                             # m/s^2, peak of the raised-cosine accel ramps
ROT_EXCURSION_RAD   = np.deg2rad(5.0)                                 # rad, placeholder: rotation-about-axis amplitude (open question)
ROT_SPEED_RAD_S     = np.deg2rad(5.0)                                 # rad/s, placeholder
ROT_ACCEL_RAD_S2    = np.deg2rad(20.0)                                # rad/s^2
HOLD_S              = 2.0                                             # s, hold at home between excursions
N_REPEATS           = 3
STAIR_LEVELS_M      = np.array([0.25, 0.5, 1.0, 2.0, 3.0]) * 1e-3        # m, cumulative offsets visited in order
STAIR_HOLD_S        = 2.0                                             # s
STAIR_SPEED_M_S     = 0.005                                           # m/s
ELLIPSE_A_M         = 0.0075                                          # m, major semi-axis: 15 mm peak-to-peak (liver SI-like)
ELLIPSE_B_M         = 0.0025                                          # m, minor semi-axis (hysteresis)
ELLIPSE_PERIOD_S    = 4.0                                             # s
ELLIPSE_DWELL_FRAC  = 0.4                                             # fraction of the period held at end-exhale
PIVOT_MAX_RAD       = np.deg2rad(3.0)                                 # rad, pivot amplitude about each lateral axis
PIVOT_SPEED_RAD_S   = np.deg2rad(1.0)                                 # rad/s
REF_CYCLES          = 3                                               # cycles of the motion in the reference segment

# ---- hard caps a calibration envelope may not exceed --------------------------------
HARD_MAX_EXCURSION_M  = 0.05                                          # m, any axis
HARD_MAX_ROT_RAD      = np.deg2rad(15.0)                              # rad
HARD_MAX_SPEED_M_S    = 0.05                                          # m/s
HARD_MAX_ANG_RAD_S    = np.deg2rad(15.0)                              # rad/s
HARD_MAX_ACCEL_M_S2   = 0.5                                           # m/s^2
HARD_MAX_ANG_ACCEL_RAD_S2 = np.deg2rad(90.0)                          # rad/s^2
HARD_MAX_TCP_EXCURSION_M = 0.10                                       # m
HARD_MAX_FENCE_MARGIN_M = 0.005                                       # m; a mm-for-m slip (1.0) would switch the fence off
HARD_MAX_FENCE_MARGIN_RAD = np.deg2rad(2.0)                           # rad
HARD_MAX_TRACKING_ERR_M = 0.010                                       # m (~2x the 115 ms lag at the 50 mm/s speed cap)
HARD_MAX_CLEARANCE_M  = 0.20                                          # m, phantom-to-array gap at home along -z
CLEARANCE_MARGIN_M    = 0.005                                         # m, gap always kept: phantom point z >= -(clearance - this)

# ---- operator confirmation and calibration freshness -------------------------------
GO_WORD             = "go"                                            # typed to start any motion
CONFIRM_WORD        = "confirm"                                       # typed to accept the calibration for this invocation
ENABLE_WORD         = "ENABLE"                                        # typed, per run, before HV output
SUPPLY_OFF_WORD     = "OFF"                                           # typed when the array is used without --power-supply
CAL_MAX_AGE_DAYS    = 0                                               # calibration must be from today (local date) for a real arm
POSE_STALE_S        = 0.5                                             # s; newest logged packet older than this at a setpoint -> stop
CT_PERMISSION_S     = 2.0e-6                                          # s; ct >= this needs an explicit override (sukesChip CLAUDE.md 2)
CT_REFUSE_S         = 3.0e-6                                          # s; ct >= this is always refused
MAX_PRF_HZ          = 500.0                                           # Hz; pulse / frame rate cap (sukesChip CLAUDE.md 2)

# ---- synthetic source ----------------------------------------------------------------
SYN_PHANTOM_HALF_M  = np.array([0.10, 0.10, 0.05])                    # m, half extents along array (x, y, z) at home; 10 cm along the acoustic axis
SYN_N_SCATTERERS    = 20000                                           # in the whole cuboid (~5 per cm^3)
SYN_CORE_RADIUS_M   = 0.020                                           # m, denser sphere about the focus
SYN_CORE_PER_CM3    = 20.0                                            # scatterers per cm^3 inside the core (background adds ~5)
# Fully developed speckle at the focus. Focal resolution cell of the full aperture at 750 kHz:
# lateral ~ lambda F# ~ 1.2 mm (lambda 1.98 mm; speckle_spec_final.md 3.0), axial ~ c x FWHM(envelope) / 2
# = 1482 x 2.355 x SYN_PULSE_SIGMA_S / 2 ~ 1.7 mm -> ~1.2 x 1.2 x 1.7 = 2.5 mm^3 = 0.0025 cm^3.
# 1500 per cm^3 gives ~4 scatterers per cell (>= ~3 for developed speckle). The radius covers the
# focal gate (+-1.5 us ~ +-1.1 mm in range) with margin; render time grows with scatterer count
# (4 mm: ~400 extra, 66 -> 78 ms/pulse at 238 ch; 6 mm: ~1360 extra, 104 ms/pulse), so the radius,
# not the density, is kept small.
SYN_FOCAL_RADIUS_M  = 0.004                                           # m
SYN_FOCAL_PER_CM3   = 1500.0                                          # scatterers per cm^3 within SYN_FOCAL_RADIUS_M
SYN_ACTIVE_RADIUS_M = 0.040                                           # m, scatterers farther from the focus are not computed
SYN_TAPER_M         = 0.005                                           # m, cos^2 fade at the active-sphere edge
SYN_PULSE_SIGMA_S   = 1.0e-6                                          # s, Gaussian envelope sigma of the 750 kHz pulse
SYN_ECHO_RMS_COUNTS = 200.0                                           # counts, RMS of the noise-free home interrogation record
SYN_NOISE_COUNTS    = 4.0                                             # counts, per-sample Gaussian noise
SYN_DIRECTIVITY_EXP = 1.0                                             # element amplitude ~ cos(theta)^exp
SYN_START_LATENCY_S = 0.004                                           # s, simulated executeCommand -> first fire
SYN_RESULT_LATENCY_S = 2.0e-3                                         # s, simulated fire -> live result arrival
SYN_BOARD_SKEW_PPM  = 50.0                                            # simulated per-board clock skew bound
SYN_STAMP_JITTER_S  = 10e-6                                           # s, simulated per-record stamp jitter

# ---- clock fitting -----------------------------------------------------------------
START_LATENCY_S     = 0.0                                             # s, executeCommand return -> first fire on the real array; UNMEASURED:
                                                                      #   measure with hw_checkout.py "latency" (sync.estimate_time_offset)
TX_DEAD_ELEMENTS    = (17,)                                           # devIdx with no transmit transient, not BadTx (claude-docs/arrays/liver.md, 2026-10-29);
                                                                      #   default for calibration.json "tx_dead_elements"
CTRL_FIT_WINDOW_S   = 2.0                                             # s, lower-envelope bins for controller -> host

# ---- run_vpets.py overrides (common/settings.py); no-op when run without the master ----------
from . import settings as _settings   # noqa: E402
_settings.apply(globals(), "common.config")
RAW_PRFS_HZ = (RAW_FAST_HZ, 10.0)                                     # re-derived after an override
LIVE_PRFS_HZ = tuple(LIVE_PRFS_HZ)
