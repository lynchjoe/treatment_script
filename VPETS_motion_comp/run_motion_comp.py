"""VPETS motion compensation in vitro: the one script to edit and run.

1. Set the constants in SETTINGS. 2. Uncomment the lines you want in RUNS. 3. Run:

    ~/.venvs/vpets_in_vitro/bin/python run_motion_comp.py                  # dispatch the uncommented runs
    ~/.venvs/vpets_in_vitro/bin/python run_motion_comp.py --print-settings # the settings and who uses them

Each run is its own process; the child's own prompts (confirm, go, GO, ENABLE, calibration, angles,
outlines) reach you unchanged. With REAL_ARM, REAL_ARRAY, USE_POWER_SUPPLY and REAL_GE all False
everything runs against fakes (dry run: fake arm, synthetic array, PyAppAPI's synthetic movie).
The acquisition settings reach every child through one JSON file (common/settings.py, env
VPETS_SETTINGS), saved next to the output and recorded in each run file; it also sets the children's
SAVE_DIR to SAVE_ROOT. Stage settings (breaths, K, variant ...) go as command-line flags.

Folders: everything of a session day in ``<SAVE_ROOT>/<ddMonyy>/`` (run files, ``ge_<name>/``
sets, targets, registration, references, readout); calibrations in ``<SAVE_ROOT>/calibration/``;
bench checks in ``<SAVE_ROOT>/checkout/<ddMonyy>/``. Later stages find earlier outputs in the
session's folder by their names and stop the queue when that is ambiguous (two candidates) or
missing. The day is fixed when the master starts: a session that runs past midnight keeps its
start day for every entry's folder, default calibration name and lookups (every child gets its
exact folder as --out-dir and writes there as given, adding no day folder of its own).

S2: each arm run gets its probe angle (motion_runs s2 --angle, from S2_ANGLES_DEG); ge_capture
asks, per clip, for the arm-run file and refuses a run of another angle or a clip outside the
run's time. S1: registration reads the commanded points from the clouds_*.json of the session
whose ``params`` is CLOUD_PARAMS (or CLOUDS_FILE).

"SECOND TERMINAL" entries (GE capture during an arm run or between cloud fires) are not run by
the master, which runs one child at a time: it prints the command to paste into a second
terminal and waits for Enter.

Entries that need the phantom at a given place (fire_clouds and the S1 stills: CLOUD_POSITION; the
post-treatment stills: that site's home pose) first print the required arm position and block
until the operator types its name. Nothing moves the arm there: the operator does. The
confirmation is written into that entry's settings file (``master_confirmed``). A settings file is
written only for an entry that runs (or is handed to a second terminal), with mode "x"; a --plan
gets a temporary one, and a plan that exits nonzero (a PROBLEM) stops the queue.
"""

import numpy as np

# =====================================================================================
# SETTINGS
# =====================================================================================
# ---- devices (all False = dry run on fakes) ----
REAL_ARM            = False
REAL_ARRAY          = False
USE_POWER_SUPPLY    = False                                # needs REAL_ARRAY, PS_VOLTAGE, PS_CURRENT; each run asks ENABLE (CLAUDE.md 2.1: ask Joseph first)
REAL_GE             = False                                # False = ge_capture / hw_ge on PyAppAPI's synthetic movie
ROBOT_HOST          = "192.168.1.12"
GE_HOST             = "192.168.1.201:6542"                 # host:port, PLACEHOLDER (ge_capture.GE_HOST)
GE_PROCESSING       = "cartesian"                          # ge_capture / hw_ge --processing; "rendered" if cartesian is blank (Linux, PyAppAPI FINDINGS 1)
PS_VOLTAGE          = None                                 # V, no default
PS_CURRENT          = None                                 # A, no default
ALLOW_HIGH_CT       = False                                # True permits 2-3 us charge times (never >= 3 us)
STEER_READBACK      = False                                # True passes --steer-readback to treat / hw_loop (each board's applied
                                                           #   steering per fired frame; hw_loop's cold --fake-refs run has it anyway)
DRY_CHANNELS        = 32                                   # synthetic stored channels in a dry run (None = all); ignored on the real array

# ---- paths ----
SAVE_ROOT           = "/Volumes/T7/VPETS_motion"           # absolute; <day>/, calibration/, checkout/<day>/. External T7 drive (exFAT), must be mounted
CALIBRATION_FILES   = {"site1": None, "site2": None, "site3": None}   # per site; None = <SAVE_ROOT>/calibration/calibration_<site>_<ddMonyy>.json (today's)
CAL_MOUNT           = "PLACEHOLDER: phantom, mount, fiducials"         # description stored in each calibration
CAL_OFFSET_MM       = None                                 # mm (x, y, z), installed TCP -> phantom point (tool frame); None refused on the real arm
CAL_AXES_BASE       = None                                 # (array +z, array +x) as robot-base directions, e.g. ("+y", "+x"); None = teach by jogging

# ---- sites (D5: one site per arm, one home pose per site) ----
SITES               = {"site1": "none", "site2": "gated", "site3": "comp"}   # site -> arm, PLACEHOLDER assignment

# ---- acquisition (common/config.py) ----
RX_START_S          = 120e-6                               # s, receive start after the fire
RX_DURATION_S       = 80e-6                                # s, receive length (400 samples)
RX_FS_HZ            = 5e6                                  # Hz, 50 MHz / integer
INTERROG_CT_S       = 0.4e-6                               # s, interrogation charge time
INTERROG_GAIN_DB    = 6.0                                  # dB
BOARD_FILL_FRACTION = 0.5                                  # of the 64 MiB per-channel board buffer
START_LATENCY_S     = 0.0                                  # s, assumed executeCommand -> first fire
RESULT_LATENCY_S    = 2.0e-3                               # s, assumed fire -> live result
BULK_RATE_BYTES_S   = 37e6                                 # B/s, after_loop transfer

# ---- S1 registration ----
CLOUD_PARAMS        = "cavitate"                           # fire_clouds parameter set; "no_cavitate" for a cold check
CLOUD_TAGS          = ("c0", "xp", "xn", "yp", "yn", "zp", "zn")   # registration.CLOUD_POINTS_A_MM labels
REG_CLOUD_SESSIONS  = {k: f"PLACEHOLDER/{k}.json" for k in CLOUD_TAGS}   # pigMotion session/export per cloud (made by hand)
REG_FIT             = "free"                               # "free" | "axis" (registration.py docstring)
REG_APPLY_AXIS_OFFSET = False                              # apply the fitted rotation-axis offset
REGISTRATION_FILE   = None                                 # I2 path; None = the one registration_*.json in today's folder
CLOUDS_FILE         = None                                 # fire_clouds output; None = the one clouds_*.json of CLOUD_PARAMS in today's folder
CLOUD_POSITION      = "PLACEHOLDER: arm pose holding the phantom so every CLOUD_POINTS_A_MM point is outside every treatment site"   # typed-confirmed before S1

# ---- S2 motion imaging ----
S2_ANGLES_DEG       = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)   # deg, holder ticks, one arm run each, PLACEHOLDER
S2_BREATHS          = 5                                    # breaths per arm run (motion_runs.S2_BREATHS)
GE_CLIP_S           = 12.0                                 # s, GE take inside the breaths (ge_capture.CLIP_S)
TARGET_CSV          = {"site1": "PLACEHOLDER/site1.csv", "site2": "PLACEHOLDER/site2.csv", "site3": "PLACEHOLDER/site3.csv"}   # pigMotion export per site (made by hand)

# ---- S3 reference run / S4 references ----
S3_BREATHS          = 10                                   # breaths (motion_runs.S3_BREATHS)
S3_RATE_HZ          = 100.0                                # Hz, raw interrogation-only rate (as exp2 raw --no-speckle)
REF_K               = 8                                    # references incl. rest (D1)
REF_K_THR           = 3.0                                  # threshold = mean + k_thr std, PLACEHOLDER

# ---- S6 treatment ----
VARIANT             = "offset"                             # "partition" | "offset" (DESIGN.md S5)
PARAM_SET           = "no_cavitate"                        # "cavitate" | "no_cavitate" (D3)
TREAT_BREATHS       = None                                 # None = treat.treat_breaths

# ---- S7 readout ----
SECTION_PHOTOS      = {s: f"PLACEHOLDER/{s}_sections/*.jpg" for s in SITES}   # glob per site, sorted = cutting order
SECTION_MM_PER_PX   = None                                 # mm/px, from a ruler in the photos
SECTION_SPACING_MM  = None                                 # mm between slices
SECTION_FIDUCIAL    = {s: None for s in SITES}             # 0-based slice holding each site's fiducial
SECTION_CUT_AXIS    = None                                 # signed A axis normal to the slices, e.g. "+y"
SECTION_IMAGE_RIGHT = None                                 # signed A axis along photo right
SECTION_IMAGE_DOWN  = None                                 # signed A axis along photo down


# =====================================================================================
# RUNS: uncomment what to run, in order.
# =====================================================================================
def RUNS():
    return [
        # ---- S0 calibration: one home pose per site (D5); vpets_in_vitro_2026/session_calibration.py ----
        # calibrate("site1"),
        # calibrate("site2"),
        # calibrate("site3"),
        # ---- bench checks (DESIGN.md 6), each on its own ----
        # hw_ge(),                                      # GE alone
        # hw_refs(4),                                   # array; the supply only with USE_POWER_SUPPLY
        # hw_loop("offset", "site1", fake_k=4),         # K fake references: synthetic, or the real array cold
        # hw_oneshot(),                                 # array, cold: boards clear FIRE? treat refuses cavitate without it (today)
        # partitions: sukesChip tools/diagnostics/steering_partition_check.py
        #   (worktree branch vpets-motion-partitions, not on sukesChip main), run by hand from that worktree
        # ---- S1 registration (once per session; arm at CLOUD_POSITION, typed confirmation, arm still) ----
        # fire_clouds("no_cavitate"),                   # sequence check below cavitation
        # ge_stills("clouds", *CLOUD_TAGS, position="clouds", second_terminal=True),   # SECOND TERMINAL: image each cloud before the next GO
        # fire_clouds(CLOUD_PARAMS),                    # GO per cloud
        # -- by hand: one pigMotion session per cloud (registration.py docstring) -> REG_CLOUD_SESSIONS --
        # registration(),
        # ---- S2 motion imaging + targets, per site ----
        # ge_clips("site1"),                            # SECOND TERMINAL: one take per angle, during each arm run below
        # *s2_arm("site1"),                             # one arm-only run per S2_ANGLES_DEG; type its file name at ge_capture
        # -- by hand: pigMotion on site1's clips (fiducial clicks, start/end frames, +x label, export) -> TARGET_CSV --
        # targets("site1"),
        # ge_clips("site2"),
        # *s2_arm("site2"),
        # targets("site2"),
        # ge_clips("site3"),
        # *s2_arm("site3"),
        # targets("site3"),
        # ---- S3 reference run, per site (raw, interrogation only; supply on) ----
        # s3_run("site1"),
        # s3_run("site2"),
        # s3_run("site3"),
        # ---- S4 references (offline) ----
        # references("site1"),
        # references("site2"),
        # references("site3"),
        # hw_loop("offset", "site1"),                   # closed loop on site1's I3 file, no dose
        # hw_loop("partition", "site1"),
        # ---- S6 treatment: arm from SITES; VARIANT, PARAM_SET ----
        # treat("site1"),                               # none
        # treat("site2"),                               # gated
        # treat("site3"),                               # comp
        # treat("site1", variant="partition"),          # the other steering variant
        # treat("site2", variant="partition"),
        # treat("site3", variant="partition"),
        # ---- S7 readout ----
        # ge_stills("site1-post", position="site1"),   # post-treatment stills at the S2 angles; typed confirmation: arm at site1's home
        # readout_bmode("site1"),
        # ge_stills("site2-post", position="site2"),
        # readout_bmode("site2"),
        # ge_stills("site3-post", position="site3"),
        # readout_bmode("site3"),
        # -- by hand: cut the phantom, photograph each slice -> SECTION_PHOTOS --
        # readout_section("site1"),
        # readout_section("site2"),
        # readout_section("site3"),
        # readout_summary(),                            # resumed treatments: readout_summary({"site1": [run1, run2]})
    ]


# =====================================================================================
# dispatcher (nothing to edit below)
# =====================================================================================
import argparse          # noqa: E402
import datetime          # noqa: E402
import json              # noqa: E402
import glob              # noqa: E402
import os                # noqa: E402
import shlex             # noqa: E402
import shutil            # noqa: E402
import subprocess        # noqa: E402
import sys               # noqa: E402
import tempfile          # noqa: E402
import time              # noqa: E402
from dataclasses import dataclass, field   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
VPETS_DIR = os.path.join(os.path.dirname(HERE), "vpets_in_vitro_2026")
CALIBRATION_SCRIPT = os.path.join(VPETS_DIR, "session_calibration.py")   # referenced, never copied
CHILD_GRACE_S = 30.0          # s, after Ctrl-C the child gets this long to clean up (HV off, arm stop) before SIGTERM
FREE_MARGIN = 1.2             # free disk must exceed planned raw bytes x this
FREE_EXTRA_B = 5e9            # B, plus this


@dataclass
class Entry:
    """One queued run: a child script and its own arguments; command() adds devices and paths.

    :ivar kind: which command() branch builds it (the child's CLI)
    :ivar folder: "day" (<root>/<day>), "checkout" (<root>/checkout/<day>) or "calibration"
    :ivar site: the site (its calibration file, its files)
    :ivar second_terminal: printed for a second terminal, not run by the master
    :ivar position: arm position the operator must confirm by typing it before the entry runs: a
        site (its home pose) or "clouds" (CLOUD_POSITION); None = no confirmation
    """
    label: str
    kind: str
    script: str
    args: list
    folder: str = "day"
    site: str | None = None
    arm: bool = False
    array: bool = False
    ge: bool = False
    raw_bytes: float = 0.0
    plan_flag: bool = False
    second_terminal: bool = False
    position: str | None = None
    extra: dict = field(default_factory=dict)


_SESSION_DAY: str | None = None       # set once by main: the day folder of the whole session


def _today() -> str:
    """:returns: the session's day folder name, ``ddMonyy`` (runfile.day_dir's format): fixed when
        main starts, so a session past midnight stays in one folder; today's before that
    :rtype: str
    """
    return _SESSION_DAY or datetime.datetime.now().strftime("%d%b%y")


def _site(site: str) -> str:
    """:param site: site name
    :type site: str
    :returns: the site, checked against SITES
    :rtype: str
    :raises SystemExit: not in SITES
    """
    if site not in SITES:
        raise SystemExit(f"site {site!r} is not in SITES {list(SITES)}")
    return site


# ---- entries --------------------------------------------------------------------------
def calibrate(site: str) -> Entry:
    """S0: vpets_in_vitro_2026/session_calibration.py for one site's home pose."""
    return Entry(f"calibrate {site}", "calibrate", CALIBRATION_SCRIPT, [], "calibration", _site(site), arm=True)


def hw_ge() -> Entry:
    """GE bench check (hw_ge.py)."""
    return Entry("hw_ge", "hw_ge", "hw_ge.py", [], "checkout", ge=True)


def hw_refs(k: int = 4) -> Entry:
    """K slots on the boards and K distances back (hw_refs.py), no arm; never the supply (DESIGN.md 6)."""
    return Entry(f"hw_refs K={k}", "hw_refs", "hw_refs.py", ["--k", str(int(k))], "checkout", array=True)


def hw_oneshot() -> Entry:
    """Cold probe that the boards honour clear_user_flag_after (hw_oneshot.py); never the supply."""
    return Entry("hw_oneshot", "hw_oneshot", "hw_oneshot.py", [], "checkout", array=True)


def hw_loop(variant: str, site: str, fake_k: int | None = None) -> Entry:
    """Closed loop without a dose (hw_loop.py) on site's calibration; fake_k = fake references (synthetic, or the real array cold)."""
    return Entry(f"hw_loop {variant} {site}" + (f" fake K={fake_k}" if fake_k else ""), "hw_loop", "hw_loop.py",
                 ["--variant", variant], "checkout", _site(site), arm=True, array=True, extra={"fake_k": fake_k})


def fire_clouds(params: str) -> Entry:
    """S1 clouds (fire_clouds.py), no arm motion; the arm must hold the phantom at CLOUD_POSITION (typed)."""
    return Entry(f"fire_clouds {params}", "fire_clouds", "fire_clouds.py", ["--params", params], array=True,
                 position="clouds")


def _position(position: str) -> str:
    if position != "clouds":
        _site(position)
    return position


def ge_stills(name: str, *tags: str, position: str, second_terminal: bool = False) -> Entry:
    """GE stills (ge_capture.py stills) into <day>/ge_<name>/; tags default to the name. ``position``
    (a site, or "clouds") is the arm position the operator confirms by typing it first."""
    return Entry(f"ge stills {name}" + (f" {' '.join(tags)}" if tags else ""), "ge", "ge_capture.py",
                 ["stills", "--name", name] + (["--tags", *tags] if tags else []), ge=True,
                 second_terminal=second_terminal, position=_position(position), extra={"name": name})


def ge_clips(site: str) -> Entry:
    """S2 clips (ge_capture.py clips) into <day>/ge_<site>/, for a second terminal during the arm runs."""
    return Entry(f"ge clips {site}", "ge", "ge_capture.py",
                 ["clips", "--name", _site(site), "--seconds", f"{GE_CLIP_S:g}"], site=site, ge=True,
                 second_terminal=True, extra={"name": site})


def registration() -> Entry:
    """S1 fit (registration.py) from REG_CLOUD_SESSIONS."""
    args = [f"--cloud={k}={v}" for k, v in REG_CLOUD_SESSIONS.items()] + ["--fit", REG_FIT]
    return Entry("registration", "registration", "registration.py",
                 args + (["--apply-axis-offset"] if REG_APPLY_AXIS_OFFSET else []))


def s2_arm(site: str) -> list:
    """S2: one arm-only run per angle of S2_ANGLES_DEG (motion_runs.py s2 --angle): the angle is
    recorded in the run, and ge_capture refuses a clip of another angle linked to it."""
    return [Entry(f"s2 arm {site} angle {a:g} deg", "motion", "motion_runs.py",
                  ["s2", "--site", _site(site), "--angle", f"{a:g}", "--breaths", str(int(S2_BREATHS))], site=site,
                  arm=True, plan_flag=True) for a in S2_ANGLES_DEG]


def targets(site: str) -> Entry:
    """S2 -> I1 (targets.py) from TARGET_CSV[site] and the registration."""
    return Entry(f"targets {site}", "targets", "targets.py",
                 ["--site", _site(site), "--csv", TARGET_CSV[site]], site=site)


def _s3_raw_bytes() -> float:
    sys.path.insert(0, HERE)
    import motion_runs as MR
    from common import array_io, config as C, events as EV, session
    ev = EV.event_list(S3_RATE_HZ, C.MODE_RAW, speckle=False)
    phases, _ = MR.build_s3_phases(S3_RATE_HZ, ev, S3_BREATHS)
    n_ch = len(array_io.load_channel_map())
    pl = session.plan(phases, n_ch)
    return float(sum(pl[p.name]["n_iter"] * n_ch * sum(2 * e.n_samples for e in ev) for p in phases))


def s3_run(site: str) -> Entry:
    """S3 reference run (motion_runs.py s3)."""
    return Entry(f"s3 reference run {site}", "motion", "motion_runs.py",
                 ["s3", "--site", _site(site), "--rate", f"{S3_RATE_HZ:g}", "--breaths", str(int(S3_BREATHS))],
                 site=site, arm=True, array=True, raw_bytes=_s3_raw_bytes(), plan_flag=True)


def references(site: str, run: str | None = None) -> Entry:
    """S4 (references.py) from site's S3 run (None: the one s3_<site>_* in today's folder)."""
    return Entry(f"references {site}", "references", "references.py", [], site=_site(site), extra={"run": run})


def treat(site: str, variant: str | None = None, params: str | None = None) -> Entry:
    """S6 (treat.py): the site's arm (SITES), its I3 file from today's folder."""
    v, p = variant or VARIANT, params or PARAM_SET
    return Entry(f"treat {site} {SITES[_site(site)]} {v} {p}", "treat", "treat.py",
                 ["--arm", SITES[site], "--variant", v, "--params", p, "--site", site]
                 + (["--breaths", str(int(TREAT_BREATHS))] if TREAT_BREATHS else []),
                 site=site, arm=True, array=True, plan_flag=True)


def readout_bmode(site: str) -> Entry:
    """S7 (readout.py bmode) from <day>/ge_<site>-post/ and the site's I1 file."""
    return Entry(f"readout bmode {site}", "readout_bmode", "readout.py", ["bmode", "--site", _site(site)], site=site)


def readout_section(site: str) -> Entry:
    """S7 (readout.py section) from SECTION_PHOTOS[site]."""
    return Entry(f"readout section {site}", "readout_section", "readout.py", ["section", "--site", _site(site)], site=site)


def readout_summary(runs: dict | None = None) -> Entry:
    """S7 (readout.py summary): every site of SITES with its treat run, from ``runs`` {site: path, or
    a list of paths for a run resumed with --resume-from, first run first} or else the one
    treat_<site>_<arm>_<VARIANT>_<PARAM_SET>_* in today's folder (two or more stop the queue: name
    them in ``runs``)."""
    return Entry("readout summary", "readout_summary", "readout.py", ["summary"], extra={"runs": runs or {}})


# ---- paths and files -----------------------------------------------------------------------
def day_dir(root: str) -> str:
    """:param root: save root
    :type root: str
    :returns: ``<root>/<ddMonyy>`` (not created)
    :rtype: str
    """
    return os.path.join(root, _today())


def out_dir(root: str, e: Entry) -> str:
    """:param root: save root
    :type root: str
    :param e: entry
    :type e: Entry
    :returns: the entry's output folder (Entry.folder)
    :rtype: str
    """
    if e.folder == "calibration":
        return os.path.join(root, "calibration")
    if e.folder == "checkout":
        return os.path.join(root, "checkout", _today())
    return day_dir(root)


def calibration_path(root: str, site: str) -> str:
    """:param root: save root
    :type root: str
    :param site: site
    :type site: str
    :returns: CALIBRATION_FILES[site], or today's ``calibration_<site>_<ddMonyy>.json``
    :rtype: str
    """
    return CALIBRATION_FILES.get(site) or os.path.join(root, "calibration", f"calibration_{site}_{_today()}.json")


def _one(pattern: str, what: str) -> str:
    """The single file matching a glob, else SystemExit naming the candidates."""
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"{what}: {len(hits)} files match {pattern}" + (f" {hits}" if hits else "")
                         + "; name the file explicitly")
    return hits[0]


def _refs_path(root: str, site: str) -> str:
    sys.path.insert(0, HERE)
    import references as RF
    return RF.default_path(day_dir(root), site, REF_K, REF_K_THR, True)


def _registration_path(root: str) -> str:
    return REGISTRATION_FILE or _one(os.path.join(day_dir(root), "registration_*.json"), "registration")


def _clouds_path(root: str) -> str:
    """:param root: save root
    :type root: str
    :returns: CLOUDS_FILE, else the one clouds_*.json in the session folder fired with CLOUD_PARAMS
    :rtype: str
    :raises SystemExit: none or several
    """
    if CLOUDS_FILE:
        return CLOUDS_FILE
    hits = []
    for p in sorted(glob.glob(os.path.join(day_dir(root), "clouds_*.json"))):
        try:
            with open(p) as fh:
                if json.load(fh).get("params") == CLOUD_PARAMS:
                    hits.append(p)
        except (OSError, ValueError):
            continue
    if len(hits) != 1:
        raise SystemExit(f"clouds: {len(hits)} clouds_*.json fired with {CLOUD_PARAMS!r} in {day_dir(root)} {hits}; "
                         "set CLOUDS_FILE")
    return hits[0]


def _targets_path(root: str, site: str) -> str:
    p = os.path.join(day_dir(root), f"{site}_targets.json")
    if not os.path.exists(p):
        raise SystemExit(f"{p} does not exist: run targets({site!r}) first")
    return p


# ---- device flags ------------------------------------------------------------------------------
def _ps() -> list:
    """:returns: the supply flags (USE_POWER_SUPPLY only)
    :rtype: list[str]
    """
    return ["--power-supply", "--ps-voltage", f"{PS_VOLTAGE:g}", "--ps-current", f"{PS_CURRENT:g}"]


def _array_flags(high_ct: bool = True, supply: bool = True) -> list:
    """--array (+ supply flags if ``supply``) when REAL_ARRAY; nothing for the synthetic array."""
    dev = []
    if REAL_ARRAY:
        dev.append("--array")
        if USE_POWER_SUPPLY and supply:
            dev += _ps()
    if ALLOW_HIGH_CT and high_ct:
        dev.append("--allow-high-ct")
    return dev


def _dry_channels() -> list:
    return ["--channels", str(int(DRY_CHANNELS))] if (not REAL_ARRAY and DRY_CHANNELS) else []


def _ge_flags() -> list:
    return (["--host", GE_HOST] if REAL_GE else ["--synthetic"]) + ["--processing", GE_PROCESSING]


def _session_dev(e: Entry, root: str) -> list:
    """Flags of a session.add_device_args script: calibration, arm, array (an arm-only entry never
    gets --array or --power-supply)."""
    dev = ["--calibration", calibration_path(root, e.site)]
    if e.arm and REAL_ARM:
        dev += ["--robot-host", ROBOT_HOST]
    if e.array:
        dev += _array_flags()
    return dev


def _readback() -> list:
    """:returns: ["--steer-readback"] when STEER_READBACK, else [] (the scripts' own defaults)
    :rtype: list of str
    """
    return ["--steer-readback"] if STEER_READBACK else []


def command(e: Entry, root: str) -> list:
    """The child's command line (each branch matches that child's argparse). No hardware flag when
    the corresponding device constant is False."""
    script = e.script if os.path.isabs(e.script) else os.path.join(HERE, e.script)
    day, k = day_dir(root), e.kind
    if k == "calibrate":
        if CAL_OFFSET_MM is None and REAL_ARM:
            raise SystemExit("CAL_OFFSET_MM is None: measure the installed-TCP -> phantom-point offset first")
        dev = ["--robot-host", ROBOT_HOST] if REAL_ARM else ["--dry-run", "--yes"]
        offset = CAL_OFFSET_MM if CAL_OFFSET_MM is not None else (0.0, 0.0, 200.0)      # dry run only
        if CAL_AXES_BASE is not None:
            dev.append("--axes-base=" + ",".join(CAL_AXES_BASE))   # '=' form: a leading '-' would parse as a flag
        os.makedirs(os.path.join(root, "calibration"), exist_ok=True)
        return [PY, script, *dev, "--mount", CAL_MOUNT, "--offset-mm", *[f"{v:g}" for v in offset],
                "--out", calibration_path(root, e.site)]
    if k == "hw_ge":
        return [PY, script, *_ge_flags(), "--out-dir",
                os.path.join(out_dir(root, e), "hw_ge_" + datetime.datetime.now().strftime("%H%M%S"))]
    if k == "hw_oneshot":
        return [PY, script, *(["--array"] if REAL_ARRAY else []), "--out-dir", out_dir(root, e)]
    if k == "hw_refs":
        return [PY, script, *e.args, *_array_flags(high_ct=False, supply=False), *_dry_channels(),
                "--out-dir", out_dir(root, e)]
    if k == "hw_loop":
        fk = e.extra.get("fake_k")
        if fk and REAL_ARRAY and USE_POWER_SUPPLY:
            raise SystemExit(f"{e.label}: fake references on the real array only cold (hw_loop.py N4); USE_POWER_SUPPLY is on")
        refs = ["--fake-refs", str(int(fk)), *_dry_channels()] if fk else ["--refs", _refs_path(root, e.site)]
        return [PY, script, *e.args, *refs, *_session_dev(e, root), *_readback(), "--out-dir", out_dir(root, e)]
    if k == "fire_clouds":
        dev = _array_flags() if REAL_ARRAY else ["--yes"]
        return [PY, script, *e.args, *dev, "--out-dir", day]
    if k == "ge":
        return [PY, script, *e.args, *_ge_flags(), "--out-dir", os.path.join(day, f"ge_{e.extra['name']}")]
    if k == "registration":
        return [PY, script, *e.args, "--clouds-json", _clouds_path(root), "--out-dir", day]
    if k == "targets":
        return [PY, script, *e.args, "--registration", _registration_path(root), "--out-dir", day]
    if k == "motion":
        ch = _dry_channels() if e.array else []
        return [PY, script, *e.args, *_session_dev(e, root), *ch, "--out-dir", day]
    if k == "references":
        run = e.extra.get("run") or _one(os.path.join(day, f"s3_{e.site}_*_raw_*.h5"), f"S3 run of {e.site}")
        return [PY, script, run, "--site", e.site, "--k", str(int(REF_K)), "--k-thr", f"{REF_K_THR:g}",
                "--targets", _targets_path(root, e.site)]
    if k == "treat":
        refs = _refs_path(root, e.site)
        if os.path.exists(refs) or REAL_ARRAY:
            src = ["--refs", refs]
        else:
            print(f"  DRY RUN: {refs} does not exist; synthetic references (--fake-refs {REF_K})")
            src = ["--fake-refs", str(int(REF_K)), *_dry_channels()]
        return [PY, script, *e.args, *src, *_session_dev(e, root), *_readback(), "--out-dir", day]   # used as given (treat.py new_run_path directory=)
    if k == "readout_bmode":
        return [PY, script, *e.args, "--stills", os.path.join(day, f"ge_{e.site}-post"),
                "--targets", _targets_path(root, e.site), "--out-dir", day]
    if k == "readout_section":
        photos = sorted(glob.glob(SECTION_PHOTOS[e.site]))
        if not photos:
            raise SystemExit(f"no section photos match {SECTION_PHOTOS[e.site]}")
        vals = {"--mm-per-px": SECTION_MM_PER_PX, "--spacing-mm": SECTION_SPACING_MM,
                "--fiducial-section": SECTION_FIDUCIAL[e.site], "--cut-axis": SECTION_CUT_AXIS,
                "--image-right": SECTION_IMAGE_RIGHT, "--image-down": SECTION_IMAGE_DOWN}
        unset = [f for f, v in vals.items() if v is None]
        if unset:
            raise SystemExit(f"set the SECTION_* settings first ({' '.join(unset)})")
        opts = [f"{f}={v}" for f, v in vals.items()]                # '=' form: "-z" would parse as a flag
        return [PY, script, *e.args, "--photos", *photos, *opts, "--out-dir", day]
    if k == "readout_summary":
        arms = []
        for site, arm in SITES.items():
            # treat.py names its file treat_<site>_<arm>_<variant>_<params>_HHMMSS.h5 (treat.py main, tag)
            run = e.extra["runs"].get(site) or _one(os.path.join(day, f"treat_{site}_{arm}_{VARIANT}_{PARAM_SET}_*.h5"),
                                                    f"treat run of {site} ({arm}, {VARIANT}, {PARAM_SET})")
            arms += ["--arm", arm, site, *([run] if isinstance(run, str) else run)]
        return [PY, script, *e.args, *arms, "--mask-dir", day, "--out-dir", day]
    raise SystemExit(f"{e.label}: unknown kind {k!r}")


# ---- settings -----------------------------------------------------------------------------------
def user_settings() -> dict:
    """The common/ REGISTRY settings defined in SETTINGS (validated by common/settings.py); the
    others in REGISTRY belong to vpets_in_vitro_2026's experiment modules and are not used here."""
    sys.path.insert(0, HERE)
    from common import settings as S
    g = globals()
    out = {}
    for name, (mod, *_rest) in S.REGISTRY.items():
        if name in S.INTERNAL or not mod.startswith("common.") or name not in g:
            continue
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
    for name, v in vals.items():
        mod, attr, _, _, note = S.REGISTRY[name]
        print(f"{name:26s} {str(v)[:34]:34s} {mod}.{attr}  {note}")
    print("master only (passed as command-line flags): devices, paths, SITES, S1-S7 stage settings")


def settings_content(values: dict, root: str, confirmed: dict | None = None) -> dict:
    """Settings file content: common/settings.py's schema with SAVE_DIR = root, values validated by
    settings.convert, plus the operator's typed position confirmation (``master_confirmed``, a
    top-level key settings.load ignores).

    :param values: user_settings()
    :type values: dict
    :param root: save root
    :type root: str
    :param confirmed: confirm_position output, or None
    :type confirmed: dict or None
    :rtype: dict
    """
    sys.path.insert(0, HERE)
    from common import settings as S
    conv = {k: S.convert(k, v) for k, v in {**values, "SAVE_DIR": root}.items()}
    d = {"schema": S.SCHEMA, "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in conv.items()}}
    if confirmed is not None:
        d["master_confirmed"] = confirmed
    return d


def write_settings(e: Entry, root: str, values: dict, confirmed: dict | None = None) -> str:
    """Settings file of an entry that runs, next to its output; created with mode "x", so an
    existing file is refused, never replaced.

    :param e: entry
    :type e: Entry
    :param root: save root
    :type root: str
    :param values: user_settings()
    :type values: dict
    :param confirmed: confirm_position output, or None
    :type confirmed: dict or None
    :returns: path written
    :rtype: str
    :raises FileExistsError: the name is taken
    """
    d = out_dir(root, e)
    os.makedirs(d, exist_ok=True)
    tag = "".join(c if c.isalnum() else "_" for c in e.label)[:60]
    path = os.path.join(d, f"settings_{datetime.datetime.now().strftime('%H%M%S')}_{tag}.json")
    content = settings_content(values, root, confirmed)
    with open(path, "x") as fh:
        json.dump(content, fh, indent=1)
    return path


def position_text(position: str, root: str) -> str:
    """:param position: a site or "clouds"
    :type position: str
    :param root: save root
    :type root: str
    :returns: what the arm must be holding, in words
    :rtype: str
    """
    if position == "clouds":
        return f"S1 cloud position: {CLOUD_POSITION}"
    return f"{position}'s home pose ({position}'s fiducial at the focus; calibration {calibration_path(root, position)})"


def confirm_position(e: Entry, root: str, ask) -> dict | None:
    """Blocking typed confirmation of the arm position an entry needs (nothing is moved here).

    :param e: entry (Entry.position)
    :type e: Entry
    :param root: save root
    :type root: str
    :param ask: prompt function
    :type ask: callable
    :returns: {"position", "text", "confirmed_at"}; None when the entry needs none
    :rtype: dict or None
    :raises SystemExit: the operator did not type the position
    """
    if e.position is None:
        return None
    text = position_text(e.position, root)
    print(f"  ARM POSITION REQUIRED: {text}")
    try:
        typed = ask(f"  type '{e.position}' once the arm holds the phantom there (anything else stops the queue): ")
    except EOFError:
        typed = ""
    if typed.strip() != e.position:
        raise SystemExit(f"arm position {e.position!r} not confirmed")
    return {"position": e.position, "text": text,
            "confirmed_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}


def plan_ok(cmd: list, values: dict, root: str) -> bool:
    """Run the child's --plan with a temporary settings file (outside SAVE_ROOT, removed after), so
    an entry that is then skipped leaves no settings file behind.

    :param cmd: the child's command
    :type cmd: list[str]
    :param values: user_settings()
    :type values: dict
    :param root: save root
    :type root: str
    :returns: the plan exited 0 (no PROBLEM)
    :rtype: bool
    """
    fd, tmp = tempfile.mkstemp(prefix="motion_comp_plan_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(settings_content(values, root), fh)
        return subprocess.run([*cmd, "--plan"], cwd=HERE, env={**os.environ, "VPETS_SETTINGS": tmp}).returncode == 0
    finally:
        os.unlink(tmp)


# ---- master ------------------------------------------------------------------------------------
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
    """:param d: folder
    :type d: str
    :param before: paths there before the run
    :type before: set
    :returns: files created since, sorted
    :rtype: list[str]
    """
    now = set(glob.glob(os.path.join(d, "**", "*"), recursive=True)) if os.path.isdir(d) else set()
    return sorted(f for f in now - before if os.path.isfile(f))


def _flatten(queue: list) -> list:
    out = []
    for e in queue:
        out.extend(e if isinstance(e, list) else [e])
    return out


def main(argv: list[str] | None = None, ask=input, runs: list | None = None) -> int:
    """Dispatch the uncommented RUNS.

    :param argv: command line (None: sys.argv[1:])
    :type argv: list[str] or None
    :param ask: prompt function (input; scripted in tests)
    :type ask: callable
    :param runs: queue instead of RUNS() (tests)
    :type runs: list or None
    :returns: 0 if every run completed, 1 if the queue stopped
    :rtype: int
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-settings", action="store_true")
    ap.add_argument("--save-root", default=None, help="override SAVE_ROOT (tests)")
    args = ap.parse_args(argv)
    if args.print_settings:
        print_settings()
        return 0
    root = args.save_root or SAVE_ROOT
    if root == "PLACEHOLDER" or not os.path.isabs(root):
        raise SystemExit(f"SAVE_ROOT is {root!r}: set an absolute path in SETTINGS first")
    if not os.path.isdir(root):
        raise SystemExit(f"SAVE_ROOT {root} does not exist (drive not mounted?); refusing, nothing written")
    if USE_POWER_SUPPLY and (not REAL_ARRAY or PS_VOLTAGE is None or PS_CURRENT is None):
        raise SystemExit("USE_POWER_SUPPLY needs REAL_ARRAY and explicit PS_VOLTAGE / PS_CURRENT")
    global _SESSION_DAY
    _SESSION_DAY = datetime.datetime.now().strftime("%d%b%y")
    values = user_settings()
    queue = _flatten(runs if runs is not None else RUNS())
    dry = not (REAL_ARM or REAL_ARRAY or USE_POWER_SUPPLY or REAL_GE)
    print("=" * 78)
    if dry:
        print("DRY RUN: REAL_ARM, REAL_ARRAY, USE_POWER_SUPPLY and REAL_GE are all False -> fakes only")
    print(f"REAL_ARM={REAL_ARM} ({ROBOT_HOST})  REAL_ARRAY={REAL_ARRAY}  USE_POWER_SUPPLY={USE_POWER_SUPPLY} "
          f"({PS_VOLTAGE} V, {PS_CURRENT} A)  REAL_GE={REAL_GE} ({GE_HOST})")
    print(f"save root: {root}  (session day: {day_dir(root)}, kept past midnight)\nsites: {SITES}")
    print(f"queued ({len(queue)}):")
    for i, e in enumerate(queue, 1):
        print(f"  {i:2d}. {e.label}" + ("   [SECOND TERMINAL]" if e.second_terminal else ""))
    print("=" * 78)
    if not queue:
        print("nothing uncommented in RUNS")
        return 0
    for i, e in enumerate(queue, 1):
        try:
            cmd = command(e, root)
        except SystemExit as exc:
            print(f"\n[{i}] {e.label}: {exc}; queue stopped")
            return 1
        d = out_dir(root, e)
        print(f"\n[{i}/{len(queue)}] {e.label}\n  command: {shlex.join(cmd)}\n  output:  {d}")
        if e.raw_bytes:
            free = shutil.disk_usage(root).free
            print(f"  planned raw data <= {e.raw_bytes / 1e9:.2f} GB, free {free / 1e9:.1f} GB")
            if free < e.raw_bytes * FREE_MARGIN + FREE_EXTRA_B:
                print("  NOT ENOUGH FREE SPACE; queue stopped")
                return 1
        try:
            confirmed = confirm_position(e, root, ask)
        except SystemExit as exc:
            print(f"  {exc}; queue stopped")
            return 1
        if e.second_terminal:
            env = {**os.environ, "VPETS_SETTINGS": write_settings(e, root, values, confirmed)}
            print(f"  settings: {env['VPETS_SETTINGS']}")
            print("  SECOND TERMINAL: paste this there and keep it open (the master does not run it):\n"
                  f"    cd {shlex.quote(HERE)} && VPETS_SETTINGS={shlex.quote(env['VPETS_SETTINGS'])} {shlex.join(cmd)}")
            try:
                ans = ask("  Enter once it is running (q = quit): ").strip()
            except EOFError:
                ans = "q"
            if ans == "q":
                return 1
            continue
        if e.plan_flag and not plan_ok(cmd, values, root):
            print("  the plan reported a PROBLEM (nonzero exit); queue stopped")
            return 1
        try:
            ans = ask("  go = run, s = skip, q = quit: ").strip()
        except EOFError:
            ans = "q"
        if ans == "s":
            continue
        if ans != "go":
            print("  quit")
            return 1
        env = {**os.environ, "VPETS_SETTINGS": write_settings(e, root, values, confirmed)}
        print(f"  settings: {env['VPETS_SETTINGS']}")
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
