"""Lesion scan: the arm sweeps the phantom at constant speed through a fixed GE image plane, each GE
frame is given the phantom's position along the sweep, and a scan taken before the treatments is
registered to one taken after them so that the two image stacks can be subtracted (H12, DESIGN.md S7).

Geometry. The probe is held still at one angle while the arm translates the phantom along one
array axis (SCAN_AXIS) across the image plane, so successive frames are parallel slices through
the phantom. Lesions lying in one line inside the image plane (along the direction perpendicular
to the sweep; array x for a y sweep) are all imaged by one sweep. The operator runs the same sweep
before and after the treatments (``--label pre`` / ``--label post``); segmentation of the
difference stack is the operator's.

``scan`` (arm only, one run file; as motion_runs ``s2``: session.run in config.MODE_ARM_ONLY, the
calibration's typed confirm and envelope, the arm log, the run-file name printed before and after
the motion). One phase "test": STILL_SETTLE_S still at home, then home -> -SCAN_HALF_RANGE_M at
APPROACH_SPEED_M_S, LEAD_S still, a constant-speed sweep at SCAN_SPEED_M_S to +SCAN_HALF_RANGE_M,
TAIL_S still, and back to home at APPROACH_SPEED_M_S. Every move is geometry.move_linear
(raised-cosine ramps at SCAN_ACCEL_M_S2, so the sweep is at constant speed except for its first and
last SCAN_SPEED_M_S * pi / (2 SCAN_ACCEL_M_S2) s). ``--probe-angle`` (deg) is recorded in the
params as ``angle_deg``, where ge_capture checks it against the clip's. The path is checked against
the calibration's envelope before any device (sweep_envelope_problems names the axis and the
excess, then geometry.validate_trajectory as session.run does); a sweep wider than the envelope
needs a calibration whose envelope states it, never a looser check here. ``--plan`` prints the
timeline, the clip length to ask the capture machine for (clip_request) and the envelope verdict,
and moves nothing. The run's params (``lesion_scan``: kind "lesion_scan", label, every scan_*
constant, the trajectory rate) and the phase's ``trajectory_meta`` (kind "lesion_scan") rebuild the
commanded path with build_scan_phase.

Linking. A clip recorded on the Linux machine is linked on the Mac (``ge_capture.py link``). It
links when it lies inside the run or holds the whole sweep with its lead and tail stills
("sweep_in_clip"; ge_capture.check_arm_times, scan_sweep_window finds the sweep in the arm log).

``table CLIP.mp4``: one row per frame of a linked clip, written to ``<stem>.scan.csv`` and
``<stem>.scan.json`` (exclusive create; never replaced). Frame times are the scanner's own
(``scanner_time_s``) shifted by the median receipt offset onto the capture machine's clock, then
by the link's clock offset onto the arm run's clock (wall), then onto the arm log's perf_counter
clock by the closed_utc anchor (ge_capture.arm_motion_utc). The phantom position at each frame is
the MEASURED arm pose (arm log ``p_m``, A frame) interpolated there. The anchor's slack (the run's
close latency, 0.5 to 0.9 s on the bench) makes the true arm time later than the table's by 0 ..
slack, i.e. a position error up to slack x speed (1 to 2 mm at 2 mm/s): larger than the
slice-to-slice registration a subtraction needs, hence ``align``.

Sign convention. ``disp_mm`` is the phantom point's displacement from home along the signed scan
axis (A frame, arm log ``p_m``). The image plane is fixed in A, so when the phantom has moved by
+d the plane cuts the phantom at -d in the phantom's own coordinates (relative to where the plane
cut it at home): ``slice_in_phantom_mm`` = -``disp_mm``. ``align`` and lesion positions use that
phantom coordinate.

``align PRE.mp4 POST.mp4``: both clips' lossless frames (``<stem>.npz``, ge_capture.write_take) and
scan tables; the in-sweep frames are resampled linearly in slice position onto a common grid
(GRID_STEP_M). The residual shift of the post stack along the axis is the one maximising the mean
normalised cross-correlation of slice pairs (estimate_shift; over ``--roi`` if given, which should
exclude the treated zone, else the whole frame), searched over +/- SHIFT_SEARCH_M and refined by a
parabola through the peak. The post stack's true slice position = its table's + shift.
Writes ``<pre>__<post>.aligned.npz`` (pre, post, post - pre on the grid; the grid, mm per pixel,
shift, correlations) and ``<pre>__<post>.aligned.png`` (quick look), both exclusive create.

Dry run (fake arm; nothing physical)::

    ~/.venvs/vpets_in_vitro/bin/python lesion_scan.py scan --site site1 --label pre --probe-angle 0 --calibration /tmp/cal_dry.json --plan

Hardware needs --robot-host and a real calibration for that host; there is never an array or a
supply. Every motion needs the typed "go" of session.run.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import ge_capture as GE
import motion_runs as MR
from common import calibration, config as C, geometry as G, runfile, session

# ---- scan path (all overridable on the command line) -------------------------------------------
SCAN_AXIS           = "y"                                             # signed array axis of the sweep (x/y/z, optional +/-), PLACEHOLDER
SCAN_HALF_RANGE_M   = 0.030                                           # m, sweep from -this to +this along SCAN_AXIS, PLACEHOLDER
SCAN_SPEED_M_S      = 0.002                                           # m/s, constant sweep speed, PLACEHOLDER
LEAD_S              = 3.0                                             # s, still at -half range before the sweep, PLACEHOLDER
TAIL_S              = 3.0                                             # s, still at +half range after the sweep, PLACEHOLDER
APPROACH_SPEED_M_S  = 0.010                                           # m/s, home <-> sweep ends, PLACEHOLDER
SCAN_ACCEL_M_S2     = C.HOME_MOVE_ACCEL_M_S2                          # m/s^2, peak acceleration of every move (session's home move)

# ---- run --------------------------------------------------------------------------------------
STILL_SETTLE_S      = MR.STILL_SETTLE_S                               # s, still at home before the phase records
DRY_ARM_NOISE_M     = MR.DRY_ARM_NOISE_M                              # m, fake-arm pose noise
CONST_SPEED_FRAC    = 0.95                                            # commanded speed >= this x SCAN_SPEED_M_S counts as the constant part
CLIP_MARGIN_S       = 5.0                                             # s, the GE take may start this early or late around the phase's "go"
NOMINAL_FPS         = 30.0                                            # Hz, GE frame rate assumed by --plan's slice spacing only

# ---- table ------------------------------------------------------------------------------------
SPEED_WINDOW_S      = 0.1                                             # s, half width of the central difference for the table's speed
TABLE_SUFFIX        = ".scan.csv"
TABLE_JSON_SUFFIX   = ".scan.json"
TABLE_SCHEMA        = "VPETS_motion_comp/lesion_scan_table/1"
AXES                = "xyz"

# ---- align ------------------------------------------------------------------------------------
GRID_STEP_M         = 0.1e-3                                          # m, common slice grid of the aligned stacks
SHIFT_SEARCH_M      = 3.0e-3                                          # m, residual shift searched over +/- this
NCC_BIN_PX          = 4                                               # px, block mean of the ROI before the correlation (speed)
MIN_OVERLAP_FRAC    = 0.5                                             # a shift must keep this fraction of the grid's slices paired
QUICKLOOK_N         = 5                                               # slices in the quick-look figure
ALIGNED_SUFFIX      = ".aligned.npz"
ALIGNED_PNG_SUFFIX  = ".aligned.png"
ALIGNED_SCHEMA      = "VPETS_motion_comp/lesion_scan_aligned/1"
SIGN_NOTE           = ("disp_mm: phantom displaced +disp_mm along the signed scan axis (A frame, arm log p_m); "
                       "the image plane then cuts the phantom at slice_in_phantom_mm = -disp_mm")


def parse_axis(axis: str) -> tuple[str, np.ndarray]:
    """``"y"``, ``"+y"`` or ``"-x"`` to a canonical label and an A-frame unit vector.

    :param axis: signed axis
    :type axis: str
    :returns: (label "+y" / "-x", unit vector (3,))
    :rtype: tuple
    :raises ValueError: not one of x, y, z with an optional sign
    """
    a = axis.strip().lower()
    sign = -1.0 if a.startswith("-") else 1.0
    a = a[1:] if a[:1] in "+-" and a else a
    if a not in AXES or len(a) != 1:
        raise ValueError(f"scan axis {axis!r}: one of x, y, z with an optional + or -")
    u = np.zeros(3)
    u[AXES.index(a)] = sign
    return ("-" if sign < 0 else "+") + a, u


def build_scan_phase(axis: str = SCAN_AXIS, half_range_m: float = SCAN_HALF_RANGE_M,
                     speed_m_s: float = SCAN_SPEED_M_S, lead_s: float = LEAD_S, tail_s: float = TAIL_S,
                     approach_m_s: float = APPROACH_SPEED_M_S, accel_m_s2: float = SCAN_ACCEL_M_S2
                     ) -> tuple[session.PhaseSpec, dict]:
    """The scan phase: home -> -H, lead hold, sweep to +H, tail hold, home (module docstring).

    :param axis: signed array axis of the sweep (parse_axis)
    :type axis: str
    :param half_range_m: H, m (> 0)
    :type half_range_m: float
    :param speed_m_s: sweep speed, m/s (> 0)
    :type speed_m_s: float
    :param lead_s: still at -H before the sweep, s (>= 0)
    :type lead_s: float
    :param tail_s: still at +H after the sweep, s (>= 0)
    :type tail_s: float
    :param approach_m_s: speed of the moves to and from home, m/s (> 0)
    :type approach_m_s: float
    :param accel_m_s2: peak acceleration of every move, m/s^2 (> 0)
    :type accel_m_s2: float
    :returns: (phase "test" in MODE_ARM_ONLY, its trajectory meta; times in s from the phase's first sample)
    :rtype: tuple
    :raises ValueError: a non-positive range, speed or acceleration, a negative hold, a bad axis
    """
    label, u = parse_axis(axis)
    for name, v in (("half range", half_range_m), ("speed", speed_m_s), ("approach speed", approach_m_s),
                    ("acceleration", accel_m_s2)):
        if not v > 0:
            raise ValueError(f"scan {name} must be > 0 (got {v})")
    if lead_s < 0 or tail_s < 0:
        raise ValueError("scan lead and tail holds must be >= 0 s")
    R0, p_lo, p_hi = np.eye(3), -half_range_m * u, half_range_m * u
    rest = G.hold(np.zeros(3), R0, 0.0)                                       # one repeated sample: at rest at both ends
    approach = G.move_linear(np.zeros(3), R0, p_lo, approach_m_s, accel_m_s2)
    lead = G.hold(p_lo, R0, lead_s)
    sweep = G.move_linear(p_lo, R0, p_hi, speed_m_s, accel_m_s2)
    tail = G.hold(p_hi, R0, tail_s)
    back = G.move_linear(p_hi, R0, np.zeros(3), approach_m_s, accel_m_s2)
    tr = rest.then(approach).then(lead).then(sweep).then(tail).then(back).then(rest)
    rate = tr.rate_hz
    i_lead = len(rest) - 1 + len(approach) - 1                                # sample where the lead hold starts
    i0 = i_lead + len(lead) - 1                                               # sample where the sweep starts
    i1 = i0 + len(sweep) - 1
    v = np.abs(np.diff(sweep.p @ u)) * rate                                   # (n_sweep - 1,) m/s
    const = np.flatnonzero(v >= CONST_SPEED_FRAC * speed_m_s)
    meta = {"kind": "lesion_scan", "axis": label, "axis_unit": u.tolist(), "half_range_m": float(half_range_m),
            "speed_m_s": float(speed_m_s), "lead_s": float(lead_s), "tail_s": float(tail_s),
            "approach_m_s": float(approach_m_s), "accel_m_s2": float(accel_m_s2), "rate_hz": float(rate),
            "sweep_s": [i0 / rate, i1 / rate],
            "sweep_const_s": [(i0 + const[0]) / rate, (i0 + const[-1] + 1) / rate] if len(const) else None,
            "approach_s": i_lead / rate, "return_s": back.duration_s, "duration_s": tr.duration_s,
            "path_function": "lesion_scan.build_scan_phase"}
    tr.meta = meta
    return session.PhaseSpec("test", "test", tr, [], 0.0, mode=C.MODE_ARM_ONLY, settle_s=STILL_SETTLE_S), meta


def sweep_envelope_problems(tr: G.Trajectory, calibration_path: str, real_arm: bool) -> list[str]:
    """The scan path against the calibration's envelope, naming each axis the path exceeds and by
    how much (so the operator knows what envelope a scan calibration has to state), then
    geometry.validate_trajectory as session.run does (motion_runs.check_envelope). No limit is relaxed.

    :param tr: scan trajectory
    :type tr: geometry.Trajectory
    :param calibration_path: calibration.json
    :type calibration_path: str
    :param real_arm: a real arm is named (a dry-run calibration is then refused)
    :type real_arm: bool
    :returns: problems (empty: within)
    :rtype: list of str
    """
    cal = calibration.load(calibration_path, allow_dry_run=not real_arm)
    env = calibration.envelope(cal)
    problems = []
    reach = np.abs(tr.p).max(axis=0)                                          # (3,) m
    for k in range(3):
        if reach[k] > env.max_excursion_m[k] + 1e-12:
            problems.append(f"the scan reaches {reach[k] * 1e3:.1f} mm along {AXES[k]}, the envelope of "
                            f"{calibration_path} allows +/-{env.max_excursion_m[k] * 1e3:.1f} mm: "
                            f"{(reach[k] - env.max_excursion_m[k]) * 1e3:.1f} mm over; a scan calibration must state "
                            f"max_excursion_m[{k}] ({AXES[k]}) >= {reach[k]:.4f} m")
    r = float(np.linalg.norm(tr.p, axis=1).max())
    if r > env.max_radius_m + 1e-12:
        problems.append(f"the scan reaches |p| = {r * 1e3:.1f} mm, the envelope allows {env.max_radius_m * 1e3:.1f} mm: "
                        f"{(r - env.max_radius_m) * 1e3:.1f} mm over; a scan calibration must state max_radius_m >= {r:.4f} m")
    if not problems:
        phase = session.PhaseSpec("test", "test", tr, [], 0.0, mode=C.MODE_ARM_ONLY)
        problems = MR.check_envelope([phase], calibration_path, real_arm)
    return problems


def clip_request(meta: dict) -> dict:
    """The GE take that holds the sweep with its lead and tail stills, timed from the phase's typed
    "go" (session.run: the STILL_SETTLE_S settle starts at "go"). A take of ``clip_s`` started within
    CLIP_MARGIN_S of "go" holds the lead start to the tail end with that margin either side.

    :param meta: build_scan_phase meta
    :type meta: dict
    :returns: lead_start_s, sweep_s [start, end], tail_end_s (s after "go"), clip_s (whole s to ask
        the capture machine for), start_window_s [earliest, latest] (s after "go")
    :rtype: dict
    """
    lead0 = STILL_SETTLE_S + meta["approach_s"]
    s0, s1 = (STILL_SETTLE_S + s for s in meta["sweep_s"])
    tail1 = s1 + meta["tail_s"]
    return {"lead_start_s": lead0, "sweep_s": [s0, s1], "tail_end_s": tail1,
            "clip_s": float(math.ceil(tail1 + 2 * CLIP_MARGIN_S)),
            "start_window_s": [-CLIP_MARGIN_S, min(CLIP_MARGIN_S, lead0 - 1.0)]}


def print_plan(meta: dict, tag: str) -> None:
    """The scan's timeline and the GE take to ask for (no device is touched).

    :param meta: build_scan_phase meta
    :type meta: dict
    :param tag: run tag
    :type tag: str
    :rtype: None
    """
    s0, s1 = meta["sweep_s"]
    H = meta["half_range_m"] * 1e3
    print(f"scan {tag}")
    print(f"  settle at home {STILL_SETTLE_S:g} s, then (s from the phase start):")
    print(f"  0.0 .. {meta['approach_s']:.1f}  home -> -{H:.1f} mm along {meta['axis']} at "
          f"{meta['approach_m_s'] * 1e3:.1f} mm/s")
    print(f"  {meta['approach_s']:.1f} .. {s0:.1f}  still at -{H:.1f} mm (lead {meta['lead_s']:g} s)")
    print(f"  {s0:.1f} .. {s1:.1f}  sweep to +{H:.1f} mm at {meta['speed_m_s'] * 1e3:.2f} mm/s"
          + (f" (constant from {meta['sweep_const_s'][0]:.2f} to {meta['sweep_const_s'][1]:.2f})"
             if meta["sweep_const_s"] else ""))
    print(f"  {s1:.1f} .. {s1 + meta['tail_s']:.1f}  still at +{H:.1f} mm (tail {meta['tail_s']:g} s)")
    print(f"  {s1 + meta['tail_s']:.1f} .. {meta['duration_s']:.1f}  back to home")
    print(f"  phase {meta['duration_s']:.1f} s + settle {STILL_SETTLE_S:g} s; slice spacing = speed / GE frame rate "
          f"({meta['speed_m_s'] * 1e3 / NOMINAL_FPS:.3f} mm at {NOMINAL_FPS:g} Hz)")
    cr = clip_request(meta)
    print(f"  GE CLIP: ask the capture machine for {cr['clip_s']:.0f} s (ge_capture.py clips --seconds "
          f"{cr['clip_s']:.0f}) and start it between {cr['start_window_s'][0]:+.0f} and "
          f"{cr['start_window_s'][1]:+.1f} s of typing the phase's 'go'; lead still {cr['lead_start_s']:.1f} s, "
          f"sweep {cr['sweep_s'][0]:.1f} .. {cr['sweep_s'][1]:.1f} s, tail still ends {cr['tail_end_s']:.1f} s after 'go'")


def run_tag(site: str, label: str, angle_deg: float, mid: str) -> str:
    """File-name tag after "scan_".

    :param site: site name
    :type site: str
    :param label: scan label (pre / post / free text without '_', '/' or spaces)
    :type label: str
    :param angle_deg: probe angle, deg
    :type angle_deg: float
    :param mid: runfile.motion_id of the scan path
    :type mid: str
    :returns: "<site>_<label>_a<angle>_<motion id>_armonly"
    :rtype: str
    """
    return f"{site}_{label}_a{GE.angle_label(angle_deg)}_{mid}_{C.MODE_ARM_ONLY}"


# ---- table ------------------------------------------------------------------------------------
def frame_times(ts: dict) -> tuple[np.ndarray, float]:
    """Frame times on the capture machine's clock: the scanner's own frame times shifted by the
    median receipt offset (receipt times carry the network's jitter; the scanner's do not), or the
    receipt times when the scanner gives none.

    :param ts: sidecar ``timestamps``
    :type ts: dict
    :returns: (frame times (n,) POSIX s on the capture clock, receipt jitter s: std of receipt minus fit)
    :rtype: tuple
    """
    host = np.asarray(ts["host_time_s"], float)                                     # (n,) s
    sc = ts.get("scanner_time_s")
    sc = None if sc is None else np.asarray(sc, float)
    if sc is None or len(sc) != len(host) or not np.all(np.isfinite(sc)):
        return host, 0.0
    off = float(np.median(host - sc))
    return sc + off, float(np.std(host - sc - off))


def scan_table(video_path: str) -> tuple[list[dict], dict]:
    """Per-frame phantom position of a clip linked to a lesion-scan run (module docstring, ``table``).

    :param video_path: the clip's ``<stem>.mp4``
    :type video_path: str
    :returns: (rows: frame, scanner_index, clip_time_s, arm_time_s (arm-log perf_counter s), disp_mm,
        slice_in_phantom_mm, the two other A components in mm, speed_mm_s (signed, along the axis),
        in_sweep; summary dict as written to the json)
    :rtype: tuple
    :raises ValueError: the clip is not linked, or not to a lesion-scan run
    """
    import targets
    side = GE.read_sidecar(video_path)
    run_name, arm = GE.arm_fields(video_path, side)
    if arm is None or run_name is None:
        raise ValueError(f"{video_path}: not linked to an arm run (ge_capture link)")
    if arm.get("kind") != "lesion_scan":
        raise ValueError(f"{video_path}: linked to {run_name}, which is not a lesion-scan run")
    path = arm["path"] if os.path.exists(arm["path"]) else GE.resolve_arm_run(run_name, os.path.dirname(
        os.path.abspath(video_path)))
    if path is None:
        raise ValueError(f"{run_name!r} not found")
    link = GE.read_link(video_path)
    offset_s = float(link["clock"]["offset_s"]) if link else 0.0
    t_cap, jitter_s = frame_times(side["timestamps"])                               # (n,) s, capture clock
    mo = GE.arm_motion_utc(path, arm)
    t_arm = t_cap - offset_s - mo["anchor_utc_s"]                                   # (n,) s, arm-log clock
    lg = targets.read_arm_log(path)
    ht, p = lg["host_t_s"], lg["p_m"]                                               # (m,), (m, 3)
    sw = arm["sweep"]
    u = np.asarray(sw["axis_unit"], float)
    k_ax = int(np.argmax(np.abs(u)))
    others = [k for k in range(3) if k != k_ax]
    pf = np.stack([np.interp(t_arm, ht, p[:, k], left=np.nan, right=np.nan) for k in range(3)], 1)   # (n, 3) m
    d = pf @ u                                                                      # (n,) m
    dl = p @ u                                                                      # (m,) m
    w = SPEED_WINDOW_S
    v = (np.interp(t_arm + w, ht, dl, left=np.nan, right=np.nan)
         - np.interp(t_arm - w, ht, dl, left=np.nan, right=np.nan)) / (2 * w)       # (n,) m/s
    w0, w1 = GE.scan_sweep_window(ht, p, sw)
    in_sweep = (t_arm >= w0) & (t_arm <= w1) & np.isfinite(d)
    sc = side["timestamps"].get("scanner_index") or list(range(len(t_cap)))
    rows = [{"frame": i, "scanner_index": int(sc[i]), "clip_time_s": float(t_cap[i] - t_cap[0]),
             "arm_time_s": float(t_arm[i]), "disp_mm": float(d[i] * 1e3), "slice_in_phantom_mm": float(-d[i] * 1e3),
             f"{AXES[others[0]]}_mm": float(pf[i, others[0]] * 1e3), f"{AXES[others[1]]}_mm": float(pf[i, others[1]] * 1e3),
             "speed_mm_s": float(v[i] * 1e3), "in_sweep": bool(in_sweep[i])} for i in range(len(t_cap))]
    ds = np.abs(np.diff(d[in_sweep])) * 1e3 if in_sweep.sum() > 1 else np.array([np.nan])
    geom = side.get("geometry", {})
    summary = {"schema": TABLE_SCHEMA, "video": os.path.basename(video_path), "arm_run": path,
               "sha256_arm_run": GE.sha256_file(path), "axis": sw["axis"], "axis_unit": u.tolist(),
               "half_range_m": sw["half_range_m"], "speed_m_s": sw["speed_m_s"], "angle_deg": side.get("angle_deg"),
               "mm_per_px": geom.get("mm_per_px"), "mm_per_px_note": "(column, row) = (image x, image y)",
               "mm_per_px_mean": geom.get("mm_per_px_mean"), "image_size_px": geom.get("image_size_px"),
               "axis_x_px": geom.get("axis_x_px"), "face_y_px": geom.get("face_y_px"),
               "n_frames": len(rows), "n_in_sweep": int(in_sweep.sum()),
               "mean_slice_spacing_mm": float(np.nanmean(ds)),
               "sweep_arm_s": [w0, w1], "sweep_clip_s": [float(w0 - t_arm[0]), float(w1 - t_arm[0])],
               "clock": {"capture_minus_mac_s": offset_s, "from_link_file": link is not None,
                         "clock_files": link["clock"].get("files") if link else None,
                         "measured_offsets_s": link["clock"].get("measured_offsets_s") if link else None,
                         "arm_log_anchor_utc_s": mo["anchor_utc_s"],
                         "frame_time": "scanner_time_s + median receipt offset" if jitter_s else "host_time_s"},
               "timing": {"anchor_slack_s": mo["slack_s"], "receipt_jitter_s": jitter_s,
                          "position_uncertainty_mm": mo["slack_s"] * sw["speed_m_s"] * 1e3,
                          "note": "true arm times are later than arm_time_s by 0 .. anchor_slack_s "
                                  "(ge_capture.arm_motion_utc), so disp_mm may lag by up to position_uncertainty_mm"},
               "sign": SIGN_NOTE}
    return rows, summary


def write_table(video_path: str) -> tuple[str, str, dict]:
    """scan_table to ``<stem>.scan.csv`` and ``<stem>.scan.json`` (exclusive create).

    :param video_path: the clip's ``<stem>.mp4``
    :type video_path: str
    :returns: (csv path, json path, summary)
    :rtype: tuple
    :raises FileExistsError: either output exists (checked before anything is written)
    """
    stem = os.path.splitext(video_path)[0]
    out_csv, out_json = stem + TABLE_SUFFIX, stem + TABLE_JSON_SUFFIX
    for f in (out_csv, out_json):
        if os.path.exists(f):
            raise FileExistsError(f"{f} exists: a scan table is never replaced")
    rows, summary = scan_table(video_path)
    summary["created"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    summary["csv"] = os.path.basename(out_csv)
    with open(out_csv, "x", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(out_json, "x") as fh:
        json.dump(summary, fh, indent=1)
    return out_csv, out_json, summary


# ---- align ------------------------------------------------------------------------------------
def load_stack(video_path: str) -> dict:
    """The in-sweep frames of one clip and their slice positions, from ``<stem>.npz`` (lossless,
    ge_capture.write_take) and ``<stem>.scan.csv`` / ``.scan.json`` (``table``), sorted by position.

    :param video_path: the clip's ``<stem>.mp4`` (the mp4 itself is not read)
    :type video_path: str
    :returns: frames (n, H, W) uint8, slice_mm (n,) slice_in_phantom_mm ascending, frame (n,) indices
        into the clip, summary (the scan json)
    :rtype: dict
    :raises FileNotFoundError: the npz or the scan table is missing
    :raises ValueError: the table and the npz disagree on the frame count, or < 2 frames in the sweep
    """
    stem = os.path.splitext(video_path)[0]
    for f, how in ((stem + ".npz", "the lossless frames (ge_capture without --no-npz)"),
                   (stem + TABLE_SUFFIX, "lesion_scan.py table"), (stem + TABLE_JSON_SUFFIX, "lesion_scan.py table")):
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} missing: {how}")
    with open(stem + TABLE_JSON_SUFFIX) as fh:
        summary = json.load(fh)
    with open(stem + TABLE_SUFFIX, newline="") as fh:
        rows = list(csv.DictReader(fh))
    frame = np.array([int(r["frame"]) for r in rows])                               # (n_all,)
    pos = np.array([float(r["slice_in_phantom_mm"]) for r in rows])                 # (n_all,) mm
    ins = np.array([r["in_sweep"] == "True" for r in rows]) & np.isfinite(pos)
    with np.load(stem + ".npz") as z:
        allf = z["frames"]                                                          # (n_all, H, W) uint8
    if len(allf) != len(rows):
        raise ValueError(f"{stem}: {len(allf)} frames in the npz, {len(rows)} rows in the scan table")
    if ins.sum() < 2:
        raise ValueError(f"{stem}: {int(ins.sum())} frame(s) in the sweep")
    order = np.argsort(pos[ins], kind="stable")
    idx = frame[ins][order]
    frames = np.ascontiguousarray(allf[idx])                                        # (n, H, W) uint8
    del allf
    return {"frames": frames, "slice_mm": pos[ins][order], "frame": idx, "summary": summary}


def resample(frames: np.ndarray, pos_mm: np.ndarray, grid_mm: np.ndarray, out_dtype: type = np.uint8) -> np.ndarray:
    """Frames resampled linearly in slice position onto a grid (frames at equal positions keep their order).

    :param frames: (n, H, W) frames at pos_mm
    :type frames: np.ndarray
    :param pos_mm: (n,) slice positions, ascending, mm
    :type pos_mm: np.ndarray
    :param grid_mm: (m,) positions inside [pos_mm[0], pos_mm[-1]], mm
    :type grid_mm: np.ndarray
    :param out_dtype: np.uint8 (rounded) or np.float32
    :type out_dtype: type
    :returns: (m, H, W)
    :rtype: np.ndarray
    """
    fi = np.interp(grid_mm, pos_mm, np.arange(len(pos_mm), dtype=float))           # (m,) fractional frame index
    i0 = np.clip(np.floor(fi).astype(int), 0, len(pos_mm) - 2)
    w = (fi - i0).astype(np.float32)                                                # (m,)
    out = np.empty((len(grid_mm),) + frames.shape[1:], out_dtype)                  # (m, H, W)
    for j in range(len(grid_mm)):
        x = (1.0 - w[j]) * frames[i0[j]].astype(np.float32) + w[j] * frames[i0[j] + 1].astype(np.float32)
        out[j] = np.clip(np.rint(x), 0, 255) if out_dtype == np.uint8 else x
    return out


def _roi_features(frames: np.ndarray, roi: tuple[int, int, int, int] | None, bin_px: int) -> np.ndarray:
    """ROI crop, bin_px x bin_px block mean, as float32 (n, h, w)."""
    x0, y0, x1, y1 = roi if roi is not None else (0, 0, frames.shape[2], frames.shape[1])
    f = frames[:, y0:y1, x0:x1]
    h, w = (f.shape[1] // bin_px) * bin_px, (f.shape[2] // bin_px) * bin_px
    if h == 0 or w == 0:
        bin_px, h, w = 1, f.shape[1], f.shape[2]
    f = f[:, :h, :w].astype(np.float32)
    return f.reshape(len(f), h // bin_px, bin_px, w // bin_px, bin_px).mean(axis=(2, 4))


def _normalise(x: np.ndarray) -> np.ndarray:
    """(m, ...) to (m, n_pix) rows of zero mean and unit norm (a constant row stays 0)."""
    z = x.reshape(len(x), -1).astype(np.float64)
    z -= z.mean(axis=1, keepdims=True)
    n = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.where(n > 0, n, 1.0)


def estimate_shift(pre: dict, post: dict, roi: tuple[int, int, int, int] | None = None,
                   search_m: float = SHIFT_SEARCH_M, step_m: float = GRID_STEP_M, bin_px: int = NCC_BIN_PX) -> dict:
    """Residual shift of the post stack along the scan axis: both ROIs resampled onto one grid over
    the positions both tables cover, the mean normalised cross-correlation of slice pairs computed
    for every whole-step shift in +/- search_m (pairs: pre at y, post at table position y - shift),
    and the best refined by a parabola through it and its neighbours. The post stack's true slice
    position is its table's + shift. Speckle decorrelates over the elevation beam width, so the
    curve's peak is about that wide; a peak at the edge of the search is flagged.

    :param pre: load_stack of the pre clip
    :type pre: dict
    :param post: load_stack of the post clip
    :type post: dict
    :param roi: (x0, y0, x1, y1) px, half open, x = column (None: the whole frame)
    :type roi: tuple or None
    :param search_m: half width of the search, m
    :type search_m: float
    :param step_m: grid step, m
    :type step_m: float
    :param bin_px: ROI block mean, px
    :type bin_px: int
    :returns: shift_mm, ncc_opt (at the whole-step peak), ncc_zero (no shift), at_edge (bool),
        shifts_mm (k,), ncc (k,) the curve, n_pairs (k,)
    :rtype: dict
    :raises ValueError: the tables share < 2 grid steps of positions
    """
    g = step_m * 1e3
    lo = max(pre["slice_mm"][0], post["slice_mm"][0])
    hi = min(pre["slice_mm"][-1], post["slice_mm"][-1])
    grid = np.arange(math.ceil(lo / g), math.floor(hi / g) + 1) * g                 # (m,) mm
    if len(grid) < 3:
        raise ValueError(f"the two scans share {max(hi - lo, 0.0):.2f} mm of positions: too little to align")
    za = _normalise(resample(_roi_features(pre["frames"], roi, bin_px), pre["slice_mm"], grid, np.float32))
    zb = _normalise(resample(_roi_features(post["frames"], roi, bin_px), post["slice_mm"], grid, np.float32))
    cc = za @ zb.T                                                                  # (m, m): pre slice j vs post slice i
    K = int(round(search_m / step_m))
    ks, ncc, npair = [], [], []
    for k in range(-K, K + 1):
        dg = np.diagonal(cc, offset=-k)                                             # pairs (j, j - k)
        if len(dg) >= max(2, MIN_OVERLAP_FRAC * len(grid)):
            ks.append(k), ncc.append(float(dg.mean())), npair.append(len(dg))
    ks, ncc = np.array(ks), np.array(ncc)
    b = int(np.argmax(ncc))
    frac = 0.0
    if 0 < b < len(ks) - 1:
        y0, y1, y2 = ncc[b - 1], ncc[b], ncc[b + 1]
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    zero = np.flatnonzero(ks == 0)
    return {"shift_mm": float((ks[b] + frac) * g), "ncc_opt": float(ncc[b]),
            "ncc_zero": float(ncc[zero[0]]) if len(zero) else float("nan"),
            "at_edge": bool(b in (0, len(ks) - 1)), "shifts_mm": ks * g, "ncc": ncc, "n_pairs": np.array(npair)}


def align_stacks(pre: dict, post: dict, shift_mm: float, step_m: float = GRID_STEP_M) -> dict:
    """Both stacks on one grid of slice positions (multiples of step_m, inside both after the shift),
    post at its table position + shift_mm, and the difference post - pre.

    :param pre: load_stack of the pre clip
    :type pre: dict
    :param post: load_stack of the post clip
    :type post: dict
    :param shift_mm: estimate_shift's shift, mm
    :type shift_mm: float
    :param step_m: grid step, m
    :type step_m: float
    :returns: grid_mm (m,), pre (m, H, W) uint8, post (m, H, W) uint8, diff (m, H, W) int16
    :rtype: dict
    :raises ValueError: no overlap after the shift
    """
    g = step_m * 1e3
    pb = post["slice_mm"] + shift_mm                                                # (n_post,) mm, true positions
    lo, hi = max(pre["slice_mm"][0], pb[0]), min(pre["slice_mm"][-1], pb[-1])
    grid = np.arange(math.ceil(lo / g), math.floor(hi / g) + 1) * g                 # (m,) mm
    if len(grid) < 1:
        raise ValueError("the two scans do not overlap after the shift")
    a = resample(pre["frames"], pre["slice_mm"], grid)                              # (m, H, W) uint8
    b = resample(post["frames"], pb, grid)                                          # (m, H, W) uint8
    diff = b.astype(np.int16)
    diff -= a                                                                       # (m, H, W) int16
    return {"grid_mm": grid, "pre": a, "post": b, "diff": diff}


def plot_quicklook(al: dict, mm_per_px: list | None, title: str, n: int = QUICKLOOK_N) -> plt.Figure:
    """Pre, post and post - pre at n slices spread over the middle 80 % of the grid (the centre
    included when n is odd).

    :param al: align_stacks output
    :type al: dict
    :param mm_per_px: (column, row) mm per pixel (None: pixel axes)
    :type mm_per_px: list or None
    :param title: figure title
    :type title: str
    :param n: slices
    :type n: int
    :returns: the figure (not shown)
    :rtype: matplotlib.figure.Figure
    """
    m = len(al["grid_mm"])
    js = np.unique(np.round(np.linspace(0.1 * (m - 1), 0.9 * (m - 1), n)).astype(int))
    H, W = al["pre"].shape[1:]
    ext = [0, W * mm_per_px[0], H * mm_per_px[1], 0] if mm_per_px else [0, W, H, 0]
    dmax = max(1, int(np.percentile(np.abs(al["diff"][js]), 99.5)))
    fig, axs = plt.subplots(3, len(js), figsize=(2.6 * len(js), 7.2), squeeze=False)
    for c, j in enumerate(js):
        for r, (img, kw) in enumerate(((al["pre"][j], dict(cmap="gray", vmin=0, vmax=255)),
                                       (al["post"][j], dict(cmap="gray", vmin=0, vmax=255)),
                                       (al["diff"][j], dict(cmap="RdBu_r", vmin=-dmax, vmax=dmax)))):
            axs[r, c].imshow(img, extent=ext, aspect="equal", **kw)
            axs[r, c].set_xticks([]), axs[r, c].set_yticks([])
        axs[0, c].set_title(f"{al['grid_mm'][j]:+.1f} mm", fontsize=9)
    for r, lab in enumerate(("pre", "post", "post - pre")):
        axs[r, 0].set_ylabel(lab)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def align(pre_path: str, post_path: str, roi: tuple[int, int, int, int] | None = None,
          search_m: float = SHIFT_SEARCH_M, step_m: float = GRID_STEP_M, out_dir: str | None = None) -> dict:
    """``align`` (module docstring): estimate the shift, resample both stacks, write the npz and the PNG.

    :param pre_path: the pre clip's ``<stem>.mp4``
    :type pre_path: str
    :param post_path: the post clip's ``<stem>.mp4``
    :type post_path: str
    :param roi: (x0, y0, x1, y1) px for the correlation (None: whole frame)
    :type roi: tuple or None
    :param search_m: shift search half width, m
    :type search_m: float
    :param step_m: grid step, m
    :type step_m: float
    :param out_dir: output directory (None: the pre clip's)
    :type out_dir: str or None
    :returns: npz, png paths and estimate_shift's result
    :rtype: dict
    :raises FileExistsError: an output exists (checked before anything is computed)
    :raises ValueError: the clips differ in image size, mm per pixel or axis; a bad ROI
    """
    sa, sb = (os.path.splitext(os.path.basename(p))[0] for p in (pre_path, post_path))
    d = out_dir or os.path.dirname(os.path.abspath(pre_path))
    out_npz, out_png = (os.path.join(d, f"{sa}__{sb}{s}") for s in (ALIGNED_SUFFIX, ALIGNED_PNG_SUFFIX))
    for f in (out_npz, out_png):
        if os.path.exists(f):
            raise FileExistsError(f"{f} exists: aligned stacks are never replaced")
    pre, post = load_stack(pre_path), load_stack(post_path)
    A, B = pre["summary"], post["summary"]
    if pre["frames"].shape[1:] != post["frames"].shape[1:]:
        raise ValueError(f"image sizes differ: {pre['frames'].shape[1:]} and {post['frames'].shape[1:]}")
    if A.get("axis") != B.get("axis"):
        raise ValueError(f"scan axes differ: {A.get('axis')} and {B.get('axis')}")
    if A.get("mm_per_px") and B.get("mm_per_px") and not np.allclose(A["mm_per_px"], B["mm_per_px"], rtol=1e-3):
        raise ValueError(f"mm per pixel differ: {A['mm_per_px']} and {B['mm_per_px']}")
    if roi is not None:
        H, W = pre["frames"].shape[1:]
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            raise ValueError(f"--roi {roi} outside the {W} x {H} frame or empty")
    est = estimate_shift(pre, post, roi, search_m, step_m)
    al = align_stacks(pre, post, est["shift_mm"], step_m)
    os.makedirs(d, exist_ok=True)
    with open(out_npz, "xb") as fh:
        np.savez_compressed(
            fh, pre=al["pre"], post=al["post"], diff=al["diff"], grid_mm=al["grid_mm"],
            mm_per_px=np.asarray(A.get("mm_per_px") or [np.nan, np.nan], float), shift_mm=est["shift_mm"],
            ncc_opt=est["ncc_opt"], ncc_zero=est["ncc_zero"], shifts_mm=est["shifts_mm"], ncc=est["ncc"],
            roi=np.asarray(roi if roi is not None else [-1, -1, -1, -1]), grid_step_mm=step_m * 1e3,
            meta=json.dumps({"schema": ALIGNED_SCHEMA, "pre": os.path.basename(pre_path),
                             "post": os.path.basename(post_path), "axis": A.get("axis"),
                             "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                             "grid": "slice_in_phantom_mm (pre's table; post at its table + shift_mm)",
                             "sign": SIGN_NOTE, "diff": "post - pre, int16", "resample": "linear in position",
                             "mm_per_px": "(column, row)", "roi": "x0 y0 x1 y1 px, -1: whole frame",
                             "at_edge": est["at_edge"],
                             "position_uncertainty_mm": [A.get("timing", {}).get("position_uncertainty_mm"),
                                                         B.get("timing", {}).get("position_uncertainty_mm")]}))
    fig = plot_quicklook(al, A.get("mm_per_px"), f"{sa} -> {sb}: post shifted {est['shift_mm']:+.2f} mm "
                         f"(NCC {est['ncc_zero']:.3f} -> {est['ncc_opt']:.3f})")
    with open(out_png, "xb") as fh:
        fig.savefig(fh, format="png", dpi=110)
    plt.close(fig)
    return {"npz": out_npz, "png": out_png, "n_slices": len(al["grid_mm"]), **est}


# ---- CLI --------------------------------------------------------------------------------------
def _main_table(argv: list[str]) -> list[str]:
    """``table CLIP.mp4``."""
    ap = argparse.ArgumentParser(prog="lesion_scan.py table", description="per-frame scan positions of a clip")
    ap.add_argument("video", help="the clip's <stem>.mp4, linked to a lesion-scan run")
    a = ap.parse_args(argv)
    try:
        out_csv, out_json, s = write_table(a.video)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"TABLE REFUSED: {exc}")
        raise SystemExit(1)
    t = s["timing"]
    print(f"{s['n_frames']} frames, {s['n_in_sweep']} in the sweep, mean slice spacing "
          f"{s['mean_slice_spacing_mm']:.3f} mm, {s['mm_per_px']} mm/px (column, row), image {s['image_size_px']} px")
    MR._banner(f"POSITION UNCERTAINTY {t['position_uncertainty_mm']:.2f} mm along {s['axis']}: anchor slack "
               f"{t['anchor_slack_s']:.3f} s x {s['speed_m_s'] * 1e3:.2f} mm/s (disp_mm may lag the truth by up to "
               f"this; use align)\nreceipt jitter {t['receipt_jitter_s'] * 1e3:.1f} ms; clock offset "
               f"{s['clock']['capture_minus_mac_s']:+.3f} s")
    print(f"wrote {out_csv}\nwrote {out_json}")
    return [out_csv, out_json]


def _main_align(argv: list[str]) -> list[str]:
    """``align PRE.mp4 POST.mp4``."""
    ap = argparse.ArgumentParser(prog="lesion_scan.py align", description="register and subtract two scans")
    ap.add_argument("pre", help="the pre-treatment clip's <stem>.mp4 (table written)")
    ap.add_argument("post", help="the post-treatment clip's <stem>.mp4 (table written)")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), default=None,
                    help="correlation region in px (x = column), away from the treated zone (default: whole frame)")
    ap.add_argument("--search", type=float, default=SHIFT_SEARCH_M, help="shift search half width, m (default %(default)s)")
    ap.add_argument("--grid-step", type=float, default=GRID_STEP_M, help="grid step, m (default %(default)s)")
    ap.add_argument("--out-dir", default=None, help="output directory (default: the pre clip's)")
    a = ap.parse_args(argv)
    try:
        r = align(a.pre, a.post, tuple(a.roi) if a.roi else None, a.search, a.grid_step, a.out_dir)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"ALIGN REFUSED: {exc}")
        raise SystemExit(1)
    MR._banner(f"post shifted {r['shift_mm']:+.3f} mm along the scan axis (true post slice = its table + shift)\n"
               f"mean NCC {r['ncc_opt']:.3f} at the optimum, {r['ncc_zero']:.3f} with no shift"
               + ("\nWARNING: the optimum is at the edge of the search: widen --search" if r["at_edge"] else ""))
    print(f"{r['n_slices']} slices\nwrote {r['npz']}\nwrote {r['png']}")
    return [r["npz"], r["png"]]


def main(argv: list[str] | None = None) -> list[str]:
    """``scan``, ``table`` or ``align`` (module docstring).

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :returns: files written ([] for --plan)
    :rtype: list of str
    :raises SystemExit: a refused argument, or (exit 1) --plan reported a PROBLEM or table / align refused
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["table"]:
        return _main_table(argv[1:])
    if argv[:1] == ["align"]:
        return _main_align(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("scan",), help="scan: the arm-only sweep (also: table CLIP.mp4, align PRE.mp4 POST.mp4)")
    session.add_device_args(ap)
    ap.add_argument("--site", required=True, help="site name (no '_', '/' or spaces)")
    ap.add_argument("--label", required=True, help="scan label, e.g. pre / post (no '_', '/' or spaces)")
    ap.add_argument("--probe-angle", type=float, required=True, help="probe angle of this scan, deg")
    ap.add_argument("--axis", default=SCAN_AXIS, help="signed array axis of the sweep (default %(default)s)")
    ap.add_argument("--half-range", type=float, default=SCAN_HALF_RANGE_M, help="m (default %(default)s)")
    ap.add_argument("--speed", type=float, default=SCAN_SPEED_M_S, help="sweep speed, m/s (default %(default)s)")
    ap.add_argument("--lead", type=float, default=LEAD_S, help="s still before the sweep (default %(default)s)")
    ap.add_argument("--tail", type=float, default=TAIL_S, help="s still after the sweep (default %(default)s)")
    ap.add_argument("--approach-speed", type=float, default=APPROACH_SPEED_M_S, help="m/s (default %(default)s)")
    ap.add_argument("--accel", type=float, default=SCAN_ACCEL_M_S2, help="m/s^2 (default %(default)s)")
    ap.add_argument("--out-dir", default=None, help="directory for the run file (default save_data/<day>)")
    ap.add_argument("--plan", action="store_true", help="print the timeline, the GE clip length and the envelope "
                    "verdict, run nothing")
    args = ap.parse_args(argv)
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})",
          flush=True)
    for flag, v in (("--site", args.site), ("--label", args.label)):
        if any(ch in v for ch in "_/ ") or not v:
            ap.error(f"{flag} must be non-empty without '_', '/' or spaces")
    given = {x.split("=")[0] for x in argv if x.startswith("--")}
    bad = [f for f, on in (("--array", args.array), ("--power-supply", args.power_supply)) if on]
    bad += sorted(MR.SYNTHETIC_ONLY_FLAGS & given)
    if bad:
        ap.error(f"the scan is arm only and never uses the array or the supply: drop {' '.join(bad)}")
    try:
        GE.angle_label(args.probe_angle)
        phase, meta = build_scan_phase(args.axis, args.half_range, args.speed, args.lead, args.tail,
                                       args.approach_speed, args.accel)
    except ValueError as exc:
        ap.error(str(exc))
    mid = runfile.motion_id("scan", [phase.trajectory])
    tag = run_tag(args.site, args.label, args.probe_angle, mid)
    real_arm = args.robot_host is not None
    if args.plan:
        print_plan(meta, tag)
        try:
            problems = sweep_envelope_problems(phase.trajectory, args.calibration, real_arm)
        except (OSError, ValueError) as exc:
            problems = [f"envelope not checked: {args.calibration}: {exc}"]
        print("scan envelope: " + ("REFUSED" if problems else "within") + f" ({args.calibration})")
        for p in problems:
            print("PROBLEM:", p)
        if problems:
            raise SystemExit(1)
        return []
    if args.out and args.out_dir:
        ap.error("use --out or --out-dir, not both")
    problems = sweep_envelope_problems(phase.trajectory, args.calibration, real_arm)
    if problems:
        ap.error("; ".join(problems))
    devices = session.devices_from_args(args)
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": DRY_ARM_NOISE_M}
    if args.out:
        out = args.out
    elif args.out_dir:
        out = MR.fresh_path(args.out_dir, f"scan_{tag}")
    else:
        out = runfile.new_run_path("scan", tag)
    if os.path.exists(out):
        ap.error(f"{out} exists; run files are never overwritten")
    cr = clip_request(meta)
    MR._banner(f"LESION-SCAN ARM-RUN FILE (link the clip to it after transfer):\n    {os.path.basename(out)}\n"
               f"in {os.path.dirname(os.path.abspath(out))}\nGE take: {cr['clip_s']:.0f} s, started within "
               f"{CLIP_MARGIN_S:g} s of typing the phase's 'go' (lead still from {cr['lead_start_s']:.1f} s, tail "
               f"still ends {cr['tail_end_s']:.1f} s after 'go').")
    params = {"kind": "lesion_scan", "stage": "lesion_scan", "mode": C.MODE_ARM_ONLY, "arm_only": True,
              "site": args.site, "label": args.label, "angle_deg": float(args.probe_angle),
              "still_settle_s": STILL_SETTLE_S, "events": [], "settle_s": {"test": STILL_SETTLE_S},
              "motion_id": mid, "run_tag": tag, "save_dir": C.SAVE_DIR, "clip_request": cr,
              "settings_file": os.environ.get("VPETS_SETTINGS"), **{f"scan_{k}": v for k, v in meta.items()}}
    path = session.run("lesion_scan", [phase], devices, args.calibration, out, params={"lesion_scan": params})
    MR._banner(f"LESION-SCAN ARM-RUN FILE written:\n    {os.path.basename(path)}")
    print(path, flush=True)
    return [path]


if __name__ == "__main__":
    main(sys.argv[1:])
