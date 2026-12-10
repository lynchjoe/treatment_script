"""GE side of the experiment: capture a B-mode clip, read it back, and tie it to the arm run it was
recorded during.

API for run_motion.py (Mac)::

    measure_clock_offset(out_dir) -> path            # start and end of a session
    h = start_remote_clip(name, angle_deg, seconds)  # just before the arm moves; returns at once
    res = wait_remote_clip(h)                        # after the move: the capture's result line, parsed
    folder = fetch_clip(res, local_dir)              # rsync the clip folder over, never overwriting

Afterwards (tools/): ``run_clip_mp4(run_path)`` finds a run's clip from its ``clip`` attr, ``link_clip``
ties the two together on one clock, and ``read_run`` is the only reader of arm-run files.

On the Linux machine the same capture is one command (what start_remote_clip runs over ssh)::

    python VPETS_motion/funcs/imaging.py NAME ANGLE_DEG SECONDS

A clip ``<angle>_<name>`` is up to four files in ``save_data/<ddMonyy>/ge_<name>/`` of the checkout
it ran from: ``.mp4`` (H.264, what pigMotion imports; it parses the probe angle from the leading
number), ``.ge.json`` (sidecar: geometry, per-frame times, scanner metadata), ``.npz`` (the frames
as received, lossless) and ``.appapi`` (the scanner's own recording, when it offers one). The capture
runs on the Linux machine: PyAppAPI's authenticated (TLS) connect does not exist on macOS (PyAppAPI
FINDINGS 2). It ends with one line ``CLIP_RESULT {json}`` (RESULT_TAG): folder, files, frame count,
first and last frame host times (Linux clock), dropped frames (scanner index gaps) and late frames
(receipt gap over LATE_FACTOR x the scanner's frame interval). Nothing interactive runs over ssh: the
password and PIN must come from $GE_PASSWORD / $GE_PIN in the remote environment, else the connect
fails (the very first connection from a machine needs the PIN typed once at its own terminal).

Clocks. The Linux clock is not synced to the Mac (65.0 to 65.2 s ahead on 2026-12-06).
``measure_clock_offset`` reads it over ssh (arm.image_breath / lesion_sweep do so around every clip
and name the files in the run's ``clock_offset_files``); ``link_clip`` moves a
clip's frame times onto the Mac clock by the offset interpolated at the clip, then places the clip
against the arm run and writes ``<stem>.link.json``. The sidecar is never modified.

Placement (``place_clip``). "clip_in_run": every frame lies between the run's created_utc and
closed_utc. Otherwise the clip must hold all of the run's motion: "motion_in_clip" (every breath,
first departure to last return) or, for a lesion-scan run, "sweep_in_clip" (the sweep plus up to
SCAN_STILL_IN_CLIP_S of the still at each end). The arm log is on the host's perf_counter with no
wall-clock stamp; its last sample is taken just before the run closes, so closed_utc anchors it.
The true time is earlier by the close latency, at most ``slack_s`` (run wall time minus log span),
and a containment test widens the motion's start by it.

Geometry (``geometry_from_box``). The cartesian stream rasterises the movie's bounding box (origin,
dir1 = lateral, dir2 = depth, metres) onto W x H pixels. With (x, y) continuous pixels (edges at
integers, x right, y down; pigMotion's click coordinates) the probe-frame point is
``origin + (x / W) dir1 + (y / H) dir2``; lateral 0 is the centre of the probe face. The operator's
left/right flip is never applied to cartesian pixels (FINDINGS 14), so clips are always in probe
coordinates.

Arm-run files are read only through ``read_run``, so a change of run-file layout is one edit there.
"""

import datetime
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

# ---- scanner (capture, Linux) ----
GE_HOST              = "192.168.1.201:6542"               # scanner streaming port (labModules README example; as ge_capture.py used)
GE_USER              = os.environ.get("GE_USER", "ADM")   # authenticated-connect user; password / PIN from $GE_PASSWORD / $GE_PIN or typed
APPAPI_DIRS          = ("~/research/AppAPI/host/PyAppAPI", "~/pymodules/AppAPI/host/PyAppAPI")   # first that exists, unless $APPAPI_DIR
CONNECT_TIMEOUT_S    = 120.0                              # s, a first connection waits on the operator typing the PIN
SETTLE_S             = 8.0                                # s, wait for frames to advance after connect
FIRST_FRAME_S        = 5.0                                # s, first frame after the stream opens
MAX_PIXELS           = 768                                # px, longest image side; square pixels
POLL_IDLE_S          = 0.002                              # s, sleep between polls without a new frame
NATIVE_MARGIN_S      = 5.0                                # s, scanner recording buffer beyond the take
BLANK_FRAC_WARN      = 0.5                                # fraction of constant frames that marks a blank take (FINDINGS 1)
BOX_ATOL_M           = 1e-6                               # m, bounding-box change during a take that refuses it
FFMPEG               = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
MP4_CRF              = 12                                 # x264 quality, visually lossless
KEYFRAME_S           = 1.0                                # s between keyframes (pigMotion seeks decode little)
LATE_FACTOR          = 2.0                                # a receipt gap over this x the scanner frame interval is a late frame
RESULT_TAG           = "CLIP_RESULT "                     # prefix of the capture's last stdout line (JSON follows)

# ---- the capture machine, reached over ssh (arm._imager overwrites these from IMAGER in run_motion.py) ----
CAPTURE_HOST         = "liverarray@192.168.1.91"          # ssh target, key auth
REMOTE_REPO          = "/media/liverarray/storage2/Joseph/VPETS_motion/treatment_script"   # its checkout of treatment_script
REMOTE_PYTHON        = "python3"                          # SET ME: the interpreter there with numpy (and PyAppAPI's needs); not known yet
REMOTE_START_S       = 15.0                               # s, allowance for ssh, connect and settle before the first frame

# ---- linking (Mac) ----
CLOCK_SAMPLES        = 5                                 # remote clock readings per offset measurement
SIDECAR_SUFFIX       = ".ge.json"
LINK_SUFFIX          = ".link.json"
ANGLE_TOL_DEG        = 0.05                               # deg, clip angle vs the run's recorded angle
SCAN_EDGE_M          = 0.2e-3                             # m, sweep ends: arm log within this of -/+ half range
SCAN_STILL_IN_CLIP_S = 2.0                                # s, of each still around the sweep the clip must hold

# ---- arm-log excursions ----
REST_TOL_M           = 0.1e-3                             # m, phantom point beyond this from home = in an excursion
DEBOUNCE_S           = 0.2                                # s, shorter rest gaps merged, shorter excursions dropped
SPAN_FRAC            = (0.6, 1.05)                        # threshold-crossing span / move_s accepted as one breath


# ---------------------------------------------------------------- clips
def angle_label(angle_deg: float) -> str:
    """The leading number of a clip name: ``000`` .. ``359``, one decimal if not whole (``012.5``).

    :param angle_deg: probe angle; a multiple of 0.1 in [0, 360)
    :type angle_deg: float, deg
    :returns: label that reads back as exactly angle_deg
    :rtype: str
    """
    n = int(round(float(angle_deg) * 10))
    if abs(n / 10 - angle_deg) > 1e-9 or not 0 <= n < 3600:
        raise ValueError(f"angle {angle_deg}: give it in [0, 360) to 0.1 deg (the file name carries one decimal)")
    return f"{n // 10:03d}" if n % 10 == 0 else f"{n // 10:03d}.{n % 10}"


def geometry_from_box(origin_m: np.ndarray, dir1_m: np.ndarray, dir2_m: np.ndarray, width_px: int,
                      height_px: int) -> dict:
    """Sidecar geometry of a cartesian stream from its bounding box (module docstring, "Geometry").

    :param origin_m: box origin in the probe frame (lateral, depth, elevation)
    :type origin_m: array-like (3,), m
    :param dir1_m: lateral edge of the box (image x)
    :type dir1_m: array-like (3,), m
    :param dir2_m: depth edge of the box (image y)
    :type dir2_m: array-like (3,), m
    :param width_px: image width W
    :type width_px: int
    :param height_px: image height H
    :type height_px: int
    :returns: origin_m, dir1_m, dir2_m, image_size_px [W, H], mm_per_px [column, row], mm_per_px_mean,
        pixel_anisotropy
    :rtype: dict
    """
    o, d1, d2 = (np.asarray(v, float)[:3] for v in (origin_m, dir1_m, dir2_m))
    col_mm, row_mm = np.linalg.norm(d1) * 1e3 / width_px, np.linalg.norm(d2) * 1e3 / height_px
    mean_mm = 0.5 * (col_mm + row_mm)
    return {"origin_m": o.tolist(), "dir1_m": d1.tolist(), "dir2_m": d2.tolist(),
            "image_size_px": [int(width_px), int(height_px)], "mm_per_px": [float(col_mm), float(row_mm)],
            "mm_per_px_mean": float(mean_mm), "pixel_anisotropy": float(abs(col_mm - row_mm) / mean_mm)}


def pixel_to_probe_mm(geometry: dict, xy_px: np.ndarray) -> np.ndarray:
    """Image coordinates (pigMotion click convention) to probe lateral and depth.

    :param geometry: sidecar ``geometry``
    :type geometry: dict
    :param xy_px: points (x, y), continuous pixels, edges at integers
    :type xy_px: array-like (n, 2) or (2,)
    :returns: (lateral, depth) per point, same shape as xy_px; lateral is image-right positive
    :rtype: np.ndarray, mm
    """
    xy = np.asarray(xy_px, float)
    W, H = geometry["image_size_px"]
    o, d1, d2 = (np.asarray(geometry[k], float)[:2] for k in ("origin_m", "dir1_m", "dir2_m"))
    q = xy.reshape(-1, 2)
    p_m = o[None] + (q[:, :1] / W) * d1[None] + (q[:, 1:] / H) * d2[None]       # (n, 2) m
    return (p_m * 1e3).reshape(xy.shape)


def read_clip(mp4_path: str, link_dir: str | None = None) -> dict:
    """A clip's sidecar, with its link file (if any) under ``"link"`` and the mp4 path under ``"mp4"``.

    :param mp4_path: ``<stem>.mp4``
    :type mp4_path: str
    :param link_dir: folder holding ``<stem>.link.json``; None means next to the mp4
    :type link_dir: str or None
    :rtype: dict
    """
    stem = os.path.splitext(mp4_path)[0]
    with open(stem + SIDECAR_SUFFIX) as fh:
        side = json.load(fh)
    link = os.path.join(link_dir or os.path.dirname(mp4_path), os.path.basename(stem) + LINK_SUFFIX)
    side["link"] = None
    if os.path.exists(link):
        with open(link) as fh:
            side["link"] = json.load(fh)
    side["mp4"] = os.path.abspath(mp4_path)
    return side


def clip_run_path(clip: dict) -> str:
    """The arm-run file a linked clip belongs to: the path its link file recorded, else the run's name
    next to the clip or in its parent folder (the day folder).

    :param clip: read_clip output
    :type clip: dict
    :rtype: str
    """
    if clip["link"] is None:
        raise ValueError(f"{clip['mp4']}: not linked to an arm run (tools/link_clips.py)")
    d = os.path.dirname(clip["mp4"])
    name = clip["link"]["arm_run"]
    for p in (clip["link"]["arm_link"].get("path"), os.path.join(d, name), os.path.join(os.path.dirname(d), name)):
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{clip['mp4']}: its arm run {name} is not found")


def frame_times(clip: dict) -> np.ndarray:
    """Frame times on the capture machine's clock: the scanner's frame times shifted by the median
    receipt offset (receipt times carry network jitter; the scanner's do not), or receipt times when
    the scanner gives none.

    :param clip: read_clip output
    :type clip: dict
    :returns: (n_frame,) POSIX s, capture clock
    :rtype: np.ndarray
    """
    host = np.asarray(clip["timestamps"]["host_time_s"], float)
    sc = clip["timestamps"].get("scanner_time_s")
    if sc is None or len(sc) != len(host) or not np.all(np.isfinite(sc)):
        return host
    sc = np.asarray(sc, float)
    return sc + float(np.median(host - sc))


# ---------------------------------------------------------------- arm runs
def _utc_s(iso: str | bytes | None) -> float | None:
    return None if not iso else datetime.datetime.fromisoformat(str(iso)).timestamp()


def read_run(path: str) -> dict:
    """Everything the imaging side reads from an arm-run file (the one place the layout is known).

    Reads both layouts: VPETS_motion (README.md "Run-file layout": params ``{"arm": {...}}``, an imaging
    run's phase ``breath``, a sweep run's phases ``approach`` / ``sweep`` / ``return``, root attr
    ``clip``) and VPETS_motion_comp's (2026-12-06). The motion phase is the first phase whose
    ``trajectory_meta`` kind is "resp" or "lesion_scan". The arm log is cut at that phase's settle end
    when one is recorded (imaging runs), so moves before it do not read as excursions; a sweep phase
    has none and needs none, since sweep_window finds the sweep in the log by its edges.
    ``log_span_s`` is the uncut log's first and last host time, for the closed_utc anchor. h5py is
    imported here so the capture machine does not need it.

    :param path: run file (.h5)
    :type path: str
    :returns: path, params (dict), created_utc_s, closed_utc_s (POSIX s or None; closed falls back to
        the file's mtime), aborted (bool or None), angle_deg (the params' one ``angle_deg``, or None),
        phase, kind, meta (the phase's trajectory_meta), host_t_s (n,) perf_counter s, p_m (n, 3) m
        phantom point in the array frame (home = 0), log_span_s (first, last), clip (the root ``clip``
        attr: the capture's result plus local_folder; None in older files), anchor_exact_s (UTC minus
        perf_counter from ``closed_perf_counter`` or the arm log's ``written_perf_counter`` pair; None
        in older files), clock_offset_files (the run's own, as paths next to it; [] in older files)
    :rtype: dict
    """
    import h5py
    with h5py.File(path, "r") as fh:
        a = fh.attrs
        params = json.loads(a.get("params", "{}"))
        angles = [v["angle_deg"] for v in params.values() if isinstance(v, dict) and "angle_deg" in v]
        phase, meta, settle = None, {}, {}
        for name, grp in fh.get("phases", {}).items():
            m = json.loads(grp.attrs.get("trajectory_meta", "{}"))
            if m.get("kind") in ("resp", "lesion_scan"):
                phase, meta, settle = name, m, json.loads(grp.attrs.get("settle", "{}"))
                break
        t = np.asarray(fh["arm_log/host_t"][()], float) if "arm_log" in fh else np.zeros(0)       # (n,) s
        p = np.asarray(fh["arm_log/p_m"][()], float) if "arm_log" in fh else np.zeros((0, 3))     # (n, 3) m
        created, closed = _utc_s(a.get("created_utc")), _utc_s(a.get("closed_utc"))
        aborted = bool(a["aborted"]) if "aborted" in a else None
        clip = json.loads(a["clip"]) if "clip" in a else None
        clocks = json.loads(a["clock_offset_files"]) if "clock_offset_files" in a else []
        exact = None                                                                # utc - perf_counter, s
        if "closed_perf_counter" in a and closed is not None:
            exact = closed - float(a["closed_perf_counter"])
        elif "arm_log" in fh and "written_perf_counter" in fh["arm_log"].attrs:
            g = fh["arm_log"].attrs
            exact = _utc_s(g["written_utc"]) - float(g["written_perf_counter"])
    span = (float(t[0]), float(t[-1])) if len(t) else None
    keep = t >= float(settle["t1"]) if "t1" in settle else np.ones(len(t), bool)
    return {"path": os.path.abspath(path), "params": params, "created_utc_s": created,
            "closed_utc_s": closed if closed else os.path.getmtime(path), "has_closed_utc": closed is not None,
            "aborted": aborted, "angle_deg": float(angles[0]) if len(angles) == 1 else None,
            "phase": phase, "kind": meta.get("kind"), "meta": meta,
            "host_t_s": t[keep], "p_m": p[keep], "log_span_s": span, "clip": clip,
            "anchor_exact_s": exact,
            "clock_offset_files": [os.path.join(os.path.dirname(os.path.abspath(path)), c) for c in clocks]}


def run_clip_mp4(run_path: str) -> str:
    """The mp4 of the clip an arm-run file recorded (its root ``clip`` attr): in ``local_folder``, else
    in a folder of that name next to the run file (the day folder moved).

    :param run_path: run file written by arm.image_breath or arm.lesion_sweep
    :type run_path: str
    :rtype: str
    """
    clip = read_run(run_path)["clip"]
    if clip is None:
        raise ValueError(f"{run_path}: no clip attr (not an imaging or sweep run, or it ended before the clip)")
    mp4 = next(f for f in clip["files"] if f.endswith(".mp4"))
    for d in (clip["local_folder"], os.path.join(os.path.dirname(run_path), os.path.basename(clip["local_folder"]))):
        if os.path.isfile(os.path.join(d, mp4)):
            return os.path.join(d, mp4)
    raise FileNotFoundError(f"{run_path}: its clip {mp4} is not in {clip['local_folder']} or next to the run file")


def _runs(on: np.ndarray, min_len: int) -> list:
    """[i0, i1) spans of True in ``on``, after filling inner False gaps and dropping True runs shorter
    than min_len samples."""
    def spans(x: np.ndarray) -> list:
        d = np.diff(np.concatenate([[0], x.astype(int), [0]]))
        return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
    on = on.copy()
    for i0, i1 in spans(~on):
        if 0 < i0 and i1 < len(on) and i1 - i0 < min_len:
            on[i0:i1] = True
    return [(i0, i1) for i0, i1 in spans(on) if i1 - i0 >= min_len]


def arm_excursions(host_t_s: np.ndarray, p_m: np.ndarray, move_s: float) -> dict:
    """Split an arm log into breaths (excursions from home).

    "Away" is more than REST_TOL_M from home (the mean of the samples within it of 0). The threshold
    crossings lag the departure and lead the return almost symmetrically (the path leaves home at zero
    velocity, about 0.18 s each at 0.1 mm), so each excursion is the window of length ``move_s``
    centred on the midpoint of its two crossings. A crossing span outside SPAN_FRAC x move_s (two
    breaths merged, a stop, a partial breath) is refused.

    :param host_t_s: arm-log host time, increasing
    :type host_t_s: np.ndarray (n,), s
    :param p_m: phantom point in the array frame
    :type p_m: np.ndarray (n, 3), m
    :param move_s: one excursion of the commanded path (trajectory_meta ``move_s``)
    :type move_s: float, s
    :returns: home_m (3,) m, window_s (n_exc, 2) host s of departure and return
    :rtype: dict
    """
    t, p = np.asarray(host_t_s, float), np.asarray(p_m, float)
    near = np.linalg.norm(p, axis=1) < REST_TOL_M
    if not near.any():
        raise ValueError(f"no arm-log sample within {REST_TOL_M * 1e3:g} mm of home")
    home = p[near].mean(axis=0)                                                    # (3,) m
    away = np.linalg.norm(p - home, axis=1) > REST_TOL_M
    spans = _runs(away, max(1, int(round(DEBOUNCE_S / float(np.median(np.diff(t)))))))
    if not spans:
        raise ValueError("no excursion in the arm log")
    win = []
    for i0, i1 in spans:
        up, dn = float(t[i0]), float(t[i1 - 1])
        if not SPAN_FRAC[0] * move_s <= dn - up <= SPAN_FRAC[1] * move_s:
            raise ValueError(f"excursion at {up - t[0]:.2f} s lasts {dn - up:.2f} s; the path's is {move_s:.2f} s")
        t0 = 0.5 * (up + dn) - 0.5 * move_s
        if t0 < t[0] or t0 + move_s > t[-1]:
            raise ValueError(f"excursion at {up - t[0]:.2f} s runs past the end of the arm log")
        win.append([t0, t0 + move_s])
    return {"home_m": home, "window_s": np.array(win)}


def sweep_window(host_t_s: np.ndarray, p_m: np.ndarray, meta: dict) -> tuple:
    """The measured sweep of a lesion scan on the arm log's clock, rest to rest: from the last sample
    within SCAN_EDGE_M of -half range before the first within it of +half range, each end interpolated
    at the crossing and widened by edge / speed.

    :param host_t_s: arm-log host time
    :type host_t_s: np.ndarray (n,), s
    :param p_m: phantom point in the array frame
    :type p_m: np.ndarray (n, 3), m
    :param meta: the scan phase's trajectory_meta (axis_unit, half_range_m, speed_m_s)
    :type meta: dict
    :returns: (start, end), arm-log clock s
    :rtype: tuple
    """
    t = np.asarray(host_t_s, float)
    d = np.asarray(p_m, float) @ np.asarray(meta["axis_unit"], float)              # (n,) m along the sweep
    H, v = float(meta["half_range_m"]), float(meta["speed_m_s"])
    e = min(SCAN_EDGE_M, 0.25 * H)
    hi = np.flatnonzero(d >= H - e)
    if not len(hi):
        raise ValueError(f"the arm log never reaches +{(H - e) * 1e3:.2f} mm along the scan axis")
    i1 = int(hi[0])
    lo = np.flatnonzero(d[:i1] <= -H + e)
    if not len(lo):
        raise ValueError(f"the arm log is not at -{(H - e) * 1e3:.2f} mm before the sweep")
    i0 = int(lo[-1])
    cross = lambda i, lv: float(np.interp(lv, [d[i], d[i + 1]], [t[i], t[i + 1]])) if d[i + 1] != d[i] else float(t[i])
    return cross(i0, -H + e) - e / v, cross(i1 - 1, H - e) + e / v


def log_anchor(run: dict) -> tuple:
    """The arm log's clock on the wall clock: utc = host_t + anchor. Exact when the file records
    perf_counter and UTC read together (``closed_perf_counter`` with ``closed_utc``, read back to back
    at close: slack 0, their gap is microseconds). Files without it (2026-12-06) are anchored by
    their last arm-log sample at closed_utc, true time earlier by up to slack (module docstring,
    "Placement"); that estimate is unsafe after an abort, whose arm log ends before the close.

    :param run: read_run output
    :type run: dict
    :returns: (anchor_s, slack_s): POSIX s to add to a host time, and the bound on its error (>= 0)
    :rtype: tuple
    """
    if run["anchor_exact_s"] is not None:
        return run["anchor_exact_s"], 0.0
    if not run["has_closed_utc"] or run["created_utc_s"] is None or run["log_span_s"] is None:
        raise ValueError(f"{run['path']}: no created_utc / closed_utc / arm log to anchor the log on")
    first, last = run["log_span_s"]
    slack = max(0.0, run["closed_utc_s"] - run["created_utc_s"] - (last - first))
    return run["closed_utc_s"] - last, slack


def motion_span(run: dict) -> tuple:
    """The run's motion on the arm log's clock: the sweep of a lesion scan, or first departure to
    last return of a breathing run (the breath count must equal the path's ``cycles``).

    :param run: read_run output
    :type run: dict
    :returns: (start, end), arm-log clock s
    :rtype: tuple
    """
    if run["kind"] == "lesion_scan":
        return sweep_window(run["host_t_s"], run["p_m"], run["meta"])
    if not run["meta"].get("move_s"):
        raise ValueError(f"{run['path']}: no breathing phase with move_s")
    w = arm_excursions(run["host_t_s"], run["p_m"], float(run["meta"]["move_s"]))["window_s"]
    cycles = run["meta"].get("cycles")
    if cycles is not None and len(w) != int(cycles):
        raise ValueError(f"{run['path']}: {len(w)} excursions in the arm log, the path has {cycles}")
    return float(w[0, 0]), float(w[-1, 1])


def place_clip(run: dict, t_mac_s: np.ndarray, angle_deg: float) -> dict:
    """Where a clip sits against its arm run (module docstring, "Placement"); refuses a clip that is
    not provably from this run.

    :param run: read_run output
    :type run: dict
    :param t_mac_s: frame times on the arm run's (Mac) clock
    :type t_mac_s: np.ndarray (n_frame,), POSIX s
    :param angle_deg: the clip's probe angle
    :type angle_deg: float, deg
    :returns: {"case", ...}: clip_s_from_run_start, or motion_s_from_clip_start / sweep_s_from_clip_start
    :rtype: dict
    """
    if run["kind"] is None:
        raise ValueError(f"{run['path']}: no resp or lesion_scan phase (still running?)")
    if run["aborted"] is not False or run["created_utc_s"] is None:
        raise ValueError(f"{run['path']}: aborted = {run['aborted']}, created_utc {run['created_utc_s']}")
    if run["angle_deg"] is None or abs(run["angle_deg"] - angle_deg) > ANGLE_TOL_DEG:
        raise ValueError(f"{run['path']}: run angle {run['angle_deg']}, clip angle {angle_deg:g} deg")
    t0, t1 = run["created_utc_s"], run["closed_utc_s"]
    c0, c1 = float(np.min(t_mac_s)), float(np.max(t_mac_s))
    scan = run["kind"] == "lesion_scan"
    m0 = m1 = None
    try:
        anchor, slack = log_anchor(run)
        m0, m1 = (m + anchor for m in motion_span(run))
    except ValueError as exc:
        why = str(exc)
    if t0 <= c0 and c1 <= t1:
        out = {"case": "clip_in_run", "clip_s_from_run_start": [c0 - t0, c1 - t0]}
        if scan and m0 is not None:
            out["sweep_s_from_clip_start"] = [m0 - c0, m1 - c0]
        return out
    where = f"clip at {c0 - t0:+.1f} .. {c1 - t0:+.1f} s from the run's start, run lasted {t1 - t0:.1f} s"
    if m0 is None:
        raise ValueError(f"{run['path']}: {where}, and its motion cannot be placed: {why}")
    lead = min(float(run["meta"].get("lead_s") or 0.0), SCAN_STILL_IN_CLIP_S) if scan else 0.0
    tail = min(float(run["meta"].get("tail_s") or 0.0), SCAN_STILL_IN_CLIP_S) if scan else 0.0
    if c0 <= m0 - lead - slack and m1 + tail <= c1:
        key = "sweep_s_from_clip_start" if scan else "motion_s_from_clip_start"
        return {"case": "sweep_in_clip" if scan else "motion_in_clip", key: [m0 - c0, m1 - c0],
                "lead_s": lead, "tail_s": tail, "slack_s": slack}
    raise ValueError(f"{run['path']}: {where}, its motion {m0 - t0:+.1f} .. {m1 - t0:+.1f} s (slack {slack:.2f} s): "
                     "the clip neither lies inside the run nor holds all of its motion")


# ---------------------------------------------------------------- clock offset and link
def measure_clock_offset(out_dir: str, host: str = CAPTURE_HOST, n: int = CLOCK_SAMPLES) -> str:
    """Measure the capture machine's clock against this one (remote minus local) over one persistent
    ssh session and write ``clock_offset_<YYYYmmdd_HHMMSS>.json``. Each sample takes the remote reading
    against the midpoint of two local ones; the median is kept. One persistent session, because a
    fresh ssh per sample reads the remote clock late in a round trip dominated by connection setup.

    :param out_dir: folder of the new file
    :type out_dir: str
    :param host: ssh target, ``user@host``
    :type host: str
    :param n: samples
    :type n: int
    :returns: path written
    :rtype: str
    """
    proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", host, "while read l; do date +%s.%N; done"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    try:
        def remote() -> float:
            proc.stdin.write("\n")
            proc.stdin.flush()
            return float(proc.stdout.readline())
        remote()                                                                   # the remote shell may not be listening yet
        offs, trips, mids = [], [], []
        for _ in range(n):
            a = time.time()
            r = remote()
            b = time.time()
            mids.append(0.5 * (a + b)), offs.append(r - mids[-1]), trips.append(b - a)
    finally:
        proc.terminate()
    meas = {"host": host, "offset_s": float(np.median(offs)), "offsets_s": offs, "round_trip_s": trips,
            "local_time_s": float(np.median(mids))}
    when = datetime.datetime.fromtimestamp(meas["local_time_s"]).astimezone()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"clock_offset_{when:%Y%m%d_%H%M%S}.json")
    with open(path, "x") as fh:
        json.dump({"schema": "VPETS_motion/clock_offset/1", "local_iso": when.isoformat(), **meas}, fh, indent=1)
    print(f"{host} is {meas['offset_s']:+.3f} s from this clock; round trips up to {max(trips) * 1e3:.0f} ms; wrote {path}")
    return path


def offset_at(t_remote_s: float, clock_paths: list) -> float:
    """Clock offset (remote minus local) at a remote-clock time: linear between the measurements,
    constant beyond the first and last.

    :param t_remote_s: time on the capture machine's clock
    :type t_remote_s: float, POSIX s
    :param clock_paths: clock_offset json files
    :type clock_paths: list of str
    :rtype: float, s
    """
    cs = [json.load(open(p)) for p in clock_paths]
    t = np.array([c["local_time_s"] + c["offset_s"] for c in cs])
    off = np.array([c["offset_s"] for c in cs])
    k = np.argsort(t)
    return float(np.interp(t_remote_s, t[k], off[k]))


def link_clip(mp4_path: str, run_path: str, out_dir: str | None = None) -> dict:
    """Link a transferred clip to its arm run: correct its frame times by the clock offset, place it
    (place_clip), and write ``<stem>.link.json`` into out_dir. Never replaces a link file. The offset
    comes from the run's own ``clock_offset_files`` (measured before the clip and after its fetch),
    else from every ``clock_offset_*.json`` in the run file's folder (2026-12-06).

    :param mp4_path: the clip's ``<stem>.mp4``
    :type mp4_path: str
    :param run_path: the arm-run file
    :type run_path: str
    :param out_dir: where the link file goes; None means next to the clip
    :type out_dir: str or None
    :returns: the link record, with its path under "file"
    :rtype: dict
    """
    clip = read_clip(mp4_path, out_dir)
    stem = os.path.splitext(os.path.basename(mp4_path))[0]
    out = os.path.join(out_dir or os.path.dirname(mp4_path), stem + LINK_SUFFIX)
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; a link file is never replaced")
    ht = np.asarray(clip["timestamps"]["host_time_s"], float)                     # (n_frame,) s, capture clock
    run = read_run(run_path)
    clock_paths = run["clock_offset_files"] or sorted(glob.glob(os.path.join(os.path.dirname(run["path"]),
                                                                          "clock_offset_*.json")))
    if not clock_paths:
        raise FileNotFoundError(f"{run_path}: no clock_offset_files and no clock_offset_*.json next to it")
    off = offset_at(float(np.median(ht)), clock_paths)
    placement = place_clip(run, ht - off, float(clip["angle_deg"]))
    rec = {"schema": "VPETS_motion/ge_link/1", "created": datetime.datetime.now().astimezone().isoformat(),
           "video": os.path.basename(mp4_path), "arm_run": os.path.basename(run_path),
           "arm_link": {"path": os.path.abspath(run_path), "placement": placement},
           "clock": {"offset_s": off, "files": [os.path.basename(p) for p in clock_paths],
                     "measured_offsets_s": [json.load(open(p))["offset_s"] for p in clock_paths]}}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "x") as fh:
        json.dump(rec, fh, indent=1)
    return {**rec, "file": out}


# ---------------------------------------------------------------- capture (Linux)
def _prepare_display() -> None:
    """On Linux the host library scan-converts in OpenGL and needs an X display: a shell without one
    (ssh) borrows the desktop's :0 with GNOME's Xwayland cookie; Qt's xcb platform, because under
    wayland labModules' GEScanner got GLX BadAccess."""
    if not sys.platform.startswith("linux"):
        return
    if not os.environ.get("DISPLAY") and glob.glob("/tmp/.X11-unix/X0"):
        os.environ["DISPLAY"] = ":0"
        cookies = sorted(glob.glob(f"/run/user/{os.getuid()}/.mutter-Xwaylandauth.*"))
        if cookies and not os.environ.get("XAUTHORITY"):
            os.environ["XAUTHORITY"] = cookies[0]
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")


def _env(name: str):
    """A callable the AuthProvider calls only if the host asks: $<name>, never printed. Nothing is
    typed (the capture runs over ssh), so an unset variable fails the connect."""
    def f():
        if os.environ.get(name) is None:
            raise RuntimeError(f"the scanner asked for {name} and it is not set in this environment")
        return os.environ[name]
    return f


def capture_clip(name: str, angle_deg: float, seconds: float) -> dict:
    """Record one clip from the GE (authenticated, cartesian level) into
    ``<this checkout>/VPETS_motion/save_data/<ddMonyy>/ge_<name>/<angle>_<name>.*``, then print the
    RESULT_TAG line. Runs on the Linux machine, non-interactive.

    Lessons from labModules' GEScanner kept here: square even-sized pixels sized from the field of
    view; poll the frame index before fetching pixels (fetching every check lost up to 5 % of frames
    at 46 fps) and release each frame object. The bounding box is read again after the take, and a
    change (depth or width touched) refuses it. Files are written npz, sidecar, mp4 (mp4 last, so an
    mp4 never exists without its sidecar), each exclusively created: an existing stem is refused.
    Linux cartesian streams of ACQUIRED data can come back as one constant value with no error
    (PyAppAPI FINDINGS 1); a mostly constant take is warned about, not refused.

    :param name: clip set and tag after the angle (letters, digits, + and -)
    :type name: str
    :param angle_deg: probe angle read off the holder; it leads the file name
    :type angle_deg: float, deg
    :param seconds: recording length
    :type seconds: float, s
    :returns: the result printed: folder, files, n_frame, first_host_time_s, last_host_time_s (POSIX s,
        this machine's clock), dropped_frames, late_frames, constant_fraction
    :rtype: dict
    """
    import ctypes
    host = GE_HOST
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "save_data",
                           datetime.date.today().strftime("%d%b%y"), f"ge_{name}")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{angle_label(angle_deg)}_{name}")
    if any(os.path.exists(stem + s) for s in (".mp4", SIDECAR_SUFFIX, ".npz", ".appapi")):
        raise FileExistsError(f"{stem}.*: a file of this take exists; pick another tag")
    _prepare_display()
    appapi = os.environ.get("APPAPI_DIR") or next(
        (os.path.expanduser(d) for d in APPAPI_DIRS if os.path.isdir(os.path.expanduser(d))), APPAPI_DIRS[0])
    sys.path.insert(0, appapi)
    from appapi import _generated as api, runtime as rt, session as sess
    rt.load()
    addr, _, port = host.partition(":")
    with socket.create_connection((addr, int(port or 6542)), timeout=4.0):        # the connect below cannot be cancelled
        pass
    s = sess.Session()
    try:
        provider = sess.AuthProvider(GE_USER, _env("GE_PASSWORD"), lambda: int(_env("GE_PIN")()))
        s.connect(host, auth=provider, settle=SETTLE_S, timeout=CONNECT_TIMEOUT_S)
        kind, movie = s.displayable_movie(0, api.PROCESSING_CARTESIAN)
        if movie is None:
            raise RuntimeError("no cartesian 2D movie (is the scanner in B-mode and unfrozen?)")

        def box() -> list:
            b = api.Cart2dGeomData()
            rt.check(movie.GetBoundingBox(ctypes.byref(b)), "GetBoundingBox")
            return [np.array(list(getattr(b, k)), float) for k in ("origin", "dir1", "dir2")]
        b0 = box()
        px_mm = max(np.linalg.norm(b0[1]), np.linalg.norm(b0[2])) * 1e3 / MAX_PIXELS
        W, H = (2 * max(1, int(round(np.linalg.norm(v) * 1e3 / px_mm / 2))) for v in b0[1:])
        stream, _g, _k = s.open_stream(0, api.PROCESSING_CARTESIAN, (W, H))
        native = False
        try:
            s.start_recording(seconds + NATIVE_MARGIN_S)
            native = True
        except (NotImplementedError, rt.AppApiError) as exc:
            print(f"native recording unavailable: {exc}")
        rows, last = [], None
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end or not rows:
            if not rows and time.perf_counter() > t_end + FIRST_FRAME_S:
                raise RuntimeError("no frame received: scanner frozen or stream lost")
            index, out = ctypes.c_int32(), ctypes.c_void_p()
            hr = stream.GetCurrentFrame(ctypes.byref(index), ctypes.byref(out))
            if rt.failed(hr) or not out.value:
                time.sleep(POLL_IDLE_S)
                continue
            try:
                if index.value == last:
                    time.sleep(POLL_IDLE_S)
                    continue
                last = index.value
                image = api.Image2d()
                rt.check(api.IImage2dFrame(out.value).GetData(ctypes.byref(image)), "GetData")
                a = sess.image2d_to_numpy(image)
                rows.append((a[..., 0] if a.ndim == 3 else a, time.time(), time.perf_counter(), float(image.time),
                             int(index.value)))
            finally:
                rt.release(out.value)
        raw = s.stop_recording() if native else b""
        if not all(np.allclose(x, y, rtol=0, atol=BOX_ATOL_M) for x, y in zip(b0, box())):
            raise RuntimeError("the field of view changed during the take: every clip of a set shares depth and width")
        scanner = {"host": host, "auth": True, "processing": "cartesian", "movie_kind": int(kind),
                   "probe": s.movie_metadata(movie), "stream": s.stream_metadata(stream)}
    finally:
        s.close()
    frames = np.stack([r[0] for r in rows]).astype(np.uint8)                       # (n_frame, H, W)
    if frames.shape[1:] != (H, W):
        raise RuntimeError(f"frames are {frames.shape[2]}x{frames.shape[1]} px, the stream was opened at {W}x{H}")
    names = ("host_time_s", "host_perf_s", "scanner_time_s", "scanner_index")
    ts = {k: np.array([r[i + 1] for r in rows]) for i, k in enumerate(names)}    # each (n_frame,)
    dt = np.diff(ts["scanner_time_s"])
    fps = float(1.0 / np.median(dt[dt > 0])) if np.any(dt > 0) else 1.0 / np.median(np.diff(ts["host_perf_s"]))
    flat = frames.reshape(len(frames), -1)
    blank = float(np.mean(flat.max(1).astype(int) - flat.min(1) <= 2))
    if blank > BLANK_FRAC_WARN:
        print(f"WARNING {stem}: {blank:.0%} of frames are one value (blank cartesian stream, FINDINGS 1)")
    late = int(np.sum(np.diff(ts["host_perf_s"]) > LATE_FACTOR / fps))
    side = {"schema": "VPETS_motion/ge_clip/1", "created": datetime.datetime.now().astimezone().isoformat(),
            "stem": os.path.basename(stem), "tag": name, "angle_deg": float(angle_label(angle_deg)),
            "duration_s_requested": float(seconds), "n_frame": len(frames), "fps_written": fps,
            "dropped_frames": int(np.clip(np.diff(ts["scanner_index"]) - 1, 0, None).sum()), "late_frames": late,
            "constant_fraction": blank, "geometry": geometry_from_box(*b0, W, H), "scanner": scanner,
            "timestamps": {k: v.tolist() for k, v in ts.items()}}
    with open(stem + ".npz", "xb") as fh:
        np.savez_compressed(fh, frames=frames, **ts)
    if raw:
        with open(stem + ".appapi", "xb") as fh:
            fh.write(raw)
    with open(stem + SIDECAR_SUFFIX, "x") as fh:
        json.dump(side, fh, indent=1, default=str)
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
           "-framerate", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-crf", str(MP4_CRF), "-bf", "0",
           "-g", str(max(1, int(round(fps * KEYFRAME_S)))), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-n", stem + ".mp4"]
    r = subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}); frames are safe in {stem}.npz: {r.stderr.decode()[-600:]}")
    res = {"folder": out_dir, "files": sorted(os.path.basename(stem) + s for s in (".mp4", SIDECAR_SUFFIX, ".npz", ".appapi")
                                              if os.path.exists(stem + s)),
           "n_frame": len(frames), "first_host_time_s": float(ts["host_time_s"][0]),
           "last_host_time_s": float(ts["host_time_s"][-1]), "dropped_frames": side["dropped_frames"],
           "late_frames": late, "constant_fraction": blank, "mm_per_px": side["geometry"]["mm_per_px_mean"]}
    print(RESULT_TAG + json.dumps(res), flush=True)
    return res


# ---------------------------------------------------------------- capture over ssh (Mac)
def start_remote_clip(name: str, angle_deg: float, seconds: float) -> subprocess.Popen:
    """Start capture_clip on the capture machine over ssh and return at once. The first frame comes
    up to REMOTE_START_S after this call (ssh, connect, settle): start it that much before the motion.

    :param name: clip set and tag (capture_clip)
    :type name: str
    :param angle_deg: probe angle
    :type angle_deg: float, deg
    :param seconds: recording length
    :type seconds: float, s
    :returns: the ssh process; pass it to wait_remote_clip
    :rtype: subprocess.Popen
    """
    angle_label(angle_deg)                                                         # refuse a bad angle before anything starts
    cmd = (f"cd {REMOTE_REPO} && {REMOTE_PYTHON} VPETS_motion/funcs/imaging.py "
           f"{name} {float(angle_deg):g} {float(seconds):g}")
    return subprocess.Popen(["ssh", "-o", "BatchMode=yes", CAPTURE_HOST, cmd], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait_remote_clip(handle: subprocess.Popen, timeout_s: float | None = None) -> dict:
    """Wait for a start_remote_clip capture to end and return its parsed RESULT_TAG line.

    :param handle: start_remote_clip output
    :type handle: subprocess.Popen
    :param timeout_s: how long to wait; None waits for ever
    :type timeout_s: float or None, s
    :returns: capture_clip's result (folder and times are the capture machine's)
    :rtype: dict
    :raises RuntimeError: the capture failed; the message carries its last output lines
    """
    out, _ = handle.communicate(timeout=timeout_s)
    lines = out.strip().splitlines()
    tagged = [ln for ln in lines if ln.startswith(RESULT_TAG)]
    if handle.returncode != 0 or not tagged:
        raise RuntimeError(f"remote capture failed (exit {handle.returncode}):\n" + "\n".join(lines[-15:]))
    for ln in lines:
        if not ln.startswith(RESULT_TAG):
            print(f"  [capture] {ln}")
    return json.loads(tagged[-1][len(RESULT_TAG):])


def fetch_clip(result: dict, local_dir: str) -> str:
    """Copy a captured clip folder to this machine with rsync, never replacing a file that exists here.

    :param result: wait_remote_clip output
    :type result: dict
    :param local_dir: folder that receives ``ge_<name>/`` (e.g. the day's save folder)
    :type local_dir: str
    :returns: the local clip folder
    :rtype: str
    """
    os.makedirs(local_dir, exist_ok=True)
    r = subprocess.run(["rsync", "-a", "--ignore-existing", "-e", "ssh -o BatchMode=yes",
                        f"{CAPTURE_HOST}:{result['folder'].rstrip('/')}", local_dir], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"rsync failed ({r.returncode}): {r.stderr[-600:]}")
    return os.path.join(local_dir, os.path.basename(result["folder"].rstrip("/")))


if __name__ == "__main__":
    capture_clip(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
