"""S2 -> I1: one site's target trajectory in the array frame A, from pigMotion and the registration.

Inputs: the pigMotion export of the site (``name.csv`` + ``name.json``, pigmotion/export.py), the GE
sidecars of its clips (found next to each video, ge_capture.sidecar_path), and the I2 registration
file, fitted to clouds or written from stated geometry before any cloud (registration.py module
docstring, "Stated geometry"). Output: the I1 file ``<site>_targets.json`` (DESIGN.md 9), never
overwritten; it records the registration's source, and a geometric one has no registration RMS.

Steps.
1. Displacement d_W(k), k = 0..L-1: the CSV's ``x_px, y_px, z_px`` (displacement from the
   fiducial's position at k = 0, pigMotion W axes; export.py CONVENTIONS) times the GE sidecar's
   mm per pixel. pigMotion fuses in pixels and assumes square pixels (fusion.py docstring, last
   line); the GE clips carry no scale bar, so pigMotion's own scale is usually unset and the mm
   columns absent (export.py ``csv_columns``). When they are present they are only cross-checked
   (SCALE_RTOL) against the sidecar, which is the scanner's own geometry.
2. Home in W: the fiducial at k = 0, located absolutely from the k = 0 clicks of the same session
   exactly as registration.py locates a cloud (registration.locate_w), with the I2 file's
   rotation-axis offset, so clouds and fiducial share one W origin. The session's x_sign / flip_y
   must equal the I2 file's: the trajectory and T_AW must be in the same W. For a geometric I2 those
   two values are the operator's statement of the bench, so a session labelled otherwise is
   refused all the same, naming the labelling the file assumed.
3. target_A(k) = T_AW (home_W + d_W(k)); home_A = T_AW home_W.

   ``--home-at-focus`` (home_source "array_focus"), for a site with no fiducial at the focus:
   home_A = (0, 0, 0), the array focus, and target_A(k) = R_AW d_W(k), R_AW = T_AW's rotation; the
   absolute k = 0 clicks are not used (home_W is then the focus mapped into W, T_AW^-1 0). The
   displacement trajectory is site-independent for a rigid phantom on the same arm path, so one
   pigMotion export can serve several such sites. Default home_source "clicks" (step 2).
4. Phase (D8): pigMotion's synced slice k runs from the first inhalation frame (start) to the last
   exhalation frame (end), so phase = k / (L - 1): 0 = leaving rest, 1 = back at rest. That needs
   end frames: without them L is the shortest run from start (session.py ``common_length``) and
   includes the dwell, so a session with ``use_end_frames`` off is refused. pigMotion's fit is
   closed (fusion.py: frame L-1 is frame 0), so target(1) = target(0) = home.

Several segmentations (``--csv`` repeated, each with its JSON next to it or ``--json`` repeated in
the same order): every pigMotion export of the same clips passes the checks above on its own
(clips, labelling against the I2 file, breath length); exports that disagree on (x_sign, flip_y)
or on which videos they used are refused. Each export's d_W(k) on its own grid k / (L - 1) is
resampled linearly onto the longest export's phase grid and the exports are averaged (plain mean;
the endpoints stay 0), the MIDPOINT of the segmentations (site_displacement_W_mean). Home in W is
the mean of the exports' k = 0 homes (or the focus with ``--home-at-focus``). The I1 file records
every source CSV / JSON with its sha256, each export's peak displacement, and the spread: the RMS,
over phase and exports, of each export's distance from the mean (spread_rms_m; for two exports
half their separation), and its maximum. One ``--csv`` gives exactly the single-export file.

Phase alignment across angles is pigMotion's: every video is aligned at its own start frame and
cropped to the longest marked breath. It is right only if every clip shows the same breath shape
and timing, i.e. the S2 arm path repeats exactly from clip to clip (DESIGN.md D10:
``breathing.imaging_trajectory_no_variation``). Checked per clip, before anything is computed:

* the registration passes ``registration.refusals`` (not mirrored, clouds not collinear; a
  geometric I2 has no clouds, so only its rotation is checked);
* no dropped frame (scanner index gap) between a video's start and end frames, since phase is
  k / (L - 1) over frame index; ``allow_dropped`` overrides, recorded in the output;
* every video has its GE sidecar (ge_capture.read_sidecar raises without one). pigMotion would
  import an mp4 without a sidecar; this is the check that refuses it (ge_capture links the mp4 last);
* the arm-run file named in the clip's sidecar, or in its after-transfer ``<stem>.link.json``
  (ge_capture.arm_fields; ``arm_breathing``, ge_capture.arm_run_breathing),
  when it was readable: not aborted, its recorded probe angle (motion_runs s2 ``--angle``) equal to
  the clip's sidecar angle (refused when it differs or is not recorded), per-breath variation off
  (refused otherwise), and the marked breath's
  duration (scanner clock, start to end frame) within EXCURSION_RTOL of the path's excursion
  ``move_s`` -- a marked span covering two breaths, or a dwell, fails this. Without a readable
  arm-run file the durations are printed and their spread across videos warned above
  EXCURSION_SPREAD_WARN_S, and the output says the variation was not checked.

Against the arm (hardware test H6, ``compare_with_arm``). In vitro the arm moves the phantom
rigidly along a known path, so the imaging chain can be checked against ground truth before any
cloud is fired:

1. d_A_arm(phase): the arm log's phantom point (``arm_log/p_m``, the phantom point in A from the
   measured TCP; 0 at home) of every S2 run the clips' sidecars link, split into excursions
   (arm_excursions: phase 0 = the arm's actual departure, 1 = its return), re-timed against their
   mean and averaged over the excursions of all runs (arm_displacement).
2. As used (needs an I2 file, from clouds or stated geometry): d_A_arm(phase) - R_AW d_W(phase),
   R_AW = T_AW's rotation (I for a geometric I2), with no
   phase shift and no scale: the displacement build_targets gives comp (target_A - home_A) on the arm's
   own phase. Comp reads it at each I3 reference's phase, which starts where the VPETS distance
   crosses the rest threshold, after the arm's departure (DESIGN.md D9); that lag is not included.
   This is the headline number, the targeting error comp would make on this path: it includes the
   pigMotion start frame, the GE's mm per pixel, T_AW's rotation, pigMotion's fusion and clicking,
   the hand-set probe angles, the arm's repeatability (reported as the spread over excursions) and
   gel that does not move rigidly with the arm. Warned above AS_USED_WARN_M, half the cloud size:
   past that, a cloud centred on the target misses the tissue it was meant for by more than its
   own radius, and comp cannot beat gated whatever the boards do.
3. Diagnostic fit d_A_arm(phase) ~ s R d_W(phase + delta), det R = +1, no translation (both are
   displacements from home), delta searched over +-DELTA_MAX; also with s held at 1. The free fit
   absorbs the start frame (delta), the scale (s) and the rotation (R), so its residual is SHAPE
   error only (fusion, clicking, probe angles, non-rigid gel) and says nothing about those three.
   They are judged separately, with or without I2: |s - 1| > SCALE_RTOL (the GE's mm per pixel);
   |delta| x move_s x the path's peak speed > START_OFFSET_WARN_M (the targeting error a start
   frame that far off causes at peak speed); and, with I2, the angle between R and T_AW's rotation
   (two independent estimates, arm vs clouds) > ROTATION_WARN_DEG.

The breathing path is planar, so a mirrored W (wrong +x label or flip_y) fits just as well with a
proper rotation (mirroring a plane curve equals a rotation): the free fit cannot detect it; the
I2 angle and the as-used error can.

Run::

    python targets.py --site site1 --csv path/site1.csv --registration save_data/<day>/registration_HHMMSS.json
    python targets.py --site site2 --csv path/site1.csv --registration <I2> --home-at-focus
    python targets.py arm-check --site site1 --csv path/site1.csv [--registration <I2>] [--out-dir <dir>]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import sys

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import ge_capture as G  # noqa: E402
import registration as REG  # noqa: E402
from common import geometry as GEO  # noqa: E402

SCALE_RTOL          = 0.02                                # pigMotion mm columns vs GE sidecar, relative
ANISOTROPY_MAX      = 0.01                                # pixels this far from square refused (fusion assumes square)
CLOSURE_WARN_M      = 0.5e-3                              # m, |target(1) - target(0)| flagged above
EXCURSION_RTOL      = 0.25                                # marked breath vs the arm path's excursion length, relative: start / end
                                                          #   are marked by eye and come out 5-16 % short of the arm's excursion
                                                          #   (operator's decision 2026-12-06); two breaths or a dwell still fail
EXCURSION_SPREAD_WARN_S = 0.2                             # s, marked-breath durations across videos flagged above
ANGLE_TOL_DEG       = 0.05                                # deg, clip sidecar angle vs the arm run's recorded angle
SCHEMA              = "VPETS_motion_comp/targets/1"

# ---- H6: against the arm (compare_with_arm) ----------------------------------------------------
REST_TOL_M          = 0.1e-3                              # m, phantom point beyond this from home = in an excursion
DEBOUNCE_S          = 0.2                                 # s, rest gaps / excursions shorter than this merged / dropped
SPAN_MIN_FRAC       = 0.6                                 # threshold-crossing span vs move_s, lowest accepted
SPAN_MAX_FRAC       = 1.05                                # ... highest accepted
ALIGN_MAX_S         = 0.05                                # s, re-timing of each excursion against the mean, +-
ALIGN_STEP_S        = 0.5e-3                              # s, its search step
N_PHASE             = 201                                 # phase samples of the arm's mean excursion
DELTA_MAX           = 0.1                                 # excursion phase, phase shift searched over +-
DELTA_STEP          = 0.001                               # excursion phase, search step
LINE_SPREAD_WARN_M  = 0.3e-3                              # m, arm path's RMS off its best line flagged below
CLOUD_SIZE_M        = 2e-3                                # m, cavitation cloud size
AS_USED_WARN_M      = 0.5 * CLOUD_SIZE_M                  # m, as-used targeting error (RMS) flagged above: half a cloud
START_OFFSET_WARN_M = 0.5e-3                              # m, |delta_s| x peak path speed flagged above
ROTATION_WARN_DEG   = 2.0                                 # deg, H6 rotation vs T_AW's flagged above (~0.45 mm at 13 mm)
ARM_CHECK_SCHEMA    = "VPETS_motion_comp/arm_check/1"


def read_pigmotion_csv(path: str) -> dict:
    """pigMotion's trajectory CSV (export.py ``write_csv``); empty cells -> NaN.

    :param path: ``name.csv``
    :type path: str
    :returns: frame (L,) int, t_s (L,), xyz_px (L, 3), xyz_mm (L, 3) or None, n_views (L,) int
    :rtype: dict
    """
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: no rows")
    col = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
    has_mm = "x_mm" in rows[0]
    return {"frame": col("frame").astype(int), "t_s": col("t_s"),
            "xyz_px": np.stack([col("x_px"), col("y_px"), col("z_px")], axis=1),            # (L, 3)
            "xyz_mm": np.stack([col("x_mm"), col("y_mm"), col("z_mm")], axis=1) if has_mm else None,
            "n_views": col("n_views").astype(int)}


def check_clips(pm: dict, allow_dropped: bool = False) -> tuple[list[dict], list[str]]:
    """Per-video checks of the marked breath against its sidecar (module docstring); raises on a refusal.

    :param pm: registration.read_pigmotion output of the site session
    :type pm: dict
    :param allow_dropped: accept dropped frames inside the marked breath
    :type allow_dropped: bool
    :returns: per video {video, sidecar, angle_deg, start, end, arm_run, arm_breathing, marked_s,
        dropped_in_breath}, and warnings
    :rtype: tuple[list[dict], list[str]]
    """
    clips, warn, refuse = [], [], []
    for v in pm["videos"]:
        side = G.read_sidecar(v["path"])
        name = os.path.basename(v["path"])
        if side.get("scanner", {}).get("stream_size_as_requested") is False:
            refuse.append(f"{name}: the host returned its default-size stream (PyAppAPI FINDINGS 12): its mm per "
                          "pixel is not trusted; retake")
        if side.get("content", {}).get("constant_fraction", 0.0) > G.BLANK_FRAC_MAX:
            refuse.append(f"{name}: blank take ({side['content']['constant_fraction']:.0%} constant frames, PyAppAPI "
                          "FINDINGS 1); retake with --processing rendered")
        a, b = v["start"], v["end"]
        idx = np.asarray(side["timestamps"]["scanner_index"])                         # (n_frame,)
        ts = np.asarray(side["timestamps"]["scanner_time_s"], float)                  # (n_frame,) s
        if a is None or b is None or not (0 <= a <= b < len(idx)):
            refuse.append(f"{name}: start/end frames {a}/{b} not inside its {len(idx)} frames")
            continue
        dropped = int(np.clip(np.diff(idx[a:b + 1]) - 1, 0, None).sum())
        if dropped and not allow_dropped:
            refuse.append(f"{name}: {dropped} dropped frame(s) between start {a} and end {b} (phase is k / (L-1) "
                          "over frame index); retake, or pass allow_dropped")
        elif dropped:
            warn.append(f"{name}: {dropped} dropped frame(s) inside the marked breath (allowed)")
        marked_s = float(ts[b] - ts[a])
        run, arm = G.arm_fields(v["path"], side)
        if arm is not None:
            if arm.get("aborted") is not False:
                refuse.append(f"{name}: its arm run {arm['path']} has aborted = {arm.get('aborted')}")
            ra = arm.get("angle_deg")
            if ra is None:
                refuse.append(f"{name}: its arm run {arm['path']} records no probe angle (motion_runs s2 --angle)")
            elif abs(float(ra) - float(side["angle_deg"])) > ANGLE_TOL_DEG:
                refuse.append(f"{name}: clip angle {side['angle_deg']:g} deg, its arm run {arm['path']} was run "
                              f"for {float(ra):g} deg")
            if arm.get("kind", "resp") != "resp":
                refuse.append(f"{name}: its arm run {arm['path']} is a {arm['kind']} run, not an S2 breathing run")
            elif arm["breath_variation"]:
                refuse.append(f"{name}: its arm run {arm['path']} had per-breath variation on; S2 needs "
                              "breathing.imaging_trajectory_no_variation")
            if arm.get("move_s") and abs(marked_s - arm["move_s"]) > EXCURSION_RTOL * arm["move_s"]:
                refuse.append(f"{name}: marked breath {marked_s:.2f} s, the arm's excursion is {arm['move_s']:.2f} s: "
                              "start/end should be the first inhalation and last exhalation frame of ONE breath")
        clips.append({"video": v["path"], "sidecar": G.sidecar_path(v["path"]), "angle_deg": v["angle_deg"],
                      "start": a, "end": b, "arm_run": run, "arm_breathing": arm,
                      "marked_s": marked_s, "dropped_in_breath": dropped})
    if refuse:
        raise ValueError("targets refused:\n  " + "\n  ".join(refuse))
    unchecked = [c for c in clips if c["arm_breathing"] is None]
    if unchecked:
        warn.append(f"{len(unchecked)} clip(s) without a readable arm-run file: per-breath variation and the "
                    "excursion length NOT checked")
    dur = np.array([c["marked_s"] for c in clips])
    if len(dur) and np.ptp(dur) > EXCURSION_SPREAD_WARN_S:
        warn.append(f"marked breaths last {np.round(dur, 2).tolist()} s across videos (spread {np.ptp(dur):.2f} s)")
    return clips, warn


def site_displacement_W(csv_path: str, json_path: str | None = None, allow_dropped: bool = False) -> dict:
    """Step 1 of the module docstring with every check that needs no registration: the site's
    fiducial displacement d_W(k) from k = 0 in W, metres, and the per-clip checks (check_clips).

    :param csv_path: pigMotion trajectory CSV
    :type csv_path: str
    :param json_path: pigMotion export JSON (None: the CSV's name with .json)
    :type json_path: str or None
    :param allow_dropped: accept dropped frames inside the marked breath (check_clips)
    :type allow_dropped: bool
    :returns: pm (registration.read_pigmotion), tr (read_pigmotion_csv), d_W_m (L, 3) m, phase (L,)
        = k / (L - 1), mm_per_px, clips, warnings
    :rtype: dict
    :raises ValueError: end frames off, non-square pixels, frames not 0..L-1, empty cells, a clip refusal
    """
    json_path = json_path or os.path.splitext(csv_path)[0] + ".json"
    pm = REG.read_pigmotion(json_path)
    if not pm["use_end_frames"]:
        raise ValueError(f"{json_path}: end frames are off, so the clip is not one excursion (start -> end); "
                         "mark each video's last exhalation frame in pigMotion and re-export")
    geom = REG.session_geometry(pm)
    if geom["pixel_anisotropy"] > ANISOTROPY_MAX:
        raise ValueError(f"pixels {geom['pixel_anisotropy']:.2%} from square; pigMotion fuses assuming square pixels")
    mm_px = float(geom["mm_per_px_mean"])
    tr = read_pigmotion_csv(csv_path)
    L = len(tr["frame"])
    if L < 2 or not np.array_equal(tr["frame"], np.arange(L)):
        raise ValueError(f"{csv_path}: frames must be 0..L-1 with L >= 2")
    if not np.isfinite(tr["xyz_px"]).all():
        raise ValueError(f"{csv_path}: empty cells (no fused video at some frames)")
    clips, warn = check_clips(pm, allow_dropped)
    if tr["xyz_mm"] is not None:
        ok = np.abs(tr["xyz_px"]) > 1.0
        if ok.any():
            ratio = float(np.median(tr["xyz_mm"][ok] / tr["xyz_px"][ok]))
            if abs(ratio / mm_px - 1) > SCALE_RTOL:
                warn.append(f"pigMotion scale {ratio:.4f} mm/px vs GE {mm_px:.4f} mm/px; the GE value is used")
    return {"pm": pm, "tr": tr, "d_W_m": tr["xyz_px"] * mm_px * 1e-3, "phase": np.arange(L) / (L - 1),
            "mm_per_px": mm_px, "clips": clips, "warnings": warn}


def _sha256(path: str) -> str:
    """:param path: file
    :type path: str
    :returns: hex sha256 of its bytes
    :rtype: str
    """
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def site_displacement_W_mean(csv_paths: list, json_paths: list | None = None, allow_dropped: bool = False) -> dict:
    """site_displacement_W of each export, then their mean on one phase grid (module docstring,
    "Several segmentations"). One export: site_displacement_W's output unchanged.

    :param csv_paths: pigMotion trajectory CSVs of the same clips
    :type csv_paths: list of str
    :param json_paths: their export JSONs in the same order (None: each CSV's name with .json)
    :type json_paths: list of str or None
    :param allow_dropped: accept dropped frames inside the marked breath (check_clips)
    :type allow_dropped: bool
    :returns: as site_displacement_W, with d_W_m (L, 3) m the mean on the longest export's phase
        grid (pm, tr, clips of that export), plus "sws" (each export's own output), "exports"
        [{csv, csv_sha256, json, json_sha256, L, peak_m}], spread_rms_m, spread_max_m,
        d_W_each_m (n, L, 3) m resampled
    :rtype: dict
    :raises ValueError: a per-export refusal, JSONs not one per CSV, or exports disagreeing on
        (x_sign, flip_y) or on the videos used
    """
    csv_paths = list(csv_paths)
    if json_paths and len(json_paths) != len(csv_paths):
        raise ValueError(f"{len(json_paths)} --json for {len(csv_paths)} --csv: give one per CSV, in order, or none")
    jp = list(json_paths) if json_paths else [None] * len(csv_paths)
    sws = [site_displacement_W(c, j, allow_dropped) for c, j in zip(csv_paths, jp)]
    if len(sws) == 1:
        return sws[0]
    lab = [(sw["pm"]["x_sign"], sw["pm"]["flip_y"]) for sw in sws]
    if len(set(lab)) > 1:
        raise ValueError(f"exports disagree on (x_sign, flip_y): {dict(zip(csv_paths, lab))}; relabel to one W")
    vids = [sorted(os.path.realpath(c["video"]) for c in sw["clips"]) for sw in sws]
    if any(v != vids[0] for v in vids[1:]):
        raise ValueError("exports used different videos: " + "; ".join(
            f"{os.path.basename(c)}: {[os.path.basename(x) for x in v]}" for c, v in zip(csv_paths, vids)))
    i_long = int(np.argmax([len(sw["phase"]) for sw in sws]))
    phase = sws[i_long]["phase"]                                                         # (L,)
    D = np.stack([np.stack([np.interp(phase, sw["phase"], sw["d_W_m"][:, i]) for i in range(3)], axis=1)
                  for sw in sws])                                                        # (n, L, 3) m
    mean = D.mean(axis=0)                                                                # (L, 3) m
    dev = np.linalg.norm(D - mean[None], axis=2)                                         # (n, L) m
    exports = [{"csv": os.path.abspath(c), "csv_sha256": _sha256(c), "json": sw["pm"]["path"],
                "json_sha256": _sha256(sw["pm"]["path"]), "L": int(len(sw["phase"])),
                "peak_m": float(np.max(np.linalg.norm(sw["d_W_m"], axis=1)))} for c, sw in zip(csv_paths, sws)]
    warn = [f"{os.path.basename(c)}: {w}" for c, sw in zip(csv_paths, sws) for w in sw["warnings"]]
    out = dict(sws[i_long])
    out.update(d_W_m=mean, phase=phase, warnings=warn, sws=sws, exports=exports, d_W_each_m=D,
               spread_rms_m=float(np.sqrt(np.mean(dev ** 2))), spread_max_m=float(dev.max()), grid_export=i_long)
    return out


def _as_list(x) -> list | None:
    """:param x: a path, a list of paths, or None
    :returns: list (None stays None)
    :rtype: list or None
    """
    return None if x is None else (list(x) if isinstance(x, (list, tuple)) else [x])


def build_targets(site: str, csv_path: str | list, registration_path: str, json_path: str | list | None = None,
                  allow_dropped: bool = False, home_at_focus: bool = False) -> dict:
    """I1 content for one site (module docstring, steps 1-4; several exports: their midpoint).

    :param site: site name (file ``<site>_targets.json``)
    :type site: str
    :param csv_path: pigMotion trajectory CSV, or a list of exports of the same clips
    :type csv_path: str or list of str
    :param registration_path: I2 file
    :type registration_path: str
    :param json_path: pigMotion export JSON(s), in the CSVs' order (None: each CSV's name with .json)
    :type json_path: str, list of str or None
    :param allow_dropped: accept dropped frames inside the marked breath (check_clips)
    :type allow_dropped: bool
    :param home_at_focus: home_A = the array focus, target_A = R_AW d_W; the k = 0 clicks unused
        (module docstring, step 3); recorded as home_source "array_focus" (else "clicks")
    :type home_at_focus: bool
    :returns: I1 dict (numpy arrays inside; write_targets serialises)
    :rtype: dict
    """
    sw = site_displacement_W_mean(_as_list(csv_path), _as_list(json_path), allow_dropped)
    sws = sw.get("sws", [sw])
    pm, tr, mm_px, clips, warn = sw["pm"], sw["tr"], sw["mm_per_px"], sw["clips"], sw["warnings"]
    reg = REG.read_registration(registration_path)
    bad = REG.refusals(reg)
    if bad:
        raise ValueError(f"{registration_path} refused: " + "; ".join(bad))
    for one in sws:
        _check_labelling(one["pm"], reg)
    L = len(tr["frame"])
    d_W_m = sw["d_W_m"]                                                                 # (L, 3) m
    T = reg["T_AW"]
    if home_at_focus:
        loc = {"lateral_residual_mm": None}
        home_W_m = T[:3, :3].T @ (-T[:3, 3])                                            # (3,) m, T_AW^-1 of the focus
    else:
        locs = [REG.locate_w(REG.views_at(one["pm"], 0), pm["x_sign"], pm["flip_y"], reg["W"]["axis_offset_mm_applied"])
                for one in sws]
        loc = locs[0] if len(locs) == 1 else {"lateral_residual_mm": [x["lateral_residual_mm"] for x in locs]}
        home_W_m = np.mean([x["p_W_m"] for x in locs], axis=0)                          # (3,) m, mean of the k = 0 homes
    target_W_m = home_W_m[None] + d_W_m                                                  # (L, 3) m
    target_A_m = REG.apply_T(T, target_W_m)                                              # (L, 3) m
    home_A_m = REG.apply_T(T, home_W_m)                                                  # (3,) m
    gap = float(np.linalg.norm(target_A_m[-1] - target_A_m[0]))
    if gap > CLOSURE_WARN_M:
        warn.append(f"target(1) is {gap * 1e3:.2f} mm from target(0)")
    if (tr["n_views"] == 0).any():
        warn.append(f"{int((tr['n_views'] == 0).sum())} frame(s) seen by no video (bridged by pigMotion)")
    out = {
        "schema": SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "site": site,
        "phase": np.arange(L) / (L - 1), "target_A_m": target_A_m, "home_A_m": home_A_m,
        "home_source": "array_focus" if home_at_focus else "clicks",
        "T_AW": T, "registration_rms_m": None if reg["rms_m"] is None else float(reg["rms_m"]),
        "registration_source": reg.get("source", REG.SOURCE_CLOUDS),
        "source": {"pigmotion_csv": os.path.abspath(_as_list(csv_path)[sw.get("grid_export", 0)]),
                   "pigmotion_json": pm["path"],
                   "registration": reg["path"], "registration_stated": reg.get("stated"), "clips": clips},
        "home_W_m": home_W_m, "target_W_m": target_W_m, "frame": tr["frame"], "t_s": tr["t_s"],
        "n_views": tr["n_views"], "mm_per_px": mm_px, "x_sign": pm["x_sign"], "flip_y": pm["flip_y"],
        "home_view_lateral_residual_mm": loc["lateral_residual_mm"], "closure_gap_m": gap,
        "allow_dropped": bool(allow_dropped),
        "phase_convention": "phase = k / (L - 1), k = pigMotion synced slice; 0 = start (first inhalation "
                            "frame, leaving rest), 1 = last exhalation frame (back at rest)",
        "warnings": warn,
    }
    if "exports" in sw:
        out["midpoint"] = _midpoint_record(sw)
        if not home_at_focus:
            out["midpoint"]["home_W_each_m"] = [x["p_W_m"] for x in locs]
    return out


def _midpoint_record(sw: dict) -> dict:
    """:param sw: site_displacement_W_mean output for several exports
    :type sw: dict
    :returns: the I1 / arm-check record of the midpoint: exports (csv, json, sha256, L, peak_m),
        spread_rms_m, spread_max_m, the phase grid's export, the method
    :rtype: dict
    """
    return {"exports": sw["exports"], "spread_rms_m": sw["spread_rms_m"], "spread_max_m": sw["spread_max_m"],
            "grid_from_export": int(sw["grid_export"]),
            "method": "each export's d_W on k / (L - 1) resampled linearly onto the longest export's grid, plain mean; "
                      "spread = RMS over phase and exports of |d_W_i - mean|"}


def print_midpoint(rec: dict) -> None:
    """Print a midpoint record: per export L and peak displacement, then the spread.

    :param rec: _midpoint_record output
    :type rec: dict
    :rtype: None
    """
    for i, e in enumerate(rec["exports"]):
        print(f"  export {i}: {os.path.basename(e['csv'])} L = {e['L']}, peak |d_W| {e['peak_m'] * 1e3:.3f} mm, "
              f"sha256 {e['csv_sha256'][:12]}")
    print(f"  midpoint of {len(rec['exports'])} exports: spread {rec['spread_rms_m'] * 1e3:.3f} mm RMS "
          f"(max {rec['spread_max_m'] * 1e3:.3f} mm) between each export and the mean")


def _check_labelling(pm: dict, reg: dict) -> None:
    """Refuse a pigMotion session whose (x_sign, flip_y) differs from the I2 file's W (module
    docstring, step 2); the message names the labelling the file assumed.

    :param pm: registration.read_pigmotion output
    :type pm: dict
    :param reg: registration.read_registration output
    :type reg: dict
    :raises ValueError: the two labellings differ
    """
    if (pm["x_sign"], pm["flip_y"]) != (reg["W"]["x_sign"], reg["W"]["flip_y"]):
        side = "left" if pm["x_sign"] == -1 else "right"
        raise ValueError(f"(x_sign, flip_y) = {(pm['x_sign'], pm['flip_y'])} here (+x labelled on the image {side}, "
                         f"flip_y {pm['flip_y']}) but {reg['path']} assumes {REG.w_labelling(reg)}: relabel the "
                         "pigMotion session to match")


def write_targets(tg: dict, out_dir: str) -> str:
    """Write I1 as ``<site>_targets.json``; refuses if it exists (a record is never moved or replaced).

    :param tg: build_targets output
    :type tg: dict
    :param out_dir: directory (created if missing)
    :type out_dir: str
    :returns: path written
    :rtype: str
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tg['site']}_targets.json")
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; it is never overwritten or moved. Pick a new name (--out-dir "
                              "elsewhere, or another --site label) and rerun")
    with open(path, "x") as fh:
        json.dump(tg, fh, indent=1, default=G._json_default)
    return path


def read_targets(path: str) -> dict:
    """I1 file with phase (n,), target_A_m (n, 3), home_A_m (3,), T_AW (4, 4) as arrays.

    :param path: ``<site>_targets.json``
    :type path: str
    :rtype: dict
    :raises ValueError: another schema, or malformed arrays
    """
    with open(path) as fh:
        d = json.load(fh)
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')!r}, expected {SCHEMA!r}")
    for k in ("phase", "target_A_m", "home_A_m", "T_AW"):
        d[k] = np.asarray(d[k], float)
    if d["target_A_m"].shape != (len(d["phase"]), 3) or np.any(np.diff(d["phase"]) <= 0):
        raise ValueError(f"{path}: need increasing phase (n,) and target_A_m (n, 3)")
    d["path"] = os.path.abspath(path)
    return d


def target_at(targets: dict, phase) -> np.ndarray:
    """I1 ``target_at``: the target in A at a phase, linear in phase; phase clipped to [0, 1].

    :param targets: read_targets (or build_targets) output
    :type targets: dict
    :param phase: normalised excursion phase, scalar or (m,)
    :type phase: float or array-like
    :returns: (3,) for a scalar phase, (m, 3) for an array
    :rtype: np.ndarray, m
    """
    ph = np.clip(np.asarray(phase, float), 0.0, 1.0)
    grid, tg = np.asarray(targets["phase"], float), np.asarray(targets["target_A_m"], float)
    out = np.stack([np.interp(ph, grid, tg[:, i]) for i in range(3)], axis=-1)
    return out


# ---- H6: the imaging chain against the arm ------------------------------------------------------
def read_arm_log(path: str) -> dict:
    """The arm log of an S2 run file: host time and the phantom point in A, from the start of its
    breathing phase on (the phase's ``settle`` t1 when recorded; the arm's approach to home before
    the phase would otherwise read as an extra excursion).

    :param path: S2 run file (common/runfile.py layout)
    :type path: str
    :returns: host_t_s (n,) host perf_counter, p_m (n, 3) m phantom point in A (common/runfile.py
        ``arm_log/p_m``: home = 0), breathing (ge_capture.arm_run_breathing), path
    :rtype: dict
    :raises ValueError: no resp phase, or no arm log with p_m
    """
    import h5py
    br = G.arm_run_breathing(path)
    if br is None:
        raise ValueError(f"{path}: not readable as a run with a resp phase")
    with h5py.File(path, "r") as fh:
        if "arm_log" not in fh or "p_m" not in fh["arm_log"] or "host_t" not in fh["arm_log"]:
            raise ValueError(f"{path}: no arm_log/p_m (an arm run without calibration frames?)")
        t_s = np.asarray(fh["arm_log/host_t"][()], float)                               # (n,) s
        p_m = np.asarray(fh["arm_log/p_m"][()], float)                                  # (n, 3) m
        settle = json.loads(fh["phases"][br["phase"]].attrs.get("settle", "{}"))
    if "t1" in settle:
        keep = t_s >= float(settle["t1"])
        t_s, p_m = t_s[keep], p_m[keep]
    return {"host_t_s": t_s, "p_m": p_m, "breathing": br, "path": os.path.abspath(path)}


def _runs(on: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Index spans [i0, i1) of True runs in ``on``, after filling False gaps and dropping True runs
    shorter than ``min_len`` samples.

    :param on: (n,) bool
    :type on: np.ndarray
    :param min_len: samples
    :type min_len: int
    :rtype: list[tuple[int, int]]
    """
    def spans(x: np.ndarray) -> list[tuple[int, int]]:
        d = np.diff(np.concatenate([[0], x.astype(int), [0]]))                        # (n + 1,)
        return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
    on = on.copy()
    n = len(on)
    for i0, i1 in spans(~on):
        if 0 < i0 and i1 < n and i1 - i0 < min_len:                                     # short rest gap inside motion
            on[i0:i1] = True
    return [(i0, i1) for i0, i1 in spans(on) if i1 - i0 >= min_len]


def arm_excursions(host_t_s: np.ndarray, p_m: np.ndarray, move_s: float, n_phase: int = N_PHASE) -> dict:
    """Split an arm log into excursions and resample each on the excursion phase [0, 1] (DESIGN.md D8).

    The phantom point is "away" when it is more than REST_TOL_M from home (the mean of the samples
    within REST_TOL_M of p = 0, i.e. home as the arm actually held it); rest gaps and excursions
    shorter than DEBOUNCE_S are merged / dropped. The threshold crossings lag the true departure
    and lead the true return (the path leaves home with zero velocity: ~0.18 s each at 0.1 mm on
    the nominal breath), nearly symmetrically, so each excursion is the window of the path's own
    length ``move_s`` centred on the midpoint of its two crossings: phase 0 is the arm's actual
    departure to within a few ms, without a model of the path. An excursion whose crossing span is
    outside [SPAN_MIN_FRAC, SPAN_MAX_FRAC] x move_s (two breaths merged, a stop, a partial breath)
    is refused.

    :param host_t_s: arm-log host time, (n,) s, increasing
    :type host_t_s: np.ndarray
    :param p_m: phantom point in A, (n, 3) m
    :type p_m: np.ndarray
    :param move_s: one excursion of the commanded path (breathing meta ``move_s``), s
    :type move_s: float
    :param n_phase: phase samples per excursion
    :type n_phase: int
    :returns: phase (n_phase,), d_m (n_exc, n_phase, 3) m displacement from home, home_m (3,) m,
        window_s (n_exc, 2) host time of phase 0 and 1, crossing_s (n_exc, 2) host time of the
        threshold crossings
    :rtype: dict
    :raises ValueError: no samples near home, no excursion, an excursion of the wrong length, or a
        window outside the log
    """
    t_s = np.asarray(host_t_s, float)                                                   # (n,) s
    p = np.asarray(p_m, float)                                                          # (n, 3) m
    near = np.linalg.norm(p, axis=1) < REST_TOL_M
    if not near.any():
        raise ValueError(f"no arm-log sample within {REST_TOL_M * 1e3:g} mm of home")
    home_m = p[near].mean(axis=0)                                                       # (3,) m
    d = p - home_m                                                                      # (n, 3) m
    dt_s = float(np.median(np.diff(t_s)))
    spans = _runs(np.linalg.norm(d, axis=1) > REST_TOL_M, max(1, int(round(DEBOUNCE_S / dt_s))))
    if not spans:
        raise ValueError(f"no excursion beyond {REST_TOL_M * 1e3:g} mm in the arm log")
    phase = np.linspace(0.0, 1.0, n_phase)                                              # (n_phase,)
    out, win, cross = [], [], []
    for i0, i1 in spans:
        t_up, t_dn = float(t_s[i0]), float(t_s[i1 - 1])
        span = t_dn - t_up
        if not SPAN_MIN_FRAC * move_s <= span <= SPAN_MAX_FRAC * move_s:
            raise ValueError(f"excursion at {t_up - t_s[0]:.2f} s is {span:.2f} s beyond {REST_TOL_M * 1e3:g} mm; "
                             f"the path's excursion is {move_s:.2f} s (merged, stopped or partial breath)")
        t0 = 0.5 * (t_up + t_dn) - 0.5 * move_s
        if t0 < t_s[0] or t0 + move_s > t_s[-1]:
            raise ValueError(f"excursion at {t_up - t_s[0]:.2f} s runs past the end of the arm log")
        out.append(_resample(t_s, d, t0, move_s, phase))                                # (n_phase, 3) m
        win.append([t0, t0 + move_s])
        cross.append([t_up, t_dn])
    return {"phase": phase, "d_m": np.array(out), "home_m": home_m, "window_s": np.array(win),
            "crossing_s": np.array(cross)}


def _resample(t_s: np.ndarray, d_m: np.ndarray, t0_s: float, move_s: float, phase: np.ndarray) -> np.ndarray:
    """d at host times t0_s + phase * move_s, linear.

    :param t_s: (n,) s
    :type t_s: np.ndarray
    :param d_m: (n, 3) m
    :type d_m: np.ndarray
    :param t0_s: phase 0, s
    :type t0_s: float
    :param move_s: excursion length, s
    :type move_s: float
    :param phase: (n_phase,)
    :type phase: np.ndarray
    :returns: (n_phase, 3) m
    :rtype: np.ndarray
    """
    tq = t0_s + phase * move_s                                                           # (n_phase,) s
    return np.stack([np.interp(tq, t_s, d_m[:, i]) for i in range(3)], axis=1)


def arm_displacement(run_paths: list[str], n_phase: int = N_PHASE) -> dict:
    """d_A_arm(phase): the arm log's phantom displacement from home in A, averaged over every
    excursion of every S2 run. The runs must share one path (same ``move_s``) and each must hold
    exactly its commanded number of breaths.

    Excursions are first placed by arm_excursions. Its threshold crossings jitter by a few ms with
    the pose noise (the path leaves home slowly), worth ~0.1 mm at the breath's peak speed, so each
    excursion is then re-timed by the shift (within +-ALIGN_MAX_S) that best matches it to the
    mean of all, the shifts' mean is removed (the origin stays the crossings' average), and the
    mean is taken again. S2 breaths are identical, so this removes timing jitter only.

    :param run_paths: S2 run files
    :type run_paths: list[str]
    :param n_phase: phase samples
    :type n_phase: int
    :returns: phase (n_phase,), d_A_m (n_phase, 3) m mean, spread_m (n_phase,) m RMS distance of the
        single excursions from the mean, move_s, n_excursions, runs [{path, n_excursions, home_m,
        window_s (re-timed), crossing_s, align_s, rms_from_mean_m}]
    :rtype: dict
    :raises ValueError: no run, runs of different paths, or a breath count that differs from the path's
    """
    if not run_paths:
        raise ValueError("no S2 arm-run file: the clips link none (sidecar or .link.json arm_breathing)")
    logs = [read_arm_log(p) for p in run_paths]
    move = sorted({float(lg["breathing"]["move_s"]) for lg in logs})
    if len(move) != 1:
        raise ValueError(f"arm runs with different excursion lengths {move} s: not one breath to average")
    move_s = move[0]
    runs, exc = [], []                                              # exc: (t_s, d_m, t0_s) per excursion
    for lg in logs:
        ex = arm_excursions(lg["host_t_s"], lg["p_m"], move_s, n_phase)
        cycles = lg["breathing"].get("cycles")
        if cycles is not None and len(ex["d_m"]) != int(cycles):
            raise ValueError(f"{lg['path']}: {len(ex['d_m'])} excursions found, the path has {cycles} breaths")
        d = lg["p_m"] - ex["home_m"]                                                     # (n, 3) m
        exc += [(lg["host_t_s"], d, float(w[0])) for w in ex["window_s"]]
        runs.append({"path": lg["path"], "n_excursions": len(ex["d_m"]), "home_m": ex["home_m"],
                     "crossing_s": ex["crossing_s"]})
    phase = np.linspace(0.0, 1.0, n_phase)                                               # (n_phase,)
    mean = np.mean([_resample(t, d, t0, move_s, phase) for t, d, t0 in exc], axis=0)    # (n_phase, 3) m
    shifts_s = np.arange(-ALIGN_MAX_S, ALIGN_MAX_S + 0.5 * ALIGN_STEP_S, ALIGN_STEP_S)    # (n_shift,) s
    align = np.array([shifts_s[np.argmin([np.sum((_resample(t, d, t0 + u, move_s, phase) - mean) ** 2)
                                          for u in shifts_s])] for t, d, t0 in exc])     # (n_exc,) s
    align -= align.mean()
    each = np.array([_resample(t, d, t0 + u, move_s, phase)
                     for (t, d, t0), u in zip(exc, align)])                              # (n_exc, n_phase, 3) m
    mean = each.mean(axis=0)                                                             # (n_phase, 3) m
    dev = np.linalg.norm(each - mean, axis=2)                                            # (n_exc, n_phase) m
    k = 0
    for r in runs:
        sl = slice(k, k + r["n_excursions"])
        r["align_s"] = align[sl]
        r["window_s"] = np.array([[t0 + u, t0 + u + move_s] for (_t, _d, t0), u in zip(exc[sl], align[sl])])
        r["rms_from_mean_m"] = float(np.sqrt(np.mean(dev[sl] ** 2)))
        k += r["n_excursions"]
    return {"phase": phase, "d_A_m": mean, "spread_m": np.sqrt(np.mean(dev ** 2, axis=0)),
            "move_s": move_s, "n_excursions": len(each), "runs": runs}


def fit_rotation_scale(d_W_m: np.ndarray, d_A_m: np.ndarray, fixed_scale: bool = False) -> tuple[np.ndarray, float]:
    """Least-squares d_A ~ s R d_W, det R = +1, no translation (both are displacements from home).
    R does not depend on s; s = 1 when ``fixed_scale``.

    :param d_W_m: (n, 3) m
    :type d_W_m: np.ndarray
    :param d_A_m: (n, 3) m
    :type d_A_m: np.ndarray
    :param fixed_scale: hold s at 1
    :type fixed_scale: bool
    :returns: R (3, 3) W -> A, s
    :rtype: tuple[np.ndarray, float]
    """
    H = d_W_m.T @ d_A_m                                                                  # (3, 3) m^2
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    s = 1.0 if fixed_scale else float(np.trace(np.diag(S) @ D) / np.sum(d_W_m ** 2))
    return R, s


def shift_W(phase: np.ndarray, phase_W: np.ndarray, d_W_m: np.ndarray, delta: float) -> np.ndarray:
    """d_W(phase + delta), linear in phase; zero (the fiducial at rest) outside [0, 1].

    :param phase: (n,) query phases
    :type phase: np.ndarray
    :param phase_W: (L,) pigMotion phase grid
    :type phase_W: np.ndarray
    :param d_W_m: (L, 3) m
    :type d_W_m: np.ndarray
    :param delta: phase shift
    :type delta: float
    :returns: (n, 3) m
    :rtype: np.ndarray
    """
    q = np.asarray(phase, float) + delta
    return np.stack([np.interp(q, phase_W, d_W_m[:, i], left=0.0, right=0.0) for i in range(3)], axis=1)


def fit_arm(phase: np.ndarray, d_A_m: np.ndarray, phase_W: np.ndarray, d_W_m: np.ndarray,
            fixed_scale: bool = False, delta_max: float = DELTA_MAX, delta_step: float = DELTA_STEP) -> dict:
    """d_A(phase) ~ s R d_W(phase + delta): R and s by fit_rotation_scale at each delta on a grid
    of step ``delta_step`` over [-delta_max, delta_max], the delta of least RMS kept. delta > 0: the
    W trajectory lags the arm's, i.e. pigMotion's start frame is early by delta of an excursion.

    :param phase: (n,) arm phase grid
    :type phase: np.ndarray
    :param d_A_m: (n, 3) m arm displacement
    :type d_A_m: np.ndarray
    :param phase_W: (L,) pigMotion phase grid
    :type phase_W: np.ndarray
    :param d_W_m: (L, 3) m pigMotion displacement
    :type d_W_m: np.ndarray
    :param fixed_scale: hold s at 1
    :type fixed_scale: bool
    :param delta_max: search half-range, excursion phase
    :type delta_max: float
    :param delta_step: search step, excursion phase
    :type delta_step: float
    :returns: R (3, 3), rotvec (3,) rad, angle_deg, scale, delta, delta_at_edge, fitted_A_m (n, 3) m,
        residual_m (n, 3) m, rms_m, max_m, rms_axis_m (3,) m
    :rtype: dict
    """
    best = None
    for delta in np.arange(-delta_max, delta_max + 0.5 * delta_step, delta_step):
        w = shift_W(phase, phase_W, d_W_m, float(delta))                                  # (n, 3) m
        R, s = fit_rotation_scale(w, d_A_m, fixed_scale)
        res = d_A_m - s * w @ R.T                                                         # (n, 3) m
        rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
        if best is None or rms < best[0]:
            best = (rms, float(delta), R, s, res)
    rms, delta, R, s, res = best
    rv = GEO.R_to_rotvec(R)                                                               # (3,) rad
    return {"R": R, "rotvec": rv, "angle_deg": float(np.degrees(np.linalg.norm(rv))), "scale": s, "delta": delta,
            "delta_at_edge": bool(abs(abs(delta) - delta_max) < 0.5 * delta_step),
            "fitted_A_m": d_A_m - res, "residual_m": res, "rms_m": rms,
            "max_m": float(np.max(np.linalg.norm(res, axis=1))),
            "rms_axis_m": np.sqrt(np.mean(res ** 2, axis=0))}


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Angle of the rotation R1^T R2, deg.

    :param R1: (3, 3)
    :type R1: np.ndarray
    :param R2: (3, 3)
    :type R2: np.ndarray
    :rtype: float, deg
    """
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def as_used_error(phase: np.ndarray, d_A_m: np.ndarray, phase_W: np.ndarray, d_W_m: np.ndarray,
                  R_AW: np.ndarray) -> dict:
    """The arm's displacement minus comp's as build_targets makes it: R_AW d_W(phase), no phase
    shift, no scale (target_A - home_A = R_AW d_W, since T_AW is rigid).

    :param phase: (n,) arm phase grid
    :type phase: np.ndarray
    :param d_A_m: (n, 3) m arm displacement
    :type d_A_m: np.ndarray
    :param phase_W: (L,) pigMotion phase grid
    :type phase_W: np.ndarray
    :param d_W_m: (L, 3) m pigMotion displacement
    :type d_W_m: np.ndarray
    :param R_AW: (3, 3) T_AW's rotation
    :type R_AW: np.ndarray
    :returns: predicted_A_m (n, 3) m, residual_m (n, 3) m, rms_m, max_m, rms_axis_m (3,) m
    :rtype: dict
    """
    pred = shift_W(phase, phase_W, d_W_m, 0.0) @ np.asarray(R_AW, float).T             # (n, 3) m
    res = np.asarray(d_A_m, float) - pred                                                # (n, 3) m
    return {"predicted_A_m": pred, "residual_m": res, "rms_m": float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))),
            "max_m": float(np.max(np.linalg.norm(res, axis=1))), "rms_axis_m": np.sqrt(np.mean(res ** 2, axis=0))}


def judge(fit: dict, move_s: float, peak_speed_m_s: float, as_used: dict | None = None,
          angle_to_T_AW_deg: float | None = None, name: str = "fit") -> list[str]:
    """Warnings on what the free fit absorbs (module docstring, "Against the arm" 2-3).

    :param fit: fit_arm output
    :type fit: dict
    :param move_s: excursion length, s
    :type move_s: float
    :param peak_speed_m_s: the arm path's peak speed, m/s
    :type peak_speed_m_s: float
    :param as_used: as_used_error output (None: no I2)
    :type as_used: dict or None
    :param angle_to_T_AW_deg: angle between fit R and T_AW's rotation, deg (None: no I2)
    :type angle_to_T_AW_deg: float or None
    :param name: label in the messages
    :type name: str
    :rtype: list[str]
    """
    warn = []
    if as_used is not None and as_used["rms_m"] > AS_USED_WARN_M:
        warn.append(f"AS USED: comp's targets miss the arm by {as_used['rms_m'] * 1e3:.2f} mm RMS (max "
                    f"{as_used['max_m'] * 1e3:.2f} mm) > {AS_USED_WARN_M * 1e3:g} mm (half a cloud): comp cannot "
                    "beat gated with these targets")
    if abs(fit["scale"] - 1.0) > SCALE_RTOL:
        warn.append(f"{name}: scale {fit['scale']:.3f}, more than {SCALE_RTOL:.0%} from 1: check the GE mm per pixel")
    off_m = abs(fit["delta"]) * move_s * peak_speed_m_s
    if off_m > START_OFFSET_WARN_M:
        warn.append(f"{name}: phase shift {fit['delta'] * move_s * 1e3:+.0f} ms against the arm, {off_m * 1e3:.2f} mm "
                    f"at peak speed > {START_OFFSET_WARN_M * 1e3:g} mm: check pigMotion's start/end frames")
    if fit["delta_at_edge"]:
        warn.append(f"{name}: the phase shift sits at the edge of its search (+-{DELTA_MAX:g}); "
                    "check pigMotion's start/end frames")
    if angle_to_T_AW_deg is not None and angle_to_T_AW_deg > ROTATION_WARN_DEG:
        warn.append(f"rotation from the arm and T_AW's differ by {angle_to_T_AW_deg:.2f} deg > {ROTATION_WARN_DEG:g} "
                    "deg: registration or pigMotion labelling (x_sign / flip_y) suspect")
    return warn


def compare_with_arm(site: str, csv_path: str | list, json_path: str | list | None = None,
                     registration_path: str | None = None, allow_dropped: bool = False) -> dict:
    """H6: the site's pigMotion displacement d_W(phase) against the arm's logged d_A(phase) (module
    docstring, "Against the arm").

    :param site: site name (file ``<site>_arm_check.json``)
    :type site: str
    :param csv_path: pigMotion trajectory CSV, or a list of exports of the same clips (their midpoint
        is checked; each export's own as-used error is added as "as_used_exports")
    :type csv_path: str or list of str
    :param json_path: pigMotion export JSON(s), in the CSVs' order (None: each CSV's name with .json)
    :type json_path: str, list of str or None
    :param registration_path: I2 file to compare rotations with (None: no comparison)
    :type registration_path: str or None
    :param allow_dropped: accept dropped frames inside the marked breath (check_clips)
    :type allow_dropped: bool
    :returns: ARM_CHECK_SCHEMA dict (numpy arrays inside; write_arm_check serialises)
    :rtype: dict
    :raises ValueError: a site_displacement_W or arm_displacement refusal, or an I2 file in another W
        labelling (x_sign, flip_y)
    """
    sw = site_displacement_W_mean(_as_list(csv_path), _as_list(json_path), allow_dropped)
    sws = sw.get("sws", [sw])
    pm, warn = sw["pm"], list(sw["warnings"])
    runs = sorted({c["arm_breathing"]["path"] for one in sws for c in one["clips"] if c["arm_breathing"] is not None})
    arm = arm_displacement(runs)
    free = fit_arm(arm["phase"], arm["d_A_m"], sw["phase"], sw["d_W_m"])
    unit = fit_arm(arm["phase"], arm["d_A_m"], sw["phase"], sw["d_W_m"], fixed_scale=True)
    sv = np.linalg.svd(arm["d_A_m"], compute_uv=False) / np.sqrt(len(arm["d_A_m"]))   # (3,) m
    if sv[1] < LINE_SPREAD_WARN_M:
        warn.append(f"the arm path is nearly a line ({sv[1] * 1e3:.2f} mm RMS off it): the rotation about it "
                    "is poorly determined")
    dph = np.diff(arm["phase"])                                                          # (n - 1,)
    peak_speed_m_s = float(np.max(np.linalg.norm(np.diff(arm["d_A_m"], axis=0), axis=1) / (dph * arm["move_s"])))
    reg_cmp, as_used, angle = None, None, None
    if registration_path is not None:
        reg = REG.read_registration(registration_path)
        for one in sws:
            _check_labelling(one["pm"], reg)
        warn += [f"I2: {b}" for b in REG.refusals(reg)]
        R_AW = np.asarray(reg["T_AW"], float)[:3, :3]                                    # (3, 3)
        as_used = as_used_error(arm["phase"], arm["d_A_m"], sw["phase"], sw["d_W_m"], R_AW)
        if len(sws) > 1:
            each = [as_used_error(arm["phase"], arm["d_A_m"], one["phase"], one["d_W_m"], R_AW) for one in sws]
        angle = rotation_angle_deg(free["R"], R_AW)
        reg_cmp = {"path": reg["path"], "source": reg.get("source", REG.SOURCE_CLOUDS),
                   "rms_m": None if reg["rms_m"] is None else float(reg["rms_m"]), "angle_to_T_AW_deg": angle}
    warn += judge(free, arm["move_s"], peak_speed_m_s, as_used, angle, "scale free")
    warn += judge(unit, arm["move_s"], peak_speed_m_s, name="scale 1")
    if free["rms_m"] > AS_USED_WARN_M:
        warn.append(f"shape residual {free['rms_m'] * 1e3:.2f} mm RMS > {AS_USED_WARN_M * 1e3:g} mm even after the "
                    "free fit: no choice of start frame, scale or rotation makes comp's targets good enough")
    pack = lambda f: {"R": f["R"], "rotvec_rad": f["rotvec"], "angle_deg": f["angle_deg"], "scale": f["scale"],
                      "delta_phase": f["delta"], "delta_s": f["delta"] * arm["move_s"], "rms_m": f["rms_m"],
                      "max_m": f["max_m"], "rms_axis_m": f["rms_axis_m"], "fitted_A_m": f["fitted_A_m"],
                      "residual_m": f["residual_m"]}
    out = {
        "schema": ARM_CHECK_SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "site": site, "phase": arm["phase"], "d_A_arm_m": arm["d_A_m"], "arm_spread_m": arm["spread_m"],
        "phase_W": sw["phase"], "d_W_m": sw["d_W_m"], "mm_per_px": sw["mm_per_px"], "move_s": arm["move_s"],
        "n_excursions": arm["n_excursions"], "arm_runs": arm["runs"], "path_line_spread_m": sv,
        "as_used": as_used, "fit": pack(free), "fit_scale_1": pack(unit), "registration": reg_cmp,
        "peak_speed_m_s": peak_speed_m_s,
        "source": {"pigmotion_csv": os.path.abspath(_as_list(csv_path)[sw.get("grid_export", 0)]),
                   "pigmotion_json": pm["path"], "clips": sw["clips"]},
        "x_sign": pm["x_sign"], "flip_y": pm["flip_y"], "allow_dropped": bool(allow_dropped),
        "settings": {"rest_tol_m": REST_TOL_M, "debounce_s": DEBOUNCE_S, "align_max_s": ALIGN_MAX_S,
                     "delta_max": DELTA_MAX, "as_used_warn_m": AS_USED_WARN_M, "scale_rtol": SCALE_RTOL,
                     "start_offset_warn_m": START_OFFSET_WARN_M, "rotation_warn_deg": ROTATION_WARN_DEG,
                     "delta_step": DELTA_STEP, "span_frac": [SPAN_MIN_FRAC, SPAN_MAX_FRAC]},
        "convention": "as_used: d_A_arm(phase) - R_TAW @ d_W(phase), the headline (None without I2); fit: "
                      "d_A_arm(phase) ~ scale * R @ d_W(phase + delta_phase), shape only; delta > 0: pigMotion's "
                      "start frame is early (its trajectory lags the arm's); delta_s = delta_phase * move_s",
        "warnings": warn,
    }
    if "exports" in sw:
        out["midpoint"] = _midpoint_record(sw)
        if as_used is not None:
            out["as_used_exports"] = [{"csv": e["csv"], "rms_m": a["rms_m"], "max_m": a["max_m"],
                                       "rms_axis_m": a["rms_axis_m"]} for e, a in zip(sw["exports"], each)]
    return out


def arm_check_paths(site: str, out_dir: str) -> tuple[str, str]:
    """The JSON and PNG an arm check writes; refuses if either exists.

    :param site: site name
    :type site: str
    :param out_dir: directory
    :type out_dir: str
    :returns: (json path, png path)
    :rtype: tuple[str, str]
    :raises FileExistsError: either exists
    """
    stem = os.path.join(out_dir, f"{site}_arm_check")
    for p in (stem + ".json", stem + ".png"):
        if os.path.exists(p):
            raise FileExistsError(f"{p} exists; it is never overwritten. Pick another --site label or --out-dir")
    return stem + ".json", stem + ".png"


def write_arm_check(res: dict, out_dir: str) -> str:
    """Write ``<site>_arm_check.json``, created exclusively.

    :param res: compare_with_arm output
    :type res: dict
    :param out_dir: directory (created if missing)
    :type out_dir: str
    :returns: path written
    :rtype: str
    """
    os.makedirs(out_dir, exist_ok=True)
    path, _ = arm_check_paths(res["site"], out_dir)
    with open(path, "x") as fh:
        json.dump(res, fh, indent=1, default=G._json_default)
    return path


def arm_check_figure(res: dict):
    """Per A axis, d_A_arm, comp's as-used R_AW d_W(phase) (with I2) and the free fit's
    s R d_W(phase + delta) over phase (mm); then the norms of the as-used error and the fit residual.

    :param res: compare_with_arm output
    :type res: dict
    :returns: figure (not shown)
    :rtype: matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    ph, f = np.asarray(res["phase"]), res["fit"]
    arm_mm = np.asarray(res["d_A_arm_m"]) * 1e3                                          # (n, 3) mm
    fit_mm = np.asarray(f["fitted_A_m"]) * 1e3                                           # (n, 3) mm
    au = res.get("as_used")
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for i, name in enumerate("xyz"):
        ax[i].plot(ph, arm_mm[:, i], "k", label="arm log")
        if au is not None:
            ax[i].plot(ph, np.asarray(au["predicted_A_m"])[:, i] * 1e3, "C0", label="as used: R_AW d_W(phase)")
        ax[i].plot(ph, fit_mm[:, i], "C1--", label="fit: s R d_W(phase + delta)")
        ax[i].set_ylabel(f"{name}_A (mm)")
    ax[0].legend(loc="best", fontsize=9)
    head = f"as used {au['rms_m'] * 1e3:.2f} mm RMS; " if au is not None else "no I2: as-used error unknown; "
    ax[0].set_title(f"{res['site']}: {head}fit s = {f['scale']:.3f}, delta = {f['delta_s'] * 1e3:.0f} ms, "
                    f"shape RMS {f['rms_m'] * 1e3:.2f} mm", fontsize=10)
    if au is not None:
        ax[3].plot(ph, np.linalg.norm(np.asarray(au["residual_m"]), axis=1) * 1e3, "C0", label="|as-used error|")
    ax[3].plot(ph, np.linalg.norm(np.asarray(f["residual_m"]), axis=1) * 1e3, "C3", label="|fit residual| (shape)")
    ax[3].plot(ph, np.asarray(res["arm_spread_m"]) * 1e3, "C7:", label="arm spread over excursions")
    ax[3].axhline(AS_USED_WARN_M * 1e3, color="C3", lw=0.8, ls=":", label="half a cloud")
    ax[3].set_ylabel("mm")
    ax[3].set_xlabel("excursion phase")
    ax[3].legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def main_arm_check(argv: list[str]) -> int:
    """``targets.py arm-check``: compare_with_arm, its JSON and figure (module docstring).

    :param argv: arguments after ``arm-check``
    :type argv: list[str]
    :returns: exit code
    :rtype: int
    """
    ap = argparse.ArgumentParser(prog="targets.py arm-check", description="H6: pigMotion's d_W against the arm log")
    ap.add_argument("--site", required=True, help="site name; writes <site>_arm_check.json / .png")
    ap.add_argument("--csv", required=True, action="append",
                    help="pigMotion trajectory CSV; repeat for the midpoint of several segmentations")
    ap.add_argument("--json", default=None, action="append",
                    help="pigMotion export JSON, one per --csv in order (default: next to each CSV)")
    ap.add_argument("--registration", default=None,
                    help="I2 registration[_geometry]_<HHMMSS>.json, for the as-used error and the rotation check")
    ap.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    ap.add_argument("--allow-dropped", action="store_true", help="accept dropped frames inside the marked breath")
    a = ap.parse_args(argv)
    from common import config as C, runfile
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})")
    out_dir = a.out_dir or runfile.day_dir(C.SAVE_DIR)
    arm_check_paths(a.site, out_dir)                                     # refuse before any work
    res = compare_with_arm(a.site, a.csv if len(a.csv) > 1 else a.csv[0],
                           a.json if a.json is None or len(a.json) > 1 else a.json[0], a.registration, a.allow_dropped)
    path = write_arm_check(res, out_dir)
    fig = arm_check_figure(res)
    png = os.path.splitext(path)[0] + ".png"
    with open(png, "xb") as fh:
        fig.savefig(fh, format="png")
    plt.close(fig)
    print(f"arm: {res['n_excursions']} excursions over {len(res['arm_runs'])} run(s), move {res['move_s']:.2f} s, "
          f"spread {np.sqrt(np.mean(res['arm_spread_m'] ** 2)) * 1e3:.3f} mm RMS")
    au = res["as_used"]
    if au is not None:
        print(f"AS USED (comp's targets vs the arm): RMS {au['rms_m'] * 1e3:.3f} mm, max {au['max_m'] * 1e3:.3f} mm, "
              f"per axis {np.round(au['rms_axis_m'] * 1e3, 3)} mm (warn > {AS_USED_WARN_M * 1e3:g} mm)")
    else:
        print("AS USED: no --registration, so comp's actual targeting error is NOT measured; the fits below are "
              "shape only")
    if "midpoint" in res:
        print_midpoint(res["midpoint"])
        for i, e in enumerate(res.get("as_used_exports", [])):
            print(f"  export {i} on its own: as used RMS {e['rms_m'] * 1e3:.3f} mm, max {e['max_m'] * 1e3:.3f} mm")
    for name in ("fit", "fit_scale_1"):
        f = res[name]
        print(f"{name:>11}: s = {f['scale']:.4f}, rotation {f['angle_deg']:.2f} deg about "
              f"{np.round(f['rotvec_rad'] / max(np.linalg.norm(f['rotvec_rad']), 1e-12), 3)}, "
              f"delta {f['delta_phase']:+.3f} ({f['delta_s'] * 1e3:+.0f} ms); residual RMS {f['rms_m'] * 1e3:.3f} mm, "
              f"max {f['max_m'] * 1e3:.3f} mm, per axis {np.round(f['rms_axis_m'] * 1e3, 3)} mm")
    if res["registration"]:
        print(f"I2 ({res['registration']['source']}) rotation vs this fit: "
              f"{res['registration']['angle_to_T_AW_deg']:.2f} deg")
    for w in res["warnings"]:
        print(f"WARNING {w}")
    print(f"wrote {path}\nwrote {png}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line (module docstring); a first argument ``arm-check`` runs main_arm_check.

    :param argv: arguments (None: sys.argv)
    :type argv: list[str] or None
    :returns: exit code
    :rtype: int
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["arm-check"]:
        return main_arm_check(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 epilog="targets.py arm-check --help: the H6 comparison with the arm log")
    ap.add_argument("--site", required=True, help="site name; writes <site>_targets.json")
    ap.add_argument("--csv", required=True, action="append",
                    help="pigMotion trajectory CSV; repeat for the midpoint of several segmentations")
    ap.add_argument("--json", default=None, action="append",
                    help="pigMotion export JSON, one per --csv in order (default: next to each CSV)")
    ap.add_argument("--registration", required=True, help="I2 registration[_geometry]_<HHMMSS>.json")
    ap.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    ap.add_argument("--allow-dropped", action="store_true", help="accept dropped frames inside the marked breath")
    ap.add_argument("--home-at-focus", action="store_true",
                    help="no fiducial at the focus: home = the array focus, targets = R_AW d_W (k = 0 clicks unused)")
    a = ap.parse_args(argv)
    from common import config as C, runfile
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})")
    tg = build_targets(a.site, a.csv if len(a.csv) > 1 else a.csv[0], a.registration,
                       a.json if a.json is None or len(a.json) > 1 else a.json[0], a.allow_dropped, a.home_at_focus)
    tg["save_dir"] = C.SAVE_DIR
    if a.out_dir is None:
        a.out_dir = runfile.day_dir(C.SAVE_DIR)
    path = write_targets(tg, a.out_dir)
    ext = np.ptp(tg["target_A_m"], axis=0) * 1e3
    rms = tg["registration_rms_m"]
    print(f"home in A: {np.round(tg['home_A_m'] * 1e3, 3)} mm ({tg['home_source']}); excursion extent x/y/z {np.round(ext, 2)} mm "
          f"over {len(tg['phase'])} phase samples; registration from {tg['registration_source']}"
          + (f", RMS {rms * 1e3:.3f} mm" if rms is not None else " (no clouds: tilt, offset and depth not measured)"))
    for c in tg["source"]["clips"]:
        arm = c["arm_breathing"]
        print(f"  {c['angle_deg']:6.1f} deg: marked breath {c['marked_s']:.2f} s"
              + (f" (arm excursion {arm['move_s']:.2f} s, variation {arm['breath_variation']})" if arm else
                 " (no arm-run file: check it is ONE breath, first inhalation to last exhalation)"))
    if "midpoint" in tg:
        print_midpoint(tg["midpoint"])
    for w in tg["warnings"]:
        print(f"WARNING {w}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
