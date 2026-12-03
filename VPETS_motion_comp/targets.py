"""S2 -> I1: one site's target trajectory in the array frame A, from pigMotion and the registration.

Inputs: the pigMotion export of the site (``name.csv`` + ``name.json``, pigmotion/export.py), the GE
sidecars of its clips (found next to each video, ge_capture.sidecar_path), and the I2 registration
file. Output: the I1 file ``<site>_targets.json`` (DESIGN.md 9), never overwritten.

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
   must equal the I2 file's: the trajectory and T_AW must be in the same W.
3. target_A(k) = T_AW (home_W + d_W(k)); home_A = T_AW home_W.
4. Phase (D8): pigMotion's synced slice k runs from the first inhalation frame (start) to the last
   exhalation frame (end), so phase = k / (L - 1): 0 = leaving rest, 1 = back at rest. That needs
   end frames: without them L is the shortest run from start (session.py ``common_length``) and
   includes the dwell, so a session with ``use_end_frames`` off is refused. pigMotion's fit is
   closed (fusion.py: frame L-1 is frame 0), so target(1) = target(0) = home.

Phase alignment across angles is pigMotion's: every video is aligned at its own start frame and
cropped to the longest marked breath. It is right only if every clip shows the same breath shape
and timing, i.e. the S2 arm path repeats exactly from clip to clip (DESIGN.md D10:
``breathing.imaging_trajectory_no_variation``). Checked per clip, before anything is computed:

* the registration passes ``registration.refusals`` (not mirrored, clouds not collinear);
* no dropped frame (scanner index gap) between a video's start and end frames, since phase is
  k / (L - 1) over frame index; ``allow_dropped`` overrides, recorded in the output;
* every video has its GE sidecar (ge_capture.read_sidecar raises without one). pigMotion would
  import an mp4 without a sidecar; this is the check that refuses it (ge_capture links the mp4 last);
* the arm-run file named in the clip's sidecar (``arm_breathing``, ge_capture.arm_run_breathing),
  when it was readable: not aborted, its recorded probe angle (motion_runs s2 ``--angle``) equal to
  the clip's sidecar angle (refused when it differs or is not recorded), per-breath variation off
  (refused otherwise), and the marked breath's
  duration (scanner clock, start to end frame) within EXCURSION_RTOL of the path's excursion
  ``move_s`` -- a marked span covering two breaths, or a dwell, fails this. Without a readable
  arm-run file the durations are printed and their spread across videos warned above
  EXCURSION_SPREAD_WARN_S, and the output says the variation was not checked.

Run::

    python targets.py --site site1 --csv path/site1.csv --registration save_data/<day>/registration_HHMMSS.json
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import ge_capture as G  # noqa: E402
import registration as REG  # noqa: E402

SCALE_RTOL          = 0.02                                # pigMotion mm columns vs GE sidecar, relative
ANISOTROPY_MAX      = 0.01                                # pixels this far from square refused (fusion assumes square)
CLOSURE_WARN_M      = 0.5e-3                              # m, |target(1) - target(0)| flagged above
EXCURSION_RTOL      = 0.15                                # marked breath vs the arm path's excursion length, relative
EXCURSION_SPREAD_WARN_S = 0.2                             # s, marked-breath durations across videos flagged above
ANGLE_TOL_DEG       = 0.05                                # deg, clip sidecar angle vs the arm run's recorded angle
SCHEMA              = "VPETS_motion_comp/targets/1"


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
        arm = side.get("arm_breathing")
        if arm is not None:
            if arm.get("aborted") is not False:
                refuse.append(f"{name}: its arm run {arm['path']} has aborted = {arm.get('aborted')}")
            ra = arm.get("angle_deg")
            if ra is None:
                refuse.append(f"{name}: its arm run {arm['path']} records no probe angle (motion_runs s2 --angle)")
            elif abs(float(ra) - float(side["angle_deg"])) > ANGLE_TOL_DEG:
                refuse.append(f"{name}: clip angle {side['angle_deg']:g} deg, its arm run {arm['path']} was run "
                              f"for {float(ra):g} deg")
            if arm["breath_variation"]:
                refuse.append(f"{name}: its arm run {arm['path']} had per-breath variation on; S2 needs "
                              "breathing.imaging_trajectory_no_variation")
            if arm.get("move_s") and abs(marked_s - arm["move_s"]) > EXCURSION_RTOL * arm["move_s"]:
                refuse.append(f"{name}: marked breath {marked_s:.2f} s, the arm's excursion is {arm['move_s']:.2f} s: "
                              "start/end should be the first inhalation and last exhalation frame of ONE breath")
        clips.append({"video": v["path"], "sidecar": G.sidecar_path(v["path"]), "angle_deg": v["angle_deg"],
                      "start": a, "end": b, "arm_run": side.get("arm_run"), "arm_breathing": arm,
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


def build_targets(site: str, csv_path: str, registration_path: str, json_path: str | None = None,
                  allow_dropped: bool = False) -> dict:
    """I1 content for one site (module docstring, steps 1-4).

    :param site: site name (file ``<site>_targets.json``)
    :type site: str
    :param csv_path: pigMotion trajectory CSV
    :type csv_path: str
    :param registration_path: I2 file
    :type registration_path: str
    :param json_path: pigMotion export JSON (None: the CSV's name with .json)
    :type json_path: str or None
    :param allow_dropped: accept dropped frames inside the marked breath (check_clips)
    :type allow_dropped: bool
    :returns: I1 dict (numpy arrays inside; write_targets serialises)
    :rtype: dict
    """
    json_path = json_path or os.path.splitext(csv_path)[0] + ".json"
    pm = REG.read_pigmotion(json_path)
    if not pm["use_end_frames"]:
        raise ValueError(f"{json_path}: end frames are off, so the clip is not one excursion (start -> end); "
                         "mark each video's last exhalation frame in pigMotion and re-export")
    reg = REG.read_registration(registration_path)
    bad = REG.refusals(reg)
    if bad:
        raise ValueError(f"{registration_path} refused: " + "; ".join(bad))
    if (pm["x_sign"], pm["flip_y"]) != (reg["W"]["x_sign"], reg["W"]["flip_y"]):
        raise ValueError(f"(x_sign, flip_y) = {(pm['x_sign'], pm['flip_y'])} here but "
                         f"{(reg['W']['x_sign'], reg['W']['flip_y'])} in {registration_path}: relabel to match")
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
    d_W_m = tr["xyz_px"] * mm_px * 1e-3                                                # (L, 3) m
    loc = REG.locate_w(REG.views_at(pm, 0), pm["x_sign"], pm["flip_y"], reg["W"]["axis_offset_mm_applied"])
    home_W_m = loc["p_W_m"]                                                             # (3,) m
    target_W_m = home_W_m[None] + d_W_m                                                  # (L, 3) m
    T = reg["T_AW"]
    target_A_m = REG.apply_T(T, target_W_m)                                              # (L, 3) m
    home_A_m = REG.apply_T(T, home_W_m)                                                  # (3,) m
    gap = float(np.linalg.norm(target_A_m[-1] - target_A_m[0]))
    if gap > CLOSURE_WARN_M:
        warn.append(f"target(1) is {gap * 1e3:.2f} mm from target(0)")
    if (tr["n_views"] == 0).any():
        warn.append(f"{int((tr['n_views'] == 0).sum())} frame(s) seen by no video (bridged by pigMotion)")
    return {
        "schema": SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "site": site,
        "phase": np.arange(L) / (L - 1), "target_A_m": target_A_m, "home_A_m": home_A_m,
        "T_AW": T, "registration_rms_m": float(reg["rms_m"]),
        "source": {"pigmotion_csv": os.path.abspath(csv_path), "pigmotion_json": pm["path"],
                   "registration": reg["path"], "clips": clips},
        "home_W_m": home_W_m, "target_W_m": target_W_m, "frame": tr["frame"], "t_s": tr["t_s"],
        "n_views": tr["n_views"], "mm_per_px": mm_px, "x_sign": pm["x_sign"], "flip_y": pm["flip_y"],
        "home_view_lateral_residual_mm": loc["lateral_residual_mm"], "closure_gap_m": gap,
        "allow_dropped": bool(allow_dropped),
        "phase_convention": "phase = k / (L - 1), k = pigMotion synced slice; 0 = start (first inhalation "
                            "frame, leaving rest), 1 = last exhalation frame (back at rest)",
        "warnings": warn,
    }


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


def main(argv: list[str] | None = None) -> int:
    """Command line (module docstring).

    :param argv: arguments (None: sys.argv)
    :type argv: list[str] or None
    :returns: exit code
    :rtype: int
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True, help="site name; writes <site>_targets.json")
    ap.add_argument("--csv", required=True, help="pigMotion trajectory CSV")
    ap.add_argument("--json", default=None, help="pigMotion export JSON (default: next to the CSV)")
    ap.add_argument("--registration", required=True, help="I2 registration_<HHMMSS>.json")
    ap.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    ap.add_argument("--allow-dropped", action="store_true", help="accept dropped frames inside the marked breath")
    a = ap.parse_args(argv)
    from common import config as C, runfile
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})")
    tg = build_targets(a.site, a.csv, a.registration, a.json, a.allow_dropped)
    tg["save_dir"] = C.SAVE_DIR
    if a.out_dir is None:
        a.out_dir = runfile.day_dir(C.SAVE_DIR)
    path = write_targets(tg, a.out_dir)
    ext = np.ptp(tg["target_A_m"], axis=0) * 1e3
    print(f"home in A: {np.round(tg['home_A_m'] * 1e3, 3)} mm; excursion extent x/y/z {np.round(ext, 2)} mm "
          f"over {len(tg['phase'])} phase samples; registration RMS {tg['registration_rms_m'] * 1e3:.3f} mm")
    for c in tg["source"]["clips"]:
        arm = c["arm_breathing"]
        print(f"  {c['angle_deg']:6.1f} deg: marked breath {c['marked_s']:.2f} s"
              + (f" (arm excursion {arm['move_s']:.2f} s, variation {arm['breath_variation']})" if arm else
                 " (no arm-run file: check it is ONE breath, first inhalation to last exhalation)"))
    for w in tg["warnings"]:
        print(f"WARNING {w}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
