"""Compensation targets from pigMotion: the fiducial's motion over one breath, in the array frame.

pigMotion fuses one clip per probe angle into a displacement d_W(k) from the fiducial's position at
k = 0, in pixels, in its world W: z = depth, the lateral axis of the clip at angle theta is
(cos theta, s sin theta) with s = -1 when flip-y is on, and lateral is measured toward the image side
labelled +x (pigmotion/fusion.py, session.py). With the probe geometry as stated at the bench
(X_POSITIVE, FLIP_Y: the depth axis on array z, the probe rotating about it, at 0 deg the +x-labelled
side along array +x, at 90 deg along array -y when FLIP_Y) W and the array frame A share their axes,
so the rotation is the identity and target_A(phase) = d_W(phase) x mm per pixel, with home at the
array focus (0, 0, 0). FOCUS_DEPTH_MM only fixes where the focus sits on the image; it is recorded,
and in ``T_AW`` (translation 0, 0, -depth), but does not enter the displacement. Nothing measures a
tilted or off-axis holder, a wrong depth, or a misstated rotation sense; a session labelled other than
X_POSITIVE / FLIP_Y is refused.

Phase = k / (L - 1): pigMotion's synced slice runs from each clip's first inhalation frame (start) to
its last exhalation frame (end), so phase 0 is leaving rest and 1 is back at rest. That needs end
frames; a session without them is refused. pigMotion aligns every clip at its start frame, which is
right only if every clip shows the same breath, so each clip is checked against its linked arm run:
not aborted, same probe angle, no per-breath variation, the marked breath within EXCURSION_RTOL of the
path's excursion, and no dropped frame inside the marked breath.

Several segmentations of the same clips are averaged ("midpoint"): each export on its own grid
k / (L - 1), resampled linearly onto the longest export's grid, plain mean. The spread is the RMS over
phase and exports of each export's distance from the mean.

Against the arm (``arm_check``). The arm log's phantom point, split into breaths and averaged
(``arm_displacement``), minus target_A at the same phase, with no shift and no scale: the error the
compensated arm makes on this path (the "as-used" error). On 2026-12-06 the midpoint of two
segmentations gave 1.594 mm RMS, 3.021 mm max, mostly x under-measured.
"""

import csv
import datetime
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from funcs import imaging

X_POSITIVE      = "left"                 # image side labelled +x in pigMotion = array +x at 0 deg (stated 2026-12-06)
FLIP_Y          = True                   # at 90 deg the +x side points along array -y (stated 2026-12-06)
FOCUS_DEPTH_MM  = 77.5                   # mm, array focus below the probe face on its axis (stated, not measured)

ANISOTROPY_MAX  = 0.01                   # pigMotion fuses assuming square pixels
EXCURSION_RTOL  = 0.25                   # marked breath vs the arm's excursion; eye-marked start/end come out 5-16 % short
N_PHASE         = 201                    # phase samples of the arm's mean breath
ALIGN_MAX_S     = 0.05                   # s, re-timing of each arm breath against the mean, +/-
ALIGN_STEP_S    = 0.5e-3                 # s, its search step
AS_USED_WARN_MM = 1.0                    # mm RMS, half a 2 mm cloud: past it a centred cloud misses its tissue


def read_pigmotion(json_path: str) -> dict:
    """A pigMotion export JSON (or saved session), reduced to what targets need.

    :param json_path: ``name.json`` from pigMotion's export
    :type json_path: str
    :returns: path, x_positive, flip_y, use_end_frames, videos [{path, angle_deg, start, end}]
    :rtype: dict
    """
    with open(json_path) as fh:
        d = json.load(fh)
    s = d.get("session", d)
    base = os.path.dirname(os.path.abspath(json_path))
    vids = []
    for v in s["videos"]:
        p = v["path"]
        if not os.path.exists(p) and v.get("relpath"):
            p = os.path.normpath(os.path.join(base, v["relpath"]))
        vids.append({"path": p, "angle_deg": float(v["angle_deg"]), "start": v.get("start"), "end": v.get("end")})
    return {"path": os.path.abspath(json_path), "x_positive": s.get("x_positive"), "flip_y": bool(s.get("flip_y")),
            "use_end_frames": bool(s.get("use_end_frames")), "videos": vids}


def displacement(csv_path: str, json_path: str | None = None, link_dir: str | None = None) -> dict:
    """One pigMotion export's displacement in the array frame, with every per-clip check (module
    docstring) applied; raises listing every refusal.

    :param csv_path: pigMotion trajectory CSV
    :type csv_path: str
    :param json_path: its export JSON; None means the CSV's name with .json
    :type json_path: str or None
    :param link_dir: folder of the clips' link files; None means next to each clip
    :type link_dir: str or None
    :returns: phase (L,), d_mm (L, 3) mm, mm_per_px, runs (sorted arm-run paths), videos (sorted),
        clips [{video, angle_deg, marked_s, run}]
    :rtype: dict
    """
    pm = read_pigmotion(json_path or os.path.splitext(csv_path)[0] + ".json")
    bad = []
    if (pm["x_positive"], pm["flip_y"]) != (X_POSITIVE, FLIP_Y):
        bad.append(f"labelled +x {pm['x_positive']}, flip_y {pm['flip_y']}; the stated bench is +x {X_POSITIVE}, "
                   f"flip_y {FLIP_Y}: relabel in pigMotion")
    if not pm["use_end_frames"]:
        bad.append("end frames are off: mark each clip's last exhalation frame and re-export")
    with open(csv_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    frame = np.array([int(r["frame"]) for r in rows])
    xyz_px = np.array([[float(r[k]) if r[k] != "" else np.nan for k in ("x_px", "y_px", "z_px")] for r in rows])  # (L, 3)
    if len(frame) < 2 or not np.array_equal(frame, np.arange(len(frame))) or not np.isfinite(xyz_px).all():
        bad.append(f"{csv_path}: frames must be 0..L-1 with no empty cell")
    clips, runs, geo = [], set(), None
    for v in pm["videos"]:
        c = imaging.read_clip(v["path"], link_dir)
        name = os.path.basename(v["path"])
        g = c["geometry"]
        if geo is None:
            geo = g
        elif g["image_size_px"] != geo["image_size_px"] or not all(
                np.allclose(g[k], geo[k], rtol=1e-6, atol=1e-12) for k in ("origin_m", "dir1_m", "dir2_m")):
            bad.append(f"{name}: depth, width or image size differs from the other clips")
        a, b = v["start"], v["end"]
        idx = np.asarray(c["timestamps"]["scanner_index"])
        ts = np.asarray(c["timestamps"]["scanner_time_s"], float)
        if a is None or b is None or not 0 <= a <= b < len(idx):
            bad.append(f"{name}: start/end {a}/{b} outside its {len(idx)} frames")
            continue
        if np.any(np.diff(idx[a:b + 1]) > 1):
            bad.append(f"{name}: dropped frames between start {a} and end {b} (phase is over frame index)")
        marked_s, run = float(ts[b] - ts[a]), None
        if c["link"] is None:
            bad.append(f"{name}: not linked to its arm run")
        else:
            run = imaging.read_run(imaging.clip_run_path(c))
            meta = run["meta"]
            if run["aborted"] is not False or run["kind"] != "resp" or meta.get("breath_variation", True):
                bad.append(f"{name}: its run {run['path']} is aborted, not a breathing run, or has per-breath variation")
            if run["angle_deg"] is None or abs(run["angle_deg"] - c["angle_deg"]) > imaging.ANGLE_TOL_DEG:
                bad.append(f"{name}: clip angle {c['angle_deg']:g}, its run's {run['angle_deg']}")
            if abs(marked_s - meta["move_s"]) > EXCURSION_RTOL * meta["move_s"]:
                bad.append(f"{name}: marked breath {marked_s:.2f} s, the arm's excursion {meta['move_s']:.2f} s")
            runs.add(run["path"])
        clips.append({"video": c["mp4"], "angle_deg": c["angle_deg"], "marked_s": marked_s,
                      "run": None if run is None else run["path"]})
    if geo is not None and geo["pixel_anisotropy"] > ANISOTROPY_MAX:
        bad.append(f"pixels {geo['pixel_anisotropy']:.2%} from square")
    if bad:
        raise ValueError(f"{csv_path} refused:\n  " + "\n  ".join(bad))
    mm_px = float(geo["mm_per_px_mean"])
    return {"csv": os.path.abspath(csv_path), "json": pm["path"], "phase": np.arange(len(frame)) / (len(frame) - 1),
            "d_mm": xyz_px * mm_px, "mm_per_px": mm_px, "runs": sorted(runs),
            "videos": sorted(os.path.realpath(c["video"]) for c in clips), "clips": clips}


def midpoint(exports: list) -> dict:
    """The mean of several exports of the same clips (module docstring); one export is returned as is.

    :param exports: displacement outputs
    :type exports: list of dict
    :returns: as displacement, on the longest export's grid, plus spread_rms_mm, spread_max_mm and
        each_mm (n, L, 3) the exports resampled
    :rtype: dict
    """
    if any(e["videos"] != exports[0]["videos"] for e in exports):
        raise ValueError("exports used different clips: " + "; ".join(e["csv"] for e in exports))
    out = dict(max(exports, key=lambda e: len(e["phase"])))
    D = np.stack([np.stack([np.interp(out["phase"], e["phase"], e["d_mm"][:, i]) for i in range(3)], 1)
                  for e in exports])                                               # (n, L, 3) mm
    dev = np.linalg.norm(D - D.mean(0), axis=2)                                    # (n, L) mm
    out.update(d_mm=D.mean(0), each_mm=D, spread_rms_mm=float(np.sqrt(np.mean(dev ** 2))),
               spread_max_mm=float(dev.max()), csv=[e["csv"] for e in exports], json=[e["json"] for e in exports])
    return out


def build_targets(site: str, csv_paths: list, link_dir: str | None = None) -> dict:
    """Targets of one site from one or more pigMotion exports (JSON next to each CSV), home at the focus.

    :param site: site name; the file is ``<site>_targets.json``
    :type site: str
    :param csv_paths: pigMotion CSVs of the same clips (several: their midpoint)
    :type csv_paths: list of str
    :param link_dir: folder of the clips' link files; None means next to each clip
    :type link_dir: str or None
    :returns: site, phase (L,), target_A_m (L, 3) m, home_A_m (3,) m, T_AW (4, 4), the stated geometry,
        sources and the midpoint spread; plus "disp" (the midpoint output, not written)
    :rtype: dict
    """
    disp = midpoint([displacement(p, None, link_dir) for p in csv_paths])
    T = np.eye(4)
    T[2, 3] = -FOCUS_DEPTH_MM * 1e-3
    return {"schema": "VPETS_motion/targets/1", "created": datetime.datetime.now().astimezone().isoformat(),
            "site": site, "phase": disp["phase"], "target_A_m": disp["d_mm"] * 1e-3, "home_A_m": np.zeros(3),
            "home_source": "array_focus", "T_AW": T, "registration_source": "stated geometry",
            "stated": {"x_positive": X_POSITIVE, "flip_y": FLIP_Y, "focus_depth_mm": FOCUS_DEPTH_MM},
            "mm_per_px": disp["mm_per_px"], "pigmotion_csv": disp["csv"], "pigmotion_json": disp["json"],
            "clips": disp["clips"], "spread_rms_mm": disp.get("spread_rms_mm"),
            "spread_max_mm": disp.get("spread_max_mm"),
            "phase_convention": "phase = k / (L - 1); 0 = first inhalation frame, 1 = last exhalation frame",
            "disp": disp}


def _json(o: object) -> object:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def write_json(d: dict, path: str) -> str:
    """Write a result dict as JSON, numpy arrays as lists, without its in-memory "disp" / "arm"
    entries; never overwrites.

    :param d: build_targets or arm_check output
    :type d: dict
    :param path: file to create
    :type path: str
    :rtype: str
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x") as fh:
        json.dump({k: v for k, v in d.items() if k not in ("disp", "arm")}, fh, indent=1, default=_json)
    return path


def _resample(t_s: np.ndarray, d_m: np.ndarray, t0_s: float, move_s: float, phase: np.ndarray) -> np.ndarray:
    """d at host times t0_s + phase * move_s, linear; (n_phase, 3)."""
    tq = t0_s + phase * move_s
    return np.stack([np.interp(tq, t_s, d_m[:, i]) for i in range(3)], axis=1)


def arm_displacement(run_paths: list) -> dict:
    """The arm log's phantom displacement over one breath, averaged over every breath of every run.

    Breaths are placed by imaging.arm_excursions, whose threshold crossings jitter by a few ms with
    pose noise (about 0.1 mm at peak speed); each is then re-timed within +/-ALIGN_MAX_S to best match
    the mean, the shifts' mean removed, and the mean taken again.

    :param run_paths: breathing arm-run files of one path (same move_s)
    :type run_paths: list of str
    :returns: phase (N_PHASE,), d_mm (N_PHASE, 3) mm, spread_mm (N_PHASE,) mm RMS of single breaths
        about the mean, move_s, n_breaths
    :rtype: dict
    """
    runs = [imaging.read_run(p) for p in run_paths]
    move = {float(r["meta"]["move_s"]) for r in runs}
    if len(move) != 1:
        raise ValueError(f"runs with different excursion lengths {sorted(move)} s")
    move_s = move.pop()
    exc = []                                                                       # (t_s, d_m, t0_s) per breath
    for r in runs:
        ex = imaging.arm_excursions(r["host_t_s"], r["p_m"], move_s)
        if r["meta"].get("cycles") is not None and len(ex["window_s"]) != int(r["meta"]["cycles"]):
            raise ValueError(f"{r['path']}: {len(ex['window_s'])} breaths in the log, the path has {r['meta']['cycles']}")
        exc += [(r["host_t_s"], r["p_m"] - ex["home_m"], float(w[0])) for w in ex["window_s"]]
    phase = np.linspace(0.0, 1.0, N_PHASE)
    mean = np.mean([_resample(t, d, t0, move_s, phase) for t, d, t0 in exc], axis=0)   # (N_PHASE, 3) m
    shifts = np.arange(-ALIGN_MAX_S, ALIGN_MAX_S + 0.5 * ALIGN_STEP_S, ALIGN_STEP_S)
    u = np.array([shifts[np.argmin([np.sum((_resample(t, d, t0 + s, move_s, phase) - mean) ** 2) for s in shifts])]
                  for t, d, t0 in exc])                                           # (n_breath,) s
    u -= u.mean()
    each = np.array([_resample(t, d, t0 + s, move_s, phase) for (t, d, t0), s in zip(exc, u)])   # (n, N_PHASE, 3) m
    mean = each.mean(0)
    return {"phase": phase, "d_mm": mean * 1e3, "move_s": move_s, "n_breaths": len(each),
            "spread_mm": np.sqrt(np.mean(np.linalg.norm(each - mean, axis=2) ** 2, axis=0)) * 1e3}


def arm_check(tg: dict) -> dict:
    """The as-used error of a targets dict against the arm runs its clips are linked to: arm
    displacement minus target_A - home_A at the same phase, no shift, no scale (module docstring).

    :param tg: build_targets output (its "disp" is used for the runs and each export)
    :type tg: dict
    :returns: site, phase (N_PHASE,), arm_mm and used_mm (N_PHASE, 3) mm, error_mm (N_PHASE, 3) mm,
        rms_mm, max_mm, rms_axis_mm (3,), per-export rms/max, n_breaths, runs, warnings; "arm" (the
        arm_displacement output, not written)
    :rtype: dict
    """
    arm = arm_displacement(tg["disp"]["runs"])
    used = lambda ph, d: np.stack([np.interp(arm["phase"], ph, d[:, i], left=0, right=0) for i in range(3)], 1)
    rel = (np.asarray(tg["target_A_m"]) - np.asarray(tg["home_A_m"])) * 1e3       # (L, 3) mm
    pred = used(tg["phase"], rel)                                                  # (N_PHASE, 3) mm
    err = arm["d_mm"] - pred
    norm = np.linalg.norm(err, axis=1)
    each = [used(tg["phase"], e) for e in tg["disp"].get("each_mm", [])]
    out = {"schema": "VPETS_motion/arm_check/1", "created": datetime.datetime.now().astimezone().isoformat(),
           "site": tg["site"], "phase": arm["phase"], "arm_mm": arm["d_mm"], "used_mm": pred, "error_mm": err,
           "rms_mm": float(np.sqrt(np.mean(norm ** 2))), "max_mm": float(norm.max()),
           "rms_axis_mm": np.sqrt(np.mean(err ** 2, axis=0)), "arm_spread_mm": arm["spread_mm"],
           "exports": [{"csv": c, "rms_mm": float(np.sqrt(np.mean(np.sum((arm["d_mm"] - e) ** 2, 1)))),
                        "max_mm": float(np.linalg.norm(arm["d_mm"] - e, axis=1).max())}
                       for c, e in zip(tg["disp"]["csv"] if each else [], each)],
           "n_breaths": arm["n_breaths"], "move_s": arm["move_s"], "runs": tg["disp"]["runs"], "arm": arm,
           "warnings": []}
    if out["rms_mm"] > AS_USED_WARN_MM:
        out["warnings"].append(f"as-used error {out['rms_mm']:.2f} mm RMS > {AS_USED_WARN_MM:g} mm (half a cloud)")
    return out


def arm_check_figure(chk: dict) -> plt.Figure:
    """Per array axis the arm's displacement and the targets as used, then the error's norm.

    :param chk: arm_check output
    :type chk: dict
    :returns: the figure (not shown)
    :rtype: matplotlib.figure.Figure
    """
    ph = chk["phase"]
    fig, ax = plt.subplots(4, 1, figsize=(8, 9), sharex=True)
    for i, name in enumerate("xyz"):
        ax[i].plot(ph, chk["arm_mm"][:, i], "k", label="arm log")
        ax[i].plot(ph, chk["used_mm"][:, i], "C0", label="targets as used")
        ax[i].set_ylabel(f"array {name} (mm)")
    ax[0].legend(fontsize=9)
    ax[0].set_title(f"{chk['site']}: as used {chk['rms_mm']:.2f} mm RMS, max {chk['max_mm']:.2f} mm "
                    f"({chk['n_breaths']} arm breaths)", fontsize=10)
    ax[3].plot(ph, np.linalg.norm(chk["error_mm"], axis=1), "C3", label="|arm - targets|")
    ax[3].plot(ph, chk["arm_spread_mm"], "C7:", label="arm spread over breaths")
    ax[3].axhline(AS_USED_WARN_MM, color="C3", lw=0.8, ls=":", label="half a cloud")
    ax[3].set_ylabel("mm")
    ax[3].set_xlabel("breath phase")
    ax[3].legend(fontsize=9)
    fig.tight_layout()
    return fig
