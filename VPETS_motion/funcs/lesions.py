"""The lesion sweep, after the clip is linked: slice positions, pre/post alignment, damage volume,
a static figure and an interactive page.

The probe holds still at one angle while the arm sweeps the phantom at constant speed along one
array axis through the image plane, so successive frames are parallel slices. The same sweep is
recorded before and after the treatments; the lesions (hypoechoic in gel) are pre - post.

Slice positions (``scan_table``). Frame times are the scanner's (frame_times), moved onto the Mac
clock by the link's clock offset and onto the arm log's clock by the closed_utc anchor
(imaging.log_anchor). The phantom position at a frame is the measured arm pose (arm log ``p_m``)
interpolated there. ``disp_mm`` is the phantom's displacement along the signed scan axis; the image
plane is fixed in the array frame, so it then cuts the phantom at ``slice_mm`` = -disp_mm in the
phantom's own coordinates. The anchor's slack (0.5 to 0.9 s on the bench) puts the true arm time
later by up to that, a position error up to slack x speed (1 to 2 mm at 2 mm/s), hence ``align``.

Alignment (``align``). Both stacks' in-sweep frames are resampled linearly in slice position onto a
GRID_STEP_MM grid. The residual shift of post is the one maximising the mean normalised
cross-correlation of slice pairs over +/-SHIFT_SEARCH_MM (block-averaged by NCC_BIN_PX, over an ROI
if given; it should exclude the treated zone), refined by a parabola. True post position = its
table's + shift. 2026-12-06 (pre2 vs post): -0.024 mm.

Damage (``damage_volume``). pre - post block-averaged by BLOCK to about 0.5 mm voxels and smoothed by
SMOOTH_SIGMA_VOX. A lesion (``find_lesion``) is the connected region above a threshold with the most
voxels within LESION_HALF_WIN_MM of a stated probe lateral position. The threshold is a judgement and
the volumes move with it; loss of echogenicity is a proxy for damage. 2026-12-06 at 15 grey levels,
lateral -30 / 0 / +30 / +60 mm: 1.53, 1.39, 1.23, 1.34 cm^3.

Figure and page axes are the array frame with the phantom at the sweep's home: x = -(probe lateral)
(image left is array +x, stated at the bench), y = slice_mm, z = depth - CUBE_DEPTH_MM (+ away from
the array, drawn downward). Lesions are in phantom coordinates, so smear from motion toward +y lies
toward -y.
"""

import csv
import datetime
import json
import math
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

from funcs import imaging

SPEED_WINDOW_S     = 0.1                    # s, half width of the central difference for the table's speed
GRID_STEP_MM       = 0.1                    # mm, common slice grid of the aligned stacks
SHIFT_SEARCH_MM    = 3.0                    # mm, residual shift searched over +/- this
NCC_BIN_PX         = 4                      # px, block mean before the correlation (speed)
MIN_OVERLAP_FRAC   = 0.5                    # a shift must keep this fraction of the grid's slices paired

BLOCK              = (5, 2, 2)              # slices, rows, columns per damage voxel (0.5 x 0.46 x 0.46 mm)
SMOOTH_SIGMA_VOX   = 1.5                    # voxels, Gaussian smoothing of the damage map (~0.7 mm)
DAMAGE_THR         = 15.0                   # grey levels, smoothed pre - post above this is lesion
LESION_HALF_WIN_MM = 12.0                   # mm, probe-lateral half-window a lesion is searched in
DEPTH_WIN_MM       = (60.0, 95.0)           # mm, depth window a lesion is searched in
CUBE_MM            = 10.0                   # mm, prescribed treatment cube side
CUBE_DEPTH_MM      = 75.0                   # mm, imager depth of the cube centre (where the lesions sat on 2026-12-06;
                                            #   the focus was stated as 77.5 mm): array z = 0
COLORS             = ("#ff6b5a", "#4cc9f0", "#b8f25c", "#ffd166", "#c77dff", "#f8f9fa")

VIEW_BLOCK         = 2                      # damage voxels averaged per page voxel (~1 mm)
VIEW_HALF_LAT_MM   = 14.0                   # mm, lateral half-width of a lesion's window on the page
VIEW_Y_MM          = (-30.0, 30.0)          # mm, page window along the sweep
VIEW_DEPTH_MM      = (58.0, 96.0)           # mm, page window in depth
THR_RANGE          = (4.0, 45.0)            # grey levels, slider range
PLOTLY_JS          = "https://cdn.plot.ly/plotly-2.35.2.min.js"


# ---------------------------------------------------------------- slice positions
def scan_table(mp4_path: str, link_dir: str | None = None) -> dict:
    """Per-frame phantom position of a clip linked to a lesion-scan run (module docstring).

    :param mp4_path: the clip's ``<stem>.mp4``
    :type mp4_path: str
    :param link_dir: folder of the clip's link file; None means next to the clip
    :type link_dir: str or None
    :returns: frame, arm_time_s, disp_mm, slice_mm, speed_mm_s, in_sweep (each (n_frame,)); axis_unit,
        mm_per_px (column, row), geometry, offset_s, slack_s, position_uncertainty_mm, slice_spacing_mm
    :rtype: dict
    """
    clip = imaging.read_clip(mp4_path, link_dir)
    run = imaging.read_run(imaging.clip_run_path(clip))
    if run["kind"] != "lesion_scan":
        raise ValueError(f"{mp4_path}: linked to {run['path']}, not a lesion-scan run")
    offset_s = float(clip["link"]["clock"]["offset_s"])
    anchor, slack = imaging.log_anchor(run)
    t = imaging.frame_times(clip) - offset_s - anchor                              # (n,) s, arm-log clock
    ht, p, u = run["host_t_s"], run["p_m"], np.asarray(run["meta"]["axis_unit"], float)
    lin = lambda tq, y: np.interp(tq, ht, y, left=np.nan, right=np.nan)
    d = lin(t, p @ u)                                                              # (n,) m along the sweep
    v = (lin(t + SPEED_WINDOW_S, p @ u) - lin(t - SPEED_WINDOW_S, p @ u)) / (2 * SPEED_WINDOW_S)   # (n,) m/s
    w0, w1 = imaging.sweep_window(ht, p, run["meta"])
    ins = (t >= w0) & (t <= w1) & np.isfinite(d)
    speed = float(run["meta"]["speed_m_s"])
    return {"frame": np.arange(len(t)), "arm_time_s": t, "disp_mm": d * 1e3, "slice_mm": -d * 1e3,
            "speed_mm_s": v * 1e3, "in_sweep": ins, "axis_unit": u.tolist(), "mm_per_px": clip["geometry"]["mm_per_px"],
            "geometry": clip["geometry"], "offset_s": offset_s, "slack_s": slack,
            "position_uncertainty_mm": slack * speed * 1e3,
            "slice_spacing_mm": float(np.nanmean(np.abs(np.diff(d[ins])))) * 1e3, "run": run["path"]}


def write_scan_table(tab: dict, path: str) -> str:
    """One CSV row per frame (frame, arm_time_s, disp_mm, slice_mm, speed_mm_s, in_sweep); never overwrites.

    :param tab: scan_table output
    :type tab: dict
    :param path: .csv to create
    :type path: str
    :rtype: str
    """
    cols = ("frame", "arm_time_s", "disp_mm", "slice_mm", "speed_mm_s", "in_sweep")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(zip(*(tab[c] for c in cols)))
    return path


# ---------------------------------------------------------------- alignment
def load_stack(mp4_path: str, tab: dict) -> dict:
    """In-sweep frames of a clip from its lossless ``<stem>.npz``, sorted by slice position.

    :param mp4_path: the clip's ``<stem>.mp4`` (the mp4 itself is not read)
    :type mp4_path: str
    :param tab: scan_table of the clip
    :type tab: dict
    :returns: frames (n, H, W) uint8, slice_mm (n,) ascending
    :rtype: dict
    """
    with np.load(os.path.splitext(mp4_path)[0] + ".npz") as z:
        allf = z["frames"]                                                         # (n_all, H, W) uint8
    if len(allf) != len(tab["frame"]):
        raise ValueError(f"{mp4_path}: {len(allf)} frames in the npz, {len(tab['frame'])} in the table")
    idx = np.flatnonzero(tab["in_sweep"])
    order = idx[np.argsort(tab["slice_mm"][idx], kind="stable")]
    return {"frames": np.ascontiguousarray(allf[order]), "slice_mm": tab["slice_mm"][order]}


def resample(frames: np.ndarray, pos_mm: np.ndarray, grid_mm: np.ndarray, dtype: type = np.uint8) -> np.ndarray:
    """Frames resampled linearly in slice position onto a grid inside [pos_mm[0], pos_mm[-1]].

    :param frames: frames at pos_mm
    :type frames: np.ndarray (n, H, W)
    :param pos_mm: slice positions, ascending
    :type pos_mm: np.ndarray (n,), mm
    :param grid_mm: target positions
    :type grid_mm: np.ndarray (m,), mm
    :param dtype: np.uint8 (rounded) or np.float32
    :type dtype: type
    :rtype: np.ndarray (m, H, W)
    """
    fi = np.interp(grid_mm, pos_mm, np.arange(len(pos_mm), dtype=float))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(pos_mm) - 2)
    w = (fi - i0).astype(np.float32)
    out = np.empty((len(grid_mm),) + frames.shape[1:], dtype)
    for j in range(len(grid_mm)):
        x = (1 - w[j]) * frames[i0[j]].astype(np.float32) + w[j] * frames[i0[j] + 1].astype(np.float32)
        out[j] = np.clip(np.rint(x), 0, 255) if dtype == np.uint8 else x
    return out


def _features(frames: np.ndarray, roi: tuple | None) -> np.ndarray:
    """ROI crop, NCC_BIN_PX block mean, float32 (n, h, w)."""
    x0, y0, x1, y1 = roi or (0, 0, frames.shape[2], frames.shape[1])
    b = NCC_BIN_PX
    f = frames[:, y0:y1, x0:x1]
    h, w = f.shape[1] // b * b, f.shape[2] // b * b
    return f[:, :h, :w].astype(np.float32).reshape(len(f), h // b, b, w // b, b).mean(axis=(2, 4))


def _normalise(x: np.ndarray) -> np.ndarray:
    """(m, ...) to (m, n_pix) rows of zero mean and unit norm."""
    z = x.reshape(len(x), -1).astype(np.float64)
    z -= z.mean(axis=1, keepdims=True)
    n = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.where(n > 0, n, 1.0)


def _grid(lo: float, hi: float) -> np.ndarray:
    return np.arange(math.ceil(lo / GRID_STEP_MM), math.floor(hi / GRID_STEP_MM) + 1) * GRID_STEP_MM


def estimate_shift(pre: dict, post: dict, roi: tuple | None = None) -> dict:
    """Residual shift of the post stack along the sweep (module docstring, "Alignment"). Speckle
    decorrelates over the elevation beam width, so the correlation peak is about that wide.

    :param pre: load_stack of the pre clip
    :type pre: dict
    :param post: load_stack of the post clip
    :type post: dict
    :param roi: (x0, y0, x1, y1) px, half open; None means the whole frame
    :type roi: tuple or None
    :returns: shift_mm, ncc_opt, ncc_zero, at_edge, shifts_mm (k,), ncc (k,)
    :rtype: dict
    """
    grid = _grid(max(pre["slice_mm"][0], post["slice_mm"][0]), min(pre["slice_mm"][-1], post["slice_mm"][-1]))
    if len(grid) < 3:
        raise ValueError("the two scans share too few positions to align")
    za = _normalise(resample(_features(pre["frames"], roi), pre["slice_mm"], grid, np.float32))
    zb = _normalise(resample(_features(post["frames"], roi), post["slice_mm"], grid, np.float32))
    cc = za @ zb.T                                                                 # (m, m): pre slice j vs post slice i
    K = int(round(SHIFT_SEARCH_MM / GRID_STEP_MM))
    ks, ncc = [], []
    for k in range(-K, K + 1):
        dg = np.diagonal(cc, offset=-k)                                            # pairs (j, j - k)
        if len(dg) >= max(2, MIN_OVERLAP_FRAC * len(grid)):
            ks.append(k), ncc.append(float(dg.mean()))
    ks, ncc = np.array(ks), np.array(ncc)
    b = int(np.argmax(ncc))
    frac = 0.0
    if 0 < b < len(ks) - 1:
        den = ncc[b - 1] - 2 * ncc[b] + ncc[b + 1]
        frac = 0.5 * (ncc[b - 1] - ncc[b + 1]) / den if den < 0 else 0.0
    return {"shift_mm": float((ks[b] + frac) * GRID_STEP_MM), "ncc_opt": float(ncc[b]),
            "ncc_zero": float(ncc[ks == 0][0]) if (ks == 0).any() else float("nan"),
            "at_edge": b in (0, len(ks) - 1), "shifts_mm": ks * GRID_STEP_MM, "ncc": ncc}


def align(pre_mp4: str, post_mp4: str, out_path: str, roi: tuple | None = None, link_dir: str | None = None) -> dict:
    """Tables of both clips, the residual shift, both stacks on one grid and post - pre, written to
    ``out_path`` (.npz: pre, post uint8, diff int16 (m, H, W), grid_mm, mm_per_px, shift_mm, ncc...;
    the keys of the 2026-12-06 files). Never overwrites.

    :param pre_mp4: the pre clip's ``<stem>.mp4``
    :type pre_mp4: str
    :param post_mp4: the post clip's ``<stem>.mp4``
    :type post_mp4: str
    :param out_path: .npz to create
    :type out_path: str
    :param roi: correlation region (x0, y0, x1, y1) px; None means the whole frame
    :type roi: tuple or None
    :param link_dir: folder of both clips' link files; None means next to each clip
    :type link_dir: str or None
    :returns: estimate_shift output plus the tables ("tab_pre", "tab_post"), n_slices, the path
    :rtype: dict
    """
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; never overwritten")
    ta, tb = scan_table(pre_mp4, link_dir), scan_table(post_mp4, link_dir)
    if ta["axis_unit"] != tb["axis_unit"] or not np.allclose(ta["mm_per_px"], tb["mm_per_px"], rtol=1e-3):
        raise ValueError("the two scans differ in axis or mm per pixel")
    pre, post = load_stack(pre_mp4, ta), load_stack(post_mp4, tb)
    est = estimate_shift(pre, post, roi)
    pb = post["slice_mm"] + est["shift_mm"]
    grid = _grid(max(pre["slice_mm"][0], pb[0]), min(pre["slice_mm"][-1], pb[-1]))   # (m,) mm
    a, b = resample(pre["frames"], pre["slice_mm"], grid), resample(post["frames"], pb, grid)   # (m, H, W) uint8
    diff = b.astype(np.int16) - a                                                  # (m, H, W) int16
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "xb") as fh:
        np.savez_compressed(fh, pre=a, post=b, diff=diff, grid_mm=grid, mm_per_px=np.asarray(ta["mm_per_px"]),
                            shift_mm=est["shift_mm"], ncc_opt=est["ncc_opt"], ncc_zero=est["ncc_zero"],
                            shifts_mm=est["shifts_mm"], ncc=est["ncc"], roi=np.asarray(roi or [-1] * 4),
                            meta=json.dumps({"pre": os.path.basename(pre_mp4), "post": os.path.basename(post_mp4),
                                             "created": datetime.datetime.now().astimezone().isoformat(),
                                             "grid": "slice_mm of pre's table; post at its table + shift_mm",
                                             "diff": "post - pre"}))
    return {**est, "tab_pre": ta, "tab_post": tb, "n_slices": len(grid), "path": out_path}


# ---------------------------------------------------------------- damage
def damage_volume(aligned_path: str, geometry: dict) -> dict:
    """Smoothed pre - post on a block-averaged grid, axes in probe mm (module docstring, "Damage").

    :param aligned_path: align output (.npz)
    :type aligned_path: str
    :param geometry: sidecar ``geometry`` of either clip
    :type geometry: dict
    :returns: damage (n_y, n_depth, n_lat) float32 grey levels, y_mm, depth_mm, lat_mm (probe lateral,
        image right positive), voxel_mm3
    :rtype: dict
    """
    with np.load(aligned_path) as z:
        diff, grid = z["diff"], z["grid_mm"]                                       # (n_s, n_r, n_c) int16, (n_s,) mm
    n_s, n_r, n_c = diff.shape
    lat = imaging.pixel_to_probe_mm(geometry, np.c_[np.arange(n_c) + 0.5, np.full(n_c, n_r / 2)])[:, 0]   # (n_c,) mm
    dep = imaging.pixel_to_probe_mm(geometry, np.c_[np.full(n_r, n_c / 2), np.arange(n_r) + 0.5])[:, 1]   # (n_r,) mm
    bs, br, bc = BLOCK
    ms, mr, mc = n_s // bs, n_r // br, n_c // bc
    d = -diff[:ms * bs, :mr * br, :mc * bc].astype(np.float32)                     # pre - post
    d = d.reshape(ms, bs, mr, br, mc, bc).mean((1, 3, 5))                          # (ms, mr, mc)
    y = grid[:ms * bs].reshape(ms, bs).mean(1)
    dep, lat = dep[:mr * br].reshape(mr, br).mean(1), lat[:mc * bc].reshape(mc, bc).mean(1)
    vox = float(abs(np.diff(y).mean() * np.diff(dep).mean() * np.diff(lat).mean()))
    return {"damage": ndi.gaussian_filter(d, SMOOTH_SIGMA_VOX), "y_mm": y, "depth_mm": dep, "lat_mm": lat,
            "voxel_mm3": vox}


def save_damage(vol: dict, path: str) -> None:
    """Write a damage map as a small cache (the aligned stack is large); never overwrites.

    :param vol: damage_volume output
    :type vol: dict
    :param path: .npz to create
    :type path: str
    :rtype: None
    """
    with open(path, "xb") as fh:
        np.savez_compressed(fh, **{k: np.asarray(v) for k, v in vol.items()})


def load_damage(path: str) -> dict:
    """:param path: save_damage output
    :type path: str
    :returns: damage_volume's dict
    :rtype: dict
    """
    with np.load(path) as z:
        return {k: (float(z[k]) if k == "voxel_mm3" else z[k]) for k in ("damage", "y_mm", "depth_mm", "lat_mm", "voxel_mm3")}


def find_lesion(vol: dict, lat_mm: float, thr: float = DAMAGE_THR) -> dict:
    """The connected above-threshold region with the most voxels near a probe lateral position.

    :param vol: damage_volume output
    :type vol: dict
    :param lat_mm: expected probe lateral position of the lesion
    :type lat_mm: float, mm
    :param thr: damage threshold
    :type thr: float, grey levels
    :returns: mask (n_y, n_depth, n_lat) bool, volume_cm3, centre_mm (x, y, z) and extent_mm
        {"x", "y", "z": (lo, hi)} in the array frame (module docstring)
    :rtype: dict
    """
    lab, _ = ndi.label(vol["damage"] > thr)
    win = ((np.abs(vol["lat_mm"] - lat_mm) < LESION_HALF_WIN_MM)[None, None, :]
           & ((vol["depth_mm"] > DEPTH_WIN_MM[0]) & (vol["depth_mm"] < DEPTH_WIN_MM[1]))[None, :, None])
    ids = np.unique(lab[win & (lab > 0)])
    if not ids.size:
        raise ValueError(f"nothing above {thr:g} within {LESION_HALF_WIN_MM:g} mm of lateral {lat_mm:g} mm")
    mask = lab == ids[int(np.argmax([((lab == i) & win).sum() for i in ids]))]
    iy, idp, il = np.nonzero(mask)
    pts = {"x": -vol["lat_mm"][il], "y": vol["y_mm"][iy], "z": vol["depth_mm"][idp] - CUBE_DEPTH_MM}
    return {"mask": mask, "volume_cm3": float(mask.sum() * vol["voxel_mm3"] / 1000.0),
            "centre_mm": tuple(float(v.mean()) for v in pts.values()),
            "extent_mm": {k: (float(v.min()), float(v.max())) for k, v in pts.items()}}


# ---------------------------------------------------------------- static figure
def lesion_figure(vol: dict, lesions: list, title: str) -> plt.Figure:
    """3D lesion voxels with the prescribed cubes, and the maximum projections seen from the array and
    along the sweep; array-frame axes (module docstring).

    :param vol: damage_volume output
    :type vol: dict
    :param lesions: per lesion {"lat_mm" (probe), "name", "label"} plus find_lesion's keys
    :type lesions: list of dict
    :param title: figure title
    :type title: str
    :returns: the figure (not shown, not saved)
    :rtype: matplotlib.figure.Figure
    """
    x, y, z = -vol["lat_mm"][::-1], vol["y_mm"], vol["depth_mm"] - CUBE_DEPTH_MM   # x ascending
    dmg = np.clip(vol["damage"][:, :, ::-1], 0, None)                              # (n_y, n_z, n_x)
    edges = lambda c: np.r_[c - np.diff(c).mean() / 2, c[-1] + np.diff(c).mean() / 2]
    h = CUBE_MM / 2
    xs = [-float(L["lat_mm"]) for L in lesions]
    xlim = (min(xs) - 18.0, max(xs) + 18.0)
    fig = plt.figure(figsize=(17, 9.5), facecolor="#0b0f17")
    ax = fig.add_axes([-0.03, 0.0, 0.74, 0.92], projection="3d", facecolor="#0b0f17")
    for i, L in enumerate(lesions):
        col = COLORS[i % len(COLORS)]
        m = ndi.binary_closing(L["mask"], iterations=1)[:, :, ::-1]                # (n_y, n_z, n_x)
        sl = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in np.nonzero(m))
        sub = m[sl]
        s3 = [k // 2 for k in sub.shape]                                           # 2 x 2 x 2 voxels per drawn cube, for speed
        sub = sub[:2 * s3[0], :2 * s3[1], :2 * s3[2]].reshape(s3[0], 2, s3[1], 2, s3[2], 2).mean((1, 3, 5)) >= 0.5
        cy, cz, cx = (c[s][:2 * k:2] for c, s, k in zip((y, z, x), sl, s3))
        X, Y, Z = np.meshgrid(edges(cx), edges(cy), edges(cz), indexing="ij")
        ax.voxels(X, Y, Z, np.transpose(sub, (2, 0, 1)), facecolors=matplotlib.colors.to_rgba(col, 0.45),
                  edgecolor=(0, 0, 0, 0), shade=True)
        c0 = xs[i]
        for a in (-h, h):
            for b in (-h, h):
                ax.plot([c0 - h, c0 + h], [a, a], [b, b], color="w", lw=1.4)
                ax.plot([c0 + a, c0 + a], [-h, h], [b, b], color="w", lw=1.4)
                ax.plot([c0 + a, c0 + a], [b, b], [-h, h], color="w", lw=1.4)
        top = L["extent_mm"]["z"][0] - (9.0 if i % 2 else 0.0)                     # stagger neighbours' labels
        ax.text(c0, 0, top - 10.5, L["name"], color=col, ha="center", fontsize=13, fontweight="bold")
        ax.text(c0, 0, top - 4.0, L["label"], color="w", ha="center", fontsize=19, fontweight="bold")
    ax.set_xlim(*xlim), ax.set_ylim(-32, 32), ax.set_zlim(21, -31)
    ax.set_box_aspect((xlim[1] - xlim[0], 64, 52))
    for lab, setter in (("array x (mm)", ax.set_xlabel), ("array y, sweep (mm)", ax.set_ylabel),
                        ("array z (mm), + away from the array", ax.set_zlabel)):
        setter(lab, color="0.8")
    ax.tick_params(colors="0.7", labelsize=9)
    ax.view_init(elev=20, azim=-64)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.06, 0.08, 0.12, 1))
    fig.text(0.03, 0.935, title, color="w", fontsize=19, fontweight="bold")
    fig.text(0.03, 0.90, "Voxels: gel that lost echogenicity (sweep after minus before). White boxes: the "
             "prescribed cube.", color="0.75", fontsize=11)
    band = (vol["depth_mm"] > DEPTH_WIN_MM[0]) & (vol["depth_mm"] < DEPTH_WIN_MM[1])
    for k, (img, ext, ylim, ylab, yc, ty, ttl) in enumerate((
            (dmg[:, band, :].max(1), [x[0], x[-1], y[-1], y[0]], (-30, 26), "array y, sweep (mm)", 0.0, 22.5,
             "seen from the array (max over z)"),
            (dmg.max(0), [x[0], x[-1], z[-1], z[0]], (23, -21), "array z (mm)", 0.0, -16.5,
             "seen along the sweep (max over y)"))):
        a = fig.add_axes([0.70, 0.50 - 0.42 * k, 0.28, 0.33])
        a.imshow(img, extent=ext, cmap="inferno", vmin=0, vmax=40, aspect="equal")
        a.set_xlim(*xlim), a.set_ylim(*ylim)
        a.set_title(ttl, color="w", fontsize=11)
        a.set_ylabel(ylab, color="0.8"), a.set_xlabel("array x (mm)", color="0.8")
        a.set_facecolor("k"), a.tick_params(colors="0.7", labelsize=9)
        for i, L in enumerate(lesions):
            a.add_patch(plt.Rectangle((xs[i] - h, yc - h), CUBE_MM, CUBE_MM, fill=False, ec="w", lw=1.1))
            a.text(xs[i], ty, L["label"], color=COLORS[i % len(COLORS)], ha="center", va="center", fontsize=11,
                   fontweight="bold")
    return fig


# ---------------------------------------------------------------- interactive page
PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<script src="__PLOTLY__"></script>
<style>
 body{margin:0;background:#0b0f17;color:#e8eaf0;font-family:-apple-system,Helvetica,Arial,sans-serif}
 #head{padding:14px 22px 4px 22px} h1{font-size:19px;margin:0 0 4px 0} #sub{color:#aab;font-size:13px}
 #bar{padding:8px 22px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
 #thr{width:420px} #val{font-size:17px;font-weight:700;min-width:150px}
 #vols{display:flex;gap:22px;flex-wrap:wrap;font-size:14px} .v b{font-size:16px}
 #wrap{display:flex;width:100vw;height:calc(100vh - 150px)} #plot{flex:1 1 auto;min-width:0;height:100%}
 #side{flex:0 0 340px;border-left:1px solid #1c2330;padding:6px 10px;box-sizing:border-box;display:flex;flex-direction:column}
 #side h2{font-size:14px;margin:6px 0 2px 0} #side p{font-size:12px;color:#aab;margin:2px 0 6px 0;line-height:1.35}
 #path{flex:1 1 auto;min-height:260px} label{color:#aab;font-size:13px}
</style></head><body>
<div id="head"><h1>__TITLE__</h1><div id="sub">Surfaces: where the gel lost echogenicity by more than the threshold.
 White boxes: the prescribed cube. Array frame, phantom at the sweep's home. Drag to rotate, scroll to zoom.
 Volumes count every voxel above the threshold in the lesion's window (not one connected region).</div></div>
<div id="bar"><label for="thr">damage threshold (drop in B-mode grey level, after minus before)</label>
 <input id="thr" type="range" min="__TMIN__" max="__TMAX__" step="0.5" value="__TSTART__"><span id="val"></span>
 <label><input id="boxes" type="checkbox" checked> prescribed cubes</label>
 <label>opacity <input id="op" type="range" min="0.15" max="1" step="0.05" value="0.6" style="width:120px"></label>
 <div id="vols"></div></div>
<div id="wrap"><div id="plot"></div>
 <div id="side"><h2>Phantom motion during one breath</h2>
  <p>Measured by the arm, same axes as the main view; the dot is rest. Lesions are in phantom coordinates,
  so motion toward +y smears a lesion toward -y.</p><div id="path"></div></div></div>
<script>
const D = __DATA__;
const traces = [], isoIdx = [], boxIdx = [];
D.lesions.forEach(L => {
  L.x = []; L.y = []; L.z = [];                       // grid in the order of L.v (y, z, x)
  for (const yy of L.ay) for (const zz of L.az) for (const xx of L.ax) { L.x.push(xx); L.y.push(yy); L.z.push(zz); }
  isoIdx.push(traces.length);
  traces.push({type:'isosurface', x:L.x, y:L.y, z:L.z, value:L.v, isomin:D.thr, isomax:D.thr + 0.01,
    surface:{count:1, fill:1}, caps:{x:{show:false}, y:{show:false}, z:{show:false}}, opacity:0.6, showscale:false,
    colorscale:[[0, L.color], [1, L.color]], name:L.name, hoverinfo:'name',
    lighting:{ambient:0.55, diffuse:0.8, specular:0.25, roughness:0.6}, lightposition:{x:200, y:-300, z:-400}});
  const h = D.cube / 2, e = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
  const o = [0,1,2,3,0,4,5,1,5,6,2,6,7,3,7,4];
  boxIdx.push(traces.length);
  traces.push({type:'scatter3d', mode:'lines', x:o.map(k => L.x0 + h*e[k][0]), y:o.map(k => h*e[k][1]),
    z:o.map(k => h*e[k][2]), line:{color:'#ffffff', width:3}, hoverinfo:'skip', showlegend:false});
  traces.push({type:'scatter3d', mode:'text', x:[L.x0], y:[0], z:[D.zlim[0] + 3], text:['<b>' + L.name + '</b><br>' + L.label],
    textfont:{color:L.color, size:15}, hoverinfo:'skip', showlegend:false});
});
const ax = t => ({title:{text:t, font:{color:'#aab'}}, color:'#889', gridcolor:'rgba(255,255,255,0.08)',
  backgroundcolor:'#0f141d', showbackground:true, zerolinecolor:'rgba(255,255,255,0.15)'});
const cam = {eye:{x:-0.55, y:-1.9, z:0.75}, up:{x:0, y:0, z:1}};
Plotly.newPlot('plot', traces, {paper_bgcolor:'#0b0f17', margin:{l:0, r:0, t:0, b:0}, showlegend:false,
  scene:{xaxis:Object.assign(ax('array x (mm)'), {range:D.xlim}), yaxis:Object.assign(ax('array y (mm)'), {range:D.ylim}),
    zaxis:Object.assign(ax('array z (mm), + away from the array'), {range:[D.zlim[1], D.zlim[0]]}), aspectmode:'data',
    camera:cam}}, {responsive:true, displaylogo:false});
if (D.path) {
  const P = D.path, m = Math.max(...P.x.map(Math.abs), ...P.y.map(Math.abs), ...P.z.map(Math.abs)) + 1.5;
  const pax = t => Object.assign(ax(t), {range:[-m, m], nticks:5});
  Plotly.newPlot('path', [
    {type:'scatter3d', mode:'lines', x:P.x, y:P.y, z:P.z, line:{color:P.t, colorscale:'Viridis', width:6}, hoverinfo:'skip'},
    {type:'scatter3d', mode:'markers', x:[0], y:[0], z:[0], marker:{color:'#ffffff', size:5}, hoverinfo:'skip'}],
    {paper_bgcolor:'#0b0f17', margin:{l:0, r:0, t:0, b:0}, showlegend:false,
     scene:{xaxis:pax('x'), yaxis:pax('y'), zaxis:Object.assign(pax('z'), {range:[m, -m]}), aspectmode:'cube', camera:cam}},
    {responsive:true, displaylogo:false, displayModeBar:false});
  document.getElementById('plot').on('plotly_relayout', ev => {          // keep the side view turned with the main one
    const c = ev['scene.camera']; if (c) Plotly.relayout('path', {'scene.camera.eye':c.eye, 'scene.camera.up':c.up}); });
} else { document.getElementById('side').style.display = 'none'; }
function setThr(t) {
  document.getElementById('val').textContent = t.toFixed(1) + ' grey levels';
  document.getElementById('vols').innerHTML = D.lesions.map(L => {
    let n = 0; for (const v of L.v) if (v > t) n++;
    return '<span class="v" style="color:' + L.color + '">' + L.name.replace(/<br>/g, ' ') + ': <b>'
      + (n * D.voxel_mm3 / 1000).toFixed(2) + ' cm&sup3;</b></span>'; }).join('');
  Plotly.restyle('plot', {isomin:t, isomax:t + 0.01}, isoIdx);
}
document.getElementById('thr').addEventListener('input', e => setThr(parseFloat(e.target.value)));
document.getElementById('boxes').addEventListener('change', e => Plotly.restyle('plot', {visible:e.target.checked}, boxIdx));
document.getElementById('op').addEventListener('input', e => Plotly.restyle('plot', {opacity:parseFloat(e.target.value)}, isoIdx));
setThr(D.thr);
</script></body></html>
"""


def write_viewer(vol: dict, lesions: list, path: str, title: str, thr: float = DAMAGE_THR,
                 breath_mm: np.ndarray | None = None) -> str:
    """One self-contained HTML page (plotly.js from its CDN, the data inside): per lesion an isosurface
    of the damage in a window around its lateral position, a threshold slider with per-window volumes,
    and, given breath_mm, the phantom's breath in a side pane. Never overwrites.

    :param vol: damage_volume output
    :type vol: dict
    :param lesions: per lesion {"lat_mm" (probe), "name", "label"}
    :type lesions: list of dict
    :param path: .html to create
    :type path: str
    :param title: page heading
    :type title: str
    :param thr: starting threshold
    :type thr: float, grey levels
    :param breath_mm: phantom displacement over one breath in the array frame, e.g.
        targets.arm_displacement()["d_mm"]; None hides the side pane
    :type breath_mm: np.ndarray (n, 3), mm, or None
    :rtype: str
    """
    b = VIEW_BLOCK
    d = vol["damage"]
    n = [s // b * b for s in d.shape]
    d = d[:n[0], :n[1], :n[2]].reshape(n[0] // b, b, n[1] // b, b, n[2] // b, b).mean((1, 3, 5))   # (ny, nz, nx)
    y, dep, lat = (c[:m].reshape(m // b, b).mean(1) for c, m in zip((vol["y_mm"], vol["depth_mm"], vol["lat_mm"]), n))
    my = (y >= VIEW_Y_MM[0]) & (y <= VIEW_Y_MM[1])
    md = (dep >= VIEW_DEPTH_MM[0]) & (dep <= VIEW_DEPTH_MM[1])
    out = []
    for i, L in enumerate(lesions):
        ml = np.abs(lat - L["lat_mm"]) <= VIEW_HALF_LAT_MM
        out.append({"name": L["name"].replace("\n", "<br>"), "label": L["label"], "color": COLORS[i % len(COLORS)],
                    "x0": -float(L["lat_mm"]), "ay": np.round(y[my], 2).tolist(),
                    "az": np.round(dep[md] - CUBE_DEPTH_MM, 2).tolist(), "ax": np.round(-lat[ml], 2).tolist(),
                    "v": np.round(d[np.ix_(my, md, ml)].ravel().astype(float), 1).tolist()})   # C order: y, z, x
    xs = [o["x0"] for o in out]
    data = {"lesions": out, "thr": float(thr), "cube": CUBE_MM, "voxel_mm3": float(vol["voxel_mm3"] * b ** 3),
            "xlim": [min(xs) - VIEW_HALF_LAT_MM - 2, max(xs) + VIEW_HALF_LAT_MM + 2], "ylim": list(VIEW_Y_MM),
            "zlim": [VIEW_DEPTH_MM[0] - CUBE_DEPTH_MM, VIEW_DEPTH_MM[1] - CUBE_DEPTH_MM], "path": None}
    if breath_mm is not None:
        q = np.asarray(breath_mm, float)
        data["path"] = {**{k: np.round(q[:, i], 3).tolist() for i, k in enumerate("xyz")},
                        "t": np.linspace(0, 1, len(q)).round(3).tolist()}
    page = PAGE
    for k, v in (("__TITLE__", title), ("__PLOTLY__", PLOTLY_JS), ("__TMIN__", f"{THR_RANGE[0]:g}"),
                 ("__TMAX__", f"{THR_RANGE[1]:g}"), ("__TSTART__", f"{thr:g}"), ("__DATA__", json.dumps(data))):
        page = page.replace(k, v)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x") as fh:
        fh.write(page)
    return path
