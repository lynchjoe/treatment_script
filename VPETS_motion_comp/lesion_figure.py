"""Lesions from a pre / post lesion scan: damage volume, per-lesion clouds and one summary figure.

Input is the ``.aligned.npz`` of ``lesion_scan.py align`` (pre and post B-mode stacks on one slice
grid, and post - pre) and the post clip's GE sidecar (probe geometry). Histotripsy lesions in the
gel are hypoechoic, so the damage map is pre - post: block-averaged to about 0.5 mm voxels, then
Gaussian-smoothed. A lesion is the connected region above DAMAGE_THR nearest a stated lateral
position; DAMAGE_THR is a judgement, and the volumes move with it (the extents along the motion
axis are robust to it in the projections). Loss of echogenicity is a proxy for damage, not the
gross morphology.

Coordinates: lateral and depth are the probe's (ge_capture.pixel_to_probe_mm; lateral is image-right
positive), the third axis is the scan table's slice_in_phantom_mm (lesion_scan.py). The prescribed
cube is drawn at each stated lateral position, 0 on the scan axis and FOCUS_DEPTH_MM.

    ~/.venvs/vpets_in_vitro/bin/python lesion_figure.py ALIGNED.npz POST.ge.json --out FIG.png \\
        --lesion -30 "Uncompensated" "119 s" --lesion 0 "Compensated" "253 s"
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

import ge_capture

BLOCK               = (5, 2, 2)                           # slices, rows, columns averaged per voxel (0.5 x 0.46 x 0.46 mm)
SMOOTH_SIGMA_VOX    = 1.5                                 # voxels, Gaussian smoothing of the damage map (~0.7 mm)
DAMAGE_THR          = 15.0                                # grey levels, smoothed pre - post above this is "lesion"
LESION_HALF_WIN_MM  = 12.0                                # mm, lateral half-window a lesion is searched in
DEPTH_WIN_MM        = (60.0, 95.0)                        # mm, depth window a lesion is searched in
FOCUS_DEPTH_MM      = 77.5                                # mm, array focus depth on the imager (stated at the bench, 2026-12-06)
CUBE_MM             = 10.0                                # mm, prescribed treatment cube side
RENDER_BLOCK        = 2                                   # voxels merged per rendered cube
COLORS              = ("#ff6b5a", "#4cc9f0", "#b8f25c", "#ffd166", "#c77dff", "#f8f9fa")
BG                  = "#0b0f17"                           # figure background


def damage_volume(aligned_path: str, sidecar_path: str) -> dict:
    """Smoothed pre - post on a block-averaged grid, with its axes in mm.

    :param aligned_path: ``lesion_scan.py align`` output (.aligned.npz)
    :type aligned_path: str
    :param sidecar_path: GE sidecar (.ge.json) of either clip (probe geometry)
    :type sidecar_path: str
    :returns: {"damage" (n_y, n_depth, n_lat) float32 grey levels, "y_mm" (n_y,), "depth_mm"
        (n_depth,), "lat_mm" (n_lat,), "voxel_mm3"}
    :rtype: dict
    """
    with np.load(aligned_path, allow_pickle=False) as z:
        diff, grid = z["diff"], z["grid_mm"]              # (n_slice, n_row, n_col) int16, (n_slice,) mm
    with open(sidecar_path) as f:
        geo = json.load(f)["geometry"]
    n_s, n_r, n_c = diff.shape
    lat = ge_capture.pixel_to_probe_mm(geo, np.c_[np.arange(n_c) + 0.5, np.full(n_c, n_r / 2)])[:, 0]   # (n_col,) mm
    dep = ge_capture.pixel_to_probe_mm(geo, np.c_[np.full(n_r, n_c / 2), np.arange(n_r) + 0.5])[:, 1]   # (n_row,) mm
    bs, br, bc = BLOCK
    ms, mr, mc = n_s // bs, n_r // br, n_c // bc
    d = -diff[:ms * bs, :mr * br, :mc * bc].astype(np.float32)                                # pre - post
    d = d.reshape(ms, bs, mr, br, mc, bc).mean((1, 3, 5))                                     # (ms, mr, mc)
    y = grid[:ms * bs].reshape(ms, bs).mean(1)
    dep, lat = dep[:mr * br].reshape(mr, br).mean(1), lat[:mc * bc].reshape(mc, bc).mean(1)
    vox = float(abs(np.diff(y).mean() * np.diff(dep).mean() * np.diff(lat).mean()))
    return {"damage": ndi.gaussian_filter(d, SMOOTH_SIGMA_VOX), "y_mm": y, "depth_mm": dep, "lat_mm": lat,
            "voxel_mm3": vox}


def find_lesion(vol: dict, lat_mm: float, thr: float = DAMAGE_THR) -> dict:
    """The connected above-threshold region with the most voxels near a lateral position.

    :param vol: damage_volume output
    :type vol: dict
    :param lat_mm: expected lateral position of the lesion, mm
    :type lat_mm: float
    :param thr: damage threshold, grey levels
    :type thr: float
    :returns: {"mask" (n_y, n_depth, n_lat) bool, "volume_cm3", "centre_mm" (lat, y, depth),
        "extent_mm" {"lat", "y", "depth": (lo, hi)}}
    :rtype: dict
    :raises ValueError: nothing above threshold in the window
    """
    lab, _ = ndi.label(vol["damage"] > thr)
    win = (np.abs(vol["lat_mm"] - lat_mm) < LESION_HALF_WIN_MM)[None, None, :] & \
          ((vol["depth_mm"] > DEPTH_WIN_MM[0]) & (vol["depth_mm"] < DEPTH_WIN_MM[1]))[None, :, None]
    ids = np.unique(lab[win & (lab > 0)])
    if not ids.size:
        raise ValueError(f"no region above {thr:g} within {LESION_HALF_WIN_MM:g} mm of lateral {lat_mm:g} mm")
    mask = lab == ids[int(np.argmax([((lab == i) & win).sum() for i in ids]))]
    idx = np.argwhere(mask)                                                                   # (n, 3) y, depth, lat
    ax = (vol["y_mm"][idx[:, 0]], vol["depth_mm"][idx[:, 1]], vol["lat_mm"][idx[:, 2]])
    return {"mask": mask, "volume_cm3": float(mask.sum() * vol["voxel_mm3"] / 1000.0),
            "centre_mm": (float(ax[2].mean()), float(ax[0].mean()), float(ax[1].mean())),
            "extent_mm": {"lat": (float(ax[2].min()), float(ax[2].max())), "y": (float(ax[0].min()), float(ax[0].max())),
                          "depth": (float(ax[1].min()), float(ax[1].max()))}}


def _edges(c: np.ndarray) -> np.ndarray:
    """:param c: evenly spaced centres, (n,)
    :type c: ndarray
    :returns: cell edges, (n + 1,)
    :rtype: ndarray
    """
    st = float(np.diff(c).mean())
    return np.r_[c - st / 2, c[-1] + st / 2]


def lesion_figure(vol: dict, lesions: list[dict], title: str, subtitle: str = "") -> matplotlib.figure.Figure:
    """3D clouds with the prescribed cubes and labels, and two maximum projections of the damage.

    :param vol: damage_volume output
    :type vol: dict
    :param lesions: per lesion {"lat_mm", "name", "label"} + find_lesion's keys, in drawing order
    :type lesions: list of dict
    :param title: figure title
    :type title: str
    :param subtitle: one line under the title
    :type subtitle: str
    :returns: the figure (not shown, not saved)
    :rtype: matplotlib.figure.Figure
    """
    y, dep, lat = vol["y_mm"], vol["depth_mm"], vol["lat_mm"]
    fig = plt.figure(figsize=(17, 9.5), facecolor=BG)
    ax = fig.add_axes([-0.03, 0.0, 0.74, 0.92], projection="3d", facecolor=BG)
    rb, h = RENDER_BLOCK, CUBE_MM / 2
    for i, les in enumerate(lesions):
        col = COLORS[i % len(COLORS)]
        m = ndi.binary_closing(les["mask"], iterations=1)
        idx = np.argwhere(m)
        sl = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in idx.T)
        sub = m[sl]
        sub = sub[:sub.shape[0] // rb * rb, :sub.shape[1] // rb * rb, :sub.shape[2] // rb * rb]
        sub = sub.reshape(sub.shape[0] // rb, rb, sub.shape[1] // rb, rb, sub.shape[2] // rb, rb).mean((1, 3, 5)) >= 0.5
        yy, dd, ll = (c[s][:n * rb:rb] for c, s, n in zip((y, dep, lat), sl, sub.shape))
        X, Y, Z = np.meshgrid(_edges(ll), _edges(yy), _edges(dd), indexing="ij")              # lateral, y, depth
        ax.voxels(X, Y, Z, np.transpose(sub, (2, 0, 1)), facecolors=matplotlib.colors.to_rgba(col, 0.45),
                  edgecolor=(0, 0, 0, 0), shade=True)
        cx, cz = float(les["lat_mm"]), FOCUS_DEPTH_MM
        for a in (-h, h):
            for b in (-h, h):
                ax.plot([cx - h, cx + h], [a, a], [cz + b, cz + b], color="w", lw=1.4)
                ax.plot([cx + a, cx + a], [-h, h], [cz + b, cz + b], color="w", lw=1.4)
                ax.plot([cx + a, cx + a], [b, b], [cz - h, cz + h], color="w", lw=1.4)
        top = les["extent_mm"]["depth"][0] - (9.0 if i % 2 else 0.0)                          # stagger neighbours' labels
        ax.text(cx, 0, top - 10.5, les["name"], color=col, ha="center", va="bottom", fontsize=13, fontweight="bold",
                linespacing=0.95)
        ax.text(cx, 0, top - 4.0, les["label"], color="w", ha="center", va="bottom", fontsize=19, fontweight="bold")
    lats = [float(les["lat_mm"]) for les in lesions]
    xlim = (min(lats) - 18.0, max(lats) + 18.0)
    ax.set_xlim(*xlim); ax.set_ylim(-32, 32); ax.set_zlim(96, 44)
    ax.set_box_aspect((xlim[1] - xlim[0], 64, 52))
    ax.set_xlabel("lateral (mm)", color="0.8", labelpad=14)
    ax.set_ylabel("motion axis (mm)", color="0.8", labelpad=8)
    ax.set_zlabel("depth (mm)", color="0.8", labelpad=4)
    ax.tick_params(colors="0.7", labelsize=9)
    ax.view_init(elev=20, azim=-64)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((0.06, 0.08, 0.12, 1))
        a._axinfo["grid"]["color"] = (1, 1, 1, 0.08)
    fig.text(0.03, 0.935, title, color="w", fontsize=19, fontweight="bold")
    fig.text(0.03, 0.90, subtitle, color="0.75", fontsize=11)
    dmg = np.clip(vol["damage"], 0, None)
    band = (dep > DEPTH_WIN_MM[0]) & (dep < DEPTH_WIN_MM[1])
    a1 = fig.add_axes([0.70, 0.50, 0.28, 0.33])
    a1.imshow(dmg[:, band, :].max(1), extent=[lat[0], lat[-1], y[-1], y[0]], cmap="inferno", vmin=0, vmax=40)
    a1.set_xlim(*xlim); a1.set_ylim(-30, 26)
    a1.set_title("seen from the transducer (max over depth)", color="w", fontsize=11)
    a1.set_ylabel("motion axis (mm)", color="0.8")
    a2 = fig.add_axes([0.70, 0.08, 0.28, 0.33])
    a2.imshow(dmg.max(0), extent=[lat[0], lat[-1], dep[-1], dep[0]], cmap="inferno", vmin=0, vmax=40)
    a2.set_xlim(*xlim); a2.set_ylim(98, 54)
    a2.set_title("seen along the motion axis (max over the sweep)", color="w", fontsize=11)
    a2.set_ylabel("depth (mm)", color="0.8")
    for a, v, ty in ((a1, 0.0, 22.5), (a2, FOCUS_DEPTH_MM, 58.5)):
        a.set_facecolor("k"); a.set_xlabel("lateral (mm)", color="0.8"); a.tick_params(colors="0.7", labelsize=9)
        for sp in a.spines.values():
            sp.set_color("0.4")
        for i, les in enumerate(lesions):
            a.add_patch(plt.Rectangle((les["lat_mm"] - h, v - h), CUBE_MM, CUBE_MM, fill=False, ec="w", lw=1.1))
            a.text(les["lat_mm"], ty, les["label"], color=COLORS[i % len(COLORS)], ha="center", va="center", fontsize=11,
                   fontweight="bold")
    return fig


def main(argv: list[str] | None = None) -> str:
    """:param argv: command line (None = sys.argv[1:])
    :type argv: list of str or None
    :returns: path of the figure written
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("aligned", help="lesion_scan.py align output (.aligned.npz)")
    ap.add_argument("sidecar", help="GE sidecar (.ge.json) of the pre or post clip")
    ap.add_argument("--lesion", nargs=3, action="append", required=True, metavar=("LAT_MM", "NAME", "LABEL"),
                    help="expected lateral position, name and label (e.g. the treatment time); repeat per lesion")
    ap.add_argument("--title", default="Lesions from the pre / post B-mode sweep")
    ap.add_argument("--subtitle", default="Clouds: gel that lost echogenicity (sweep after treatment minus before).  "
                                          "White boxes: the prescribed cube.")
    ap.add_argument("--thr", type=float, default=DAMAGE_THR, help="damage threshold, grey levels")
    ap.add_argument("--out", required=True, help="figure path (.png); never overwritten")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists; never overwritten")
    vol = damage_volume(a.aligned, a.sidecar)
    lesions = []
    for lat_mm, name, label in a.lesion:
        les = find_lesion(vol, float(lat_mm), a.thr)
        les.update(lat_mm=float(lat_mm), name=name.replace("\\n", "\n"), label=label)
        e = les["extent_mm"]
        print(f"{name:32s} {label:8s} volume {les['volume_cm3']:.2f} cm^3; motion axis {e['y'][0]:+.1f} .. {e['y'][1]:+.1f} mm, "
              f"depth {e['depth'][0]:.1f} .. {e['depth'][1]:.1f} mm, lateral {e['lat'][0]:+.1f} .. {e['lat'][1]:+.1f} mm")
        lesions.append(les)
    fig = lesion_figure(vol, lesions, a.title, a.subtitle)
    fig.savefig(a.out, dpi=130, facecolor=fig.get_facecolor())
    print(a.out)
    return a.out


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()
