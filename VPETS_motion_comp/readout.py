"""S7 readout: lesion masks, Dice and treatment time for the three arms (DESIGN.md S7, D6, D7).

Three subcommands, run in this order. The outline files are the record: a mask is rebuilt from
them deterministically (``--outlines``), so the clicking is done once.

``bmode``   B-mode lesion mask of one site from post-treatment GE stills (``ge_capture.py stills``)
            at the hand-set probe angles. The operator outlines the lesion on each angle's image
            (mean of the take's lossless frames). Writes ``<site>_lesion_bmode_outlines.json`` and
            ``<site>_lesion_bmode.npz``.
``section`` Sectioning lesion mask of one site from photographs of the phantom cut into parallel
            slices. Per photo the operator clicks the site's fiducial, then outlines the lesion.
            Writes ``<site>_lesion_section_outlines.json`` and ``<site>_lesion_section.npz``.
``summary`` One row per arm: treatment time, dose and suspect fires from its treat.py run file, or
            the chain of runs resumed from one another (treat_run_summary; treat.summarize on the
            ``treat`` phase's ``frames/`` table), lesion volume, centroid, Dice against the
            prescribed cube and against the ``gated`` site's lesion, per method. Writes
            ``readout_<HHMMSS>.csv`` and ``.png``.

Grid. Every mask is boolean on one cubic grid in the array frame A, centred on the site's home
target (I1 ``home_A_m``, the fiducial at rest; the arm is at home while imaging and the fiducial is
what sectioning aligns to): GRID_HALF_MM either side, VOXEL_MM pitch. So each lesion is expressed
relative to its own site's home target and two sites' masks compare voxel for voxel.

B-mode geometry (rotated-plane interpolation). The probe rotates about W's z axis (DESIGN.md 2),
so each still is the plane through that axis at angle theta: a click (x, y) in pixels maps through
the GE sidecar (``ge_capture.pixel_to_probe_mm``) to probe lateral l and depth d, and to the in-plane
coordinates u = x_sign (l - l_axis), z = d, the point u a_theta + z e_z of W with
a_theta = (cos theta, s sin theta, 0), s = -1 if flip_y -- registration.locate_w's convention, with
x_sign and flip_y from the site's I1 file and l_axis = the I2 file's ``axis_offset_mm_applied``,
so the outline and the target share one W. Planes theta and theta + 180 are the same plane, so
angles must be distinct mod 180. Between planes the shape is interpolated in angle (shape-based
interpolation): each outline gives a signed distance in its plane (mm, > 0 inside); a voxel at
radius rho and azimuth phi about the axis takes, in each of the two planes bracketing phi (mod
180, cyclically, the wrapped plane read with u mirrored), the signed distance at the same (u, z),
and is inside when their linear interpolation in phi is > 0. Assumptions: the lesion is smooth in
azimuth between neighbouring planes (a feature narrower than the plane spacing at its radius is
lost or smeared); an angle with no outline means no lesion in that plane (signed distance
EMPTY_SDF_MM, so nothing is reconstructed between it and its neighbours); the probe axis is W's z
axis exactly (I2 ``axis_offset_mm_applied`` is the only correction); the stills' pixels are the
same W as the target session's (same holder, same GE geometry; the operator's display flip is
never in the cartesian pixels, ge_capture docstring); B-mode echogenicity bounds the lesion as the
operator judges it. Then W -> A with I2's T_AW (taken from the I1 file, which carries it).
Method limit, measured with exact outlines of a perfect 10 mm cube from 6 planes (30 deg apart):
Dice against the true cube ~0.93-0.95 centred on the probe axis, ~0.94-0.95 at 3 mm and ~0.90 at
6 mm off axis, the volume 8-17 % low (the azimuthal interpolation rounds the corners off; the
spread is the cube's azimuth relative to the planes). That is a ceiling on the B-mode
"vs prescribed" Dice, not a property of the lesion.

Section geometry. The photos are of consecutive slices cut perpendicular to one signed A axis
(``--cut-axis``), SPACING mm apart, listed in cutting order, and the slice index increases along
+cut: slice k is centred at (k - k_fid) SPACING along the signed cut axis from the home target
(section_mask), so the cut axis is declared pointing from the first slice photographed to the
last. The fiducial lies in slice ``--fiducial-section`` (k_fid, 0-based). Image right / down are
the signed A axes ``--image-right`` / ``--image-down`` (declared at the bench; a photo of a slice's
other face mirrors them, so the declared triple's viewing direction, right x down, is recorded). Pixel
scale ``--mm-per-px`` is isotropic (a ruler in the photo). Each slice's outline is extruded over its
own thickness (slice centre +- SPACING / 2): no interpolation between slices, the saw kerf and any
gel shrinkage are ignored, and the in-plane origin is that photo's fiducial click (Enter reuses
the previous photo's click, recorded as ``fiducial_reused``).

Dice = 2 |A and B| / (|A| + |B|) on the grid. The prescribed cube is the bounding box of
``steering.cube_locs()`` (the cloud centres) padded by PRESCRIBED_PAD_MM each side, centred on home.
The gated lesion is the realistic ideal (D6); the gated row's own Dice against it is 1 by definition.

    python readout.py bmode --site site1 --stills save_data/<day>/ge_site1-post --targets save_data/<day>/site1_targets.json
    python readout.py section --site site1 --photos p0.jpg p1.jpg ... --mm-per-px 0.05 --spacing-mm 2 \\
        --fiducial-section 2 --cut-axis +y --image-right +x --image-down +z
    python readout.py summary --arm none site1 RUN.h5 --arm gated site2 RUN.h5 --arm comp site3 RUN.h5 \\
        --mask-dir save_data/<day>

Interactive steps open matplotlib windows (the outline tool); everything else is file in, file out.
Nothing is ever overwritten (files are created with mode "x"; masks and outlines are written whole
to a temp name and then linked into place, so a final name never holds a partial file). Each
subcommand prints the resolved SAVE_DIR first and records it (``save_dir``) in what it writes.

Provenance in the summary. A mask records its site and, for bmode, the sha256 of the targets file
it was built on; read_mask refuses a mask of another site. Each row carries the mask files' paths
and sha256, and the treat run's I3 file: when that run names one (treat params ``refs``), the I3's
own sha256 must still match, and a bmode mask's targets sha256 must equal the I3's
``targets_sha256`` (the treatment and the readout used the same trajectory file). A run on
synthetic references (no I3 path) is reported as unlinked. Of a resumed chain only the last run
must have closed cleanly (root ``aborted`` False): the earlier runs are the interrupted ones the
chain resumes.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import ge_capture as G  # noqa: E402
from common import config as C  # noqa: E402
import registration as REG  # noqa: E402
import targets as TG  # noqa: E402

# ---- grid (relative to the site's home target, in A) ---------------------------------------------
GRID_HALF_MM        = 10.0                            # mm, grid spans -GRID_HALF_MM .. +GRID_HALF_MM per axis
VOXEL_MM            = 0.25                            # mm, voxel pitch

# ---- reconstruction ---------------------------------------------------------------------------------
EMPTY_SDF_MM        = -1.0e3                          # mm, signed distance of a plane with no outline (no lesion there)
PRESCRIBED_PAD_MM   = np.array([0.0, 0.0, 0.0])       # mm, added each side of the cube_locs bounding box, PLACEHOLDER
                                                      #   (steering.CLOUD_MM / 2 would add the clouds' own extent)
METHODS             = ("bmode", "section")
ARMS                = ("none", "gated", "comp")
SCHEMA              = "VPETS_motion_comp/readout/1"
AXES                = {"x": 0, "y": 1, "z": 2}


# ---- grid and masks -----------------------------------------------------------------------------
def grid_axis(half_mm: float = GRID_HALF_MM, voxel_mm: float = VOXEL_MM) -> np.ndarray:
    """Voxel centres along one axis, symmetric about 0.

    :param half_mm: half extent, mm
    :type half_mm: float
    :param voxel_mm: pitch, mm
    :type voxel_mm: float
    :returns: (n,) mm, n odd, 0 included
    :rtype: np.ndarray
    """
    n = int(round(half_mm / voxel_mm))
    return np.arange(-n, n + 1) * voxel_mm


def grid_points(ax_mm: np.ndarray) -> np.ndarray:
    """Every voxel centre of the cubic grid, ``ij`` order (x slowest).

    :param ax_mm: grid_axis output, (n,) mm
    :type ax_mm: np.ndarray
    :returns: (n**3, 3) mm
    :rtype: np.ndarray
    """
    X, Y, Z = np.meshgrid(ax_mm, ax_mm, ax_mm, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice coefficient of two boolean masks on one grid; NaN when both are empty.

    :param a: mask
    :type a: np.ndarray of bool
    :param b: mask, same shape
    :type b: np.ndarray of bool
    :rtype: float
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        raise ValueError(f"masks of shapes {a.shape} and {b.shape}: not on one grid")
    s = int(a.sum()) + int(b.sum())
    return float("nan") if s == 0 else 2.0 * int((a & b).sum()) / s


def prescribed_extent_mm(pad_mm: np.ndarray | None = None) -> np.ndarray:
    """Half extent of the prescribed cube: bounding box of steering.cube_locs() plus the pad.

    :param pad_mm: per-axis pad each side (None: PRESCRIBED_PAD_MM)
    :type pad_mm: np.ndarray or None, (3,) mm
    :returns: (3,) mm, half extent about the cube's centre (cube_locs is centred on 0)
    :rtype: np.ndarray
    """
    import steering
    locs_mm = steering.cube_locs() * 1e3                                              # (N, 3) mm
    pad = np.array(PRESCRIBED_PAD_MM if pad_mm is None else pad_mm, float)            # (3,) mm, copy
    return 0.5 * (locs_mm.max(axis=0) - locs_mm.min(axis=0)) + pad


def cube_mask(ax_mm: np.ndarray, half_mm: np.ndarray) -> np.ndarray:
    """Axis-aligned box centred on the grid origin (the home target).

    :param ax_mm: grid axis, (n,) mm
    :type ax_mm: np.ndarray
    :param half_mm: half extent per axis, (3,) mm
    :type half_mm: np.ndarray
    :returns: (n, n, n) bool
    :rtype: np.ndarray
    """
    h = np.asarray(half_mm, float)
    inside = [np.abs(ax_mm) <= h[i] + 1e-9 for i in range(3)]                        # 3 x (n,)
    return inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :]


def polygon_sdf(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Signed distance from points to a closed polygon, > 0 inside.

    :param poly: vertices (m, 2), m >= 3, implicitly closed
    :type poly: np.ndarray, mm
    :param pts: points (N, 2)
    :type pts: np.ndarray, mm
    :returns: (N,) mm
    :rtype: np.ndarray
    """
    P = np.asarray(poly, float)
    Q = np.asarray(pts, float)
    if len(P) < 3:
        raise ValueError(f"a polygon needs >= 3 vertices, got {len(P)}")
    dmin = np.full(len(Q), np.inf)
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        ab = b - a
        L2 = float(ab @ ab)
        t = np.zeros(len(Q)) if L2 == 0 else np.clip((Q - a) @ ab / L2, 0.0, 1.0)     # (N,)
        dmin = np.minimum(dmin, np.linalg.norm(Q - (a + t[:, None] * ab), axis=1))
    inside = Path(P).contains_points(Q)
    return np.where(inside, dmin, -dmin)


def rotated_plane_mask(planes: list[dict], P_W_mm: np.ndarray, flip_y: bool) -> np.ndarray:
    """Inside test of W points against outlines in planes rotated about W's z axis (module docstring).

    :param planes: one dict per plane: ``angle_deg`` (theta), ``uz_mm`` (m, 2) outline in (u, z) or None
    :type planes: list[dict]
    :param P_W_mm: points in W, (N, 3) mm
    :type P_W_mm: np.ndarray
    :param flip_y: pigMotion flip_y (sense of theta in W's x-y plane)
    :type flip_y: bool
    :returns: (N,) bool
    :rtype: np.ndarray
    :raises ValueError: fewer than 2 planes, or two angles equal mod 180
    """
    th = np.array([float(p["angle_deg"]) % 180.0 for p in planes])                    # (n_pl,) deg
    order = np.argsort(th)
    th, planes = th[order], [planes[i] for i in order]
    if len(th) < 2:
        raise ValueError("rotated-plane reconstruction needs >= 2 planes at distinct angles")
    if np.any(np.diff(th) < 1e-6) or th[-1] - th[0] > 180.0 - 1e-6:
        raise ValueError(f"angles {th.tolist()} deg repeat mod 180 (theta and theta + 180 are one plane)")
    s = -1.0 if flip_y else 1.0
    x, y, z = P_W_mm[:, 0], P_W_mm[:, 1], P_W_mm[:, 2]
    rho = np.hypot(x, y)                                                              # (N,) mm
    phi = np.degrees(np.arctan2(s * y, x)) % 360.0                                    # (N,) deg; a_theta at phi = theta
    psi = phi % 180.0                                                                 # (N,) deg
    u = np.where(phi < 180.0, rho, -rho)                                              # (N,) mm, signed along a_psi
    n = len(th)
    ext = np.concatenate([[th[-1] - 180.0], th, [th[0] + 180.0]])                    # (n + 2,) deg
    plane_of = np.concatenate([[n - 1], np.arange(n), [0]])                            # (n + 2,)
    mirror = np.array([True] + [False] * n + [True])                                  # (n + 2,)
    j = np.clip(np.searchsorted(ext, psi, side="right") - 1, 0, n)                     # (N,)
    t = (psi - ext[j]) / (ext[j + 1] - ext[j])                                         # (N,)
    sdf = np.zeros((2, len(psi)))
    for side, jj in enumerate((j, j + 1)):
        for e in np.unique(jj):
            sel = jj == e
            outline = planes[plane_of[e]]["uz_mm"]
            if outline is None:
                sdf[side, sel] = EMPTY_SDF_MM
                continue
            uu = -u[sel] if mirror[e] else u[sel]
            sdf[side, sel] = polygon_sdf(np.asarray(outline, float), np.stack([uu, z[sel]], axis=1))
    return (1.0 - t) * sdf[0] + t * sdf[1] > 0.0


def _axis_vec(spec: str) -> np.ndarray:
    """Signed A axis name to its unit vector.

    :param spec: "+x", "-x", "+y", "-y", "+z" or "-z"
    :type spec: str
    :returns: (3,) unit vector in A
    :rtype: np.ndarray
    :raises ValueError: any other string
    """
    if len(spec) != 2 or spec[0] not in "+-" or spec[1] not in AXES:
        raise ValueError(f"axis {spec!r}: use +x, -x, +y, -y, +z or -z")
    v = np.zeros(3)
    v[AXES[spec[1]]] = 1.0 if spec[0] == "+" else -1.0
    return v


# ---- B-mode ---------------------------------------------------------------------------------------
def find_stills(stills_dir: str, stems: list[str] | None = None) -> list[dict]:
    """The still takes of a ge_capture set, in angle order.

    :param stills_dir: ``ge_<name>/`` folder
    :type stills_dir: str
    :param stems: take stems to use (None: every still in the folder)
    :type stems: list[str] or None
    :returns: per take: stem, mp4, npz, angle_deg, geometry
    :rtype: list[dict]
    """
    sides = sorted(glob.glob(os.path.join(stills_dir, "*" + G.SIDECAR_SUFFIX)))
    out = []
    for sp in sides:
        stem = os.path.basename(sp)[: -len(G.SIDECAR_SUFFIX)]
        if stems is not None and stem not in stems:
            continue
        mp4 = os.path.join(stills_dir, stem + ".mp4")
        side = G.read_sidecar(mp4)
        if side["kind"] != "still":
            continue
        out.append({"stem": stem, "mp4": os.path.abspath(mp4), "npz": os.path.abspath(os.path.join(stills_dir, stem + ".npz")),
                    "angle_deg": float(side["angle_deg"]), "geometry": side["geometry"]})
    if stems is not None and len(out) != len(stems):
        missing = sorted(set(stems) - {o["stem"] for o in out})
        raise ValueError(f"{stills_dir}: no still take(s) {missing}")
    if not out:
        raise ValueError(f"{stills_dir}: no still takes (ge_capture.py stills writes <angle>_<tag>.ge.json)")
    return sorted(out, key=lambda o: o["angle_deg"])


def still_image(npz_path: str) -> np.ndarray:
    """Mean of a take's lossless frames (the lesion is static; averaging lowers speckle noise).

    :param npz_path: the take's ``.npz``
    :type npz_path: str
    :returns: (H, W) float
    :rtype: np.ndarray
    """
    with np.load(npz_path) as z:
        return z["frames"].astype(float).mean(axis=0)                                  # (H, W)


def bmode_planes(outlines: dict, axis_offset_mm: float, x_sign: int) -> list[dict]:
    """Outline pixels -> (u, z) mm per plane (module docstring, "B-mode geometry").

    :param outlines: bmode outlines file content
    :type outlines: dict
    :param axis_offset_mm: probe lateral of the rotation axis (I2 axis_offset_mm_applied)
    :type axis_offset_mm: float, mm
    :param x_sign: pigMotion x_sign of the site's target session
    :type x_sign: int
    :returns: rotated_plane_mask input
    :rtype: list[dict]
    """
    planes = []
    for tk in outlines["takes"]:
        uz = None
        if tk["outline_px"] is not None:
            lz = G.pixel_to_probe_mm(tk["geometry"], np.asarray(tk["outline_px"], float))      # (m, 2) mm
            uz = np.stack([x_sign * (lz[:, 0] - axis_offset_mm), lz[:, 1]], axis=1)          # (m, 2) mm
        planes.append({"angle_deg": tk["angle_deg"], "uz_mm": uz})
    return planes


def bmode_mask(outlines: dict, tg: dict, axis_offset_mm: float, ax_mm: np.ndarray) -> np.ndarray:
    """B-mode lesion mask on the grid about the site's home target.

    :param outlines: bmode outlines file content
    :type outlines: dict
    :param tg: the site's I1 targets (targets.read_targets): T_AW, home_A_m, x_sign, flip_y
    :type tg: dict
    :param axis_offset_mm: I2 axis_offset_mm_applied
    :type axis_offset_mm: float, mm
    :param ax_mm: grid axis, (n,) mm
    :type ax_mm: np.ndarray
    :returns: (n, n, n) bool
    :rtype: np.ndarray
    """
    T = np.asarray(tg["T_AW"], float)
    R, t = T[:3, :3], T[:3, 3]
    P_A_m = grid_points(ax_mm) * 1e-3 + np.asarray(tg["home_A_m"], float)[None]       # (N, 3) m
    P_W_mm = (P_A_m - t[None]) @ R * 1e3                                              # (N, 3) mm, R^T (p - t)
    planes = bmode_planes(outlines, axis_offset_mm, int(tg["x_sign"]))
    n = len(ax_mm)
    return rotated_plane_mask(planes, P_W_mm, bool(tg["flip_y"])).reshape(n, n, n)


# ---- sectioning -------------------------------------------------------------------------------------
def section_frame(cut_axis: str, image_right: str, image_down: str) -> tuple[np.ndarray, str]:
    """Signed A axes of the slice normal and the photo's right / down, and the photo viewing direction.

    :returns: (3, 3) rows = cut, right, down unit vectors in A; the viewing direction of the photo,
        right x down: "viewed along +cut" or "viewed along -cut"
    :rtype: tuple
    :raises ValueError: two of them on one A axis
    """
    M = np.stack([_axis_vec(cut_axis), _axis_vec(image_right), _axis_vec(image_down)])  # (3, 3)
    if abs(abs(np.linalg.det(M)) - 1.0) > 1e-9:
        raise ValueError(f"cut {cut_axis}, right {image_right}, down {image_down}: each must be a different A axis")
    return M, "viewed along +cut" if np.linalg.det(M[[1, 2, 0]]) > 0 else "viewed along -cut"


def section_mask(outlines: dict, ax_mm: np.ndarray) -> np.ndarray:
    """Sectioning lesion mask on the grid about the fiducial (module docstring, "Section geometry").

    :param outlines: section outlines file content
    :type outlines: dict
    :param ax_mm: grid axis, (n,) mm
    :type ax_mm: np.ndarray
    :returns: (n, n, n) bool
    :rtype: np.ndarray
    """
    M, _ = section_frame(outlines["cut_axis"], outlines["image_right"], outlines["image_down"])
    sp, mpp, k0 = float(outlines["spacing_mm"]), float(outlines["mm_per_px"]), int(outlines["fiducial_section"])
    P = grid_points(ax_mm)                                                            # (N, 3) mm
    s, xr, yd = P @ M[0], P @ M[1], P @ M[2]                                          # (N,) mm each
    out = np.zeros(len(P), bool)
    for sec in outlines["sections"]:
        if sec["outline_px"] is None:
            continue
        c = (int(sec["index"]) - k0) * sp
        slab = np.abs(s - c) <= sp / 2.0
        if not slab.any():
            continue
        f = np.asarray(sec["fiducial_px"], float)                                     # (2,) px
        px = np.stack([f[0] + xr[slab] / mpp, f[1] + yd[slab] / mpp], axis=1)          # (n_slab, 2) px
        out[slab] |= Path(np.asarray(sec["outline_px"], float)).contains_points(px)
    n = len(ax_mm)
    return out.reshape(n, n, n)


# ---- outline tool (interactive) ------------------------------------------------------------------
def outline_tool(image: np.ndarray, title: str, click_point: bool = False) -> dict:
    """Show an image; optionally take one point click, then one polygon outline (PolygonSelector).

    Pixel coordinates follow ge_capture's convention (edges at integers, x right, y down), so the
    image is drawn with extent (0, W, H, 0). Close the window to accept. A window closed with no
    finished polygon means "no lesion here". Interactive: this function shows the window itself.

    :param image: (H, W) or (H, W, 3)
    :type image: np.ndarray
    :param title: window title / instructions
    :type title: str
    :param click_point: first ask for one point click (Enter = none)
    :type click_point: bool
    :returns: {"point_px": [x, y] or None, "outline_px": [[x, y], ...] or None}
    :rtype: dict
    """
    from matplotlib.widgets import PolygonSelector
    H, W = image.shape[:2]
    fig, ax = plt.subplots(figsize=(8, 8 * H / max(W, 1)))
    ax.imshow(image, cmap="gray", extent=(0, W, H, 0))
    pt = None
    if click_point:
        ax.set_title(title + "\nclick the FIDUCIAL (Enter: same as the previous photo)")
        got = plt.ginput(1, timeout=0)
        pt = [float(got[0][0]), float(got[0][1])] if got else None
        if pt is not None:
            ax.plot(*pt, "r+", ms=14)
    ax.set_title(title + "\noutline the lesion (click vertices, click the first to close); close the window to accept")
    state: dict = {"verts": None}
    sel = PolygonSelector(ax, lambda v: state.update(verts=[list(map(float, p)) for p in v]))
    plt.show(block=True)
    del sel
    verts = state["verts"]
    return {"point_px": pt, "outline_px": verts if verts and len(verts) >= 3 else None}


# ---- files --------------------------------------------------------------------------------------
def _json_default(o: object) -> object:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(f"{type(o)} is not JSON serialisable")


def _write_linked(path: str, write, binary: bool = True) -> str:
    """Write through ``write(fileobj)`` to a temp name next to ``path``, then common/runfile.py
    link_into_place.

    :param path: final name; FileExistsError if it exists (never replaced)
    :type path: str
    :param write: callable taking the open file object
    :type write: callable
    :param binary: open the temp file in binary mode
    :type binary: bool
    :returns: path
    :rtype: str
    """
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "xb" if binary else "x") as fh:
            write(fh)
        from common import runfile
        runfile.link_into_place(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def write_json_x(path: str, d: dict) -> str:
    """Write JSON whole, then link it into place; refuses an existing file.

    :rtype: str
    """
    return _write_linked(path, lambda fh: json.dump(d, fh, indent=1, default=_json_default), binary=False)


def read_json(path: str) -> dict:
    """:param path: JSON file (an outlines file)
    :type path: str
    :returns: its content
    :rtype: dict
    """
    with open(path) as fh:
        return json.load(fh)


def write_mask(path: str, mask: np.ndarray, ax_mm: np.ndarray, site: str, method: str, home_A_m, source: dict) -> str:
    """Mask file (npz), created exclusively.

    :param path: ``<site>_lesion_<method>.npz``
    :type path: str
    :param mask: (n, n, n) bool, ``ij`` order (x, y, z)
    :type mask: np.ndarray
    :param ax_mm: grid axis relative to the home target in A, (n,) mm
    :type ax_mm: np.ndarray
    :param home_A_m: the site's home target in A, (3,) m (NaN when unknown, sectioning)
    :type home_A_m: array-like
    :param source: inputs, stored as JSON
    :type source: dict
    :rtype: str
    """
    return _write_linked(path, lambda fh: np.savez(
        fh, mask=mask, axis_mm=ax_mm, home_A_m=np.asarray(home_A_m, float), site=site, method=method,
        schema=SCHEMA, source=json.dumps(source, default=_json_default)))


def read_mask(path: str, site: str | None = None) -> dict:
    """:param path: mask .npz
    :type path: str
    :param site: expected site (None: not checked)
    :type site: str or None
    :returns: mask (n, n, n) bool, axis_mm (n,), home_A_m (3,), site, method, source (dict), path
    :rtype: dict
    :raises ValueError: another schema, or a mask of another site
    """
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if str(d["schema"]) != SCHEMA:
        raise ValueError(f"{path}: schema {d['schema']!r}, expected {SCHEMA!r}")
    if site is not None and str(d["site"]) != site:
        raise ValueError(f"{path}: a mask of site {str(d['site'])!r}, not {site!r}")
    return {"mask": d["mask"].astype(bool), "axis_mm": d["axis_mm"], "home_A_m": d["home_A_m"],
            "site": str(d["site"]), "method": str(d["method"]), "source": json.loads(str(d["source"])), "path": path}


def mask_path(d: str, site: str, method: str, outlines: bool = False) -> str:
    """:returns: ``<d>/<site>_lesion_<method>[_outlines].<npz|json>``
    :rtype: str
    """
    return os.path.join(d, f"{site}_lesion_{method}" + ("_outlines.json" if outlines else ".npz"))


def mask_stats(mask: np.ndarray, ax_mm: np.ndarray) -> dict:
    """:returns: volume_mm3, centroid_mm (3,) relative to home (NaN when empty)
    :rtype: dict
    """
    v = float(ax_mm[1] - ax_mm[0]) ** 3
    idx = np.argwhere(mask)
    c = ax_mm[idx].mean(axis=0) if len(idx) else np.full(3, np.nan)
    return {"volume_mm3": float(len(idx) * v), "centroid_mm": c}


# ---- treatment run ------------------------------------------------------------------------------
def _sha256(path: str) -> str:
    """:param path: file
    :type path: str
    :returns: sha256 hex digest, read in 16 MiB chunks (run files reach GB)
    :rtype: str
    """
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def treat_run_summary(paths: "str | list[str]", arm: str | None = None, site: str | None = None) -> dict:
    """Time and dose of one site's treatment: one treat.py run file, or a chain of them joined by
    ``--resume-from``, in order.

    Chain: every run after the first must name the run before it (params["resume"]["from_sha256"]
    equals that file's sha256), the first must not itself be a resume (its predecessor would be
    missing), and all share site, arm, variant and parameter set. Dose (dose_complete, count_min /
    max) is the LAST run's treat.summarize, whose counts include the seed carried over the chain.
    Treatment time, present only when that dose is complete, is the sum over the chain: an earlier
    run contributes its treat phase's first to last logged frame (it was stopped, so all of it was
    spent treating), the last run treat.summarize's first frame to the dose-completing fire.
    frames, fires and suspect_fires (fires on frames flagged ``suspect``: a result gap or duplicate
    and the frame after) are summed over the chain. The last run must have closed cleanly (root
    ``aborted`` False); earlier ones are the interrupted runs the chain resumes.

    :param paths: treat run file(s) (.h5), chain order
    :type paths: str or list[str]
    :param arm: expected arm (None: not checked)
    :type arm: str or None
    :param site: expected site (None: not checked)
    :type site: str or None
    :returns: summary dict (COLUMNS keys and per-run details in "runs")
    :rtype: dict
    :raises ValueError: an arm / site mismatch, runs of different sites, a broken chain, or a last
        run that did not close cleanly
    """
    import treat
    from common import runfile
    paths = [paths] if isinstance(paths, str) else list(paths)
    runs = []
    for i, path in enumerate(paths):
        s = treat.summarize(path)
        with runfile.RunFile(path) as rf:
            p = json.loads(rf.attrs["params"])[treat.EXPERIMENT]
            fr = rf.phase("treat").frames if "treat" in rf.phase_names else {}
            closed = "aborted" in rf.attrs and not bool(rf.attrs["aborted"])
        if i == len(paths) - 1 and not closed:
            raise ValueError(f"{path}: not closed cleanly (aborted = {s.get('aborted')}); resume it with "
                             "treat.py --resume-from and give the whole chain")
        key = {k: p.get(k) for k in ("site", "arm", "variant", "param_set")}
        if arm is not None and key["arm"] != arm:
            raise ValueError(f"{path} is a {key['arm']!r} run, not {arm!r}")
        if site is not None and key["site"] is not None and key["site"] != site:
            raise ValueError(f"{path} is a run of site {key['site']!r}, not {site!r}")
        if runs and key != runs[0]["key"]:
            raise ValueError(f"{path}: {key} differs from {paths[0]}: {runs[0]['key']} (one site, one arm per chain)")
        res = p.get("resume")
        if i == 0 and res is not None:
            raise ValueError(f"{path} resumes {res['from']}: give the whole chain, first run first")
        if i > 0 and (res is None or res["from_sha256"] != runs[-1]["sha256"]):
            raise ValueError(f"{path} does not resume {paths[i - 1]} (params resume.from_sha256)")
        t = np.asarray(fr.get("host_t", []), float)                                    # (n_frames,) s
        runs.append({"path": os.path.abspath(path), "sha256": _sha256(path), "key": key, "summary": s,
                     "span_s": float(t[-1] - t[0]) if len(t) > 1 else 0.0,
                     "pulses_per_loc": p["params"]["pulses_per_loc"], "n_locs": p["steering"]["n_locs"],
                     "refs": p.get("refs", {})})
    last = runs[-1]["summary"]
    done = bool(last.get("dose_complete"))
    t_total = None
    if done:
        t_total = sum(r["span_s"] for r in runs[:-1]) + float(last["treatment_time_s"])
    frames = sum(r["summary"]["frames"] for r in runs)
    fires = sum(r["summary"].get("fires", 0) for r in runs)
    span = sum(r["span_s"] for r in runs)
    return {**runs[0]["key"], "treat_run": ";".join(r["path"] for r in runs), "n_runs": len(runs),
            "aborted": any(r["summary"]["aborted"] for r in runs), "frames": frames, "fires": fires,
            "fire_fraction": fires / frames if frames else None,
            "frame_rate_hz": (frames - len(runs)) / span if span > 0 else None,
            "suspect_frames": sum(r["summary"].get("suspect_frames", 0) for r in runs),
            "suspect_fires": sum(r["summary"].get("suspect_fires", 0) for r in runs),
            "dose_complete": done, "count_min": last.get("count_min"), "count_max": last.get("count_max"),
            "pulses_per_loc": runs[-1]["pulses_per_loc"], "n_locs": runs[-1]["n_locs"],
            "treatment_time_s": t_total, "refs_file": runs[-1]["refs"].get("path") or None, "runs": runs}


# ---- summary ----------------------------------------------------------------------------------
COLUMNS = ("arm", "site", "treat_run", "n_runs", "variant", "param_set", "aborted", "frames", "fires", "fire_fraction",
           "frame_rate_hz", "suspect_frames", "suspect_fires", "dose_complete", "count_min", "count_max",
           "pulses_per_loc", "treatment_time_s", "refs_file", "targets_sha256")
METHOD_COLUMNS = ("volume_mm3", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm", "dice_prescribed", "dice_gated",
                  "mask_path", "mask_sha256")


def refs_targets_sha(refs: dict) -> str | None:
    """The targets sha256 an I3 file was built on, after checking the I3 is the one treat used.

    :param refs: treat params ``refs`` of the run ({"path", "sha256", ...}; path "" or "(synthetic)" = synthetic)
    :type refs: dict
    :returns: the I3's ``targets_sha256``; None for synthetic references (no I3 file)
    :rtype: str or None
    :raises ValueError: I3 missing, changed since the treatment (sha256), or written without targets
    """
    path = refs.get("path") or ""
    if not path or path.startswith("("):                                       # treat.py's "(synthetic)"
        return None
    if not os.path.exists(path):
        raise ValueError(f"I3 {path} named by the treat run does not exist")
    if _sha256(path) != refs.get("sha256"):
        raise ValueError(f"I3 {path} has changed since the treatment (sha256 differs from the treat run's)")
    with np.load(path, allow_pickle=False) as z:
        sha = str(z["targets_sha256"]) if "targets_sha256" in z.files else ""
    if not sha:
        raise ValueError(f"I3 {path} records no targets_sha256 (written without targets, or before hashing)")
    return sha


def summarize_arms(entries: list[dict], mask_dir: str, pad_mm: np.ndarray | None = None) -> tuple[list[dict], dict]:
    """One row per arm (COLUMNS, then METHOD_COLUMNS prefixed by the method) and the masks used.

    :param entries: per arm {"arm", "site", "treat_run"}, treat_run one path or a resumed chain in
        order (treat_run_summary); at most one entry per arm and per site
    :type entries: list[dict]
    :param mask_dir: folder holding ``<site>_lesion_<method>.npz``
    :type mask_dir: str
    :param pad_mm: PRESCRIBED_PAD_MM override
    :type pad_mm: np.ndarray or None
    :returns: (rows, {"masks": {(arm, method): mask}, "axis_mm", "prescribed_half_mm"})
    :rtype: tuple
    :raises ValueError: duplicate arms or sites, a mask of another site or grid, or a bmode mask
        built on other targets than the treatment's I3 (module docstring, "Provenance")
    """
    arms = [e["arm"] for e in entries]
    if len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError(f"arms {arms}: each of {ARMS} at most once")
    sites = [e["site"] for e in entries]
    if len(set(sites)) != len(sites):
        raise ValueError(f"sites {sites}: one arm per site (DESIGN.md D5)")
    masks: dict = {}
    mask_files: dict = {}
    ax = None
    for e in entries:
        for m in METHODS:
            p = mask_path(mask_dir, e["site"], m)
            if os.path.exists(p):
                d = read_mask(p, e["site"])
                mask_files[(e["arm"], m)] = {"path": os.path.abspath(p), "sha256": _sha256(p),
                                             "targets_sha256": d["source"].get("targets_sha256")}
                if ax is None:
                    ax = d["axis_mm"]
                elif ax.shape != d["axis_mm"].shape or not np.allclose(ax, d["axis_mm"]):
                    raise ValueError(f"{p}: grid differs from the other masks")
                masks[(e["arm"], m)] = d["mask"]
    if ax is None:
        ax = grid_axis()
    half = prescribed_extent_mm(pad_mm)
    cube = cube_mask(ax, half)
    rows = []
    for e in entries:
        s = treat_run_summary(e["treat_run"], e["arm"], e["site"])
        s["targets_sha256"] = refs_targets_sha(s["runs"][-1]["refs"])
        mf = mask_files.get((e["arm"], "bmode"))
        if mf is not None and s["targets_sha256"] is not None and mf["targets_sha256"] != s["targets_sha256"]:
            raise ValueError(f"{mf['path']} was built on targets sha256 {mf['targets_sha256']}, the treatment's I3 on "
                             f"{s['targets_sha256']}: not the same trajectory file")
        row = {"arm": e["arm"], "site": e["site"]}
        row.update({k: s.get(k) for k in COLUMNS if k not in row})
        for m in METHODS:
            mk = masks.get((e["arm"], m))
            g = masks.get(("gated", m))
            if mk is None:
                row.update({f"{m}_{k}": None for k in METHOD_COLUMNS})
                continue
            st = mask_stats(mk, ax)
            row.update({f"{m}_mask_path": mask_files[(e["arm"], m)]["path"],
                        f"{m}_mask_sha256": mask_files[(e["arm"], m)]["sha256"],
                        f"{m}_volume_mm3": st["volume_mm3"],
                        **{f"{m}_centroid_{c}_mm": float(st["centroid_mm"][i]) for i, c in enumerate("xyz")},
                        f"{m}_dice_prescribed": dice(mk, cube),
                        f"{m}_dice_gated": dice(mk, g) if g is not None else None})
        rows.append(row)
    return rows, {"masks": masks, "axis_mm": ax, "prescribed_half_mm": half}


def write_csv_x(path: str, rows: list[dict]) -> str:
    """CSV of the summary rows, created exclusively.

    :rtype: str
    """
    cols = list(COLUMNS) + [f"{m}_{k}" for m in METHODS for k in METHOD_COLUMNS]
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    return path


def summary_figure(rows: list[dict], info: dict) -> plt.Figure:
    """Per arm: central slices of its lesion (B-mode, else section) with the prescribed cube, and its
    Dice / time. Returns the figure (never shown here).

    :param rows: summarize_arms rows
    :type rows: list[dict]
    :param info: summarize_arms second output
    :type info: dict
    :rtype: plt.Figure
    """
    ax_mm, half, masks = info["axis_mm"], info["prescribed_half_mm"], info["masks"]
    c = len(ax_mm) // 2
    planes = (("x", "y", lambda m: m[:, :, c].T, (0, 1)), ("x", "z", lambda m: m[:, c, :].T, (0, 2)),
              ("y", "z", lambda m: m[c, :, :].T, (1, 2)))
    fig, axs = plt.subplots(len(rows), 4, figsize=(13, 3.2 * len(rows)), squeeze=False)
    ext = (ax_mm[0], ax_mm[-1], ax_mm[-1], ax_mm[0])
    for r, row in enumerate(rows):
        meth = next((m for m in METHODS if (row["arm"], m) in masks), None)
        for k, (h, v, cut, (i, j)) in enumerate(planes):
            a = axs[r, k]
            if meth is not None:
                a.imshow(cut(masks[(row["arm"], meth)]), cmap="Greys", extent=ext, vmin=0, vmax=1)
            a.add_patch(plt.Rectangle((-half[i], -half[j]), 2 * half[i], 2 * half[j], fill=False, ec="C1", lw=1.2))
            a.set_xlabel(f"{h} (mm)")
            a.set_ylabel(f"{v} (mm)")
            a.set_title(f"{row['arm']} ({row['site']}): {meth or 'no mask'}, {h}{v} at 0", fontsize=9)
        a = axs[r, 3]
        labels, vals = [], []
        for m in METHODS:
            for key, short in (("dice_prescribed", "cube"), ("dice_gated", "gated")):
                val = row.get(f"{m}_{key}")
                labels.append(f"{m}\n{short}")
                vals.append(np.nan if val is None else val)
        a.bar(range(len(vals)), vals, color=["C0", "C2"] * len(METHODS))
        a.set_xticks(range(len(vals)), labels, fontsize=8)
        a.set_ylim(0, 1)
        a.set_ylabel("Dice")
        t = row.get("treatment_time_s")
        a.set_title(f"time {t:.1f} s" if t is not None else f"dose incomplete ({row.get('count_min')}/"
                                                             f"{row.get('pulses_per_loc')})", fontsize=9)
    fig.tight_layout()
    return fig


# ---- CLI ---------------------------------------------------------------------------------------
def _out_dir(a: argparse.Namespace) -> str:
    """:param a: parsed arguments (out_dir)
    :type a: argparse.Namespace
    :returns: --out-dir (created), else ``<SAVE_DIR>/<day>``
    :rtype: str
    """
    if a.out_dir is None:
        from common import runfile
        return runfile.day_dir(C.SAVE_DIR)
    os.makedirs(a.out_dir, exist_ok=True)
    return a.out_dir


def cmd_bmode(a: argparse.Namespace) -> str:
    """bmode subcommand.

    :returns: mask path
    :rtype: str
    """
    out = _out_dir(a)
    mp = mask_path(out, a.site, "bmode")
    if os.path.exists(mp):
        raise FileExistsError(f"{mp} exists; never overwritten")
    tg = TG.read_targets(a.targets)
    reg = REG.read_registration(a.registration or tg["source"]["registration"])
    off = float(reg["W"]["axis_offset_mm_applied"])
    if a.outlines:
        ol = read_json(a.outlines)
    else:
        op = mask_path(out, a.site, "bmode", outlines=True)
        if os.path.exists(op):
            raise FileExistsError(f"{op} exists; rebuild from it with --outlines {op}")
        takes = find_stills(a.stills, a.stems)
        for tk in takes:
            r = outline_tool(still_image(tk["npz"]), f"{a.site}: {tk['stem']} ({tk['angle_deg']:g} deg)")
            tk["outline_px"] = r["outline_px"]
            print(f"  {tk['stem']}: " + (f"{len(r['outline_px'])} vertices" if r["outline_px"] else "no lesion"))
        ol = {"schema": SCHEMA, "kind": "bmode", "site": a.site, "stills_dir": os.path.abspath(a.stills),
              "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "takes": takes,
              "save_dir": C.SAVE_DIR}
        print(f"wrote {write_json_x(op, ol)}")
        a.outlines = op
    ax = grid_axis()
    mask = bmode_mask(ol, tg, off, ax)
    src = {"outlines": os.path.abspath(a.outlines), "targets": tg["path"], "targets_sha256": _sha256(tg["path"]),
           "registration": reg["path"], "save_dir": C.SAVE_DIR,
           "axis_offset_mm_applied": off, "x_sign": tg["x_sign"], "flip_y": tg["flip_y"],
           "angles_deg": [t["angle_deg"] for t in ol["takes"]], "empty_sdf_mm": EMPTY_SDF_MM}
    write_mask(mp, mask, ax, a.site, "bmode", tg["home_A_m"], src)
    print(f"wrote {mp}: {mask_stats(mask, ax)['volume_mm3']:.1f} mm^3")
    return mp


def cmd_section(a: argparse.Namespace) -> str:
    """section subcommand.

    :returns: mask path
    :rtype: str
    """
    out = _out_dir(a)
    mp = mask_path(out, a.site, "section")
    if os.path.exists(mp):
        raise FileExistsError(f"{mp} exists; never overwritten")
    if a.outlines:
        ol = read_json(a.outlines)
    else:
        for k in ("photos", "mm_per_px", "spacing_mm", "fiducial_section", "cut_axis", "image_right", "image_down"):
            if getattr(a, k) is None:
                raise SystemExit(f"section without --outlines needs --{k.replace('_', '-')}")
        _, hand = section_frame(a.cut_axis, a.image_right, a.image_down)
        op = mask_path(out, a.site, "section", outlines=True)
        if os.path.exists(op):
            raise FileExistsError(f"{op} exists; rebuild from it with --outlines {op}")
        secs, prev = [], None
        for k, ph in enumerate(a.photos):
            r = outline_tool(plt.imread(ph), f"{a.site}: section {k} ({os.path.basename(ph)})", click_point=True)
            reused = r["point_px"] is None
            fid = prev if reused else r["point_px"]
            if fid is None:
                raise SystemExit(f"section {k}: no fiducial click and no previous one to reuse")
            prev = fid
            secs.append({"index": k, "photo": os.path.abspath(ph), "fiducial_px": fid, "fiducial_reused": reused,
                         "outline_px": r["outline_px"]})
        ol = {"schema": SCHEMA, "kind": "section", "site": a.site, "mm_per_px": a.mm_per_px,
              "spacing_mm": a.spacing_mm, "fiducial_section": a.fiducial_section, "cut_axis": a.cut_axis,
              "image_right": a.image_right, "image_down": a.image_down, "handedness": hand,
              "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "sections": secs,
              "save_dir": C.SAVE_DIR}
        print(f"wrote {write_json_x(op, ol)} (photos {hand})")
        a.outlines = op
    ax = grid_axis()
    mask = section_mask(ol, ax)
    write_mask(mp, mask, ax, a.site, "section", np.full(3, np.nan),
               {"outlines": os.path.abspath(a.outlines), "save_dir": C.SAVE_DIR})
    print(f"wrote {mp}: {mask_stats(mask, ax)['volume_mm3']:.1f} mm^3")
    return mp


def cmd_summary(a: argparse.Namespace) -> str:
    """summary subcommand.

    :returns: CSV path
    :rtype: str
    """
    out = _out_dir(a)
    stem = os.path.join(out, "readout_" + datetime.datetime.now().strftime("%H%M%S"))
    if os.path.exists(stem + ".csv") or os.path.exists(stem + ".png"):
        raise FileExistsError(f"{stem}.csv/.png exists; rerun in a second")
    bad = [x for x in a.arm if len(x) < 3]
    if bad:
        raise SystemExit(f"--arm needs ARM SITE RUN [RUN ...], got {bad}")
    entries = [{"arm": x[0], "site": x[1], "treat_run": x[2:]} for x in a.arm]
    rows, info = summarize_arms(entries, a.mask_dir)
    write_csv_x(stem + ".csv", rows)
    fig = summary_figure(rows, info)
    with open(stem + ".png", "xb") as fh:
        fig.savefig(fh, format="png")
    plt.close(fig)
    for r in rows:
        t = r["treatment_time_s"]
        print(f"{r['arm']:>5} {r['site']}: " + (f"{t:.1f} s" if t is not None else "dose INCOMPLETE")
              + f" over {r['n_runs']} run(s), {r['suspect_fires']} suspect fire(s)"
              + "".join(f"; {m} Dice cube {r[f'{m}_dice_prescribed']:.3f}" for m in METHODS
                        if r.get(f"{m}_dice_prescribed") is not None))
    print(f"wrote {stem}.csv and {stem}.png")
    return stem + ".csv"


def main(argv: list[str] | None = None) -> str:
    """Command line (module docstring).

    :param argv: arguments (None: sys.argv[1:])
    :type argv: list[str] or None
    :returns: path of the main file written
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bmode", help="B-mode lesion mask from post-treatment GE stills")
    b.add_argument("--site", required=True)
    b.add_argument("--stills", default=None, help="ge_capture stills folder (ge_<name>/)")
    b.add_argument("--stems", nargs="+", default=None, help="take stems to use (default: every still there)")
    b.add_argument("--targets", required=True, help="the site's I1 <site>_targets.json")
    b.add_argument("--registration", default=None, help="I2 file (default: the one the targets file names)")
    b.add_argument("--outlines", default=None, help="rebuild from an outlines file (no clicking)")
    b.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    s = sub.add_parser("section", help="sectioning lesion mask from slice photos")
    s.add_argument("--site", required=True)
    s.add_argument("--photos", nargs="+", default=None, help="slice photos in cutting order")
    s.add_argument("--mm-per-px", type=float, default=None, help="photo scale, mm per pixel (isotropic)")
    s.add_argument("--spacing-mm", type=float, default=None, help="slice spacing, mm")
    s.add_argument("--fiducial-section", type=int, default=None, help="0-based slice holding the fiducial")
    s.add_argument("--cut-axis", default=None, help="signed A axis normal to the slices, e.g. +y")
    s.add_argument("--image-right", default=None, help="signed A axis along photo right, e.g. +x")
    s.add_argument("--image-down", default=None, help="signed A axis along photo down, e.g. +z")
    s.add_argument("--outlines", default=None, help="rebuild from an outlines file (no clicking)")
    s.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    m = sub.add_parser("summary", help="time, dose and Dice per arm (CSV + figure)")
    m.add_argument("--arm", nargs="+", action="append", required=True, metavar="ARM SITE TREAT_RUN",
                   help="ARM SITE RUN [RUN ...]: the site's treat run, or its resumed chain in order")
    m.add_argument("--mask-dir", required=True, help="folder with <site>_lesion_<method>.npz")
    m.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    a = ap.parse_args(argv)
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})")
    if a.cmd == "bmode":
        if a.stills is None and a.outlines is None:
            ap.error("bmode needs --stills (to outline) or --outlines (to rebuild)")
        return cmd_bmode(a)
    if a.cmd == "section":
        if a.photos is None and a.outlines is None:
            ap.error("section needs --photos (to outline) or --outlines (to rebuild)")
        return cmd_section(a)
    return cmd_summary(a)


if __name__ == "__main__":
    main()
