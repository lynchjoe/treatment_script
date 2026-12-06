"""S1: the rigid registration T_AW (pigMotion world W -> array frame A) from cavitation clouds,
or from stated probe geometry before any cloud is fired.

Clouds are fired at commanded points in A (CLOUD_POINTS_A_MM, DESIGN.md S1) and imaged at the
pigMotion probe angles (``ge_capture.py stills``). The commanded points are read from the
``clouds_<HHMMSS>.json`` fire_clouds.py wrote, not from the table here: what went into the fit is
what was fired. A cloud whose entry there is not ``completed`` (or is missing) is refused; the
file's path and sha256 go into the I2 output. Each cloud is located in W, then T_AW is the
least-squares rotation + translation (Kabsch, no scale, det +1) taking the W points onto the
commanded A points. Output is the I2 file ``registration_<HHMMSS>.json`` (DESIGN.md 9).

How a cloud's W position is obtained. One pigMotion session per cloud, over that cloud's still
clips (one per angle). In each video, pick the frame where the cloud shows best as the START frame,
set the END frame equal to it (so the common length is 1 and frame 0 is the only frame to label;
pigmotion/session.py ``available_length`` / ``required_indices``), click the cloud centre, label +x
on the ~0 deg video exactly as for the target session, and save the session (or export). This file
reads the session's k = 0 clicks; nothing of pigMotion's fusion is used for clouds. Chosen over a
click tool of this experiment's own because the clouds and the target then go through the same
click UI, the same +x / flip_y labelling and the same file format, which is what makes their W
coordinates comparable (and pigMotion already exists and is tested); the cost is five short
sessions. The same clips can serve every cloud when one clip per angle shows all five marks.

W, exactly as pigMotion defines it (pigmotion/fusion.py module docstring and ``lateral_axes``,
fusion.py:75-78; session.py ``x_sign`` and ``flip_y``): depth (image down) is +z; video i at angle
theta_i has lateral axis a_i = (cos theta_i, s sin theta_i, 0), s = -1 if flip_y; the lateral
coordinate along it is u = x_sign * (image-right displacement), x_sign = -1 when +x was labelled
on the image's left. pigMotion itself only ever reports displacements from frame 0. An ABSOLUTE
position needs an origin, which this file fixes as: the probe's rotation axis at the probe face.
For a click (x, y) in video i the GE sidecar gives probe lateral l and depth d in mm
(ge_capture.pixel_to_probe_mm), and
    x_sign * (l - l_axis) = a_i . p_xy        d = p_z
so p is the least-squares solution over the videos that clicked it (>= 2 non-parallel axes).
``l_axis`` is the probe lateral coordinate of the rotation axis: ASSUMED 0 (the probe-face centre)
unless ``apply_axis_offset``. It is also FITTED jointly over all clouds (unknowns: each cloud's
(x, y) and one l_axis, needs >= 3 distinct angles) and reported; applying it is a choice, recorded
as ``axis_offset_mm_applied`` so targets.py uses the same origin. A wrong l_axis shifts each view
along its own a_i. When every point (clouds and fiducial) is clicked in the same set of views, the
least-squares position of each is biased by one and the same W vector, which T_AW's translation
absorbs exactly: the registration RMS stays at zero, the target in A is unaffected, and only the
per-view lateral residuals show it (an 0.8 mm offset over 0/30/../150 deg leaves 0.53 mm per view).
It matters when the view sets differ (a view missing for one point), which is when to apply it.

The probe axis prior. The probe holder is fixed with its axis along the array z axis (DESIGN.md
D5), the probe looking the same way as the array (PROBE_AXIS_A: W +z = A +z). The free fit does not
use it; it reports the angle between R e_z and PROBE_AXIS_A, warns above PROBE_AXIS_TOL_DEG and
REFUSES above MIRROR_REFUSE_DEG. That refusal is the handedness check. A mirrored W (wrong flip_y,
or +x labelled on the wrong side) cannot be fitted by a rotation, and the det +1 fit's best
compromise flips W +z towards A -z: a depth excursion would come out inverted in A. With coplanar
clouds (the five at A z = 0) the mirror costs no residual at all -- a rotation through 180 deg
about an in-plane axis reproduces the reflection exactly -- so the axis angle is the only signal;
the two clouds at A z = +-5 mm (zp, zn) make the set non-coplanar, so a mirror also shows up as
residual. Both checks are kept. ``refusals`` recomputes the refusal conditions from an I2 dict, so
targets.py refuses a mirrored or degenerate I2 even if it was written some other way.

A second fit constrained to the prior (W z = A z exactly, rotation about z only) is always computed
and written alongside; ``fit="axis"`` makes it the one in ``T_AW``. With clouds +-5 mm apart and
~0.3 mm location noise the free fit's tilt is uncertain by a few degrees, which the constrained fit
removes if the holder is trusted.

Degenerate cloud sets. Three or more clouds on one line leave the rotation about that line free
(the fit returns an arbitrary one at zero RMS), so the commanded points must spread off their
best-fit line by at least COLLINEAR_MIN_M (RMS distance from it, = second singular value of the
centred points / sqrt(n)). Any one of the seven default clouds can be lost and the rest still pass.

Stated geometry (``geometric_registration``, the ``geometry`` subcommand). Before any cloud, an I2
file can be written from the bench as stated: the probe's depth axis lies on the array z axis looking
along A +z (PROBE_AXIS_A) and the probe rotates about it; the array origin is on that axis at depth D
below the probe face; at angle 0 the image side labelled +x in pigMotion points along A +x; and at
90 deg that side points along A +y (flip_y off) or A -y (flip_y on). In W as defined above, u is the
displacement towards the +x-labelled side whichever side that is (x_sign absorbs it; pigMotion
README: "the +x label ... sets the sign of image-right"), so W +x = a_0 = A +x for either label side;
W +z = depth = A +z; and with flip_y matching the rotation sense, a_90 = (0, s, 0) is the labelled
side at 90 deg, so W +y = A +y. Hence R = I and, since the array origin is W (0, 0, D),
t = (0, 0, -D). The file records ``source`` = SOURCE_GEOMETRY, the stated numbers, no clouds and no
RMS; ``axis_offset_mm_applied`` is 0 (the rotation axis at the probe-face centre). A lateral offset
of the array origin from the rotation axis would only add -(o_x, o_y) to t, but the stated bench has
none and nothing measures it, so it is not offered. What this file cannot know: a holder that is
tilted or off-axis, a depth that is not D, or a rotation sense stated wrongly (W then mirrored
against A). The cloud registration measures all of these; a geometric I2 assumes them away.
``refusals`` skips the collinearity check for it (no clouds) and checks only that T_AW's rotation
is proper and keeps W depth on PROBE_AXIS_A's side.

Units: files hold metres (``_m``); clicks and geometry are worked in mm and converted.

Run::

    python registration.py --clouds-json save_data/<day>/clouds_HHMMSS.json \
                           --cloud c0=PATH --cloud xp=PATH --cloud xn=PATH --cloud yp=PATH --cloud yn=PATH \
                           --cloud zp=PATH --cloud zn=PATH
    python registration.py ... --fit axis --apply-axis-offset
    python registration.py geometry --origin-depth-mm 77.5 --x-positive left --no-flip-y [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import ge_capture  # noqa: E402

# ---- clouds ------------------------------------------------------------------------
CLOUD_POINTS_A_MM   = {"c0": (0.0, 0.0, 0.0),             # mm in A, DESIGN.md S1, PLACEHOLDER offsets
                       "xp": (5.0, 0.0, 0.0),
                       "xn": (-5.0, 0.0, 0.0),
                       "yp": (0.0, 5.0, 0.0),
                       "yn": (0.0, -5.0, 0.0),
                       "zp": (0.0, 0.0, 5.0),
                       "zn": (0.0, 0.0, -5.0)}

# ---- checks ------------------------------------------------------------------------
PROBE_AXIS_A        = (0.0, 0.0, 1.0)                     # W +z (depth) in A: probe looks along array +z
PROBE_AXIS_TOL_DEG  = 5.0                                 # deg, warned above, PLACEHOLDER
MIRROR_REFUSE_DEG   = 90.0                                # deg, free-fit probe axis this far from PROBE_AXIS_A: W mirrored, refused
COLLINEAR_MIN_M     = 1.0e-3                              # m, RMS spread of the commanded points off their best line, refused below
RMS_WARN_M          = 0.5e-3                              # m, registration RMS flagged above, PLACEHOLDER
VIEW_RESIDUAL_WARN_MM = 1.0                               # mm, one view's lateral residual flagged above
GEOMETRY_RTOL       = 1e-6                                # sidecars of one session must agree to this

SCHEMA              = "VPETS_motion_comp/registration/1"
SOURCE_CLOUDS       = "clouds"                            # I2 ``source``: fitted to fired clouds (absent in older files)
SOURCE_GEOMETRY     = "stated geometry"                   # I2 ``source``: written from the stated bench, no clouds


# ---- pigMotion files ---------------------------------------------------------------
def read_pigmotion(path: str, require_x_label: bool = True) -> dict:
    """A pigMotion session file or export JSON, reduced to what positions need.

    The export JSON holds the session under "session" (pigmotion/export.py
    ``write_metadata_json``); a saved session is that dict itself (session.py ``to_dict``).

    :param path: ``*.json`` from pigMotion (session save or export)
    :type path: str
    :param require_x_label: refuse a session whose +x side was never labelled (x_sign would
        silently default to +1, session.py ``x_sign``)
    :type require_x_label: bool
    :returns: path, base_dir, x_sign (+1 / -1), flip_y, x_positive, use_end_frames, smoothing,
        and videos: list of {path, angle_deg, start, end, fps, clicks {k: (x, y) px}}
    :rtype: dict
    """
    with open(path) as fh:
        d = json.load(fh)
    s = d["session"] if isinstance(d, dict) and "session" in d else d
    if not isinstance(s, dict) or "videos" not in s:
        raise ValueError(f"{path}: not a pigMotion session or export JSON")
    xp = s.get("x_positive")
    if require_x_label and xp not in ("left", "right"):
        raise ValueError(f"{path}: +x direction not labelled in pigMotion (Orientation step); W would be unsigned")
    base = os.path.dirname(os.path.abspath(path))
    vids = []
    for v in s["videos"]:
        p = v["path"]
        if not os.path.exists(p) and v.get("relpath"):
            cand = os.path.normpath(os.path.join(base, v["relpath"]))
            p = cand if os.path.exists(cand) else p
        vids.append({"path": p, "angle_deg": float(v["angle_deg"]), "start": v.get("start"), "end": v.get("end"),
                     "fps": v.get("fps"),
                     "clicks": {int(k): (float(xy[0]), float(xy[1])) for k, xy in (v.get("clicks") or {}).items()}})
    return {"path": os.path.abspath(path), "base_dir": base, "x_sign": -1 if xp == "left" else 1,
            "flip_y": bool(s.get("flip_y", False)), "x_positive": xp, "use_end_frames": bool(s.get("use_end_frames")),
            "smoothing": s.get("smoothing"), "videos": vids}


def lateral_axes(angles_deg: "np.ndarray | list[float]", flip_y: bool = False) -> np.ndarray:
    """pigMotion's lateral axes in W x-y (copy of pigmotion/fusion.py:75-78, its single convention).

    :param angles_deg: probe angles
    :type angles_deg: array-like (V,), deg
    :param flip_y: pigMotion's flip_y
    :type flip_y: bool
    :returns: unit axes (V, 2)
    :rtype: np.ndarray
    """
    t = np.radians(np.asarray(angles_deg, float))
    return np.stack([np.cos(t), (-1 if flip_y else 1) * np.sin(t)], axis=-1)


def session_geometry(pm: dict) -> dict:
    """The GE geometry shared by every video of a session; refuses sessions mixing geometries.

    :param pm: read_pigmotion output
    :type pm: dict
    :returns: the common sidecar geometry
    :rtype: dict
    """
    geoms = [(v["path"], ge_capture.read_sidecar(v["path"])["geometry"]) for v in pm["videos"]]
    p0, g0 = geoms[0]
    for p, g in geoms[1:]:
        for k in ("origin_m", "dir1_m", "dir2_m", "image_size_px"):
            if not np.allclose(g[k], g0[k], rtol=GEOMETRY_RTOL, atol=1e-12):
                raise ValueError(f"{os.path.basename(p)} and {os.path.basename(p0)} differ in {k}: one session's clips "
                                 "must share depth, width and image size (pixels are fused across videos)")
    return g0


def views_at(pm: dict, k: int = 0) -> list[dict]:
    """Every video's click at slice k, in probe mm through its GE sidecar.

    :param pm: read_pigmotion output
    :type pm: dict
    :param k: slice index (0: the frame each video's start points at)
    :type k: int
    :returns: per clicked video: name, angle_deg, click_px (x, y), lateral_mm, depth_mm
    :rtype: list[dict]
    """
    out = []
    for v in pm["videos"]:
        if k not in v["clicks"]:
            continue
        side = ge_capture.read_sidecar(v["path"])
        if abs(float(side["angle_deg"]) - v["angle_deg"]) > 1e-6:
            print(f"WARNING {os.path.basename(v['path'])}: pigMotion angle {v['angle_deg']:g} deg, "
                  f"captured as {side['angle_deg']:g} deg; using pigMotion's")
        lat, dep = ge_capture.pixel_to_probe_mm(side["geometry"], v["clicks"][k])
        out.append({"name": os.path.basename(v["path"]), "angle_deg": v["angle_deg"],
                    "click_px": list(v["clicks"][k]), "lateral_mm": float(lat), "depth_mm": float(dep)})
    return out


def locate_w(views: list[dict], x_sign: int, flip_y: bool, axis_offset_mm: float = 0.0) -> dict:
    """Absolute W position of one point from its clicks (module docstring, "W").

    :param views: views_at output for the point
    :type views: list[dict]
    :param x_sign: pigMotion x_sign
    :type x_sign: int
    :param flip_y: pigMotion flip_y
    :type flip_y: bool
    :param axis_offset_mm: probe lateral coordinate of the rotation axis
    :type axis_offset_mm: float, mm
    :returns: p_W_m (3,) m, lateral_residual_mm (V,), depth_spread_mm, n_views
    :rtype: dict
    """
    if len(views) < 2:
        raise ValueError(f"{len(views)} view(s): need >= 2 videos at different angles to fix x and y")
    A = lateral_axes([v["angle_deg"] for v in views], flip_y)                       # (V, 2)
    if np.linalg.matrix_rank(A, tol=1e-6) < 2:
        raise ValueError("all views share one lateral axis (angles equal mod 180): x, y undetermined")
    u = x_sign * (np.array([v["lateral_mm"] for v in views]) - axis_offset_mm)       # (V,) mm
    xy, *_ = np.linalg.lstsq(A, u, rcond=None)
    z = np.array([v["depth_mm"] for v in views])                                      # (V,) mm
    return {"p_W_m": np.array([xy[0], xy[1], z.mean()]) * 1e-3, "lateral_residual_mm": A @ xy - u,
            "depth_spread_mm": float(np.ptp(z)), "n_views": len(views)}


def fit_axis_offset(view_sets: list[list[dict]], x_sign: int, flip_y: bool) -> float:
    """Probe lateral coordinate of the rotation axis, fitted jointly over several points.

    Unknowns: each point's (x, y) and one offset; x_sign * l = a_i . p + x_sign * l_axis.

    :param view_sets: views_at output per point
    :type view_sets: list[list[dict]]
    :param x_sign: pigMotion x_sign
    :type x_sign: int
    :param flip_y: pigMotion flip_y
    :type flip_y: bool
    :returns: l_axis, or NaN when fewer than 3 distinct angles make it unidentifiable
    :rtype: float, mm
    """
    rows, rhs, n = [], [], len(view_sets)
    angles = set()
    for j, views in enumerate(view_sets):
        A = lateral_axes([v["angle_deg"] for v in views], flip_y)                   # (V, 2)
        for a, v in zip(A, views):
            r = np.zeros(2 * n + 1)
            r[2 * j:2 * j + 2] = a
            r[-1] = x_sign
            rows.append(r)
            rhs.append(x_sign * v["lateral_mm"])
            angles.add(round(v["angle_deg"] % 180.0, 6))
    M = np.array(rows)
    if len(angles) < 3 or np.linalg.matrix_rank(M) < M.shape[1]:
        return float("nan")
    sol, *_ = np.linalg.lstsq(M, np.array(rhs), rcond=None)
    return float(sol[-1])


# ---- fits --------------------------------------------------------------------------
def kabsch(P_W: np.ndarray, P_A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares rigid (R, t), det R = +1, with P_A ~ P_W @ R.T + t.

    :param P_W: points in W (n, 3), n >= 3 not collinear
    :type P_W: np.ndarray, m
    :param P_A: the same points in A (n, 3)
    :type P_A: np.ndarray, m
    :returns: R (3, 3), t (3,) m
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    cw, ca = P_W.mean(0), P_A.mean(0)
    H = (P_W - cw).T @ (P_A - ca)                                                     # (3, 3)
    U, _S, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    return R, ca - R @ cw


def fit_about_axis(P_W: np.ndarray, P_A: np.ndarray,
                   axis_A: "tuple[float, float, float]" = PROBE_AXIS_A) -> tuple[np.ndarray, np.ndarray]:
    """Rigid fit with W +z held on ``axis_A``: a 2-D Kabsch about that axis plus a translation.

    :param P_W: points in W (n, 3), n >= 2 distinct in x-y
    :type P_W: np.ndarray, m
    :param P_A: the same points in A (n, 3)
    :type P_A: np.ndarray, m
    :param axis_A: direction W +z must map to, (3,) unit
    :type axis_A: sequence of 3 float
    :returns: R (3, 3), t (3,) m
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    ez = np.asarray(axis_A, float) / np.linalg.norm(axis_A)
    Q = _rotation_taking(np.array([0.0, 0.0, 1.0]), ez)                              # W z -> axis_A
    Pq = P_W @ Q.T
    cq, ca = Pq.mean(0), P_A.mean(0)
    B = _basis_perp(ez)                                                                # (2, 3) in-plane basis of A
    a2, w2 = (P_A - ca) @ B.T, (Pq - cq) @ B.T                                         # (n, 2)
    H = w2.T @ a2
    phi = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    Rz = _rotation_about(ez, phi)
    R = Rz @ Q
    return R, ca - R @ P_W.mean(0)


def _rotation_taking(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction a onto direction b (Rodrigues; 180 deg about a perpendicular).

    :param a: from, (3,)
    :type a: np.ndarray
    :param b: to, (3,)
    :type b: np.ndarray
    :returns: rotation (3, 3)
    :rtype: np.ndarray
    """
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        p = _basis_perp(a)[0]
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def _basis_perp(n: np.ndarray) -> np.ndarray:
    """Orthonormal (e1, e2) perpendicular to n with e2 = n x e1, so (e1, e2, n) is right-handed.

    :param n: direction, (3,)
    :type n: np.ndarray
    :returns: (2, 3)
    :rtype: np.ndarray
    """
    n = n / np.linalg.norm(n)
    t = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, t)
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(n, e1)])


def _rotation_about(n: np.ndarray, phi: float) -> np.ndarray:
    """Right-handed rotation by phi about n (Rodrigues).

    :param n: axis, (3,)
    :type n: np.ndarray
    :param phi: angle
    :type phi: float, rad
    :returns: rotation (3, 3)
    :rtype: np.ndarray
    """
    n = n / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(phi) * K + (1 - np.cos(phi)) * K @ K


def homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """4x4 from (R, t).

    :param R: rotation (3, 3)
    :type R: np.ndarray
    :param t: translation (3,)
    :type t: np.ndarray, m
    :rtype: np.ndarray (4, 4)
    """
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def apply_T(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Map points through a 4x4 transform.

    :param T: (4, 4) W -> A
    :type T: np.ndarray
    :param p: points (n, 3) or (3,)
    :type p: np.ndarray, m
    :returns: mapped points, same shape
    :rtype: np.ndarray, m
    """
    p = np.asarray(p, float)
    return (p.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(p.shape)


def _axis_angle_deg(R: np.ndarray) -> float:
    """Angle between R e_z (W depth in A) and PROBE_AXIS_A.

    :param R: rotation W -> A (3, 3)
    :type R: np.ndarray
    :rtype: float, deg
    """
    ez = R @ np.array([0.0, 0.0, 1.0])
    ref = np.asarray(PROBE_AXIS_A, float) / np.linalg.norm(PROBE_AXIS_A)
    return float(np.degrees(np.arccos(np.clip(ez @ ref, -1.0, 1.0))))


# ---- registration ------------------------------------------------------------------
def line_spread_m(P_A: np.ndarray) -> float:
    """RMS distance of points from their best-fit line (second singular value of the centred set / sqrt(n)).

    :param P_A: points (n, 3)
    :type P_A: np.ndarray, m
    :rtype: float, m
    """
    sv = np.linalg.svd(P_A - P_A.mean(0), compute_uv=False)
    return float(sv[1] / np.sqrt(len(P_A))) if len(sv) > 1 else 0.0


def refusals(reg: dict) -> list[str]:
    """Conditions under which an I2 registration must not be used (module docstring).

    :param reg: register, geometric_registration or read_registration output
    :type reg: dict
    :returns: reasons, empty when usable
    :rtype: list[str]
    """
    out = []
    src = reg.get("source", SOURCE_CLOUDS)
    if src == SOURCE_GEOMETRY:
        # no clouds: collinearity and the free-fit axis angle do not exist; judge T_AW's rotation itself
        R = np.asarray(reg["T_AW"], float)[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-9) or np.linalg.det(R) < 0:
            out.append("T_AW's rotation is not a proper rotation (W mirrored against A, or the file was edited)")
        elif _axis_angle_deg(R) > MIRROR_REFUSE_DEG:
            out.append(f"T_AW puts W depth {_axis_angle_deg(R):.1f} deg from PROBE_AXIS_A (> {MIRROR_REFUSE_DEG:g})")
        return out
    if src != SOURCE_CLOUDS:
        return [f"unknown registration source {src!r}"]
    P_A = np.array([c["commanded_A_m"] for c in reg["clouds"]], float)        # (n, 3) m
    if len(P_A) < 3 or line_spread_m(P_A) < COLLINEAR_MIN_M:
        out.append(f"commanded clouds are collinear or too few ({len(P_A)} clouds, spread off their line "
                   f"{line_spread_m(P_A) * 1e3 if len(P_A) >= 2 else 0:.2f} mm < {COLLINEAR_MIN_M * 1e3:g} mm): "
                   "the rotation about that line is undetermined")
    ang = float(reg["probe_axis_angle_free_deg"])
    if ang > MIRROR_REFUSE_DEG:
        out.append(f"free fit puts W depth {ang:.1f} deg from PROBE_AXIS_A (> {MIRROR_REFUSE_DEG:g}): W is mirrored "
                   "against A -- check flip_y and the +x label in every pigMotion session (or the probe faces the array)")
    return out


def register(clouds: list[dict], fit: str = "free", apply_axis_offset: bool = False) -> dict:
    """Locate every cloud in W, fit T_AW both ways, and assemble the I2 content.

    :param clouds: per cloud {"label", "commanded_A_m" (3,) m, "pigmotion" path}; >= 3 clouds
    :type clouds: list[dict]
    :param fit: "free" (Kabsch) or "axis" (W z held on PROBE_AXIS_A) for ``T_AW``
    :type fit: str
    :param apply_axis_offset: use the fitted rotation-axis offset for the W origin
    :type apply_axis_offset: bool
    :returns: I2 dict (numpy arrays inside; write_registration serialises)
    :rtype: dict
    """
    if fit not in ("free", "axis"):
        raise ValueError(f"fit {fit!r}: 'free' or 'axis'")
    if len(clouds) < 3:
        raise ValueError(f"{len(clouds)} clouds: need >= 3 (not collinear) to fix a rotation")
    P_cmd = np.stack([np.asarray(c["commanded_A_m"], float) for c in clouds])         # (n, 3) m
    if line_spread_m(P_cmd) < COLLINEAR_MIN_M:
        raise ValueError(f"commanded clouds are collinear (spread off their line {line_spread_m(P_cmd) * 1e3:.2f} mm "
                         f"< {COLLINEAR_MIN_M * 1e3:g} mm): the rotation about that line is undetermined")
    pms = [read_pigmotion(c["pigmotion"]) for c in clouds]
    conv = {(pm["x_sign"], pm["flip_y"]) for pm in pms}
    if len(conv) != 1:
        raise ValueError(f"cloud sessions disagree on (x_sign, flip_y): {sorted(conv)}; label them identically")
    x_sign, flip_y = conv.pop()
    view_sets = [views_at(pm, 0) for pm in pms]
    geoms = [session_geometry(pm) for pm in pms]
    off_fit = fit_axis_offset(view_sets, x_sign, flip_y)
    if apply_axis_offset and not np.isfinite(off_fit):
        raise ValueError("axis offset not identifiable (needs >= 3 distinct angles); run without apply_axis_offset")
    off = off_fit if apply_axis_offset else 0.0
    located = [locate_w(vs, x_sign, flip_y, off) for vs in view_sets]
    P_W = np.stack([l["p_W_m"] for l in located])                                     # (n, 3) m
    P_A = np.stack([np.asarray(c["commanded_A_m"], float) for c in clouds])           # (n, 3) m
    fits = {}
    for name, fn in (("free", kabsch), ("axis", fit_about_axis)):
        R, t = fn(P_W, P_A)
        res = P_W @ R.T + t - P_A                                                      # (n, 3) m
        fits[name] = {"T": homogeneous(R, t), "res": res, "rms": float(np.sqrt((res ** 2).sum(1).mean())),
                      "axis_deg": _axis_angle_deg(R)}
    use = fits[fit]
    warn = []
    if use["rms"] > RMS_WARN_M:
        warn.append(f"RMS {use['rms'] * 1e3:.2f} mm > {RMS_WARN_M * 1e3:.2f} mm")
    if PROBE_AXIS_TOL_DEG < fits["free"]["axis_deg"] <= MIRROR_REFUSE_DEG:
        warn.append(f"free fit puts the probe axis {fits['free']['axis_deg']:.1f} deg from PROBE_AXIS_A")
    for c, l in zip(clouds, located):
        bad = np.abs(l["lateral_residual_mm"]) > VIEW_RESIDUAL_WARN_MM
        if bad.any():
            warn.append(f"cloud {c['label']}: {int(bad.sum())} view(s) off by > {VIEW_RESIDUAL_WARN_MM} mm laterally")
    g0 = geoms[0]
    out = {
        "schema": SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": SOURCE_CLOUDS, "fit": fit, "T_AW": use["T"], "rms_m": use["rms"], "max_residual_m": float(np.linalg.norm(use["res"], axis=1).max()),
        "T_AW_free": fits["free"]["T"], "rms_free_m": fits["free"]["rms"],
        "T_AW_axis": fits["axis"]["T"], "rms_axis_m": fits["axis"]["rms"],
        "probe_axis_A": list(PROBE_AXIS_A), "probe_axis_angle_free_deg": fits["free"]["axis_deg"],
        "W": {"x_sign": x_sign, "flip_y": flip_y,
              "origin": "probe rotation axis at the probe face: GE lateral axis_offset_mm_applied, depth 0",
              "axis_offset_mm_applied": off, "axis_offset_mm_fitted": off_fit,
              "mm_per_px_mean": g0["mm_per_px_mean"], "axes": "pigMotion: z = depth, lateral a_i = (cos t, s sin t)"},
        "clouds": [{"label": c["label"], "commanded_A_m": P_A[j], "located_W_m": P_W[j],
                    "fitted_A_m": P_W[j] @ use["T"][:3, :3].T + use["T"][:3, 3],
                    "residual_vec_m": use["res"][j], "residual_m": float(np.linalg.norm(use["res"][j])),
                    "n_views": located[j]["n_views"], "view_lateral_residual_mm": located[j]["lateral_residual_mm"],
                    "depth_spread_mm": located[j]["depth_spread_mm"], "views": view_sets[j],
                    "pigmotion": pms[j]["path"]} for j, c in enumerate(clouds)],
        "warnings": warn,
    }
    bad = refusals(out)
    if bad:
        raise ValueError("registration refused: " + "; ".join(bad))
    return out


def geometric_registration(origin_depth_mm: float, x_positive: str, flip_y: bool) -> dict:
    """I2 content from the stated bench geometry, no clouds (module docstring, "Stated geometry"):
    T_AW = (R = I, t = (0, 0, -origin_depth_mm)).

    :param origin_depth_mm: depth of the array origin (geometric focus) below the probe face, on the
        probe's rotation axis
    :type origin_depth_mm: float, mm
    :param x_positive: image side labelled +x in pigMotion, the side that points along A +x at 0 deg
    :type x_positive: str, "left" or "right"
    :param flip_y: pigMotion flip_y that matches the probe's rotation sense: True when, at 90 deg, the
        +x-labelled side points along A -y
    :type flip_y: bool
    :returns: I2 dict (numpy arrays inside; write_registration serialises)
    :rtype: dict
    :raises ValueError: x_positive not left/right, a depth that is not finite and positive, or
        PROBE_AXIS_A not A +z (R = I relies on it)
    """
    if x_positive not in ("left", "right"):
        raise ValueError(f"x_positive {x_positive!r}: 'left' or 'right'")
    if not (np.isfinite(origin_depth_mm) and origin_depth_mm > 0):
        raise ValueError(f"origin depth {origin_depth_mm} mm: must be finite and > 0")
    if not np.allclose(PROBE_AXIS_A, (0.0, 0.0, 1.0)):
        raise ValueError(f"PROBE_AXIS_A = {PROBE_AXIS_A}: the stated geometry (R = I) assumes the probe looks along A +z")
    T = homogeneous(np.eye(3), np.array([0.0, 0.0, -origin_depth_mm * 1e-3]))          # (4, 4) m
    x_sign = -1 if x_positive == "left" else 1
    return {
        "schema": SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": SOURCE_GEOMETRY, "T_AW": T, "rms_m": None, "probe_axis_A": list(PROBE_AXIS_A),
        "stated": {"origin_depth_mm": float(origin_depth_mm), "x_positive": x_positive, "flip_y": bool(flip_y),
                   "meaning": "probe depth axis on the array z axis looking along A +z, rotating about it; array "
                              "origin on that axis origin_depth_mm below the probe face; at 0 deg the image side "
                              "labelled +x (x_positive) points along A +x; at 90 deg it points along A -y if "
                              "flip_y else A +y; no lateral offset of the array origin from the rotation axis"},
        "limits": "not measured: a tilted or off-axis holder, a wrong depth, or a wrongly stated rotation sense "
                  "goes undetected; the cloud registration measures them",
        "W": {"x_sign": x_sign, "flip_y": bool(flip_y),
              "origin": "probe rotation axis at the probe face: GE lateral axis_offset_mm_applied, depth 0",
              "axis_offset_mm_applied": 0.0, "axis_offset_mm_fitted": None,
              "axes": "pigMotion: z = depth, lateral a_i = (cos t, s sin t)"},
        "warnings": [],
    }


def w_labelling(reg: dict) -> str:
    """The pigMotion labelling an I2 file's W assumes, in the operator's terms (for refusal messages).

    :param reg: register, geometric_registration or read_registration output
    :type reg: dict
    :rtype: str
    """
    side = "left" if reg["W"]["x_sign"] == -1 else "right"
    src = reg.get("source", SOURCE_CLOUDS)
    return (f"+x labelled on the image {side} (x_sign {reg['W']['x_sign']:+d}), flip_y {bool(reg['W']['flip_y'])}"
            f" ({src})")


def write_registration(reg: dict, out_dir: str) -> str:
    """Write I2 as ``registration_<HHMMSS>.json``, or ``registration_geometry_<HHMMSS>.json`` for a
    stated-geometry file (``_<k>`` if that exists; never overwrites).

    :param reg: register or geometric_registration output
    :type reg: dict
    :param out_dir: directory (created if missing)
    :type out_dir: str
    :returns: path written
    :rtype: str
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = ("registration_geometry_" if reg.get("source") == SOURCE_GEOMETRY else "registration_") \
        + datetime.datetime.now().strftime("%H%M%S")
    path, k = os.path.join(out_dir, stem + ".json"), 1
    while os.path.exists(path):
        k += 1
        path = os.path.join(out_dir, f"{stem}_{k}.json")
    with open(path, "x") as fh:
        json.dump(reg, fh, indent=1, default=ge_capture._json_default)
    return path


def read_registration(path: str) -> dict:
    """Load I2; T_AW (and, from clouds, the two fits) as (4, 4) arrays.

    :param path: registration_<HHMMSS>.json or registration_geometry_<HHMMSS>.json
    :type path: str
    :rtype: dict
    """
    with open(path) as fh:
        d = json.load(fh)
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')!r}, expected {SCHEMA!r}")
    for k in ("T_AW", "T_AW_free", "T_AW_axis"):
        if k in d:
            d[k] = np.asarray(d[k], float)
    d["path"] = os.path.abspath(path)
    return d


def read_clouds_record(path: str, labels: list[str]) -> dict:
    """Commanded points of the fired clouds, from fire_clouds.py's ``clouds_<HHMMSS>.json``.

    :param path: the clouds json
    :type path: str
    :param labels: cloud labels to register
    :type labels: list[str]
    :returns: points {label: (3,) m in A}, path (absolute), sha256, params (the parameter set fired)
    :rtype: dict
    :raises ValueError: a label not in the file, fired more than once, or not completed
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    rec = json.loads(raw)
    by = {}
    for c in rec.get("clouds", []):
        by.setdefault(c["label"], []).append(c)
    bad = []
    for lab in labels:
        got = by.get(lab, [])
        if len(got) != 1:
            bad.append(f"{lab}: {len(got)} entries")
        elif not got[0].get("completed"):
            bad.append(f"{lab}: not completed (aborted mid-cloud)")
    if bad:
        raise ValueError(f"{path}: clouds refused: " + "; ".join(bad))
    return {"points": {lab: np.asarray(by[lab][0]["point_A_m"], float) for lab in labels},
            "path": os.path.abspath(path), "sha256": hashlib.sha256(raw).hexdigest(), "params": rec.get("params")}


def report(reg: dict) -> str:
    """Human-readable summary: per-cloud residuals, RMS of both fits, axis check, warnings; for a
    stated-geometry file, the stated numbers, T_AW and the checks that do not apply.

    :param reg: register, geometric_registration or read_registration output
    :type reg: dict
    :rtype: str
    """
    if reg.get("source") == SOURCE_GEOMETRY:
        st, T = reg["stated"], np.asarray(reg["T_AW"], float)
        lines = [f"T_AW from STATED GEOMETRY (no clouds): R = I, t = {np.round(T[:3, 3] * 1e3, 3).tolist()} mm",
                 f"  stated: array origin {st['origin_depth_mm']:g} mm below the probe face on the rotation axis; "
                 f"+x labelled on the image {st['x_positive']} = A +x at 0 deg; flip_y {st['flip_y']} "
                 f"(at 90 deg the +x side points along A {'-y' if st['flip_y'] else '+y'})",
                 f"  pigMotion must be labelled the same: {w_labelling(reg)}",
                 "  not checked (no clouds): cloud count / collinearity, registration RMS, the free-fit mirror "
                 "check; only T_AW's rotation is checked (refusals)",
                 f"  {reg['limits']}"]
        return "\n".join(lines + [f"WARNING {w}" for w in reg["warnings"]])
    lines = [f"T_AW ({reg['fit']} fit): RMS {reg['rms_m'] * 1e3:.3f} mm, max {reg['max_residual_m'] * 1e3:.3f} mm",
             f"  free fit RMS {reg['rms_free_m'] * 1e3:.3f} mm, probe axis {reg['probe_axis_angle_free_deg']:.2f} deg "
             f"from A {tuple(reg['probe_axis_A'])}; axis-held fit RMS {reg['rms_axis_m'] * 1e3:.3f} mm",
             f"  rotation-axis offset fitted {reg['W']['axis_offset_mm_fitted']:.3f} mm, "
             f"applied {reg['W']['axis_offset_mm_applied']:.3f} mm"]
    for c in reg["clouds"]:
        lr = np.abs(np.asarray(c["view_lateral_residual_mm"], float))
        lines.append(f"  {c['label']:>4}: residual {c['residual_m'] * 1e3:.3f} mm over {c['n_views']} views "
                     f"(worst view {lr.max():.2f} mm, depth spread {c['depth_spread_mm']:.2f} mm)")
    lines += [f"WARNING {w}" for w in reg["warnings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line (module docstring).

    :param argv: arguments (None: sys.argv)
    :type argv: list[str] or None
    :returns: exit code
    :rtype: int
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["geometry"]:
        return main_geometry(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 epilog="registration.py geometry --help: an I2 file from stated geometry, no clouds")
    ap.add_argument("--cloud", action="append", required=True, metavar="LABEL=PIGMOTION_JSON",
                    help="one pigMotion session/export per cloud; LABEL as in the clouds json")
    ap.add_argument("--clouds-json", required=True, help="clouds_<HHMMSS>.json written by fire_clouds.py")
    ap.add_argument("--fit", choices=("free", "axis"), default="free", help="which fit goes into T_AW")
    ap.add_argument("--apply-axis-offset", action="store_true", help="use the fitted rotation-axis offset")
    ap.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    a = ap.parse_args(argv)
    from common import config as C, runfile
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})")
    pairs = [s.partition("=")[::2] for s in a.cloud]
    try:
        fired = read_clouds_record(a.clouds_json, [lab for lab, _ in pairs])
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    clouds = [{"label": lab, "commanded_A_m": fired["points"][lab], "pigmotion": path} for lab, path in pairs]
    reg = register(clouds, fit=a.fit, apply_axis_offset=a.apply_axis_offset)
    reg["clouds_json"] = {k: fired[k] for k in ("path", "sha256", "params")}
    reg["save_dir"] = C.SAVE_DIR
    if a.out_dir is None:
        a.out_dir = runfile.day_dir(C.SAVE_DIR)
    path = write_registration(reg, a.out_dir)
    print(report(reg))
    print(f"wrote {path}")
    return 0


def main_geometry(argv: list[str]) -> int:
    """``registration.py geometry``: write geometric_registration's I2 file (module docstring).

    :param argv: arguments after ``geometry``
    :type argv: list[str]
    :returns: exit code
    :rtype: int
    """
    ap = argparse.ArgumentParser(prog="registration.py geometry",
                                 description="I2 from stated probe geometry, no clouds (module docstring)")
    ap.add_argument("--origin-depth-mm", type=float, required=True,
                    help="array origin (focus) below the probe face, on the rotation axis, mm")
    ap.add_argument("--x-positive", choices=("left", "right"), required=True,
                    help="image side labelled +x in pigMotion; it points along A +x at 0 deg")
    ap.add_argument("--flip-y", action=argparse.BooleanOptionalAction, required=True,
                    help="pigMotion flip_y: on when, at 90 deg, the +x-labelled side points along A -y")
    ap.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    a = ap.parse_args(argv)
    from common import config as C, runfile
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})")
    try:
        reg = geometric_registration(a.origin_depth_mm, a.x_positive, a.flip_y)
    except ValueError as exc:
        ap.error(str(exc))
    reg["save_dir"] = C.SAVE_DIR
    path = write_registration(reg, a.out_dir or runfile.day_dir(C.SAVE_DIR))
    print(report(reg))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
