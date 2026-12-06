"""S1 / S2 imaging: B-mode clips and stills from the GE scanner over ethernet, written for pigMotion.

One clip per hand-set probe angle (DESIGN.md S2), or a short still clip of the cavitation clouds
(S1). Each take writes, side by side, with ``<stem> = <angle:03d>_<tag>``:

* ``<stem>.mp4``      H.264 of the B-mode frames (cartesian level unless chosen otherwise,
                      "Processing"), the file pigMotion imports. pigMotion reads the probe
                      angle from the leading number of the name
                      (pigmotion/session.py:43 ``_LEADING_NUM``, ``parse_leading_number``).
* ``<stem>.ge.json``  sidecar: geometry (mm per pixel, image origin), per-frame timestamps, probe
                      and stream metadata, angle, kind, the arm-run file the clip belongs to and,
                      when that file can be read, its breathing path (``arm_breathing``: whether
                      per-breath variation was on, the excursion length; arm_run_breathing).
* ``<stem>.npz``      the frames as received (uint8, lossless) and the same timestamps: the record
                      the mp4 is a lossy view of (SAVE_RAW_NPZ).
* ``<stem>.appapi``   live scanner only: the scanner's own recording through
                      ``IStreamingSerializer`` (RECORD_NATIVE), reopenable with PyAppAPI.

Nothing is ever overwritten (treatment_script CLAUDE.md 3). If any file of ``<stem>`` exists the
take is written as ``<stem>_r2`` (then ``_r3`` ...), and every file is written whole to a temp name
and then moved to its final one by runfile.link_into_place (a hard link; a check-then-rename on
exFAT), so an existing file is refused rather than replaced and no final name ever holds a partial
file. The sidecar is linked first and the mp4 last, so an mp4 never exists
without its sidecar (targets.py and registration.py refuse an mp4 without one; pigMotion itself
would import it regardless, so that refusal is the only guard).

Arm-run link (S2 clips). Every clip names the arm-run file it was recorded during, typed per clip
(no default; ``none`` records the clip as unlinked). Before the take is written the link is
checked (check_arm_link): the run closed cleanly (root attr ``aborted`` False), it has a resp
phase, its recorded probe angle (motion_runs s2 ``--angle``) equals the clip's, and either every
frame's ``host_time_s`` lies inside the run's wall-clock window (root ``created_utc`` to
``closed_utc``, or the file's mtime when the run file has no ``closed_utc``: "clip_in_run") or the
clip holds the whole of the run's breathing motion, the arm log's first departure from home to its
last return (arm_motion_utc: "motion_in_clip", a one-breath run inside a longer clip). Which held is
recorded as ``arm_link.placement``, with where the breath sits in the clip. A refused link is asked again. A retake
keeps the angle as the leading number, so pigMotion parses it; importing both takes of one angle
into one pigMotion session makes the filename angles non-unique, and pigMotion then silently falls
back to fixed spacing (session.py ``apply_filename_angles``). Import one take per angle.

A lesion-scan run (lesion_scan.py ``scan``: phase meta kind "lesion_scan", one constant-speed sweep)
links by the same rules with the sweep in place of the breathing motion: "clip_in_run", or
"sweep_in_clip" when the clip holds the whole sweep and its lead and tail stills (scan_sweep_window,
from the arm log, widened by the phase meta's lead_s / tail_s). The
placement of either case records where the sweep lies in the clip (``sweep_s_from_clip_start``).

A clip captured on another machine (the Linux capture box, whose clock is not synced to the Mac
the arm runs are recorded on) is captured unlinked (``none``) and linked after transfer:
``clock-offset`` measures that machine's clock against this one over ssh (measure_clock_offset,
remote minus local, at the start and end of the session), and ``link`` runs the same checks on
``host_time_s - offset_s`` (check_arm_times; offset_at interpolates between two measurements) and
writes ``<stem>.link.json`` (link_after_transfer). The sidecar is never modified, so both machines'
copies stay identical; readers take the arm run from the sidecar, else the link file (arm_fields).

Why PyAppAPI's ``Session`` directly, not labModules' ``openScanner("ge")``. ``GEScanner._connect``
(labModules/ultrasound/ge.py:129-158) always builds an ``AuthProvider`` and has no ``auth=False``
switch. On macOS that connect is refused up front (``SecureStreamingUnsupported``: the macOS
HostLoader has no TLS network loader, PyAppAPI FINDINGS 2 and README "A segfault the binding
refuses to trigger"), so from a Mac it cannot reach the scanner at all; the Linux and Windows
HostLoaders have TLS, so there it can, but only with a login. It also needs the ``labModules`` package
importable, which this venv does not have. What GEScanner learned on the rig is kept here:
the cartesian stream (no overlays, exact bounding box), poll the frame index before fetching
pixels (ge.py:181-206: fetching every check lost up to 5 % of frames at 46 fps), release each
frame object, square pixels sized from the field of view (ge.py:105-112). The synthetic
cine loop is stepped by hand, as ge.py:183-189 does (the synthetic stream does not advance on its own). Adding
``auth=False`` to GEScanner upstream would let this module switch.

Connection. Authenticated where this machine's HostLoader has TLS (Linux, Windows), unauthenticated
where it does not (macOS), unless ``--auth`` / ``--no-auth`` says otherwise; ``--auth`` on macOS is
refused before anything reaches the network. The authenticated connect is GEScanner's
(ge.py:129-157): an ``AuthProvider`` whose password and PIN are callables, so they are asked for
only if the host asks -- ``$GE_PASSWORD`` / ``$GE_PIN`` when set, else typed at the terminal (the
first connection from a machine asks for the PIN shown on the GE screen) -- and a connect timeout
of CONNECT_TIMEOUT_AUTH_S to leave time for that. Neither value is ever printed or logged. Before
PyAppAPI loads, prepare_environment selects Qt's xcb platform and, on a shell without one (ssh),
borrows the desktop's X display: the host library does its scan conversion in OpenGL.

Geometry. The cartesian stream rasterises the movie's bounding box (``Cart2dGeomData``: origin,
dir1 = lateral, dir2 = depth, metres) onto W x H pixels. With (x, y) continuous image coordinates
in pixels, pixel edges at integers, x right and y down -- the coordinates pigMotion stores for a
click (pigmotion/gui/imageview.py:158-161 maps widget <-> image with the pixmap drawn from 0 to W)
-- the probe-frame position is ``origin + (x / W) dir1 + (y / H) dir2``. Pixel centres sit at
x = c + 0.5, as labModules' ``ImageGeometry.fromBoundingBox`` (labModules/ultrasound/base.py:61-68).
GE puts the probe frame's origin at the centre of the probe face (labModules base.py docstring;
the synthetic box is symmetric, origin x = -width / 2), so lateral 0 is the face centre. Which image
column is the probe's ROTATION axis is an assumption of registration.py, not of this file.

The operator's left/right flip is never applied to cartesian pixels (PyAppAPI FINDINGS 14), so the
mp4 is always in probe coordinates whatever the scanner display shows. On a live scanner
``PROCESSING_CARTESIAN`` may hand back a rendered movie (FINDINGS 8); its custom-resolution stream
carries the same greyscale content as RGBA and the same bounding box (FINDINGS 12), and channel 0 is
taken, as GEScanner does. ``movie_kind`` in the sidecar says which one was used.

Processing. Takes are recorded from the cartesian level by default; ``--processing rendered``
records the rendered level instead (sidecar ``scanner.processing``). The reason to: on Linux the
cartesian level of ACQUIRED data comes back as one constant value, with no error (PyAppAPI
FINDINGS 1); synthetic data is correct on both levels, so a dry run cannot show it, and hw_ge.py's
content step is what does. The rendered level is opened through ``GetStream`` at the requested
size, which matches the bounding box; the host's own ``GetDefaultStream`` does not (FINDINGS 12),
and PyAppAPI falls back to it silently when a custom size is refused. A frame size other than the
one requested is therefore that fallback, and the sidecar says so (``scanner.stream_size_as_requested``
False: mm per pixel is then not trustworthy). The rendered stream's geometry is checked against
ground truth only by H6 (docs/hardware_tests.md). Live frames are always read with
``GetCurrentFrame`` (``GetFrame(index)`` faults on a live rendered stream, FINDINGS 9); the
synthetic movie is stepped with ``GetFrame(index)``, which works on synthetic rendered streams.

Timing. pigMotion treats frames as uniform in time at the container's fps (pigmotion/video.py:100,
fusion lam = smoothing * fps^4). Every received frame is written once, at the median scanner
frame interval; the true per-frame times are in the sidecar (``host_time_s`` = ``time.time()``
at receipt, comparable with other processes' logs; ``host_perf_s``; ``scanner_time_s``;
``scanner_index``, whose gaps are dropped frames). The display/pipeline latency between the
scanner seeing a frame and its receipt here is NOT measured (labModules ultrasound README
"Latency"); it only matters if clips are aligned to the arm log by time.

mp4 encoding goes through the ``ffmpeg`` executable on PATH (pacman or Homebrew), fed raw grey frames on
stdin, so this module needs no cv2/imageio/av in the venv. Encoding matches what pigMotion was
measured on (pigmotion/video.py docstring: H.264, no B-frames): libx264, yuv420p, ``-bf 0``, a
keyframe every KEYFRAME_S so pigMotion's seeks decode little. Odd sizes are padded right/bottom
(yuv420p needs even sizes); padding at those edges moves no pixel, so the geometry is unchanged.
Re-opening a clip the way pigMotion does needs cv2, which lives in pigMotion's own venv:
``pigmotion_reopen`` runs pigMotion's ``VideoSource`` there in a subprocess.

Run (interactive: the operator sets the angle by hand, Enter records)::

    python ge_capture.py clips  --name site1 --seconds 12          # S2, one clip per angle
    python ge_capture.py stills --name clouds --tags c0 xp xn yp yn  # S1, per angle, per tag
    python ge_capture.py clips  --name dry --synthetic               # no scanner: PyAppAPI synthetic
    python ge_capture.py clock-offset --out DIR                      # capture box clock vs this one
    python ge_capture.py link CLIP.mp4 RUN.h5 --clock-offset START.json [END.json]
    python ge_capture.py clips  --name site1 --no-auth               # unencrypted (the default on macOS)
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, MutableMapping, Sequence

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from common import config as C  # noqa: E402


def resolve_appapi_dir(environ: Mapping[str, str], candidates: Sequence[str]) -> str:
    """The PyAppAPI directory: ``$APPAPI_DIR`` if set, else the first candidate that exists,
    else the first candidate (so an import error still names a path).

    :param environ: environment to read APPAPI_DIR from
    :type environ: mapping of str to str
    :param candidates: directories tried in order, already user-expanded
    :type candidates: sequence of str, at least one
    :rtype: str
    """
    if environ.get("APPAPI_DIR"):
        return environ["APPAPI_DIR"]
    return next((d for d in candidates if os.path.isdir(d)), candidates[0])


# ---- scanner -----------------------------------------------------------------------
GE_HOST             = "192.168.1.201:6542"                # host:port, PLACEHOLDER (labModules ultrasound README example)
GE_USER             = os.environ.get("GE_USER", "ADM")    # authenticated-connect user, PLACEHOLDER: labModules ultrasound README example ("ADM"; GEScanner's default is "edison"), confirm at the bench
APPAPI_CANDIDATES   = (os.path.expanduser("~/research/AppAPI/host/PyAppAPI"),
                       os.path.expanduser("~/pymodules/AppAPI/host/PyAppAPI"))   # PyAppAPI locations tried when APPAPI_DIR is unset
APPAPI_DIR          = resolve_appapi_dir(os.environ, APPAPI_CANDIDATES)
X11_SOCKET          = "/tmp/.X11-unix/X0"                 # desktop X server socket (display :0), borrowed over ssh
XWAYLAND_AUTH_GLOB  = "/run/user/{uid}/.mutter-Xwaylandauth.*"                   # GNOME Xwayland cookie for that display
CONNECT_TIMEOUT_S   = 30.0                                # s, unauthenticated LoadNetworkStream answer (it cannot be cancelled)
CONNECT_TIMEOUT_AUTH_S = 120.0                            # s, authenticated: a first connection waits on the operator typing the PIN (labModules ge.py uses 120)
SETTLE_S            = 8.0                                 # s, wait for frames to advance after connect (session.wait_until_streaming)
REACH_TIMEOUT_S     = 4.0                                 # s, TCP probe before the uncancellable connect
FIRST_FRAME_S       = 5.0                                 # s, first frame after the stream opens
MAX_PIXELS          = 768                                 # px, longest image side; square pixels (ge.py:105-112)
SYNTH_FPS           = 50.0                                # Hz, synthetic stepping = the synthetic movie's 0.02 s frame spacing
GEOMETRY_RTOL       = 1e-6                                # relative box change between stream open and a take that refuses the take
PROCESSING_LEVELS   = ("cartesian", "rendered")           # stream levels a take can be recorded from (module docstring, "Processing")
BLANK_FRAC_MAX      = 0.5                                 # constant-frame fraction above which a take is blank (hw_ge FAIL, targets refusal)
CONSTANT_PTP_MAX    = 2                                   # grey levels, a frame whose max - min is at most this counts as constant

# ---- takes -------------------------------------------------------------------------
CLIP_S              = 12.0                                # s, S2 clip: 3 breaths of D10's 4 s period, PLACEHOLDER
STILL_S             = 1.0                                 # s, S1 cloud still clip, PLACEHOLDER
POLL_IDLE_S         = 0.002                               # s, sleep between polls without a new frame
SAVE_RAW_NPZ        = True                                # lossless frames next to the mp4
RECORD_NATIVE       = True                                # scanner's own recording (live only)
NATIVE_MARGIN_S     = 5.0                                 # s, scanner ring buffer beyond the take length
ANGLE_STEP_DEG      = 0.1                                 # deg, angles must be multiples of this (filename label = sidecar value)

# ---- after-transfer link -----------------------------------------------------------
CAPTURE_HOST        = "liverarray@192.168.1.91"           # ssh target of the Linux capture machine (clock-offset)
CLOCK_SAMPLES       = 5                                   # remote clock readings per offset measurement
LINK_SUFFIX         = ".link.json"
LINK_SCHEMA         = "VPETS_motion_comp/ge_link/1"
CLOCK_SCHEMA        = "VPETS_motion_comp/clock_offset/1"

# ---- mp4 ---------------------------------------------------------------------------
FFMPEG_BREW         = "/opt/homebrew/bin/ffmpeg"                 # macOS Homebrew, for a PATH without it (GUI launch)
FFMPEG              = shutil.which("ffmpeg") or (FFMPEG_BREW if os.path.exists(FFMPEG_BREW) else None)   # None: not installed
MP4_CRF             = 12                                  # x264 quality, visually lossless
MP4_PRESET          = "medium"
KEYFRAME_S          = 1.0                                 # s between keyframes
SIDECAR_SUFFIX      = ".ge.json"
SCAN_EDGE_M         = 0.2e-3                              # m, a lesion-scan sweep starts/ends where the arm log is within this of -/+ half range
SCAN_STILL_IN_CLIP_S = 2.0                                # s, of each still (lead, tail) the clip must hold around the sweep
SCHEMA              = "VPETS_motion_comp/ge_clip/1"
ANISOTROPY_WARN     = 0.01                                # relative row/column pixel-size difference flagged

# ---- pigMotion (re-open check) ----------------------------------------------------
PIGMOTION_REPO      = os.environ.get("PIGMOTION_REPO", os.path.expanduser("~/research/pigMotion"))
PIGMOTION_PYTHON    = os.environ.get("PIGMOTION_PYTHON", os.path.expanduser("~/.venvs/pigMotion/bin/python"))   # has cv2; this venv does not

TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9+\-]*$")


class GEConnectError(ConnectionError):
    """The GE could not be reached or refused the stream; the message says what to check."""


@dataclass
class Clip:
    """One recorded take: frames as received plus their timestamps, geometry and metadata."""
    frames: np.ndarray                         # (n_frame, H, W) uint8
    host_time_s: np.ndarray                    # (n_frame,) time.time() at receipt
    host_perf_s: np.ndarray                    # (n_frame,) time.perf_counter() at receipt
    scanner_time_s: np.ndarray                 # (n_frame,) scanner timestamp (Image2d.time)
    scanner_index: np.ndarray                  # (n_frame,) scanner frame counter
    geometry: dict                             # geometry_from_box output
    meta: dict = field(default_factory=dict)   # source describe() output
    native: bytes = b""                        # scanner recording (live only)

    @property
    def n_frame(self) -> int:
        return int(len(self.frames))


# ---- geometry ----------------------------------------------------------------------
def geometry_from_box(origin_m: "np.ndarray | list[float]", dir1_m: "np.ndarray | list[float]",
                      dir2_m: "np.ndarray | list[float]", width_px: int, height_px: int) -> dict:
    """Sidecar geometry of a cartesian stream from its bounding box (module docstring, "Geometry").

    :param origin_m: box origin in the probe frame (lateral, depth, elevation)
    :type origin_m: sequence of 3 float, m
    :param dir1_m: lateral edge of the box (image x)
    :type dir1_m: sequence of 3 float, m
    :param dir2_m: depth edge of the box (image y)
    :type dir2_m: sequence of 3 float, m
    :param width_px: image width W
    :type width_px: int
    :param height_px: image height H
    :type height_px: int
    :returns: JSON-able geometry: box, size, mm per pixel (column, row), their mean and relative
        difference, the image x of lateral 0 (``axis_x_px``) and the image y of the face
        (``face_y_px``), and the mapping convention
    :rtype: dict
    """
    o, d1, d2 = (np.asarray(v, float)[:3] for v in (origin_m, dir1_m, dir2_m))
    col_mm = float(np.linalg.norm(d1)) * 1e3 / width_px
    row_mm = float(np.linalg.norm(d2)) * 1e3 / height_px
    mean_mm = 0.5 * (col_mm + row_mm)
    M = np.array([[d1[0] / width_px, d2[0] / height_px], [d1[1] / width_px, d2[1] / height_px]])   # (2, 2) m per px
    xy0 = np.linalg.solve(M, -o[:2])           # (2,) image (x, y) of probe (lateral 0, depth 0)
    return {
        "origin_m": o.tolist(), "dir1_m": d1.tolist(), "dir2_m": d2.tolist(),
        "image_size_px": [int(width_px), int(height_px)],
        "mm_per_px": [col_mm, row_mm], "mm_per_px_mean": mean_mm,
        "pixel_anisotropy": abs(col_mm - row_mm) / mean_mm,
        "axis_x_px": float(xy0[0]), "face_y_px": float(xy0[1]),
        "convention": ("probe_m = origin_m + (x / W) * dir1_m + (y / H) * dir2_m; (x, y) continuous image "
                       "pixels, edges at integers, x right, y down (pigMotion click coordinates); probe "
                       "lateral 0 = centre of the probe face, depth 0 = the face"),
    }


def pixel_to_probe_mm(geometry: dict, xy_px: "np.ndarray | list") -> np.ndarray:
    """Image coordinates (pigMotion click convention) to probe-frame lateral and depth.

    :param geometry: sidecar ``geometry`` (geometry_from_box)
    :type geometry: dict
    :param xy_px: points (x, y), continuous pixels, edges at integers
    :type xy_px: array-like, (n, 2) or (2,)
    :returns: (lateral, depth) per point, (n, 2) or (2,)
    :rtype: np.ndarray, mm
    """
    xy = np.asarray(xy_px, float)
    W, H = geometry["image_size_px"]
    o, d1, d2 = (np.asarray(geometry[k], float) for k in ("origin_m", "dir1_m", "dir2_m"))
    p_m = o[None, :2] + (xy.reshape(-1, 2)[:, :1] / W) * d1[None, :2] + (xy.reshape(-1, 2)[:, 1:] / H) * d2[None, :2]
    return (p_m * 1e3).reshape(xy.shape)       # (n, 2) mm


def geometry_matches(a: dict, b: dict, rtol: float = GEOMETRY_RTOL) -> bool:
    """Whether two sidecar geometries have the same box and image size.

    :param a: geometry_from_box output
    :type a: dict
    :param b: geometry_from_box output
    :type b: dict
    :param rtol: relative tolerance on the box, scaled by its largest edge
    :type rtol: float
    :rtype: bool
    """
    scale_m = max(np.linalg.norm(a["dir1_m"]), np.linalg.norm(a["dir2_m"]))
    return list(a["image_size_px"]) == list(b["image_size_px"]) and all(
        np.allclose(a[k], b[k], rtol=0.0, atol=rtol * scale_m) for k in ("origin_m", "dir1_m", "dir2_m"))


# ---- sources -----------------------------------------------------------------------
def prepare_environment(environ: MutableMapping[str, str] | None = None) -> None:
    """Display settings the GE host library needs, set before PyAppAPI (and Qt) is imported; Linux only.

    On Linux the host library does its scan conversion in OpenGL, so it needs an X display. A shell
    without one (ssh) borrows the desktop's (:0, with GNOME's Xwayland cookie when XAUTHORITY is
    unset). Qt's platform defaults to xcb: under its wayland platform labModules' GEScanner got GLX
    BadAccess (labModules ge.py ``_prepareEnvironment``). ``setdefault``, so an operator can override.

    :param environ: environment to modify (None: ``os.environ``)
    :type environ: mutable mapping of str to str or None
    :rtype: None
    """
    env = os.environ if environ is None else environ
    if not sys.platform.startswith("linux"):
        return
    if not env.get("DISPLAY") and glob.glob(X11_SOCKET):
        env["DISPLAY"] = ":0"
        cookies = sorted(glob.glob(XWAYLAND_AUTH_GLOB.format(uid=os.getuid())))
        if cookies and not env.get("XAUTHORITY"):
            env["XAUTHORITY"] = cookies[0]
    env.setdefault("QT_QPA_PLATFORM", "xcb")


def resolve_auth(auth: bool | None, synthetic: bool, tls: bool) -> bool:
    """Whether a connect authenticates: never for the synthetic movie; ``None`` means where possible.

    :param auth: True / False as asked, None for the default
    :type auth: bool or None
    :param synthetic: PyAppAPI's synthetic movie (no connect at all)
    :type synthetic: bool
    :param tls: this HostLoader can make a TLS connect (``rt.secure_streaming_supported()``)
    :type tls: bool
    :returns: False for synthetic; ``tls`` for None (authenticated on Linux / Windows, not on macOS); else ``auth``
    :rtype: bool
    """
    if synthetic:
        return False
    return bool(tls) if auth is None else bool(auth)


def auth_prompts(user: str, password: str | None = None, pin: int | str | None = None,
                 environ: Mapping[str, str] | None = None,
                 stdin: object = None) -> "tuple[Callable[[], str], Callable[[], int]]":
    """Password and PIN callables for an ``AuthProvider`` (labModules ge.py ``_connect``): called only if the host asks.

    Each returns the explicit value, else ``$GE_PASSWORD`` / ``$GE_PIN``, else asks at the terminal.
    With nobody typing (stdin not a tty) the password is "" and the PIN raises (the AuthProvider
    answers the host E_FAIL), each after a line naming the variable to set. Values are never printed.

    :param user: user name, shown in the password prompt
    :type user: str
    :param password: explicit password (None: environment, else prompt)
    :type password: str or None
    :param pin: explicit PIN (None: environment, else prompt)
    :type pin: int, str or None
    :param environ: environment read for GE_PASSWORD / GE_PIN (None: ``os.environ``)
    :type environ: mapping of str to str or None
    :param stdin: stream whose ``isatty()`` decides whether anyone can type (None: ``sys.stdin`` at call time)
    :type stdin: file-like or None
    :returns: (password callable, PIN callable)
    :rtype: tuple of two callables
    """
    env = os.environ if environ is None else environ
    pw = password if password is not None else env.get("GE_PASSWORD")
    pn = pin if pin is not None else env.get("GE_PIN")

    def interactive() -> bool:
        s = stdin if stdin is not None else sys.stdin
        return bool(s) and s.isatty()

    def password_prompt() -> str:
        if pw is not None:
            return pw
        if not interactive():
            print("the scanner asked for a password and nobody is typing here: set GE_PASSWORD", flush=True)
            return ""
        import getpass
        return getpass.getpass(f"\nThe scanner asks for a password for user {user!r} (empty if none): ")

    def pin_prompt() -> int:
        if pn is not None:
            return int(pn)
        if not interactive():
            print("the scanner asked for a PIN and nobody is typing here: set GE_PIN", flush=True)
            raise RuntimeError("PIN asked for with no terminal")
        return int(input("\nThe scanner asks for a PIN (shown on the GE screen): ").strip())

    return password_prompt, pin_prompt


def _import_appapi(appapi_dir: str = APPAPI_DIR):
    """PyAppAPI's generated api, runtime and session modules, with APPAPI_DIR on sys.path and the
    display prepared first (prepare_environment).

    :param appapi_dir: the PyAppAPI directory (holds ``appapi/``)
    :type appapi_dir: str
    :returns: (api, rt, sess)
    :rtype: tuple of modules
    """
    prepare_environment()
    if os.path.isdir(appapi_dir) and appapi_dir not in sys.path:
        sys.path.insert(0, appapi_dir)
    try:
        from appapi import _generated as api
        from appapi import runtime as rt
        from appapi import session as sess
    except ImportError as exc:
        raise ImportError(f"PyAppAPI not importable from {appapi_dir} (set APPAPI_DIR): {exc}") from None
    return api, rt, sess


def secure_streaming_supported(appapi_dir: str = APPAPI_DIR) -> bool:
    """Whether this machine's HostLoader can make an authenticated (TLS) connect at all.

    :param appapi_dir: the PyAppAPI directory
    :type appapi_dir: str
    :returns: False on macOS builds (no TLS network loader, PyAppAPI FINDINGS 2); True on Linux and Windows
    :rtype: bool
    """
    _api, rt, _sess = _import_appapi(appapi_dir)
    return bool(rt.secure_streaming_supported())


def reachable(host_port: str, timeout_s: float = REACH_TIMEOUT_S) -> None:
    """Raise GEConnectError unless something accepts TCP on host:port (labModules ge.py:160-176).

    :param host_port: "address:port"
    :type host_port: str
    :param timeout_s: TCP connect timeout
    :type timeout_s: float, s
    :rtype: None
    """
    host, _, port = host_port.partition(":")
    s = socket.socket()
    s.settimeout(timeout_s)
    try:
        s.connect((host, int(port or 6542)))
    except OSError as exc:
        raise GEConnectError(
            f"nothing is listening on {host_port} ({exc}). Check: the GE is on, out of standby and streaming; "
            "the cable; this machine has an address on the scanner's subnet; no other program holds the "
            "scanner (it takes one client)") from None
    finally:
        s.close()


class GEStream:
    """Live B-mode from the GE (or PyAppAPI's synthetic movie), cartesian or rendered, polled for new frames.

    ``auth=None`` (default) authenticates where this HostLoader has TLS (Linux, Windows) and
    connects unencrypted where it does not (macOS, PyAppAPI FINDINGS 2). ``auth=False`` is always
    unencrypted: every HostLoader has that loader, and it is the only route from macOS. ``auth=True``
    builds an AuthProvider from user and the auth_prompts callables; without TLS it is refused with
    a GEConnectError that says so, before anything reaches the host. ``self.auth`` is the resolved
    choice (resolve_auth); the synthetic movie never authenticates.
    """

    def __init__(self, host: str = GE_HOST, auth: bool | None = None, synthetic: bool = False,
                 user: str = GE_USER, password: str | None = None, pin: int | None = None,
                 max_pixels: int = MAX_PIXELS, connect_timeout_s: float | None = None,
                 appapi_dir: str = APPAPI_DIR, processing: str = "cartesian") -> None:
        """Connect and open the stream; raises GEConnectError with what to check on failure.

        :param host: "address:port" of the scanner's streaming port
        :type host: str
        :param auth: authenticated (TLS) connect; True needs a TLS loader (Linux / Windows, not macOS)
        :type auth: bool or None (None: authenticated exactly when this HostLoader has TLS)
        :param synthetic: PyAppAPI's generated movie instead of a scanner
        :type synthetic: bool
        :param user: user name for auth
        :type user: str
        :param password: password for auth (None: $GE_PASSWORD, else prompted if the host asks)
        :type password: str or None
        :param pin: PIN for auth (None: $GE_PIN, else prompted if the host asks)
        :type pin: int or None
        :param max_pixels: longest image side
        :type max_pixels: int, px
        :param connect_timeout_s: how long to wait for the connect to answer
        :type connect_timeout_s: float, s, or None (CONNECT_TIMEOUT_AUTH_S authenticated, else CONNECT_TIMEOUT_S)
        :param appapi_dir: the PyAppAPI directory
        :type appapi_dir: str
        :param processing: stream level, one of PROCESSING_LEVELS (module docstring, "Processing")
        :type processing: str
        :rtype: None
        """
        if processing not in PROCESSING_LEVELS:
            raise ValueError(f"processing {processing!r} not in {PROCESSING_LEVELS}")
        self.host, self.synthetic, self.processing = host, bool(synthetic), processing
        self.api, self.rt, self.sess = _import_appapi(appapi_dir)
        self.appapi_dir = appapi_dir
        self._last_index = None
        self._synth_i = 0                      # synthetic frames delivered (its index and clock)
        self._synth_next_s = None
        self.connect_s = float("nan")
        self.rt.load()
        tls = bool(self.rt.secure_streaming_supported())
        self.auth = resolve_auth(auth, self.synthetic, tls)
        if connect_timeout_s is None:
            connect_timeout_s = CONNECT_TIMEOUT_AUTH_S if self.auth else CONNECT_TIMEOUT_S
        if self.auth and not tls:
            raise GEConnectError(
                "authenticated connect is impossible from this machine: its AppAPI HostLoader has no TLS "
                "network loader (PyAppAPI SecureStreamingUnsupported, FINDINGS 2; every macOS build). Use "
                "auth=False (unencrypted; the scanner must allow it) or capture from a Linux/Windows machine")
        self.session = self.sess.Session()
        try:
            if self.synthetic:
                self.session.load_synthetic()
            else:
                self._connect(user, password, pin, connect_timeout_s)
            self._open_stream(max_pixels)
        except BaseException:
            self.close()
            raise

    def _connect(self, user: str, password: str | None, pin: int | None, timeout_s: float) -> None:
        """reachable(), then Session.connect with or without auth; errors become GEConnectError.

        :rtype: None
        """
        reachable(self.host)
        provider = None
        if self.auth:
            provider = self.sess.AuthProvider(user, *auth_prompts(user, password, pin))
        t0 = time.perf_counter()
        try:
            self.session.connect(self.host, auth=provider if self.auth else False, settle=SETTLE_S,
                                 timeout=timeout_s)
        except TimeoutError as exc:
            hint = ("authenticated: was the PIN typed in time, and are user / password right?" if self.auth else
                    "With auth=False a scanner that requires login may simply never answer: check its "
                    "remote-streaming setting allows unencrypted clients")
            raise GEConnectError(f"{exc}. {hint}") from None
        except self.rt.AppApiError as exc:
            asked = f" (host asked for: {', '.join(provider.calls) or 'nothing'})" if provider is not None else ""
            raise GEConnectError(f"the GE refused the stream (auth={self.auth}): {exc}{asked}") from None
        self.connect_s = time.perf_counter() - t0

    def _open_stream(self, max_pixels: int) -> None:
        """Stream at ``self.processing``, square even-sized pixels; waits for the first frame.

        :rtype: None
        """
        api = self.api
        level = {"cartesian": api.PROCESSING_CARTESIAN, "rendered": api.PROCESSING_RENDERED}[self.processing]
        kind, movie = self.session.displayable_movie(0, level)
        if movie is None:
            raise GEConnectError(f"the scanner offers no {self.processing} 2D movie (is it in B-mode, and unfrozen?)")
        self.movie, self.movie_kind = movie, int(kind)
        box = self._box()
        width_mm = float(np.linalg.norm(box["dir1"])) * 1e3
        depth_mm = float(np.linalg.norm(box["dir2"])) * 1e3
        px_mm = max(width_mm, depth_mm) / max_pixels
        W = 2 * max(1, int(round(width_mm / px_mm / 2)))
        H = 2 * max(1, int(round(depth_mm / px_mm / 2)))
        self.stream, _g, _k = self.session.open_stream(0, level, (W, H))
        if self.stream is None:
            raise GEConnectError(f"open_stream returned no stream for the {self.processing} movie")
        first, deadline = None, time.perf_counter() + FIRST_FRAME_S
        while first is None and time.perf_counter() < deadline:
            first = self.poll()
            if first is None:
                time.sleep(POLL_IDLE_S)
        if first is None:
            raise GEConnectError(f"stream opened but sent no frame in {FIRST_FRAME_S:.0f} s (scanner frozen?)")
        H1, W1 = first[0].shape
        self.size_as_requested = (W1, H1) == (W, H)       # False: host default stream, box not its geometry (FINDINGS 12)
        self._geometry = geometry_from_box(box["origin"], box["dir1"], box["dir2"], W1, H1)

    def _box(self) -> dict:
        """Bounding box of the movie, metres.

        :rtype: dict of (3,) arrays origin, dir1, dir2
        """
        import ctypes
        box = self.api.Cart2dGeomData()
        self.rt.check(self.movie.GetBoundingBox(ctypes.byref(box)), "GetBoundingBox")
        return {k: np.array(list(getattr(box, k)), float) for k in ("origin", "dir1", "dir2")}

    def poll(self) -> "tuple[np.ndarray, float, float, float, int] | None":
        """Newest frame if it is new, else None (index first, pixels only for a new one).

        Synthetic: frames on a fixed SYNTH_FPS schedule (no drift from fetch time); the "scanner"
        index and clock count delivered frames, since the movie's own wrap at its end every 51 frames.

        :returns: (frame (H, W) uint8, host time.time() s, host perf_counter s, scanner time s, scanner index)
        :rtype: tuple or None
        """
        if self.synthetic:
            now = time.perf_counter()
            if self._synth_next_s is None:
                self._synth_next_s = now
            if now < self._synth_next_s:
                return None
            self._synth_next_s += 1.0 / SYNTH_FPS
            begin, end = self.session.frame_range(self.stream)
            f = self.session.frame(self.stream, begin + self._synth_i % max(end - begin, 1))
            self._synth_i += 1
            a = f.array[..., 0] if f.array.ndim == 3 else f.array
            return a, time.time(), now, self._synth_i / SYNTH_FPS, self._synth_i
        import ctypes
        api, rt = self.api, self.rt
        index, out = ctypes.c_int32(), ctypes.c_void_p()
        hr = self.stream.GetCurrentFrame(ctypes.byref(index), ctypes.byref(out))
        if rt.failed(hr) or not out.value:
            return None
        try:
            if index.value == self._last_index:
                return None
            self._last_index = index.value
            image = api.Image2d()
            rt.check(api.IImage2dFrame(out.value).GetData(ctypes.byref(image)), "GetData")
            a = self.sess.image2d_to_numpy(image)
            host_s, perf_s = time.time(), time.perf_counter()
            return (a[..., 0] if a.ndim == 3 else a), host_s, perf_s, float(image.time), int(index.value)
        finally:
            rt.release(out.value)

    def geometry(self) -> dict:
        """Sidecar geometry of the stream as opened (geometry_from_box).

        :rtype: dict
        """
        return dict(self._geometry)

    def check_geometry(self) -> None:
        """Re-read the bounding box; raise if depth or width changed since the stream was opened.

        A depth or width change keeps the requested frame size, so only the box shows it; the
        sidecar would otherwise carry a stale mm per pixel.

        :rtype: None
        """
        box = self._box()
        W, H = self._geometry["image_size_px"]
        now = geometry_from_box(box["origin"], box["dir1"], box["dir2"], W, H)
        if not geometry_matches(now, self._geometry):
            raise RuntimeError(
                f"the scanner's field of view changed since connecting ({self._geometry['mm_per_px_mean']:.4f} -> "
                f"{now['mm_per_px_mean']:.4f} mm/px, box {np.round(np.array(now['dir1_m']) * 1e3, 2)} / "
                f"{np.round(np.array(now['dir2_m']) * 1e3, 2)} mm): every clip of a set must share depth and width. "
                "Restore the setting, or reconnect and start a new set")

    def frozen(self) -> bool | None:
        """True while the operator has frozen the scanner; None when unknown (synthetic).

        :rtype: bool or None
        """
        return None if self.synthetic else self.session.frozen

    def describe(self) -> dict:
        """Probe, stream and connection metadata for the sidecar.

        :rtype: dict
        """
        return {"source": "synthetic" if self.synthetic else "live", "host": None if self.synthetic else self.host,
                "auth": self.auth, "processing": self.processing, "stream_size_as_requested": self.size_as_requested,
                "movie_kind": self.movie_kind,
                "movie_kind_name": {self.api.IMAGE_MOVIE_2D: "cartesian 2D",
                                    self.api.IMAGE_MOVIE_RENDERED: "rendered"}.get(self.movie_kind, "?"),
                "probe": self.session.movie_metadata(self.movie), "stream": self.session.stream_metadata(self.stream),
                "view_settings_flip_lr_ud": list(self.session.view_settings()), "is_live": self.session.is_live,
                "connect_s": self.connect_s, "appapi_dir": self.appapi_dir}

    def native_start(self, seconds: float) -> bool:
        """Start the scanner's own recording; False (not an error) where unavailable.

        :param seconds: ring buffer length
        :type seconds: float, s
        :rtype: bool
        """
        if self.synthetic:
            return False
        try:
            self.session.start_recording(seconds)
            return True
        except (NotImplementedError, self.rt.AppApiError) as exc:
            print(f"  native recording unavailable: {exc}")
            return False

    def native_stop(self) -> bytes:
        """Stop the scanner's recording and return it (empty if none).

        :rtype: bytes
        """
        return self.session.stop_recording() if self.session.recording else b""

    def close(self) -> None:
        """Hand the stream back to the scanner (it takes one client).

        :rtype: None
        """
        s, self.session = getattr(self, "session", None), None
        if s is not None:
            s.close()

    def __enter__(self) -> "GEStream":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---- recording ---------------------------------------------------------------------
def record(source, duration_s: float, native: bool = False) -> Clip:
    """Poll ``source`` for ``duration_s`` and keep every new frame.

    A source is anything with ``poll()`` (GEStream.poll's tuple or None), ``geometry()`` and
    ``describe()``; ``native_start`` / ``native_stop`` are used when ``native`` and present.

    :param source: frame source
    :type source: GEStream or compatible
    :param duration_s: recording length
    :type duration_s: float, s
    :param native: also take the scanner's own recording
    :type native: bool
    :returns: the take
    :rtype: Clip
    """
    rows = []
    check = getattr(source, "check_geometry", None)
    if check is not None:
        check()
    started = native and hasattr(source, "native_start") and source.native_start(duration_s + NATIVE_MARGIN_S)
    t_end = time.perf_counter() + duration_s
    while time.perf_counter() < t_end or not rows:
        f = source.poll()
        if f is None:
            if not rows and time.perf_counter() > t_end + FIRST_FRAME_S:
                raise RuntimeError(f"no frame in {duration_s + FIRST_FRAME_S:.0f} s: scanner frozen or stream lost")
            time.sleep(POLL_IDLE_S)
            continue
        rows.append(f)
    raw = source.native_stop() if started else b""
    if check is not None:
        check()
    shapes = {r[0].shape for r in rows}
    if len(shapes) != 1:
        raise RuntimeError(f"frame size changed during the take {sorted(shapes)}: depth or zoom changed? retake")
    H, W = shapes.pop()
    if [W, H] != list(source.geometry()["image_size_px"]):
        raise RuntimeError(f"frames are {W}x{H} px but the stream was opened at {source.geometry()['image_size_px']}")
    return Clip(frames=np.stack([r[0] for r in rows]).astype(np.uint8),    # (n_frame, H, W)
                host_time_s=np.array([r[1] for r in rows]), host_perf_s=np.array([r[2] for r in rows]),
                scanner_time_s=np.array([r[3] for r in rows]), scanner_index=np.array([r[4] for r in rows], np.int64),
                geometry=source.geometry(), meta=source.describe(), native=raw)


def pixel_stats(frames: np.ndarray, ptp_max: int = CONSTANT_PTP_MAX) -> dict:
    """Pixel content of a take: whether frames hold an image or one value (PyAppAPI FINDINGS 1).

    :param frames: the take's frames as received
    :type frames: np.ndarray, (n_frame, H, W) uint8
    :param ptp_max: a frame whose max - min is at most this counts as constant
    :type ptp_max: int, grey levels
    :returns: ``first`` / ``middle`` / ``last``: {"index", "min", "max", "mean", "std"} over that
        frame's pixels; ``constant_fraction``: fraction of frames that are constant; ``all_constant``
    :rtype: dict
    """
    f = np.asarray(frames)
    if f.ndim != 3 or not len(f):
        raise ValueError(f"frames must be (n_frame, H, W) with n_frame >= 1, got {f.shape}")
    flat = f.reshape(len(f), -1)                                            # (n_frame, H * W)
    ptp = flat.max(axis=1).astype(int) - flat.min(axis=1).astype(int)       # (n_frame,)
    const = ptp <= ptp_max                                                  # (n_frame,)
    one = lambda i: {"index": int(i), "min": int(flat[i].min()), "max": int(flat[i].max()),
                     "mean": float(flat[i].mean()), "std": float(flat[i].std())}
    return {"first": one(0), "middle": one(len(f) // 2), "last": one(len(f) - 1),
            "constant_fraction": float(const.mean()), "all_constant": bool(const.all()), "ptp_max": int(ptp_max)}


def nominal_fps(clip: Clip) -> float:
    """Frame rate written into the mp4: median scanner interval, else median host interval.

    :param clip: the take
    :type clip: Clip
    :returns: frames per second (SYNTH_FPS for a one-frame take)
    :rtype: float, Hz
    """
    for t in (clip.scanner_time_s, clip.host_perf_s):
        dt = np.diff(np.asarray(t, float))
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt):
            return float(1.0 / np.median(dt))
    return SYNTH_FPS


def timing_summary(clip: Clip) -> dict:
    """Frame-rate and delivery statistics of a take (dropped frames = scanner index gaps).

    :param clip: the take
    :type clip: Clip
    :returns: n_frame, fps_nominal, scanner / host interval median and spread (s), dropped
        frames, max index step, host - scanner clock offset spread (s)
    :rtype: dict
    """
    di = np.diff(clip.scanner_index)
    dts, dth = np.diff(clip.scanner_time_s), np.diff(clip.host_perf_s)
    off = clip.host_perf_s - clip.scanner_time_s
    f = lambda a, fn: float(fn(a)) if len(a) else float("nan")
    return {"n_frame": clip.n_frame, "fps_nominal": nominal_fps(clip),
            "scanner_dt_median_s": f(dts, np.median), "scanner_dt_std_s": f(dts, np.std),
            "host_dt_median_s": f(dth, np.median), "host_dt_std_s": f(dth, np.std), "host_dt_max_s": f(dth, np.max),
            "dropped_frames": int(np.sum(np.clip(di - 1, 0, None))) if len(di) else 0,
            "max_index_step": int(di.max()) if len(di) else 0,
            "host_minus_scanner_spread_s": f(off - off[0], np.ptp) if len(off) else float("nan")}


# ---- files -------------------------------------------------------------------------
def angle_label(angle_deg: float) -> str:
    """Leading-number label of a take: ``000``..``359``, one decimal if not whole (``012.5``).

    The label must read back as exactly the angle stored in the sidecar, so an angle that is not a
    multiple of ANGLE_STEP_DEG (one decimal) is refused rather than rounded, and so is anything
    outside [0, 360), pigMotion's filename-angle range (359.96 would round to "360.0").

    :param angle_deg: probe angle
    :type angle_deg: float, deg
    :rtype: str
    """
    a = float(angle_deg)
    if not np.isfinite(a) or not (0.0 <= a < 360.0):
        raise ValueError(f"angle {angle_deg} outside [0, 360): pigMotion ignores filename angles outside it")
    n = int(round(a / ANGLE_STEP_DEG))
    if abs(n * ANGLE_STEP_DEG - a) > 1e-9 or n * ANGLE_STEP_DEG >= 360.0:
        raise ValueError(f"angle {angle_deg}: give it to {ANGLE_STEP_DEG:g} deg (the file name carries one decimal)")
    return f"{n // 10:03d}" if n % 10 == 0 else f"{n // 10:03d}.{n % 10}"


def _stem_files(out_dir: str, stem: str) -> list[str]:
    return [os.path.join(out_dir, stem + s) for s in (".mp4", SIDECAR_SUFFIX, ".npz", ".appapi")]


def free_stem(out_dir: str, angle_deg: float, tag: str) -> str:
    """``<angle>_<tag>``, or ``_r2``, ``_r3``, ... if any file of that stem exists.

    :param out_dir: directory of the take
    :type out_dir: str
    :param angle_deg: probe angle
    :type angle_deg: float, deg
    :param tag: label after the angle (letters, digits, + and -)
    :type tag: str
    :returns: a stem none of whose files exist
    :rtype: str
    """
    if not TAG_RE.match(tag):
        raise ValueError(f"tag {tag!r}: use letters, digits, '+' and '-' only")
    base = f"{angle_label(angle_deg)}_{tag}"
    stem, k = base, 1
    while any(os.path.exists(p) for p in _stem_files(out_dir, stem)):
        k += 1
        stem = f"{base}_r{k}"
    return stem


def sidecar_path(video_path: str) -> str:
    """The sidecar of an mp4: ``<stem>.ge.json`` next to it.

    :param video_path: path of ``<stem>.mp4``
    :type video_path: str
    :rtype: str
    """
    root, _ext = os.path.splitext(video_path)
    return root + SIDECAR_SUFFIX


def read_sidecar(video_path: str) -> dict:
    """Load the sidecar of an mp4 (raises FileNotFoundError naming it).

    :param video_path: path of ``<stem>.mp4``
    :type video_path: str
    :rtype: dict
    """
    p = sidecar_path(video_path)
    if not os.path.exists(p):
        raise FileNotFoundError(f"no GE sidecar {p} for {video_path}: was this clip written by ge_capture.py?")
    with open(p) as fh:
        d = json.load(fh)
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{p}: schema {d.get('schema')!r}, expected {SCHEMA!r}")
    return d


def link_path(video_path: str) -> str:
    """The after-transfer link file of an mp4: ``<stem>.link.json`` next to it (link_after_transfer).

    :param video_path: path of ``<stem>.mp4``
    :type video_path: str
    :rtype: str
    """
    root, _ext = os.path.splitext(video_path)
    return root + LINK_SUFFIX


def read_link(video_path: str) -> dict | None:
    """Load the after-transfer link file of an mp4.

    :param video_path: path of ``<stem>.mp4``
    :type video_path: str
    :returns: the link file's dict; None when the clip has none
    :rtype: dict or None
    """
    p = link_path(video_path)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        d = json.load(fh)
    if d.get("schema") != LINK_SCHEMA:
        raise ValueError(f"{p}: schema {d.get('schema')!r}, expected {LINK_SCHEMA!r}")
    return d


def arm_fields(video_path: str, side: dict) -> tuple:
    """The clip's arm run: from its sidecar when the sidecar names one (linked at capture), else from
    its link file (linked after transfer), else none.

    :param video_path: path of ``<stem>.mp4``
    :type video_path: str
    :param side: read_sidecar of the clip
    :type side: dict
    :returns: (arm_run as named, arm_breathing); (None, None) for an unlinked clip
    :rtype: tuple
    :raises ValueError: the sidecar names an arm run and a link file exists too (ambiguous)
    """
    link = read_link(video_path)
    if side.get("arm_run") is not None:
        if link is not None:
            raise ValueError(f"{video_path}: its sidecar links {side['arm_run']!r} and {link_path(video_path)} links "
                             f"{link['arm_run']!r}: which arm run is unknown")
        return side["arm_run"], side.get("arm_breathing")
    if link is not None:
        return link["arm_run"], link["arm_breathing"]
    return None, None


def resolve_arm_run(arm_run: str | None, clip_dir: str) -> str | None:
    """Path of an arm-run file named in a sidecar: as given, else in the clip's directory or its parent.

    :param arm_run: file name or path as the operator typed it (None: none)
    :type arm_run: str or None
    :param clip_dir: directory of the clip (``<day>/ge_<name>``; its parent is the day folder)
    :type clip_dir: str
    :returns: an existing path, or None
    :rtype: str or None
    """
    if not arm_run:
        return None
    for p in (arm_run, os.path.join(clip_dir, arm_run), os.path.join(os.path.dirname(clip_dir), arm_run)):
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


def sha256_file(path: str, chunk_b: int = 1 << 24) -> str:
    """:param path: file
    :type path: str
    :param chunk_b: read size, bytes
    :type chunk_b: int
    :returns: hex sha256 of the file's bytes, read in chunks
    :rtype: str
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_b), b""):
            h.update(block)
    return h.hexdigest()


def _utc_s(iso: str) -> float:
    """:param iso: ISO-8601 time with a zone
    :type iso: str
    :returns: POSIX time (``time.time()`` scale)
    :rtype: float, s
    """
    return datetime.datetime.fromisoformat(iso).timestamp()


def arm_run_breathing(path: str) -> dict | None:
    """The breathing path an arm-run file says it ran (common/runfile.py phase attr trajectory_meta),
    with the run's recorded probe angle, abort flag and wall-clock window; or its lesion-scan sweep.

    S2 clips must come from ``breathing.imaging_trajectory_no_variation`` (DESIGN.md D10): pigMotion
    aligns every angle's clip at its start frame and assumes the same breath in each. The first
    phase whose trajectory_meta has kind "resp" or "lesion_scan" is read; a lesion scan has no breath
    (move_s, period_s, dwell_s, cycles and breath_variation None) and carries ``sweep`` (the
    phase meta: axis_unit, half_range_m, speed_m_s, sweep_s). ``angle_deg`` is the ``angle_deg`` of the
    run's params (motion_runs s2 --angle; None in a run without one). ``aborted`` is the root attr
    (None when absent). The window runs from root ``created_utc`` to ``closed_utc``, else to the
    file's mtime (the last write, at close).

    :param path: run file (.h5)
    :type path: str
    :returns: path, phase, kind ("resp" or "lesion_scan"), breath_variation (bool), move_s (one
        excursion, s), period_s, dwell_s, cycles, angle_deg, aborted, window_utc_s [t0, t1] (POSIX s;
        None if created_utc is absent), and ``sweep`` for a lesion scan; None if the file has neither
        phase kind or cannot be read as a run file
    :rtype: dict or None
    """
    try:
        import h5py
        with h5py.File(path, "r") as fh:
            a = fh.attrs
            params = json.loads(a.get("params", "{}"))
            angles = [v["angle_deg"] for v in params.values() if isinstance(v, dict) and "angle_deg" in v]
            created, closed = a.get("created_utc"), a.get("closed_utc")
            window = None
            if created:
                window = [_utc_s(str(created)), _utc_s(str(closed)) if closed else os.path.getmtime(path)]
            aborted = None if "aborted" not in a else bool(a["aborted"])
            for name, grp in fh.get("phases", {}).items():
                meta = json.loads(grp.attrs.get("trajectory_meta", "{}"))
                common = {"path": os.path.abspath(path), "phase": name, "kind": meta.get("kind"),
                          "angle_deg": float(angles[0]) if len(angles) == 1 else None,
                          "aborted": aborted, "window_utc_s": window}
                if meta.get("kind") == "lesion_scan":
                    return {**common, "breath_variation": None, "move_s": None, "period_s": None,
                            "dwell_s": None, "cycles": None,
                            "sweep": {k: meta.get(k) for k in ("axis", "axis_unit", "half_range_m", "speed_m_s",
                                                               "sweep_s", "lead_s", "tail_s")}}
                if meta.get("kind") == "resp":
                    return {"path": os.path.abspath(path), "phase": name, "kind": "resp",
                            "breath_variation": bool(meta.get("breath_variation", True)),
                            "move_s": meta.get("move_s"), "period_s": meta.get("period_s"),
                            "dwell_s": meta.get("dwell_s"), "cycles": meta.get("cycles"),
                            "angle_deg": float(angles[0]) if len(angles) == 1 else None,
                            "aborted": aborted, "window_utc_s": window}
    except (OSError, ValueError, KeyError):
        return None
    return None


def check_arm_link(path: str, clip: Clip, angle_deg: float) -> dict:
    """Refuse a clip -> arm-run link that is not provably the run the clip was recorded during
    (module docstring, "Arm-run link"); check_arm_times on the clip's own host_time_s.

    :param path: resolved arm-run file
    :type path: str
    :param clip: the take
    :type clip: Clip
    :param angle_deg: the clip's probe angle
    :type angle_deg: float, deg
    :returns: arm_run_breathing of the run, with ``placement`` (check_arm_times)
    :rtype: dict
    :raises ValueError: as check_arm_times
    """
    return check_arm_times(path, clip.host_time_s, angle_deg)


def check_arm_times(path: str, host_time_s: "np.ndarray | list[float]", angle_deg: float) -> dict:
    """check_arm_link's checks on frame times given directly: on the Mac's clock, so a clip captured
    on another machine is corrected by the clock offset first (link_after_transfer).

    The clip is placed one of two ways, recorded as the returned ``placement``. "clip_in_run": every
    frame lies inside the run's window (a short clip during a long run; ``clip_s_from_run_start``).
    Else "motion_in_clip": the clip holds the whole of the run's breathing motion (arm_motion_utc,
    allowing for its anchor slack; ``motion_s_from_clip_start`` says where in the clip the breath is),
    as for a one-breath run inside a longer clip. A clip holding only part of the motion is refused.
    A lesion-scan run is placed the same way with its sweep plus the lead and tail stills either side
    of it (the sweep meta's ``lead_s`` / ``tail_s``; 0 when absent) as the motion ("sweep_in_clip"),
    and either case then records ``sweep_s_from_clip_start`` (in "clip_in_run" only when the arm log
    places the sweep).

    :param path: resolved arm-run file
    :type path: str
    :param host_time_s: (n_frame,) frame receipt times on the arm run's clock
    :type host_time_s: np.ndarray or list[float], POSIX s
    :param angle_deg: the clip's probe angle
    :type angle_deg: float, deg
    :returns: arm_run_breathing of the run, plus ``placement`` {case, clip_s_from_run_start} or
        {case, motion_s_from_clip_start, slack_s, n_excursions, motion}
    :rtype: dict
    :raises ValueError: unreadable (still running?), aborted or unknown abort flag, no resp phase,
        no recorded angle or another angle, or a clip neither inside the run nor holding all its motion
    """
    arm = arm_run_breathing(path)
    if arm is None:
        raise ValueError(f"{path}: not readable as a run with a resp or lesion_scan phase (still running? wait "
                         "for it to close)")
    if arm["aborted"] is not False:
        raise ValueError(f"{path}: aborted = {arm['aborted']} (not closed cleanly, or still running)")
    if arm["angle_deg"] is None:
        raise ValueError(f"{path}: records no probe angle (motion_runs s2 --angle)")
    if abs(arm["angle_deg"] - float(angle_deg)) > ANGLE_STEP_DEG / 2:
        raise ValueError(f"{path}: run angle {arm['angle_deg']:g} deg, clip angle {float(angle_deg):g} deg")
    if arm["window_utc_s"] is None:
        raise ValueError(f"{path}: no created_utc, so the clip cannot be placed inside the run")
    t0, t1 = arm["window_utc_s"]
    ht = np.asarray(host_time_s, float)                                          # (n_frame,) s
    if not len(ht):
        raise ValueError(f"{path}: the clip has no frames")
    c0, c1 = float(ht.min()), float(ht.max())
    scan = arm.get("kind") == "lesion_scan"
    if t0 <= c0 and c1 <= t1:
        arm["placement"] = {"case": "clip_in_run", "clip_s_from_run_start": [c0 - t0, c1 - t0]}
        if scan:
            try:
                m0, m1 = arm_motion_utc(path, arm)["span_utc_s"]
                arm["placement"]["sweep_s_from_clip_start"] = [m0 - c0, m1 - c0]
            except ValueError:
                pass
        return arm
    where = f"clip frames span {c0 - t0:+.1f} .. {c1 - t0:+.1f} s from the run's start, the run lasted {t1 - t0:.1f} s"
    try:
        mo = arm_motion_utc(path, arm)
    except ValueError as exc:
        raise ValueError(f"{path}: {where}: the clip was not recorded during this run (and the run's breathing "
                         f"motion cannot be placed: {exc})") from exc
    m0, m1 = mo["span_utc_s"]
    # a long lead still lets the take start after the approach move: only SCAN_STILL_IN_CLIP_S of each still is required
    lead_s = min(float(arm["sweep"].get("lead_s") or 0.0), SCAN_STILL_IN_CLIP_S) if scan else 0.0
    tail_s = min(float(arm["sweep"].get("tail_s") or 0.0), SCAN_STILL_IN_CLIP_S) if scan else 0.0
    if scan and c0 <= m0 - lead_s - mo["slack_s"] and m1 + tail_s <= c1:
        arm["placement"] = {"case": "sweep_in_clip", "sweep_s_from_clip_start": [m0 - c0, m1 - c0],
                            "lead_s": lead_s, "tail_s": tail_s, "slack_s": mo["slack_s"], "motion": mo["motion"]}
        return arm
    if not scan and c0 <= m0 - mo["slack_s"] and m1 <= c1:
        arm["placement"] = {"case": "motion_in_clip", "motion_s_from_clip_start": [m0 - c0, m1 - c0],
                            "slack_s": mo["slack_s"], "n_excursions": mo["n_excursions"], "motion": mo["motion"]}
        return arm
    what = (f"sweep {m0 - t0:+.1f} .. {m1 - t0:+.1f} s with its {lead_s:g} s lead and {tail_s:g} s tail stills "
            f"{m0 - lead_s - t0:+.1f} .. {m1 + tail_s - t0:+.1f} s" if scan else
            f"breathing motion {m0 - t0:+.1f} .. {m1 - t0:+.1f} s")
    raise ValueError(f"{path}: {where}, its {what} (anchor slack {mo['slack_s']:.2f} s): the clip neither lies inside "
                     "the run nor holds all of its motion")


def arm_motion_utc(path: str, arm: dict) -> dict:
    """The run's breathing motion on the wall clock: the arm's first departure from home to its last
    return, from the arm log's excursions (targets.arm_excursions windows, the ones targets' H6
    comparison averages: measured motion, not the commanded stream, whose dwell at home is no motion).

    The arm log is on host perf_counter with no wall-clock stamp. Its last sample is taken just
    before close (common/session.py: PoseLogger.stop, write_arm_log, RunWriter.close), so
    ``closed_utc`` anchors it: utc = closed_utc - (host_t[-1] - t). The true time is earlier by the
    close latency, between 0 and ``slack_s`` = (closed - created) - (host_t[-1] - host_t[0]), since
    the log starts after ``created_utc``; a containment test widens the span's start by it.
    A lesion-scan run's span is its sweep instead (scan_sweep_window). targets is imported here, not
    at the top: it imports this module.

    :param path: resolved arm-run file
    :type path: str
    :param arm: arm_run_breathing of the run
    :type arm: dict
    :returns: span_utc_s [depart, return] (POSIX s, closed_utc anchor), slack_s (s, >= 0),
        n_excursions, motion (definition, text)
    :rtype: dict
    :raises ValueError: no closed_utc, no arm log with p_m, no move_s, arm_excursions' refusals, or
        an excursion count other than the path's ``cycles``
    """
    import h5py
    import targets
    with h5py.File(path, "r") as fh:
        created, closed = fh.attrs.get("created_utc"), fh.attrs.get("closed_utc")
        if "arm_log" not in fh or "host_t" not in fh["arm_log"] or not len(fh["arm_log/host_t"]):
            raise ValueError("no arm log")
        h = fh["arm_log/host_t"]
        h_first, h_last = float(h[0]), float(h[-1])
    if not closed or not created:
        raise ValueError("no created_utc / closed_utc to anchor the arm log on")
    t_close = _utc_s(str(closed))
    anchor = t_close - h_last
    slack_s = max(0.0, (t_close - _utc_s(str(created))) - (h_last - h_first))
    if arm.get("kind") == "lesion_scan":
        lg = targets.read_arm_log(path)
        w0, w1 = scan_sweep_window(lg["host_t_s"], lg["p_m"], arm["sweep"])
        return {"span_utc_s": [w0 + anchor, w1 + anchor], "slack_s": slack_s, "n_excursions": None,
                "anchor_utc_s": anchor,
                "motion": "arm log, the sweep from -half range to +half range (scan_sweep_window), closed_utc anchor"}
    if not arm.get("move_s"):
        raise ValueError("the resp phase records no move_s")
    lg = targets.read_arm_log(path)
    ex = targets.arm_excursions(lg["host_t_s"], lg["p_m"], float(arm["move_s"]))
    cycles = arm.get("cycles")
    if cycles is not None and len(ex["window_s"]) != int(cycles):
        raise ValueError(f"{len(ex['window_s'])} excursions in the arm log, the path has {cycles} breaths")
    return {"span_utc_s": [float(ex["window_s"][0, 0]) + anchor, float(ex["window_s"][-1, 1]) + anchor],
            "slack_s": slack_s, "n_excursions": len(ex["window_s"]),
            "motion": "arm log, first departure to last return (targets.arm_excursions), closed_utc anchor"}


def scan_sweep_window(host_t_s: np.ndarray, p_m: np.ndarray, sweep: dict, edge_m: float = SCAN_EDGE_M
                      ) -> tuple[float, float]:
    """The measured sweep of a lesion scan on the arm log's clock: from the last sample within
    ``edge_m`` of -half range before the first within ``edge_m`` of +half range, to that one, each
    end interpolated at the crossing and widened by edge_m / speed (the time the sweep takes over the
    edge band), so the window is the whole sweep from rest to rest within the log's noise.

    :param host_t_s: arm-log host times, (n,) perf_counter s
    :type host_t_s: np.ndarray
    :param p_m: phantom point in A, home = 0, (n, 3) m
    :type p_m: np.ndarray
    :param sweep: arm_run_breathing ``sweep`` (axis_unit, half_range_m, speed_m_s)
    :type sweep: dict
    :param edge_m: band at each end of the sweep, m (at most a quarter of the half range)
    :type edge_m: float
    :returns: (start, end), arm-log clock s
    :rtype: tuple[float, float]
    :raises ValueError: the log never reaches +half range, or never sits at -half range before it
    """
    t = np.asarray(host_t_s, float)                                               # (n,) s
    d = np.asarray(p_m, float) @ np.asarray(sweep["axis_unit"], float)            # (n,) m along the scan axis
    H, v = float(sweep["half_range_m"]), float(sweep["speed_m_s"])
    e = min(float(edge_m), 0.25 * H)
    hi = np.flatnonzero(d >= H - e)
    if not len(hi):
        raise ValueError(f"the arm log never reaches +{(H - e) * 1e3:.2f} mm along the scan axis (largest "
                         f"{d.max() * 1e3:.2f} mm)")
    i1 = int(hi[0])
    lo = np.flatnonzero(d[:i1] <= -H + e)
    if not len(lo) or i1 == 0:
        raise ValueError(f"the arm log is not at -{(H - e) * 1e3:.2f} mm along the scan axis before the sweep")
    i0 = int(lo[-1])

    def cross(i: int, level: float) -> float:
        return float(np.interp(level, [d[i], d[i + 1]], [t[i], t[i + 1]])) if d[i + 1] != d[i] else float(t[i])
    return cross(i0, -H + e) - e / v, cross(i1 - 1, H - e) + e / v


def _link_into_place(tmp: str, final: str) -> None:
    """Move a finished temp file to its final name without ever replacing one (common/runfile.py
    link_into_place); the temp name is removed either way.

    :rtype: None
    """
    from common import runfile
    try:
        runfile.link_into_place(tmp, final)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_mp4(frames: np.ndarray, fps: float, path: str) -> str:
    """H.264 mp4 of grey frames via the ffmpeg executable (module docstring); refuses an existing path.

    :param frames: (n_frame, H, W) uint8
    :type frames: np.ndarray
    :param fps: container frame rate
    :type fps: float, Hz
    :param path: output ``.mp4``; must not exist
    :type path: str
    :returns: path
    :rtype: str
    """
    if os.path.exists(path):
        raise FileExistsError(path)
    tmp = _encode_mp4(frames, fps, path)
    _link_into_place(tmp, path)
    return path


def _tmp_name(final: str, ext: str) -> str:
    """:returns: a hidden temp name next to ``final`` (same filesystem, so the link or rename works)
    :rtype: str
    """
    return os.path.join(os.path.dirname(final), f".{os.path.basename(final)}.{os.getpid()}.tmp{ext}")


def _encode_mp4(frames: np.ndarray, fps: float, path: str) -> str:
    """Encode to a temp file next to ``path`` (write_mp4's encoder, without the final link).

    :param frames: (n_frame, H, W) uint8
    :type frames: np.ndarray
    :param fps: container frame rate
    :type fps: float, Hz
    :param path: the final mp4 name
    :type path: str
    :returns: the temp file's path
    :rtype: str
    """
    if not (FFMPEG and os.path.exists(FFMPEG)):
        raise FileNotFoundError("ffmpeg executable not found on PATH (Arch: pacman -S ffmpeg; macOS: brew install "
                                "ffmpeg); it writes the mp4")
    n, H, W = frames.shape
    tmp = _tmp_name(path, ".mp4")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
           "-s", f"{W}x{H}", "-framerate", f"{fps:.6f}", "-i", "-",
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", MP4_PRESET,
           "-crf", str(MP4_CRF), "-bf", "0", "-g", str(max(1, int(round(fps * KEYFRAME_S)))),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-n", tmp]
    r = subprocess.run(cmd, input=np.ascontiguousarray(frames, np.uint8).tobytes(), capture_output=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise RuntimeError(f"ffmpeg failed ({r.returncode}): {r.stderr.decode(errors='replace')[-800:]}")
    return tmp


def _json_default(o: object) -> object:
    """json.dump fallback: numpy arrays and scalars as Python values, bytes dropped (None).

    :param o: object json cannot serialise
    :type o: object
    :rtype: object
    """
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, bytes):
        return None
    raise TypeError(type(o).__name__)


def build_sidecar(clip: Clip, angle_deg: float, tag: str, kind: str, stem: str, arm_run: str | None,
                  note: str, duration_s: float, written: dict, arm_breathing: dict | None = None,
                  arm_link: dict | None = None) -> dict:
    """Sidecar dict of one take (keys described in the module docstring).

    :param clip: the take
    :type clip: Clip
    :param angle_deg: probe angle read off the holder's ticks
    :type angle_deg: float, deg
    :param tag: label after the angle
    :type tag: str
    :param kind: "clip" (S2 motion) or "still" (S1 clouds)
    :type kind: str
    :param stem: file stem of the take
    :type stem: str
    :param arm_run: arm-run file the clip belongs to (None: none)
    :type arm_run: str or None
    :param note: free text from the operator
    :type note: str
    :param duration_s: requested recording length
    :type duration_s: float, s
    :param written: file names written, by role (mp4, npz, appapi)
    :type written: dict
    :param arm_breathing: arm_run_breathing of the arm-run file (None: not found or none)
    :type arm_breathing: dict or None
    :param arm_link: how the link was made: {"checked": bool, "how": str} (None: not asked)
    :type arm_link: dict or None
    :rtype: dict
    """
    timing = timing_summary(clip)
    vid_w, vid_h = clip.frames.shape[2] + clip.frames.shape[2] % 2, clip.frames.shape[1] + clip.frames.shape[1] % 2
    return {
        "schema": SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "stem": stem, "kind": kind, "tag": tag, "angle_deg": float(angle_label(angle_deg)), "files": written,
        "arm_run": arm_run or None, "arm_breathing": arm_breathing, "arm_link": arm_link,
        "save_dir": C.SAVE_DIR, "note": note, "duration_s_requested": float(duration_s),
        "n_frame": clip.n_frame, "fps_written": timing["fps_nominal"],
        "video_size_px": [int(vid_w), int(vid_h)], "geometry": clip.geometry,
        "timing": timing,
        "timestamps": {"host_time_s": clip.host_time_s, "host_perf_s": clip.host_perf_s,
                       "scanner_time_s": clip.scanner_time_s, "scanner_index": clip.scanner_index},
        "content": pixel_stats(clip.frames), "scanner": clip.meta, "encoder": {"ffmpeg": FFMPEG, "crf": MP4_CRF, "preset": MP4_PRESET,
                                          "keyframe_s": KEYFRAME_S, "bframes": 0, "pix_fmt": "yuv420p"},
    }


def write_take(clip: Clip, out_dir: str, angle_deg: float, tag: str, kind: str = "clip",
               arm_run: str | None = None, note: str = "", duration_s: float = float("nan"),
               save_raw: bool = SAVE_RAW_NPZ, arm_link: dict | None = None) -> dict:
    """Write one take (mp4, sidecar, npz, native recording) under a stem that exists nowhere yet.

    Every file is written whole under a temp name first, then linked in the order sidecar, npz,
    appapi, mp4 (module docstring): an interrupted take can leave a sidecar without its mp4, never
    an mp4 without its sidecar. On a failure the temp files are kept (hidden ``.<name>.<pid>.tmp*``
    next to the take, named in the message): they are the only copy of the recording.

    :param clip: the take
    :type clip: Clip
    :param out_dir: directory (created if missing)
    :type out_dir: str
    :param angle_deg: probe angle
    :type angle_deg: float, deg
    :param tag: label after the angle
    :type tag: str
    :param kind: "clip" or "still"
    :type kind: str
    :param arm_run: arm-run file name (None: none)
    :type arm_run: str or None
    :param note: operator note
    :type note: str
    :param duration_s: requested recording length
    :type duration_s: float, s
    :param save_raw: also write the lossless npz
    :type save_raw: bool
    :param arm_link: recorded as the sidecar's ``arm_link`` (capture_session: whether check_arm_link passed)
    :type arm_link: dict or None
    :returns: absolute paths by role: mp4, sidecar, and npz / appapi when written; plus "stem" and
        "retake" (True when the plain ``<angle>_<tag>`` stem was taken already)
    :rtype: dict
    """
    if kind not in ("clip", "still"):
        raise ValueError(f"kind {kind!r}")
    os.makedirs(out_dir, exist_ok=True)
    stem = free_stem(out_dir, angle_deg, tag)
    paths = {"mp4": os.path.join(out_dir, stem + ".mp4"), "sidecar": os.path.join(out_dir, stem + SIDECAR_SUFFIX)}
    tmps = {}
    try:
        tmps["mp4"] = _encode_mp4(clip.frames, nominal_fps(clip), paths["mp4"])
        if save_raw:
            paths["npz"] = os.path.join(out_dir, stem + ".npz")
            tmps["npz"] = _tmp_name(paths["npz"], ".npz")
            np.savez_compressed(tmps["npz"], frames=clip.frames, host_time_s=clip.host_time_s,
                                host_perf_s=clip.host_perf_s, scanner_time_s=clip.scanner_time_s,
                                scanner_index=clip.scanner_index)
        if clip.native:
            paths["appapi"] = os.path.join(out_dir, stem + ".appapi")
            tmps["appapi"] = _tmp_name(paths["appapi"], ".appapi")
            with open(tmps["appapi"], "xb") as fh:
                fh.write(clip.native)
        written = {k: os.path.basename(v) for k, v in paths.items() if k != "sidecar"}
        run_path = resolve_arm_run(arm_run, out_dir)
        arm = arm_run_breathing(run_path) if run_path else None
        side = build_sidecar(clip, angle_deg, tag, kind, stem, arm_run, note, duration_s, written, arm, arm_link)
        if side["content"]["constant_fraction"] > BLANK_FRAC_MAX:
            print(f"WARNING {stem}: {side['content']['constant_fraction']:.0%} of frames are one value (blank, PyAppAPI "
                  "FINDINGS 1); targets.py refuses it. Retake with --processing rendered", flush=True)
        tmps["sidecar"] = _tmp_name(paths["sidecar"], ".json")
        with open(tmps["sidecar"], "x") as fh:
            json.dump(side, fh, indent=1, default=_json_default)
        for role in ("sidecar", "npz", "appapi", "mp4"):                 # mp4 last: never one without its sidecar
            if role in tmps:
                _link_into_place(tmps.pop(role), paths[role])
    except BaseException as exc:
        left = [t for t in tmps.values() if os.path.exists(t)]           # kept: they hold the take
        if left:
            print(f"  TAKE NOT WRITTEN ({exc!r}); its data is kept in hidden temp files: {left}")
        raise
    out = {k: os.path.abspath(v) for k, v in paths.items()}
    return {**out, "stem": stem, "retake": stem != f"{angle_label(angle_deg)}_{tag}"}


def default_out_dir(name: str) -> str:
    """``<SAVE_DIR>/<ddMonyy>/ge_<name>`` (treatment_script CLAUDE.md 3 layout).

    :param name: set name, e.g. the site or "clouds"
    :type name: str
    :rtype: str
    """
    from common import runfile
    return os.path.join(runfile.day_dir(C.SAVE_DIR), f"ge_{name}")


# ---- pigMotion check ---------------------------------------------------------------
_REOPEN_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from pigmotion.video import VideoSource
from pigmotion.session import Session
vs = VideoSource(sys.argv[2])
out = {"frame_count": vs.frame_count, "reported_frame_count": vs.reported_frame_count, "fps": vs.fps,
       "width": vs.width, "height": vs.height, "seek_reliable": vs.seek_reliable}
f0 = vs.get_frame(0)
fl = vs.get_frame(vs.frame_count - 1)
f0b = vs.get_frame(0)                                  # a backwards seek, checked against the scan
out["seek_reliable_after"] = vs.seek_reliable
out["angle_deg"] = Session.from_paths([sys.argv[2]]).videos[0].angle_deg
if len(sys.argv) > 3:
    raw = np.load(sys.argv[3])["frames"]
    H, W = raw.shape[1:]
    g = lambda f: f[:H, :W, 0].astype(float)
    out["mad_first"] = float(np.abs(g(f0) - raw[0]).mean())
    out["mad_first_mirrored"] = float(np.abs(g(f0) - raw[0][:, ::-1]).mean())
    out["mad_last"] = float(np.abs(g(fl) - raw[-1]).mean())
    out["raw_frames"] = int(len(raw))
vs.close()
print(json.dumps(out))
"""


def pigmotion_reopen(video_path: str, npz_path: str | None = None, python: str = PIGMOTION_PYTHON,
                     repo: str = PIGMOTION_REPO, timeout_s: float = 120.0) -> dict:
    """Open an mp4 with pigMotion's own VideoSource and filename-angle parser (in pigMotion's venv).

    :param video_path: the mp4
    :type video_path: str
    :param npz_path: the take's npz, to compare decoded first/last frames with the raw ones
    :type npz_path: str or None
    :param python: interpreter with cv2 (pigMotion's venv)
    :type python: str
    :param repo: pigMotion checkout (put on sys.path there)
    :type repo: str
    :param timeout_s: subprocess timeout
    :type timeout_s: float, s
    :returns: frame_count, reported_frame_count, fps, width, height, seek flags, angle_deg, and
        mad_first / mad_last (mean absolute grey difference vs raw) and mad_first_mirrored (vs the
        raw frame flipped left-right) when npz_path is given
    :rtype: dict
    """
    if not os.path.exists(python):
        raise FileNotFoundError(f"pigMotion's python {python} not found (it has cv2; this venv does not)")
    args = [python, "-c", _REOPEN_SCRIPT, repo, os.path.abspath(video_path)] + ([npz_path] if npz_path else [])
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError(f"pigMotion could not open {video_path}: {r.stderr.strip()[-800:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---- after-transfer link ----------------------------------------------------------
def measure_clock_offset(remote_now: Callable[[], float], n: int = CLOCK_SAMPLES,
                         local_now: Callable[[], float] = time.time) -> dict:
    """Offset of a remote clock from this one, remote minus local (positive: remote ahead).

    Each sample reads the local clock, the remote clock, the local clock again, and takes the remote
    reading against the midpoint of the two local ones; the median over samples is reported. The
    error of one sample is at most half its round trip.

    :param remote_now: returns the remote clock's reading (ssh_clock)
    :type remote_now: callable, returns POSIX s
    :param n: samples
    :type n: int
    :param local_now: this machine's clock
    :type local_now: callable, returns POSIX s
    :returns: offset_s (median), offsets_s (n,), round_trip_s (n,), local_time_s (median midpoint,
        when the measurement was made, local clock)
    :rtype: dict
    """
    offsets, trips, mids = [], [], []
    for _ in range(n):
        t0 = local_now()
        r = float(remote_now())
        t1 = local_now()
        mids.append((t0 + t1) / 2)
        offsets.append(r - mids[-1])
        trips.append(t1 - t0)
    return {"offset_s": float(np.median(offsets)), "offsets_s": offsets, "round_trip_s": trips,
            "local_time_s": float(np.median(mids))}


def ssh_clock(host: str) -> tuple:
    """A remote clock read over one persistent ``ssh -o BatchMode=yes`` session.

    The remote shell answers each newline on stdin with ``date +%s.%N``, so a sample's round trip
    is one network round trip; a fresh ssh per sample would read the remote clock late in a round
    trip dominated by the connection setup, biasing the midpoint. One reading is discarded first
    (the remote shell may not be listening yet).

    :param host: ssh target, ``user@host``
    :type host: str
    :returns: (remote_now callable, the ssh process: terminate it when done)
    :rtype: tuple
    """
    proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", host, "while read l; do date +%s.%N; done"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def remote_now() -> float:
        proc.stdin.write("\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"ssh {host}: no clock reading (exit {proc.poll()}); check `ssh -o BatchMode=yes {host} date`")
        return float(line)

    remote_now()
    return remote_now, proc


def write_clock_offset(meas: dict, host: str, out_dir: str) -> str:
    """Write a measure_clock_offset result as a new ``clock_offset_<YYYYmmdd_HHMMSS>.json``; never overwrites.

    :param meas: measure_clock_offset output
    :type meas: dict
    :param host: the remote host measured
    :type host: str
    :param out_dir: directory (created if missing)
    :type out_dir: str
    :returns: path written
    :rtype: str
    """
    when = datetime.datetime.fromtimestamp(meas["local_time_s"]).astimezone()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"clock_offset_{when:%Y%m%d_%H%M%S}.json")
    d = {"schema": CLOCK_SCHEMA, "host": host, "local_iso": when.isoformat(timespec="milliseconds"), **meas}
    with open(path, "x") as fh:
        json.dump(d, fh, indent=1)
    return path


def read_clock_offset(path: str) -> dict:
    """:param path: a write_clock_offset file
    :type path: str
    :returns: its dict, with ``file`` (base name) added
    :rtype: dict
    """
    with open(path) as fh:
        d = json.load(fh)
    if d.get("schema") != CLOCK_SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')!r}, expected {CLOCK_SCHEMA!r}")
    return {**d, "file": os.path.basename(path)}


def offset_at(t_remote_s: float, clocks: list[dict]) -> float:
    """Clock offset at a remote-clock time: the one measured, or linear in time between measurements
    (constant beyond the first and last).

    :param t_remote_s: time on the remote clock
    :type t_remote_s: float, POSIX s
    :param clocks: read_clock_offset outputs (one or more)
    :type clocks: list[dict]
    :returns: remote minus local
    :rtype: float, s
    """
    t = np.array([c["local_time_s"] + c["offset_s"] for c in clocks])           # (n,) s, remote clock
    off = np.array([c["offset_s"] for c in clocks])                             # (n,) s
    order = np.argsort(t)
    return float(np.interp(t_remote_s, t[order], off[order]))


def link_after_transfer(video_path: str, arm_run: str, clock_paths: list[str]) -> str:
    """Link an unlinked clip to its arm run after transfer from the capture machine: write
    ``<stem>.link.json`` (link_path); the sidecar is never modified.

    The clip's ``host_time_s`` is on the capture machine's clock; it is moved onto this one by the
    measured offset (offset_at at the clip's median frame time, local = remote - offset_s) before
    check_arm_times. The link file holds what a capture-time link writes into the sidecar
    (arm_run, arm_breathing, arm_link with check_arm_times' ``placement``) and the clock correction used.

    :param video_path: path of the clip's ``<stem>.mp4``
    :type video_path: str
    :param arm_run: arm-run file, resolved as resolve_arm_run (as given, the clip's folder, its parent)
    :type arm_run: str
    :param clock_paths: write_clock_offset files (one, or the session's start and end)
    :type clock_paths: list[str]
    :returns: path of the link file
    :rtype: str
    :raises ValueError: the sidecar already names an arm run, or a check_arm_times refusal
    :raises FileExistsError: the clip already has a link file
    :raises FileNotFoundError: the arm-run file is not found
    """
    side = read_sidecar(video_path)
    if side.get("arm_run") is not None:
        raise ValueError(f"{sidecar_path(video_path)} already links {side['arm_run']!r}")
    out = link_path(video_path)
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists: a clip is linked once, and its link file is never replaced")
    path = resolve_arm_run(arm_run, os.path.dirname(os.path.abspath(video_path)))
    if path is None:
        raise FileNotFoundError(f"{arm_run!r} not found as given, next to {video_path} or in its parent folder")
    clocks = [read_clock_offset(p) for p in clock_paths]
    ht = np.asarray(side["timestamps"]["host_time_s"], float)                   # (n_frame,) s, capture clock
    off = offset_at(float(np.median(ht)), clocks)
    arm = check_arm_times(path, ht - off, side["angle_deg"])
    placement = arm.pop("placement")
    d = {"schema": LINK_SCHEMA, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
         "video": os.path.basename(video_path), "arm_run": arm_run, "arm_breathing": arm,
         "arm_link": {"checked": True, "how": "check_arm_link passed after transfer, on host_time_s - offset_s",
                      "path": path, "after_transfer": True, "placement": placement},
         "clock": {"offset_s": off, "files": [c["file"] for c in clocks],
                   "measured_offsets_s": [c["offset_s"] for c in clocks]}}
    tmp = _tmp_name(out, ".json")
    with open(tmp, "x") as fh:
        json.dump(d, fh, indent=1)
    _link_into_place(tmp, out)
    return out


def main_after_transfer(argv: list[str]) -> int:
    """``clock-offset`` and ``link`` subcommands (module docstring, "Arm-run link").

    :param argv: arguments, the subcommand first
    :type argv: list[str]
    :returns: exit code
    :rtype: int
    """
    ap = argparse.ArgumentParser(prog="ge_capture.py", description="clips captured unlinked on another machine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clock-offset", help="measure the capture machine's clock offset (remote minus local)")
    c.add_argument("--host", default=CAPTURE_HOST, help="ssh target of the capture machine")
    c.add_argument("--out", required=True, help="directory of the new clock_offset_<time>.json")
    c.add_argument("-n", type=int, default=CLOCK_SAMPLES, help="samples")
    k = sub.add_parser("link", help="link a transferred clip to its arm run (writes <stem>.link.json)")
    k.add_argument("video", help="the clip's <stem>.mp4")
    k.add_argument("arm_run", help="arm-run file (as given, the clip's folder, or its parent)")
    k.add_argument("--clock-offset", nargs="+", required=True, metavar="FILE",
                   help="clock_offset json(s): one, or the session's start and end (interpolated in time)")
    a = ap.parse_args(argv)
    if a.cmd == "clock-offset":
        remote_now, proc = ssh_clock(a.host)
        try:
            meas = measure_clock_offset(remote_now, a.n)
        finally:
            proc.terminate()
        path = write_clock_offset(meas, a.host, a.out)
        print(f"{a.host} clock is {meas['offset_s']:+.3f} s from this one (remote - local); round trips "
              f"{min(meas['round_trip_s']) * 1e3:.0f}-{max(meas['round_trip_s']) * 1e3:.0f} ms; wrote {path}")
        return 0
    try:
        out = link_after_transfer(a.video, a.arm_run, a.clock_offset)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"LINK REFUSED: {exc}")
        return 1
    with open(out) as fh:
        d = json.load(fh)
    print(f"linked {d['video']} -> {d['arm_run']} (offset {d['clock']['offset_s']:+.3f} s applied, "
          f"{describe_placement(d['arm_link']['placement'])}); wrote {out}")
    return 0


def describe_placement(placement: dict) -> str:
    """One line for check_arm_times' ``placement``.

    :param placement: {case, ...} as check_arm_times returns it
    :type placement: dict
    :rtype: str
    """
    if placement["case"] == "sweep_in_clip":
        m0, m1 = placement["sweep_s_from_clip_start"]
        return (f"sweep_in_clip: the sweep at {m0:.1f} .. {m1:.1f} s into the clip (lead and tail stills "
                f"{placement.get('lead_s', 0.0):g} / {placement.get('tail_s', 0.0):g} s, anchor slack "
                f"{placement['slack_s']:.2f} s)")
    if placement["case"] == "motion_in_clip":
        m0, m1 = placement["motion_s_from_clip_start"]
        return (f"motion_in_clip: the run's {placement['n_excursions']} breath(s) at {m0:.1f} .. {m1:.1f} s "
                "into the clip")
    c0, c1 = placement["clip_s_from_run_start"]
    sw = placement.get("sweep_s_from_clip_start")
    return (f"clip_in_run: the clip at {c0:+.1f} .. {c1:+.1f} s from the run's start"
            + (f", the sweep at {sw[0]:.1f} .. {sw[1]:.1f} s into the clip" if sw else ""))


# ---- interactive -------------------------------------------------------------------
def ask_arm_link(clip: Clip, out_dir: str, angle_deg: float, ask: Callable[[str], str]) -> tuple:
    """Ask for the arm-run file of one clip until a link passes check_arm_link, or ``none`` is typed.

    :param clip: the take
    :type clip: Clip
    :param out_dir: the clip's directory (resolve_arm_run looks there and in its parent)
    :type out_dir: str
    :param angle_deg: the clip's probe angle
    :type angle_deg: float, deg
    :param ask: prompt function
    :type ask: callable
    :returns: (arm_run as typed, or None for "none"; the sidecar's arm_link record, with
        check_arm_times' ``placement`` when checked)
    :rtype: tuple
    """
    while True:
        s = ask("  arm-run file of this clip (required; 'none' = record it unlinked): ").strip()
        if s == "none":
            return None, {"checked": False, "how": "operator typed none"}
        if not s:
            print("  an arm-run file is required for every clip (no default)")
            continue
        path = resolve_arm_run(s, out_dir)
        if path is None:
            print(f"  {s!r} not found as given, in {out_dir} or in its parent")
            continue
        try:
            placement = check_arm_link(path, clip, angle_deg)["placement"]
        except ValueError as exc:
            print(f"  LINK REFUSED: {exc}")
            continue
        print(f"  linked, {describe_placement(placement)}")
        return s, {"checked": True, "how": "check_arm_link passed", "path": path, "placement": placement}


def capture_session(source, out_dir: str, kind: str, tags: list[str], duration_s: float,
                    ask: Callable[[str], str] = input, native: bool = RECORD_NATIVE,
                    save_raw: bool = SAVE_RAW_NPZ) -> list[dict]:
    """Operator loop: type the angle set by hand, Enter records each tag, repeat; blank angle ends.

    For ``kind == "clip"`` the arm-run file of each take is asked after it is recorded, with no
    default, and checked before the take is written (ask_arm_link, check_arm_link); its breathing
    path is reported: S2 clips need the arm on ``breathing.imaging_trajectory_no_variation``
    (DESIGN.md D10). A frozen scanner is reported before recording rather than recorded; a take
    refused by ``record`` (field of view changed) is reported and the loop goes on.

    :param source: frame source (GEStream or compatible)
    :type source: GEStream
    :param out_dir: directory of the set
    :type out_dir: str
    :param kind: "clip" (S2) or "still" (S1)
    :type kind: str
    :param tags: one take per tag at every angle
    :type tags: list[str]
    :param duration_s: length of every take
    :type duration_s: float, s
    :param ask: prompt function (input in use, scripted in tests)
    :type ask: callable
    :param native: also keep the scanner's own recording
    :type native: bool
    :param save_raw: also write the npz
    :type save_raw: bool
    :returns: write_take output per take, with angle_deg, tag and timing added
    :rtype: list[dict]
    """
    done = []
    print(f"writing to {out_dir}")
    if kind == "clip":
        print("S2: run the arm with breathing.imaging_trajectory_no_variation (no per-breath variation), the same "
              "path for every angle; pigMotion assumes the same breath in every clip")
    while True:
        s = ask("probe angle from the holder's ticks, deg (blank = finish): ").strip()
        if not s:
            break
        try:
            angle = float(s)
            angle_label(angle)
        except ValueError as exc:
            print(f"  not an angle: {exc}")
            continue
        for tag in tags:
            ask(f"  [{angle:g} deg, {tag}] Enter to record {duration_s:g} s ")
            if hasattr(source, "frozen") and source.frozen():
                print("  the scanner is FROZEN: unfreeze it, then record this take again")
                ask(f"  [{angle:g} deg, {tag}] Enter to record {duration_s:g} s ")
            try:
                clip = record(source, duration_s, native=native)
            except RuntimeError as exc:
                print(f"  TAKE REFUSED: {exc}")
                continue
            run, link = (ask_arm_link(clip, out_dir, angle, ask) if kind == "clip" else (None, None))
            paths = write_take(clip, out_dir, angle, tag, kind, run, duration_s=duration_s, save_raw=save_raw,
                               arm_link=link)
            t = timing_summary(clip)
            print(f"  {os.path.basename(paths['mp4'])}: {t['n_frame']} frames, {t['fps_nominal']:.1f} fps, "
                  f"{t['dropped_frames']} dropped")
            if t["dropped_frames"]:
                print(f"  DROPPED {t['dropped_frames']} frame(s): targets.py refuses them inside the marked breath")
            if kind == "clip":
                arm = read_sidecar(paths["mp4"])["arm_breathing"]
                if arm is None:
                    print("  UNLINKED clip (typed none): variation and angle NOT checked; targets.py warns")
                elif arm["breath_variation"]:
                    print("  PER-BREATH VARIATION ON in the arm run: this clip is unusable for pigMotion; rerun the "
                          "arm with imaging_trajectory_no_variation and retake")
            if paths["retake"]:
                print("  RETAKE: an earlier take of this angle exists; import only one take per angle into pigMotion")
            done.append({**paths, "angle_deg": angle, "tag": tag, "timing": t})
    return done


def main(argv: list[str] | None = None) -> int:
    """Command line (module docstring).

    :param argv: arguments (None: sys.argv)
    :type argv: list[str] or None
    :returns: exit code
    :rtype: int
    """
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("clock-offset", "link"):
        return main_after_transfer(argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("clips", "stills"), help="clips: S2 motion clips; stills: S1 cloud stills")
    ap.add_argument("--name", required=True, help="set name: files go to save_data/<day>/ge_<name>/")
    ap.add_argument("--out-dir", default=None, help="explicit output directory instead")
    ap.add_argument("--tags", nargs="+", default=None, help="one take per tag per angle (default: the name)")
    ap.add_argument("--seconds", type=float, default=None, help=f"take length (default {CLIP_S} / {STILL_S} s)")
    ap.add_argument("--host", default=GE_HOST, help="scanner host:port")
    ap.add_argument("--auth", action=argparse.BooleanOptionalAction, default=None,
                    help="authenticated (TLS) connect, or not; default: authenticated where this machine has TLS "
                         "(Linux/Windows), unencrypted where not (macOS)")
    ap.add_argument("--user", default=GE_USER, help="user for the authenticated connect (default %(default)r: $GE_USER when "
                    "set); password / PIN from $GE_PASSWORD / $GE_PIN, else asked at the terminal")
    ap.add_argument("--synthetic", action="store_true", help="PyAppAPI synthetic movie, no scanner")
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS, help="longest image side, px")
    ap.add_argument("--processing", choices=PROCESSING_LEVELS, default="cartesian",
                    help="stream level (rendered: Linux cartesian is blank on live data, PyAppAPI FINDINGS 1)")
    ap.add_argument("--no-npz", action="store_true", help="skip the lossless npz")
    a = ap.parse_args(argv)
    kind = "clip" if a.mode == "clips" else "still"
    out_dir = a.out_dir or default_out_dir(a.name)
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'}); "
          f"takes to {out_dir}")
    duration_s = a.seconds if a.seconds is not None else (CLIP_S if kind == "clip" else STILL_S)
    try:
        src = GEStream(a.host, auth=a.auth, synthetic=a.synthetic, user=a.user, max_pixels=a.max_pixels,
                       processing=a.processing)
    except GEConnectError as exc:
        print(f"GE: {exc}")
        return 2
    with src:
        g = src.geometry()
        print(f"GE {'synthetic' if a.synthetic else a.host} ({a.processing}, auth={src.auth}): "
              f"{g['image_size_px'][0]}x{g['image_size_px'][1]} px, "
              f"{g['mm_per_px_mean']:.4f} mm/px (anisotropy {g['pixel_anisotropy']:.2%})")
        capture_session(src, out_dir, kind, a.tags or [a.name], duration_s, save_raw=not a.no_npz)
    return 0


if __name__ == "__main__":
    sys.exit(main())
