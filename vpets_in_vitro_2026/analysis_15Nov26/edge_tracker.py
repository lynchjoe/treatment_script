"""
Water/tissue interface tracker of Thomas, Khokhlova & Khokhlova (IEEE TUFFC 68(9),
2021, section II-B "Motion Tracking", Figs. 2-3), re-created as published and run on
a scanner screen recording of the 15 Nov 2026 exp2 breathing-motion phantom.

The method, and nothing more: a region of interest (ROI) holding the water/phantom
interface is cut from each B-mode frame; brightness is summed along the transverse
(image x) dimension and normalised to its maximum to give a 1-D signal over depth;
the signal is interpolated 16x with a piecewise cubic Hermite interpolant; the first
crossing of a fixed threshold T, coming from the water side, is the interface depth
z_i(t); dz_i(t) = z_i(t) - z_i(t0); the ROI is translated by dz_i so that it follows
the interface. The method is one-directional (image depth only) by construction and
is deliberately left that way. No motion prediction, robot control or gating here.

Interpretations of the paper made here (each is where the text leaves a choice):
  * "normalized" (II-B) is taken as division by the maximum of the summed signal
    inside the ROI of that frame, which is what Fig. 3(c) shows (peak at 1).
  * The zero crossing of s - T is taken on the 16x-interpolated grid with no further
    sub-sample interpolation, so the depth resolution is one sixteenth of a pixel.
    The first upward crossing met from the shallow (water) end of the ROI is used.
  * The ROI is moved in whole pixels, by round(dz_i) of the previous frame (Fig. 2:
    the offset computed at t is applied to the image acquired at t + dt).
  * The |z_i(t) - z_i(t - dt)| >= xi = 1 mm check of section II-D is not part of
    II-B or Fig. 2: it is described as a guard on the value sent to the server,
    against B-mode frames blanked by the therapy pulse. It is therefore reported as
    a flag (jump_xi) and as a separate held series (dz_i_sent_mm); the tracker and
    the ROI use the unheld z_i. The comparison is against the previous raw z_i.
  * A frame with no crossing inside the ROI is a tracking failure: z_i is NaN, the
    ROI stays where it was, and the frame is flagged. The paper does not say.

The second half of the file compares the tracked dz_i with the robot arm log of the
same run. The scanner and the arm share no clock, so the video is placed on the arm
time base from the first frame of motion in the video, after the breath-to-breath
pattern (peak spacing and peak height) has established which logged breath that is.

Run:  ~/.venvs/vpets_in_vitro/bin/python edge_tracker.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Iterator

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

VIDEO_PATH   = Path("/Volumes/T7/VPETS_invitro/exp2/vpets/2026_NOV/15/Image18.wmv")
ARM_H5_PATH  = Path("/Volumes/T7/VPETS_invitro/exp2/15Nov26/exp2_resp-r1-9700ca15_armonly_141834.h5")
OUT_DIR      = Path("/Users/joel/research/treatment_script/vpets_in_vitro_2026/analysis_15Nov26")
FIG_DIR      = OUT_DIR / "figures" / "exp2"
FFMPEG       = "/opt/homebrew/bin/ffmpeg"

FRAME_W_PX   = 1152                           # px, recording width
FRAME_H_PX   = 864                            # px, recording height
FPS_CONTAINER = 30.0                          # Hz, container rate (ffprobe: uniform 33.3 ms packets)

# Depth ruler at the right edge of the screen: one tick per cm, labelled 0, 5, 10, 15.
RULER_X0_PX  = 1142                           # px, first column common to minor and major ticks
RULER_X1_PX  = 1148                           # px, one past the last such column
RULER_LEVEL  = 100                            # grey level, tick pixels are brighter than this
RULER_TICK_MM = 10.0                          # mm, depth between adjacent ticks

# ROI, chosen by inspection of the first frame (paper II-B: width and height such that
# the interface edge can be followed with one threshold over the whole cycle).
# Columns 440-540 lie just left of the probe axis (x ~ 576 px), where the water above
# the phantom surface is free of the reverberation streaks seen at x > 550 and
# x < 400, and clear of the bright posts on the right. The box is 10 mm tall with the
# resting interface (row ~377) about two thirds of the way down, as in Fig. 3(a).
ROI_X0_PX    = 440                            # px, left column of the ROI
ROI_W_PX     = 100                            # px, ROI width (23.3 mm)
ROI_Y0_PX    = 350                            # px, top row of the ROI at t0
ROI_H_PX     = 43                             # px, ROI height (10.0 mm)

# Threshold, chosen by inspection as the paper prescribes: slightly above the largest
# normalised amplitude found on the water side of the interface. Open water (more
# than 15 px in front of the surface) stays below 0.02, but a clutter haze in the
# ~10 px directly in front of the surface line climbs to 0.44 of the line's peak at
# its worst over the recording (rows 4 px or more shallower than the peak row).
# T = 0.5 sits just above that and on the steep part of the edge, as T does in
# Fig. 3(c). The signal is not squared: the edge above the haze is already steep.
THRESHOLD_T  = 0.5                            # normalised units
SQUARE_SIGNAL = False                         # paper option for a shallow edge; not needed here
INTERP_FACTOR = 16                            # paper II-B
XI_JUMP_MM   = 1.0                            # mm, paper II-D frame-to-frame jump check

REPEAT_DIFF_LEVEL = 0.05                      # grey levels, mean |frame diff| below this = repeated frame
ARM_RATE_HZ  = 125.0                          # Hz, trajectory and arm-log rate
ONSET_GATE_MM = 1.0                           # mm, the paper's gating value (epsilon, II-D)
ONSET_K_SIGMA = (3.0, 5.0)                    # multiples of the rest-noise std
REST_MARGIN_S = (0.40, 0.20)                  # s, trimmed off the start / end of each logged rest
PEAK_PROMINENCE_MM = 2.0                      # mm, a breath is a dz_i peak at least this prominent
PEAK_DISTANCE_S = 2.5                         # s, minimum spacing between breath peaks

_LOG: list[str] = []


def log(msg: str = "") -> None:
    """
    Print a line and keep it for the saved text output.

    :param msg: line to print
    :returns: None
    """
    print(msg)
    _LOG.append(msg)


# --------------------------------------------------------------------------- video


def iter_frames(path: Path, x0_px: int = 0, y0_px: int = 0, w_px: int = FRAME_W_PX,
                h_px: int = FRAME_H_PX, n_frames: int | None = None,
                start_s: float | None = None) -> Iterator[np.ndarray]:
    """
    Yield grey frames (or a fixed crop of them) decoded by ffmpeg through a pipe.

    :param path: video file, opened read-only by ffmpeg
    :param x0_px: left column of the crop
    :param y0_px: top row of the crop
    :param w_px: crop width in pixels
    :param h_px: crop height in pixels
    :param n_frames: stop after this many frames; None reads to the end
    :param start_s: seek to this time first; None starts at the first frame
    :returns: iterator of uint8 arrays of shape (h_px, w_px)
    """
    cmd = [FFMPEG, "-v", "error"]
    if start_s is not None:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(path), "-vf", f"crop={w_px}:{h_px}:{x0_px}:{y0_px}",
            "-pix_fmt", "gray", "-f", "rawvideo"]
    if n_frames is not None:
        cmd += ["-frames:v", str(n_frames)]
    cmd += ["-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n_bytes = w_px * h_px
    try:
        while True:
            buf = proc.stdout.read(n_bytes)
            if len(buf) < n_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h_px, w_px)
    finally:
        proc.stdout.close()
        proc.wait()


def read_frame(path: Path, i_frame: int) -> np.ndarray:
    """
    Decode one full frame by index (decodes from the start, so it is frame-exact).

    :param path: video file
    :param i_frame: zero-based frame index
    :returns: uint8 array of shape (FRAME_H_PX, FRAME_W_PX)
    """
    for i, frame in enumerate(iter_frames(path, n_frames=i_frame + 1)):
        if i == i_frame:
            return frame.copy()
    raise IndexError(f"frame {i_frame} is past the end of {path}")


def ruler_scale(frame: np.ndarray) -> tuple[float, float]:
    """
    Read the depth ruler: mm per pixel and the image row of the 0 cm tick.

    Tick rows are those bright across RULER_X0_PX:RULER_X1_PX; a straight line is
    fitted through the tick centres against tick number (one tick per cm). Pixels
    are assumed square, so the same scale is used along image x.

    :param frame: full grey frame, shape (FRAME_H_PX, FRAME_W_PX)
    :returns: (mm per pixel, row of the 0 cm tick in pixels)
    """
    on = (frame[:, RULER_X0_PX:RULER_X1_PX] > RULER_LEVEL).all(axis=1)  # (n_row,)
    edges = np.flatnonzero(np.diff(on.astype(np.int8)))
    starts, stops = edges[0::2] + 1, edges[1::2] + 1
    centres_px = 0.5 * (starts + stops - 1)                             # (n_tick,)
    if len(centres_px) != 16:
        raise RuntimeError(f"expected 16 ruler ticks (0-15 cm), found {len(centres_px)}")
    px_per_tick, row0_px = np.polyfit(np.arange(16), centres_px, 1)
    return RULER_TICK_MM / px_per_tick, row0_px


# ------------------------------------------------------------------------- tracker


def signal_1d(strip: np.ndarray, y0_px: int, h_px: int = ROI_H_PX,
              square: bool = SQUARE_SIGNAL) -> np.ndarray:
    """
    The paper's 1-D signal: ROI brightness summed along image x, normalised to its max.

    :param strip: the ROI's columns over all image rows, shape (n_row, ROI_W_PX)
    :param y0_px: top row of the ROI in this frame
    :param h_px: ROI height in pixels
    :param square: square the normalised signal (paper's option for a shallow edge)
    :returns: float array of shape (h_px,), one value per image row, maximum 1
    """
    s = strip[y0_px:y0_px + h_px].sum(axis=1, dtype=np.float64)  # (h_px,)
    peak = s.max()
    s = s / peak if peak > 0 else s
    return s * s if square else s


def interpolate_signal(s: np.ndarray, factor: int = INTERP_FACTOR) -> tuple[np.ndarray, np.ndarray]:
    """
    Piecewise cubic Hermite (PCHIP) interpolation of the 1-D signal by `factor`.

    :param s: 1-D signal, one value per pixel row, shape (n,)
    :param factor: upsampling factor
    :returns: (row coordinate in pixels relative to the ROI top, interpolated signal),
        both of shape ((n - 1) * factor + 1,)
    """
    rows_px = np.arange(len(s), dtype=np.float64)
    fine_px = np.arange((len(s) - 1) * factor + 1) / factor  # ((n-1)*factor+1,)
    return fine_px, PchipInterpolator(rows_px, s)(fine_px)


def interface_position(s: np.ndarray, threshold: float = THRESHOLD_T,
                       factor: int = INTERP_FACTOR) -> float:
    """
    Interface position: first upward crossing of `threshold` on the interpolated signal.

    The search runs from the shallow (water) end of the ROI. NaN means the signal
    never rises through the threshold inside the ROI (including the case where it
    is already above it at the first row).

    :param s: normalised 1-D signal of one ROI, shape (n,)
    :param threshold: T, in normalised units
    :param factor: interpolation factor
    :returns: crossing position in pixels below the ROI top, or NaN
    """
    fine_px, s_fine = interpolate_signal(s, factor)
    d = s_fine - threshold
    idx = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0))
    return float(fine_px[idx[0] + 1]) if len(idx) else float("nan")


def track(path: Path = VIDEO_PATH, mm_per_px: float | None = None,
          row0_px: float = 0.0) -> dict[str, np.ndarray]:
    """
    Run the tracker over a whole recording.

    :param path: video file
    :param mm_per_px: image scale; None reads it (and row0_px) from the depth ruler
    :param row0_px: image row of zero depth, in pixels
    :returns: dict of per-frame arrays, each of shape (n_frame,):
        frame, t_video_s (s from the first frame), z_i_mm (depth below the ruler
        zero; NaN on failure), dz_i_mm (z_i - z_i at the first frame), roi_y0_px,
        fail (no crossing), jump_xi (II-D check tripped), dz_i_sent_mm (dz_i with
        the II-D hold applied), frame_diff (mean |grey difference| to the previous
        frame over the ROI columns, rows 300-500), repeat (frame_diff below
        REPEAT_DIFF_LEVEL)
    """
    if mm_per_px is None:
        mm_per_px, row0_px = ruler_scale(read_frame(path, 0))
    z_px, y0s, diffs = [], [], []
    y0_px, z0_px, prev = ROI_Y0_PX, None, None
    for strip in iter_frames(path, x0_px=ROI_X0_PX, w_px=ROI_W_PX):
        y0s.append(y0_px)
        z = y0_px + interface_position(signal_1d(strip, y0_px))
        z_px.append(z)
        if z0_px is None:
            if np.isnan(z):
                raise RuntimeError("no interface crossing in the first frame: ROI or T is wrong")
            z0_px = z
        # translate the ROI by the latest displacement, in whole pixels (Fig. 2)
        if not np.isnan(z):
            y0_px = ROI_Y0_PX + int(round(z - z0_px))
        body = strip[300:500].astype(np.int16)
        diffs.append(np.nan if prev is None else float(np.abs(body - prev).mean()))
        prev = body
    z_px = np.array(z_px)                                 # (n_frame,)
    n = len(z_px)
    z_mm = (z_px - row0_px) * mm_per_px                   # (n_frame,)
    dz_mm = (z_px - z0_px) * mm_per_px                    # (n_frame,)
    fail = np.isnan(z_px)
    # II-D: a step of xi or more from the previous value is replaced by that value
    jump = np.zeros(n, bool)
    jump[1:] = np.abs(np.diff(z_mm)) >= XI_JUMP_MM
    sent = dz_mm.copy()
    for i in range(1, n):
        if jump[i] or fail[i]:
            sent[i] = sent[i - 1]
    diffs = np.array(diffs)
    return {
        "frame": np.arange(n), "t_video_s": np.arange(n) / FPS_CONTAINER,
        "z_i_mm": z_mm, "dz_i_mm": dz_mm, "roi_y0_px": np.array(y0s),
        "fail": fail, "jump_xi": jump, "dz_i_sent_mm": sent,
        "frame_diff": diffs, "repeat": np.nan_to_num(diffs, nan=np.inf) < REPEAT_DIFF_LEVEL,
    }


def update_rate(frame_diff: np.ndarray) -> tuple[float, float, np.ndarray]:
    """
    Estimate the scanner's true image update rate from frame-to-frame differences.

    A screen recording at 30 fps of a slower scanner holds each scanner image for
    one or more container frames. The codec does not reproduce a held image exactly,
    so repeats are not bit-identical; instead the frame difference alternates between
    large (new scanner image) and small (held image, codec residue) while the phantom
    moves. The rate is read two ways: by counting frames whose difference exceeds the
    local 15-frame mean, and from the spectral peak of the difference normalised by
    that mean. The spectrum cannot tell f from 30 - f; the count settles which.

    :param frame_diff: mean |grey difference| to the previous frame, shape (n_frame,),
        NaN for the first frame
    :returns: (rate from the spectral peak in Hz, rate from counting in Hz,
        boolean per-frame estimate "this frame shows a new scanner image", which is
        only meaningful while the phantom is moving)
    """
    x = np.nan_to_num(frame_diff, nan=0.0)
    env = np.convolve(x, np.ones(15) / 15, mode="same")            # (n_frame,)
    moving = env > np.percentile(env, 60)
    new = x > env
    rate_count_hz = FPS_CONTAINER * new[moving].sum() / moving.sum()
    y = np.where(moving, x / np.maximum(env, 1e-9) - 1.0, 0.0)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))             # (n_frame//2+1,)
    f_hz = np.fft.rfftfreq(len(y), 1.0 / FPS_CONTAINER)
    band = f_hz > 5.0
    f_peak_hz = float(f_hz[band][spec[band].argmax()])
    alias_hz = FPS_CONTAINER - f_peak_hz
    rate_spec_hz = f_peak_hz if abs(f_peak_hz - rate_count_hz) <= abs(alias_hz - rate_count_hz) else alias_hz
    return rate_spec_hz, float(rate_count_hz), new


# ------------------------------------------------------------------------- arm log


def load_arm(path: Path = ARM_H5_PATH) -> dict:
    """
    Load the logged phantom position and the planned breath table (file opened "r").

    :param path: run file holding arm_log and phases/test
    :returns: dict with t_s (s since trajectory sample 0, shape (n,)), host_t_s
        (shape (n,)), disp_mm (logged position minus home in the array frame, shape
        (n, 3)), t_first_s (host time of trajectory sample 0), breaths (list of
        dicts from trajectory_meta), lead_in_s, meta. Home is the mean logged
        position over the lead-in before the first breath.
    """
    with h5py.File(path, "r") as f:
        host_t_s = f["arm_log/host_t"][:]                         # (n,)
        p_m = f["arm_log/p_m"][:]                                 # (n, 3)
        meta = json.loads(f["phases/test"].attrs["trajectory_meta"])
        t_first_s = json.loads(f["phases/test"].attrs["stream_result"])["t_first"]
    t_s = host_t_s - t_first_s
    lead_in_s = meta["breaths"][0]["start_s"]
    home_m = p_m[(t_s >= 0) & (t_s < lead_in_s)].mean(axis=0)
    return {"t_s": t_s, "host_t_s": host_t_s, "disp_mm": (p_m - home_m) * 1e3,
            "t_first_s": t_first_s, "breaths": meta["breaths"], "lead_in_s": lead_in_s,
            "meta": meta}


def arm_at(arm: dict, t_s: np.ndarray) -> np.ndarray:
    """
    Logged displacement interpolated linearly to arbitrary trajectory times.

    :param arm: output of load_arm
    :param t_s: times in s since trajectory sample 0, shape (m,)
    :returns: displacement from home in mm, shape (m, 3); NaN outside the log
    """
    out = np.column_stack([np.interp(t_s, arm["t_s"], arm["disp_mm"][:, k],
                                     left=np.nan, right=np.nan) for k in range(3)])
    return out  # (m, 3)


# ----------------------------------------------------------------------- alignment


def breath_peaks(t_s: np.ndarray, d_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Peak time and signed peak height of each breath in a displacement trace.

    :param t_s: sample times in s, shape (n,)
    :param d_mm: displacement in mm, shape (n,); NaNs are treated as zero
    :returns: (peak times in s, signed peak values in mm), each of shape (n_breath,)
    """
    d = np.nan_to_num(d_mm)
    sgn = np.sign(d[np.abs(d).argmax()])
    dt_s = np.median(np.diff(t_s))
    idx, _ = find_peaks(sgn * d, prominence=PEAK_PROMINENCE_MM,
                        distance=max(1, int(PEAK_DISTANCE_S / dt_s)))
    return t_s[idx], d[idx]


def match_breaths(t_pk_vid_s: np.ndarray, h_pk_vid_mm: np.ndarray, t_pk_arm_s: np.ndarray,
                  h_pk_arm_mm: np.ndarray) -> list[dict]:
    """
    Score every possible position of the video's breath sequence in the logged one.

    Two independent patterns are compared at each candidate start breath: the
    peak-to-peak spacing (clock-offset free) and the peak heights (scale free).

    :param t_pk_vid_s: video breath peak times in s, shape (n_vid,)
    :param h_pk_vid_mm: video breath peak heights in mm, shape (n_vid,)
    :param t_pk_arm_s: logged breath peak times in s, shape (n_arm,)
    :param h_pk_arm_mm: logged breath peak heights in mm, shape (n_arm,)
    :returns: one dict per candidate start (zero-based k): k, spacing_rms_s,
        height_corr, mean_dt_s (mean logged-minus-video peak time)
    """
    n_vid, out = len(t_pk_vid_s), []
    for k in range(len(t_pk_arm_s) - n_vid + 1):
        ta, ha = t_pk_arm_s[k:k + n_vid], h_pk_arm_mm[k:k + n_vid]
        out.append({"k": k,
                    "spacing_rms_s": float(np.sqrt(np.mean((np.diff(ta) - np.diff(t_pk_vid_s)) ** 2))),
                    "height_corr": float(np.corrcoef(np.abs(ha), np.abs(h_pk_vid_mm))[0, 1]),
                    "mean_dt_s": float(np.mean(ta - t_pk_vid_s))})
    return out


def first_crossing(t_s: np.ndarray, d_mm: np.ndarray, level_mm: float, t_from_s: float = -np.inf,
                   t_to_s: float = np.inf, inclusive: bool = False) -> float:
    """
    Time of the first sample in a window at which |d| exceeds a level.

    :param t_s: sample times in s, shape (n,)
    :param d_mm: displacement in mm, shape (n,)
    :param level_mm: threshold on |d| in mm
    :param t_from_s: start of the search window in s
    :param t_to_s: end of the search window in s
    :param inclusive: use |d| >= level (the paper's gating test) instead of >
    :returns: time of that sample in s, or NaN if there is none
    """
    a = np.abs(np.nan_to_num(d_mm))
    hit = (a >= level_mm) if inclusive else (a > level_mm)
    idx = np.flatnonzero(hit & (t_s >= t_from_s) & (t_s <= t_to_s))
    return float(t_s[idx[0]]) if len(idx) else float("nan")


def fit_axes(dz_mm: np.ndarray, disp_mm: np.ndarray) -> dict:
    """
    Least-squares fits of the tracked displacement on the logged arm components.

    The planned path has x and y exactly proportional (same phase), so the three-
    column fit is rank deficient in practice: the minimum-norm solution is returned
    and its condition number reported. The identifiable model is two columns, the
    in-plane x-y direction of the path and z.

    :param dz_mm: tracked displacement in mm, shape (n,)
    :param disp_mm: logged displacement from home in mm, shape (n, 3)
    :returns: dict with, per model ("x", "y", "z", "xyz", "uz"), a dict of coef
        (per regressor), intercept_mm, r2, rms_mm, pred_mm (shape (n,), NaN where
        inputs are NaN); plus u_xy (unit in-plane direction, shape (2,)), cond_xyz
        and rms_z_unit_mm (RMS of dz minus the logged z itself, gain 1, no offset)
    """
    ok = np.isfinite(dz_mm) & np.isfinite(disp_mm).all(axis=1)
    y, d = dz_mm[ok], disp_mm[ok]
    u_xy = np.linalg.svd(d[:, :2] - d[:, :2].mean(axis=0), full_matrices=False)[2][0]
    u_xy = u_xy * np.sign(u_xy[np.abs(u_xy).argmax()])
    cols = {"x": d[:, [0]], "y": d[:, [1]], "z": d[:, [2]], "xyz": d,
            "uz": np.column_stack([d[:, :2] @ u_xy, d[:, 2]])}
    out = {"u_xy": u_xy, "cond_xyz": float(np.linalg.cond(d - d.mean(axis=0))),
           "rms_z_unit_mm": float(np.sqrt(np.mean((y - d[:, 2]) ** 2))), "n": int(ok.sum())}
    for name, a in cols.items():
        A = np.column_stack([a, np.ones(len(a))])
        coef = np.linalg.lstsq(A, y, rcond=1e-6)[0]
        res = y - A @ coef
        pred = np.full(len(dz_mm), np.nan)
        pred[ok] = A @ coef
        out[name] = {"coef": coef[:-1], "intercept_mm": float(coef[-1]),
                     "r2": float(1 - res.var() / y.var()),
                     "rms_mm": float(np.sqrt(np.mean(res ** 2))), "pred_mm": pred}
    return out


def breath_lags(t_vid_arm_s: np.ndarray, dz_mm: np.ndarray, arm: dict, coef_z: float,
                intercept_mm: float, max_lag_s: float = 0.4, step_s: float = 0.002) -> np.ndarray:
    """
    Residual timing error per logged breath: the shift that best lines the tracked
    trace up with the logged z motion (scaled by the fitted gain) over that breath.

    Positive lag means the video trace is late relative to the arm log.

    :param t_vid_arm_s: video frame times on the arm time base in s, shape (n,)
    :param dz_mm: tracked displacement in mm, shape (n,)
    :param arm: output of load_arm
    :param coef_z: fitted gain of dz on the logged z
    :param intercept_mm: fitted offset in mm
    :param max_lag_s: half-width of the lag search in s
    :param step_s: lag step in s
    :returns: lag in s per logged breath, shape (n_breath,); NaN for breaths not
        fully inside the video
    """
    lags_s = np.arange(-max_lag_s, max_lag_s + step_s / 2, step_s)
    out = np.full(len(arm["breaths"]), np.nan)
    for i, b in enumerate(arm["breaths"]):
        m = (t_vid_arm_s >= b["start_s"] - 0.3) & (t_vid_arm_s <= b["dwell_start_s"] + 0.3)
        if m.sum() < 20 or t_vid_arm_s[0] > b["start_s"] - 0.3 or t_vid_arm_s[-1] < b["dwell_start_s"] + 0.3:
            continue
        sse = [np.nansum((dz_mm[m] - intercept_mm
                          - coef_z * np.interp(t_vid_arm_s[m] - lag, arm["t_s"], arm["disp_mm"][:, 2])) ** 2)
               for lag in lags_s]
        out[i] = lags_s[int(np.argmin(sse))]
    return out


def rest_mask(t_vid_arm_s: np.ndarray, arm: dict) -> np.ndarray:
    """
    Frames that fall in a logged rest at home (lead-in and the dwell after each
    breath), with REST_MARGIN_S trimmed from each end of every rest.

    :param t_vid_arm_s: video frame times on the arm time base in s, shape (n,)
    :param arm: output of load_arm
    :returns: integer array of shape (n,): 0 outside rests, otherwise 1 + the index
        of the preceding breath (1 = lead-in, 2 = rest after breath 1, ...)
    """
    lab = np.zeros(len(t_vid_arm_s), int)
    spans = [(0.0, arm["lead_in_s"])] + [(b["dwell_start_s"], b["end_s"]) for b in arm["breaths"]]
    for j, (t0_s, t1_s) in enumerate(spans):
        lo_s = t0_s + (REST_MARGIN_S[0] if j else 0.0)
        lab[(t_vid_arm_s >= lo_s) & (t_vid_arm_s <= t1_s - REST_MARGIN_S[1])] = j + 1
    return lab


def onset_delays(t_vid_arm_s: np.ndarray, dz_mm: np.ndarray, arm: dict, level_mm: float,
                 inclusive: bool = False) -> dict[str, np.ndarray]:
    """
    Per breath: how long after the planned inhale start |dz_i| first passes a level,
    and where the phantom really was (logged, 3-D) at that frame.

    :param t_vid_arm_s: video frame times on the arm time base in s, shape (n,)
    :param dz_mm: tracked displacement in mm, shape (n,)
    :param arm: output of load_arm
    :param level_mm: threshold on |dz_i| in mm
    :param inclusive: use >= (the paper's gating test) instead of >
    :returns: dict of arrays of shape (n_breath,): delay_s (NaN if the breath is
        not in the video or never detected), disp3d_mm (norm of logged x, y, z at
        detection), xyz_mm (shape (n_breath, 3)), pre (True where |dz_i| was already
        past the level at the last frame before the planned start)
    """
    nb = len(arm["breaths"])
    delay_s, pre = np.full(nb, np.nan), np.zeros(nb, bool)
    xyz_mm = np.full((nb, 3), np.nan)
    a = np.abs(np.nan_to_num(dz_mm))
    hit = (a >= level_mm) if inclusive else (a > level_mm)
    for i, b in enumerate(arm["breaths"]):
        if t_vid_arm_s[0] > b["start_s"] or t_vid_arm_s[-1] < b["end_inhale_s"]:
            continue
        before = np.flatnonzero(t_vid_arm_s < b["start_s"])
        pre[i] = bool(len(before)) and bool(hit[before[-1]])
        t_hit_s = first_crossing(t_vid_arm_s, dz_mm, level_mm, b["start_s"], b["dwell_start_s"], inclusive)
        if np.isfinite(t_hit_s):
            delay_s[i] = t_hit_s - b["start_s"]
            xyz_mm[i] = arm_at(arm, np.array([t_hit_s]))[0]
    return {"delay_s": delay_s, "disp3d_mm": np.linalg.norm(xyz_mm, axis=1), "xyz_mm": xyz_mm, "pre": pre}


# ------------------------------------------------------------------------- figures


def fig_roi_signal(path: Path, trk: dict[str, np.ndarray], mm_per_px: float, row0_px: float,
                   i_a: int, i_b: int) -> Figure:
    """
    Two frames with the ROI drawn, and their 1-D signals with T (after paper Fig. 3).

    :param path: video file
    :param trk: output of track
    :param mm_per_px: image scale
    :param row0_px: image row of zero depth
    :param i_a: frame index of the reference time t0
    :param i_b: frame index of the second time
    :returns: the figure
    """
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    x_lo, x_hi, y_lo, y_hi = 250, 900, 240, 560
    ax_s = fig.add_subplot(gs[1, :])
    for j, (i, col, name) in enumerate([(i_a, "C0", "t0"), (i_b, "C3", "t")]):
        frame = read_frame(path, i)
        y0 = int(trk["roi_y0_px"][i])
        ax = fig.add_subplot(gs[0, j])
        ext = ((x_lo - 576) * mm_per_px, (x_hi - 576) * mm_per_px,
               (y_hi - row0_px) * mm_per_px, (y_lo - row0_px) * mm_per_px)
        ax.imshow(frame[y_lo:y_hi, x_lo:x_hi], cmap="gray", vmin=0, vmax=255, extent=ext, aspect="equal")
        bx = np.array([ROI_X0_PX, ROI_X0_PX + ROI_W_PX, ROI_X0_PX + ROI_W_PX, ROI_X0_PX, ROI_X0_PX])
        by = np.array([y0, y0, y0 + ROI_H_PX, y0 + ROI_H_PX, y0])
        ax.plot((bx - 576) * mm_per_px, (by - row0_px) * mm_per_px, "--", color="deepskyblue", lw=1.5)
        ax.axhline(trk["z_i_mm"][i], color="yellow", lw=0.6, ls=":")
        ax.set_title(f"({'ab'[j]}) {name}: frame {i}, t = {trk['t_video_s'][i]:.2f} s, "
                     f"dz_i = {trk['dz_i_mm'][i]:+.2f} mm", fontsize=10)
        ax.set_xlabel("image x from probe axis (mm)")
        ax.set_ylabel("depth z (mm)")
        s = signal_1d(frame[:, ROI_X0_PX:ROI_X0_PX + ROI_W_PX], y0)
        fine_px, s_fine = interpolate_signal(s)
        ax_s.plot((y0 + fine_px - row0_px) * mm_per_px, s_fine, color=col, ls="-" if j == 0 else "--",
                  label=f"s({name}), ROI rows {y0}-{y0 + ROI_H_PX}")
        ax_s.plot(trk["z_i_mm"][i], THRESHOLD_T, "kx", ms=9)
        ax_s.axvline(trk["z_i_mm"][i], color=col, lw=0.7, ls=":")
    ax_s.axhline(THRESHOLD_T, color="k", ls="--", lw=1, label=f"T = {THRESHOLD_T}")
    ax_s.set_xlabel("depth z (mm)")
    ax_s.set_ylabel("normalised 1-D signal")
    ax_s.set_title(f"(c) ROI signal, {INTERP_FACTOR}x PCHIP; crossings marked x; "
                   f"dz_i = {trk['dz_i_mm'][i_b] - trk['dz_i_mm'][i_a]:+.2f} mm", fontsize=10)
    ax_s.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_overlay(t_s: np.ndarray, dz_mm: np.ndarray, disp_mm: np.ndarray, fit: dict, arm: dict,
                zoom_s: tuple[float, float]) -> Figure:
    """
    Tracked dz_i over the logged arm motion: whole recording and a three-breath zoom.

    :param t_s: video frame times on the arm time base in s, shape (n,)
    :param dz_mm: tracked displacement in mm, shape (n,)
    :param disp_mm: logged displacement at the frame times in mm, shape (n, 3)
    :param fit: output of fit_axes
    :param arm: output of load_arm
    :param zoom_s: (start, end) of the zoom window in s on the arm time base
    :returns: the figure
    """
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), gridspec_kw={"height_ratios": [1, 1, 0.6]})
    for ax, lim in zip(axes[:2], [(t_s[0], t_s[-1]), zoom_s]):
        ax.plot(arm["t_s"], arm["disp_mm"][:, 2], color="0.55", lw=2.2, label="logged array z (gain 1)")
        ax.plot(t_s, fit["z"]["pred_mm"], color="C1", lw=1,
                label=f"fit on z: {fit['z']['coef'][0]:.3f} z {fit['z']['intercept_mm']:+.3f} mm")
        ax.plot(t_s, dz_mm, color="C0", lw=0.9, marker="." if ax is axes[1] else None, ms=3,
                label="tracked dz_i (edge tracker)")
        ax.set_xlim(*lim)
        ax.set_ylabel("displacement (mm)")
        ax.grid(alpha=0.3)
    for b in arm["breaths"]:
        axes[1].axvline(b["start_s"], color="g", lw=0.7, ls="--")
    axes[0].legend(fontsize=8, ncol=3, loc="upper right")
    axes[0].set_title("Tracked interface displacement against the logged arm motion (video placed "
                      "on the arm time base from its first frame of motion)", fontsize=10)
    axes[1].set_title("zoom; dashed green = planned inhale start", fontsize=10)
    axes[2].plot(t_s, dz_mm - fit["z"]["pred_mm"], color="C3", lw=0.7, label="dz_i - fit on z")
    axes[2].plot(t_s, dz_mm - fit["uz"]["pred_mm"], color="k", lw=0.7, label="dz_i - fit on (x-y path direction, z)")
    axes[2].set_xlim(t_s[0], t_s[-1])
    axes[2].set_ylabel("residual (mm)")
    axes[2].set_xlabel("time since trajectory sample 0 (s)")
    axes[2].legend(fontsize=8, ncol=2)
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_scatter(dz_mm: np.ndarray, disp_mm: np.ndarray, fit: dict) -> Figure:
    """
    Tracked dz_i against each logged component, with the single-axis fits.

    :param dz_mm: tracked displacement in mm, shape (n,)
    :param disp_mm: logged displacement at the frame times in mm, shape (n, 3)
    :param fit: output of fit_axes
    :returns: the figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for k, (ax, name) in enumerate(zip(axes, "xyz")):
        ax.plot(disp_mm[:, k], dz_mm, ".", ms=2, color="C0", alpha=0.5)
        xs = np.array([np.nanmin(disp_mm[:, k]), np.nanmax(disp_mm[:, k])])
        f = fit[name]
        ax.plot(xs, f["coef"][0] * xs + f["intercept_mm"], "C3-", lw=1.2,
                label=f"dz_i = {f['coef'][0]:+.3f} {name} {f['intercept_mm']:+.3f}\n"
                      f"R2 = {f['r2']:.4f}, rms = {f['rms_mm']:.3f} mm")
        if name == "z":
            ax.plot(xs, xs, "k--", lw=0.8, label="unit gain")
        ax.set_xlabel(f"logged array {name} from home (mm)")
        ax.set_ylabel("tracked dz_i (mm)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Tracked dz_i against each logged arm component (all aligned frames)", fontsize=10)
    fig.tight_layout()
    return fig


def fig_rest_noise(t_s: np.ndarray, dz_mm: np.ndarray, rest: np.ndarray, sigma_mm: float) -> Figure:
    """
    dz_i during the logged rests at home: trace, per-rest means and histogram.

    :param t_s: video frame times on the arm time base in s, shape (n,)
    :param dz_mm: tracked displacement in mm, shape (n,)
    :param rest: output of rest_mask, shape (n,)
    :param sigma_mm: rest-noise standard deviation in mm
    :returns: the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.4, 1]})
    m = rest > 0
    axes[0].plot(t_s[m], dz_mm[m], ".", ms=2.5, color="C0", label="dz_i in rests")
    for j in np.unique(rest[m]):
        mj = rest == j
        axes[0].plot([t_s[mj][0], t_s[mj][-1]], [dz_mm[mj].mean()] * 2, "k-", lw=1.5)
    for k, c in zip((1, 3, 5), ("0.6", "C1", "C3")):
        axes[0].axhline(k * sigma_mm, color=c, lw=0.8, ls="--", label=f"+/-{k} sigma")
        axes[0].axhline(-k * sigma_mm, color=c, lw=0.8, ls="--")
    axes[0].set_xlabel("time since trajectory sample 0 (s)")
    axes[0].set_ylabel("dz_i (mm)")
    axes[0].set_title(f"dz_i at rest (trimmed rests; black = mean of each rest); sigma = {sigma_mm:.4f} mm, "
                      f"max |dz_i| = {np.abs(dz_mm[m]).max():.3f} mm; 1 mm gate is off scale", fontsize=9)
    axes[0].legend(fontsize=8, ncol=4)
    axes[0].grid(alpha=0.3)
    axes[1].hist(dz_mm[m], bins=40, color="C0")
    axes[1].set_xlabel("dz_i at rest (mm)")
    axes[1].set_ylabel("frames")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------- main


def _stats(x: np.ndarray, unit: str, scale: float = 1.0) -> str:
    """
    One-line distribution summary of the finite values of an array.

    :param x: values, any shape
    :param unit: unit label to print
    :param scale: multiplier applied before printing
    :returns: formatted string
    """
    v = x[np.isfinite(x)] * scale
    if not len(v):
        return "n=0"
    return (f"n={len(v)} median={np.median(v):.3g} mean={v.mean():.3g} std={v.std():.3g} "
            f"min={v.min():.3g} max={v.max():.3g} {unit}")


def main() -> None:
    """
    Track Image18, place it on the arm time base, compare with the arm log, and
    write the CSVs, figures and text output.

    :returns: None
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mm_per_px, row0_px = ruler_scale(read_frame(VIDEO_PATH, 0))
    log(f"video {VIDEO_PATH}")
    log(f"ruler: {mm_per_px:.5f} mm/px ({1 / mm_per_px:.3f} px/mm), 0 cm tick at row {row0_px:.2f} px")
    log(f"ROI x {ROI_X0_PX}-{ROI_X0_PX + ROI_W_PX} px ({ROI_W_PX * mm_per_px:.1f} mm wide), "
        f"rows {ROI_Y0_PX}-{ROI_Y0_PX + ROI_H_PX} px at t0 ({ROI_H_PX * mm_per_px:.1f} mm tall); "
        f"T = {THRESHOLD_T}; squared = {SQUARE_SIGNAL}; depth resolution "
        f"{mm_per_px / INTERP_FACTOR * 1e3:.1f} um")

    trk = track(VIDEO_PATH, mm_per_px, row0_px)
    t_vid_s, dz_mm = trk["t_video_s"], trk["dz_i_mm"]
    n = len(dz_mm)
    rate_spec_hz, rate_count_hz, new_est = update_rate(trk["frame_diff"])
    log(f"frames {n} at {FPS_CONTAINER:.0f} fps container ({n / FPS_CONTAINER:.2f} s); "
        f"z_i(t0) = {trk['z_i_mm'][0]:.2f} mm; dz_i range {np.nanmin(dz_mm):+.3f} .. {np.nanmax(dz_mm):+.3f} mm")
    log(f"tracking failures (no crossing in ROI): {int(trk['fail'].sum())}; "
        f"II-D jumps |z_i(t)-z_i(t-dt)| >= {XI_JUMP_MM} mm: {int(trk['jump_xi'].sum())}; "
        f"largest frame-to-frame step {np.nanmax(np.abs(np.diff(dz_mm))):.3f} mm")
    log(f"true update rate: {rate_spec_hz:.2f} Hz from the frame-difference spectrum, "
        f"{rate_count_hz:.2f} Hz by counting 'new image' frames while moving; "
        f"bit-identical consecutive frames in the ROI columns: {int((trk['frame_diff'] == 0).sum())}")

    arm = load_arm()
    breaths = arm["breaths"]
    log(f"\narm log {ARM_H5_PATH.name}: {len(arm['t_s'])} samples, {arm['t_s'][0]:.2f} .. {arm['t_s'][-1]:.2f} s "
        f"on the trajectory clock; {len(breaths)} planned breaths, last ends {breaths[-1]['end_s']:.2f} s")

    # which logged breath does the video start on: spacing and height patterns
    t_pk_v, h_pk_v = breath_peaks(t_vid_s, dz_mm)
    log(f"\nvideo: {len(t_pk_v)} breath peaks, first at {t_pk_v[0]:.2f} s, last at {t_pk_v[-1]:.2f} s; "
        f"peak dz_i {np.abs(h_pk_v).min():.2f} .. {np.abs(h_pk_v).max():.2f} mm")
    amp = np.array([b["amp_scale"] for b in breaths])
    best = {}
    for k_ax, name in enumerate("xyz"):
        t_pk_a, h_pk_a = breath_peaks(arm["t_s"], arm["disp_mm"][:, k_ax])
        cands = match_breaths(t_pk_v, h_pk_v, t_pk_a, h_pk_a)
        log(f"match against logged {name} peaks ({len(t_pk_a)} found):")
        for c in cands:
            log(f"   start at breath {c['k'] + 1:2d}: spacing rms {c['spacing_rms_s'] * 1e3:7.1f} ms, "
                f"height corr {c['height_corr']:+.3f}, mean peak-time difference {c['mean_dt_s']:+.3f} s")
        best[name] = min(cands, key=lambda c: c["spacing_rms_s"])
    k0 = best["z"]["k"]
    if len({b["k"] for b in best.values()}) != 1:
        log("WARNING: the three logged axes disagree on the starting breath")
    log(f"height pattern vs planned amp_scale, start breath {k0 + 1}: corr "
        f"{np.corrcoef(np.abs(h_pk_v), amp[k0:k0 + len(h_pk_v)])[0, 1]:+.3f}")
    log(f"=> first video breath is logged breath {k0 + 1}; video holds breath peaks "
        f"{k0 + 1}..{k0 + len(t_pk_v)} of {len(breaths)}")

    # first frame of motion in the video: quiet-window noise, then 5 sigma
    t_1mm_s = first_crossing(t_vid_s, dz_mm, ONSET_GATE_MM)
    quiet = t_vid_s < t_1mm_s - 1.0
    if quiet.sum() < 10:
        raise RuntimeError("video does not start with a rest: no quiet window before the first breath")
    sig_quiet_mm = dz_mm[quiet].std()
    lvl_mm = 5.0 * sig_quiet_mm
    t_fm_vid_s = first_crossing(t_vid_s, dz_mm, lvl_mm, t_from_s=t_vid_s[quiet][-1])
    log(f"\nfirst frame of motion: quiet window {quiet.sum()} frames, std {sig_quiet_mm:.4f} mm; "
        f"|dz_i| > 5 sigma = {lvl_mm:.3f} mm first at frame {int(round(t_fm_vid_s * FPS_CONTAINER))} "
        f"(t_video = {t_fm_vid_s:.3f} s)")

    # offset: step 0 uses the planned inhale start; then the logged z crossing of the same level
    offset_s = breaths[k0]["start_s"] - t_fm_vid_s
    log(f"offset step 0 (first-motion frame = planned inhale start of breath {k0 + 1}, "
        f"{breaths[k0]['start_s']:.3f} s): t_arm = t_video {offset_s:+.3f} s")
    for it in range(3):
        fit = fit_axes(dz_mm, arm_at(arm, t_vid_s + offset_s))
        g, c0 = fit["z"]["coef"][0], fit["z"]["intercept_mm"]
        t_x_arm_s = first_crossing(arm["t_s"], g * arm["disp_mm"][:, 2], lvl_mm,
                                   breaths[k0]["start_s"], breaths[k0]["end_inhale_s"])
        offset_s = t_x_arm_s - t_fm_vid_s
        log(f"offset step {it + 1}: gain on z {g:.4f}; logged {g:.3f}*z passes {lvl_mm:.3f} mm at "
            f"{t_x_arm_s:.3f} s ({(t_x_arm_s - breaths[k0]['start_s']) * 1e3:.0f} ms after planned start) "
            f"=> t_arm = t_video {offset_s:+.4f} s")
    t_arm_s = t_vid_s + offset_s                                  # (n_frame,)
    disp_mm = arm_at(arm, t_arm_s)                                # (n_frame, 3)
    fit = fit_axes(dz_mm, disp_mm)
    log(f"ALIGNMENT: t_arm = t_video {offset_s:+.4f} s (video frame 0 is at {offset_s:.3f} s on the "
        f"trajectory clock, host_t {arm['t_first_s'] + offset_s:.3f}); video spans "
        f"{t_arm_s[0]:.2f} .. {t_arm_s[-1]:.2f} s of a trajectory ending at {breaths[-1]['end_s']:.2f} s")
    n_full = sum(1 for b in breaths if t_arm_s[0] <= b["start_s"] and t_arm_s[-1] >= b["end_s"])
    n_part = sum(1 for b in breaths if b["start_s"] < t_arm_s[-1] < b["end_s"])
    log(f"breaths wholly inside the video: {n_full}; cut off at the end: {n_part}; "
        f"lead-in rest seen before breath {k0 + 1}: {breaths[k0]['start_s'] - t_arm_s[0]:.2f} s")

    # what the tracker measures
    log("\nregression of dz_i on the logged components (first-motion alignment):")
    for name in "xyz":
        f = fit[name]
        log(f"   {name} only : dz_i = {f['coef'][0]:+.4f} {name} {f['intercept_mm']:+.4f} mm, "
            f"R2 = {f['r2']:.5f}, rms residual {f['rms_mm']:.4f} mm")
    f = fit["uz"]
    log(f"   x-y path direction u = [{fit['u_xy'][0]:.4f}, {fit['u_xy'][1]:.4f}] and z: "
        f"dz_i = {f['coef'][0]:+.4f} u {f['coef'][1]:+.4f} z {f['intercept_mm']:+.4f} mm, "
        f"R2 = {f['r2']:.5f}, rms residual {f['rms_mm']:.4f} mm")
    f = fit["xyz"]
    log(f"   x, y, z (minimum norm; condition number of the logged x, y, z {fit['cond_xyz']:.0f}): "
        f"dz_i = {f['coef'][0]:+.4f} x {f['coef'][1]:+.4f} y {f['coef'][2]:+.4f} z {f['intercept_mm']:+.4f} mm, "
        f"R2 = {f['r2']:.5f}, rms residual {f['rms_mm']:.4f} mm")
    log(f"   RMS of dz_i - logged z (gain 1, no offset): {fit['rms_z_unit_mm']:.4f} mm over {fit['n']} frames")
    log("   same fits against a global time shift (timing error and x-y coupling are confounded,")
    log("   because x-y leads z within each breath):")
    for sh_s in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15):
        fs = fit_axes(dz_mm, arm_at(arm, t_arm_s - sh_s))
        log(f"      video assumed {sh_s * 1e3:+5.0f} ms late: z-only gain {fs['z']['coef'][0]:.4f} "
            f"rms {fs['z']['rms_mm']:.4f} mm | u,z coef {fs['uz']['coef'][0]:+.4f}, {fs['uz']['coef'][1]:+.4f} "
            f"rms {fs['uz']['rms_mm']:.4f} mm | unit-gain z rms {fs['rms_z_unit_mm']:.4f} mm")
    shifts_s = np.arange(-0.25, 0.2501, 0.005)
    rms_sh = np.array([fit_axes(dz_mm, arm_at(arm, t_arm_s - sh))["z"]["rms_mm"] for sh in shifts_s])
    shift_best_s = float(shifts_s[rms_sh.argmin()])
    fit_b = fit_axes(dz_mm, arm_at(arm, t_arm_s - shift_best_s))
    log(f"   the z-only fit is best with the video {shift_best_s * 1e3:+.0f} ms late: gain {fit_b['z']['coef'][0]:.4f}, "
        f"R2 = {fit_b['z']['r2']:.5f}, rms {fit_b['z']['rms_mm']:.4f} mm; unit-gain rms {fit_b['rms_z_unit_mm']:.4f} mm; "
        f"(u, z) there: {fit_b['uz']['coef'][0]:+.4f} u {fit_b['uz']['coef'][1]:+.4f} z, rms {fit_b['uz']['rms_mm']:.4f} mm")
    log(f"   'shape' alignment used as the alternative below: t_arm = t_video {offset_s - shift_best_s:+.4f} s")

    # residual timing error across the recording
    lag_s = breath_lags(t_arm_s, dz_mm, arm, fit["z"]["coef"][0], fit["z"]["intercept_mm"])
    okl = np.isfinite(lag_s)
    t_b_s = np.array([b["start_s"] for b in breaths])
    slope, icpt = np.polyfit(t_b_s[okl], lag_s[okl], 1)
    log("\nresidual lag per breath (shift of dz_i that best fits gain*logged z; + = video late):")
    log("   " + " ".join(f"{v * 1e3:+.0f}" for v in lag_s[okl]) + "  ms")
    log(f"   {_stats(lag_s, 'ms', 1e3)}")
    log(f"   linear trend {slope * 1e6:+.0f} ppm ({slope * 1e3 * (t_b_s[okl][-1] - t_b_s[okl][0]):+.1f} ms from "
        f"the first to the last breath); scatter about the trend "
        f"{(lag_s[okl] - slope * t_b_s[okl] - icpt).std() * 1e3:.1f} ms")
    pk_dt_s = t_pk_v + offset_s - breath_peaks(arm["t_s"], arm["disp_mm"][:, 2])[0][k0:k0 + len(t_pk_v)]
    log(f"   peak-time difference video - logged z: {_stats(pk_dt_s, 'ms', 1e3)}")

    # rest noise
    rest = rest_mask(t_arm_s, arm)
    m_rest = rest > 0
    sigma_mm = dz_mm[m_rest].std()
    within = np.sqrt(np.mean([dz_mm[rest == j].var() for j in np.unique(rest[m_rest])]))
    rest_means = np.array([dz_mm[rest == j].mean() for j in np.unique(rest[m_rest])])
    log(f"\nrest noise: {int(m_rest.sum())} frames in {len(rest_means)} rests "
        f"(each trimmed {REST_MARGIN_S[0]} s / {REST_MARGIN_S[1]} s at start / end)")
    log(f"   std of dz_i over all rest frames {sigma_mm:.4f} mm (mean {dz_mm[m_rest].mean():+.4f} mm); "
        f"pooled within-rest std {within:.4f} mm; rest means range {rest_means.min():+.3f} .. "
        f"{rest_means.max():+.3f} mm; largest |dz_i| at rest {np.abs(dz_mm[m_rest]).max():.3f} mm")
    log(f"   error against the logged motion: rms(dz_i - logged z) = {fit['rms_z_unit_mm']:.4f} mm; "
        f"rms residual of the z fit {fit['z']['rms_mm']:.4f} mm; of the (u, z) fit {fit['uz']['rms_mm']:.4f} mm")

    # first-motion detection delay per breath
    arm_lag_s = np.array([first_crossing(arm["t_s"], np.linalg.norm(arm["disp_mm"], axis=1), 0.05,
                                         b["start_s"], b["end_inhale_s"]) - b["start_s"] for b in breaths])
    log(f"\nlogged onset used: planned inhale start (trajectory_meta start_s). For reference the logged "
        f"3-D displacement first exceeds 0.05 mm {_stats(arm_lag_s, 'ms', 1e3)} after it")
    crit = [(f"{k:.0f} sigma", k * sigma_mm, False) for k in ONSET_K_SIGMA] + [("1 mm gate", ONSET_GATE_MM, True)]
    det = {}
    for name, lv_mm, inc in crit:
        d = onset_delays(t_arm_s, dz_mm, arm, lv_mm, inc)
        det[name] = d
        a = np.abs(dz_mm)
        n_false = int(((a >= lv_mm) if inc else (a > lv_mm))[m_rest].sum())
        log(f"criterion |dz_i| {'>=' if inc else '>'} {lv_mm:.3f} mm ({name}):")
        log(f"   delay after planned inhale start: {_stats(d['delay_s'], 'ms', 1e3)}")
        log(f"   logged 3-D displacement at detection: {_stats(d['disp3d_mm'], 'mm')}")
        log(f"   logged x, y, z at detection (median): "
            + ", ".join(f"{v:+.3f}" for v in np.nanmedian(d["xyz_mm"], axis=0)) + " mm")
        log(f"   already past the level at the frame before onset: {int(d['pre'].sum())} breaths; "
            f"rest frames past the level: {n_false} of {int(m_rest.sum())}")
    log("per breath: index, amp_scale, then delay (ms) / 3-D displacement (mm) for " + ", ".join(c[0] for c in crit))
    for i, b in enumerate(breaths):
        if np.isfinite(det[crit[0][0]]["delay_s"][i]) or np.isfinite(det[crit[2][0]]["delay_s"][i]):
            log(f"   {b['index']:2d} {b['amp_scale']:.3f}  " + "   ".join(
                f"{det[c[0]]['delay_s'][i] * 1e3:6.0f} / {det[c[0]]['disp3d_mm'][i]:5.2f}"
                + ("*" if det[c[0]]["pre"][i] else " ") for c in crit))
    log("   (* = already past the level before onset, so the delay is not a detection)")
    log(f"same criteria with the 'shape' alignment (t_arm = t_video {offset_s - shift_best_s:+.4f} s), i.e. if the "
        f"{shift_best_s * 1e3:+.0f} ms is an error of the first-motion alignment and not a property of the tracker:")
    for name, lv_mm, inc in crit:
        d = onset_delays(t_arm_s - shift_best_s, dz_mm, arm, lv_mm, inc)
        log(f"   {name}: delay {_stats(d['delay_s'], 'ms', 1e3)}")
        log(f"   {name}: logged 3-D displacement at detection {_stats(d['disp3d_mm'], 'mm')}; median x, y, z "
            + ", ".join(f"{v:+.3f}" for v in np.nanmedian(d["xyz_mm"], axis=0)) + " mm")

    # outputs
    seg = np.full(n, "", dtype=object)
    for s in arm["meta"]["segments"]:
        seg[(t_arm_s >= s["t0_s"]) & (t_arm_s < s["t1_s"])] = s["label"]
    with open(OUT_DIR / "edge_track_image18.csv", "w") as fh:
        fh.write("frame,t_video_s,z_i_mm,dz_i_mm,roi_y0_px,fail,jump_xi,dz_i_sent_mm,frame_diff,new_image_est\n")
        for i in range(n):
            fh.write(f"{i},{t_vid_s[i]:.4f},{trk['z_i_mm'][i]:.4f},{dz_mm[i]:.4f},{trk['roi_y0_px'][i]},"
                     f"{int(trk['fail'][i])},{int(trk['jump_xi'][i])},{trk['dz_i_sent_mm'][i]:.4f},"
                     f"{trk['frame_diff'][i]:.4f},{int(new_est[i])}\n")
    with open(OUT_DIR / "edge_track_image18_aligned.csv", "w") as fh:
        fh.write("frame,t_video_s,t_arm_s,host_t_s,dz_i_mm,x_mm,y_mm,z_mm,segment,in_rest,t_arm_shape_s\n")
        for i in range(n):
            fh.write(f"{i},{t_vid_s[i]:.4f},{t_arm_s[i]:.4f},{arm['t_first_s'] + t_arm_s[i]:.4f},{dz_mm[i]:.4f},"
                     f"{disp_mm[i, 0]:.4f},{disp_mm[i, 1]:.4f},{disp_mm[i, 2]:.4f},{seg[i]},{int(m_rest[i])},"
                     f"{t_arm_s[i] - shift_best_s:.4f}\n")

    i_pk = int(np.nanargmax(np.abs(dz_mm[: int(10 * FPS_CONTAINER)])))
    figs = {
        "edge_roi_signal_image18.png": fig_roi_signal(VIDEO_PATH, trk, mm_per_px, row0_px, 0, i_pk),
        "edge_track_vs_arm_image18.png": fig_overlay(t_arm_s, dz_mm, disp_mm, fit, arm,
                                                     (breaths[k0 + 9]["start_s"] - 0.5, breaths[k0 + 11]["end_s"] + 0.5)),
        "edge_track_scatter_image18.png": fig_scatter(dz_mm, disp_mm, fit),
        "edge_rest_noise_image18.png": fig_rest_noise(t_arm_s, dz_mm, rest, sigma_mm),
    }
    for name, fig in figs.items():
        fig.savefig(FIG_DIR / name, dpi=140)
        plt.close(fig)
        log(f"wrote {FIG_DIR / name}")
    log(f"wrote {OUT_DIR / 'edge_track_image18.csv'}")
    log(f"wrote {OUT_DIR / 'edge_track_image18_aligned.csv'}")
    (OUT_DIR / "edge_tracker_output.txt").write_text("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
