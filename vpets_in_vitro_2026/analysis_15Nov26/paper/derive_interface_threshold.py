"""Derived table for the supplementary figure `interface_threshold`: where T = 0.25 and T = 0.5 fall on the B-mode data.

Experiment 2 (simulated breathing, 15 Nov 2026), scanner recording `Image18.wmv` of the filmed
arm-only run. The interface tracker (`edge_tracker`, after Thomas et al. 2021) collapses a region of
interest (ROI) over the water/phantom interface across its width into a 1-D signal against depth,
normalises it to its maximum, interpolates it 16-fold and takes the first upward crossing of a
threshold T from the water side. This script re-runs the tracker at T = 0.5 (the analysis) and at
T = 0.25 (the published value) in one pass over the video, keeps the ROI signal of every frame, and
measures what lies between open water and the interface peak.

Tracking. The loop of `edge_tracker.track` is repeated here once per threshold on the same decoded
frames (each threshold moves its own ROI, in whole pixels, as `track` does), because `track` returns
neither the signals nor a threshold argument. The result is asserted equal to the stored tracks:
`edge_track_image18.csv` / `edge_track_image18_aligned.csv` (T = 0.5: displacement and ROI offset)
and, if present, `derived/method_comparison_edge_track.csv` (T = 0.25).

Depth. Image rows are converted with the ruler calibration of the first frame
(`edge_tracker.ruler_scale`). Signals are placed on absolute image rows using each frame's ROI
offset before any percentile over frames is taken; at T = 0.5 the ROI offset is the same on every
rest frame (asserted), so the rest percentiles need no shifting. The figure's depth axis is
relative to the median T = 0.5 crossing over the rest frames (`z_ref_px`, `z_ref_mm`).

Definitions, on the signal of the T = 0.5 ROI (one sample per image row, 0.233 mm):

  * peak: the maximum of the signal (1 by construction; the surface line).
  * foot of the interface rise: the steepest row-to-row increase in front of the peak is found; the
    rise is the contiguous run of increases around it that are at least `FOOT_FRAC` of the steepest;
    the foot is the row at its shallow end. It is taken on the measured rows, not on the
    interpolated signal: the interpolant decides where inside one row interval the slope picks up,
    and the signal climbs by about 0.15 across that interval.
  * level in front of the surface ("clutter level"): the maximum of the signal at or in front of the
    foot. The signal climbs without a dip from open water to the peak in nearly every frame, so
    this is the signal AT the foot and depends on where the foot is put. Three alternatives are
    stored beside it to show that dependence: `FOOT_FRAC_ALT` (a more inclusive rise), the largest
    value on rows `PEAK_GAP_PX` or more shallower than the peak row (the rule in the comment on
    `edge_tracker.THRESHOLD_T`), and the foot found the same way on the 16-fold interpolated
    signal's slope (`clutter_interp`, which lands inside the first steep row interval).
  * band: from the first rise of the interpolated signal through `BAND_LEVEL` to the foot.
  * open water: the maximum of the signal more than `WATER_GAP_MM` in front of the foot.
  * monotonic: no decrease of the interpolated signal between the T = 0.25 and T = 0.5 crossings;
    and between its first rise through `MONO_FLOOR` and the peak.

Rest frames are those flagged `in_rest` in `edge_track_image18_aligned.csv`. The representative
frame is the rest frame whose two crossings are closest to the rest medians (summed absolute
difference; ties broken by the level at the foot closest to its rest median).

Lateral structure of the band in front of the surface line (rest frames; band = image rows between
the T = 0.25 crossing and the foot): per ROI column, the band's mean grey level over that column's
largest grey level; the across-column coefficient of variation of the band, of the peak row and of
a strip inside the phantom; the correlation of each rest frame's band with the mean band; and the
level at the foot on frames where the interface sits more than `MOVED_MM` shallower than at rest
(where the band lies on rows that are open water at rest). Outside the ROI: the same foot level on
`ROI_W_PX`-wide blocks across the representative frame.

Written to `derived/interface_threshold.npz`:

    image (n_row, n_col) uint8, image_x0_px, image_y0_px     crop of the representative frame and its top-left pixel
    mm_per_px, row0_px, axis_col_px                          ruler scale, row of zero depth, column of the image centre
    roi_x0_px, roi_w_px, roi_h_px, rep_roi_y0_px             ROI of the representative frame (T = 0.5 track)
    rep_frame, rep_t_video_s, rep_row (n_fine,), rep_signal (n_fine,)   its index, time, absolute rows and signal
    rep_z25_px, rep_z5_px, rep_foot_px, rep_clutter          its crossings, foot (absolute rows) and level at the foot
    z_ref_px, z_ref_mm                                       depth zero of the figure (rest median T = 0.5 crossing)
    rest_row (n_abs,), rest_q (5, n_abs), rest_q_levels      rest-frame percentiles of the signal on absolute rows
    in_rest, z25_px, z5_px, roi_y0_t5_px, roi_y0_t25_px, peak_px, foot_px, band_start_px, clutter,
    clutter_alt, clutter_peakgap, clutter_interp, water, mono_between, mono_rise, n_up25,
    slope25_per_mm, slope5_per_mm, saturated_frac (n_frame,) per-frame results (rows absolute)
    stat_names, stat_cols, stats_rest, stats_all, stats_motion   table of the printed numbers
    share_levels, share_<set>, share_alt_<set>, share_peakgap_<set>, share_interp_<set>
                                                             share of frames with the level at or over each value; <set> = rest, all, motion
    count_<set>_*                                            frame counts of the printout
    lat_* , block_x0_px, block_clutter                       lateral-structure numbers (see the printout)
    thresholds, foot_frac, foot_frac_alt, peak_gap_px, band_level, water_gap_mm, moved_mm, on_clutter_mm

    VPETS_PAPER_RAW=<raw root> ~/.venvs/vpets_in_vitro/bin/python derive_interface_threshold.py
"""
import csv
import os
import pathlib
import sys

import numpy as np

import paper_style as ps

sys.path.insert(0, ps.ANALYSIS_DIR)
import edge_tracker as et   # noqa: E402  (tracker functions and ROI constants; its /Volumes paths are not used)

VIDEO_REL      = "exp2/vpets/2026_NOV/15/Image18.wmv"        # scanner recording, relative to ps.RAW_DIR
TRACK_CSV      = "edge_track_image18.csv"                    # T = 0.5 track with ROI offsets (analysis folder)
ALIGNED_CSV    = "edge_track_image18_aligned.csv"            # T = 0.5 track with the rest-frame flag
T25_TRACK_CSV  = "method_comparison_edge_track.csv"          # T = 0.25 track (derived folder), checked if present
OUT_NAME       = "interface_threshold.npz"

T_ANALYSIS     = et.THRESHOLD_T                 # -, threshold of the analysis (0.5)
T_PUBLISHED    = 0.25                           # -, threshold of the published figure
TRACK_TOL_MM   = 1e-4                           # mm, agreement with the stored tracks (4 printed decimals)

FOOT_FRAC      = 0.5                            # -, increase / steepest increase that still counts as the interface rise
FOOT_FRAC_ALT  = 1.0 / 3.0                      # -, more inclusive alternative
PEAK_GAP_PX    = 4                              # px, rows at least this far in front of the peak row (edge_tracker comment)
BAND_LEVEL     = 0.02                           # -, the band in front of the surface starts where the signal passes this
WATER_GAP_MM   = 3.5                            # mm, open water starts this far in front of the foot (15 px)
MONO_FLOOR     = 0.05                           # -, monotonicity of the rise is checked from this level to the peak
SHARE_LEVELS   = (0.25, 0.3, 0.4, 0.45, 0.5)    # -, levels whose exceedance by the foot level is counted
ON_CLUTTER_MM  = 0.5                            # mm, T = 0.25 crossing this far in front of the foot = "on the band"
MOVED_MM       = 3.0                            # mm, interface this much shallower than at rest = "moved"
PHANTOM_ROWS_PX = (8, 13)                       # px below the peak row: strip inside the phantom for the lateral CV
COLUMN_LEVEL   = 0.25                           # -, band / column maximum counted as "band present in this column"
SATURATED      = 255                            # grey level of a clipped pixel

ROW_LO_PX      = 300                            # px, first image row kept per frame
ROW_HI_PX      = 460                            # px, one past the last image row kept
IMG_PAD_PX     = (10, 28, 27, 27)                 # px, crop margin around the rest ROI: left, right, top, bottom
BLOCK_X0_PX    = (240, 340, 540, 640, 740)      # px, left columns of the blocks outside the ROI (representative frame)
Q_LEVELS       = (0, 5, 25, 50, 75, 95, 100)    # %, percentiles of the printed table
REST_Q_LEVELS  = (0, 25, 50, 75, 100)           # %, percentiles of the rest profile


def track_two(video: pathlib.Path) -> dict:
    """Run the tracker at both thresholds in one pass and keep the ROI columns of every frame.

    Repeats the loop of `edge_tracker.track` (ROI moved in whole pixels by the rounded displacement
    of the previous frame) independently for each threshold.

    :param video: scanner recording.
    :returns: dict with strips (n_frame, ROW_HI_PX - ROW_LO_PX, ROI_W_PX) uint8, and per threshold T
        the absolute crossing row z[T] (n_frame,) px and the ROI top row y0[T] (n_frame,) px.
    """
    thresholds = (T_ANALYSIS, T_PUBLISHED)
    y0 = {T: et.ROI_Y0_PX for T in thresholds}
    z0 = {T: None for T in thresholds}
    zs, ys, strips = {T: [] for T in thresholds}, {T: [] for T in thresholds}, []
    for strip in et.iter_frames(video, x0_px=et.ROI_X0_PX, w_px=et.ROI_W_PX):
        strips.append(strip[ROW_LO_PX:ROW_HI_PX].copy())
        for T in thresholds:
            ys[T].append(y0[T])
            z = y0[T] + et.interface_position(et.signal_1d(strip, y0[T]), T)
            zs[T].append(z)
            if z0[T] is None:
                z0[T] = z
            if not np.isnan(z):
                y0[T] = et.ROI_Y0_PX + int(round(z - z0[T]))
    out = dict(strips=np.stack(strips))                           # (n_frame, n_row, ROI_W_PX)
    out["z"] = {T: np.array(zs[T]) for T in thresholds}           # (n_frame,) each
    out["y0"] = {T: np.array(ys[T]) for T in thresholds}          # (n_frame,) each
    assert out["y0"][T_ANALYSIS].min() >= ROW_LO_PX and out["y0"][T_ANALYSIS].max() + et.ROI_H_PX <= ROW_HI_PX
    return out


def check_stored_tracks(trk: dict, mm_per_px: float) -> np.ndarray:
    """Assert the tracks equal the stored ones and return the rest-frame flag.

    :param trk: output of `track_two`.
    :param mm_per_px: image scale.
    :returns: in_rest (n_frame,) bool from the aligned track table.
    """
    raw = list(csv.DictReader(open(os.path.join(ps.ANALYSIS_DIR, TRACK_CSV))))
    ali = list(csv.DictReader(open(os.path.join(ps.ANALYSIS_DIR, ALIGNED_CSV))))
    z5, z25 = trk["z"][T_ANALYSIS], trk["z"][T_PUBLISHED]
    assert len(raw) == len(ali) == len(z5)
    assert not np.isnan(z5).any() and not np.isnan(z25).any()
    dz5 = (z5 - z5[0]) * mm_per_px                                # (n_frame,) mm
    err_raw = np.abs(dz5 - np.array([float(r["dz_i_mm"]) for r in raw])).max()
    err_ali = np.abs(dz5 - np.array([float(r["dz_i_mm"]) for r in ali])).max()
    assert err_raw < TRACK_TOL_MM and err_ali < TRACK_TOL_MM
    assert np.array_equal(trk["y0"][T_ANALYSIS], np.array([int(r["roi_y0_px"]) for r in raw]))
    print("checked: T = %g track equals %s and %s (largest difference %.1e mm, ROI offsets identical)" % (
        T_ANALYSIS, TRACK_CSV, ALIGNED_CSV, max(err_raw, err_ali)))
    path = ps.derived(T25_TRACK_CSV)
    if os.path.exists(path):
        tab = np.genfromtxt(path, delimiter=",", names=True)
        err = np.abs((z25 - z25[0]) * mm_per_px - tab[tab.dtype.names[1]]).max()
        assert err < TRACK_TOL_MM
        print("checked: T = %g track equals derived/%s (largest difference %.1e mm)" % (T_PUBLISHED, T25_TRACK_CSV, err))
    else:
        print("NOT checked: derived/%s is missing, T = %g track has no stored copy to compare with" % (T25_TRACK_CSV, T_PUBLISHED))
    return np.array([r["in_rest"] == "1" for r in ali])


def foot_index(slope: np.ndarray, i_peak: int, frac: float) -> int:
    """Index of the foot of the interface rise.

    :param slope: increase of the signal from sample i to i + 1 (or its derivative at i), (n,).
    :param i_peak: index of the signal's maximum; only slopes in front of it are searched.
    :param frac: slope / steepest slope that still counts as the rise.
    :returns: index of the shallow end of the contiguous run around the steepest point in front of
        the peak where the slope is at least `frac` of the steepest slope.
    """
    i_steep = int(slope[:max(i_peak, 1)].argmax())
    k = i_steep
    while k > 0 and slope[k - 1] >= frac * slope[i_steep]:
        k -= 1
    return k


def frame_metrics(strip: np.ndarray, y0_px: int, z25_px: float, z5_px: float, mm_per_px: float) -> dict:
    """Measurements on one frame's ROI signal (T = 0.5 ROI); rows are absolute image rows.

    :param strip: ROI columns of the frame from image row `ROW_LO_PX`, (n_row, ROI_W_PX) uint8.
    :param y0_px: top row of the T = 0.5 ROI in this frame.
    :param z25_px: absolute row of the T = 0.25 crossing (from its own track).
    :param z5_px: absolute row of the T = 0.5 crossing.
    :param mm_per_px: image scale.
    :returns: dict of scalars named as the per-frame keys of the module docstring, plus `row`
        (n_fine,) absolute rows and `signal` (n_fine,).
    """
    f = et.INTERP_FACTOR
    s = et.signal_1d(strip, y0_px - ROW_LO_PX)                    # (ROI_H_PX,)
    fine_px, s_fine = et.interpolate_signal(s)                    # (n_fine,) each
    slope = np.gradient(s_fine, fine_px)                          # (n_fine,) per px
    i_peak, i_peak_row = int(s_fine.argmax()), int(s.argmax())
    step = np.diff(s)                                             # (ROI_H_PX - 1,), increase from row i to i + 1
    k = foot_index(step, i_peak_row, FOOT_FRAC)
    k_alt = foot_index(step, i_peak_row, FOOT_FRAC_ALT)
    k_int = foot_index(slope, i_peak, FOOT_FRAC)
    far = fine_px <= k - WATER_GAP_MM / mm_per_px
    a, b = int(round((z25_px - y0_px) * f)), int(round((z5_px - y0_px) * f))
    a_ok = 0 <= a < len(s_fine)
    up25 = (s_fine[:i_peak] < T_PUBLISHED) & (s_fine[1:i_peak + 1] >= T_PUBLISHED)
    i_floor = int(np.argmax(s_fine >= MONO_FLOOR))
    return dict(
        row=y0_px + fine_px, signal=s_fine, peak_px=y0_px + fine_px[i_peak], foot_px=float(y0_px + k),
        band_start_px=y0_px + fine_px[int(np.argmax(s_fine >= BAND_LEVEL))],
        clutter=s[:k + 1].max(), clutter_alt=s[:k_alt + 1].max(),
        clutter_peakgap=s[:max(i_peak_row - PEAK_GAP_PX, 0) + 1].max(), clutter_interp=s_fine[:k_int + 1].max(),
        water=s_fine[far].max() if far.any() else np.nan,
        mono_between=bool(a_ok and a < b and (np.diff(s_fine[a:b + 1]) >= 0).all()),
        mono_rise=bool((np.diff(s_fine[i_floor:i_peak + 1]) >= 0).all()),
        n_up25=int(up25.sum()),
        slope25_per_mm=slope[a] / mm_per_px if a_ok else np.nan, slope5_per_mm=slope[b] / mm_per_px,
        saturated_frac=float((strip[y0_px - ROW_LO_PX + i_peak_row] == SATURATED).mean()))


def lateral_structure(trk: dict, m: dict, in_rest: np.ndarray, z_ref_px: float, mm_per_px: float) -> dict:
    """Lateral and temporal structure of the band in front of the surface line.

    :param trk: output of `track_two`.
    :param m: per-frame arrays of `frame_metrics`, each (n_frame,).
    :param in_rest: (n_frame,) bool.
    :param z_ref_px: rest median of the T = 0.5 crossing, absolute row.
    :param mm_per_px: image scale.
    :returns: dict of the lat_ entries of the table (medians over rest frames unless stated).
    """
    strips, z25 = trk["strips"], trk["z"][T_PUBLISHED]
    i_rest = np.flatnonzero(in_rest)
    r0 = int(np.ceil(np.median(z25[in_rest]))) - ROW_LO_PX        # band rows shared by all rest frames
    r1 = int(np.floor(np.median(m["foot_px"][in_rest]))) - ROW_LO_PX
    band = strips[i_rest, r0:r1 + 1].astype(np.float64)           # (n_rest, n_band_row, ROI_W_PX)
    col_band = band.mean(axis=1)                                  # (n_rest, ROI_W_PX)
    col_max = strips[i_rest].max(axis=1).astype(np.float64)       # (n_rest, ROI_W_PX)
    ratio = col_band / col_max                                    # (n_rest, ROI_W_PX)
    cv = lambda x: x.std(axis=1) / x.mean(axis=1)                 # across columns, per frame
    pk = np.round(m["peak_px"][i_rest]).astype(int) - ROW_LO_PX   # (n_rest,)
    peak_row = np.stack([strips[i, p].astype(np.float64) for i, p in zip(i_rest, pk)])                      # (n_rest, ROI_W_PX)
    phantom = np.stack([strips[i, p + PHANTOM_ROWS_PX[0]:p + PHANTOM_ROWS_PX[1]].mean(axis=0)
                        for i, p in zip(i_rest, pk)])                                                       # (n_rest, ROI_W_PX)
    single = band[:, band.shape[1] // 2]                          # (n_rest, ROI_W_PX), one row in the middle of the band
    mean_band = band.mean(axis=0).ravel()
    corr = np.array([np.corrcoef(x.ravel(), mean_band)[0, 1] for x in band])                                # (n_rest,)
    moved = (z_ref_px - trk["z"][T_ANALYSIS]) * mm_per_px > MOVED_MM
    return dict(
        lat_band_rows_px=np.array([r0 + ROW_LO_PX, r1 + ROW_LO_PX]),
        lat_col_ratio_q=np.percentile(np.median(ratio, axis=0), (0, 25, 50, 75, 100)),   # over columns, of the per-column rest median
        lat_col_share=float(np.median((ratio >= COLUMN_LEVEL).mean(axis=1))),
        lat_cv_band=float(np.median(cv(col_band))), lat_cv_band_row=float(np.median(cv(single))),
        lat_cv_peak=float(np.median(cv(peak_row))), lat_cv_phantom=float(np.median(cv(phantom))),
        lat_time_corr_q=np.percentile(corr, (0, 25, 50, 75, 100)),
        lat_n_moved=int(moved.sum()), lat_moved_clutter_q=np.percentile(m["clutter"][moved], Q_LEVELS))


def block_levels(frame: np.ndarray, y0_px: int, mm_per_px: float) -> np.ndarray:
    """Level at the foot for ROI-sized blocks of columns outside the ROI, same rows as the ROI.

    :param frame: full grey frame.
    :param y0_px: top row of the ROI in this frame.
    :param mm_per_px: image scale.
    :returns: (n_block,) level at the foot, NaN where the block's peak is on the ROI's first or last row.
    """
    out = []
    for x0 in BLOCK_X0_PX:
        strip = frame[ROW_LO_PX:ROW_HI_PX, x0:x0 + et.ROI_W_PX]
        s = et.signal_1d(strip, y0_px - ROW_LO_PX)
        if s.argmax() in (0, len(s) - 1):
            out.append(np.nan)
            continue
        # the crossing arguments only feed quantities not used here
        out.append(frame_metrics(strip, y0_px, y0_px + 1.0, y0_px + 2.0, mm_per_px)["clutter"])
    return np.array(out)


def stats_table(m: dict, z25: np.ndarray, z5: np.ndarray, row0_px: float, mm_per_px: float, sel: np.ndarray) -> tuple:
    """Percentiles of the per-frame quantities over a set of frames.

    :param m: per-frame arrays of `frame_metrics`.
    :param z25: (n_frame,) px, T = 0.25 crossing.
    :param z5: (n_frame,) px, T = 0.5 crossing.
    :param row0_px: image row of zero depth.
    :param mm_per_px: image scale.
    :param sel: (n_frame,) bool, frames included.
    :returns: (names, table (n_name, len(Q_LEVELS))).
    """
    rows = [("depth of T = 0.25 crossing, mm", (z25 - row0_px) * mm_per_px),
            ("depth of T = 0.5 crossing, mm", (z5 - row0_px) * mm_per_px),
            ("separation T 0.5 - T 0.25, mm", (z5 - z25) * mm_per_px),
            ("level at the foot (clutter level)", m["clutter"]),
            ("level at the foot, FOOT_FRAC_ALT", m["clutter_alt"]),
            ("level >= PEAK_GAP_PX in front of peak row", m["clutter_peakgap"]),
            ("level at the foot of the interpolated signal", m["clutter_interp"]),
            ("open water level", m["water"]),
            ("band width (BAND_LEVEL to foot), mm", (m["foot_px"] - m["band_start_px"]) * mm_per_px),
            ("foot - T 0.25 crossing, mm", (m["foot_px"] - z25) * mm_per_px),
            ("T 0.5 crossing - foot, mm", (z5 - m["foot_px"]) * mm_per_px),
            ("peak - T 0.5 crossing, mm", (m["peak_px"] - z5) * mm_per_px),
            ("slope at T = 0.25 crossing, per mm", m["slope25_per_mm"]),
            ("slope at T = 0.5 crossing, per mm", m["slope5_per_mm"]),
            ("share of ROI columns saturated on the peak row", m["saturated_frac"])]
    return [n for n, _ in rows], np.array([np.nanpercentile(v[sel], Q_LEVELS) for _, v in rows])


def main() -> None:
    """Track, measure, write the table and print the caption numbers."""
    video = pathlib.Path(ps.RAW_DIR) / VIDEO_REL
    mm_per_px, row0_px = et.ruler_scale(et.read_frame(video, 0))
    trk = track_two(video)
    in_rest = check_stored_tracks(trk, mm_per_px)
    z5, z25, y5 = trk["z"][T_ANALYSIS], trk["z"][T_PUBLISHED], trk["y0"][T_ANALYSIS]
    n = len(z5)

    per = [frame_metrics(trk["strips"][i], int(y5[i]), z25[i], z5[i], mm_per_px) for i in range(n)]
    m = {k: np.array([p[k] for p in per]) for k in per[0] if k not in ("row", "signal")}   # (n_frame,) each
    z_ref_px = float(np.median(z5[in_rest]))

    # rest profile on absolute rows (the T = 0.5 ROI does not move between rest frames)
    assert len(np.unique(y5[in_rest])) == 1
    i_rest = np.flatnonzero(in_rest)
    rest_row = per[i_rest[0]]["row"]                              # (n_fine,)
    rest_sig = np.stack([per[i]["signal"] for i in i_rest])       # (n_rest, n_fine)
    rest_q = np.percentile(rest_sig, REST_Q_LEVELS, axis=0)       # (5, n_fine)

    # representative rest frame: both crossings closest to the rest medians
    cost = np.abs(z25 - np.median(z25[in_rest])) + np.abs(z5 - z_ref_px)                   # (n_frame,) px
    tie = np.abs(m["clutter"] - np.median(m["clutter"][in_rest]))
    cand = i_rest[np.isclose(cost[i_rest], cost[i_rest].min())]
    i_rep = int(cand[np.argmin(tie[cand])])
    frame = et.read_frame(video, i_rep)
    x0c, x1c = et.ROI_X0_PX - IMG_PAD_PX[0], et.ROI_X0_PX + et.ROI_W_PX + IMG_PAD_PX[1]
    y0c, y1c = int(y5[i_rep]) - IMG_PAD_PX[2], int(y5[i_rep]) + et.ROI_H_PX + IMG_PAD_PX[3]
    assert np.array_equal(frame[ROW_LO_PX:ROW_HI_PX, et.ROI_X0_PX:et.ROI_X0_PX + et.ROI_W_PX], trk["strips"][i_rep])

    lat = lateral_structure(trk, m, in_rest, z_ref_px, mm_per_px)
    moved = (z_ref_px - z5) * mm_per_px > MOVED_MM
    # rows where the band sits on the moved frames: what the rest frames show there
    rows_moved = np.concatenate([np.arange(np.ceil(z25[i]), np.floor(m["foot_px"][i]) + 1) for i in np.flatnonzero(moved)])
    lat["lat_moved_rest_level_max"] = float(np.interp(rows_moved, rest_row, rest_q[-1]).max())
    blocks = block_levels(frame, int(y5[i_rep]), mm_per_px)

    sets = {"rest": in_rest, "all": np.ones(n, bool), "motion": ~in_rest}
    tabs = {k: stats_table(m, z25, z5, row0_px, mm_per_px, s) for k, s in sets.items()}
    share = lambda v, s: np.array([(v[s] >= lv).mean() for lv in SHARE_LEVELS])
    counts = {}
    for k, s in sets.items():
        counts[k] = dict(
            n=int(s.sum()), on_band=int(((m["foot_px"] - z25)[s] > 0).sum()),
            on_band_far=int((((m["foot_px"] - z25) * mm_per_px)[s] > ON_CLUTTER_MM).sum()),
            t5_in_front_of_foot=int((z5[s] < m["foot_px"][s]).sum()),
            dips25=int((m["n_up25"][s] > 1).sum()), mono_between=int(m["mono_between"][s].sum()),
            mono_rise=int(m["mono_rise"][s].sum()))

    np.savez(
        ps.derived(OUT_NAME),
        image=frame[y0c:y1c, x0c:x1c], image_x0_px=x0c, image_y0_px=y0c,
        mm_per_px=mm_per_px, row0_px=row0_px, axis_col_px=et.FRAME_W_PX / 2,
        roi_x0_px=et.ROI_X0_PX, roi_w_px=et.ROI_W_PX, roi_h_px=et.ROI_H_PX, rep_roi_y0_px=int(y5[i_rep]),
        rep_frame=i_rep, rep_t_video_s=i_rep / et.FPS_CONTAINER,
        rep_row=per[i_rep]["row"].astype(np.float32), rep_signal=per[i_rep]["signal"].astype(np.float32),
        rep_z25_px=z25[i_rep], rep_z5_px=z5[i_rep], rep_foot_px=m["foot_px"][i_rep], rep_clutter=m["clutter"][i_rep],
        z_ref_px=z_ref_px, z_ref_mm=(z_ref_px - row0_px) * mm_per_px,
        rest_row=rest_row.astype(np.float32), rest_q=rest_q.astype(np.float32), rest_q_levels=np.array(REST_Q_LEVELS),
        in_rest=in_rest, z25_px=z25, z5_px=z5, roi_y0_t5_px=y5, roi_y0_t25_px=trk["y0"][T_PUBLISHED],
        **{k: v for k, v in m.items()},
        stat_names=np.array(tabs["rest"][0]), stat_cols=np.array(Q_LEVELS),
        stats_rest=tabs["rest"][1], stats_all=tabs["all"][1], stats_motion=tabs["motion"][1],
        share_levels=np.array(SHARE_LEVELS),
        **{"share_%s" % k: share(m["clutter"], s) for k, s in sets.items()},
        **{"share_alt_%s" % k: share(m["clutter_alt"], s) for k, s in sets.items()},
        **{"share_peakgap_%s" % k: share(m["clutter_peakgap"], s) for k, s in sets.items()},
        **{"share_interp_%s" % k: share(m["clutter_interp"], s) for k, s in sets.items()},
        **{"count_%s_%s" % (k, c): v for k, d in counts.items() for c, v in d.items()},
        **lat, block_x0_px=np.array(BLOCK_X0_PX), block_clutter=blocks,
        thresholds=np.array([T_PUBLISHED, T_ANALYSIS]), foot_frac=FOOT_FRAC, foot_frac_alt=FOOT_FRAC_ALT,
        peak_gap_px=PEAK_GAP_PX, band_level=BAND_LEVEL, water_gap_mm=WATER_GAP_MM, moved_mm=MOVED_MM, on_clutter_mm=ON_CLUTTER_MM)

    # ---- printout: the numbers of the caption notes
    print("video %s; ruler %.5f mm/px, 0 cm tick at row %.2f; %d frames, %d rest frames" % (video, mm_per_px, row0_px, n, in_rest.sum()))
    print("ROI %d x %d px = %.1f x %.1f mm; T = 0.25 ROI top row at rest: %s" % (
        et.ROI_W_PX, et.ROI_H_PX, et.ROI_W_PX * mm_per_px, et.ROI_H_PX * mm_per_px,
        dict(zip(*[x.tolist() for x in np.unique(trk["y0"][T_PUBLISHED][in_rest], return_counts=True)]))))
    print("depth zero of the figure: rest median T = 0.5 crossing, row %.3f = %.3f mm image depth" % (z_ref_px, (z_ref_px - row0_px) * mm_per_px))
    print("representative frame %d (t_video %.2f s): T 0.25 at row %.3f, T 0.5 at row %.3f, foot %.3f, level at foot %.3f; "
          "%d rest frames tie on the crossings" % (i_rep, i_rep / et.FPS_CONTAINER, z25[i_rep], z5[i_rep], m["foot_px"][i_rep],
                                                   m["clutter"][i_rep], len(cand)))
    for k in sets:
        names, tab = tabs[k]
        c = counts[k]
        print("\n%s frames (n = %d): percentiles %s" % (k, c["n"], Q_LEVELS))
        for name, row in zip(names, tab):
            print("  %-48s %s" % (name, "  ".join("%8.3f" % v for v in row)))
        for label, key in (("level at the foot", "clutter"), ("level at the foot, FOOT_FRAC_ALT", "clutter_alt"),
                           ("level >= %d px in front of the peak row" % PEAK_GAP_PX, "clutter_peakgap"),
                           ("level at the foot of the interpolated signal", "clutter_interp")):
            print("  share of frames with %s >= %s: %s" % (label, SHARE_LEVELS, "  ".join(
                "%.1f %% (%d)" % (100 * (m[key][sets[k]] >= lv).mean(), (m[key][sets[k]] >= lv).sum()) for lv in SHARE_LEVELS)))
        print("  T = 0.25 crossing in front of the foot: %d; more than %.1f mm in front: %d; T = 0.5 crossing in front of the foot: %d" % (
            c["on_band"], ON_CLUTTER_MM, c["on_band_far"], c["t5_in_front_of_foot"]))
        print("  signal re-crosses 0.25 upward before the peak: %d; monotonic between the crossings: %d; monotonic from %.2f to the peak: %d" % (
            c["dips25"], c["mono_between"], MONO_FLOOR, c["mono_rise"]))
    print("\nlateral structure (rest frames; band = rows %d to %d):" % tuple(lat["lat_band_rows_px"]))
    print("  band grey / column maximum, over the %d columns (min, 25, 50, 75, max): %s; share of columns >= %.2f: %.2f" % (
        et.ROI_W_PX, np.round(lat["lat_col_ratio_q"], 3), COLUMN_LEVEL, lat["lat_col_share"]))
    print("  across-column CV: band (row mean) %.3f, one band row %.3f, peak row %.3f, phantom strip %.3f" % (
        lat["lat_cv_band"], lat["lat_cv_band_row"], lat["lat_cv_peak"], lat["lat_cv_phantom"]))
    print("  correlation of a rest frame's band with the mean band (min, 25, 50, 75, max): %s" % np.round(lat["lat_time_corr_q"], 3))
    print("  interface more than %.1f mm shallower than at rest: %d frames, level at the foot %s %s; "
          "largest rest-frame signal on those rows %.4f" % (MOVED_MM, lat["lat_n_moved"], Q_LEVELS, np.round(lat["lat_moved_clutter_q"], 3),
                                                             lat["lat_moved_rest_level_max"]))
    print("  level at the foot on blocks of columns starting at %s (frame %d): %s" % (BLOCK_X0_PX, i_rep, np.round(blocks, 3)))
    print("wrote %s" % ps.derived(OUT_NAME))


if __name__ == "__main__":
    main()
