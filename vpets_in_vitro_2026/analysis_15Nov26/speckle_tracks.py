"""Per-pulse tracks of the paper-faithful speckle tracker (common/speckle.py, paper_* functions) for
the four full-waveform runs of 15 Nov 2026, for every configuration of the latency grid.

Track point: 10 mm in front of the geometric focus on the array axis (Pernot 2004's choice), every
sub-aperture beamformed to that point; 10.67 us gate centred on the time the point's echo starts on
that sub-aperture (fiducial onset time + (a_tx . q + |q - x_c| - R) / c, x_c the sub-aperture
centre); lag range +-2 us; parabolic peak; previous pulse as reference; steps summed. This is the
row "(b) 10 mm in front, common point" of speckle_diagnose.py. The estimator is used as it is: no
sign flips, no lag, no rejection. Positions are in the element-coordinate frame (`channels/xyz_m`).

One file per run: cache/speckle_tracks_<HHMMSS>.npz. Arrays (n_cfg = 25, cfg order = `cfg` rows;
n_still, n_motion = pulses of `phases/reference` and `phases/test`; MAX_SUB = 12):

    cfg               (n_cfg, 3) int      n_sub, n_el, shares_elements (1 = clusters overlap; only 12 x 13, 12 x 19)
    sub_rows          (n_cfg, 12, 19) int rows of `channels/xyz_m` of each sub-aperture, centre first, -1 = unused
    A_s_m             (n_cfg, 12, 3)      sensitivity rows (a_tx + a_i)/c, NaN beyond n_sub
    still_t, motion_t (n_still,), (n_motion,)  pulse time on the host clock, s:
                                          `segments/host_t_after`[0] + board_t[:, 0] - board_t[0, 0]
    still_d_m, motion_d_m       (n_cfg, n_pls, 3)   accumulated displacement, m; each phase starts at zero
    still_step_m, motion_step_m (n_cfg, n_pls, 3)   displacement since the previous pulse, m; row 0 is zero
    still_rho, motion_rho       (n_cfg, n_pls, 12)  correlation coefficient vs the previous pulse per
                                                    sub-aperture (float32); row 0 is one; NaN beyond n_sub
    motion_rho_home      (n_cfg, n_motion)  correlation of each motion pulse's gated lines against the
                                            HOME lines = mean of the still-phase beamformed lines, same
                                            gated cross-correlation as the tracker, maximum over the
                                            tracker's lag range (+-2 us), mean over sub-apertures
    motion_rho_home_lag0 (n_cfg, n_motion)  the same at zero lag only
    still_rho_home       (n_cfg, n_still)   as motion_rho_home for the still pulses (its own floor)
    working           (n_ch,) bool        channels counted as working (speckle_validate.working_channels)
    track_point_m, gate_len_s, max_lag_s, c_m_s, fs_hz, run_file

Data under /Volumes/T7 is opened read-only. Existing files in cache/ are never overwritten.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/speckle_tracks.py
"""
import os
import sys
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common import array_io, config as C, speckle as S   # noqa: E402
import speckle_validate as V                              # noqa: E402

OUT_DIR   = os.path.join(HERE, "cache")
N_SUBS    = (3, 4, 6, 8, 12)                        # as speckle_latency.py
N_ELS     = (1, 3, 7, 13, 19)
MAX_SUB   = 12
MAX_EL    = 19
TRACK_M   = np.array([0.0, 0.0, -0.010])            # m, track point: 10 mm in front of the focus on the array axis
KEEP      = (280, 390)                              # record samples kept of each beamformed line (176-198 us; all gates lie inside)


def build_configs(xyz: np.ndarray, working: np.ndarray) -> tuple:
    """Sub-apertures of the 25 configurations, with the latency table's overlap fallback.

    :param xyz: channel positions, (n_ch, 3) m
    :param working: (n_ch,) bool
    :returns: (cfg (25, 3) int, subs list of lists of index arrays, lines list of index arrays,
        line_of list of lists of line numbers)
    """
    cfg, subs, lines, key, line_of = [], [], [], {}, []
    for n_sub in N_SUBS:
        for n_el in N_ELS:
            try:
                s, ov = S.paper_subapertures(xyz, n_sub, n_el, working, V.FOCUS_M), 0
            except ValueError:
                s, ov = S.paper_subapertures(xyz, n_sub, n_el, working, V.FOCUS_M, allow_overlap=True), 1
            cfg.append((n_sub, n_el, ov))
            subs.append(s)
            lo = []
            for a in s:
                k = tuple(int(i) for i in a)
                if k not in key:
                    key[k] = len(lines)
                    lines.append(np.asarray(a))
                lo.append(key[k])
            line_of.append(lo)
    return np.array(cfg), subs, lines, line_of


def beamform_phase(g: h5py.Group, xyz: np.ndarray, lines: list, fs: float) -> np.ndarray:
    """Every line of one phase beamformed to the track point; samples KEEP only.

    :param g: phase group
    :param xyz: (n_ch, 3) m
    :param lines: channel index arrays
    :param fs: sampling rate, Hz
    :returns: (n_pls, n_line, KEEP[1] - KEEP[0]) float32
    """
    d = g["wfs/interrogation"]
    out = np.empty((d.shape[0], len(lines), KEEP[1] - KEEP[0]), np.float32)
    for i in range(0, d.shape[0], V.CHUNK):
        out[i:i + V.CHUNK] = S.paper_beamform(d[i:i + V.CHUNK], xyz, lines, fs, V.C_M_S, TRACK_M)[:, :, KEEP[0]:KEEP[1]]
    return out


def rho_home(rf: np.ndarray, home: np.ndarray, i0: int, n_win: int, max_lag: int) -> tuple:
    """Correlation coefficient of every pulse of one line against the home line: the tracker's
    gated cross-correlation, maximum over the lag range and at zero lag.

    :param rf: (n_pls, n_sample) line
    :param home: (n_sample,) home line
    :param i0: gate start, samples
    :param n_win: gate length, samples
    :param max_lag: lag half-range, samples
    :returns: (max over lags (n_pls,), zero lag (n_pls,))
    """
    a = home[i0:i0 + n_win].astype(np.float64)
    a = a - a.mean()
    a /= np.linalg.norm(a) + 1e-30
    g = rf[:, i0:i0 + n_win].astype(np.float64)
    g -= g.mean(axis=1, keepdims=True)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-30
    best = np.full(len(g), -1.0)
    for m in range(-max_lag, max_lag + 1):
        c = g[:, m:] @ a[:n_win - m] if m >= 0 else g[:, :n_win + m] @ a[-m:]
        best = np.maximum(best, c)
    return best, g @ a


def process(name: str) -> str:
    """Track both phases of one run for all configurations and write its file.

    :param name: key of speckle_validate.RUNS
    :returns: path written
    """
    out = os.path.join(OUT_DIR, "speckle_tracks_%s.npz" % name.split("_")[1])
    if os.path.exists(out):
        raise SystemExit("%s exists; move it aside to rerun" % out)
    el = array_io.load_element_table()
    with h5py.File(V.RUNS[name], "r") as f:
        xyz = f["channels/xyz_m"][:]
        gr, gt = f["phases/reference"], f["phases/test"]
        ev = V.json.loads(gt.attrs["events_json"])[0]
        fs, t_rx0 = float(ev["fs_hz"]), float(ev["rx_start_s"])
        working = V.working_channels(f)
        cfg, subs, lines, line_of = build_configs(xyz, working)
        rf = {"still": beamform_phase(gr, xyz, lines, fs), "motion": beamform_phase(gt, xyz, lines, fs)}
        t = {}
        for ph, g in (("still", gr), ("motion", gt)):
            bt = g["board_t"][:, 0]
            t[ph] = float(g["segments/host_t_after"][0]) + (bt - bt[0])
    tx_ok = ~el["bad_tx"]
    tx_ok[list(C.TX_DEAD_ELEMENTS)] = False
    fired = np.array(sorted(e for grp in ev["tx"] for e in grp["elements"] if tx_ok[e]))
    a_tx0 = S.paper_tx_vector(el["xyz_m"][fired], V.FOCUS_M)                             # gate timing, as speckle_diagnose.py
    a_txq = S.paper_tx_vector(el["xyz_m"][fired], TRACK_M)                               # sensitivity rows
    n_win, max_lag = int(round(V.GATE_LEN_S * fs)), int(round(V.MAX_LAG_S * fs))
    # per line: gate start, then shifts and correlations of both phases
    home = rf["still"].astype(np.float64).mean(axis=0)                                   # (n_line, n_keep)
    shift, rho, rh = {"still": [], "motion": []}, {"still": [], "motion": []}, {"still": [], "motion": []}
    rh0 = []
    for k, ch in enumerate(lines):
        cen = xyz[ch].mean(axis=0)
        onset = V.FID_ONSET_S + (a_tx0 @ TRACK_M + np.linalg.norm(TRACK_M - cen) - np.linalg.norm(cen)) / V.C_M_S
        i0 = int(round((onset - V.GATE_LEN_S / 2 - t_rx0) * fs)) - KEEP[0]
        for ph in ("still", "motion"):
            sh, r1 = S.paper_time_shifts(rf[ph][:, k:k + 1], i0, n_win, max_lag, "parabolic")
            shift[ph].append(sh[:, 0])
            rho[ph].append(r1[:, 0])
            b, z = rho_home(rf[ph][:, k], home[k], i0, n_win, max_lag)
            rh[ph].append(b)
            if ph == "motion":
                rh0.append(z)
    res = {"cfg": cfg, "working": working, "still_t": t["still"], "motion_t": t["motion"], "track_point_m": TRACK_M,
           "gate_len_s": V.GATE_LEN_S, "max_lag_s": V.MAX_LAG_S, "c_m_s": V.C_M_S, "fs_hz": fs, "run_file": V.RUNS[name]}
    n_cfg = len(cfg)
    res["sub_rows"] = np.full((n_cfg, MAX_SUB, MAX_EL), -1, int)
    res["A_s_m"] = np.full((n_cfg, MAX_SUB, 3), np.nan)
    for ph in ("still", "motion"):
        n = len(t[ph])
        res[ph + "_d_m"] = np.zeros((n_cfg, n, 3))
        res[ph + "_step_m"] = np.zeros((n_cfg, n, 3))
        res[ph + "_rho"] = np.full((n_cfg, n, MAX_SUB), np.nan, np.float32)
        res[ph + "_rho_home"] = np.zeros((n_cfg, n))
    res["motion_rho_home_lag0"] = np.zeros((n_cfg, len(t["motion"])))
    for c in range(n_cfg):
        n_sub, n_el = int(cfg[c, 0]), int(cfg[c, 1])
        A, pinv, _ = S.paper_sensitivity(xyz, subs[c], V.C_M_S, TRACK_M, a_txq)
        res["A_s_m"][c, :n_sub] = A
        for i, a in enumerate(subs[c]):
            res["sub_rows"][c, i, :n_el] = a
        lo = line_of[c]
        for ph in ("still", "motion"):
            tau = np.column_stack([shift[ph][k] for k in lo]) / fs                       # (n_pls, n_sub) s
            step = tau @ pinv.T                                                          # (n_pls, 3) m
            res[ph + "_step_m"][c] = step
            res[ph + "_d_m"][c] = np.cumsum(step, axis=0)
            res[ph + "_rho"][c, :, :n_sub] = np.column_stack([rho[ph][k] for k in lo])
            res[ph + "_rho_home"][c] = np.mean([rh[ph][k] for k in lo], axis=0)
        res["motion_rho_home_lag0"][c] = np.mean([rh0[k] for k in lo], axis=0)
    np.savez(out, **res)
    return out


def main() -> None:
    """Process the four runs."""
    for name in V.RUNS:
        t0 = time.perf_counter()
        out = process(name)
        z = np.load(out)
        print("%s: %s  (%.0f s)  still %d pulses, motion %d pulses, %d configurations, %.1f MB"
              % (name, out, time.perf_counter() - t0, len(z["still_t"]), len(z["motion_t"]), len(z["cfg"]), os.path.getsize(out) / 1e6), flush=True)


if __name__ == "__main__":
    main()
