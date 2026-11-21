"""Diagnostic behind the caption notes of `exp2_home`: how each rest of run B behaves, and why.

Not a figure stage. Reads `derived/exp2_home.npz` and the arm log of the raw run B file, prints
three tables, and writes nothing.

1. Per rest (the at-home pulses between two breaths): fraction of at-home pulses over the 3 SD and
   10 SD thresholds, the dominant frequency of log10(normalised distance) above `F_MIN_HZ`, the
   RMS of log10(distance) in the band `BAND_HZ`, and the RMS of the logged arm position and
   rotation vector in the same band. A rest is counted as OSCILLATING when the distance band RMS
   exceeds `OSC_RMS`.
2. The still recording's arm-log band RMS, as the noise level for the arm columns of table 1.
3. Per breath: how late the logged path is against the planned trajectory (time at which the
   distance from home rises and falls through `LAG_LEVEL_MM`), and every gap in the arm log's host
   clock longer than `GAP_S` (the setpoint stream stalls show up as such gaps).

Pulse times and arm-log times are both host-clock seconds from the first pulse of the motion phase;
the 5 ms pulse-to-arm lag of the analysis is ignored here (it is far below a rest's length).

    ~/.venvs/vpets_in_vitro/bin/python check_exp2_home_rests.py
"""
import json
import os

import h5py
import numpy as np

import paper_style

RUN_B        = "exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5"   # under paper_style.RAW_DIR
PRF_HZ       = 100.0            # Hz, pulse rate
ARM_HZ       = 125.0            # Hz, arm log and planned trajectory
HOME_MM      = 0.10             # mm, logged distance counted as at home (as in the analysis)
MIN_PULSES   = 20               # -, shortest rest kept
F_MIN_HZ     = 1.0              # Hz, lowest frequency considered for the dominant peak
BAND_HZ      = (5.0, 7.0)       # Hz, band of the oscillation seen in the figure
OSC_RMS      = 0.25             # log10 units, band RMS above which a rest is called oscillating
LAG_LEVEL_MM = 5.0              # mm, level at which plan and log are compared in time
GAP_S        = 0.02             # s, arm-log host-clock gap reported (nominal step 0.008 s)
N_FFT        = 2048             # -, zero-padded length for the dominant-frequency search


def band_rms(x: np.ndarray, fs_hz: float, lo_hz: float, hi_hz: float) -> np.ndarray:
    """RMS of the part of x between two frequencies (Hann window, power-corrected).

    :param x: (n,) or (n, k) samples, uniformly spaced.
    :param fs_hz: sample rate.
    :returns: band RMS per column, in the units of x.
    """
    x = x - x.mean(0)
    w = np.hanning(len(x))
    w = w / np.sqrt((w ** 2).mean())
    spec = np.fft.rfft((x.T * w).T, axis=0)   # (n_freq[, k])
    f = np.fft.rfftfreq(len(x), 1.0 / fs_hz)
    k = (f >= lo_hz) & (f <= hi_hz)
    return np.sqrt(2.0 * (np.abs(spec[k]) ** 2).sum(0)) / len(x)


def dominant_hz(x: np.ndarray, fs_hz: float) -> float:
    """Frequency of the largest spectral peak of x above `F_MIN_HZ`.

    :param x: (n,) samples.
    :returns: frequency in Hz.
    """
    x = (x - x.mean()) * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x, N_FFT)) ** 2   # (n_freq,)
    f = np.fft.rfftfreq(N_FFT, 1.0 / fs_hz)
    k = f >= F_MIN_HZ
    return float(f[k][spec[k].argmax()])


def crossings(t: np.ndarray, x: np.ndarray, level: float, rising: bool) -> np.ndarray:
    """Interpolated times at which x passes through a level in one direction.

    :returns: (n_crossing,) times.
    """
    i = np.flatnonzero((x[:-1] < level) & (x[1:] >= level)) if rising else np.flatnonzero((x[:-1] >= level) & (x[1:] < level))
    return t[i] + (level - x[i]) / (x[i + 1] - x[i]) * (t[i + 1] - t[i])


def load_arm() -> dict:
    """Arm log and planned trajectory of run B on the motion-phase pulse clock.

    :returns: dict with t_s (n,), pos_um (n, 3) and rot_urad (n, 3) relative to the still
        recording, still (n,) mask of the still recording, t_plan_s (m,), plan_mm (m, 3).
    """
    with h5py.File(os.path.join(paper_style.RAW_DIR, RUN_B), "r") as f:
        a = f["arm_log"]
        host_t, p_m, rotvec = a["host_t"][:], a["p_m"][:], a["rotvec"][:]
        plan_m = f["phases/test/trajectory/p_m"][:]                                   # (m, 3)
        ref = json.loads(f["phases/reference"].attrs["stream_result"])
        test = json.loads(f["phases/test"].attrs["stream_result"])
        t_pulse0 = float(f["phases/test/segments/host_t_after"][0])
    still = (host_t >= ref["t_first"]) & (host_t <= ref["t_last"])
    return dict(t_s=host_t - t_pulse0, still=still,
                pos_um=(p_m - p_m[still].mean(0)) * 1e6, rot_urad=(rotvec - rotvec[still].mean(0)) * 1e6,
                t_plan_s=test["t_first"] - t_pulse0 + np.arange(len(plan_m)) / ARM_HZ, plan_mm=plan_m * 1e3)


def main() -> None:
    """Print the three tables."""
    np.set_printoptions(precision=1, suppress=True, linewidth=200)
    with np.load(paper_style.derived("exp2_home.npz")) as z:
        t_s, disp_mm, dist, breath, thr = z["t_s"], z["disp_mm"], z["dist"], z["breath"], dict(zip(z["k"].tolist(), z["thr"][0]))
    arm = load_arm()
    rest_id = np.where((disp_mm < HOME_MM) & (breath < 0), np.maximum.accumulate(breath) + 2, 0)   # (n_pls,)

    print("still recording, arm log %g-%g Hz RMS: position %s um, rotation %s urad" % (
        BAND_HZ + (band_rms(arm["pos_um"][arm["still"]], ARM_HZ, *BAND_HZ), band_rms(arm["rot_urad"][arm["still"]], ARM_HZ, *BAND_HZ))))
    print("\nrest  from    to   at-home  over 3 SD  over 10 SD  median  f_dom   band RMS   arm pos band RMS   arm rot band RMS")
    print("       (s)    (s)   pulses                           dist    (Hz)   (log10)    x y z (um)         (urad)")
    n_osc = 0
    for r in np.unique(rest_id[rest_id > 0]):
        i = np.flatnonzero(rest_id == r)
        if len(i) < MIN_PULSES:
            continue
        span = np.arange(i[0], i[-1] + 1)                        # every pulse from first to last at-home pulse
        logd = np.log10(dist[span])
        in_arm = (arm["t_s"] >= t_s[span[0]]) & (arm["t_s"] <= t_s[span[-1]])
        rms = band_rms(logd, PRF_HZ, *BAND_HZ)
        n_osc += rms > OSC_RMS
        print("%3d  %5.2f  %5.2f   %4d     %5.3f      %5.3f     %5.3f   %4.1f    %5.3f %s   %-18s %s" % (
            r, t_s[span[0]], t_s[span[-1]], len(i), (dist[i] > thr[3]).mean(), (dist[i] > thr[10]).mean(), np.median(dist[i]),
            dominant_hz(logd, PRF_HZ), rms, "*" if rms > OSC_RMS else " ",
            band_rms(arm["pos_um"][in_arm], ARM_HZ, *BAND_HZ), band_rms(arm["rot_urad"][in_arm], ARM_HZ, *BAND_HZ)))
    print("oscillating rests (*, band RMS over %.2f): %d" % (OSC_RMS, n_osc))

    d_log = np.linalg.norm(arm["pos_um"], axis=1) * 1e-3         # (n,) mm
    d_plan = np.linalg.norm(arm["plan_mm"], axis=1)              # (m,) mm
    m = (arm["t_s"] > -1.0) & (arm["t_s"] < t_s[-1] + 2.0)
    print("\nlogged path behind plan at %g mm, per breath (s)" % LAG_LEVEL_MM)
    for name, rising in (("rising ", True), ("falling", False)):
        lag = crossings(arm["t_s"][m], d_log[m], LAG_LEVEL_MM, rising) - crossings(arm["t_plan_s"], d_plan, LAG_LEVEL_MM, rising)
        print("  %s %s" % (name, np.round(lag, 2)))
    dt = np.diff(arm["t_s"])
    gaps = np.flatnonzero((dt > GAP_S) & m[:-1])
    print("arm-log gaps over %g ms: time (s), length (ms), logged distance from home (mm)" % (GAP_S * 1e3))
    for g in gaps:
        print("  %6.2f  %4.0f  %6.2f" % (arm["t_s"][g], dt[g] * 1e3, d_log[g]))


if __name__ == "__main__":
    main()
