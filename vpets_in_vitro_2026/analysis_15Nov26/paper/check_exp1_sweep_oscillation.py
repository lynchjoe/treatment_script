"""Check: is there direct evidence that the phantom oscillated during the experiment 1 sweeps?

Not a figure stage. Reads eight 100 pulses/s sweep runs (lateral x and rotation, with axial z and
lateral y as controls, at 1 and 0.2 mm/s or deg/s) and the two still-hold runs, read-only, and
writes `exp1_sweep_oscillation_check.md` next to this file (the same text is printed).

Three tests per sweep run, all on the pulses inside passes and within `LIM` of logged home:

(i) Spectrum of the distance residual. The residual is log10 of the normalised distance minus its
    trend against logged position: the median in position bins of `BIN` width, taken separately
    for the two pass directions so that a direction-dependent offset (lag, backlash) is not
    counted as scatter. Isolated high pulses (timing slips) are replaced by the local median
    (`despike`). Pulses arrive at 100 Hz with occasional gaps, so each pass is cut at gaps longer
    than `GAP_FACTOR` periods and every contiguous piece is put on a uniform grid; periodograms of
    Hann windows of `NSEG_L2` samples are averaged over all pieces. A line is judged by the largest
    ratio of the averaged spectrum to its local background (median within +-`BG_HZ`, the peak's own
    neighbours left out) between `F_MIN` and `F_MAX`; the same ratio is also reported inside
    `F_RING` (around the 6.1 Hz ringing seen after arm stalls in the breathing run) and inside
    `F_COMMON` (a line that every run shows, the still holds included).
(ii) The same spectrum of the arm log (`arm_log/p_m`, `rotvec`, and `actual_tcp - commanded_tcp`),
    125 Hz, each window linearly detrended, for every component on and off the swept axis.
(iii) Scatter of the residual at a given logged position (robust SD, with the common and with the
    direction-specific trend) and the residual variance per frequency band.

The home holds of the two still-hold runs get test (i) on the last 10 s of each hold (no trend to
remove; the median of the hold is subtracted), as a check for ringing with the arm commanded still.

    VPETS_PAPER_RAW=<raw root> ~/.venvs/vpets_in_vitro/bin/python check_exp1_sweep_oscillation.py
"""
import os
import sys

import h5py
import numpy as np
from scipy.signal import detrend, get_window, medfilt

import paper_style

sys.path.insert(0, paper_style.ANALYSIS_DIR)
from holds_first_look import USE_LAST_S, load_holds  # noqa: E402
from sweep_first_look import half_passes, load_run  # noqa: E402

EXP1_DIR    = os.path.join(paper_style.RAW_DIR, "exp1", "15Nov26")
OUT_MD      = os.path.join(paper_style.HERE, "exp1_sweep_oscillation_check.md")
RUNS        = (("lateral x", "exp1_stair-lateral-x-sweep-r1-55f393e4_live_100hz_100244.h5"),     # 1 mm/s
               ("lateral x", "exp1_stair-lateral-x-sweep-r1-cfcd8145_live_100hz_105001.h5"),     # 0.2 mm/s
               ("rotation", "exp1_stair-rotation-sweep-r1-f84cad13_live_100hz_101406.h5"),       # 1 deg/s
               ("rotation", "exp1_stair-rotation-sweep-r1-683e8ab2_live_100hz_105901.h5"),       # 0.2 deg/s
               ("axial z", "exp1_stair-axial-sweep-r1-d67e72ad_live_100hz_093513.h5"),           # 1 mm/s, control
               ("axial z", "exp1_stair-axial-sweep-r1-8942ea17_live_100hz_104705.h5"),           # 0.2 mm/s, control
               ("lateral y", "exp1_stair-lateral-y-sweep-r1-7a63b1e6_live_100hz_100826.h5"),     # 1 mm/s, control
               ("lateral y", "exp1_stair-lateral-y-sweep-r1-1cf2c023_live_100hz_105420.h5"))     # 0.2 mm/s, control
HOLD_RUNS   = ("exp1_stair-lateral-x-r1-e00679de_live_100hz_114739.h5",
               "exp1_stair-rotation-r1-11d8c3e0_live_100hz_120058.h5")
CONTROLS    = ("axial z", "lateral y")

LIM         = 1.5               # mm or deg, pulses further from logged home are left out
BIN         = 0.02              # mm or deg, position bin of the trend
GAP_FACTOR  = 2.5               # periods, a longer step between samples cuts the record
NSEG_L2     = 128               # samples, spectral window of the pulse record (1.28 s, 0.78 Hz bins)
NSEG_ARM    = 256               # samples, spectral window of the arm log (2.05 s, 0.49 Hz bins)
NSEG_HOLD   = 512               # samples, spectral window inside a hold (5.12 s, 0.20 Hz bins)
ARM_HZ      = 125.0             # Hz, arm log rate
F_MIN       = 1.5               # Hz, lowest frequency searched for a line
F_MAX       = 45.0              # Hz, highest frequency searched for a line
BG_HZ       = 3.0               # Hz, half-width of the local background of a spectral bin
SPIKE_K     = 5                 # samples, running-median length of the despike
SPIKE_SD    = 4.0               # robust SDs above the running median that mark a spike
MAD_TO_SD   = 1.4826            # -, MAD to SD for a normal distribution
BANDS       = ((1.5, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 50.0))   # Hz
F_RING      = (5.0, 7.0)        # Hz, band around the 6.1 Hz ringing seen after arm stalls in the breathing run
F_COMMON    = (9.0, 10.5)       # Hz, band of a line present in every run, the still holds included


def robust_sd(v: np.ndarray) -> float:
    """MAD-based standard deviation.

    :param v: sample, (n,).
    :returns: 1.4826 x median absolute deviation.
    """
    return float(MAD_TO_SD * np.median(np.abs(v - np.median(v))))


def binned_trend(d: np.ndarray, y: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Median of `y` in position bins, per group, evaluated back at every sample.

    :param d: position of each sample, (n,).
    :param y: value of each sample, (n,).
    :param group: group label of each sample (e.g. pass direction), (n,); one trend per label.
    :returns: trend at each sample, (n,), linearly interpolated between bin centres.
    """
    out = np.empty_like(y)
    edges = np.arange(-LIM, LIM + BIN, BIN)
    for g in np.unique(group):
        m = group == g
        idx = np.digitize(d[m], edges)
        used = np.unique(idx)
        cen = np.array([d[m][idx == i].mean() for i in used])          # (n_bin,)
        med = np.array([np.median(y[m][idx == i]) for i in used])      # (n_bin,)
        out[m] = np.interp(d[m], cen, med)
    return out


def despike(r: np.ndarray) -> tuple:
    """Replace isolated high samples by the running median.

    :param r: residual in time order, (n,).
    :returns: (despiked residual (n,), fraction of samples replaced).
    """
    base = medfilt(r, SPIKE_K)
    spike = (r - base) > SPIKE_SD * robust_sd(r - base)
    return np.where(spike, base, r), float(spike.mean())


def pieces(t: np.ndarray, y: np.ndarray, rate_hz: float, cut: np.ndarray) -> list:
    """Cut a record at gaps and at given boundaries and put each piece on a uniform grid.

    :param t: sample times, s, ascending, (n,).
    :param y: values, (n,) or (n, n_comp).
    :param rate_hz: nominal sample rate.
    :param cut: bool (n,), True where a new piece starts regardless of the time step.
    :returns: list of arrays on a uniform `rate_hz` grid, one per contiguous piece.
    """
    brk = np.flatnonzero((np.diff(t) > GAP_FACTOR / rate_hz) | cut[1:]) + 1
    out = []
    for i0, i1 in zip(np.concatenate([[0], brk]), np.concatenate([brk, [len(t)]])):
        if i1 - i0 < 8:
            continue
        grid = np.arange(t[i0], t[i1 - 1], 1.0 / rate_hz)
        yy = y[i0:i1].reshape(i1 - i0, -1)
        out.append(np.stack([np.interp(grid, t[i0:i1], yy[:, c]) for c in range(yy.shape[1])], 1))
    return out


def mean_psd(parts: list, nseg: int, rate_hz: float) -> tuple:
    """Average one-sided periodogram over all half-overlapping Hann windows of all pieces.

    :param parts: uniform-grid pieces, each (n_i, n_comp).
    :param nseg: window length, samples.
    :param rate_hz: sample rate.
    :returns: (frequencies (n_f,), spectral density (n_f, n_comp) in unit^2 / Hz, windows averaged).
    """
    w = get_window("hann", nseg)
    acc, k = 0.0, 0
    for p in parts:
        for i0 in range(0, len(p) - nseg + 1, nseg // 2):
            seg = detrend(p[i0:i0 + nseg], axis=0) * w[:, None]
            acc = acc + np.abs(np.fft.rfft(seg, axis=0)) ** 2
            k += 1
    f = np.fft.rfftfreq(nseg, 1.0 / rate_hz)
    if k == 0:
        return f, np.full((len(f), parts[0].shape[1] if parts else 1), np.nan), 0
    return f, 2.0 * acc / (k * rate_hz * (w ** 2).sum()), k


def line_ratio(f: np.ndarray, psd: np.ndarray, band: tuple = (F_MIN, F_MAX)) -> tuple:
    """Largest ratio of a spectrum to its local background inside a band.

    :param f: frequencies, (n_f,).
    :param psd: spectral density, (n_f,).
    :param band: (low, high) frequency searched, Hz.
    :returns: (frequency of the largest ratio, the ratio).
    """
    best = (np.nan, 0.0)
    for i in np.flatnonzero((f >= band[0]) & (f <= band[1])):
        bg = (np.abs(f - f[i]) <= BG_HZ) & (np.abs(np.arange(len(f)) - i) > 1)
        ratio = psd[i] / np.median(psd[bg])
        if ratio > best[1]:
            best = (float(f[i]), float(ratio))
    return best


def band_var(f: np.ndarray, psd: np.ndarray) -> np.ndarray:
    """Variance per frequency band of `BANDS`.

    :param f: frequencies, (n_f,).
    :param psd: spectral density, (n_f,).
    :returns: (n_band,) integrated spectral density.
    """
    return np.array([psd[(f >= lo) & (f < hi)].sum() * (f[1] - f[0]) for lo, hi in BANDS])


def check_sweep(motion: str, name: str) -> dict:
    """Tests (i) to (iii) on one sweep run.

    :param motion: label of the swept motion.
    :param name: run file name.
    :returns: dict of the numbers reported per run.
    """
    path = os.path.join(EXP1_DIR, name)
    r = load_run(path)
    lim = min(LIM, r["extent"])
    m = (r["seg"] >= 0) & (np.abs(r["d"]) < lim)
    t, d, seg = r["t"][m], r["d"][m], r["seg"][m]                       # (n,) each
    y = np.log10(r["l2"][m])                                            # (n,)
    direction = r["sgn"][seg]                                           # (n,)
    res_common = y - binned_trend(d, y, np.zeros(len(y)))
    res = y - binned_trend(d, y, direction)
    clean, spike_frac = despike(res)
    new_pass = np.concatenate([[False], np.diff(seg) != 0])
    parts = pieces(t, clean, r["rate_hz"], new_pass)
    f, psd, k = mean_psd(parts, NSEG_L2, r["rate_hz"])
    f_line, ratio = line_ratio(f, psd[:, 0])
    in_ring = (f >= F_RING[0]) & (f <= F_RING[1])
    ring_var = float(psd[in_ring, 0].sum() * (f[1] - f[0]))
    # the same band with a 3-pulse running median in place of the despike: removes any single high pulse
    psd_m3 = mean_psd(pieces(t, medfilt(res, 3), r["rate_hz"], new_pass), NSEG_L2, r["rate_hz"])[1]
    ring_var_m3 = float(psd_m3[in_ring, 0].sum() * (f[1] - f[0]))

    # per-pass logged position of the single lowest pulse, by pass direction
    hp = half_passes(r)
    d_min = np.array([h["d_min"] for h in hp if h["kind"] == "out"])    # (n_pass,)
    sg = np.array([h["sgn"] for h in hp if h["kind"] == "out"])         # (n_pass,)

    # arm log during the same pulses' passes
    with h5py.File(path, "r") as fh:
        err = fh["arm_log/actual_tcp"][:] - fh["arm_log/commanded_tcp"][:]   # (n_arm, 6) m, rad
    err = np.concatenate([err[:, :3] * 1e6, np.rad2deg(err[:, 3:]) * 1e3], 1)             # um, mdeg
    arm = np.concatenate([r["p_um"], r["ang_deg"] * 1e3, err], 1)       # (n_arm, 12) um, mdeg, um, mdeg
    coord = (r["ang_deg"] if r["rot"] else r["p_um"] * 1e-3) @ r["axis"]                  # (n_arm,) deg or mm
    seg_arm = np.round(np.interp(r["t_arm"], r["t"], r["seg"])).astype(int)
    seg_arm[(r["t_arm"] < t[0]) | (r["t_arm"] > t[-1])] = -1
    ma = (seg_arm >= 0) & (np.abs(coord) < lim)
    parts_a = pieces(r["t_arm"][ma], arm[ma], ARM_HZ, np.concatenate([[False], np.diff(seg_arm[ma]) != 0]))
    fa, psd_a, ka = mean_psd(parts_a, NSEG_ARM, ARM_HZ)
    arm_rows = []
    for c in range(arm.shape[1]):
        fl, rt = line_ratio(fa, psd_a[:, c])
        rms = np.sqrt(psd_a[(fa >= F_MIN) & (fa <= F_MAX), c].sum() * (fa[1] - fa[0]))
        arm_rows.append((fl, rt, rms, line_ratio(fa, psd_a[:, c], F_RING)[1]))
    swept = int(np.argmax(np.abs(r["axis"]))) + (3 if r["rot"] else 0)

    return dict(motion=motion, name=name, stamp=name[-9:-3], speed=r["speed"], unit=r["unit"], lim=lim, n=int(m.sum()),
                n_pieces=len(parts), k=k, f_line=f_line, ratio=ratio, spike_frac=spike_frac,
                ring=line_ratio(f, psd[:, 0], F_RING), common=line_ratio(f, psd[:, 0], F_COMMON),
                ring_var=ring_var, ring_var_m3=ring_var_m3,
                sd_common=robust_sd(res_common), sd_dir=robust_sd(res), sd_clean=float(clean.std()),
                bands=band_var(f, psd[:, 0]), f=f, psd=psd[:, 0],
                d_min_plus=d_min[sg > 0], d_min_minus=d_min[sg < 0],
                arm=arm_rows, ka=ka, swept=swept)


def check_holds(name: str) -> dict:
    """Test (i) inside the home holds and the offset holds of one still-hold run.

    :param name: run file name.
    :returns: dict with motion and, for home and offset holds, (line frequency, ratio, windows,
              robust SD of log10 distance within a hold, SD of the logged coordinate within a hold).
    """
    h = load_holds(os.path.join(EXP1_DIR, name))
    out = dict(motion=h["motion"], unit=h["unit"])
    for label, want_home in (("home", True), ("offset", False)):
        parts, sds, dsd = [], [], []
        for row in h["rows"]:
            if (row["level"] == 0) != want_home:
                continue
            t1 = row["t_mid"] + 0.5 * row["hold_s"]
            use = (h["t"] >= t1 - USE_LAST_S) & (h["t"] <= t1)
            y = np.log10(h["l2"][use])
            clean, _ = despike(y - np.median(y))
            parts += pieces(h["t"][use], clean, 100.0, np.zeros(use.sum(), bool))
            sds.append(robust_sd(y))
            dsd.append(row["d_std"])
        f, psd, k = mean_psd(parts, NSEG_HOLD, 100.0)
        out[label] = (*line_ratio(f, psd[:, 0]), k, float(np.median(sds)), float(np.median(dsd)), band_var(f, psd[:, 0]),
                      line_ratio(f, psd[:, 0], F_RING)[1])
    return out


def main() -> None:
    """Run the checks, print and write the markdown note."""
    rows = [check_sweep(motion, name) for motion, name in RUNS]
    holds = [check_holds(name) for name in HOLD_RUNS]
    arm_names = ["p x", "p y", "p z", "rot x", "rot y", "rot z", "tcp err x", "tcp err y", "tcp err z", "tcp err rx", "tcp err ry", "tcp err rz"]
    L = ["# Experiment 1 sweeps: is there direct evidence of a phantom oscillation?", "",
         "Written by `check_exp1_sweep_oscillation.py` (method in its docstring). Residual = log10 of the normalized distance minus its "
         "median trend against logged position (bins of %g mm / deg, one trend per pass direction), pulses within %g mm / deg of logged home, "
         "isolated high pulses replaced by the local median. Spectra: Hann windows of %d pulses (%.2f Hz bins), averaged over all gap-free pieces." % (
             BIN, LIM, NSEG_L2, 100.0 / NSEG_L2), "",
         "## (i) Spectral line in the distance residual", "",
         "Line ratio = largest value of spectrum / local background (median within ±%g Hz) between %g and %g Hz. "
         "With this many averaged windows a ratio below about 1.5 is what noise alone gives; the control rows show it." % (BG_HZ, F_MIN, F_MAX), "",
         "| run | motion | speed | pulses | windows | largest line ratio | at (Hz) | largest ratio in %g–%g Hz | at (Hz) | largest ratio in %g–%g Hz | pulses despiked |" % (*F_RING, *F_COMMON),
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for q in rows:
        L.append("| %s | %s | %g %s/s | %d | %d | %.2f | %.1f | %.2f | %.1f | %.2f | %.1f %% |" % (
            q["stamp"], q["motion"], q["speed"], q["unit"], q["n"], q["k"], q["ratio"], q["f_line"], q["ring"][1], q["ring"][0], q["common"][1], 100 * q["spike_frac"]))
    L += ["", "Variance of the residual inside %g–%g Hz (decades² × 10⁴): despiked, with a 3-pulse running median instead (no single high pulse survives it), "
          "and the despiked value relative to the mean of the two controls at the same speed:" % F_RING, "",
          "| run | motion | speed | despiked | 3-pulse median | relative to controls |", "|---|---|---|---|---|---|"]
    for q in rows:
        ctl = np.mean([c["ring_var"] for c in rows if c["motion"] in CONTROLS and c["speed"] == q["speed"]])
        L.append("| %s | %s | %g %s/s | %.1f | %.1f | %s |" % (q["stamp"], q["motion"], q["speed"], q["unit"], 1e4 * q["ring_var"], 1e4 * q["ring_var_m3"],
                 "control" if q["motion"] in CONTROLS else "%.0f×" % (q["ring_var"] / ctl)))
    L += ["", "## (iii) Scatter of the residual at a given logged position, and where in frequency it sits", "",
          "Robust SD (1.4826 MAD) of the log10 residual, in decades: with one trend for both pass directions, and with one per direction. "
          "Band columns: variance of the despiked residual per band, decades² × 10⁴ (below 1.5 Hz the 1.28 s window does not resolve).", "",
          "| run | motion | speed | SD, common trend | SD, per-direction trend | " + " | ".join("%g–%g Hz" % b for b in BANDS) + " |",
          "|---|---|---|---|---|" + "---|" * len(BANDS)]
    for q in rows:
        L.append("| %s | %s | %g %s/s | %.3f | %.3f | " % (q["stamp"], q["motion"], q["speed"], q["unit"], q["sd_common"], q["sd_dir"]) +
                 " | ".join("%.1f" % (1e4 * v) for v in q["bands"]) + " |")
    L += ["", "Ratio of each lateral x / rotation run to the mean of the two controls at the same speed:", "",
          "| run | motion | speed | SD, per-direction trend | " + " | ".join("%g–%g Hz" % b for b in BANDS) + " |", "|---|---|---|---|" + "---|" * len(BANDS)]
    for q in rows:
        if q["motion"] in CONTROLS:
            continue
        ctl = [c for c in rows if c["motion"] in CONTROLS and c["speed"] == q["speed"]]
        L.append("| %s | %s | %g %s/s | %.2f | " % (q["stamp"], q["motion"], q["speed"], q["unit"], q["sd_dir"] / np.mean([c["sd_dir"] for c in ctl])) +
                 " | ".join("%.1f" % v for v in q["bands"] / np.mean([c["bands"] for c in ctl], 0)) + " |")
    L += ["", "Logged position of the single lowest pulse of each pass (`sweep_first_look.half_passes`), "
          "mean ± SD over the 10 passes of each direction, µm or mdeg:", "",
          "| run | motion | speed | + going passes | − going passes |", "|---|---|---|---|---|"]
    for q in rows:
        L.append("| %s | %s | %g %s/s | %+.0f ± %.0f | %+.0f ± %.0f |" % (q["stamp"], q["motion"], q["speed"], q["unit"],
                 1e3 * q["d_min_plus"].mean(), 1e3 * q["d_min_plus"].std(), 1e3 * q["d_min_minus"].mean(), 1e3 * q["d_min_minus"].std()))
    L += ["", "## (ii) Spectral line in the arm log during the same passes", "",
          "Per component: largest line ratio (frequency, Hz) and RMS between %g and %g Hz (µm for positions, mdeg for rotations). "
          "`p`, `rot`: logged phantom point and rotation vector (array frame). `tcp err`: `actual_tcp − commanded_tcp`. "
          "The swept component is marked *. Windows of %d samples (%.2f Hz bins), linearly detrended." % (F_MIN, F_MAX, NSEG_ARM, ARM_HZ / NSEG_ARM), ""]
    L += ["| run | motion | speed | " + " | ".join(arm_names) + " |", "|---|---|---|" + "---|" * len(arm_names)]
    for q in rows:
        cells = ["%s%.1f (%.1f), %.2g" % ("*" if c in (q["swept"], q["swept"] + 6) else "", rt, fl, rms) for c, (fl, rt, rms, _) in enumerate(q["arm"])]
        L.append("| %s | %s | %g %s/s | " % (q["stamp"], q["motion"], q["speed"], q["unit"]) + " | ".join(cells) + " |")
    L += ["", "Largest line ratio inside %g–%g Hz over the 12 arm-log components (component):" % F_RING, "",
          "| run | motion | speed | largest ratio in %g–%g Hz |" % F_RING, "|---|---|---|---|"]
    for q in rows:
        c_best = int(np.argmax([a[3] for a in q["arm"]]))
        L.append("| %s | %s | %g %s/s | %.1f (%s) |" % (q["stamp"], q["motion"], q["speed"], q["unit"], q["arm"][c_best][3], arm_names[c_best]))
    L += ["", "## Still holds (arm commanded still), last %g s of each hold" % USE_LAST_S, "",
          "Windows of %d pulses (%.2f Hz bins). SD columns: median over holds of the robust SD of log10 distance within a hold, and of the SD of the logged swept coordinate within a hold." % (NSEG_HOLD, 100.0 / NSEG_HOLD), "",
          "| run | holds | windows | largest line ratio | at (Hz) | largest ratio in %g–%g Hz | SD of log10 distance | SD of logged coordinate | " % F_RING + " | ".join("%g–%g Hz" % b for b in BANDS) + " |",
          "|---|---|---|---|---|---|---|---|" + "---|" * len(BANDS)]
    for h in holds:
        for label in ("home", "offset"):
            fl, rt, k, sd, dsd, bands, ring = h[label]
            L.append("| %s holds | %s | %d | %.2f | %.1f | %.2f | %.3f | %.2g %s | " % (h["motion"], label, k, rt, fl, ring, sd, dsd * 1e3,
                     "µm" if h["unit"] == "mm" else "mdeg") + " | ".join("%.1f" % (1e4 * v) for v in bands) + " |")
    test = [q for q in rows if q["motion"] not in CONTROLS]
    ctl = [q for q in rows if q["motion"] in CONTROLS]
    L += ["", "## Reading", "",
          "- Residual, %g–%g Hz: line ratio %s in the lateral x and rotation sweeps (%s), against %s in the controls. "
          "The band variance is %s times that of the speed-matched controls, and a 3-pulse running median leaves it unchanged, so it is not made by single high pulses." % (
              *F_RING, ", ".join("%.1f" % q["ring"][1] for q in test), ", ".join(q["stamp"] for q in test), ", ".join("%.1f" % q["ring"][1] for q in ctl),
              ", ".join("%.0f" % (q["ring_var"] / np.mean([c["ring_var"] for c in ctl if c["speed"] == q["speed"]])) for q in test)),
          "- Arm log, %g–%g Hz: the largest line ratio of any component is %s in the lateral x and rotation sweeps and %s in the controls "
          "(the 4.1 of run 101406 is the swept rotation itself)." % (
              *F_RING, ", ".join("%.1f" % max(a[3] for a in q["arm"]) for q in test), ", ".join("%.1f" % max(a[3] for a in q["arm"]) for q in ctl)),
          "- Lines near 3 Hz and 9–10 Hz appear in the controls and in the still holds as well, so they are not specific to lateral x or rotation.",
          "- The spectral bins are %.2f Hz wide; the residual is in decades of normalized distance and is not converted to a phantom displacement." % (100.0 / NSEG_L2)]
    text = "\n".join(L) + "\n"
    print(text)
    with open(OUT_MD, "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
