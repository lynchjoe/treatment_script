"""Validation of the paper-faithful speckle tracker (common/speckle.py, "PAPER-FAITHFUL RE-CREATION":
Pernot 2004, Marquet 2006, Marquet 2011) on the 15 Nov 2026 full-waveform runs.

What it does:
  (a) synthetic self-consistency: channel records time-shifted by a known displacement through the
      same sensitivity model the tracker inverts (checks the code path, NOT the physics), and the
      gain of the shift estimator on real still-phase lines given a known delay.
  (b) exp2 (breathing loop, two runs) and exp3 (cone pivot): the estimated 3-D track against the
      logged arm motion for the papers' 4 x 7 configuration and several others, correlation
      coefficients over time, RMS error per axis, where the track is lost, the noise at rest,
      the effect of the board-11 one-sample slip, a check of the sensitivity matrix against the
      logged motion, and the lag between the pulse time base and the arm log (all four runs).
  (c) decorrelation: correlation coefficient against the home echo versus logged displacement
      from home, for several sub-aperture sizes.

The runs hold ONE all-element multi-focus transmit per pulse, not one transmit per sub-aperture, so
the sub-apertures exist on receive only and the sensitivity rows are (a_tx + a_i)/c, a_tx the mean
unit vector of the firing elements (speckle.paper_tx_vector). See speckle_recreation_notes.md.

Time base: pulse time = `segments/host_t_after`[0] + board_t[:, 0] - board_t[0, 0] (one channel; each
board's clock has its own zero). No lag correction is applied anywhere: not in the tracker, and not
in the comparison with the arm log. The lag is measured and reported only.

Correlation window ("gate"): the bright echo of the fiducial at the focus starts 197.6 us into the
120-200 us record (the nominal 2R/c is 191.6 us; the fiducial is at the geometric focus to within
0.4 mm by its arrival-time pattern across channels, so the 6 us is a system delay). A window centred
on the focus therefore does not fit in the record. The default gate here is the LAST 10.67 us of the
record (189.3-200 us): about 6 mm of phantom in front of the focus and the first 2.4 us of the
fiducial echo. A second gate ending at 197.0 us (speckle only while the phantom is at home) is run
as a variant.

Data under /Volumes/T7 is opened read-only. Beamformed RF is cached in CACHE_DIR (scratch; safe to
delete). Output: figures/speckle/*.png and speckle_validate_output.txt beside this file.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/speckle_validate.py
"""
import json
import os
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import array_io, config as C, speckle as S   # noqa: E402

DATA       = "/Volumes/T7/VPETS_invitro"
RUNS       = {"exp2_142820": DATA + "/exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5",
              "exp2_143404": DATA + "/exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5",
              "exp3_144756": DATA + "/exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_144756.h5",
              "exp3_145013": DATA + "/exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_145013.h5"}
FULL_RUNS  = ("exp2_142820", "exp2_143404", "exp3_144756")   # full validation; the 4th run gets the lag only
FIG_DIR    = os.path.join(HERE, "figures", "speckle")
OUT_TXT    = os.path.join(HERE, "speckle_validate_output.txt")
CACHE_DIR  = "/private/tmp/claude-501/-Users-joel-research-treatment-script/034d31f0-febc-4f19-9f57-bbb21ce6ae41/scratchpad/speckle/cache"

C_M_S      = C.SOUND_SPEED_M_S                      # m/s, water value the array was run with (phantom speed not measured)
FOCUS_M    = np.zeros(3)                            # m, geometric focus = fiducial at home
CHUNK      = 250                                    # pulses per read
KEEP_FROM  = 250                                    # first record sample kept in the RF cache (170 us)
WEAK_FRAC  = 0.25                                   # channel is "not working" below this x median echo RMS (still phase)

GATE_LEN_S = S.PAPER_GATE_S                         # s, 8 periods = 10.67 us
MAX_LAG_S  = S.PAPER_MAX_LAG_S                      # s, +-2 us at 100 Hz (largest logged step 0.3 mm = 0.4 us)
LAG10_S    = 4.4e-6                                 # s, lag range for the 10 Hz variant (3 mm step at 30 mm/s = 4 us)
GATE_END_S = None                                   # s after the fire; None = end of the record (default gate)
PREFOCAL_END_S = 197.0e-6                           # s, end of the speckle-only gate (fiducial echo starts 197.6 us at home)
FID_ONSET_S = 197.6e-6                              # s into the record at which the fiducial echo starts at home (all four runs)

BEAM_CFGS  = ((4, 1), (4, 3), (4, 7), (4, 13), (4, 19), (3, 7), (8, 7), (12, 7))    # (n_sub, n_el) beamformed and cached
# (label, n_sub, n_el, pulse stride, peak interpolation, gate end (s or None), gate length (s))
TRACK_CFGS = (("4x7", 4, 7, 1, "parabolic", GATE_END_S, GATE_LEN_S),
              ("4x7 sample peak", 4, 7, 1, "none", GATE_END_S, GATE_LEN_S),
              ("4x7 at 10 Hz", 4, 7, 10, "parabolic", GATE_END_S, GATE_LEN_S),
              ("4x7 prefocal gate", 4, 7, 1, "parabolic", PREFOCAL_END_S, GATE_LEN_S),
              ("4x7 20 us gate", 4, 7, 1, "parabolic", GATE_END_S, 20e-6),
              ("4x1", 4, 1, 1, "parabolic", GATE_END_S, GATE_LEN_S),
              ("4x19", 4, 19, 1, "parabolic", GATE_END_S, GATE_LEN_S),
              ("3x7", 3, 7, 1, "parabolic", GATE_END_S, GATE_LEN_S),
              ("8x7", 8, 7, 1, "parabolic", GATE_END_S, GATE_LEN_S),
              ("12x7", 12, 7, 1, "parabolic", GATE_END_S, GATE_LEN_S))
DECOR_NEL  = (1, 3, 7, 13, 19)                      # sub-aperture sizes of the decorrelation curves (4 sub-apertures)
DECOR_LAGS = (-45, 5)                               # samples, lag range vs home (phantom moves up to 4.8 mm toward the array)

LOST_M     = 1.0e-3                                 # m, |error| above this = track lost
REST_UM    = 50.0                                   # um, exp2 "at home" radius of the logged position
REST_V     = 0.2e-3                                 # m/s, and logged speed below this
SLIP_BOARD = 11                                     # `channels/board` value of the board that slips one sample
LAG_GRID_S = np.arange(-0.200, 0.2001, 0.002)       # s, lags tried between the pulse time base and the arm log
N_BLOCK    = 15                                     # blocks for the lag uncertainty (exp2: one per breath on average)
AX         = "xyz"

_lines: list = []


def say(*a) -> None:
    """Print and keep the line for the output file.

    :param a: values, joined by spaces
    """
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


# ---- loading -----------------------------------------------------------------------------------
def working_channels(f: h5py.File) -> np.ndarray:
    """Receive channels counted as working: echo RMS of the still-phase mean record (170-197 us,
    before the fiducial echo) at least WEAK_FRAC x the median channel. 15 of the 238 stored
    channels fail it on these runs (noise floor ~1 count against a typical 5).

    :param f: run file
    :returns: (n_ch,) bool
    """
    w = f["phases/reference/wfs/interrogation"][:300].astype(np.float32).mean(axis=0)   # (n_ch, n_sample)
    rms = w[:, KEEP_FROM:385].std(axis=1)
    return rms >= WEAK_FRAC * np.median(rms)


def build_lines(xyz: np.ndarray, working: np.ndarray) -> tuple:
    """Sub-apertures of every configuration in BEAM_CFGS and the distinct beam lines they need.

    :param xyz: channel positions, (n_ch, 3) m
    :param working: (n_ch,) bool
    :returns: (subs {(n_sub, n_el): list of index arrays}, lines list of index arrays,
        line_of {(n_sub, n_el): list of line numbers})
    """
    subs, lines, key_to_line, line_of = {}, [], {}, {}
    for cfg in BEAM_CFGS:
        subs[cfg] = S.paper_subapertures(xyz, cfg[0], cfg[1], working, FOCUS_M)
        line_of[cfg] = []
        for s in subs[cfg]:
            k = tuple(sorted(int(i) for i in s))
            if k not in key_to_line:
                key_to_line[k] = len(lines)
                lines.append(np.asarray(s))
            line_of[cfg].append(key_to_line[k])
    return subs, lines, line_of


def beamform_phase(g: h5py.Group, xyz: np.ndarray, lines: list, fs: float) -> np.ndarray:
    """speckle.paper_beamform of one phase, read CHUNK pulses at a time; samples from KEEP_FROM on.

    :param g: phase group
    :param xyz: channel positions, (n_ch, 3) m
    :param lines: channel index arrays
    :param fs: sampling rate, Hz
    :returns: (n_pls, n_line, n_sample - KEEP_FROM) float32
    """
    d = g["wfs/interrogation"]
    out = np.empty((d.shape[0], len(lines), d.shape[2] - KEEP_FROM), np.float32)
    for i in range(0, d.shape[0], CHUNK):
        out[i:i + CHUNK] = S.paper_beamform(d[i:i + CHUNK], xyz, lines, fs, C_M_S, FOCUS_M)[:, :, KEEP_FROM:]
    return out


def slip_flags(g: h5py.Group, m_b: np.ndarray) -> np.ndarray:
    """Pulses on which the SLIP_BOARD channels arrive one sample early or late: those channels
    match the mean of the two neighbouring pulses better at +-1 sample than at 0 (cost ratio 0.5,
    as in raw_l2_trace.py). Undercounts during fast motion.

    :param g: phase group
    :param m_b: (n_ch,) bool, channels of that board
    :returns: (n_pls,) bool
    """
    d = g["wfs/interrogation"]
    idx = np.flatnonzero(m_b)
    wb = np.empty((d.shape[0], len(idx), d.shape[2]), np.float32)                 # (n_pls, n_b, n_sample)
    for i in range(0, d.shape[0], CHUNK):
        wb[i:i + CHUNK] = d[i:i + CHUNK][:, idx]
    nb = 0.5 * (wb[:-2] + wb[2:])
    cost = {s: ((np.roll(wb[1:-1], s, axis=2)[:, :, 2:-2] - nb[:, :, 2:-2]) ** 2).sum((1, 2), dtype=np.float64) for s in (-1, 0, 1)}
    slip = np.zeros(d.shape[0], bool)
    slip[1:-1] = np.minimum(cost[-1], cost[1]) < 0.5 * cost[0]
    return slip


def load_run(name: str) -> dict:
    """Everything the validation needs from one run: geometry, sub-apertures, beamformed RF of
    both phases (cached), pulse times, slip flags, and the arm log zeroed on the still phase.

    :param name: key of RUNS
    :returns: dict (see the keys set below)
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, name + ".npz")
    r = {"name": name}
    with h5py.File(RUNS[name], "r") as f:
        xyz, board = f["channels/xyz_m"][:], f["channels/board"][:]
        gr, gt = f["phases/reference"], f["phases/test"]
        ev = json.loads(gt.attrs["events_json"])[0]
        r.update(xyz=xyz, board=board, fs=float(ev["fs_hz"]), t_rx0=float(ev["rx_start_s"]),
                 n_sample=int(gt["wfs/interrogation"].shape[2]), events=ev,
                 meta=json.loads(gt.attrs["trajectory_meta"]))
        r["working"] = working_channels(f)
        r["subs"], lines, r["line_of"] = build_lines(xyz, r["working"])
        if os.path.exists(cache):
            z = np.load(cache)
            r["rf"] = {"reference": z["rf_ref"], "test": z["rf_test"]}
            r["slip"] = {"reference": z["slip_ref"], "test": z["slip_test"]}
        else:
            m_b = board == SLIP_BOARD
            r["rf"] = {"reference": beamform_phase(gr, xyz, lines, r["fs"]), "test": beamform_phase(gt, xyz, lines, r["fs"])}
            r["slip"] = {"reference": slip_flags(gr, m_b), "test": slip_flags(gt, m_b)}
            np.savez(cache, rf_ref=r["rf"]["reference"], rf_test=r["rf"]["test"],
                     slip_ref=r["slip"]["reference"], slip_test=r["slip"]["test"])
        r["t"] = {}
        for ph, g in (("reference", gr), ("test", gt)):
            bt = g["board_t"][:, 0]
            r["t"][ph] = float(g["segments/host_t_after"][0]) + (bt - bt[0])
        a = f["arm_log"]
        t_arm, p_m, rv = a["host_t"][:], a["p_m"][:], a["rotvec"][:]
        sr = json.loads(gr.attrs["stream_result"])
    still = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
    r.update(t_arm=t_arm, p_arm=p_m - p_m[still].mean(0), rv_arm=rv - rv[still].mean(0))
    el = array_io.load_element_table()
    tx_ok = ~el["bad_tx"]
    tx_ok[list(C.TX_DEAD_ELEMENTS)] = False
    fired = np.array(sorted(e for grp in r["events"]["tx"] for e in grp["elements"] if tx_ok[e]))
    r["n_fired"] = len(fired)
    r["tx_vec"] = S.paper_tx_vector(el["xyz_m"][fired], FOCUS_M)
    return r


def arm_at(r: dict, t: np.ndarray, what: str = "p_arm") -> np.ndarray:
    """Logged arm quantity linearly interpolated to times ``t`` (host clock).

    :param r: run
    :param t: (n,) s
    :param what: "p_arm" or "rv_arm"
    :returns: (n, 3)
    """
    return np.column_stack([np.interp(t, r["t_arm"], r[what][:, k]) for k in range(3)])


def gate_centre(r: dict, gate_end_s: float | None = GATE_END_S, gate_len_s: float = GATE_LEN_S) -> float:
    """Centre of the correlation window given where it ends.

    :param r: run
    :param gate_end_s: end of the window after the fire, s; None = end of the record
    :param gate_len_s: window length, s
    :returns: s after the fire
    """
    end = r["t_rx0"] + r["n_sample"] / r["fs"] if gate_end_s is None else gate_end_s
    return end - int(round(gate_len_s * r["fs"])) / r["fs"] / 2


def gate_depth_m(r: dict) -> float:
    """Distance of the centre of the default correlation window in front of the fiducial, from
    the time between the window centre and the start of the fiducial echo in the still record
    and the two-way sensitivity along z.

    :param r: run
    :returns: m
    """
    return (FID_ONSET_S - gate_centre(r)) * C_M_S / (1.0 + r["tx_vec"][2])


def run_track(r: dict, phase: str, n_sub: int, n_el: int, stride: int = 1, interp: str = "parabolic",
              gate_end_s: float | None = GATE_END_S, gate_len_s: float = GATE_LEN_S) -> tuple:
    """Paper-faithful track of one phase for one configuration.

    :param r: run
    :param phase: "reference" or "test"
    :param n_sub: sub-apertures
    :param n_el: elements each
    :param stride: use every stride-th pulse (10 = the papers' 10 Hz on this 100 Hz data)
    :param interp: "parabolic" or "none"
    :param gate_end_s: end of the correlation window after the fire, s; None = record end
    :param gate_len_s: window length, s
    :returns: (pulse times (n,), speckle.PaperTrack, pulse indices (n,))
    """
    cfg = (n_sub, n_el)
    A, pinv, _ = S.paper_sensitivity(r["xyz"], r["subs"][cfg], C_M_S, FOCUS_M, r["tx_vec"])
    lag = MAX_LAG_S if stride == 1 else LAG10_S
    idx = np.arange(0, len(r["t"][phase]), stride)
    rf = r["rf"][phase][idx][:, r["line_of"][cfg]]
    tr = S.paper_track_rf(rf, r["fs"], r["t_rx0"] + KEEP_FROM / r["fs"], A, pinv, gate_centre(r, gate_end_s, gate_len_s),
                          gate_len_s, lag, interp)
    return r["t"][phase][idx], tr, idx


# ---- (a) synthetic self-consistency ----------------------------------------------------------------
def synthetic_check(r: dict) -> None:
    """Records built from this module's own model: every channel of a sub-aperture carries the
    same band-limited random signal, delayed per pulse by (a_tx + u_e) . d / c with u_e that
    ELEMENT's unit vector to the focus, plus independent noise. The tracker should return d.
    This verifies sign conventions, the beam sum, the peak estimator and the inversion; it says
    nothing about whether real echoes obey the model (no decorrelation, no multi-focus transmit).
    The "gain" is the least-squares slope of the estimate on the truth: the three-point parabola
    at 6.7 samples per period underestimates sub-sample shifts (speckle.paper_time_shifts).

    :param r: any run (geometry, sub-apertures and transmit vector are taken from it)
    """
    rng = np.random.default_rng(0)
    fs, n_s, n_pls = r["fs"], r["n_sample"], 400
    t = np.arange(n_pls) / 100.0
    path = lambda ts: np.column_stack([1.0e-3 * np.sin(2 * np.pi * ts / 2.0), 3.0e-3 * (1 - np.cos(2 * np.pi * ts / 4.0)),
                                       -1.0e-3 * np.sin(2 * np.pi * ts / 4.0)])          # (n, 3) m
    f = np.fft.rfftfreq(n_s, 1 / fs)
    band = np.exp(-0.5 * ((f - C.F0_HZ) / 0.15e6) ** 2)
    say("\n(a) synthetic self-consistency (known shift through the tracker's own model; not a physics test)")
    say("    true path: x 1 mm sine, y 0-6 mm, z 1 mm sine; 'slow' = 4 s period (largest step %.0f um per pulse), 'fast' = the same path 8x faster (%.0f um)"
        % (np.abs(np.diff(path(t), axis=0)).max() * 1e6, np.abs(np.diff(path(8 * t), axis=0)).max() * 1e6))
    for speed, lab in ((1, "slow"), (8, "fast")):
        for n_sub, n_el in ((4, 7), (3, 7), (8, 7), (4, 19)):
            subs = r["subs"][(n_sub, n_el)]
            d_use = path(speed * t)
            wfs = np.zeros((n_pls, len(r["xyz"]), n_s), np.float32)
            for s in subs:
                base = np.fft.rfft(rng.standard_normal(n_s)) * band                      # one echo per sub-aperture
                u = FOCUS_M - r["xyz"][s]
                u /= np.linalg.norm(u, axis=1, keepdims=True)
                tau = d_use @ (u + r["tx_vec"][None, :]).T / C_M_S                       # (n_pls, n_el) s
                sig = np.fft.irfft(base[None, None, :] * np.exp(-2j * np.pi * f[None, None, :] * tau[:, :, None]), n_s, axis=2)
                wfs[:, s] = 200 * sig / sig.std() + 5 * rng.standard_normal(sig.shape)
            for interp in ("parabolic", "none"):
                tr = S.paper_track(wfs, r["xyz"], fs, r["t_rx0"], C_M_S, subs, gate_centre(r), GATE_LEN_S, MAX_LAG_S,
                                   interp, FOCUS_M, r["tx_vec"])
                err = (tr.d_m - d_use) * 1e6
                gain = [float(tr.d_m[:, k] @ d_use[:, k] / (d_use[:, k] @ d_use[:, k])) for k in range(3)]
                say("    %-5s %dx%-2d %-9s: rms error x %7.1f y %7.1f z %7.1f um, gain x y z %s, min rho %.3f"
                    % (lab, n_sub, n_el, interp, *np.sqrt((err ** 2).mean(0)),
                       np.round(gain, 3), tr.rho.min()))


def estimator_gain(r: dict) -> None:
    """Gain of the shift estimator on real signals: every 50th still-phase line of the 4 x 7
    sub-apertures is delayed by a known fraction of a sample (Fourier shift of the kept record)
    and compared with itself. Noise is delayed with the signal, so this isolates the estimator
    (gate truncation, parabola, spectrum of the real line), not the noise.

    :param r: run
    """
    rf = r["rf"]["reference"][::50][:, r["line_of"][(4, 7)]].astype(np.float64)          # (20, 4, n_keep)
    n = rf.shape[2]
    f = np.fft.rfftfreq(n)
    say("    shift estimator on real still-phase lines given a known delay (estimate / truth, median of 20 lines, per sub-aperture):")
    for lab, end in (("default gate", GATE_END_S), ("prefocal gate", PREFOCAL_END_S)):
        i0 = int(round((gate_centre(r, end) - GATE_LEN_S / 2 - r["t_rx0"]) * r["fs"])) - KEEP_FROM
        for d in (0.1, 0.5, 1.0, 2.5):
            y = np.fft.irfft(np.fft.rfft(rf, axis=2) * np.exp(-2j * np.pi * f * d)[None, None], n, axis=2)
            est = np.array([S.paper_time_shifts(np.stack([rf[k], y[k]]), i0, int(round(GATE_LEN_S * r["fs"])),
                                                int(round(MAX_LAG_S * r["fs"])), "parabolic")[0][1] for k in range(len(rf))])
            say("      %-13s delay %.1f samples: %s" % (lab, d, np.round(np.median(est, axis=0) / d, 2)))


# ---- sensitivity matrix against the logged motion ------------------------------------------------
def all_shifts(r: dict, cfgs: tuple = ((12, 7), (8, 7), (4, 1), (4, 3), (4, 13), (4, 19))) -> tuple:
    """Successive-pulse time shifts of every sub-aperture of several configurations (default gate).

    :param r: run
    :param cfgs: (n_sub, n_el) list
    :returns: (tau (n-1, n_line) s, rho (n-1, n_line), beam axes (n_line, 3))
    """
    taus, rhos, axes = [], [], []
    for cfg in cfgs:
        _, tr, _ = run_track(r, "test", *cfg)
        taus.append(tr.tau_s[1:])
        rhos.append(tr.rho[1:])
        axes.append(S.paper_sensitivity(r["xyz"], r["subs"][cfg], C_M_S, FOCUS_M, r["tx_vec"])[2])
    return np.hstack(taus), np.hstack(rhos), np.vstack(axes)


def sensitivity_check(r: dict) -> None:
    """Does tau_i = (a_tx + a_i) . d / c hold on the data? For each of 44 sub-apertures (six
    configurations) fit tau_i = s_i . (logged step) by least squares over the pulses with
    correlation above 0.9, in the two directions the breathing loop excites (major axis, mostly
    y; minor axis, mostly z; the plane normal is not excited). Then fit the 44 fitted
    coefficients as (c s_i . e) = g . a_i + k: g is the motion direction as the RECEIVE axes see
    it (the model says g = e, the logged direction) and k the transmit term (model: a_tx . e).
    The fit is repeated by logged step size. No lag is applied to the arm log.

    :param r: exp2 run
    """
    tau, rho, axes = all_shifts(r)
    step = np.diff(arm_at(r, r["t"]["test"]), axis=0)                                  # (n-1, 3) m
    e = [np.array(r["meta"][k]) / np.linalg.norm(r["meta"][k]) for k in ("semi_major_m", "semi_minor_m")]
    P = np.column_stack([step @ e[0], step @ e[1]])                                      # (n-1, 2)
    sp = np.linalg.norm(step, axis=1)
    G = np.column_stack([axes, np.ones(len(axes))])
    say("    sensitivity check, %d sub-apertures; model: receive-axis term = logged direction, transmit term = a_tx . direction" % len(axes))
    for k, nm in enumerate(("major axis", "minor axis")):
        say("      %s: logged direction %s, model transmit term %+.2f" % (nm, np.round(e[k], 2), r["tx_vec"] @ e[k]))
        for lo, hi in ((20e-6, 1.0), (20e-6, 60e-6), (60e-6, 120e-6), (120e-6, 200e-6), (200e-6, 400e-6)):
            m = (sp >= lo) & (sp < hi)
            fit = np.array([np.linalg.lstsq(P[m & (rho[:, i] > 0.9)], tau[m & (rho[:, i] > 0.9), i], rcond=None)[0] for i in range(tau.shape[1])]) * C_M_S
            sol = np.linalg.lstsq(G, fit[:, k], rcond=None)[0]
            say("        logged step %3.0f-%-4s um (%4d pulses): receive-axis term %s, transmit term %+.2f"
                % (lo * 1e6, "%.0f" % (hi * 1e6) if hi < 1 else "max", m.sum(), np.round(sol[:3], 2), sol[3]))
    _, tr, _ = run_track(r, "test", 4, 7)
    say("      4x7 rows, ns per mm along [major, minor]: fitted (all steps > 20 um, rho > 0.9) | model (a_tx + a_i)/c | papers' 2 a_i/c")
    A0 = S.paper_sensitivity(r["xyz"], r["subs"][(4, 7)], C_M_S, FOCUS_M, None)[0]
    for i in range(4):
        m = (sp >= 20e-6) & (tr.rho[1:, i] > 0.9)
        fit = np.linalg.lstsq(P[m], tr.tau_s[1:, i][m], rcond=None)[0] * 1e6
        say("        sub-aperture %d: [%6.0f %6.0f] | [%6.0f %6.0f] | [%6.0f %6.0f]"
            % (i, *fit, tr.A_s_m[i] @ e[0] * 1e6, tr.A_s_m[i] @ e[1] * 1e6, A0[i] @ e[0] * 1e6, A0[i] @ e[1] * 1e6))


# ---- lag between the pulse time base and the arm log -----------------------------------------------
def best_lag(y: np.ndarray, X: np.ndarray, use_abs: bool = False) -> tuple:
    """Lag at which the correlation between ``y`` and the rows of ``X`` peaks, with a parabolic
    refinement on LAG_GRID_S; whole series and N_BLOCK equal blocks.

    :param y: observed series, (n,)
    :param X: logged series read at t + lag for every lag of LAG_GRID_S, (n_lag, n)
    :param use_abs: maximise |correlation| (for an axis whose sign may be reversed)
    :returns: (lag whole (s), correlation at it, mean of block lags (s), standard error of the
        block lags (s), number of blocks whose maximum is inside the grid)
    """
    def one(sl: slice) -> tuple:
        yy = y[sl] - y[sl].mean()
        xx = X[:, sl] - X[:, sl].mean(1, keepdims=True)
        cc = xx @ yy / (np.linalg.norm(xx, axis=1) * np.linalg.norm(yy) + 1e-30)
        obj = np.abs(cc) if use_abs else cc
        j = int(np.argmax(obj))
        if not 0 < j < len(obj) - 1:
            return np.nan, cc[j]
        den = obj[j - 1] - 2 * obj[j] + obj[j + 1]
        return LAG_GRID_S[j] + (0.5 * (obj[j - 1] - obj[j + 1]) / den if den < 0 else 0.0) * (LAG_GRID_S[1] - LAG_GRID_S[0]), cc[j]

    whole, pk = one(slice(None))
    edges = np.linspace(0, len(y), N_BLOCK + 1).astype(int)
    per = np.array([one(slice(a, b))[0] for a, b in zip(edges[:-1], edges[1:])])
    n_ok = int(np.isfinite(per).sum())
    if n_ok < 2:
        return whole, pk, np.nan, np.nan, n_ok
    return whole, pk, float(np.nanmean(per)), float(np.nanstd(per, ddof=1) / np.sqrt(n_ok)), n_ok


def lag_report(r: dict) -> None:
    """Measure the lag L in: arm-clock time of a pulse = (host_t_after + board_t) + L, by shifting
    the arm log against quantities from the 4 x 7, 100 Hz, parabolic-peak, default-gate track:

      per axis   estimated step along the axis against the logged step along it (|correlation|
                 maximised, since an axis can come out sign-reversed);
      speed      RMS over sub-apertures of the per-pulse time shift against the logged speed
                 (exp3: logged tilt rate), which needs no sensitivity model;
      decorr.    1 - mean correlation coefficient between successive pulses against the logged
                 speed squared (exp3: tilt rate squared); uses no time-shift estimate at all.

    Uncertainty = standard error over N_BLOCK equal blocks of the phase.

    :param r: run
    """
    t, tr, _ = run_track(r, "test", 4, 7)
    cone = r["meta"]["kind"] != "resp"
    P = np.stack([np.diff(arm_at(r, t + L), axis=0) for L in LAG_GRID_S])                 # (n_lag, n-1, 3)
    mot = np.linalg.norm(np.stack([np.diff(arm_at(r, t + L, "rv_arm"), axis=0) for L in LAG_GRID_S]), axis=2) if cone \
        else np.linalg.norm(P, axis=2)                                                    # (n_lag, n-1)
    say("    lag L, arm-clock time of a pulse = (host_t_after + board_t) + L; 4x7, 100 Hz, parabolic peak, default gate; %d blocks" % N_BLOCK)
    fmt = "      %-34s whole phase %+7.1f ms (correlation %+.2f); blocks %+7.1f +- %4.1f ms (%d of %d inside the +-200 ms grid)"
    for k in range(3):
        say(fmt % ("%s step vs logged %s step:" % (AX[k], AX[k]), *np.multiply(best_lag(tr.step_m[1:, k], P[:, :, k], True), (1e3, 1, 1e3, 1e3, 1)), N_BLOCK))
    say(fmt % ("shift magnitude vs logged %s:" % ("tilt rate" if cone else "speed"),
               *np.multiply(best_lag(np.sqrt((tr.tau_s[1:] ** 2).mean(1)), mot), (1e3, 1, 1e3, 1e3, 1)), N_BLOCK))
    say(fmt % ("decorrelation vs logged %s^2:" % ("tilt rate" if cone else "speed"),
               *np.multiply(best_lag(1.0 - tr.rho[1:].mean(1), mot ** 2), (1e3, 1, 1e3, 1e3, 1)), N_BLOCK))


# ---- (b) tracks --------------------------------------------------------------------------------
def predicted_point(r: dict, t: np.ndarray, q_m: np.ndarray) -> np.ndarray:
    """Logged position of a phantom point that sits at ``q_m`` from the fiducial at home:
    fiducial translation plus the small rotation rotvec x q.

    :param r: run
    :param t: (n,) s, host clock
    :param q_m: (3,) m, array frame
    :returns: (n, 3) m
    """
    return arm_at(r, t) + np.cross(arm_at(r, t, "rv_arm"), q_m[None, :])


def rest_mask(r: dict, t: np.ndarray) -> np.ndarray:
    """Pulses at which the logged arm is at home and still (exp2 dwells).

    :param r: run
    :param t: (n,) s
    :returns: (n,) bool
    """
    p = arm_at(r, t)
    v = np.linalg.norm(np.gradient(p, t, axis=0), axis=1)
    return (np.linalg.norm(p, axis=1) < REST_UM * 1e-6) & (v < REST_V)


def track_report(r: dict) -> dict:
    """Run every TRACK_CFGS configuration on the test phase and on the still phase; print the
    numbers of (b). The logged motion is read at the pulse times as they are (no lag).

    :param r: run
    :returns: {label: (t, PaperTrack, logged displacement since the first pulse (n, 3), idx)}
    """
    out = {}
    cone = r["meta"]["kind"] != "resp"
    q = np.array([0.0, 0.0, -gate_depth_m(r)]) if cone else np.zeros(3)
    say("    logged truth: %s" % ("gate-centre point = fiducial + tilt x (0, 0, -%.1f mm); range x y z %s um"
                                  % (-q[2] * 1e3, np.round(np.ptp(predicted_point(r, r["t"]["test"], q), axis=0) * 1e6).astype(int)) if cone else "fiducial"))
    say("    %-18s %-22s %-26s %-28s %-21s %-9s %s" % ("config", "rms error x y z (mm)", "first breath rms (mm)" if not cone else "first 10 s rms (mm)",
                                                       "error at the end x y z (mm)", "lost (|err| > 1 mm)", "mean rho", "rho<0.9"))
    for label, n_sub, n_el, stride, interp, g_end, g_len in TRACK_CFGS:
        t, tr, idx = run_track(r, "test", n_sub, n_el, stride, interp, g_end, g_len)
        truth = predicted_point(r, t, q)
        truth = truth - truth[0]
        err = tr.d_m - truth
        lost = np.flatnonzero(np.linalg.norm(err, axis=1) > LOST_M)
        lost_s = "%.2f s (pulse %d)" % (t[lost[0]] - t[0], idx[lost[0]]) if len(lost) else "never"
        first = (t - t[0]) < (r["meta"]["breaths"][0]["end_s"] if not cone else 10.0)
        say("    %-18s %-22s %-26s %-28s %-21s %-9.3f %.1f %%" % (label, np.round(np.sqrt((err ** 2).mean(0)) * 1e3, 2), np.round(np.sqrt((err[first] ** 2).mean(0)) * 1e3, 2),
                                                                np.round(err[-1] * 1e3, 2), lost_s, tr.rho[1:].mean(), 100 * (tr.rho[1:] < 0.9).mean()))
        out[label] = (t, tr, truth, idx)
    if not cone:
        t, tr, truth, _ = out["4x7"]
        st_log = np.diff(truth, axis=0)
        slope = [float(tr.step_m[1:, k] @ st_log[:, k] / (st_log[:, k] @ st_log[:, k])) for k in range(3)]
        say("    4x7: least-squares slope of the estimated step on the logged step, per axis x y z: %s (1 = correct, negative = reversed)" % np.round(slope, 2))
        dist = np.linalg.norm(truth, axis=1)
        peaks = [i for i in range(1, len(dist) - 1) if dist[i] > 2e-3 and dist[i] == dist[max(0, i - 150):i + 150].max()]
        say("    4x7: displacement from the last pulse at home (logged distance < 0.1 mm) to each far end of the loop (mm)")
        for n, i in enumerate(peaks):
            i_home = int(np.flatnonzero(dist[:i] < 0.1e-3)[-1])
            say("      far end %2d at %5.2f s: estimate %-22s logged %s"
                % (n + 1, t[i] - t[0], np.round((tr.d_m[i] - tr.d_m[i_home]) * 1e3, 2), np.round((truth[i] - truth[i_home]) * 1e3, 2)))
    say("    noise at rest: 10 s still phase (per-pulse step; accumulated position)")
    say("    %-18s %-24s %-26s %-28s %-26s %s" % ("config", "step std x y z (um)", "non-slip steps (um)", "10 s position std (um)", "10 s end - start (um)",
                                                  "|step| rms on slip-affected / other steps (um)"))
    for label, n_sub, n_el, stride, interp, g_end, g_len in TRACK_CFGS:
        t, tr, idx = run_track(r, "reference", n_sub, n_el, stride, interp, g_end, g_len)
        st = tr.step_m[1:] * 1e6
        sl = r["slip"]["reference"]
        slip = np.array([sl[a + 1:b + 1].any() for a, b in zip(idx[:-1], idx[1:])]) | sl[idx[:-1]] if stride > 1 else sl[idx][1:] | sl[idx][:-1]
        sn = np.linalg.norm(st, axis=1)
        say("    %-18s %-24s %-26s %-28s %-26s %.1f / %.1f (%d of %d steps)"
            % (label, np.round(st.std(0), 1), np.round(st[~slip].std(0), 1) if (~slip).sum() > 2 else "-", np.round(tr.d_m.std(0) * 1e6, 1), np.round(tr.d_m[-1] * 1e6, 1),
               np.sqrt((sn[slip] ** 2).mean()) if slip.any() else np.nan, np.sqrt((sn[~slip] ** 2).mean()) if (~slip).any() else np.nan, slip.sum(), len(slip)))
        out[label + " still"] = (t, tr, np.zeros_like(tr.d_m), idx)
    n_b = [int((r["board"][s] == SLIP_BOARD).sum()) for s in r["subs"][(4, 7)]]
    say("    4x7 sub-apertures hold %s channels of board %d" % (n_b, SLIP_BOARD))
    if not cone:
        t, tr, truth, _ = out["4x7"]
        m = rest_mask(r, t)
        m[0] = False
        say("    4x7 during the dwells at home in the motion phase (%d pulses): step std x y z %s um, mean rho %.4f (still phase %.4f)"
            % (m.sum(), np.round(tr.step_m[m].std(0) * 1e6, 1), tr.rho[m].mean(), out["4x7 still"][1].rho[1:].mean()))
    return out


def fig_track(r: dict, res: dict, label: str, zoom_s: tuple | None = None) -> plt.Figure:
    """Estimated track and logged motion per axis, the error, and the correlation coefficients.

    :param r: run
    :param res: from track_report
    :param label: configuration label
    :param zoom_s: (t0, t1) s since the first pulse, or None for the whole phase
    :returns: the figure
    """
    t, tr, truth, _ = res[label]
    tt = t - t[0]
    m = np.ones(len(tt), bool) if zoom_s is None else (tt >= zoom_s[0]) & (tt <= zoom_s[1])
    fig, ax = plt.subplots(5, 1, figsize=(15, 13), sharex=True, gridspec_kw=dict(height_ratios=(1, 1, 1, 0.8, 0.8)))
    for k in range(3):
        ax[k].plot(tt[m], truth[m, k] * 1e3, color="k", lw=1.0, label="logged arm")
        ax[k].plot(tt[m], tr.d_m[m, k] * 1e3, color="C%d" % k, lw=0.9, label="speckle estimate")
        ax[k].set_ylabel("array %s (mm)" % AX[k])
        ax[k].legend(fontsize=8, loc="upper right", ncol=2)
    for k in range(3):
        ax[3].plot(tt[m], (tr.d_m[m, k] - truth[m, k]) * 1e3, color="C%d" % k, lw=0.8, label=AX[k])
    ax[3].set_ylabel("estimate - logged (mm)")
    ax[3].legend(fontsize=8, loc="upper right", ncol=3)
    for i in range(tr.rho.shape[1]):
        ax[4].plot(tt[m], tr.rho[m, i], lw=0.5, label="sub-aperture %d" % i if tr.rho.shape[1] <= 4 else None)
    ax[4].axhline(0.9, color="k", lw=0.6, ls="--")
    ax[4].set_ylabel("correlation coefficient\n(vs previous pulse)")
    ax[4].set_ylim(min(0.0, float(tr.rho[m].min())), 1.02)
    if tr.rho.shape[1] <= 4:
        ax[4].legend(fontsize=8, loc="lower right", ncol=4)
    ax[4].set_xlabel("time since the first pulse of the motion phase (s)")
    fig.suptitle("%s, %s: paper-faithful speckle track vs logged arm motion (no lag applied)" % (r["name"], label), fontsize=11)
    fig.tight_layout()
    return fig


def fig_configs(r: dict, res: dict) -> plt.Figure:
    """Error norm over time for every configuration, log scale.

    :param r: run
    :param res: from track_report
    :returns: the figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(15, 5.5))
    for j, (label, *_rest) in enumerate(TRACK_CFGS):
        t, tr, truth, _ = res[label]
        ax.semilogy(t - t[0], np.linalg.norm(tr.d_m - truth, axis=1) * 1e3 + 1e-4, lw=0.8, color="C%d" % j, label=label)
    ax.axhline(LOST_M * 1e3, color="k", lw=0.6, ls="--")
    ax.set_xlabel("time since the first pulse of the motion phase (s)")
    ax.set_ylabel("|estimate - logged| (mm)")
    ax.legend(fontsize=8, ncol=5, loc="lower right")
    ax.set_title("%s: track error by configuration (dashed: 1 mm = lost)" % r["name"], fontsize=11)
    fig.tight_layout()
    return fig


def fig_rest(r: dict, res: dict) -> plt.Figure:
    """Accumulated estimate over the 10 s still phase for every configuration.

    :param r: run
    :param res: from track_report
    :returns: the figure
    """
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for j, (label, *_rest) in enumerate(TRACK_CFGS):
        t, tr, _, _ = res[label + " still"]
        for k in range(3):
            ax[k].plot(t - t[0], tr.d_m[:, k] * 1e6, lw=0.8, color="C%d" % j, label=label)
    for k in range(3):
        ax[k].set_ylabel("array %s (um)" % AX[k])
    ax[0].legend(fontsize=8, ncol=5, loc="upper left")
    ax[2].set_xlabel("time in the still phase (s)")
    fig.suptitle("%s: accumulated estimate with the arm at rest" % r["name"], fontsize=11)
    fig.tight_layout()
    return fig


# ---- (c) decorrelation -----------------------------------------------------------------------------
def rho_vs_first(rf: np.ndarray, i0: int, n_win: int, lags: tuple) -> np.ndarray:
    """Correlation coefficient of every pulse against the first, by the same gated
    cross-correlation as speckle.paper_time_shifts, maximised over a lag range.

    :param rf: (n_pls, n_sub, n_sample) beamformed RF
    :param i0: gate start, samples
    :param n_win: gate length, samples
    :param lags: (first, last) lag, samples
    :returns: (n_pls, n_sub)
    """
    g = rf[:, :, i0:i0 + n_win].astype(np.float64)
    g -= g.mean(axis=2, keepdims=True)
    g /= np.linalg.norm(g, axis=2, keepdims=True) + 1e-30
    a = g[0]                                                                             # (n_sub, n_win)
    rho = np.full(g.shape[:2], -1.0)
    for m in range(lags[0], lags[1] + 1):
        c = (a[None, :, :n_win - m] * g[:, :, m:]).sum(2) if m >= 0 else (a[None, :, -m:] * g[:, :, :n_win + m]).sum(2)
        rho = np.maximum(rho, c)
    return rho


def decorrelation(r: dict) -> dict:
    """Correlation coefficient of every motion-phase pulse against the first one (home), per
    sub-aperture size, against the logged distance from home; default gate, lags DECOR_LAGS.
    Also the correlation between successive pulses against the logged step (the quantity the
    tracker depends on). No lag applied to the arm log.

    :param r: exp2 run
    :returns: {n_el: (distance (n,) m, rho vs home (n, 4), bin edges, median per bin)}
    """
    t = r["t"]["test"]
    p = arm_at(r, t)
    dist = np.linalg.norm(p - p[0], axis=1)
    n_win = int(round(GATE_LEN_S * r["fs"]))
    i0 = r["n_sample"] - n_win - KEEP_FROM
    edges = np.concatenate([np.arange(0.0, 1.0e-3, 0.1e-3), np.arange(1.0e-3, 6.01e-3, 0.25e-3)])
    out = {}
    say("    correlation with the home echo against logged distance from home (median over 4 sub-apertures and pulses; bins 0.1 mm to 1 mm, then 0.25 mm)")
    say("    %-5s %-9s %-9s %-18s %-18s %-18s %s" % ("n_el", "D (mm)", "-6 dB (mm)", "first bin < 0.9", "first bin < 0.7", "first bin < 0.5", "median rho at 0-0.1, 0.2-0.3, 0.5-0.6, 1-1.25, 2-2.25, 4-4.25 mm"))
    lam = C_M_S / C.F0_HZ
    dd = np.linalg.norm(r["xyz"][:, None] - r["xyz"][None], axis=2)
    np.fill_diagonal(dd, np.inf)
    pitch = float(np.median(dd.min(1)))
    for n_el in DECOR_NEL:
        rho = rho_vs_first(r["rf"]["test"][:, r["line_of"][(4, n_el)]], i0, n_win, DECOR_LAGS)
        med = np.array([np.median(rho[(dist >= a) & (dist < b)]) if ((dist >= a) & (dist < b)).any() else np.nan
                        for a, b in zip(edges[:-1], edges[1:])])
        below = lambda thr: next(("%.2f-%.2f mm" % (edges[j] * 1e3, edges[j + 1] * 1e3) for j in range(len(med)) if med[j] < thr), "none < 6 mm")
        D = np.mean([np.linalg.norm(r["xyz"][s][:, None] - r["xyz"][s][None], axis=2).max() + pitch for s in r["subs"][(4, n_el)]])
        say("    %-5d %-9.1f %-9.1f %-18s %-18s %-18s %s" % (n_el, D * 1e3, 1.41 * lam * C.ARRAY_RADIUS_M / D * 1e3, below(0.9), below(0.7), below(0.5),
                                                          np.round(med[[0, 2, 5, 10, 14, 22]], 2)))
        out[n_el] = (dist, rho, edges, med)
    say("    correlation between successive pulses against the logged step (median over 4 sub-apertures; bins of 50 um from 0 to 350 um)")
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    se = np.arange(0.0, 0.351e-3, 0.05e-3)
    for n_el in DECOR_NEL:
        _, tr, _ = run_track(r, "test", 4, n_el)
        med = [np.median(tr.rho[1:][(step >= a) & (step < b)]) if ((step >= a) & (step < b)).sum() > 20 else np.nan for a, b in zip(se[:-1], se[1:])]
        say("      n_el %-3d %s" % (n_el, np.round(med, 3)))
    return out


def fig_decorrelation(r: dict, dec: dict) -> plt.Figure:
    """Correlation with the home echo against logged distance from home, per sub-aperture size.

    :param r: run
    :param dec: from decorrelation
    :returns: the figure
    """
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for j, n_el in enumerate(DECOR_NEL):
        dist, rho, edges, med = dec[n_el]
        ax[0].plot(0.5 * (edges[:-1] + edges[1:]) * 1e3, med, "-o", ms=3, color="C%d" % j, label="%d elements" % n_el)
    ax[0].axhline(0.9, color="k", lw=0.6, ls="--")
    ax[0].set_xlabel("logged distance from home (mm)")
    ax[0].set_ylabel("correlation coefficient vs home echo (median)")
    ax[0].legend(fontsize=8)
    dist, rho, _, _ = dec[7]
    ax[1].plot(dist * 1e3, rho.mean(1), ".", ms=1.5, color="C2")
    ax[1].set_xlabel("logged distance from home (mm)")
    ax[1].set_ylabel("4 x 7: mean over sub-apertures, every pulse")
    fig.suptitle("%s: decorrelation against the home echo (gate %.1f us at the record end, lags %d..%+d samples)"
                 % (r["name"], GATE_LEN_S * 1e6, *DECOR_LAGS), fontsize=11)
    fig.tight_layout()
    return fig


def save(fig: plt.Figure, name: str) -> None:
    """Write a figure into FIG_DIR (file names all start with "speckle_").

    :param fig: figure
    :param name: file name
    """
    assert name.startswith("speckle_")
    fig.savefig(os.path.join(FIG_DIR, name), dpi=110)
    plt.close(fig)


def main() -> None:
    """Run the whole validation and write the figures and the text output."""
    os.makedirs(FIG_DIR, exist_ok=True)
    runs = {name: load_run(name) for name in RUNS}
    r0 = runs["exp2_142820"]
    say("geometry: %d stored channels, %d working (%d weak excluded: channel rows %s)"
        % (len(r0["xyz"]), r0["working"].sum(), (~r0["working"]).sum(), np.flatnonzero(~r0["working"]).tolist()))
    say("transmit vector a_tx (mean unit vector of the %d firing elements): %s, |a_tx| = %.3f" % (r0["n_fired"], np.round(r0["tx_vec"], 4), np.linalg.norm(r0["tx_vec"])))
    say("sound speed %.0f m/s; default gate %.2f us ending at the record end (centre %.1f us after the fire, %.1f mm in front of the fiducial); lag range +-%.1f us"
        % (C_M_S, GATE_LEN_S * 1e6, gate_centre(r0) * 1e6, gate_depth_m(r0) * 1e3, MAX_LAG_S * 1e6))
    say("sub-aperture layouts (cond and noise gain are for the rows used here, a_tx + a_i; in brackets the papers' pulse-echo rows 2 a_i)")
    for cfg in BEAM_CFGS:
        A, _, axes = S.paper_sensitivity(r0["xyz"], r0["subs"][cfg], C_M_S, FOCUS_M, r0["tx_vec"])
        A0 = S.paper_sensitivity(r0["xyz"], r0["subs"][cfg], C_M_S, FOCUS_M, None)[0]
        g = np.sqrt(np.diag(np.linalg.inv((A * C_M_S).T @ (A * C_M_S))))
        g0 = np.sqrt(np.diag(np.linalg.inv((A0 * C_M_S).T @ (A0 * C_M_S))))
        pair = np.degrees(np.arccos(np.clip(axes @ axes.T, -1, 1)))[np.triu_indices(len(axes), 1)]
        say("  %2d x %-2d: angles between axes %.0f-%.0f deg; cond(A) %.1f [%.1f]; position noise per unit c*sigma_tau x y z %s [%s]; sub-apertures with board-%d channels: %d"
            % (cfg[0], cfg[1], pair.min(), pair.max(), np.linalg.cond(A), np.linalg.cond(A0), np.round(g, 2), np.round(g0, 2), SLIP_BOARD,
               sum(bool((r0["board"][s] == SLIP_BOARD).any()) for s in r0["subs"][cfg])))
    synthetic_check(r0)
    estimator_gain(r0)
    for name, r in runs.items():
        say("\n==== %s (%s, %d motion pulses, slip pulses flagged: still %.1f %%, motion %.1f %%) ===="
            % (name, r["meta"]["kind"], len(r["t"]["test"]), 100 * r["slip"]["reference"].mean(), 100 * r["slip"]["test"].mean()))
        lag_report(r)
        if name not in FULL_RUNS:
            continue
        if r["meta"]["kind"] == "resp":
            sensitivity_check(r)
        res = track_report(r)
        save(fig_track(r, res, "4x7"), "speckle_%s_track_4x7.png" % name)
        save(fig_track(r, res, "4x7", (0.0, 12.0)), "speckle_%s_track_4x7_zoom.png" % name)
        save(fig_track(r, res, "4x7 at 10 Hz"), "speckle_%s_track_4x7_10hz.png" % name)
        save(fig_track(r, res, "12x7"), "speckle_%s_track_12x7.png" % name)
        save(fig_configs(r, res), "speckle_%s_error_by_config.png" % name)
        save(fig_rest(r, res), "speckle_%s_rest.png" % name)
        if r["meta"]["kind"] == "resp":
            say("  (c) decorrelation")
            save(fig_decorrelation(r, decorrelation(r)), "speckle_%s_decorrelation.png" % name)
    with open(OUT_TXT, "w") as fh:
        fh.write("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
