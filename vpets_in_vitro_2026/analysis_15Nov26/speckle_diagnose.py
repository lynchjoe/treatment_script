"""Why are the lateral estimates of the paper-faithful speckle tracker wrong on the 15 Nov 2026 exp2
runs? Four bounded checks; the estimator (common/speckle.py, paper_* functions) is not changed.

  1. Locate the bright reflector with no sensitivity model: per working channel, the arrival time
     of the bright echo relative to the still phase (template = that channel's still-phase echo
     onset, followed pulse to pulse within +-TRACK_HALF samples of its previous lag), then least
     squares for the reflector position from the element geometry:
         c * dt_e = |p - x_e| - |x_e| + k
     with k a free common term per pulse. The transmit leg is the same for every channel (one
     transmit per pulse), so it is entirely inside k and needs no model; that is fit "free k".
     Fit "k = a_tx . p" instead ties k to the transmit model of the tracker (3 unknowns).
  2. Leak check on the 4 x 7 track: regress the estimated lateral steps on logged y AND logged z
     steps together. The loop moves x and y in a fixed ratio (x = 0.267 y, both breath axes), so
     logged x and y cannot be separated; y and z are 30 degrees out of phase and can.
  3. Per sub-aperture of 4 x 7: regress the measured time shift on the logged step along
     h = (0.258, 0.966, 0) (the lateral direction of the loop) and along z, against the model row.
  4. Track speckle in front of the bright echo, 4 x 7: gate on a point 10 or 20 mm in front of
     the focus, (a) on each sub-aperture's own axis (the beam to the focus already passes through
     it, so only the gate moves), (b) one common point on the array axis, beamformed to THAT point
     (Pernot 2004 tracks 10 mm in front of the geometric focus).

T7 is read-only. Output: speckle_diagnose_output.txt, figures/speckle/speckle_diag_*.png.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/speckle_diagnose.py
"""
import os
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common import array_io, config as C, speckle as S   # noqa: E402
import speckle_validate as V                              # noqa: E402

OUT_TXT     = os.path.join(HERE, "speckle_diagnose_output.txt")
RUN         = "exp2_142820"
N_LOCATE    = 2400                                  # motion-phase pulses used for the reflector location (~5.5 breaths)
TMPL        = (384, 398)                            # record samples of the per-channel template (196.8-199.6 us; echo onset 197.6 us)
TRACK_HALF  = 3                                     # samples, lag search half-range about the previous lag (half a period = 3.3)
RHO_OK      = 0.8                                   # channel used in the position fit while its template correlation stays above this
N_CH_MIN    = 60                                    # pulses with fewer usable channels are not located
RES_MAX_M   = 0.30e-3                               # m, located pulses with larger fit residual RMS are flagged as not followed
FRONT_M     = (0.010, 0.020)                        # m, track points in front of the focus
LAGS_S      = np.arange(-0.150, 0.1501, 0.005)      # s, lags tried in the regressions
H_LAT       = np.array([0.2577, 0.9662, 0.0])       # lateral direction of the loop (x = 0.267 y)
HOME_M      = 0.1e-3                                # m, logged arm counted as at home within this (per-channel lags reset there)

_lines: list = []


def say(*a) -> None:
    """Print and keep the line for the output file.

    :param a: values, joined by spaces
    """
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


def ols(X: np.ndarray, y: np.ndarray) -> tuple:
    """Least squares without intercept.

    :param X: (n, k) regressors
    :param y: (n,)
    :returns: (coefficients (k,), fraction of the sum of squares of y explained)
    """
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, 1.0 - float(((y - X @ b) ** 2).sum() / (y ** 2).sum())


# ---- 1. reflector location ---------------------------------------------------------------------
def channel_lags(r: dict, home: np.ndarray) -> tuple:
    """Arrival-time change of the bright echo on every working channel, pulse by pulse. The lag
    of every channel is put back to zero on pulses where the logged arm is at home, so each
    breath is followed afresh.

    :param r: run (speckle_validate.load_run)
    :param home: (N_LOCATE,) bool, logged arm within HOME_M of home
    :returns: (lag (n, n_ch) samples, negative = earlier; correlation with the template (n, n_ch);
        positions of the working channels (n_ch, 3) m)
    """
    ok = np.flatnonzero(r["working"])
    with h5py.File(V.RUNS[r["name"]], "r") as f:
        still = f["phases/reference/wfs/interrogation"][:300][:, ok].astype(np.float64).mean(axis=0)   # (n_ch, n_sample)
        d = f["phases/test/wfs/interrogation"]
        a, b = TMPL
        tm = still[:, a:b] - still[:, a:b].mean(axis=1, keepdims=True)
        tm /= np.linalg.norm(tm, axis=1, keepdims=True)
        n_t = b - a
        lag = np.zeros((N_LOCATE, len(ok)))
        rho = np.zeros((N_LOCATE, len(ok)))
        prev = np.zeros(len(ok), int)
        rows = np.arange(len(ok))
        for i0 in range(0, N_LOCATE, V.CHUNK):
            w = d[i0:min(i0 + V.CHUNK, N_LOCATE)][:, ok].astype(np.float64)              # (chunk, n_ch, n_sample)
            for j in range(len(w)):
                if home[i0 + j]:
                    prev[:] = 0
                cc = np.full((len(ok), 2 * TRACK_HALF + 1), -2.0)
                for q, dm in enumerate(range(-TRACK_HALF, TRACK_HALF + 1)):
                    m = prev + dm
                    good = (a + m >= 0) & (b + m <= w.shape[2])
                    idx = (a + m[good])[:, None] + np.arange(n_t)[None, :]
                    seg = w[j][rows[good][:, None], idx]
                    seg = seg - seg.mean(axis=1, keepdims=True)
                    cc[good, q] = (seg * tm[good]).sum(axis=1) / (np.linalg.norm(seg, axis=1) + 1e-30)
                q = cc.argmax(axis=1)
                pk = cc[rows, q]
                frac = np.zeros(len(ok))
                inner = (q > 0) & (q < 2 * TRACK_HALF)
                ym, yp = cc[rows, np.clip(q - 1, 0, 2 * TRACK_HALF)], cc[rows, np.clip(q + 1, 0, 2 * TRACK_HALF)]
                den = ym - 2 * pk + yp
                g = inner & (den < 0) & (ym > -1.5) & (yp > -1.5)
                frac[g] = 0.5 * (ym[g] - yp[g]) / den[g]
                prev = prev + q - TRACK_HALF
                lag[i0 + j], rho[i0 + j] = prev + frac, pk
    return lag, rho, r["xyz"][ok]


def alive_mask(rho: np.ndarray, home: np.ndarray) -> np.ndarray:
    """Channels whose template correlation has stayed above RHO_OK on every pulse since the arm
    was last at home (a channel that dropped out may have slipped a cycle, so it stays out until
    the next visit home).

    :param rho: (n, n_ch)
    :param home: (n,) bool
    :returns: (n, n_ch) bool
    """
    alive = np.empty(rho.shape, bool)
    cur = np.ones(rho.shape[1], bool)
    for i in range(len(rho)):
        cur = (rho[i] > RHO_OK) if home[i] else cur & (rho[i] > RHO_OK)
        alive[i] = cur
    return alive


def locate(lag: np.ndarray, alive: np.ndarray, xyz: np.ndarray, fs: float, a_tx: np.ndarray | None) -> tuple:
    """Reflector position per pulse from the per-channel arrival-time changes.

    :param lag: (n, n_ch) samples
    :param alive: (n, n_ch) bool, channels to use (alive_mask)
    :param xyz: (n_ch, 3) m
    :param fs: sampling rate, Hz
    :param a_tx: None = free common term k; else k = a_tx . p
    :returns: (p (n, 3) m, k (n,) m, usable channel count (n,), residual RMS (n,) m)
    """
    n = len(lag)
    R = np.linalg.norm(xyz, axis=1)
    p_out, k_out, res = np.full((n, 3), np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        m = alive[i]
        if m.sum() < N_CH_MIN:
            continue
        y = lag[i, m] / fs * V.C_M_S                                                     # (n_use,) m
        p, k = np.zeros(3), 0.0
        for _ in range(6):
            v = p[None, :] - xyz[m]
            rng = np.linalg.norm(v, axis=1)
            f0 = rng - R[m] + (k if a_tx is None else a_tx @ p)
            J = v / rng[:, None] + (0.0 if a_tx is None else a_tx[None, :])
            if a_tx is None:
                J = np.column_stack([J, np.ones(m.sum())])
            dx = np.linalg.lstsq(J, y - f0, rcond=None)[0]
            p = p + dx[:3]
            k = k + (dx[3] if a_tx is None else 0.0)
        v = p[None, :] - xyz[m]
        f0 = np.linalg.norm(v, axis=1) - R[m] + (k if a_tx is None else a_tx @ p)
        p_out[i], k_out[i], res[i] = p, (k if a_tx is None else a_tx @ p), np.sqrt(((y - f0) ** 2).mean())
    return p_out, k_out, alive.sum(axis=1), res


def item1(r: dict) -> None:
    """Reflector location against the logged arm position; numbers and a figure.

    :param r: run
    """
    say("\n1. Bright reflector located from per-channel arrival times (%s, first %d motion pulses, %d working channels)" % (r["name"], N_LOCATE, r["working"].sum()))
    t = r["t"]["test"][:N_LOCATE]
    logged = V.arm_at(r, t)
    logged = logged - logged[0]
    home = np.linalg.norm(logged, axis=1) < HOME_M
    lag, rho, xyz = channel_lags(r, home)
    alive = alive_mask(rho, home)
    fig, ax = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    for nm, a_tx, col in (("free k", None, "C0"), ("k = a_tx . p", r["tx_vec"], "C1")):
        p, k, n_use, res = locate(lag, alive, xyz, r["fs"], a_tx)
        ok = np.isfinite(p[:, 0]) & (res < RES_MAX_M)
        say("   fit '%s': located on %d of %d pulses (>= %d channels above rho %.1f and residual < %.2f mm)" % (nm, ok.sum(), len(t), N_CH_MIN, RHO_OK, RES_MAX_M * 1e3))
        dist = np.linalg.norm(logged, axis=1)
        say("     furthest logged displacement still located: |d| %.2f mm (x %.2f, y %.2f, z %.2f mm at that pulse); median channels used %d"
            % (dist[ok].max() * 1e3, *(logged[ok][dist[ok].argmax()] * 1e3), np.median(n_use[ok])))
        for lo, hi in ((0.0, 0.5e-3), (0.5e-3, 1.5e-3), (1.5e-3, 4e-3), (4e-3, 1.0)):
            m = ok & (dist >= lo) & (dist < hi)
            if m.sum() < 20:
                say("     logged |d| %.1f-%.1f mm: %d pulses located" % (lo * 1e3, min(hi, 0.02) * 1e3, m.sum()))
                continue
            sl = [float(p[m, a] @ logged[m, a] / (logged[m, a] @ logged[m, a])) for a in range(3)]
            b_lat, r2 = ols(np.column_stack([logged[m] @ H_LAT, logged[m, 2]]), p[m] @ H_LAT)
            b_z, r2z = ols(np.column_stack([logged[m] @ H_LAT, logged[m, 2]]), p[m, 2])
            say("     logged |d| %.1f-%-4.1f mm (%4d pulses, residual rms %.3f mm): slope located/logged x %+.2f y %+.2f z %+.2f | located lateral = %+.2f x logged lateral %+.2f x logged z (R2 %.2f) | located z = %+.2f x lateral %+.2f x z (R2 %.2f)"
                % (lo * 1e3, min(hi, 0.02) * 1e3, m.sum(), np.sqrt((res[m] ** 2).mean()) * 1e3, *sl, *b_lat, r2, *b_z, r2z))
        if a_tx is None:
            m = ok & (dist > 0.3e-3)
            bk, r2k = ols(np.column_stack([logged[m] @ H_LAT, logged[m, 2]]), k[m])
            say("     common term k (the transmit leg, plus anything common): k = %+.2f x logged lateral %+.2f x logged z (R2 %.2f, %d pulses beyond 0.3 mm); transmit model predicts %+.2f, %+.2f"
                % (*bk, r2k, m.sum(), r["tx_vec"] @ H_LAT, r["tx_vec"][2]))
        for a in range(3):
            ax[a].plot(t[ok] - t[0], p[ok, a] * 1e3, ".", ms=2, color=col, label="located, %s" % nm)
        ax[3].plot(t - t[0], n_use, color=col, lw=0.8, label="channels used, %s" % nm)
    for a in range(3):
        ax[a].plot(t - t[0], logged[:, a] * 1e3, color="k", lw=0.9, label="logged arm")
        ax[a].set_ylabel("array %s (mm)" % "xyz"[a])
        ax[a].legend(fontsize=8, loc="upper right", ncol=3)
    ax[3].set_ylabel("channels with template\ncorrelation > %.1f" % RHO_OK)
    ax[3].set_xlabel("time since the first motion pulse (s)")
    ax[3].legend(fontsize=8)
    fig.suptitle("%s: bright reflector located from per-channel arrival times vs logged arm" % r["name"], fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(V.FIG_DIR, "speckle_diag_reflector_%s.png" % r["name"]), dpi=110)
    plt.close(fig)
    say("   template correlation: median over channels at logged |d| 0-0.2 / 0.5-1 / 1-2 / 2-4 / > 4 mm: %s"
        % np.round([np.median(rho[(dist >= a) & (dist < b)]) for a, b in ((0, 0.2e-3), (0.5e-3, 1e-3), (1e-3, 2e-3), (2e-3, 4e-3), (4e-3, 1))], 2))
    lost = alive.sum(axis=1) < N_CH_MIN
    starts = np.flatnonzero(lost[1:] & ~lost[:-1]) + 1
    say("   logged position (x, y, z mm) at which fewer than %d channels remain, each breath: %s"
        % (N_CH_MIN, "; ".join("(%.2f, %.2f, %.2f)" % tuple(logged[i] * 1e3) for i in starts)))


# ---- 2. leak check -----------------------------------------------------------------------------
def step_regressors(r: dict, t: np.ndarray, lag_s: float) -> np.ndarray:
    """Logged steps read at t + lag.

    :param r: run
    :param t: pulse times, (n,) s
    :param lag_s: s
    :returns: (n-1, 3) m
    """
    return np.diff(V.arm_at(r, t + lag_s), axis=0)


def item2(r: dict) -> None:
    """Is the estimated lateral motion explained by logged z rather than logged y?

    :param r: run
    """
    t, tr, _ = V.run_track(r, "test", 4, 7)
    say("\n2. Leak check, %s, 4x7 default gate: estimated step = a x logged y step + b x logged z step (steps, no intercept)" % r["name"])
    for nm, est in (("est y", tr.step_m[1:, 1]), ("est x", tr.step_m[1:, 0]), ("est z", tr.step_m[1:, 2])):
        best = max(LAGS_S, key=lambda L: ols(step_regressors(r, t, L)[:, 1:3], est)[1])
        for lab, L in (("no lag", 0.0), ("best lag %+.0f ms" % (best * 1e3), best)):
            d = step_regressors(r, t, L)
            (a, b), r2 = ols(d[:, 1:3], est)
            say("   %s, %-17s: a(y) %+.3f  b(z) %+.3f  R2 %.3f | y alone: %+.3f (R2 %.3f) | z alone: %+.3f (R2 %.3f)"
                % (nm, lab, a, b, r2, *[v for k in (1, 2) for v in (ols(d[:, k:k + 1], est)[0][0], ols(d[:, k:k + 1], est)[1])]))


# ---- 3. per-sub-aperture rows --------------------------------------------------------------------
def item3(r: dict, gate_end_s: float | None = None, label: str = "default gate") -> None:
    """Fitted sensitivity of each 4 x 7 sub-aperture to logged lateral (h) and z steps against the
    model row; and whether the two y-end (and the two x-end) sub-apertures differ as they must
    for a translating target.

    :param r: run
    :param gate_end_s: gate end (None = record end)
    :param label: printed name of the gate
    """
    t, tr, _ = V.run_track(r, "test", 4, 7, gate_end_s=gate_end_s)
    cen = np.array([r["xyz"][s].mean(0) for s in r["subs"][(4, 7)]]) * 1e3
    A0 = S.paper_sensitivity(r["xyz"], r["subs"][(4, 7)], V.C_M_S, V.FOCUS_M, None)[0]
    say("\n3. Per-sub-aperture time shift against logged steps, %s, 4x7, %s; units ns per mm; h = lateral direction of the loop (0.26, 0.97, 0)" % (r["name"], label))
    for lab, sel_lo in (("all steps > 20 um", 20e-6), ("steps > 150 um", 150e-6)):
        d = step_regressors(r, t, 0.0)
        X = np.column_stack([d @ H_LAT, d[:, 2]])
        fits = []
        for i in range(4):
            m = (np.linalg.norm(d, axis=1) > sel_lo) & (tr.rho[1:, i] > 0.9)
            b, r2 = ols(X[m], tr.tau_s[1:, i][m])
            fits.append(b * 1e6)
            say("   %-17s sub %d (centre x %+4.0f y %+4.0f mm): fitted [h %+5.0f, z %+5.0f] (R2 %.2f) | model a_tx+a_i [h %+5.0f, z %+5.0f] | receive only a_i [h %+5.0f, z %+5.0f]"
                % (lab, i, cen[i, 0], cen[i, 1], *(b * 1e6), r2, tr.A_s_m[i] @ H_LAT * 1e6, tr.A_s_m[i, 2] * 1e6, A0[i] @ H_LAT * 0.5e6, A0[i, 2] * 0.5e6))
        fits = np.array(fits)
        iy = np.argsort(cen[:, 1])
        ix = np.argsort(cen[:, 0])
        say("   %-17s difference (+y sub) - (-y sub): fitted h %+5.0f, z %+5.0f | model h %+5.0f, z %+5.0f"
            % (lab, *(fits[iy[-1]] - fits[iy[0]]), (tr.A_s_m[iy[-1]] - tr.A_s_m[iy[0]]) @ H_LAT * 1e6, (tr.A_s_m[iy[-1], 2] - tr.A_s_m[iy[0], 2]) * 1e6))
        say("   %-17s difference (+x sub) - (-x sub): fitted h %+5.0f, z %+5.0f | model h %+5.0f, z %+5.0f"
            % (lab, *(fits[ix[-1]] - fits[ix[0]]), (tr.A_s_m[ix[-1]] - tr.A_s_m[ix[0]]) @ H_LAT * 1e6, (tr.A_s_m[ix[-1], 2] - tr.A_s_m[ix[0], 2]) * 1e6))


# ---- 4. speckle in front of the focus --------------------------------------------------------------
def track_summary(r: dict, t: np.ndarray, tr: S.PaperTrack, label: str) -> None:
    """Slopes against the logged motion, joint (y, z) fit of the lateral estimates, RMS error.

    :param r: run
    :param t: pulse times, (n,) s
    :param tr: track
    :param label: printed name
    """
    truth = V.arm_at(r, t)
    truth = truth - truth[0]
    d = np.diff(truth, axis=0)
    sl = [float(tr.step_m[1:, a] @ d[:, a] / (d[:, a] @ d[:, a])) for a in range(3)]
    (ay, by), r2y = ols(d[:, 1:3], tr.step_m[1:, 1])
    err = tr.d_m - truth
    first = (t - t[0]) < r["meta"]["breaths"][0]["end_s"]
    say("   %-34s slope est/logged step x %+.2f y %+.2f z %+.2f | est y = %+.2f y %+.2f z (R2 %.2f) | rms error x y z %s mm, first breath %s mm | mean rho %.3f"
        % (label, *sl, ay, by, r2y, np.round(np.sqrt((err ** 2).mean(0)) * 1e3, 2), np.round(np.sqrt((err[first] ** 2).mean(0)) * 1e3, 2), tr.rho[1:].mean()))
    for nm, sgn in (("logged y negated", np.array([1.0, -1.0, 1.0])), ("logged x and y negated", np.array([-1.0, -1.0, 1.0]))):
        e2 = tr.d_m - truth * sgn
        dist = np.linalg.norm(truth, axis=1)
        far = [i for i in range(1, len(dist) - 1) if dist[i] > 2e-3 and dist[i] == dist[max(0, i - 150):i + 150].max()]
        homes = [int(np.flatnonzero(dist[:i] < 0.1e-3)[-1]) for i in far]
        exc = np.array([tr.d_m[i] - tr.d_m[h] for i, h in zip(far, homes)])                # estimated excursion home -> far end
        ref = np.array([(truth[i] - truth[h]) * sgn for i, h in zip(far, homes)])
        say("       against %-23s rms error x y z %s mm, first breath %s mm | home-to-far-end excursion, estimate / logged, median over %d breaths: x %+.2f y %+.2f z %+.2f; rms excursion error x y z %s mm"
            % (nm + ":", np.round(np.sqrt((e2 ** 2).mean(0)) * 1e3, 2), np.round(np.sqrt((e2[first] ** 2).mean(0)) * 1e3, 2), len(far),
               *np.median(exc / ref, axis=0), np.round(np.sqrt(((exc - ref) ** 2).mean(0)) * 1e3, 2)))


def item4(r: dict, common_point: bool) -> None:
    """4 x 7 on speckle in front of the bright echo.

    Gate timing: the echo of a point q starts, in record time, at the fiducial onset time
    (197.6 us) plus (a_tx . q + |q - x_c| - R) / c, x_c the sub-aperture centre; the 10.67 us gate
    is centred on that onset. (a) point on each sub-aperture's own axis: the existing beams to
    the focus are reused, each sub-aperture with its own gate. (b) one common point on the array
    axis: beams re-formed to that point from the channel records, one gate per sub-aperture.

    :param r: run
    :param common_point: also do (b)
    """
    subs = r["subs"][(4, 7)]
    n_win = int(round(V.GATE_LEN_S * r["fs"]))
    max_lag = int(round(V.MAX_LAG_S * r["fs"]))
    t = r["t"]["test"]
    cen = np.array([r["xyz"][s].mean(0) for s in subs])
    R = np.linalg.norm(cen, axis=1)
    say("\n4. 4x7 on speckle in front of the bright echo, %s (default-gate result first for reference)" % r["name"])
    track_summary(r, t, V.run_track(r, "test", 4, 7)[1], "default gate (record end)")
    track_summary(r, t, V.run_track(r, "test", 4, 7, gate_end_s=V.PREFOCAL_END_S)[1], "gate ending 197.0 us")
    el = array_io.load_element_table()
    tx_ok = ~el["bad_tx"]
    tx_ok[list(C.TX_DEAD_ELEMENTS)] = False
    fired = np.array(sorted(e for grp in r["events"]["tx"] for e in grp["elements"] if tx_ok[e]))

    def run(rf: np.ndarray, q_per_sub: np.ndarray, A: np.ndarray, pinv: np.ndarray, t0_samples: int, label: str) -> None:
        """Per-sub-aperture gates, then the papers' inversion and running sum."""
        shift = np.zeros((len(rf), 4))
        rho = np.ones((len(rf), 4))
        gates = []
        for i in range(4):
            onset = V.FID_ONSET_S + (r["tx_vec"] @ q_per_sub[i] + np.linalg.norm(q_per_sub[i] - cen[i]) - R[i]) / V.C_M_S
            i0 = int(round((onset - V.GATE_LEN_S / 2 - r["t_rx0"]) * r["fs"])) - t0_samples
            gates.append("%.1f-%.1f" % ((r["t_rx0"] + (i0 + t0_samples) / r["fs"]) * 1e6, (r["t_rx0"] + (i0 + t0_samples + n_win) / r["fs"]) * 1e6))
            sh, rh = S.paper_time_shifts(rf[:, i:i + 1], i0, n_win, max_lag, "parabolic")
            shift[:, i], rho[:, i] = sh[:, 0], rh[:, 0]
        step = (shift / r["fs"]) @ pinv.T
        tr = S.PaperTrack(np.cumsum(step, axis=0), step, shift / r["fs"], rho, A, pinv, (0, n_win, max_lag))
        track_summary(r, t, tr, label)
        say("       gates (us after the fire) per sub-aperture: %s" % ", ".join(gates))

    with h5py.File(V.RUNS[r["name"]], "r") as f:
        d = f["phases/test/wfs/interrogation"]
        foci = [V.FOCUS_M] + ([np.array([0.0, 0.0, -dz]) for dz in FRONT_M] if common_point else [])
        rfs = [np.empty((d.shape[0], 4, d.shape[2]), np.float32) for _ in foci]            # each (n_pls, 4, n_sample)
        for i0 in range(0, d.shape[0], V.CHUNK):
            w = d[i0:i0 + V.CHUNK]
            for rf, q in zip(rfs, foci):
                rf[i0:i0 + V.CHUNK] = S.paper_beamform(w, r["xyz"], subs, r["fs"], V.C_M_S, q)
    A, pinv, axes = S.paper_sensitivity(r["xyz"], subs, V.C_M_S, V.FOCUS_M, r["tx_vec"])
    for dz in FRONT_M:
        run(rfs[0], -dz * axes, A, pinv, 0, "(a) %2.0f mm in front, own axis" % (dz * 1e3))
    for rf, q in zip(rfs[1:], foci[1:]):
        Aq, pinvq, _ = S.paper_sensitivity(r["xyz"], subs, V.C_M_S, q, S.paper_tx_vector(el["xyz_m"][fired], q))
        run(rf, np.tile(q, (4, 1)), Aq, pinvq, 0, "(b) %2.0f mm in front, common point" % (-q[2] * 1e3))


def main() -> None:
    """Run the four checks and write the text output."""
    os.makedirs(V.FIG_DIR, exist_ok=True)
    r = V.load_run(RUN)
    say("logged loop: x = 0.267 y on both breath axes, so logged x and y are one direction h = %s; z is separate (30 degrees out of phase)" % np.round(H_LAT, 3))
    item1(r)
    item2(r)
    item3(r)
    item3(r, V.PREFOCAL_END_S, "gate ending 197.0 us")
    item4(r, common_point=True)
    r2 = V.load_run("exp2_143404")
    say("\n---- second run, items 2-4 ----")
    item2(r2)
    item3(r2)
    item4(r2, common_point=True)
    with open(OUT_TXT, "w") as fh:
        fh.write("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
