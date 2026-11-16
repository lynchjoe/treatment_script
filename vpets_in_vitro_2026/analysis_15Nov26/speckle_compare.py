"""Speckle tracking scored like VPETS: onset of motion, regions of the loop, latency (15 Nov 2026).

Input: the per-pulse tracks of `speckle_tracks.py` (sub-aperture speckle tracker of Pernot 2004 /
Marquet 2006, 2011 in `common/speckle.py`, track point 10 mm in front of the focus, 25 layouts of
n_sub x n_el) and the latency table of `speckle_latency.py`. The tracker's estimates are used as
returned, in element coordinates: nothing here depends on their sign or scale, only on when they
leave zero and on how repeatable they are.

The tracker sums steps, so its output drifts over a run. Each breath is therefore scored on the
displacement RELATIVE to the estimate `SEARCH_S` before the logged departure of that breath (this
uses the arm log to re-zero, which favours the tracker). Noise unit: the RMS over the still
recording of |d(t + `NOISE_W` pulses) - d(t)|.

Onset (exp2): first `N_CONSEC` consecutive pulses with |relative displacement| over k noise units;
reported as the logged 3-D displacement at that moment and the delay after the logged departure,
exactly as `onset_vpets.py` does for VPETS.

Regions (exp2): as in `resp_vpets_study.py` (same progress u, regions, thresholds k), with the
region's reference being the median relative displacement (3-vector) of the reference run's pulses
inside it; a pulse matches if its relative displacement is within k noise units of the reference.

Receptive field: logged distance from home at which the correlation of the beamformed lines with
the home lines first falls below `RHO_LIMIT` in each breath (median over breaths), beside the
calculated focal width of a sub-aperture.

Exp3: logged tilt at which the displacement estimate (from the start of the motion phase) first
exceeds k noise units, and the estimate while the tilt is held.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/speckle_compare.py
"""
import csv
import json
import os

import h5py
import numpy as np

import resp_vpets_study as rv
from onset_vpets import DEPART_MM, K_ONSET, N_CONSEC, SEARCH_S, first_run

HERE      = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache")
EXP2      = {"A": "142820", "B": "143404"}
EXP3      = {"144756": "/Volumes/T7/VPETS_invitro/exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_144756.h5",
             "145013": "/Volumes/T7/VPETS_invitro/exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_145013.h5"}

NOISE_W   = 50                  # pulses, span of the still-phase displacement differences used as noise
RHO_LIMIT = 0.9                 # -, correlation with the home lines below which the echo counts as decorrelated
N_SHOW    = 32                  # regions asked for in the summary table
K_SHOW    = (5, 10, 20)         # thresholds shown in the summary table


def noise_mm(z, c: int) -> float:
    """RMS of |d(t + NOISE_W) - d(t)| over the still recording of one layout, mm."""
    d = z["still_d_m"][c] * 1e3
    return float(np.sqrt((np.linalg.norm(d[NOISE_W:] - d[:-NOISE_W], axis=1) ** 2).mean()))


def relative_tracks(z, c: int, r: dict) -> tuple:
    """Displacement estimate of every motion pulse relative to the estimate just before its breath.

    :param z: track file of the run.
    :param c: layout index.
    :param r: run dict of `resp_vpets_study.load` (motion pulses are r["phase"] == 1, same order).
    :returns: (rel_mm (n_motion, 3), i_dep per breath, i_zero per breath, motion-pulse views of dist, u, breath, t).
    """
    m = r["phase"] == 1
    dist, u, breath, t = r["dist_mm"][m], r["u"][m], r["breath"][m], r["t"][m]
    d = z["motion_d_m"][c] * 1e3                                  # (n_motion, 3)
    rel = np.full_like(d, np.nan)
    i_dep, i_zero = [], []
    n_b = breath.max() + 1
    for b in range(n_b):
        i_b = int(np.flatnonzero(breath == b)[0])
        i_d = int(np.flatnonzero(dist[:i_b] < DEPART_MM)[-1]) + 1
        i_0 = int(np.searchsorted(t, t[i_d] - SEARCH_S))
        i_dep.append(i_d)
        i_zero.append(i_0)
    for b in range(n_b):
        i1 = i_zero[b + 1] if b + 1 < n_b else len(d)
        rel[i_zero[b]:i1] = d[i_zero[b]:i1] - d[i_zero[b]]
    return rel, i_dep, i_zero, dist, u, breath, t


def exp2_config(c: int, tracks: dict, runs: dict) -> dict:
    """Onset, regions and decorrelation distance for one layout, both run directions pooled.

    :returns: dict of summary numbers for the layout.
    """
    out = dict(onset={k: dict(disp=[], delay=[], early=0, n=0) for k in K_ONSET}, regions={}, rho_mm=[], noise=[])
    per = {}
    for key in "AB":
        z, r = tracks[key], runs[key]
        rel, i_dep, i_zero, dist, u, breath, t = relative_tracks(z, c, r)
        sig = noise_mm(z, c)
        per[key] = dict(rel=rel, dist=dist, u=u, breath=breath, sig=sig)
        out["noise"].append(sig)
        mag = np.linalg.norm(rel, axis=1)
        rho = z["motion_rho_home"][c]
        for b in range(len(i_dep)):
            i_b = int(np.flatnonzero(breath == b)[0])
            for k in K_ONSET:
                i_det = first_run(mag > k * sig, i_zero[b], i_b + 200)
                o = out["onset"][k]
                o["n"] += 1
                if i_det >= 0:
                    o["early"] += i_det < i_dep[b]
                    o["disp"].append(dist[i_det])
                    o["delay"].append(1e3 * (t[i_det] - t[i_dep[b]]))
            low = np.flatnonzero(rho[i_dep[b]:i_b + 300] < RHO_LIMIT)
            if len(low):
                out["rho_mm"].append(dist[i_dep[b] + low[0]])
    for ref, test in (("A", "B"), ("B", "A")):
        pr, pt = per[ref], per[test]
        sig = pr["sig"]
        for j in range(N_SHOW):
            if j == 0:
                in_ref, in_test = pr["dist"] < rv.HOME_MM, pt["dist"] < rv.HOME_MM
                far = pt["dist"] > rv.AWAY_MM
                grp = np.where(in_test & (pt["breath"] < 0), np.maximum.accumulate(pt["breath"]) + 1, -1)
            else:
                uc = j / N_SHOW
                in_ref, in_test = np.abs(pr["u"] - uc) < rv.HALF_U, np.abs(pt["u"] - uc) < rv.HALF_U
                far = ~(np.abs(pt["u"] - uc) < rv.GUARD_U)
                grp = np.where(in_test, pt["breath"], -1)
            ok = np.isfinite(pr["rel"][:, 0])
            ref_vec = np.median(pr["rel"][in_ref & ok], axis=0)
            err = np.linalg.norm(pt["rel"] - ref_vec, axis=1)     # (n_motion,) mm
            err[~np.isfinite(err)] = np.inf
            groups = np.unique(grp[grp >= 0])
            best = np.array([err[grp == b].min() for b in groups])
            for k in rv.K_SIGMA:
                fm = far & (err < k * sig)
                out["regions"].setdefault(k, []).append((int((best < k * sig).sum()), len(groups), fm.sum() / max(far.sum(), 1)))
    return out


def exp3_config(c: int, z, t_arm: np.ndarray, tilt_deg: np.ndarray, lag_s: float = rv.LAG_S) -> dict:
    """Tilt at which the tracker's displacement estimate leaves the noise, and what it reads at full tilt.

    :returns: dict with noise (mm), per-k tilt at detection (deg), median |d| over the held tilt (mm),
        and the tilt at which the correlation with home first falls below RHO_LIMIT.
    """
    sig = noise_mm(z, c)
    d = z["motion_d_m"][c] * 1e3
    mag = np.linalg.norm(d - d[0], axis=1)
    ang = np.interp(z["motion_t"] + lag_s, t_arm, tilt_deg)
    held = ang > 0.95
    out = dict(noise=sig, held_mm=float(np.median(mag[held])), held_xyz=np.median(d[held] - d[0], axis=0))
    for k in K_ONSET:
        i = first_run(mag > k * sig, 0, len(mag))
        out[k] = float(ang[i]) if i >= 0 else np.nan
    low = np.flatnonzero(z["motion_rho_home"][c] < RHO_LIMIT)
    out["rho_deg"] = float(ang[low[0]]) if len(low) else np.nan
    return out


def main() -> None:
    lat = list(csv.DictReader(open(os.path.join(HERE, "speckle_latency.csv"))))
    runs, _, _ = rv.load()
    tracks = {k: np.load(os.path.join(CACHE_DIR, "speckle_tracks_%s.npz" % v), allow_pickle=True) for k, v in EXP2.items()}
    cfg = tracks["A"]["cfg"]
    rows = []
    print("exp2: speckle tracker per layout (both runs pooled; regions: reference from one run, test on the other)")
    print(" n_sub n_el | latency ms: acq + transfer + compute = total | focal width mm (one-way) | rho<%.1f at mm | noise mm |" % RHO_LIMIT
          + " onset k=%s: displacement mm (median), delay ms (median), early/n |" % (K_ONSET,)
          + " regions of %d found on >90%% of breaths at k=%s, worst / median false-match fraction" % (N_SHOW, K_SHOW))
    for c in range(len(cfg)):
        L = lat[c]
        assert int(L["n_sub"]) == cfg[c, 0] and int(L["n_el"]) == cfg[c, 1]
        acq, tr, comp = float(L["acquisition_us"]) / 1e3, float(L["transfer_us_at_bulk_rate"]) / 1e3, float(L["compute_us"]) / 1e3
        o = exp2_config(c, tracks, runs)
        row = dict(n_sub=int(cfg[c, 0]), n_el=int(cfg[c, 1]), acquisition_ms=acq, transfer_ms=tr, compute_ms=comp, total_ms=acq + tr + comp,
                   rf_bytes=int(L["rf_bytes"]), focal_width_oneway_mm=float(L["focal_width_6dB_oneway_mm"]),
                   rho09_mm=float(np.median(o["rho_mm"])) if o["rho_mm"] else np.nan, noise_mm=float(np.mean(o["noise"])))
        txt = ""
        for k in K_ONSET:
            q = o["onset"][k]
            row.update({"onset_k%d_disp_mm" % k: float(np.median(q["disp"])) if q["disp"] else np.nan,
                        "onset_k%d_delay_ms" % k: float(np.median(q["delay"])) if q["delay"] else np.nan,
                        "onset_k%d_early" % k: q["early"], "onset_k%d_missed" % k: q["n"] - len(q["disp"])})
            txt += " %.2f %+4.0f %2d/%d |" % (row["onset_k%d_disp_mm" % k], row["onset_k%d_delay_ms" % k], q["early"], q["n"])
        for k in rv.K_SIGMA:
            rg = o["regions"][k]
            n_reg = np.array([f > 0.9 * n for f, n, _ in rg]).reshape(2, N_SHOW).sum(1)
            row.update({"regions_k%d_found_min" % k: int(n_reg.min()), "regions_k%d_found_max" % k: int(n_reg.max()),
                        "regions_k%d_false_worst" % k: float(max(x[2] for x in rg)), "regions_k%d_false_median" % k: float(np.median([x[2] for x in rg]))})
        txt += "".join(" %d-%d, %.3f / %.3f |" % (row["regions_k%d_found_min" % k], row["regions_k%d_found_max" % k],
                                               row["regions_k%d_false_worst" % k], row["regions_k%d_false_median" % k]) for k in K_SHOW)
        print("  %2d   %2d  | %.2f + %.2f + %.2f = %.2f | %5.1f | %.2f | %.3f |%s" % (
            row["n_sub"], row["n_el"], acq, tr, comp, acq + tr + comp, row["focal_width_oneway_mm"], row["rho09_mm"], row["noise_mm"], txt), flush=True)
        rows.append(row)
    print("\nexp3: tilt at which the displacement estimate leaves the noise (deg), estimate at held 1 deg tilt, tilt at rho < %.1f" % RHO_LIMIT)
    print(" run    n_sub n_el | noise mm | tilt at k=%s | |d| at held tilt mm (x, y, z) | tilt at rho<%.1f" % (K_ONSET, RHO_LIMIT))
    for name, path in EXP3.items():
        z = np.load(os.path.join(CACHE_DIR, "speckle_tracks_%s.npz" % name), allow_pickle=True)
        with h5py.File(path, "r") as f:
            t_arm, rvec = f["arm_log/host_t"][:], f["arm_log/rotvec"][:]
            sr = json.loads(f["phases/reference"].attrs["stream_result"])
        home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
        tilt = np.rad2deg(np.linalg.norm(rvec - rvec[home].mean(0), axis=1))
        for c in range(len(cfg)):
            o = exp3_config(c, z, t_arm, tilt)
            print(" %s  %2d   %2d  | %.3f | %s | %.2f (%+.2f %+.2f %+.2f) | %.3f" % (
                name, cfg[c, 0], cfg[c, 1], o["noise"], " ".join("%.3f" % o[k] for k in K_ONSET), o["held_mm"], *o["held_xyz"], o["rho_deg"]))
            rows[c].update({"exp3_%s_tilt_k%d_deg" % (name, k): o[k] for k in K_ONSET})
            rows[c].update({"exp3_%s_noise_mm" % name: o["noise"], "exp3_%s_held_mm" % name: o["held_mm"], "exp3_%s_rho09_deg" % name: o["rho_deg"]})
    with open(os.path.join(HERE, "speckle_compare.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in x.items()} for x in rows])


if __name__ == "__main__":
    main()
