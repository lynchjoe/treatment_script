"""Derived table for the figure `resp_timeseries`: raw time series of three methods during simulated breathing.

Experiment 2 (15 Nov 2026). Two runs, which do not share a time axis:

  * Run B (array run, 100 pulses per second, 15 breaths): VPETS and the sub-aperture speckle tracker,
    computed from the same pulses.
  * The filmed arm-only run (30 breaths, scanner video of breaths 2 to 29): the B-mode interface
    ("edge") tracker.

Nothing is scored differently from the method-comparison figure; the per-breath detections are
recomputed with the same functions and asserted equal to `derived/method_comparison.npz`.

VPETS: normalised distance of every run B pulse to the blind medoid of run A
(`resp_vpets_study.home_study`), threshold = run A floor mean + `K_VPETS` SD (asserted equal to the
series and threshold of `derived/exp2_home.npz`). Detection per breath as `onset_vpets.exp2_onsets`:
first `N_CONSEC` consecutive pulses over threshold, searched from `SEARCH_S` before the logged
departure.

Speckle: layout `SPECKLE_LAYOUT` from the track cache, `derive_method_comparison.relative_tracks`
(`speckle_compare.relative_tracks` with the departure defined below): the summed estimate re-zeroed
`SEARCH_S` before each breath's logged departure (this uses the arm log). Noise
unit `speckle_compare.noise_mm` of run B. Detection: first `N_CONSEC` consecutive pulses with the
magnitude over `K_SPECKLE` noise units. The estimate is in the element-table frame as returned.

Edge: the T = 0.5 track of `edge_track_image18_aligned.csv` measured from its mean over the rest
frames, on the "shape" alignment of the video to the arm clock; detection = first frame after the
planned inhale start with |dz_i| > `K_EDGE` rest-noise SD (`edge_tracker.onset_delays`).

Logged departure, both runs (`derive_method_comparison.departure_index`, the one definition shared
with the method-comparison figure): the last time before the breath that the logged 3-D distance
from that rest's own median position rises through `DEPART_MM` (per pulse for run B, per
125-per-second log sample for the filmed run). With `VPETS_PAPER_OLD_DEPARTURE=1` the distance from
home is used instead and the table is written as `resp_timeseries_old_departure.npz`. Logged
positions are converted with `paper_style.to_element_frame`.

Breaths shown. Run B: `B_BREATHS` (the stretch of the figure `exp2_home`, same window). Filmed run:
the five consecutive filmed breaths whose sorted peak 3-D excursions are closest (summed absolute
difference) to those of the run B stretch; its window has the same length and the same lead before
the first departure.

Written to `derived/resp_timeseries.npz` (prefix b_ = run B per pulse of the motion phase, sp_ =
speckle on the same pulses, e_ = filmed run; times in s from the start of each run's motion
trajectory, detections NaN where a breath is not covered):

    b_t_s, b_disp_mm, b_dist, b_pos_mm (n_pls[, 3])      pulse time, logged 3-D distance, VPETS distance, logged x y z
    b_thr, b_mu, b_sd, b_k                               VPETS threshold, floor mean and SD, k
    sp_rel_mm (n_pls, 3), sp_mag_mm, sp_noise_mm, sp_k, sp_layout, sp_t_zero_s (n_breath,)
    b_t_dep_s, b_t_det_vpets_s, b_disp_det_vpets_mm, b_t_det_speckle_s, b_disp_det_speckle_mm   (n_breath,)
    b_peak_mm (n_breath,), b_breaths (5,) 1-based, b_window_s (2,)
    e_arm_t_s, e_arm_pos_mm (n_log[, 3]), e_t_s, e_dz_mm (n_frame,), e_sigma_mm, e_k
    e_t_dep_s, e_t_det_s, e_disp_det_mm, e_peak_mm (n_breath,), e_breaths (5,) 1-based, e_window_s (2,)
    depart_mm, search_s, lag_s, n_consec                 constants of the scoring, for the caption

    ~/.venvs/vpets_in_vitro/bin/python derive_resp_timeseries.py
"""
import os
import sys

import numpy as np

import paper_style as ps

sys.path.insert(0, ps.ANALYSIS_DIR)
import derive_method_comparison as dmc   # noqa: E402  (edge loading, departures; imports the analysis modules)

rv, ov, sc, et = dmc.rv, dmc.ov, dmc.sc, dmc.et

REF_RUN, TEST_RUN = "A", "B"            # VPETS home reference from run A, everything plotted from run B
K_VPETS        = 10                     # SD, VPETS threshold marked
K_SPECKLE      = 5                      # noise units, speckle threshold marked
K_EDGE         = 3.0                    # rest-noise SD, edge threshold marked
SPECKLE_LAYOUT = dmc.SPECKLE_LAYOUT     # -, (sub-apertures, elements per sub-aperture)
EDGE_VARIANT   = dmc.EDGE_VARIANTS[0][0]   # "T = 0.5", measured from the rest mean
B_BREATHS      = (6, 7, 8, 9, 10)       # -, 1-based breaths of run B shown (as in the figure exp2_home)
B_WINDOW_S     = (21.2, 44.8)           # s, window of run B shown (as in the figure exp2_home)
N_SHOWN        = len(B_BREATHS)


def derive_run_b() -> dict:
    """VPETS and speckle series of run B with their per-breath detections.

    :returns: dict of the b_ and sp_ arrays of the module docstring.
    """
    rv.LAG_S = ov.LAGS_S[1]
    runs, energy, gram = rv.load()
    h = rv.home_study(runs, energy, gram, REF_RUN, TEST_RUN)
    r = runs[TEST_RUN]
    m = r["phase"] == 1
    i_m0 = int(np.flatnonzero(m)[0])
    assert m[i_m0:].all()                                         # the motion phase is the tail of the run
    t0 = r["t"][i_m0]
    thr = h["mu"] + K_VPETS * h["sd"]

    z = np.load(os.path.join(ps.CACHE_DIR, "speckle_tracks_%s.npz" % sc.EXP2[TEST_RUN]), allow_pickle=True)
    cfg = z["cfg"]                                                # (n_layout, 3)
    c = int(np.flatnonzero((cfg[:, 0] == SPECKLE_LAYOUT[0]) & (cfg[:, 1] == SPECKLE_LAYOUT[1]))[0])
    rel, i_dep, i_zero, dist, _, breath, t = dmc.relative_tracks(z, c, r)  # motion-pulse indices
    i_dep_all = dmc.run_departures(r)[0]                          # (n_breath,), indices on the whole run
    sig = sc.noise_mm(z, c)
    mag = np.linalg.norm(rel, axis=1)                             # (n_pls,) mm

    n_b = int(breath.max()) + 1
    out = {k: np.full(n_b, np.nan) for k in ("b_t_dep_s", "b_t_det_vpets_s", "b_disp_det_vpets_mm",
                                             "b_t_det_speckle_s", "b_disp_det_speckle_mm", "b_peak_mm")}
    over = h["l2"] > thr                                          # (n_all,), indexed on the whole run
    for b in range(n_b):
        # VPETS: indices on the whole run, detection exactly as onset_vpets.exp2_onsets
        i_b = int(np.flatnonzero(r["breath"] == b)[0])
        i_d = int(i_dep_all[b])
        assert i_d - i_m0 == i_dep[b]                             # same departure pulse as the speckle scoring
        i_v = ov.first_run(over, int(np.searchsorted(r["t"], r["t"][i_d] - ov.SEARCH_S)), i_b + 200)
        # speckle: indices on the motion pulses, exactly as speckle_compare.exp2_config
        j_b = int(np.flatnonzero(breath == b)[0])
        j_s = ov.first_run(mag > K_SPECKLE * sig, i_zero[b], j_b + 200)
        out["b_t_dep_s"][b] = r["t"][i_d] - t0
        out["b_peak_mm"][b] = dist[breath == b].max()
        if i_v >= 0:
            out["b_t_det_vpets_s"][b], out["b_disp_det_vpets_mm"][b] = r["t"][i_v] - t0, r["dist_mm"][i_v]
        if j_s >= 0:
            out["b_t_det_speckle_s"][b], out["b_disp_det_speckle_mm"][b] = t[j_s] - t0, dist[j_s]
    out.update(b_t_s=(r["t"][m] - t0).astype(np.float32), b_disp_mm=dist.astype(np.float32),
               b_dist=h["l2"][m].astype(np.float32),
               b_pos_mm=ps.to_element_frame(r["pos_mm"][m]).astype(np.float32),      # (n_pls, 3)
               b_thr=thr, b_mu=h["mu"], b_sd=h["sd"], b_k=K_VPETS,
               sp_rel_mm=rel.astype(np.float32), sp_mag_mm=mag.astype(np.float32),   # (n_pls, 3), (n_pls,)
               sp_noise_mm=sig, sp_k=K_SPECKLE, sp_layout=np.array(SPECKLE_LAYOUT),
               sp_t_zero_s=t[np.array(i_zero)] - t0, b_breaths=np.array(B_BREATHS), b_window_s=np.array(B_WINDOW_S))
    return out


def derive_edge(b_peak_mm: np.ndarray, lead_s: float) -> dict:
    """Edge track and arm log of the filmed run, its per-breath detections and the stretch shown.

    :param b_peak_mm: (N_SHOWN,) mm, peak logged 3-D excursion of the run B breaths shown.
    :param lead_s: s, time from the start of the run B window to the first departure in it.
    :returns: dict of the e_ arrays of the module docstring.
    """
    e = dmc.load_edge()
    arm, dz, sig = e["arm"], e["dz"][EDGE_VARIANT], e["sigma"][EDGE_VARIANT]
    t_frame = e["t_shape"]                                        # (n_frame,) s, arm trajectory clock
    t_dep = dmc.departures(arm)                                   # (n_breath,)
    d = et.onset_delays(t_frame, dz, arm, K_EDGE * sig)
    t_start = np.array([b["start_s"] for b in arm["breaths"]])
    dist = np.linalg.norm(arm["disp_mm"], axis=1)                 # (n_log,)
    peak = np.array([dist[(arm["t_s"] >= b["start_s"]) & (arm["t_s"] < b["end_s"])].max() for b in arm["breaths"]])

    # five consecutive filmed breaths with peak excursions closest to the run B stretch
    filmed = np.isfinite(d["delay_s"])
    cost = np.array([np.abs(np.sort(peak[i:i + N_SHOWN]) - np.sort(b_peak_mm)).sum() if filmed[i:i + N_SHOWN].all() else np.inf
                     for i in range(len(peak) - N_SHOWN + 1)])
    i0 = int(np.argmin(cost))
    print("filmed run: summed |sorted peak difference| per start breath (mm): "
          + ", ".join("%d: %.2f" % (i + 1, x) for i, x in enumerate(cost) if np.isfinite(x)))
    w0 = t_dep[i0] - lead_s
    window = np.array([w0, w0 + B_WINDOW_S[1] - B_WINDOW_S[0]])

    keep = (arm["t_s"] >= t_frame[0] - 1.0) & (arm["t_s"] <= t_frame[-1] + 1.0)   # log samples around the video
    return dict(e_arm_t_s=arm["t_s"][keep].astype(np.float32),
                e_arm_pos_mm=ps.to_element_frame(arm["disp_mm"][keep]).astype(np.float32),   # (n_log, 3)
                e_t_s=t_frame.astype(np.float32), e_dz_mm=dz.astype(np.float32),             # (n_frame,)
                e_sigma_mm=sig, e_k=K_EDGE, e_t_dep_s=t_dep, e_t_det_s=t_start + d["delay_s"],
                e_disp_det_mm=d["disp3d_mm"], e_peak_mm=peak,
                e_breaths=np.arange(i0, i0 + N_SHOWN) + 1, e_window_s=window)


def check_against_tables(out: dict) -> None:
    """Assert the series and detections equal those behind the figures `exp2_home` and `method_comparison`.

    :param out: the table about to be written.
    """
    with np.load(ps.derived("exp2_home.npz")) as z:
        assert np.array_equal(z["dist"], out["b_dist"]) and np.allclose(z["t_s"], out["b_t_s"], atol=1e-4)
        assert np.isclose(z["thr"][0][list(z["k"]).index(K_VPETS)], out["b_thr"])
    with np.load(ps.derived("method_comparison%s.npz" % dmc.TABLE_SUFFIX)) as z:
        row = lambda meth, var, lab: int(np.flatnonzero((z["row_method"] == meth) & (z["row_variant"] == var) & (z["row_label"] == lab))[0])
        n_b = len(out["b_t_dep_s"])
        # pooled rows: VPETS lists test run B first, speckle lists run B second; all 30 detected
        for meth, var, lab, key, sl in (("VPETS", "", "%d SD" % K_VPETS, "vpets", slice(0, n_b)),
                                        ("Speckle", "%dx%d" % SPECKLE_LAYOUT, "%d noise units" % K_SPECKLE, "speckle", slice(n_b, 2 * n_b))):
            i = row(meth, var, lab)
            assert z["n_detected"][i] == 2 * n_b
            assert np.allclose(z["delay_ms"][i][sl], 1e3 * (out["b_t_det_%s_s" % key] - out["b_t_dep_s"]), atol=1e-3)
            assert np.allclose(z["disp_mm"][i][sl], out["b_disp_det_%s_mm" % key])
        i = row("Edge", EDGE_VARIANT, "%.0f SD" % K_EDGE)
        ok = np.isfinite(out["e_t_det_s"])
        assert np.allclose(z["delay_ms"][i][:ok.sum()], 1e3 * (out["e_t_det_s"] - out["e_t_dep_s"])[ok])
        assert np.allclose(z["disp_mm"][i][:ok.sum()], out["e_disp_det_mm"][ok])
        assert np.isclose(z["edge_sigma_mm"][list(z["edge_variant"]).index(EDGE_VARIANT)], out["e_sigma_mm"])
    print("checked: VPETS series and threshold equal exp2_home.npz; detections of all three methods equal method_comparison.npz")


def main() -> None:
    """Write the table and print the caption numbers."""
    rv.CACHE_DIR = sc.CACHE_DIR = ps.CACHE_DIR
    out = derive_run_b()
    i_b = np.array(B_BREATHS) - 1
    out.update(derive_edge(out["b_peak_mm"][i_b], out["b_t_dep_s"][i_b[0]] - B_WINDOW_S[0]))
    out.update(depart_mm=ov.DEPART_MM, search_s=ov.SEARCH_S, lag_s=ov.LAGS_S[1], n_consec=ov.N_CONSEC)
    check_against_tables(out)
    np.savez(ps.derived("resp_timeseries%s.npz" % dmc.TABLE_SUFFIX), **out)

    i_e = out["e_breaths"] - 1
    print("VPETS: floor %.4f +- %.4f, %d SD threshold %.4f" % (out["b_mu"], out["b_sd"], K_VPETS, out["b_thr"]))
    print("speckle %dx%d: noise unit %.4f mm, %d units = %.3f mm" % (*SPECKLE_LAYOUT, out["sp_noise_mm"], K_SPECKLE, K_SPECKLE * out["sp_noise_mm"]))
    print("edge %s: rest-noise SD %.4f mm, %.0f SD = %.3f mm" % (EDGE_VARIANT, out["e_sigma_mm"], K_EDGE, K_EDGE * out["e_sigma_mm"]))
    print("run B breaths %s, window %.1f to %.1f s, peaks %s mm" % (B_BREATHS, *B_WINDOW_S, np.round(out["b_peak_mm"][i_b], 2)))
    print("filmed run breaths %s, window %.2f to %.2f s, peaks %s mm" % (out["e_breaths"], *out["e_window_s"], np.round(out["e_peak_mm"][i_e], 2)))
    stat = lambda x: "median %+.3g (range %+.3g to %+.3g)" % (np.median(x), x.min(), x.max())
    for name, t_det, disp, t_dep, idx in (("VPETS", "b_t_det_vpets_s", "b_disp_det_vpets_mm", "b_t_dep_s", i_b),
                                          ("speckle", "b_t_det_speckle_s", "b_disp_det_speckle_mm", "b_t_dep_s", i_b),
                                          ("edge", "e_t_det_s", "e_disp_det_mm", "e_t_dep_s", i_e)):
        delay = 1e3 * (out[t_det] - out[t_dep])                   # (n_breath,) ms
        print("%-8s shown: delay ms %s per breath %s | logged displacement at detection mm %s per breath %s" % (
            name, stat(delay[idx]), np.round(delay[idx]).astype(int), stat(out[disp][idx]), np.round(out[disp][idx], 3)))
        print("%-8s all %d: delay ms %s | displacement mm %s" % (name, np.isfinite(delay).sum(), stat(delay[np.isfinite(delay)]), stat(out[disp][np.isfinite(delay)])))
    # the logged rest level before each shown run B departure, to explain departures far from the visible onset
    for b in i_b:
        s = (out["b_t_s"] > out["b_t_dep_s"][b]) & (out["b_t_s"] < out["b_t_dep_s"][b] + 3.0)
        t_rise = out["b_t_s"][s][np.flatnonzero(out["b_disp_mm"][s] > rv.BREATH_MM)[0]]
        print("run B breath %d: departure %.2f s, logged distance passes %.2f mm %.0f ms later; speckle re-zeroed at %.2f s" % (
            b + 1, out["b_t_dep_s"][b], rv.BREATH_MM, 1e3 * (t_rise - out["b_t_dep_s"][b]), out["sp_t_zero_s"][b]))
    for b in i_e:
        s = (out["e_arm_t_s"] > out["e_t_dep_s"][b]) & (out["e_arm_t_s"] < out["e_t_dep_s"][b] + 3.0)
        d3 = np.linalg.norm(out["e_arm_pos_mm"][s], axis=1)
        print("filmed breath %d: departure %.2f s, logged distance passes %.2f mm %.0f ms later" % (
            b + 1, out["e_t_dep_s"][b], rv.BREATH_MM, 1e3 * (out["e_arm_t_s"][s][np.flatnonzero(d3 > rv.BREATH_MM)[0]] - out["e_t_dep_s"][b])))


if __name__ == "__main__":
    main()
