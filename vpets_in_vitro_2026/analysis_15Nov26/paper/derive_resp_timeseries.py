"""Derived table for the figure `resp_timeseries`: raw time series of three methods during simulated breathing.

Experiment 2 (15 Nov 2026). Two runs, which do not share a time axis:

  * Run B (array run, 100 pulses per second, 15 breaths): VPETS and the sub-aperture speckle tracker,
    computed from the same pulses.
  * The filmed arm-only run (30 breaths, scanner video of breaths 2 to 29): the B-mode interface
    tracker (`edge_tracker`; "edge" in the code and in the table keys).

Nothing is scored differently from the method-comparison table; the per-breath detections are
recomputed with the same functions and asserted equal to `derived/method_comparison.npz`.

Thresholds. Every method is thresholded at k times its own rest standard deviation: VPETS, the
floor (rest pulses of the distance) mean + k SD; speckle, k x its RMS short-term wander at rest
(`speckle_compare.noise_mm`); interface, k x the SD of the tracked displacement over the rest
frames, measured from the rest mean. Detections are stored for every k of `K_LIST`; the figure
draws all three methods at one k, `K_SHOWN` by default. The pooled delay statistics of the full
data set (VPETS and speckle: both array runs; interface: every filmed breath) at each k are copied
from `derived/method_comparison.npz` for the figure's annotations.

VPETS: normalised distance of every run B pulse to the blind medoid of run A
(`resp_vpets_study.home_study`), threshold = run A floor mean + k SD (asserted equal to the
series and threshold of `derived/exp2_home.npz` at `K_SHOWN`). Detection per breath as `onset_vpets.exp2_onsets`:
first `N_CONSEC` consecutive pulses over threshold, searched from `SEARCH_S` before the logged
departure.

Speckle: layout `SPECKLE_LAYOUT` from the track cache, `derive_method_comparison.relative_tracks`
(`speckle_compare.relative_tracks` with the departure defined below): the summed estimate re-zeroed
`SEARCH_S` before each breath's logged departure (this uses the arm log). Noise
unit `speckle_compare.noise_mm` of run B. Detection: first `N_CONSEC` consecutive pulses with the
magnitude over k noise units. The estimate is in the element-table frame as returned.

Edge: the T = 0.5 track of `edge_track_image18_aligned.csv` measured from its mean over the rest
frames, on the "shape" alignment of the video to the arm clock; detection = first frame after the
planned inhale start with |dz_i| > k rest-noise SD (`edge_tracker.onset_delays`).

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
    b_thr, b_mu, b_sd, b_k                               VPETS threshold at `K_SHOWN`, floor mean and SD, k
    sp_rel_mm (n_pls, 3), sp_mag_mm, sp_noise_mm, sp_k, sp_layout, sp_t_zero_s (n_breath,)
    b_t_dep_s, b_t_det_vpets_s, b_disp_det_vpets_mm, b_t_det_speckle_s, b_disp_det_speckle_mm   (n_breath,), at `K_SHOWN`
    b_peak_mm (n_breath,), b_breaths (5,) 1-based, b_window_s (2,)
    e_arm_t_s, e_arm_pos_mm (n_log[, 3]), e_t_s, e_dz_mm (n_frame,), e_sigma_mm, e_k
    e_t_dep_s, e_t_det_s, e_disp_det_mm, e_peak_mm (n_breath,), e_breaths (5,) 1-based, e_window_s (2,)
    k_list (n_k,)                                        every k scored (`K_LIST`)
    b_t_det_vpets_k_s, b_disp_det_vpets_k_mm, b_t_det_speckle_k_s, b_disp_det_speckle_k_mm,
    e_t_det_k_s, e_disp_det_k_mm (n_k, n_breath)         detections per k
    pool_delay_q_ms_<m>, pool_disp_q_mm_<m> (n_k, 3)     full data set, 25 / 50 / 75 % over breaths; <m> = vpets, speckle, edge
    pool_n_<m>, pool_n_detected_<m>, pool_n_early_<m> (n_k,)   breaths, breaths detected, breaths flagged before departure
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
K_LIST         = (3, 5, 10)             # -, thresholds k scored (x each method's rest SD)
K_SHOWN        = 10                     # -, the k of the default figure and of the unsuffixed detection keys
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
    thr = h["mu"] + K_SHOWN * h["sd"]

    z = np.load(os.path.join(ps.CACHE_DIR, "speckle_tracks_%s.npz" % sc.EXP2[TEST_RUN]), allow_pickle=True)
    cfg = z["cfg"]                                                # (n_layout, 3)
    c = int(np.flatnonzero((cfg[:, 0] == SPECKLE_LAYOUT[0]) & (cfg[:, 1] == SPECKLE_LAYOUT[1]))[0])
    rel, i_dep, i_zero, dist, _, breath, t = dmc.relative_tracks(z, c, r)  # motion-pulse indices
    i_dep_all = dmc.run_departures(r)[0]                          # (n_breath,), indices on the whole run
    sig = sc.noise_mm(z, c)
    mag = np.linalg.norm(rel, axis=1)                             # (n_pls,) mm

    n_b = int(breath.max()) + 1
    out = {k: np.full(n_b, np.nan) for k in ("b_t_dep_s", "b_peak_mm")}
    out.update({k: np.full((len(K_LIST), n_b), np.nan) for k in ("b_t_det_vpets_k_s", "b_disp_det_vpets_k_mm",
                                                                 "b_t_det_speckle_k_s", "b_disp_det_speckle_k_mm")})   # (n_k, n_breath)
    for b in range(n_b):
        i_b = int(np.flatnonzero(r["breath"] == b)[0])
        i_d = int(i_dep_all[b])
        assert i_d - i_m0 == i_dep[b]                             # same departure pulse as the speckle scoring
        j_b = int(np.flatnonzero(breath == b)[0])
        out["b_t_dep_s"][b] = r["t"][i_d] - t0
        out["b_peak_mm"][b] = dist[breath == b].max()
        for j, k in enumerate(K_LIST):
            # VPETS: indices on the whole run, detection exactly as onset_vpets.exp2_onsets
            i_v = ov.first_run(h["l2"] > h["mu"] + k * h["sd"], int(np.searchsorted(r["t"], r["t"][i_d] - ov.SEARCH_S)), i_b + 200)
            # speckle: indices on the motion pulses, exactly as speckle_compare.exp2_config
            j_s = ov.first_run(mag > k * sig, i_zero[b], j_b + 200)
            if i_v >= 0:
                out["b_t_det_vpets_k_s"][j, b], out["b_disp_det_vpets_k_mm"][j, b] = r["t"][i_v] - t0, r["dist_mm"][i_v]
            if j_s >= 0:
                out["b_t_det_speckle_k_s"][j, b], out["b_disp_det_speckle_k_mm"][j, b] = t[j_s] - t0, dist[j_s]
    j_shown = K_LIST.index(K_SHOWN)
    out.update({key.replace("_k_", "_"): out[key][j_shown] for key in list(out) if "_k_" in key})
    out.update(b_t_s=(r["t"][m] - t0).astype(np.float32), b_disp_mm=dist.astype(np.float32),
               b_dist=h["l2"][m].astype(np.float32),
               b_pos_mm=ps.to_element_frame(r["pos_mm"][m]).astype(np.float32),      # (n_pls, 3)
               b_thr=thr, b_mu=h["mu"], b_sd=h["sd"], b_k=K_SHOWN, k_list=np.array(K_LIST),
               sp_rel_mm=rel.astype(np.float32), sp_mag_mm=mag.astype(np.float32),   # (n_pls, 3), (n_pls,)
               sp_noise_mm=sig, sp_k=K_SHOWN, sp_layout=np.array(SPECKLE_LAYOUT),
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
    d_k = [et.onset_delays(t_frame, dz, arm, k * sig) for k in K_LIST]
    d = d_k[K_LIST.index(K_SHOWN)]
    t_start = np.array([b["start_s"] for b in arm["breaths"]])
    dist = np.linalg.norm(arm["disp_mm"], axis=1)                 # (n_log,)
    peak = np.array([dist[(arm["t_s"] >= b["start_s"]) & (arm["t_s"] < b["end_s"])].max() for b in arm["breaths"]])

    # five consecutive filmed breaths with peak excursions closest to the run B stretch
    filmed = np.array([t_frame[0] <= b["start_s"] and t_frame[-1] >= b["end_inhale_s"] for b in arm["breaths"]])   # as edge_tracker.onset_delays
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
                e_sigma_mm=sig, e_k=K_SHOWN, e_t_dep_s=t_dep, e_t_det_s=t_start + d["delay_s"],
                e_disp_det_mm=d["disp3d_mm"], e_peak_mm=peak,
                e_t_det_k_s=np.stack([t_start + x["delay_s"] for x in d_k]),                 # (n_k, n_breath)
                e_disp_det_k_mm=np.stack([x["disp3d_mm"] for x in d_k]),                     # (n_k, n_breath)
                e_breaths=np.arange(i0, i0 + N_SHOWN) + 1, e_window_s=window)


def check_against_tables(out: dict) -> dict:
    """Assert the series and detections equal those behind `exp2_home` and `method_comparison`; copy the pooled statistics.

    :param out: the table about to be written.
    :returns: dict of the pool_ arrays of the module docstring, from `derived/method_comparison.npz`.
    """
    with np.load(ps.derived("exp2_home.npz")) as z:
        assert np.array_equal(z["dist"], out["b_dist"]) and np.allclose(z["t_s"], out["b_t_s"], atol=1e-4)
        assert np.isclose(z["thr"][0][list(z["k"]).index(K_SHOWN)], out["b_thr"])
    pool = {}
    with np.load(ps.derived("method_comparison%s.npz" % dmc.TABLE_SUFFIX)) as z:
        row = lambda meth, var, lab: int(np.flatnonzero((z["row_method"] == meth) & (z["row_variant"] == var) & (z["row_label"] == lab))[0])
        n_b = len(out["b_t_dep_s"])
        rows = {"vpets": [], "speckle": [], "edge": []}
        for j, k in enumerate(K_LIST):
            # pooled rows: VPETS lists test run B first, speckle lists run B second; all 30 detected
            for meth, var, lab, key, sl in (("VPETS", "", "%d SD" % k, "vpets", slice(0, n_b)),
                                            ("Speckle", "%dx%d" % SPECKLE_LAYOUT, "%d noise units" % k, "speckle", slice(n_b, 2 * n_b))):
                i = row(meth, var, lab)
                rows[key].append(i)
                assert z["n_detected"][i] == 2 * n_b
                assert np.allclose(z["delay_ms"][i][sl], 1e3 * (out["b_t_det_%s_k_s" % key][j] - out["b_t_dep_s"]), atol=1e-3)
                assert np.allclose(z["disp_mm"][i][sl], out["b_disp_det_%s_k_mm" % key][j])
            i = row("Edge", EDGE_VARIANT, "%d SD" % k)
            rows["edge"].append(i)
            ok = np.isfinite(out["e_t_det_k_s"][j])
            assert z["n_detected"][i] == ok.sum()
            assert np.allclose(z["delay_ms"][i][:ok.sum()], 1e3 * (out["e_t_det_k_s"][j] - out["e_t_dep_s"])[ok])
            assert np.allclose(z["disp_mm"][i][:ok.sum()], out["e_disp_det_k_mm"][j][ok])
        assert np.isclose(z["edge_sigma_mm"][list(z["edge_variant"]).index(EDGE_VARIANT)], out["e_sigma_mm"])
        for key, idx in rows.items():
            pool.update({"pool_delay_q_ms_" + key: z["delay_q_ms"][idx], "pool_disp_q_mm_" + key: z["disp_q_mm"][idx],   # (n_k, 3) each
                         "pool_n_" + key: z["n_breath"][idx], "pool_n_detected_" + key: z["n_detected"][idx],
                         "pool_n_early_" + key: z["n_early"][idx]})                                                      # (n_k,) each
    print("checked: VPETS series and threshold equal exp2_home.npz; detections of all three methods at k = %s equal method_comparison.npz" % (K_LIST,))
    return pool


def main() -> None:
    """Write the table and print the caption numbers."""
    rv.CACHE_DIR = sc.CACHE_DIR = ps.CACHE_DIR
    out = derive_run_b()
    i_b = np.array(B_BREATHS) - 1
    out.update(derive_edge(out["b_peak_mm"][i_b], out["b_t_dep_s"][i_b[0]] - B_WINDOW_S[0]))
    out.update(depart_mm=ov.DEPART_MM, search_s=ov.SEARCH_S, lag_s=ov.LAGS_S[1], n_consec=ov.N_CONSEC)
    out.update(check_against_tables(out))
    np.savez(ps.derived("resp_timeseries%s.npz" % dmc.TABLE_SUFFIX), **out)

    i_e = out["e_breaths"] - 1
    print("VPETS: floor %.4f +- %.4f; speckle %dx%d: rest SD %.4f mm; interface %s: rest SD %.4f mm" % (
        out["b_mu"], out["b_sd"], *SPECKLE_LAYOUT, out["sp_noise_mm"], EDGE_VARIANT, out["e_sigma_mm"]))
    for k in K_LIST:
        print("k = %2d: VPETS threshold %.4f, speckle %.3f mm, interface %.3f mm" % (
            k, out["b_mu"] + k * out["b_sd"], k * out["sp_noise_mm"], k * out["e_sigma_mm"]))
    print("run B breaths %s, window %.1f to %.1f s, peaks %s mm" % (B_BREATHS, *B_WINDOW_S, np.round(out["b_peak_mm"][i_b], 2)))
    print("filmed run breaths %s, window %.2f to %.2f s, peaks %s mm" % (out["e_breaths"], *out["e_window_s"], np.round(out["e_peak_mm"][i_e], 2)))
    stat = lambda x: "median %+.3g (range %+.3g to %+.3g)" % (np.median(x), x.min(), x.max())
    for j, k in enumerate(K_LIST):
        for name, key, t_det, disp, t_dep, idx in (("VPETS", "vpets", "b_t_det_vpets_k_s", "b_disp_det_vpets_k_mm", "b_t_dep_s", i_b),
                                                   ("speckle", "speckle", "b_t_det_speckle_k_s", "b_disp_det_speckle_k_mm", "b_t_dep_s", i_b),
                                                   ("interface", "edge", "e_t_det_k_s", "e_disp_det_k_mm", "e_t_dep_s", i_e)):
            delay = 1e3 * (out[t_det][j] - out[t_dep])                # (n_breath,) ms
            print("k = %2d %-9s shown: delay ms %s per breath %s | logged displacement at detection mm %s per breath %s" % (
                k, name, stat(delay[idx]), np.round(delay[idx]).astype(int), stat(out[disp][j][idx]), np.round(out[disp][j][idx], 3)))
            print("k = %2d %-9s full data set: delay ms %+.0f (%+.0f to %+.0f), displacement mm %.3f (%.3f to %.3f), %d early, %d of %d detected" % (
                k, name, *out["pool_delay_q_ms_" + key][j][[1, 0, 2]], *out["pool_disp_q_mm_" + key][j][[1, 0, 2]],
                out["pool_n_early_" + key][j], out["pool_n_detected_" + key][j], out["pool_n_" + key][j]))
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
