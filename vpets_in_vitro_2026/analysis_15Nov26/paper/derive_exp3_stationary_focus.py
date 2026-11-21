"""Derived table for the figure `exp3_stationary_focus`: tilt about the focus (experiment 3).

The phantom is tilted about the fiducial at the array focus (spiral out to 1 degree, three
revolutions, spiral back), so the focus point barely translates. Per pulse of the motion phase:
the VPETS normalised distance, the logged tilt and fiducial displacement, and the displacement the
sub-aperture speckle tracker reports (layout 4 x 7, `speckle_tracks.py` cache).

VPETS reference: the MEDOID of the still recording, i.e. the still pulse with the smallest summed
L2 distance (square root of the summed squared difference) to all other still pulses. The
normalised distance is the squared L2 distance to it divided by its energy; `mu_rest` and
`sigma_rest` are over the other still pulses (medoid left out, timing-slip pulses included). The
per-sample MEDIAN reference of `raw_l2_trace.load_trace` / `onset_vpets.exp3_onsets` (floor over
all still pulses) is computed alongside for comparison only; `raw_l2_trace` is not used because it
has the median built in. Detection rules are those of `onset_vpets.exp3_onsets` and
`speckle_compare.exp3_config`: first `N_CONSEC` consecutive pulses over threshold going out, last
such pulse coming back; speckle noise unit = `speckle_compare.noise_mm`. Pulses are put on the arm
clock with `LAG_S`.

Logged positions and rotation vectors pass through `paper_style.to_element_frame`; only their
magnitudes are used here, so the correction changes no number in this figure.

Written to `derived/exp3_stationary_focus.npz` (plotted run = first of `RUNS`):

    t_s, dist, speckle_mm      per motion pulse: time (s, arm clock, from the start of the motion
                               trajectory), normalised distance (medoid), speckle |d - d[0]| (mm)
    tilt_pulse_deg, fid_pulse_mm   logged tilt and fiducial displacement at each pulse
    arm_t_s, arm_tilt_deg, arm_fid_mm   arm log over the motion phase (125 samples per second)
    mu_rest, sigma_rest, k_plot, thr_plot, t_det_vpets_s   floor, plotted threshold (SD), its value, detection time
    speckle_noise_mm, k_speckle, t_det_speckle_s           speckle noise unit, plotted threshold, detection time
    runs                       run labels of the per-run arrays below
    k                          thresholds 3, 5, 10
    vpets_onset                (n_run, 2, n_k, 5): reference (median, medoid) x k x (threshold,
                               tilt out deg, fiducial out um, tilt back deg, fiducial back um)
    vpets_floor                (n_run, 2, 2): reference x (mu_rest, sigma_rest)
    vpets_held                 (n_run, 2, 3): reference x (min, median, max) over tilt > `HELD_DEG`
    medoid_index, n_still      (n_run,) each
    speckle_onset              (n_run, n_k, 2): tilt (deg), fiducial (um) at detection, layout 4 x 7
    speckle_noise              (n_run,) mm
    speckle_held               (n_run, 3): median, 25th, 75th percentile of |d - d[0]| over the held tilt, mm
    fid_held                   (n_run, 3): median, 95th percentile, maximum logged fiducial displacement over the held tilt, um
    fid_rest_sd                (n_run, 3): SD of the logged fiducial over the still recording per axis, um
    lag_s, held_deg            constants

    ~/.venvs/vpets_in_vitro/bin/python derive_exp3_stationary_focus.py
"""
import json
import os
import sys

import h5py
import numpy as np

import paper_style

sys.path.insert(0, paper_style.ANALYSIS_DIR)
from onset_vpets import K_ONSET, N_CONSEC, first_run  # noqa: E402
from speckle_compare import noise_mm  # noqa: E402

EXP3_DIR   = os.path.join(paper_style.RAW_DIR, "exp3", "15Nov26")
RUNS       = ("144756", "145013")           # run stamps; the first one is plotted
RUN_FILE   = "exp3_cone-r1-aa8a4629_raw_100hz_%s.h5"
TRACK_FILE = "speckle_tracks_%s.npz"        # cache written by ../speckle_tracks.py

LAG_S      = 0.005                          # s, added to pulse times before the arm-log lookup
K_PLOT     = 10                             # SD, VPETS threshold drawn and marked
K_SPECKLE  = 5                              # noise units, speckle threshold marked
LAYOUT     = (4, 7)                         # sub-apertures x elements of the plotted speckle layout
HELD_DEG   = 0.95                           # deg, logged tilt above which the tilt counts as held
CHUNK      = 200                            # pulses read at a time
CH_BLOCK   = 34                             # channels per block of the still-phase inner products
REFS       = ("median", "medoid")


def still_references(wfs: np.ndarray) -> tuple:
    """Median and medoid reference waveforms of the still recording.

    :param wfs: still waveforms, (n_still, n_ch, n_sample) float32.
    :returns: (median reference (n_ch, n_sample) float32, medoid reference (same), medoid index).
    """
    n = wfs.shape[0]
    gram = np.zeros((n, n))                                             # (n_still, n_still) inner products
    for c0 in range(0, wfs.shape[1], CH_BLOCK):
        x = wfs[:, c0:c0 + CH_BLOCK].reshape(n, -1).astype(np.float64)  # (n_still, n_block)
        gram += x @ x.T
    e = np.diag(gram)
    dist = np.sqrt(np.maximum(e[:, None] + e[None, :] - 2 * gram, 0))   # (n_still, n_still) L2 distances
    i_med = int(np.argmin(dist.sum(1)))
    return np.median(wfs, axis=0).astype(np.float32), wfs[i_med].copy(), i_med


def distances(d: h5py.Dataset, refs: tuple) -> np.ndarray:
    """Normalised squared L2 distance of every pulse of a phase against each reference.

    :param d: stored waveforms, (n_pls, n_ch, n_sample).
    :param refs: reference waveforms, each (n_ch, n_sample) float32.
    :returns: (n_ref, n_pls) float64, each row divided by its reference's energy.
    """
    out = np.empty((len(refs), d.shape[0]))
    e_ref = [(r.astype(np.float64) ** 2).sum() for r in refs]
    for i in range(0, d.shape[0], CHUNK):
        w = d[i:i + CHUNK].astype(np.float32)                           # (chunk, n_ch, n_sample)
        for j, r in enumerate(refs):
            out[j, i:i + CHUNK] = ((w - r[None]) ** 2).sum((1, 2), dtype=np.float64) / e_ref[j]
    return out


def load_run(stamp: str) -> dict:
    """Read one cone-pivot run: distances against both references, pulse times, arm log.

    :param stamp: HHMMSS of the run file.
    :returns: dict with still / motion (2, n) distances (rows `REFS`), i_medoid, t (motion pulse
              times, s, arm clock from the trajectory start), arm_t, tilt_deg, fid_um (n_arm, 3),
              fid_rest_sd (3,), t_abs (host clock, without the lag).
    """
    with h5py.File(os.path.join(EXP3_DIR, RUN_FILE % stamp), "r") as f:
        gr, gt = f["phases/reference"], f["phases/test"]
        wfs = gr["wfs/interrogation"][:].astype(np.float32)             # (n_still, n_ch, n_sample)
        ref_median, ref_medoid, i_med = still_references(wfs)
        del wfs
        still = distances(gr["wfs/interrogation"], (ref_median, ref_medoid))   # (2, n_still)
        motion = distances(gt["wfs/interrogation"], (ref_median, ref_medoid))  # (2, n_motion)
        bt = gt["board_t"][:, 0]
        t_abs = float(gt["segments/host_t_after"][0]) + (bt - bt[0])    # (n_motion,) host clock
        a = f["arm_log"]
        t_arm, p_m, rv = a["host_t"][:], a["p_m"][:], a["rotvec"][:]
        sr = json.loads(gr.attrs["stream_result"])
        t_start = json.loads(gt.attrs["stream_result"])["t_first"]
    m_home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
    # frame correction: logged array frame -> element-table frame
    fid_um = paper_style.to_element_frame(p_m - p_m[m_home].mean(0)) * 1e6     # (n_arm, 3)
    rot = paper_style.to_element_frame(rv - rv[m_home].mean(0))                # (n_arm, 3) rad
    return dict(still=still, motion=motion, i_medoid=i_med, t=t_abs + LAG_S - t_start, t_abs=t_abs, t_start=t_start,
                arm_t=t_arm - t_start, tilt_deg=np.rad2deg(np.linalg.norm(rot, axis=1)), fid_um=fid_um,
                fid_rest_sd=fid_um[m_home].std(0))


def vpets_onsets(r: dict) -> tuple:
    """Floor, thresholds and detection moments for both references.

    :param r: run from `load_run`.
    :returns: (floor (2, 2), onset (2, n_k, 5), i_out (2, n_k) pulse index of the detection going out).
    """
    tilt = np.interp(r["t"], r["arm_t"], r["tilt_deg"])                 # (n_motion,)
    fid = np.interp(r["t"], r["arm_t"], np.linalg.norm(r["fid_um"], axis=1))
    floor, onset, i_det = np.empty((2, 2)), np.empty((2, len(K_ONSET), 5)), np.empty((2, len(K_ONSET)), int)
    for j, name in enumerate(REFS):
        s = r["still"][j] if name == "median" else np.delete(r["still"][j], r["i_medoid"])
        floor[j] = s.mean(), s.std()
        for i, k in enumerate(K_ONSET):
            thr = floor[j, 0] + k * floor[j, 1]
            over = r["motion"][j] > thr
            i_out = first_run(over, 0, len(over))
            run = np.convolve(over.astype(int), np.ones(N_CONSEC, int), "valid") == N_CONSEC
            i_back = int(np.flatnonzero(run)[-1]) + N_CONSEC - 1
            onset[j, i] = thr, tilt[i_out], fid[i_out], tilt[i_back], fid[i_back]
            i_det[j, i] = i_out
    return floor, onset, i_det


def speckle(stamp: str, r: dict) -> dict:
    """Speckle tracker output of the plotted layout, scored as in `speckle_compare.exp3_config`.

    :param stamp: HHMMSS of the run.
    :param r: run from `load_run`.
    :returns: dict with mag_mm (n_motion,), noise (mm), onset (n_k, 2), i_det (n_k,), held (3,).
    """
    z = np.load(os.path.join(paper_style.CACHE_DIR, TRACK_FILE % stamp), allow_pickle=True)
    c = int(np.flatnonzero((z["cfg"][:, 0] == LAYOUT[0]) & (z["cfg"][:, 1] == LAYOUT[1]))[0])
    assert np.allclose(z["motion_t"], r["t_abs"])
    sig = noise_mm(z, c)
    d = z["motion_d_m"][c] * 1e3                                        # (n_motion, 3) mm
    mag = np.linalg.norm(d - d[0], axis=1)                              # (n_motion,)
    tilt = np.interp(r["t"], r["arm_t"], r["tilt_deg"])
    fid = np.interp(r["t"], r["arm_t"], np.linalg.norm(r["fid_um"], axis=1))
    i_det = np.array([first_run(mag > k * sig, 0, len(mag)) for k in K_ONSET])
    held = tilt > HELD_DEG
    return dict(mag_mm=mag, noise=sig, i_det=i_det, onset=np.stack([tilt[i_det], fid[i_det]], 1),
                held=np.percentile(mag[held], [50, 25, 75]))


def main() -> None:
    """Write the table and print the caption numbers."""
    per = {key: [] for key in ("vpets_onset", "vpets_floor", "vpets_held", "medoid_index", "n_still", "speckle_onset",
                               "speckle_noise", "speckle_held", "fid_held", "fid_rest_sd")}
    out = dict(runs=np.array(RUNS), k=np.array(K_ONSET), lag_s=LAG_S, held_deg=HELD_DEG, k_plot=K_PLOT, k_speckle=K_SPECKLE)
    for n, stamp in enumerate(RUNS):
        r = load_run(stamp)
        floor, onset, i_det = vpets_onsets(r)
        sp = speckle(stamp, r)
        tilt = np.interp(r["t"], r["arm_t"], r["tilt_deg"])             # (n_motion,)
        fid_um = np.interp(r["t"], r["arm_t"], np.linalg.norm(r["fid_um"], axis=1))
        held = tilt > HELD_DEG
        per["vpets_onset"].append(onset)
        per["vpets_floor"].append(floor)
        per["vpets_held"].append([[r["motion"][j][held].min(), np.median(r["motion"][j][held]), r["motion"][j][held].max()] for j in range(2)])
        per["medoid_index"].append(r["i_medoid"])
        per["n_still"].append(r["still"].shape[1])
        per["speckle_onset"].append(sp["onset"])
        per["speckle_noise"].append(sp["noise"])
        per["speckle_held"].append(sp["held"])
        per["fid_held"].append([np.median(fid_um[held]), np.percentile(fid_um[held], 95), fid_um[held].max()])
        per["fid_rest_sd"].append(r["fid_rest_sd"])
        print("\nrun %s: still %d pulses, medoid index %d, motion %d pulses, held-tilt pulses %d" % (
            stamp, r["still"].shape[1], r["i_medoid"], r["motion"].shape[1], held.sum()))
        for j, name in enumerate(REFS):
            print("  %-6s floor %.4f +- %.4f | held tilt: min %.2f median %.2f max %.2f" % (name, *floor[j], *per["vpets_held"][-1][j]))
            for i, k in enumerate(K_ONSET):
                print("     %2d SD  thr %.4f | out %.4f deg, %3.0f um, t %.2f s | back %.4f deg, %3.0f um" % (
                    k, *onset[j, i, :3], r["t"][i_det[j, i]], *onset[j, i, 3:]))
        print("  speckle %d x %d: noise %.4f mm | held |d| median %.2f [%.2f, %.2f] mm" % (*LAYOUT, sp["noise"], *sp["held"]))
        for i, k in enumerate(K_ONSET):
            print("     %2d noise units: %.4f deg, %3.0f um, t %.2f s" % (k, *sp["onset"][i], r["t"][sp["i_det"][i]]))
        print("  logged fiducial over the held tilt: median %.0f, 95th pct %.0f, max %.0f um | at rest SD %s um" % (
            *per["fid_held"][-1], np.array2string(r["fid_rest_sd"], precision=1)))
        if n == 0:
            m = (r["arm_t"] >= -2.0) & (r["arm_t"] <= r["t"][-1] + 2.0)
            i_k, i_s = K_ONSET.index(K_PLOT), K_ONSET.index(K_SPECKLE)
            out.update(t_s=r["t"].astype(np.float32), dist=r["motion"][1].astype(np.float32), speckle_mm=sp["mag_mm"].astype(np.float32),
                       tilt_pulse_deg=tilt.astype(np.float32), fid_pulse_mm=(fid_um * 1e-3).astype(np.float32),
                       arm_t_s=r["arm_t"][m].astype(np.float32), arm_tilt_deg=r["tilt_deg"][m].astype(np.float32),
                       arm_fid_mm=(np.linalg.norm(r["fid_um"][m], axis=1) * 1e-3).astype(np.float32),
                       mu_rest=floor[1, 0], sigma_rest=floor[1, 1], thr_plot=onset[1, i_k, 0], t_det_vpets_s=r["t"][i_det[1, i_k]],
                       speckle_noise_mm=sp["noise"], t_det_speckle_s=r["t"][sp["i_det"][i_s]])
    out.update({key: np.array(v) for key, v in per.items()})
    np.savez(paper_style.derived("exp3_stationary_focus.npz"), **out)


if __name__ == "__main__":
    main()
