"""Latency of the paper-faithful speckle tracker (common/speckle.py, "PAPER-FAITHFUL RE-CREATION")
for every (number of sub-apertures, elements per sub-aperture), written to speckle_latency.csv.

Per configuration:
  measured here   compute time per estimate on this machine, single-threaded numpy, split into
                  receive beamforming (sum of n_sub x n_el records), cross-correlation of the
                  n_sub beamformed lines with the previous pulse, and the inversion (one matrix
                  product). Median and 95th percentile over N_TIME pulses of real records, one
                  pulse at a time as a real-time loop would call them.
  from the papers' sequence
                  transmit events per estimate = n_sub, one after another (each sub-aperture
                  transmits and receives by itself: Pernot 2004 "Real-time motion tracking and
                  correction"); acquisition time = n_sub x the round trip to the end of the
                  receive window at this geometry (RX start + duration = 200 us; Marquet 2006
                  quotes "approximately 200 us for each sub-aperture" for a 120 mm array);
                  bytes of RF that leave the hardware = n_sub x n_el x samples x 2.
  kept separate   transfer time = bytes / BULK_RATE_BYTES_S. That constant (common/config.py,
                  37e6 B/s) is this system's measured BULK readout rate after a loop, a planning
                  figure for large transfers; a per-pulse transfer of a few kB would be dominated
                  by per-request overhead that is not measured here. Read the column as a lower
                  bound on the transfer, not as a measurement.
  receptive field calculated -6 dB focal width of one sub-aperture at the focus, 1.41 lambda F / D
                  (one-way, circular aperture; receive-only sub-apertures as on these runs) and
                  1.02 lambda F / D (two-way, transmit and receive on the sub-aperture as in the
                  papers). D = largest centre distance in the cluster + one element pitch (the
                  element diameter is not in the array config; the 12.1 mm pitch bounds it).
                  Check against Pernot 2004 Results: 20 mm at 1 MHz and 120 mm gives 12.7 mm,
                  the paper says "approximately nine times the wavelength" (13.5 mm).

What the papers report about their own latency is in PAPER_TIMING and printed under the table.
The data file is opened read-only.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/speckle_latency.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                            # single-threaded numpy: must be set before numpy loads
import csv
import json
import sys
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import config as C, speckle as S   # noqa: E402
import speckle_validate as V                    # noqa: E402

RUN_FILE   = V.RUNS["exp2_142820"]
OUT_CSV    = os.path.join(HERE, "speckle_latency.csv")
N_SUBS     = (3, 4, 6, 8, 12)                       # sub-apertures
N_ELS      = (1, 3, 7, 13, 19)                      # elements per sub-aperture
N_TIME     = 300                                    # pulses timed per configuration
PULSE_0    = 300                                    # first motion-phase pulse used (arm moving)

PAPER_TIMING = (
    "Pernot 2004 (4 x 7 transmit, 7 receive): 'The whole process lasted about 5 ms, including the cross-correlations and the vector "
    "displacement estimation', so 'frame rates as high as 200 Hz'; 'the low band width of the connection between our electronics and "
    "the computer highly limited this frame rate'. Run at 20 Hz (phantom) and 10 Hz (liver, 90 ms sonication per 100 ms).",
    "Marquet 2006 (4 x 7 transmit, 1 centre element receive because 'the data transfer rate of our ISA bus limited the number of "
    "receive transducers'): transmit-receive 'approximately 200 us for each sub-aperture', 'ISA bus transmission duration (about 3 ms)', "
    "'displacement estimation duration (less than 1 ms)', complete process 'less than 5 ms', up to 200 Hz; new phase delays "
    "'approximately 3 ms'; Fig. 4: 8 ms tracking + steering, 42 ms HIFU.",
    "Marquet 2011 (4 x 4): 100 ms cycle; 'The 3D movement of the targeted organ was calculated during the first 20 ms', phase laws "
    "10 ms, HIFU 70 ms (section 2.6, Fig. 5). No split into acquisition, transfer and computation.")


def time_config(wfs: np.ndarray, xyz: np.ndarray, subs: list, tx_vec: np.ndarray, fs: float, t_rx0: float, gate_c: float) -> dict:
    """Time the three stages of one estimate, pulse by pulse.

    :param wfs: (n_pls, n_ch, n_sample) int16 records
    :param xyz: (n_ch, 3) m
    :param subs: sub-apertures
    :param tx_vec: (3,) transmit direction
    :param fs: sampling rate, Hz
    :param t_rx0: time of sample 0 after the fire, s
    :param gate_c: correlation window centre after the fire, s
    :returns: median and 95th percentile per stage, s
    """
    A, pinv, _ = S.paper_sensitivity(xyz, subs, V.C_M_S, V.FOCUS_M, tx_vec)
    n_win, max_lag = int(round(V.GATE_LEN_S * fs)), int(round(V.MAX_LAG_S * fs))
    i0 = int(round((gate_c - V.GATE_LEN_S / 2 - t_rx0) * fs))
    tb, tc, ti = [], [], []
    prev = S.paper_beamform(wfs[0:1], xyz, subs, fs, V.C_M_S, V.FOCUS_M)
    pair = np.empty((2,) + prev.shape[1:], np.float32)                           # (2, n_sub, n_sample)
    for k in range(1, len(wfs)):
        t0 = time.perf_counter()
        cur = S.paper_beamform(wfs[k:k + 1], xyz, subs, fs, V.C_M_S, V.FOCUS_M)
        t1 = time.perf_counter()
        pair[0], pair[1] = prev[0], cur[0]
        shift, _ = S.paper_time_shifts(pair, i0, n_win, max_lag, "parabolic")
        t2 = time.perf_counter()
        _ = (shift[1] / fs) @ pinv.T
        t3 = time.perf_counter()
        tb.append(t1 - t0), tc.append(t2 - t1), ti.append(t3 - t2)
        prev = cur
    q = lambda x, p: float(np.percentile(x, p))
    tot = np.array(tb) + np.array(tc) + np.array(ti)
    return {"beamform_s": q(tb, 50), "xcorr_s": q(tc, 50), "inversion_s": q(ti, 50), "compute_s": q(tot, 50), "compute_p95_s": q(tot, 95)}


def subaperture_diameter_m(xyz: np.ndarray, sub: np.ndarray, pitch_m: float) -> float:
    """Diameter of a cluster: largest centre-to-centre distance plus one element pitch.

    :param xyz: (n_ch, 3) m
    :param sub: channel indices
    :param pitch_m: nearest-neighbour element spacing, m
    :returns: m
    """
    p = xyz[np.asarray(sub)]
    return float(np.linalg.norm(p[:, None] - p[None], axis=2).max() + pitch_m)


def main() -> None:
    """Build every configuration, time it, and write the table."""
    if os.path.exists(OUT_CSV):
        raise SystemExit("%s exists; move it aside to rerun" % OUT_CSV)
    with h5py.File(RUN_FILE, "r") as f:
        xyz = f["channels/xyz_m"][:]
        ev = json.loads(f["phases/test"].attrs["events_json"])[0]
        working = V.working_channels(f)
        wfs = f["phases/test/wfs/interrogation"][PULSE_0:PULSE_0 + N_TIME + 1]   # (n, n_ch, n_sample) int16
    r = V.load_run("exp2_142820")
    fs, t_rx0, n_s = float(ev["fs_hz"]), float(ev["rx_start_s"]), wfs.shape[2]
    t_event = t_rx0 + float(ev["rx_duration_s"])                                 # s, fire -> end of the receive window
    lam = V.C_M_S / C.F0_HZ
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    np.fill_diagonal(d, np.inf)
    pitch = float(np.median(d.min(1)))
    gate_c = V.gate_centre(r)                                                    # default gate: last 10.67 us of the record
    rows = []
    for n_sub in N_SUBS:
        for n_el in N_ELS:
            try:
                subs, overlap = S.paper_subapertures(xyz, n_sub, n_el, working, V.FOCUS_M), 0
            except ValueError:                                                   # disjoint clusters do not fit: let them share elements
                subs, overlap = S.paper_subapertures(xyz, n_sub, n_el, working, V.FOCUS_M, allow_overlap=True), 1
            tm = time_config(wfs, xyz, subs, r["tx_vec"], fs, t_rx0, gate_c)
            D = float(np.mean([subaperture_diameter_m(xyz, s, pitch) for s in subs]))
            nbytes = n_sub * n_el * n_s * 2
            row = {"n_sub": n_sub, "n_el": n_el, "clusters_overlap": overlap,
                   "beamform_us": tm["beamform_s"] * 1e6, "xcorr_us": tm["xcorr_s"] * 1e6, "inversion_us": tm["inversion_s"] * 1e6,
                   "compute_us": tm["compute_s"] * 1e6, "compute_p95_us": tm["compute_p95_s"] * 1e6,
                   "tx_events": n_sub, "acquisition_us": n_sub * t_event * 1e6, "rf_bytes": nbytes,
                   "transfer_us_at_bulk_rate": nbytes / C.BULK_RATE_BYTES_S * 1e6,
                   "subaperture_diameter_mm": D * 1e3,
                   "focal_width_6dB_oneway_mm": 1.41 * lam * C.ARRAY_RADIUS_M / D * 1e3,
                   "focal_width_6dB_twoway_mm": 1.02 * lam * C.ARRAY_RADIUS_M / D * 1e3,
                   "cond_A": float(np.linalg.cond(S.paper_sensitivity(xyz, subs, V.C_M_S, V.FOCUS_M, r["tx_vec"])[0]))}
            rows.append(row)
            print("%2d x %-2d  beamform %6.1f  xcorr %6.1f  inversion %4.1f  compute %6.1f (p95 %6.1f) us | events %2d  acquisition %5.0f us | "
                  "%6d B  transfer@bulk %6.1f us | D %4.1f mm  width one-way %4.1f  two-way %4.1f mm%s"
                  % (n_sub, n_el, row["beamform_us"], row["xcorr_us"], row["inversion_us"], row["compute_us"], row["compute_p95_us"],
                     n_sub, row["acquisition_us"], nbytes, row["transfer_us_at_bulk_rate"], D * 1e3,
                     row["focal_width_6dB_oneway_mm"], row["focal_width_6dB_twoway_mm"], "  (clusters overlap)" if overlap else ""), flush=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    print("\nBULK_RATE_BYTES_S = %.3g B/s (common/config.py: after-loop bulk transfer on the liver bench; planning figure)" % C.BULK_RATE_BYTES_S)
    print("round trip to the end of the receive window: %.0f us per transmit event; wavelength %.2f mm; focal distance %.0f mm; element pitch %.1f mm"
          % (t_event * 1e6, lam * 1e3, C.ARRAY_RADIUS_M * 1e3, pitch * 1e3))
    print("\nWhat the papers report about their own timing:")
    for s in PAPER_TIMING:
        print("  - " + s)


if __name__ == "__main__":
    main()
