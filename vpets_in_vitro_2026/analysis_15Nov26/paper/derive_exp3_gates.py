"""Derived table for the figure `exp3_gates`: where in the record the VPETS distance rises first.

Question. When the phantom is tilted about the fiducial at the focus (experiment 3), does the
normalised distance rise first in echoes from in front of the focus (early samples) or from the
focal region (the last samples, focal echo at about `FOCAL_ECHO_US`)? The control is experiment 2
(respiration, translation of the whole phantom), where every part of the phantom moves alike.

Method. Per run the reference is the MEDOID of the still recording over the WHOLE record (the still
pulse with the smallest summed L2 distance to the others), the same routine as
`derive_exp3_stationary_focus.py`; that ONE pulse is the reference for every gate. A gate's
distance is the sum over channels and the gate's samples of (waveform - reference)^2 divided by the
reference energy in that gate. Each gate has its own floor: `mu_rest`, `sigma_rest` of its distance
over the other still pulses (medoid left out, timing-slip pulses included), threshold
mu_rest + k sigma_rest. Detection is the first `N_CONSEC` consecutive pulses over threshold
(`onset_vpets.first_run`). Pulses are placed on the arm clock with `LAG_S`.

Gates are cut on the stored sample index (sample n at `rx_start_s` + n / `fs_hz`); the per-channel
receive offsets (`channels/sync_lag`, 20 ns ticks, at most 2.1 us) are ignored. `GATES` holds four
20 us gates tiling the record, the focal gate, the rest of the last tiling gate in front of it, and
the whole record. The focal gate starts where the per-sample reference energy first exceeds
`FOCAL_FRAC` of its largest value (found per run and stored as `focal_start_us`; it is 196.0 us in
all four runs, which is `GATES[4]`). A gate holding less than `LOW_SHARE` of the reference energy
is flagged `low_energy`.

Lever arm. A gate at time t holds echoes from material about c (`FOCAL_ECHO_US` - t) / 2 in front
of the focus (on the acoustic axis, same path out and back, c = `SOUND_SPEED_M_S`); for an element
at polar angle theta the same delay corresponds to 1 / cos(theta) times that distance (cos(theta)
is 0.59 to 0.97 over the array, mean 0.81), so these are lower bounds. The logged motion of that
material is |p + w x r|, with p the logged fiducial displacement, w the logged rotation vector
(both relative to the still recording, element-table frame) and r = (0, 0, -distance).

Experiment 2 differs from the manuscript's experiment 2 analysis (`onset_vpets.exp2_onsets`, home
reference = motion-phase medoid of the OTHER run): here each run is referenced to the medoid of its
OWN still recording, with thresholds from that still recording, like experiment 3, because the
point is the onset gate by gate. Breaths are cut by `resp_vpets_study.progress`; the logged
departure of a breath is the last rise of the logged 3-D displacement through `DEPART_MM` before
it; each gate's detection is searched from `SEARCH_S` before the departure.

Written to `derived/exp3_gates.npz` (n_gate = 7, n_k = 3; "run" is one of `EXP3_RUNS`, "A", "B"):

    gate_names, gate_us (n_gate, 2), gate_tiling (n_gate,) bool, lever_mm (n_gate, 3: near edge,
    centre, far edge; negative = behind the focus), k (n_k,), runs3, runs2, constants
    share_<run>, mu_<run>, sigma_<run>, snr_<run> (n_gate,)   reference-energy share, floor, and
                               coherent / incoherent energy of the still recording in the gate
    low_energy (n_gate,) bool, focal_start_us (4,), medoid_index (4,), tiling_err (4,)
    t_<run> (n_pls,)           pulse time, s, arm clock, from the start of the motion trajectory
    dist_<run> (n_gate, n_pls) per-pulse normalised distance per gate, motion phase
    tilt_<run>, fid_um_<run> (n_pls,)   logged tilt (deg) and 3-D fiducial displacement (um) at each pulse
    e3_det (2, n_gate, n_k, 4)  pulse index, time (s), logged tilt (deg), logged fiducial displacement (um)
    e3_motion_um (2, n_gate, n_k, 3)   logged motion of the gate's material at its detection: near, centre, far
    e3_rot_um (2, n_gate, n_k)  rotation part alone at the gate centre, |lever| x tilt
    e2_det (2, n_gate, n_k, n_breath, 4)   pulse index, delay after departure (ms), logged displacement (um), early (1 = before departure)
    e2_dep_idx, e2_dep_t (2, n_breath)     departure pulse index and time
    e2_tilt_max_deg (2,)       largest logged rotation over the motion phase
    e3_held (2, n_gate, 3)     normalised distance over the held tilt (> `HELD_DEG`): median, 25th, 75th percentile
    e2_far (2, n_gate, 3)      the same over breath pulses more than `FAR_MM` from home
    e2_spread (2, n_breath, 2) at 10 SD, largest minus smallest detection delay (ms) and displacement (um) over the `COMPARE` gates
    e2_lead (2, n_gate, 3), e3_lead (2, n_gate, 3)   at 10 SD, onsets detected before / on the same pulse as / after the focal gate
    plot_run2, plot_breath     experiment 2 run and breath drawn by the figure script

    ~/.venvs/vpets_in_vitro/bin/python derive_exp3_gates.py      # about 6 min, reads 4 x 1.5 GB
"""
import json
import os
import sys

import h5py
import numpy as np

import paper_style

sys.path.insert(0, paper_style.ANALYSIS_DIR)
from onset_vpets import DEPART_MM, K_ONSET, N_CONSEC, SEARCH_S, first_run  # noqa: E402
from resp_vpets_study import progress  # noqa: E402

EXP3_RUNS  = ("144756", "145013")           # run stamps; the first one is plotted
EXP3_FILE  = os.path.join("exp3", "15Nov26", "exp3_cone-r1-aa8a4629_raw_100hz_%s.h5")
EXP2_FILES = {"A": os.path.join("exp2", "15Nov26", "exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5"),
              "B": os.path.join("exp2", "15Nov26", "exp2_resp-r1-7a3846db_raw_100hz_143404.h5")}

GATES      = (("120–140", 120.0, 140.0, True),      # name, start us, end us, part of the tiling
              ("140–160", 140.0, 160.0, True),
              ("160–180", 160.0, 180.0, True),
              ("180–200", 180.0, 200.0, True),
              ("196–200", 196.0, 200.0, False),     # focal gate
              ("180–196", 180.0, 196.0, False),     # last tiling gate without the focal gate
              ("120–200", 120.0, 200.0, False))     # whole record
I_FOCAL    = 4                              # index of the focal gate in GATES
I_WHOLE    = 6                              # index of the whole record in GATES
COMPARE    = (1, 2, 5, 4)                   # gates compared for simultaneity: 140-160, 160-180, 180-196, focal

LAG_S            = 0.005                    # s, added to pulse times before the arm-log lookup
K_PLOT           = 10                       # SD, primary threshold
FOCAL_ECHO_US    = 197.6                    # us, arrival of the focal echo (report.md, "Track point")
SOUND_SPEED_M_S  = 1482.0                   # m/s, water
FOCAL_FRAC       = 0.10                     # -, fraction of the peak per-sample energy that starts the focal echo
LOW_SHARE        = 0.01                     # -, reference-energy share under which a gate is flagged low_energy
RAMP_S           = 5.0                      # s, spiral out of the cone pivot
HELD_DEG         = 0.95                     # deg, logged tilt above which the tilt counts as held
FAR_MM           = 1.0                      # mm, logged displacement above which a breath pulse counts as far from home
CHUNK            = 200                      # pulses read at a time
CH_BLOCK         = 34                       # channels per block of the still-phase inner products


def gate_slices(rx_start_us: float, fs_mhz: float) -> list:
    """Sample ranges of `GATES` on the stored time base.

    :param rx_start_us: time of sample 0 after the fire, us.
    :param fs_mhz: sampling rate, MHz.
    :returns: list of slices, one per gate.
    """
    return [slice(int(round((a - rx_start_us) * fs_mhz)), int(round((b - rx_start_us) * fs_mhz))) for _, a, b, _ in GATES]


def lever_mm() -> np.ndarray:
    """On-axis distance in front of the focus of each gate's material.

    :returns: (n_gate, 3) mm: at the gate's late edge (near the focus), centre and early edge;
              negative values lie behind the focus.
    """
    t = np.array([[b, 0.5 * (a + b), a] for _, a, b, _ in GATES])       # (n_gate, 3) us
    return 0.5 * SOUND_SPEED_M_S * (FOCAL_ECHO_US - t) * 1e-3


def gate_energies(f: h5py.File) -> dict:
    """Medoid reference of the still recording and per-gate distances of both phases of one run.

    :param f: run file, opened read-only.
    :returns: dict with still, motion ((n_gate, n_pls) normalised distance; the medoid is left
              out of still), share, snr ((n_gate,)), i_medoid, focal_start_us.
    """
    gr, gt = f["phases/reference"], f["phases/test"]
    ev = json.loads(gt.attrs["events_json"])[0]
    rx_start_us, fs_mhz = float(ev["rx_start_s"]) * 1e6, float(ev["fs_hz"]) * 1e-6
    sl = gate_slices(rx_start_us, fs_mhz)
    wfs = gr["wfs/interrogation"][:].astype(np.float32)                 # (n_still, n_ch, n_sample)
    n = wfs.shape[0]
    gram = np.zeros((n, n))                                             # (n_still, n_still) inner products
    for c0 in range(0, wfs.shape[1], CH_BLOCK):
        x = wfs[:, c0:c0 + CH_BLOCK].reshape(n, -1).astype(np.float64)  # (n_still, n_block)
        gram += x @ x.T
    e = np.diag(gram)
    l2 = np.sqrt(np.maximum(e[:, None] + e[None, :] - 2 * gram, 0))     # (n_still, n_still) L2 distances
    i_med = int(np.argmin(l2.sum(1)))
    ref = wfs[i_med].copy()                                             # (n_ch, n_sample)
    e_ref = (ref.astype(np.float64) ** 2).sum(0)                        # (n_sample,) reference energy per sample
    coh = (wfs.mean(0, dtype=np.float64) ** 2).sum(0)                   # (n_sample,) energy of the mean still pulse
    inc = wfs.var(0, dtype=np.float64).sum(0)                           # (n_sample,) pulse-to-pulse variance
    d_still = ((wfs - ref[None]).astype(np.float64) ** 2).sum(1)        # (n_still, n_sample)
    del wfs
    d = gt["wfs/interrogation"]
    d_motion = np.empty((d.shape[0], d.shape[2]))                       # (n_motion, n_sample)
    for i in range(0, d.shape[0], CHUNK):
        w = d[i:i + CHUNK].astype(np.float32)                           # (chunk, n_ch, n_sample)
        d_motion[i:i + CHUNK] = ((w - ref[None]) ** 2).sum(1, dtype=np.float64)
    d_still = np.delete(d_still, i_med, axis=0)
    e_gate = np.array([e_ref[s].sum() for s in sl])                     # (n_gate,)
    return dict(still=np.stack([d_still[:, s].sum(1) for s in sl]) / e_gate[:, None],
                motion=np.stack([d_motion[:, s].sum(1) for s in sl]) / e_gate[:, None],
                share=e_gate / e_ref.sum(), snr=np.array([coh[s].sum() / inc[s].sum() for s in sl]), i_medoid=i_med,
                focal_start_us=rx_start_us + int(np.argmax(e_ref > FOCAL_FRAC * e_ref.max())) / fs_mhz)


def load_run(path: str, interp_magnitude: bool) -> dict:
    """Read one run: per-gate distances, floors, pulse times and the logged pose at each pulse.

    The logged fiducial displacement and tilt at a pulse are looked up as the other analyses of
    the same experiment do, so their numbers are reproduced: experiment 3 interpolates the logged
    MAGNITUDE (`derive_exp3_stationary_focus.vpets_onsets`), experiment 2 takes the magnitude of
    the interpolated COMPONENTS (`resp_vpets_study.load`). The two differ by a few um at the onset
    because the log noise changes sign between samples; `material_motion_um` always uses components.

    :param path: run file below `paper_style.RAW_DIR`.
    :param interp_magnitude: True for the experiment 3 lookup, False for the experiment 2 lookup.
    :returns: `gate_energies` plus mu, sigma ((n_gate,)), t ((n_pls,) s, arm clock from the start
              of the motion trajectory, lag included), p_um, rot_rad ((n_pls, 3), element-table
              frame, relative to the still recording), fid_um, tilt_deg ((n_pls,)).
    """
    with h5py.File(os.path.join(paper_style.RAW_DIR, path), "r") as f:
        r = gate_energies(f)
        gt = f["phases/test"]
        bt = gt["board_t"][:, 0]
        t_abs = float(gt["segments/host_t_after"][0]) + (bt - bt[0])    # (n_pls,) host clock
        a = f["arm_log"]
        t_arm, p_m, rv = a["host_t"][:], a["p_m"][:], a["rotvec"][:]
        sr = json.loads(f["phases/reference"].attrs["stream_result"])
        t_start = json.loads(gt.attrs["stream_result"])["t_first"]
    m_home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
    # frame correction: logged array frame -> element-table frame
    p_um = paper_style.to_element_frame(p_m - p_m[m_home].mean(0)) * 1e6        # (n_arm, 3)
    rot = paper_style.to_element_frame(rv - rv[m_home].mean(0))                 # (n_arm, 3) rad
    t = t_abs + LAG_S
    r["p_um"] = np.stack([np.interp(t, t_arm, p_um[:, i]) for i in range(3)], 1)   # (n_pls, 3)
    r["rot_rad"] = np.stack([np.interp(t, t_arm, rot[:, i]) for i in range(3)], 1)  # (n_pls, 3)
    if interp_magnitude:
        fid_um, tilt_rad = np.interp(t, t_arm, np.linalg.norm(p_um, axis=1)), np.interp(t, t_arm, np.linalg.norm(rot, axis=1))
    else:
        fid_um, tilt_rad = np.linalg.norm(r["p_um"], axis=1), np.linalg.norm(r["rot_rad"], axis=1)
    r.update(t=t - t_start, fid_um=fid_um, tilt_deg=np.rad2deg(tilt_rad), mu=r["still"].mean(1), sigma=r["still"].std(1))
    tiling = np.array([g[3] for g in GATES])
    r["tiling_err"] = float(np.abs((r["share"][tiling, None] * r["motion"][tiling]).sum(0) - r["motion"][I_WHOLE]).max())
    return r


def material_motion_um(r: dict, i: int, lever: np.ndarray) -> np.ndarray:
    """Logged motion of on-axis material at given distances in front of the focus, at one pulse.

    :param r: run from `load_run`.
    :param i: pulse index.
    :param lever: (n,) mm in front of the focus (toward the array, -z of the element-table frame).
    :returns: (n,) um, |p + w x r|.
    """
    arm = np.stack([np.zeros_like(lever), np.zeros_like(lever), -lever * 1e3], 1)   # (n, 3) um
    return np.linalg.norm(r["p_um"][i] + np.cross(r["rot_rad"][i], arm), axis=1)


def exp3_detections(r: dict, lever: np.ndarray) -> tuple:
    """Per gate and threshold, the detection on the spiral out of one cone-pivot run.

    :param r: run from `load_run`.
    :param lever: (n_gate, 3) mm, from `lever_mm`.
    :returns: (det (n_gate, n_k, 4): pulse index, time s, tilt deg, fiducial um; motion
              (n_gate, n_k, 3) um at the gate's near edge, centre, far edge; rot (n_gate, n_k) um).
              NaN where a gate is never detected.
    """
    n_g = len(GATES)
    det, motion, rot = np.full((n_g, len(K_ONSET), 4), np.nan), np.full((n_g, len(K_ONSET), 3), np.nan), np.full((n_g, len(K_ONSET)), np.nan)
    for g in range(n_g):
        for j, k in enumerate(K_ONSET):
            over = r["motion"][g] > r["mu"][g] + k * r["sigma"][g]
            i = first_run(over, 0, len(over))
            if i < 0:
                continue
            det[g, j] = i, r["t"][i], r["tilt_deg"][i], r["fid_um"][i]
            motion[g, j] = material_motion_um(r, i, lever[g])
            rot[g, j] = abs(lever[g, 1]) * 1e3 * np.deg2rad(r["tilt_deg"][i])
    return det, motion, rot


def exp2_detections(r: dict) -> tuple:
    """Per gate, threshold and breath, the detection after the logged departure of one respiration run.

    :param r: run from `load_run`.
    :returns: (det (n_gate, n_k, n_breath, 4): pulse index, delay ms, logged 3-D displacement um,
              early flag; NaN where not detected, i_dep (n_breath,) departure pulse index).
    """
    dist_mm = r["fid_um"] * 1e-3
    _, breath = progress(dict(t=r["t"], phase=np.ones(len(dist_mm), int), pos_mm=r["p_um"] * 1e-3, dist_mm=dist_mm))
    n_b = int(breath.max()) + 1
    det, i_dep = np.full((len(GATES), len(K_ONSET), n_b, 4), np.nan), np.empty(n_b, int)
    for b in range(n_b):
        i_b = int(np.flatnonzero(breath == b)[0])                       # first pulse beyond BREATH_MM
        i_dep[b] = int(np.flatnonzero(dist_mm[:i_b] < DEPART_MM)[-1]) + 1
        i0 = int(np.searchsorted(r["t"], r["t"][i_dep[b]] - SEARCH_S))
        for g in range(len(GATES)):
            for j, k in enumerate(K_ONSET):
                i = first_run(r["motion"][g] > r["mu"][g] + k * r["sigma"][g], i0, i_b + 200)
                if i >= 0:
                    det[g, j, b] = i, 1e3 * (r["t"][i] - r["t"][i_dep[b]]), r["fid_um"][i], i < i_dep[b]
    return det, i_dep


def lead_table(det_t: np.ndarray, det_x: np.ndarray) -> tuple:
    """How nearly the gates of `COMPARE` detect together on each onset.

    :param det_t: (n_gate, n_onset) detection time of each gate, any unit; NaN = not detected.
    :param det_x: (n_gate, n_onset) logged displacement at each gate's detection, um.
    :returns: (spread (n_onset, 2): largest minus smallest detection time and displacement over
              the `COMPARE` gates; lead (n_gate, 3): onsets on which the gate detects before,
              on the same pulse as, and after the focal gate).
    """
    spread = np.stack([np.ptp(det_t[list(COMPARE)], axis=0), np.ptp(det_x[list(COMPARE)], axis=0)], 1)
    dt = det_t - det_t[I_FOCAL]                                         # (n_gate, n_onset)
    return spread, np.stack([(dt < 0).sum(1), (dt == 0).sum(1), (dt > 0).sum(1)], 1)


def med_range(x: np.ndarray) -> str:
    """Median [min, max] of the finite values of x, as text."""
    x = x[np.isfinite(x)]
    return "%4.0f [%4.0f, %4.0f]" % (np.median(x), x.min(), x.max()) if len(x) else "   -"


def main() -> None:
    """Write the table and print the caption numbers."""
    lever = lever_mm()                                                  # (n_gate, 3)
    names = [g[0] for g in GATES]
    i_k = K_ONSET.index(K_PLOT)
    out = dict(gate_names=np.array(names), gate_us=np.array([g[1:3] for g in GATES]), gate_tiling=np.array([g[3] for g in GATES]),
               lever_mm=lever, k=np.array(K_ONSET), k_plot=K_PLOT, runs3=np.array(EXP3_RUNS), runs2=np.array(list(EXP2_FILES)),
               lag_s=LAG_S, focal_echo_us=FOCAL_ECHO_US, sound_speed_m_s=SOUND_SPEED_M_S, low_share=LOW_SHARE,
               depart_mm=DEPART_MM, n_consec=N_CONSEC, i_focal=I_FOCAL, i_whole=I_WHOLE, compare=np.array(COMPARE),
               held_deg=HELD_DEG, far_mm=FAR_MM)
    per = {key: [] for key in ("focal_start_us", "medoid_index", "tiling_err", "e3_det", "e3_motion_um", "e3_rot_um",
                               "e2_det", "e2_dep_idx", "e2_dep_t", "e2_tilt_max_deg", "e3_held", "e2_far", "e2_spread", "e2_lead", "e3_lead")}
    shares = []
    for label, path in [(s, EXP3_FILE % s) for s in EXP3_RUNS] + list(EXP2_FILES.items()):
        r = load_run(path, interp_magnitude=label in EXP3_RUNS)
        shares.append(r["share"])
        for key in ("share", "mu", "sigma", "snr"):
            out["%s_%s" % (key, label)] = r[key]
        out["t_" + label] = r["t"].astype(np.float32)
        out["dist_" + label] = r["motion"].astype(np.float32)
        out["tilt_" + label] = r["tilt_deg"].astype(np.float32)
        out["fid_um_" + label] = r["fid_um"].astype(np.float32)
        for key in ("focal_start_us", "tiling_err"):
            per[key].append(r[key])
        per["medoid_index"].append(r["i_medoid"])
        print("\nrun %s: medoid index %d, %d motion pulses, focal echo starts %.1f us, tiling check max |sum - whole| %.2e" % (
            label, r["i_medoid"], r["motion"].shape[1], r["focal_start_us"], r["tiling_err"]))
        print("  gate      share     snr    mu_rest  sigma_rest   lever mm (near, centre, far)")
        for g, name in enumerate(names):
            print("  %s  %.5f  %6.1f   %.4f   %.4f     %5.1f %5.1f %5.1f" % (name, r["share"][g], r["snr"][g], r["mu"][g], r["sigma"][g], *lever[g]))
        if label in EXP3_RUNS:
            det, motion, rot = exp3_detections(r, lever)
            per["e3_det"].append(det)
            per["e3_motion_um"].append(motion)
            per["e3_rot_um"].append(rot)
            for j, k in enumerate(K_ONSET):
                print("  %2d SD: gate, pulse, t s, tilt deg, fiducial um | material motion um (near, centre, far) | rotation part um" % k)
                for g, name in enumerate(names):
                    print("     %s  %5.0f  %5.2f  %.4f  %4.0f | %4.0f %4.0f %4.0f | %4.0f%s" % (
                        name, *det[g, j], *motion[g, j], rot[g, j], "   (after the spiral out)" if det[g, j, 1] > RAMP_S else ""))
            held = r["tilt_deg"] > HELD_DEG
            per["e3_held"].append(np.percentile(r["motion"][:, held], [50, 25, 75], axis=1).T)
            per["e3_lead"].append(lead_table(det[:, i_k, 1:2], det[:, i_k, 3:4])[1])
            print("  held tilt, normalised distance median [25th, 75th] per gate: " + "; ".join(
                "%s %.2f [%.2f, %.2f]" % (name, *per["e3_held"][-1][g]) for g, name in enumerate(names)))
        else:
            det, i_dep = exp2_detections(r)
            per["e2_det"].append(det)
            per["e2_dep_idx"].append(i_dep)
            per["e2_dep_t"].append(r["t"][i_dep])
            per["e2_tilt_max_deg"].append(r["tilt_deg"].max())
            print("  %d breaths; largest logged rotation %.3f deg" % (len(i_dep), r["tilt_deg"].max()))
            for j, k in enumerate(K_ONSET):
                print("  %2d SD: gate, n detected, early | displacement um median [range] | delay ms median [range] | delay minus focal gate ms median [range]" % k)
                for g, name in enumerate(names):
                    print("     %s  %2d  %2d | %s | %s | %s" % (
                        name, np.isfinite(det[g, j, :, 0]).sum(), np.nansum(det[g, j, :, 3]), med_range(det[g, j, :, 2]),
                        med_range(det[g, j, :, 1]), med_range(det[g, j, :, 1] - det[I_FOCAL, j, :, 1])))
            far = r["fid_um"] > FAR_MM * 1e3
            per["e2_far"].append(np.percentile(r["motion"][:, far], [50, 25, 75], axis=1).T)
            spread, lead = lead_table(det[:, i_k, :, 1], det[:, i_k, :, 2])
            per["e2_spread"].append(spread)
            per["e2_lead"].append(lead)
            print("  beyond %.0f mm, normalised distance median [25th, 75th] per gate: " % FAR_MM + "; ".join(
                "%s %.2f [%.2f, %.2f]" % (name, *per["e2_far"][-1][g]) for g, name in enumerate(names)))
            print("  10 SD, gates %s: spread within a breath of the delay %s ms, of the displacement %s um" % (
                ", ".join(names[g] for g in COMPARE), med_range(spread[:, 0]), med_range(spread[:, 1])))
            print("  10 SD, breaths detected before / with / after the focal gate: " + "; ".join(
                "%s %d/%d/%d" % (names[g], *lead[g]) for g in range(len(names))))
    out.update({key: np.array(v) for key, v in per.items()})
    out["low_energy"] = np.mean(shares, axis=0) < LOW_SHARE
    # drawn breath: run A, the breath whose whole-record 10 SD detection displacement is nearest the run's median
    d = out["e2_det"][0, I_WHOLE, i_k, :, 2]
    out.update(plot_run2="A", plot_breath=int(np.nanargmin(np.abs(d - np.nanmedian(d)))))
    print("\ndrawn breath: run A, breath %d (0-based)" % out["plot_breath"])
    np.savez(paper_style.derived("exp3_gates.npz"), **out)


if __name__ == "__main__":
    main()
