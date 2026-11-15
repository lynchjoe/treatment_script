"""Legacy pivot analysis (formerly the experiment 3 analysis; reads legacy_pivot.py files only): VPETS detection while the phantom pivots about the focus, from run files only.

Per test phase (``<unit>_test``, reference = its ``<unit>_ref`` phase, conditions as in
legacy_pivot.py). LIVE runs (board norms only) give everything that needs just the
score: first detection vs angle, residual focal translation and material displacement at
that moment, P(detect) vs angle, lever arm, k sweep and matched specificity on the stored
scores, the reference chosen at acquisition and its logged pose, and a split of the board
values by element ring (``ch_vals``). RAW runs add the time-gate split, the receive-focused
focal score and the full-aperture (E9) analysis; what a live run skipped is listed in the
output. Given a LIVE and a RAW run of the same motion id (runfile.paired_run_path names),
the commanded-path hashes, the agreement of the two LOGGED paths (aligned at motion onset;
the runs are not simultaneous) and the detection values are compared (legacy_pivot_pairs.json).

- Ground truth from the LOGGED pose (common/sync.py align_phase): signed rotation angle about
  the condition axis, residual translation of the phantom point |p|, and the displacement
  |(R - I) q + p| of material at fixed phantom points q (receive-window edges, phantom faces,
  a lateral point). The residual is fitted as p = (R - I) e: -e is the effective pivot
  location relative to the phantom point that the logged motion implies. The logged pose is
  computed with the calibration's TCP -> phantom-point offset, so an error in that offset is
  INVISIBLE here: the true focal material then moves by theta x (offset error) while the log
  shows ~0. The ``misset`` condition shows what such an error does to the data.
- The reference is the one the boards held (live) or the same acquisition rule
  config.LIVE_REF_RULE applied offline (raw, vpets.choose_reference). A medoid of a phase that
  holds moved pulses can be a slightly moved pulse, so its logged pose is
  reported (``reference_pose``) with the specificity at that pose. Matched-specificity
  thresholds: ``refspec`` from the REFERENCE phase's holds at home (no test labels), and
  ``oracle_spec`` tuned on the test phase's own holds (an oracle upper bound, labelled so).
  NaN scores (missing board value) count as moved (``n_invalid``). Angles and displacements
  stay relative to home.
- Receive-focused focal score ``beam_focal``: every element is R from the focus, so the
  channel sum after undoing the sync-lag offsets is the signal focused there on receive; its
  distance inside the focal gate is the most focus-selective part of the split.
- Mechanism split: the VPETS distance is a sum over channels and samples, so it splits
  exactly into a focal time gate (FOCAL_GATE_HALF_S around the focal-echo time of each
  channel, sync-lag offset applied), the pre-focal rest and the post-focal rest, optionally
  per element ring. Each part gets its threshold from the same rule (vpets
  upper_cluster_threshold, same k) applied to the same part of the reference phase, distances
  to the same medoid record. A part whose reference-phase distances are pure noise gets a
  threshold inside its noise (high false-alarm rate), so every part is also reported at
  matched specificity (refspec, and oracle_spec as an upper bound).
- What the split shows: which part of the record changes first as the angle grows. A time
  gate on raw element data is a RANGE gate per element, not a lateral one: the focal gate
  also holds material at the focal range off the axis, which moves by (lateral distance) x
  theta. Pre/post-focal changes are direct echoes of moving material inside the window. A
  focal-gate change can be (i) aberration of the focal echo by moved overlying material
  (needs a phantom/water sound-speed contrast) or (ii) the motion of that off-axis material;
  the split alone does not separate (i) from (ii). E9 (full aperture, one focus) has the
  narrowest focal region, so its focal gate is the cleanest test; the interrogation pulse has
  8 foci spread over about +-12 mm (config.INTERROG_LOC_MM), so its focal gate is wider in
  effect. The synthetic source has no sound-speed contrast: aberration cannot appear in dry runs.
- Matched-translation comparison (``match_<axis>`` vs ``pivot_<axis>``): detection versus
  displacement for the translation and versus r * theta for the rotation; the effective lever
  arm r_eff = (displacement at first detection, translation) / (angle at first detection,
  rotation) is the distance from the pivot at which material moved as far as a whole-phantom
  translation needs to be detected.

Outputs (``data/<run-name>/figures/`` next to the run file unless ``--out``): fig8_<phase>
(score and decision vs time, angle and residual focal translation on the same time axis),
p_detect_vs_angle, gate_split_<phase>, match_<axis>, staircase (if present), legacy_pivot_summary.json
and legacy_pivot_first_detection.csv.

    ~/.venvs/vpets_in_vitro/bin/python legacy_pivot_analysis.py save_data/13Nov26/legacy_pivot_pivot_x_live_100hz_*.h5 \
        save_data/13Nov26/legacy_pivot_pivot_x_raw_10hz_*.h5
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import config as C, figstyle, runfile, sync, vpets as V  # noqa: E402
from common.geometry import R_to_rotvec, rot_angle  # noqa: E402

EVENT              = "interrogation"                        # VPETS event (E0)
E9_EVENT_NAMES     = ("full", "E9", "e9", "e9_full")        # full-aperture focused event (speckle_events), first found wins

K_DEFAULT          = 1.0                                    # threshold multiplier (resp_gating_host.py used 1)
K_SWEEP            = np.round(np.linspace(-1.0, 3.0, 17), 3)
SPEC_TARGET        = 0.95                                   # matched specificity: "oracle" (test holds) and "refspec" (reference-phase holds)
HOME_TOL_M         = 0.25e-3                                # m, "at home" for specificity: |p| <= this ...
HOME_TOL_RAD       = np.deg2rad(0.02)                       # rad, ... and rotation angle <= this
HOME_TOL_RAD_SWEEP = np.deg2rad([0.01, 0.02, 0.05, 0.1])    # rad, specificity also reported against these

FOCAL_GATE_HALF_S  = 7e-6                                   # s, focal gate half-width (+-5.2 mm of range)
FOCAL_GATE_OFFSET_S = 0.0                                   # s, added to the geometric focal-echo time; calibrate from data
ELEMENT_RINGS      = True                                   # also split by inner/outer element ring (median polar angle)

EXC_ON_RAD         = np.deg2rad(0.01)                       # rad, an excursion starts when the angle exceeds this
EXC_ON_M           = 10e-6                                  # m, same for the translation conditions
EXC_MIN_PULSES     = 3                                      # shorter excursions are ignored
PRE_WINDOW_S       = 0.5                                    # s before each excursion counted as "detections before motion"
N_CONSEC           = 1                                      # first detection = first run of this many "moved" pulses
FOCAL_MOVE_TOL_M   = 0.25e-3                                # m, lead = time from first detection to |p| >= this

ANGLE_BIN_RAD      = np.deg2rad(0.1)                        # rad, detection-probability bins
DISP_BIN_M         = 0.1e-3                                 # m
STAIR_LEVEL_TOL    = 0.1                                    # fraction of a level (min EXC_ON_RAD) that counts as "at" it

PHANTOM_FACE_Z_M   = (-0.05, 0.05)                          # m, phantom faces on the acoustic axis (assumes the 10 cm side along z)
LATERAL_POINT_M    = 0.02                                   # m, an off-axis point at the focal depth (array x)

CHUNK              = 128                                    # pulses per distance block
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "legacy_pivot_analysis")



# ---- geometry of the record -------------------------------------------------------
def focal_echo_time_s(ev, el_xyz: np.ndarray | None = None, c: float = C.SOUND_SPEED_M_S,
                      radius_m: float = C.ARRAY_RADIUS_M) -> float:
    """Focal-echo time of an event from its time zero: mean over transmitting elements of
    (fire cursor + steering delay) + 2 R / c, the synthetic model's convention
    (common/synthetic.py:113-121); the hardware convention is unverified, hence
    FOCAL_GATE_OFFSET_S.

    :param ev: event
    :type ev: array_io.EventSpec
    :param el_xyz: element positions by global index, (n_el, 3) m; None ignores steering delays
    :type el_xyz: ndarray or None
    :param c: sound speed, m/s
    :type c: float
    :param radius_m: array radius, m
    :type radius_m: float
    :returns: time, s
    :rtype: float
    """
    t, w = [], []
    for g in ev.tx:
        d0 = 0.0
        if g.focus_m is not None and el_xyz is not None:
            d = np.linalg.norm(el_xyz[np.asarray(g.elements, int)] - np.asarray(g.focus_m), axis=1)
            d0 = float(np.mean(d.max() - d)) / c
        if g.delays_s is not None:
            d0 += float(np.mean(g.delays_s))
        t.append(g.at_s + d0)
        w.append(len(g.elements))
    return float(np.average(t, weights=w)) + 2.0 * radius_m / c + FOCAL_GATE_OFFSET_S


def window_depths_m(ev, c: float = C.SOUND_SPEED_M_S, radius_m: float = C.ARRAY_RADIUS_M) -> tuple[float, float]:
    """On-axis z (A frame, 0 = focus, < 0 = array side) of the first and last receive sample.

    :param ev: event
    :type ev: array_io.EventSpec
    :returns: (z_near, z_far), m
    :rtype: tuple of float
    """
    return c * ev.rx_start_s / 2.0 - radius_m, c * (ev.rx_start_s + ev.rx_duration_s) / 2.0 - radius_m


def gate_masks(ev, channels, t_focal_s: float, half_s: float = FOCAL_GATE_HALF_S,
               rings: bool = ELEMENT_RINGS) -> tuple[list[str], np.ndarray]:
    """Sample masks splitting each record into focal / pre / post time gates (and rings).

    Sample n of channel e is at rx_start + n / fs - rx_offset_e after the event's time zero
    (common/array_io.py:88-96, synthetic.py:191).

    :param ev: event
    :type ev: array_io.EventSpec
    :param channels: stored channels
    :type channels: array_io.ChannelMap
    :param t_focal_s: focal-echo time, s
    :type t_focal_s: float
    :param half_s: focal gate half-width, s
    :type half_s: float
    :param rings: add focal/pre/post x inner/outer ring masks
    :type rings: bool
    :returns: names ("full", "focal", "pre", "post", ...), masks (n_masks, n_ch, n_samples) float64
    :rtype: tuple
    """
    t = ev.rx_start_s + np.arange(ev.n_samples)[None, :] / ev.fs_hz - channels.rx_offset_s()[:, None]
    gates = {"focal": np.abs(t - t_focal_s) <= half_s, "pre": t < t_focal_s - half_s, "post": t > t_focal_s + half_s}
    names = ["full"] + list(gates)
    masks = [np.ones_like(gates["focal"])] + list(gates.values())
    if rings:
        xyz = channels.xyz_m
        polar = np.arccos(np.clip(-xyz[:, 2] / np.linalg.norm(xyz, axis=1), -1, 1))
        inner = polar <= np.median(polar)
        for ring, sel in (("inner", inner), ("outer", ~inner)):
            for g, m in gates.items():
                names.append(f"{g}_{ring}")
                masks.append(m & sel[:, None])
    return names, np.stack(masks).astype(np.float64)


def beam_setup(ev, channels, t_focal_s: float, half_s: float = FOCAL_GATE_HALF_S) -> tuple[np.ndarray, np.ndarray]:
    """Receive focusing at the focus: every element is R from it, so the beamformed focal signal
    is the channel sum after undoing each record's sync-lag offset (array_io.py:88-96), done as
    a Fourier fractional shift (offsets are 20 ns ticks, samples 200 ns).

    :returns: phase ramps (n_ch, n_freq) complex, gate (n_samples,) bool on the aligned time base
    :rtype: tuple of ndarray
    """
    f = np.fft.rfftfreq(ev.n_samples, 1.0 / ev.fs_hz)
    ramp = np.exp(2j * np.pi * f[None, :] * channels.rx_offset_s()[:, None])
    t = ev.rx_start_s + np.arange(ev.n_samples) / ev.fs_hz
    return ramp, np.abs(t - t_focal_s) <= half_s


def beam(w: np.ndarray, ramp: np.ndarray, gate: np.ndarray) -> np.ndarray:
    """Receive-focused focal signal of records ``w`` inside the gate.

    :param w: records, (b, n_ch, n_samples)
    :type w: ndarray
    :returns: (b, n_gate) float64
    :rtype: ndarray
    """
    W = np.fft.rfft(np.asarray(w, np.float64), axis=-1) * ramp
    return np.fft.irfft(W.sum(axis=-2), n=w.shape[-1], axis=-1)[..., gate]


def gated_distances(wfs, ref_wf: np.ndarray, masks: np.ndarray, idx: np.ndarray | None = None,
                    bsetup: tuple | None = None) -> np.ndarray:
    """Squared distance to ``ref_wf`` restricted to each mask, int64 differences (vpets.py:5-12),
    plus (with ``bsetup``) the squared distance of the receive-focused focal signals as a last column.

    :param wfs: records, (n, n_ch, n_samples) int16 array or h5py dataset
    :type wfs: ndarray or h5py.Dataset
    :param ref_wf: reference record, (n_ch, n_samples)
    :type ref_wf: ndarray
    :param masks: (n_masks, n_ch, n_samples) 0/1
    :type masks: ndarray
    :param idx: sorted rows to use (default all)
    :type idx: ndarray or None
    :param bsetup: beam_setup() output or None
    :type bsetup: tuple or None
    :returns: distances, (n, n_masks [+ 1]) float64 (mask columns exact integers below 2^53)
    :rtype: ndarray
    """
    idx = np.arange(len(wfs)) if idx is None else np.asarray(idx, int)
    r = np.asarray(ref_wf).astype(np.int64)
    rb = beam(r[None], *bsetup)[0] if bsetup is not None else None
    out = np.empty((len(idx), len(masks) + (bsetup is not None)))
    for s in range(0, len(idx), CHUNK):
        w = np.asarray(wfs[idx[s:s + CHUNK]])
        d = w.astype(np.int64) - r
        out[s:s + CHUNK, :len(masks)] = np.einsum("bcs,gcs->bg", (d * d).astype(np.float64), masks)
        if bsetup is not None:
            out[s:s + CHUNK, -1] = np.sum((beam(w, *bsetup) - rb) ** 2, axis=1)
    return out


# ---- ground truth -------------------------------------------------------------------
def material_points(ev) -> dict:
    """Fixed phantom points (home positions in A) whose displacement is reported.

    :param ev: VPETS event (its receive window sets the edges)
    :type ev: array_io.EventSpec
    :returns: name -> (3,) m
    :rtype: dict
    """
    zn, zf = window_depths_m(ev)
    return {"window_near": np.array([0, 0, zn]), "window_far": np.array([0, 0, zf]),
            "face_near": np.array([0, 0, PHANTOM_FACE_Z_M[0]]), "face_far": np.array([0, 0, PHANTOM_FACE_Z_M[1]]),
            "lateral_x": np.array([LATERAL_POINT_M, 0, 0])}


def displacement(p: np.ndarray, R: np.ndarray, q: np.ndarray) -> np.ndarray:
    """|R q + p - q| for each state.

    :param p: positions, (n, 3) m
    :type p: ndarray
    :param R: rotations, (n, 3, 3)
    :type R: ndarray
    :param q: home position of the material point, (3,) m
    :type q: ndarray
    :returns: displacement, (n,) m
    :rtype: ndarray
    """
    return np.linalg.norm(np.einsum("nij,j->ni", R, q) + p - q, axis=1)


def effective_pivot(p: np.ndarray, R: np.ndarray, min_angle_rad: float = np.deg2rad(0.1)) -> dict:
    """Least-squares e in p = (R - I) e over states rotated by more than ``min_angle_rad``;
    -e is the pivot location relative to the phantom point. With one rotation axis only the
    component perpendicular to it is identifiable (minimum-norm solution).

    :param p: logged positions, (n, 3) m
    :type p: ndarray
    :param R: logged rotations, (n, 3, 3)
    :type R: ndarray
    :param min_angle_rad: rotation needed for a state to be used, rad
    :type min_angle_rad: float
    :returns: pivot_m (3,), rms residual after the fit, n used
    :rtype: dict
    """
    ok = np.isfinite(p).all(axis=1) & (rot_angle(R) > min_angle_rad)
    if ok.sum() < 3:
        return {"pivot_m": [np.nan] * 3, "fit_rms_m": np.nan, "n": int(ok.sum())}
    A = (R[ok] - np.eye(3)).reshape(-1, 3)
    b = p[ok].reshape(-1)
    e, *_ = np.linalg.lstsq(A, b, rcond=1e-6)
    res = (A @ e - b).reshape(-1, 3)
    return {"pivot_m": (-e).tolist(), "fit_rms_m": float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))), "n": int(ok.sum())}


def excursions(x: np.ndarray, on: float) -> list[tuple[int, int, int]]:
    """Runs where ``x`` > ``on``: (start, peak, end) indices, end exclusive.

    :param x: excursion variable (|angle| or |p|), (n,)
    :type x: ndarray
    :param on: start threshold
    :type on: float
    :returns: excursions
    :rtype: list of tuple
    """
    above = np.nan_to_num(x, nan=0.0) > on
    edges = np.diff(np.r_[0, above.astype(int), 0])
    out = []
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if e - s >= EXC_MIN_PULSES:
            out.append((int(s), int(s + np.nanargmax(x[s:e])), int(e)))
    return out


def first_run(moved: np.ndarray, n: int = N_CONSEC) -> int:
    """Index of the first run of ``n`` consecutive True, or -1.

    :param moved: decisions, (m,) bool
    :type moved: ndarray
    :param n: run length
    :type n: int
    :returns: index
    :rtype: int
    """
    if len(moved) < n:
        return -1
    run = np.convolve(moved.astype(int), np.ones(n, int), "valid") == n
    hit = np.flatnonzero(run)
    return int(hit[0]) if hit.size else -1


def _fmt(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return [_fmt(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_fmt(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _fmt(x) for k, x in v.items()}
    return v


# ---- one test phase -----------------------------------------------------------------
def ring_masks(channels) -> np.ndarray:
    """Inner / outer element ring (median polar angle about the acoustic axis), (2, n_ch) bool."""
    xyz = channels.xyz_m
    polar = np.arccos(np.clip(-xyz[:, 2] / np.linalg.norm(xyz, axis=1), -1, 1))
    inner = polar <= np.median(polar)
    return np.stack([inner, ~inner])


def _ref_set_distances(ds_ref, ref, masks: np.ndarray, bsetup=None) -> np.ndarray:
    """Distances of the reference set (reference itself excluded) to the reference, per mask."""
    keep = np.asarray(ref.set_idx)[np.asarray(ref.set_idx) != ref.index]
    return gated_distances(ds_ref, ref.wf, masks, keep, bsetup)


def score_event_raw(rf, test_name: str, ev_name: str, el_xyz: np.ndarray | None, half_s: float,
                    latency_s: float | None) -> dict | None:
    """RAW run: full, time-gated, ring and receive-focused distances of one event's test
    pulses to the reference chosen by the acquisition rule (config.LIVE_REF_RULE, through
    vpets.choose_reference, which subsamples large sets), thresholds from the same parts of
    the reference phase.

    :returns: names, scores (n, n_parts), thr_fn, reference pose, ...; None if the event is absent
    :rtype: dict or None
    """
    test = rf.phase(test_name)
    if ev_name not in test.event_names or not test.reference_phase:
        return None
    ref_ph = rf.phase(test.reference_phase)
    if ev_name not in ref_ph.event_names:
        return None
    ev = test.events[test.event_names.index(ev_name)]
    t_focal = focal_echo_time_s(ev, el_xyz)
    names, masks = gate_masks(ev, rf.channels, t_focal, half_s)
    ds_ref = ref_ph.wfs_dataset(ev_name)
    _, rp, rR = sync.align_phase(rf, test.reference_phase, latency_s).for_event(ref_ph.event_names.index(ev_name))
    ref = V.choose_reference(ds_ref, C.LIVE_REF_RULE, rp, rR, C.LIVE_HOME_TOL_M, C.LIVE_HOME_TOL_RAD)
    p_ref, R_ref = V.reference_pose(ref, rp, rR)
    keep = np.asarray(ref.set_idx)[np.asarray(ref.set_idx) != ref.index]
    ref_still = ~V.truth_moved(rp[keep], rR[keep], HOME_TOL_M, HOME_TOL_RAD)
    bs = beam_setup(ev, rf.channels, t_focal, half_s)
    order = list(range(4)) + [len(masks)] + list(range(4, len(masks)))   # beam_focal after full/focal/pre/post
    names = names[:4] + ["beam_focal"] + names[4:]
    d_ref = _ref_set_distances(ds_ref, ref, masks, bs)[:, order]
    sc = gated_distances(test.wfs_dataset(ev_name), ref.wf, masks, None, bs)[:, order]
    rw = ref.wf.astype(np.float64)
    energy = np.r_[np.einsum("cs,gcs->g", rw ** 2, masks), np.sum(beam(rw[None], *bs) ** 2)][order]
    frac = np.r_[masks.sum(axis=(1, 2)) / masks[0].sum(), bs[1].mean()][order]
    return {"event": ev_name, "names": names, "scores": sc, "d_ref": d_ref, "t_focal_s": t_focal,
            "ref_set_n": int(len(ref.set_idx)), "ref_total_n": int(len(ds_ref)), "gate_frac": frac, "ev": ev,
            "ref_energy": energy, "ref_index": ref.index, "ref_rule": ref.rule, "ref_phase": test.reference_phase,
            "p_ref": p_ref, "R_ref": R_ref, "ref_still": ref_still}


def score_event_live(rf, test_name: str) -> dict | None:
    """LIVE run: the stored board score (sum of the per-channel norms against the reference the
    host chose at acquisition) and its split by element ring from ``ch_vals``; thresholds from
    the stored reference-phase distances (vpets.reference_from_live) and, per ring, from the
    saved reference-phase waveforms against the stored reference record.

    :returns: as score_event_raw; None if the phase has no live data
    :rtype: dict or None
    """
    test = rf.phase(test_name)
    live = test.live
    if not live or not test.reference_phase:
        return None
    ref_ph = rf.phase(test.reference_phase)
    info = ref_ph.live_reference
    if info is None:
        return None
    ref = V.reference_from_live(info)
    ev = ref_ph.events[ref_ph.event_names.index(EVENT)]
    rings = ring_masks(rf.channels)
    ch = np.asarray(live["ch_vals"], np.float64)
    sc = np.column_stack([np.asarray(live["score"], np.float64), ch @ rings[0], ch @ rings[1]])
    masks = np.repeat(rings[:, :, None], ev.n_samples, axis=2).astype(np.float64)
    d_ring = _ref_set_distances(ref_ph.wfs_dataset(EVENT), ref, masks)
    d_ref = np.column_stack([np.asarray(ref.d_set, float)[:len(d_ring)], d_ring])
    rw = ref.wf.astype(np.float64)
    energy = np.r_[np.sum(rw ** 2), np.einsum("cs,gcs->g", rw ** 2, masks)]
    keep = np.asarray(ref.set_idx)[np.asarray(ref.set_idx) != ref.index]
    _, rp, rR = sync.align_phase(rf, test.reference_phase).for_event(0)
    ref_still = ~V.truth_moved(rp[keep], rR[keep], HOME_TOL_M, HOME_TOL_RAD)[:len(d_ref)]
    rot = R_to_rotvec(np.eye(3)) if info.get("rotvec") is None else np.asarray(info["rotvec"], float)
    from common.geometry import rotvec_to_R
    return {"event": EVENT, "names": ["full", "ring_inner", "ring_outer"], "scores": sc, "d_ref": d_ref,
            "t_focal_s": np.nan, "ref_set_n": int(info.get("n_set", len(ref.set_idx))),
            "ref_total_n": int(len(ref_ph.wfs_dataset(EVENT))), "gate_frac": np.r_[1.0, rings.mean(axis=1)],
            "ev": ev, "ref_energy": energy, "ref_index": ref.index, "ref_rule": ref.rule,
            "ref_phase": test.reference_phase, "p_ref": np.asarray(info.get("p_m", np.zeros(3)), float),
            "R_ref": rotvec_to_R(rot), "ref_still": ref_still}


LIVE_SKIPPED = ("time-gate split (focal/pre/post)", "receive-focused focal score", "full-aperture (E9) analysis",
                "relative change per gate", "re-choosing the reference")


def analyse_phase(rf, test_name: str, el_xyz: np.ndarray | None, half_s: float,
                  latency_s: float | None = None) -> dict:
    """Everything for one test phase.

    :returns: per-phase results (arrays under "pulses", scalars elsewhere)
    :rtype: dict
    """
    test = rf.phase(test_name)
    meta = test.trajectory_meta
    al = sync.align_phase(rf, test_name, start_latency_s=latency_s)
    live = test.mode == C.MODE_LIVE
    out = {"phase": test_name, "unit": meta.get("unit", test_name[:-5]), "condition": meta.get("condition", test_name),
           "type": meta.get("type", "?"), "mode": test.mode, "prf_hz": test.prf_hz, "meta": meta, "sync": al.report,
           "events": {}, "skipped_live": list(LIVE_SKIPPED) if live else []}
    axis = np.asarray(meta.get("axis", (1, 0, 0)), float)
    translation = out["type"] == "match"
    e9 = None if live else next((n for n in E9_EVENT_NAMES if n in test.event_names), None)
    out["e9_event"] = e9
    for ev_name in [EVENT] + ([e9] if e9 else []):
        s = score_event_live(rf, test_name) if live else score_event_raw(rf, test_name, ev_name, el_xyz, half_s,
                                                                          latency_s)
        if s is None:
            continue
        t, p, R = al.for_event(0 if live else test.event_names.index(ev_name))
        good = np.isfinite(p).all(axis=1)
        theta = np.full(len(t), np.nan)
        theta[good] = R_to_rotvec(R[good]) @ axis
        ang = np.full(len(t), np.nan)
        ang[good] = rot_angle(R[good])
        pn = np.linalg.norm(p, axis=1)
        pts = {k: np.where(good, displacement(np.nan_to_num(p), np.where(good[:, None, None], R, np.eye(3)), q), np.nan)
               for k, q in material_points(s["ev"]).items()}
        x = pn if translation else np.abs(theta)
        # reference pose = logged pose of the reference pulse (need not be home); specificity is reported
        # both at that pose (decisions) and on the holds at home, which also set the matched-specificity thresholds
        p_ref, R_ref = s["p_ref"], s["R_ref"]
        if not (np.isfinite(p_ref).all() and np.isfinite(R_ref).all()):
            p_ref, R_ref = np.zeros(3), np.eye(3)
        d_ref = np.linalg.norm(np.nan_to_num(p, nan=np.inf) - p_ref, axis=1)
        a_ref = np.full(len(t), np.inf)
        a_ref[good] = rot_angle(np.swapaxes(R_ref, -1, -2) @ R[good])
        at_ref = good & (d_ref <= HOME_TOL_M) & (a_ref <= HOME_TOL_RAD)
        still = good & (pn <= HOME_TOL_M) & (ang <= HOME_TOL_RAD)    # at home: nothing moving, false-alarm baseline
        sc, names = s["scores"], s["names"]
        thr_fn = lambda k: np.array([float(V.upper_cluster_threshold(s["d_ref"][:, g], k)) for g in range(len(names))])
        thr = thr_fn(K_DEFAULT)
        invalid = ~np.isfinite(sc)                                    # missing board value: counts as moved
        moved = ~(sc <= thr[None, :])
        # ORACLE: threshold tuned on this test phase's own holds (truth labels from the logged pose)
        thr_or = np.array([V.threshold_at_specificity(sc[still & ~invalid[:, g], g], np.zeros((still & ~invalid[:, g]).sum(),
                                                      bool), SPEC_TARGET) if (still & ~invalid[:, g]).any() else np.nan
                           for g in range(len(names))])
        # non-oracle: same quantile of the REFERENCE phase's holds at home, applied to the test phase
        rs = s["ref_still"]
        thr_rs = np.array([float(np.quantile(s["d_ref"][rs, g], SPEC_TARGET, method="higher")) if rs.any() else np.nan
                           for g in range(len(names))])
        moved_or, moved_rs = ~(sc <= thr_or[None, :]), ~(sc <= thr_rs[None, :])
        rel = sc / (2.0 * np.maximum(s["ref_energy"], 1.0))[None, :]
        r = {"names": names, "t_focal_s": s["t_focal_s"],
             "reference_pose": {"phase": s["ref_phase"], "index": s["ref_index"], "rule": s["ref_rule"],
                                "offset_from_home_um": float(np.linalg.norm(p_ref) * 1e6),
                                "angle_from_home_deg": float(np.rad2deg(rot_angle(R_ref))),
                                "theta_about_axis_deg": float(np.rad2deg(R_to_rotvec(R_ref) @ axis))},
             "ref_set_n": s["ref_set_n"], "ref_total_n": s["ref_total_n"],
             "relative_change_at": relative_change_at(rel, x, names, translation),
             "relative_noise_floor": dict(zip(names, np.nanmedian(rel[still], axis=0) if still.any() else
                                              np.full(len(names), np.nan))),
             "gate_sample_fraction": dict(zip(names, s["gate_frac"])), "thr_rule": dict(zip(names, thr)),
             "thr_oracle_spec": dict(zip(names, thr_or)), "thr_refspec": dict(zip(names, thr_rs)),
             "specificity_refspec": {n: float(1 - moved_rs[still, g].mean()) if still.any() else np.nan
                                     for g, n in enumerate(names)},
             "n_invalid": int(invalid[:, 0].sum()), "n_ref_still": int(rs.sum()),
             "specificity_rule": {n: float(1 - moved[still, g].mean()) if still.any() else np.nan
                                  for g, n in enumerate(names)},
             "specificity_rule_at_reference_pose": {n: float(1 - moved[at_ref, g].mean()) if at_ref.any() else np.nan
                                                    for g, n in enumerate(names)},
             "n_still": int(still.sum()), "n_at_reference_pose": int(at_ref.sum()), "n_pulses": int(len(t)),
             "pulses": {"t": t - t[0], "theta": theta, "angle": ang, "p": p, "pn": pn, "x": x, "still": still,
                        "scores": sc, "rel": rel, "moved": moved, "moved_oracle_spec": moved_or,
                        "moved_refspec": moved_rs, "points": pts}}
        # specificity vs home tolerance (full score, rule threshold)
        r["specificity_vs_home_tol"] = {f"{np.rad2deg(tol):.3f}deg": float(1 - moved[st, 0].mean()) if st.any() else np.nan
                                        for tol in HOME_TOL_RAD_SWEEP
                                        for st in [good & (pn <= HOME_TOL_M) & (ang <= tol)]}
        # k sweep (full and each gate): specificity on holds, median first-detection excursion value
        exc = excursions(x, EXC_ON_M if translation else EXC_ON_RAD)
        sweep = {}
        for g, n in enumerate(names[:5]):
            rows = []
            for k in K_SWEEP:
                th = float(thr_fn(k)[g])
                mv = sc[:, g] > th
                fd = [x[s0 + i] for s0, pk, _ in exc for i in [first_run(mv[s0:pk + 1])] if i >= 0]
                rows.append({"k": float(k), "threshold": th, "specificity": float(1 - mv[still].mean()) if still.any()
                             else np.nan, "detected_frac": len(fd) / len(exc) if exc else np.nan,
                             "median_first_detect": float(np.median(fd)) if fd else np.nan})
            sweep[n] = rows
        r["k_sweep"] = sweep
        r["excursions"] = first_detections(r, exc, t, translation, names)
        r["summary"] = summarise_excursions(r["excursions"], names)
        out["events"][ev_name] = r
    ev0 = out["events"].get(EVENT)
    if ev0 is not None:
        pu = ev0["pulses"]
        mov = ~pu["still"] & np.isfinite(pu["pn"])
        out["residual"] = {"max_um": float(np.nanmax(pu["pn"]) * 1e6),
                           "p95_moving_um": float(np.nanpercentile(pu["pn"][mov], 95) * 1e6) if mov.any() else np.nan,
                           "rms_moving_um": float(np.sqrt(np.nanmean(pu["pn"][mov] ** 2)) * 1e6) if mov.any() else np.nan,
                           "rms_still_um": float(np.sqrt(np.nanmean(pu["pn"][pu["still"]] ** 2)) * 1e6)
                           if pu["still"].any() else np.nan}
        if not translation:
            _, p, R = al.for_event(0 if live else test.event_names.index(EVENT))
            ep = effective_pivot(p, R)
            perp = np.asarray(ep["pivot_m"]) - np.dot(ep["pivot_m"], axis) * axis
            out["residual"].update(effective_pivot_mm=(np.asarray(ep["pivot_m"]) * 1e3).tolist(),
                                   effective_pivot_perp_mm=float(np.linalg.norm(perp) * 1e3),
                                   commanded_pivot_mm=(np.asarray(meta.get("center_m", [0, 0, 0])) * 1e3).tolist(),
                                   pivot_fit_rms_um=ep["fit_rms_m"] * 1e6, pivot_fit_n=ep["n"])
        stair = meta.get("stair_angles_rad")
        if stair:
            out["staircase"] = staircase_table(ev0, stair)
    return out


def first_detections(r: dict, exc: list, t: np.ndarray, translation: bool, names: list) -> list[dict]:
    """Per excursion and per score: value at first detection (rule and matched-specificity
    thresholds), residual focal translation and material displacements at that pulse, lead time.

    :returns: one dict per excursion
    :rtype: list of dict
    """
    pu = r["pulses"]
    rows = []
    for j, (s0, pk, e) in enumerate(exc):
        pre = (t >= t[s0] - PRE_WINDOW_S) & (np.arange(len(t)) < s0)
        row = {"index": j, "t_start_s": float(pu["t"][s0]), "peak": float(pu["x"][pk]),
               "sign": int(np.sign(pu["theta"][pk])) if not translation else 1,
               "peak_residual_um": float(np.nanmax(pu["pn"][s0:e]) * 1e6),
               "pre_motion_moved_frac": float(pu["moved"][pre, 0].mean()) if pre.any() else np.nan, "gates": {}}
        for g, n in enumerate(names):
            for tag, mv in (("rule", pu["moved"][:, g]), ("refspec", pu["moved_refspec"][:, g]),
                            ("oracle_spec", pu["moved_oracle_spec"][:, g])):
                i = first_run(mv[s0:pk + 1])
                d = {"detected": i >= 0}
                if i >= 0:
                    i += s0
                    d.update(value=float(pu["x"][i]), theta_deg=float(np.rad2deg(pu["theta"][i])),
                             t_after_start_s=float(pu["t"][i] - pu["t"][s0]), residual_um=float(pu["pn"][i] * 1e6),
                             material_mm={k: float(v[i] * 1e3) for k, v in pu["points"].items()})
                    big = np.flatnonzero(pu["pn"][i:e] >= FOCAL_MOVE_TOL_M)
                    d["lead_s"] = float(pu["t"][i + big[0]] - pu["t"][i]) if big.size else None
                row["gates"][f"{n}/{tag}"] = d
        rows.append(row)
    return rows


REL_AT_DEG         = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)       # deg, angles at which the relative change is tabulated
REL_AT_MM          = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)       # mm, same for the translation conditions


def relative_change_at(rel: np.ndarray, x: np.ndarray, names: list, translation: bool) -> dict:
    """Median relative change d_g / (2 E_g) per score near fixed angles (or displacements),
    E_g = reference-record energy in that part: the fraction of that part's echo that changed
    (about 1 - correlation; noise floor in ``relative_noise_floor``). Unlike score/threshold it
    compares the parts on one scale.

    :returns: "<value><unit>" -> {score: median}
    :rtype: dict
    """
    out = {}
    for v in (REL_AT_MM if translation else REL_AT_DEG):
        xv = v * 1e-3 if translation else np.deg2rad(v)
        near = np.abs(np.nan_to_num(x, nan=-1.0) - xv) <= 0.1 * xv
        out[f"{v:g}{'mm' if translation else 'deg'}"] = {n: float(np.nanmedian(rel[near, g])) if near.any() else np.nan
                                                         for g, n in enumerate(names)}
    return out


def summarise_excursions(rows: list, names: list) -> dict:
    """Median first-detection value per score and threshold kind, and the fraction detected.

    :returns: "<gate>/<rule|spec>" -> {detected_frac, median, min, max, median_residual_um}
    :rtype: dict
    """
    out = {}
    if not rows:
        return out
    for key in rows[0]["gates"]:
        v = [r["gates"][key]["value"] for r in rows if r["gates"][key]["detected"]]
        res = [r["gates"][key]["residual_um"] for r in rows if r["gates"][key]["detected"]]
        out[key] = {"detected_frac": len(v) / len(rows), "median": float(np.median(v)) if v else np.nan,
                    "min": float(np.min(v)) if v else np.nan, "max": float(np.max(v)) if v else np.nan,
                    "median_residual_um": float(np.median(res)) if res else np.nan}
    return out


def staircase_table(r: dict, levels_rad: list) -> list[dict]:
    """Detection probability at each staircase level (pulses within STAIR_LEVEL_TOL of it).

    :returns: one dict per level
    :rtype: list of dict
    """
    pu = r["pulses"]
    a = np.abs(pu["theta"])
    rows = []
    for lv in sorted(levels_rad):
        at = np.abs(a - lv) <= max(STAIR_LEVEL_TOL * lv, EXC_ON_RAD)
        rows.append({"level_deg": float(np.rad2deg(lv)), "n": int(at.sum()),
                     **{f"p_{n}": float(pu["moved"][at, g].mean()) if at.any() else np.nan
                        for g, n in enumerate(r["names"][:5])}})
    return rows


def binned_p(x: np.ndarray, moved: np.ndarray, width: float, mask: np.ndarray | None = None) -> tuple:
    """:returns: bin centres, P(moved), counts
    :rtype: tuple of ndarray
    """
    ok = np.isfinite(x) if mask is None else (np.isfinite(x) & mask)
    if not ok.any():
        return np.zeros(0), np.zeros(0), np.zeros(0)
    b = np.floor(x[ok] / width).astype(int)
    nb = b.max() + 1
    n = np.bincount(b, minlength=nb)
    k = np.bincount(b, weights=moved[ok].astype(float), minlength=nb)
    c = (np.arange(nb) + 0.5) * width
    keep = n > 0
    return c[keep], k[keep] / n[keep], n[keep]


# ---- figures ----------------------------------------------------------------------
GATE_STYLE = {"full": ("k", "-"), "focal": ("tab:red", "-"), "pre": ("tab:blue", "-"), "post": ("tab:green", "-"),
              "beam_focal": ("tab:purple", "-"), "ring_inner": ("tab:cyan", "-"), "ring_outer": ("tab:brown", "-")}


def fig8(ph: dict, out_dir: str) -> str:
    """Score and decision vs time; angle (or displacement) and residual focal translation below."""
    r = ph["events"][EVENT]
    pu = r["pulses"]
    tr = ph["type"] == "match"
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(14, 9), gridspec_kw={"height_ratios": [1.2, 1]})
    sc = pu["scores"][:, 0]
    col = np.where(pu["moved"][:, 0], figstyle.COLOR_EXCEEDED, figstyle.COLOR_WITHIN)
    a1.scatter(pu["t"], sc, c=col, s=6, lw=0)
    a1.axhline(r["thr_rule"]["full"], color="k", ls="--", lw=1.5, label=f"threshold (k = {K_DEFAULT:g})")
    a1.set_yscale("log")
    a1.set_ylabel("distance")
    a1.legend(loc="upper right", fontsize=14)
    a1.set_title(f"{ph['phase']} ({ph['mode']}, {ph['prf_hz']:g} Hz): green = reference configuration, red = moved",
                 fontsize=18)
    if tr:
        a2.plot(pu["t"], pu["pn"] * 1e3, color="tab:purple", lw=2)
        a2.set_ylabel("|p| (mm)", color="tab:purple")
    else:
        a2.plot(pu["t"], np.rad2deg(pu["theta"]), color="tab:purple", lw=2)
        a2.set_ylabel("angle (deg)", color="tab:purple")
        a3 = a2.twinx()
        a3.plot(pu["t"], pu["pn"] * 1e6, color="tab:orange", lw=1.2)
        a3.set_ylabel("focal |p| (um)", color="tab:orange", fontsize=20)
        a3.tick_params(labelsize=16)
    a2.set_xlabel("time (s)")
    return str(figstyle.save(fig, out_dir, f"fig8_{ph['phase']}"))


def fig_p_vs_angle(phases: list, out_dir: str) -> str | None:
    """Detection probability of the full score vs |angle| for every rotation condition."""
    rot = [ph for ph in phases if ph["type"] in ("pivot", "misset", "stair") and EVENT in ph["events"]]
    if not rot:
        return None
    fig, ax = plt.subplots(figsize=(11, 7))
    for ph in rot:
        pu = ph["events"][EVENT]["pulses"]
        c, pr, _ = binned_p(np.rad2deg(np.abs(pu["theta"])), pu["moved"][:, 0], np.rad2deg(ANGLE_BIN_RAD))
        ax.plot(c, pr, "o-", label=ph["condition"])
    ax.set_xlabel("|rotation angle| (deg)")
    ax.set_ylabel("P(detected)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=14)
    return str(figstyle.save(fig, out_dir, "p_detect_vs_angle"))


def fig_gate_split(ph: dict, out_dir: str) -> str:
    """Score / rule threshold vs |angle| (or |p|) per gate on the outgoing ramps, and P(detect) per gate."""
    tr = ph["type"] == "match"
    xs, xl = (1e3, "|p| (mm)") if tr else (None, "|angle| (deg)")
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(24, 7.5))
    for ev_name, ls in ((EVENT, "-"), (ph.get("e9_event"), "--")):
        if ev_name not in ph["events"]:
            continue
        r = ph["events"][ev_name]
        pu = r["pulses"]
        x = pu["x"] * 1e3 if tr else np.rad2deg(pu["x"])
        out_mask = np.zeros(len(x), bool)
        for s0, pk, _ in excursions(pu["x"], EXC_ON_M if tr else EXC_ON_RAD):
            out_mask[s0:pk + 1] = True
        for g, n in enumerate(r["names"][:5]):
            col = GATE_STYLE[n][0]
            lab = f"{n}" + ("" if ev_name == EVENT else f" ({ev_name})")
            if ev_name != EVENT and n not in ("focal", "beam_focal"):
                continue
            w = (DISP_BIN_M * 1e3) if tr else np.rad2deg(ANGLE_BIN_RAD)
            c, med = _binned_median(x[out_mask], pu["rel"][out_mask, g], w)
            a0.plot(c, med, ls, color=col, lw=2.5, label=lab)
            a0.axhline(r["relative_noise_floor"][n], color=col, ls=ls, lw=0.8, alpha=0.6)
            y = pu["scores"][:, g] / r["thr_rule"][n]
            a1.scatter(x[out_mask], y[out_mask], s=4, color=col, alpha=0.25, lw=0)
            c, med = _binned_median(x[out_mask], y[out_mask], w)
            a1.plot(c, med, ls, color=col, lw=2.5, label=lab)
            c, pr, _ = binned_p(x, pu["moved"][:, g], w)
            a2.plot(c, pr, ls, marker="o", color=col, lw=2, label=lab)
            key = f"{n}/rule"
            m = r["summary"].get(key, {}).get("median", np.nan)
            if np.isfinite(m):
                a2.axvline(m * 1e3 if tr else np.rad2deg(m), color=col, ls=":", lw=1.5)
    a0.set_yscale("log")
    a0.set_xlabel(xl)
    a0.set_ylabel("relative change d / 2E")
    a0.set_title("mechanism (thin = hold noise floor)", fontsize=16)
    a0.legend(fontsize=13, loc="lower right")
    a1.set_title("detection scale (rule threshold)", fontsize=16)
    a1.axhline(1.0, color="k", lw=1)
    a1.set_yscale("log")
    a1.set_xlabel(xl)
    a1.set_ylabel("distance / threshold")
    a1.legend(fontsize=13, loc="upper left")
    a2.set_xlabel(xl)
    a2.set_ylabel("P(detected)")
    a2.set_ylim(-0.03, 1.03)
    a2.legend(fontsize=13, loc="lower right")
    fig.suptitle(f"{ph['phase']}: gate split (outgoing ramps; dotted = median first detection)", fontsize=18)
    return str(figstyle.save(fig, out_dir, f"gate_split_{ph['phase']}"))


def _binned_median(x: np.ndarray, y: np.ndarray, w: float) -> tuple:
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if not ok.any():
        return np.zeros(0), np.zeros(0)
    b = np.floor(x[ok] / w).astype(int)
    c = np.unique(b)
    return (c + 0.5) * w, np.array([np.median(y[ok][b == k]) for k in c])


def fig_match(rot: dict, trns: list, out_dir: str, axis_name: str) -> str:
    """P(detect) vs displacement: each translation unit vs |p|; rotation vs r |theta| for each matched r."""
    fig, ax = plt.subplots(figsize=(11, 7))
    pr_ = rot["events"][EVENT]["pulses"]
    for trn in trns:
        pu = trn["events"][EVENT]["pulses"]
        r_m = (trn["meta"].get("match_distances_m") or [np.nan])[0]
        c, pr, _ = binned_p(pu["pn"] * 1e3, pu["moved"][:, 0], DISP_BIN_M * 1e3)
        line, = ax.plot(c, pr, "s--", lw=2, label=f"translation |p| (r = {r_m * 1e3:g} mm unit)")
        c, pr, _ = binned_p(r_m * np.abs(pr_["theta"]) * 1e3, pr_["moved"][:, 0], DISP_BIN_M * 1e3)
        ax.plot(c, pr, "o-", color=line.get_color(), label=f"rotation, r x |theta|, r = {r_m * 1e3:g} mm")
    ax.set_xlabel("displacement (mm)")
    ax.set_ylabel("P(detected)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=12)
    ax.set_title(f"axis {axis_name}: rotation vs matched translation ({rot['mode']}, {rot['prf_hz']:g} Hz)", fontsize=18)
    return str(figstyle.save(fig, out_dir, f"match_{axis_name}"))


def fig_staircase(phases: list, out_dir: str) -> str | None:
    st = [ph for ph in phases if ph.get("staircase")]
    if not st:
        return None
    fig, ax = plt.subplots(figsize=(11, 7))
    for ph in st:
        rows = ph["staircase"]
        lv = [r["level_deg"] for r in rows]
        for n in [k[2:] for k in rows[0] if k.startswith("p_")]:
            ax.plot(lv, [r[f"p_{n}"] for r in rows], marker="o", color=GATE_STYLE[n][0],
                    ls="-" if ph["condition"].endswith("x") else "--", label=f"{ph['condition']} {n}")
    ax.set_xscale("log")
    ax.set_xlabel("staircase level (deg)")
    ax.set_ylabel("P(detected)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=11, ncol=2)
    return str(figstyle.save(fig, out_dir, "staircase"))


# ---- driver -------------------------------------------------------------------------
TOOL_OFFSET_CAVEAT = (
    "The logged pose is computed with the calibration's TCP -> phantom-point offset, so it cannot reveal an "
    "error in that offset: a residual |p| near zero shows the robot pivoted about the NOMINAL point, not that "
    "the material at the focus stayed still. That claim rests on the misset control (what a known pivot error "
    "does to the scores) and, where a raw run of the same motion exists, on the speckle track of the focal "
    "region from experiment 4's analysis (exp4_speckle_analysis.py on that raw run).")


NOTES = (
    "Thresholds: 'rule' = upper-cluster rule on the reference phase (as used in vivo); 'refspec' = the "
    f"{SPEC_TARGET:g} quantile of the reference phase's holds at home, applied to the test phase (no test labels); "
    "'oracle_spec' = tuned on the SAME test phase's holds using the logged-pose truth labels: an oracle, an upper "
    "bound, not an achievable operating point.",
    "Per-part (gate/ring) detection angles are only comparable at matched specificity (refspec / oracle_spec); "
    "under the rule a quiet part gets a low threshold from its own quiet reference phase and 'detects' early. The "
    "relative change d/2E per part is the mechanism measure.",
    "The interrogation pulse's focal TIME gate is not focus-selective: on raw element data it is a range shell "
    "and the pulse has 8 foci over about +-12 mm, so it changes almost as much as pre/post under a pivot (dry run, "
    "default phantom, 238 ch, 0.5 deg: focal 0.13 vs pre 0.22 / post 0.20). Only receive focusing at full channel "
    "count (beam_focal) or the full-aperture event (E9) separates the focal echo; do not read the interrogation "
    "gate split as evidence about the focal echo.",
    "Times after excursion start and lead times carry the ASSUMED start/result latency stored in the file as a "
    "systematic uncertainty of that size (see 'timing'); it is unmeasured until hw_checkout's latency step.",
)


def _first_values(phs: list, key: str = "full/rule") -> list:
    """First-detection values of every excursion of these phases' VPETS event."""
    return [e["gates"][key]["value"] for ph in phs for e in ph["events"].get(EVENT, {}).get("excursions", [])
            if key in e["gates"] and e["gates"][key]["detected"]]


def compare_conditions(phases: list, out_dir: str, figs: list) -> dict:
    """Rotation vs matched translation (lever arm) and pivot vs misset, per axis.

    :returns: axis -> numbers
    :rtype: dict
    """
    out = {}
    for ax_name in ("x", "y", "z"):
        rot = [ph for ph in phases if ph["condition"] == f"pivot_{ax_name}" and EVENT in ph["events"]]
        trn = [ph for ph in phases if ph["condition"] == f"match_{ax_name}" and EVENT in ph["events"]]
        mis = [ph for ph in phases if ph["condition"] == f"misset_{ax_name}" and EVENT in ph["events"]]
        cmp = {}
        if rot and trn:
            figs.append(fig_match(rot[0], trn, out_dir, ax_name))
            for tag in ("rule", "refspec", "oracle_spec"):
                th, dT = _first_values(rot, f"full/{tag}"), _first_values(trn, f"full/{tag}")
                if th and dT:
                    cmp[f"{tag}_rotation_first_detect_deg"] = float(np.rad2deg(np.median(th)))
                    cmp[f"{tag}_translation_first_detect_mm"] = float(np.median(dT) * 1e3)
                    cmp[f"{tag}_effective_lever_arm_mm"] = float(np.median(dT) / np.median(th) * 1e3)
            cmp["translation_first_detect_mm_by_unit"] = {
                ph["unit"]: float(np.median(v) * 1e3) if (v := _first_values([ph])) else np.nan for ph in trn}
        if rot and mis:
            keys = [k for k in ("full/rule", "full/refspec", "full/oracle_spec", "focal/refspec", "beam_focal/refspec")
                    if k in rot[0]["events"][EVENT]["summary"]]
            cmp["pivot_vs_misset_first_detect_deg"] = {
                k: {c[0]["condition"]: float(np.rad2deg(np.median(v))) if (v := _first_values(c, k)) else np.nan
                    for c in (rot, mis)} for k in keys}
            cmp["misset_peak_focal_translation_um"] = mis[0].get("residual", {}).get("max_um")
        if cmp:
            out[ax_name] = cmp
    return out


def analyse_run(path: str, out_dir: str | None = None, half_s: float = FOCAL_GATE_HALF_S,
                latency_s: float | None = None) -> dict:
    """Analyse one run file (live or raw); writes figures, legacy_pivot_summary.json and
    legacy_pivot_first_detection.csv.

    :param path: run file
    :type path: str
    :param out_dir: output directory (default data/<run-name>/figures next to the run file)
    :type out_dir: str or None
    :param half_s: focal gate half-width, s
    :type half_s: float
    :param latency_s: override of the start latency stored in the file (None = the file's)
    :type latency_s: float or None
    :returns: summary (JSON-able)
    :rtype: dict
    """
    try:
        from common.array_io import load_element_table
        el_xyz = load_element_table()["xyz_m"]
    except (OSError, ValueError):
        el_xyz = None
    with runfile.RunFile(path) as rf:
        name = os.path.splitext(os.path.basename(path))[0]
        out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(path)), "data", name, "figures")
        tests = [n for n in rf.phase_names if rf.phase(n).role == "test"]
        phases = [analyse_phase(rf, n, el_xyz, half_s, latency_s) for n in tests]
        aborted = bool(rf.attrs.get("aborted", False))
        timing = sync.file_timing(rf)
    modes = sorted({ph["mode"] for ph in phases})
    figs = []
    figstyle.apply_style()
    for ph in phases:
        if EVENT in ph["events"]:
            figs.append(fig8(ph, out_dir))
            if ph["mode"] == C.MODE_RAW:
                figs.append(fig_gate_split(ph, out_dir))
    figs.append(fig_p_vs_angle(phases, out_dir))
    figs.append(fig_staircase(phases, out_dir))
    summary = {"run": path, "modes": modes, "pairing": runfile.parse_paired_name(path, "legacy_pivot"), "aborted": aborted,
               "timing": timing, "focal_gate_half_s": half_s, "k": K_DEFAULT, "spec_target": SPEC_TARGET,
               "skipped_because_live": list(LIVE_SKIPPED) if C.MODE_LIVE in modes else [],
               "focal_translation_caveat": TOOL_OFFSET_CAVEAT, "notes": list(NOTES),
               "timing_systematic_ms": {"start_latency_assumed": timing.get("start_latency_s", np.nan) * 1e3,
                                        "result_latency_assumed": timing.get("result_latency_s", np.nan) * 1e3,
                                        "status": "assumed, unmeasured until hw_checkout --steps latency"},
               "phases": [_phase_json(ph) for ph in phases], "figures": [f for f in figs if f]}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "legacy_pivot_summary.json"), "w") as f:
        json.dump(_fmt(summary), f, indent=1)
    _write_csv(phases, os.path.join(out_dir, "legacy_pivot_first_detection.csv"))
    _print(summary)
    summary["_phases"] = phases                                   # internal: cross-file comparisons (not in the JSON)
    summary["_out_dir"] = out_dir
    return summary


def logged_path(rf, phase: str, axis: np.ndarray, translation: bool, latency_s: float | None = None) -> dict:
    """Logged motion of a test phase from its onset: time (s), signed angle about ``axis`` (rad)
    and phantom-point position (m), at the arm packets inside the phase.

    :returns: {"t", "theta", "p"}; empty arrays if no motion
    :rtype: dict
    """
    al = sync.align_phase(rf, phase, latency_s)
    log = rf.arm_log()
    t = al.arm_host_t
    m = (t >= al.pulse_host_t[0]) & (t <= al.pulse_host_t[-1])
    t, p, rv = t[m], log["p_m"][m], log["rotvec"][m]
    th = rv @ axis
    x = np.linalg.norm(p, axis=1) if translation else np.abs(th)
    on = np.flatnonzero(x > (EXC_ON_M if translation else EXC_ON_RAD))
    if not on.size:
        return {"t": np.zeros(0), "theta": np.zeros(0), "p": np.zeros((0, 3))}
    return {"t": t[on[0]:] - t[on[0]], "theta": th[on[0]:], "p": p[on[0]:]}


def compare_pair(live_path: str, raw_path: str, s_live: dict, s_raw: dict) -> dict:
    """A LIVE and a RAW run of the same commanded path: commanded-path hashes (runfile.check_pair),
    agreement of the LOGGED paths per test phase (aligned at motion onset; the runs are not
    simultaneous), and first-detection values of the full score in each. When check_pair says
    the commanded paths are NOT identical, only the logged-path comparison is reported, labelled
    so; detection values are not compared.

    :returns: pair report
    :rtype: dict
    """
    chk = runfile.check_pair(live_path, raw_path)
    out = {"live": live_path, "raw": raw_path, "same_commanded_paths": chk["same_paths"], "modes": chk["modes"],
           "label": "strict pair" if chk["same_paths"] else "NOT the same commanded path: logged paths only",
           "unmatched": chk.get("unmatched"), "mismatched": chk.get("mismatched"), "phases": {}}
    by = {m: {ph["phase"]: ph for ph in s["phases"]} for m, s in (("live", s_live), ("raw", s_raw))}
    with runfile.RunFile(live_path) as fl, runfile.RunFile(raw_path) as fr:
        for name in by["live"]:
            if name not in by["raw"]:
                continue
            meta = by["live"][name]["meta"]
            axis = np.asarray(meta.get("axis", (1, 0, 0)), float)
            tr = meta.get("type") == "match"
            a, b = logged_path(fl, name, axis, tr), logged_path(fr, name, axis, tr)
            row = {}
            if len(a["t"]) > 1 and len(b["t"]) > 1:
                tq = np.arange(0.0, min(a["t"][-1], b["t"][-1]), 1.0 / C.RTDE_RATE_HZ)
                dth = np.interp(tq, a["t"], a["theta"]) - np.interp(tq, b["t"], b["theta"])
                dp = np.stack([np.interp(tq, a["t"], a["p"][:, k]) - np.interp(tq, b["t"], b["p"][:, k])
                               for k in range(3)], axis=1)
                row.update(compared_s=float(tq[-1]) if len(tq) else 0.0,
                           max_dtheta_deg=float(np.rad2deg(np.abs(dth).max())),
                           rms_dtheta_deg=float(np.rad2deg(np.sqrt(np.mean(dth ** 2)))),
                           max_dp_um=float(np.linalg.norm(dp, axis=1).max() * 1e6),
                           rms_dp_um=float(np.sqrt(np.mean(np.sum(dp ** 2, axis=1))) * 1e6))
            sc = 1e3 if tr else 180 / np.pi
            for m in (("live", "raw") if chk["same_paths"] else ()):
                ev = by[m][name]["events"].get(EVENT, {})
                for tag in ("rule", "refspec", "oracle_spec"):
                    d = ev.get("summary", {}).get(f"full/{tag}", {})
                    row[f"{m}_{tag}_first_detect_{'mm' if tr else 'deg'}"] = (d.get("median") or np.nan) * sc
                row[f"{m}_prf_hz"] = by[m][name]["prf_hz"]
            out["phases"][name] = row
    return out


def _phase_json(ph: dict) -> dict:
    out = {k: ph[k] for k in ("phase", "unit", "condition", "type", "mode", "prf_hz", "meta", "e9_event",
                              "skipped_live") if k in ph}
    out["residual"] = ph.get("residual")
    out["staircase"] = ph.get("staircase")
    out["sync"] = {k: ph["sync"].get(k) for k in ("array_to_host", "controller_to_host", "board_spread_ms_max")}
    out["events"] = {}
    for ev, r in ph["events"].items():
        out["events"][ev] = {k: r[k] for k in ("names", "t_focal_s", "ref_set_n", "ref_total_n", "gate_sample_fraction",
                                              "thr_rule", "thr_refspec", "thr_oracle_spec", "specificity_rule",
                                              "specificity_refspec", "n_invalid", "n_ref_still", "specificity_vs_home_tol",
                                              "n_still", "n_pulses", "k_sweep", "summary", "excursions", "reference_pose",
                                              "specificity_rule_at_reference_pose", "n_at_reference_pose",
                                              "relative_change_at", "relative_noise_floor")}
    return out


def _write_csv(phases: list, path: str) -> None:
    pts = None
    with open(path, "w", newline="") as f:
        w = None
        for ph in phases:
            for ev, r in ph["events"].items():
                for e in r["excursions"]:
                    for key, d in e["gates"].items():
                        if pts is None and d.get("material_mm"):
                            pts = list(d["material_mm"])
                        row = {"phase": ph["phase"], "mode": ph["mode"], "prf_hz": ph["prf_hz"], "event": ev,
                               "excursion": e["index"], "sign": e["sign"], "peak": e["peak"], "score": key,
                               "detected": d["detected"], "value_at_detect": d.get("value"),
                               "residual_um": d.get("residual_um"), "t_after_start_s": d.get("t_after_start_s"),
                               "lead_s": d.get("lead_s"),
                               **{f"{k}_mm": (d.get("material_mm") or {}).get(k) for k in (pts or [])}}
                        if w is None:
                            w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
                            w.writeheader()
                        w.writerow(row)


def _print(s: dict) -> None:
    print(f"{s['run']}  (modes {s['modes']}, k = {s['k']:g}, assumed latencies {s['timing']})")
    if s["skipped_because_live"]:
        print("  live run: skipped " + "; ".join(s["skipped_because_live"]))
    for ph in s["phases"]:
        res = ph.get("residual") or {}
        print(f"  {ph['phase']:22s} residual |p|: max {res.get('max_um', np.nan):7.1f} um, moving rms "
              f"{res.get('rms_moving_um', np.nan):6.1f} um; implied pivot {np.round(res.get('effective_pivot_mm', [np.nan] * 3), 3)} mm"
              f" (commanded {np.round(res.get('commanded_pivot_mm', [np.nan] * 3), 3)})")
        for ev, r in ph["events"].items():
            unit, sc = ("mm", 1e3) if ph["type"] == "match" else ("deg", 180 / np.pi)
            parts = []
            for g in r["names"][:5]:
                for tag in ("rule", "refspec", "oracle_spec"):
                    d = r["summary"].get(f"{g}/{tag}", {})
                    parts.append(f"{g}/{tag} {(d.get('median') or np.nan) * sc:.3f}({d.get('detected_frac', np.nan):.2f})")
            rp = r["reference_pose"]
            print(f"    {ev}: reference ({rp['rule']}) pose {rp['offset_from_home_um']:.1f} um / "
                  f"{rp['theta_about_axis_deg']:.3f} deg from home")
            print(f"    {ev}: spec(full, rule) at home {r['specificity_rule']['full']:.3f} (n {r['n_still']}), at reference "
                  f"pose {r['specificity_rule_at_reference_pose']['full']:.3f} (n {r['n_at_reference_pose']}); "
                  f"first detect [{unit}] (frac): " + ", ".join(parts))
            if "focal" in r["names"]:
                rel = "; ".join(f"{a}: " + " ".join(f"{g} {v[g]:.2g}" for g in ("focal", "beam_focal", "pre", "post"))
                                for a, v in r["relative_change_at"].items() if np.isfinite(v["full"]))
                print(f"      relative change d/2E (floor focal {r['relative_noise_floor']['focal']:.2g}): {rel}")
    t = s["timing_systematic_ms"]
    print(f"  times/leads: systematic +/- start latency {t['start_latency_assumed']:.1f} ms (live: result latency "
          f"{t['result_latency_assumed']:.1f} ms), {t['status']}")
    print("  NOTE: " + s["focal_translation_caveat"])
    for n in s["notes"]:
        print("  NOTE: " + n)


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="legacy_pivot.py run files (live and/or raw); pairs are matched by motion id")
    ap.add_argument("--out", default=None, help="output directory (one run) or parent (several)")
    ap.add_argument("--gate-half-us", type=float, default=FOCAL_GATE_HALF_S * 1e6, help="focal gate half-width")
    ap.add_argument("--start-latency-ms", type=float, default=None, help="override the latency stored in the file")
    args = ap.parse_args(argv)
    out = []
    lat = None if args.start_latency_ms is None else args.start_latency_ms * 1e-3
    for p in args.runs:
        od = args.out
        if od and len(args.runs) > 1:
            od = os.path.join(od, os.path.splitext(os.path.basename(p))[0])
        out.append(analyse_run(p, od, args.gate_half_us * 1e-6, lat))
    groups: dict = {}
    for sm in out:
        for ph in sm["_phases"]:
            groups.setdefault((ph["mode"], ph["prf_hz"]), []).append(ph)
    comps = {}
    for (mode, prf), phs in groups.items():
        od = args.out or os.path.dirname(out[0]["_out_dir"])
        od = os.path.join(od, f"comparisons_{mode}_{prf:g}hz")
        figs: list = []
        cmp = compare_conditions(phs, od, figs)
        if cmp:
            comps[f"{mode}_{prf:g}hz"] = cmp
            for ax, c in cmp.items():
                print(f"{mode} {prf:g} Hz, axis {ax}: {c}")
    if comps:
        od = args.out or os.path.dirname(out[0]["_out_dir"])
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "legacy_pivot_comparisons.json"), "w") as f:
            json.dump(_fmt({"comparisons": comps, "notes": list(NOTES)}), f, indent=1)
    pairs = []
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            ma, mb = a["pairing"].get("motion_id"), b["pairing"].get("motion_id")
            modes = {a["pairing"].get("mode"), b["pairing"].get("mode")}
            if ma and ma == mb and modes == {C.MODE_LIVE, C.MODE_RAW}:
                lv, rw = (a, b) if a["pairing"]["mode"] == C.MODE_LIVE else (b, a)
                pairs.append(compare_pair(lv["run"], rw["run"], lv, rw))
    if pairs:
        od = args.out or os.path.join(os.path.dirname(os.path.abspath(args.runs[0])), "data")
        os.makedirs(od, exist_ok=True)
        strict = [pr for pr in pairs if pr["same_commanded_paths"]]
        loose = [pr for pr in pairs if not pr["same_commanded_paths"]]
        with open(os.path.join(od, "legacy_pivot_pairs.json"), "w") as f:
            json.dump(_fmt({"pairs": strict, "NOT_same_commanded_path_logged_only": loose,
                            "focal_translation_caveat": TOOL_OFFSET_CAVEAT}), f, indent=1)
        for pr in strict + loose:
            print(f"{pr['label']}: live {os.path.basename(pr['live'])} / raw {os.path.basename(pr['raw'])}")
            for name, row in pr["phases"].items():
                print(f"  {name}: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                               for k, v in row.items()))
    return out


if __name__ == "__main__":
    main()
