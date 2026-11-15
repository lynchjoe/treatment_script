"""Experiment 2, breathing motion: does VPETS call the phantom "home" only at end-exhale of a
respiration-like 3-D loop whose breaths vary?

One invocation = one mode at one PRF = one run file, three phases as an exp1 staircase with a still
reference: STILL_SETTLE_S with the arm still at home, then REF_STILL_S still reference at home (full
waveforms; live: its medoid goes to the boards), then the breaths (live: one board norm per pulse;
raw: full waveforms), then, in live mode only, STILL_SETTLE_S + DRIFT_STILL_S still at home with the
interrogation waveforms fetched (role config.ROLE_DRIFT). Mode "armonly" (an external imager
films the phantom): one phase, STILL_SETTLE_S still at home, the breaths, ARMONLY_TAIL_S held at
home; no array and no supply are ever connected (session.NullSource) and the file holds no
waveforms or board norms, named exp2_resp-r<n>-<hash>_armonly_HHMMSS.h5. Frames: array +x lateral, +y bench
vertical (down), +z acoustic axis away from the array.

The breaths (resp_trajectory): a planar ellipse through home (end-exhale); per array axis i the
displacement is s_i r_i [cos(lag_i) - cos(phi - lag_i)], r_i = RESP_EXTENT_M[i] / 2, s_i = RESP_SIGN[i],
lag_i = RESP_LAG_RAD[i], driven by geometry.ellipse_loop with the tilted_ellipse timing (dwell
RESP_DWELL_FRAC of RESP_PERIOD_S at home, then inhale and exhale), RESP_CYCLES breaths. Breath k
is scaled in displacement by a_k and in period by q_k, drawn reproducibly (resp_breath_scales), so a
predictor that forecasts from the previous breaths has something to forecast.

Runs are named with runfile.paired_run_path: motion id runfile.motion_id("resp-r<repeat>", paths),
e.g. exp2_resp-r1-1a2b3c4d_live_10hz_HHMMSS.h5; a live and a raw run never share an id (the drift
phase is live only). Each raw phase must fit ONE board segment (check_plan); RAW_NO_SPECKLE or
--no-speckle records the interrogation pulse only, which lets raw run at 100 Hz for minutes.

Dry run (fake arm, synthetic array; nothing physical)::

    ~/.venvs/vpets_in_vitro/bin/python exp2_respiration.py --calibration /tmp/cal_dry.json --mode live --rate 10 --channels 32
    ~/.venvs/vpets_in_vitro/bin/python exp2_respiration.py --calibration /tmp/cal_dry.json --mode raw --rate 100 --no-speckle --channels 32
    ~/.venvs/vpets_in_vitro/bin/python exp2_respiration.py --mode raw --rate 100 --no-speckle --plan

Hardware needs --robot-host (real calibration for that host) and/or --array; the HV supply only the
layer's flags (--power-supply --ps-voltage --ps-current, typed ENABLE inside the run; DESIGN.md 11).
One run per invocation; every motion needs the typed "go". The legacy closed loop that used to be
experiment 2 is legacy_closed_loop.py.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from common import array_io, config as C, events as EV, geometry as G, runfile, session

EXPERIMENT          = "exp2"
REGIME              = "resp"                                          # motion id prefix: "resp-r<repeat>-<hash>"
MODES               = (C.MODE_LIVE, C.MODE_RAW, C.MODE_ARM_ONLY)        # armonly: the breaths on the arm, no array, no supply

# ---- breaths (resp_trajectory) -------------------------------------------------------
RESP_EXTENT_M       = (0.004, 0.015, 0.005)                           # m, peak-to-peak per A axis (x, y, z): 4 mm ML, 15 mm CC, 5 mm AP; >= 0, not all 0
RESP_SIGN           = (1.0, 1.0, -1.0)                                # +-1 per A axis, direction at inhale: +x, +y (bench down), -z = TOWARD the array
RESP_LAG_RAD        = (0.0, 0.0, np.deg2rad(30.0))                    # rad, per-axis phase lag re the loop phase (y = reference, 0); z 30 deg is a PLACEHOLDER
RESP_PERIOD_S       = 4.0                                             # s, one nominal breath (motion + dwell)
RESP_DWELL_FRAC     = 0.4                                             # of the period, held at home (end-exhale)
RESP_CYCLES         = 5                                               # breaths per test phase
RESP_AMP_SCALE_RANGE = (1.0, 1.0)                                     # (lo, hi), per-breath displacement scale drawn uniformly; (1, 1) = identical breaths
RESP_PERIOD_SCALE_RANGE = (1.0, 1.0)                                  # (lo, hi), per-breath period scale (motion and dwell) drawn uniformly
RESP_VAR_SEED       = 1                                               # numpy default_rng seed of the per-breath draws (resp_breath_scales)

# ---- still sets ----------------------------------------------------------------------
REF_STILL_S         = 10.0                                            # s, still reference at home before the breaths
DRIFT_STILL_S       = 10.0                                            # s, still set at home after the breaths (live only)
STILL_SETTLE_S      = 5.0                                             # s, arm still at home, nothing commanded, before each still set records
ARMONLY_TAIL_S      = 3.0                                             # s, arm-only run: hold at home after the last breath (streamed)

# ---- acquisition ---------------------------------------------------------------------
RAW_NO_SPECKLE      = False                                           # raw runs record the interrogation pulse only (as --no-speckle)
DRY_ARM_NOISE_M     = 10e-6                                           # m, fake-arm pose noise (FakeURArm default is 1 um)
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "exp2_respiration")


def resp_coefficients(extent_m=None, sign=None, lag_rad=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis respiration loop as p(phi) = A (1 - cos phi) + B sin phi (geometry.ellipse_loop).

    Axis i: d_i(phi) = s_i r_i [cos(lag_i) - cos(phi - lag_i)], r_i = extent_i / 2, which expands to
    A_i = s_i r_i cos(lag_i), B_i = -s_i r_i sin(lag_i). Every axis spans exactly extent_i p-p and
    d(0) = 0 (home = end-exhale); with lag_i != 0 axis i runs between s_i r_i (cos lag_i - 1) and
    s_i r_i (cos lag_i + 1), i.e. it passes home by r_i (1 - cos lag_i) on the far side.

    :param extent_m: RESP_EXTENT_M override, p-p per A axis (x, y, z)
    :type extent_m: sequence of 3 float >= 0, not all 0, or None, m
    :param sign: RESP_SIGN override, +1 / -1 per axis (direction at inhale)
    :type sign: sequence of 3 float or None
    :param lag_rad: RESP_LAG_RAD override, per-axis lag re the loop phase
    :type lag_rad: sequence of 3 float or None, rad
    :returns: (A (3,), B (3,)), m
    :rtype: tuple of ndarray
    :raises ValueError: wrong shape, a negative or all-zero extent, a sign other than +-1, a non-finite lag
    """
    ext = np.array(RESP_EXTENT_M if extent_m is None else extent_m, dtype=float)  # (3,) m, copy
    sg = np.array(RESP_SIGN if sign is None else sign, dtype=float)               # (3,)
    lag = np.array(RESP_LAG_RAD if lag_rad is None else lag_rad, dtype=float)     # (3,) rad
    if ext.shape != (3,) or sg.shape != (3,) or lag.shape != (3,):
        raise ValueError("RESP_EXTENT_M, RESP_SIGN and RESP_LAG_RAD need 3 components (x, y, z)")
    if not np.all(np.isfinite(ext)) or np.any(ext < 0) or not np.any(ext > 0):
        raise ValueError(f"RESP_EXTENT_M must be >= 0 per axis and not all zero, got {ext.tolist()}")
    if not np.all(np.isin(sg, (-1.0, 1.0))):
        raise ValueError(f"RESP_SIGN entries must be +1 or -1, got {sg.tolist()}")
    if not np.all(np.isfinite(lag)):
        raise ValueError(f"RESP_LAG_RAD must be finite, got {lag.tolist()}")
    r = ext / 2.0
    return sg * r * np.cos(lag), -sg * r * np.sin(lag)


def resp_breath_scales(cycles: int, amp_range=None, period_range=None, seed: int | None = None
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Per-breath amplitude and period scales of the "resp" regime, reproducible from the seed.

    Draw order (stable): one numpy.random.default_rng(seed); first all ``cycles`` amplitude scales
    (rng.uniform(lo, hi, cycles)), then all ``cycles`` period scales from the same generator. So the
    amplitude sequence for a seed does not depend on the period range, and lo == hi gives exactly lo.

    :param cycles: breaths
    :type cycles: int
    :param amp_range: RESP_AMP_SCALE_RANGE override, (lo, hi)
    :type amp_range: sequence of 2 float or None, 0.2 <= lo <= hi <= 2.0
    :param period_range: RESP_PERIOD_SCALE_RANGE override, (lo, hi)
    :type period_range: sequence of 2 float or None, 0.2 <= lo <= hi <= 2.0
    :param seed: RESP_VAR_SEED override
    :type seed: int >= 0 or None
    :returns: (amplitude scales (cycles,), period scales (cycles,))
    :rtype: tuple of ndarray
    :raises ValueError: a range outside 0.2 <= lo <= hi <= 2.0, or a negative / non-integer seed
    """
    ar = tuple(float(x) for x in (RESP_AMP_SCALE_RANGE if amp_range is None else amp_range))
    pr = tuple(float(x) for x in (RESP_PERIOD_SCALE_RANGE if period_range is None else period_range))
    seed = RESP_VAR_SEED if seed is None else seed
    for name, (lo, hi) in (("RESP_AMP_SCALE_RANGE", ar), ("RESP_PERIOD_SCALE_RANGE", pr)):
        if not 0.2 <= lo <= hi <= 2.0:
            raise ValueError(f"{name} must satisfy 0.2 <= lo <= hi <= 2.0, got {(lo, hi)}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"RESP_VAR_SEED must be an integer >= 0, got {seed!r}")
    rng = np.random.default_rng(int(seed))
    amp = rng.uniform(ar[0], ar[1], cycles)                       # (cycles,)
    per = rng.uniform(pr[0], pr[1], cycles)                       # (cycles,)
    return amp, per


def resp_trajectory(extent_m=None, sign=None, lag_rad=None, period_s: float | None = None,
                    dwell_frac: float | None = None, cycles: int | None = None, amp_range=None,
                    period_range=None, seed: int | None = None) -> G.Trajectory:
    """Respiration-like loop (regime "resp"): a planar ellipse through home (end-exhale).

    Per axis d_i(phi) = s_i r_i [cos(lag_i) - cos(phi - lag_i)] (resp_coefficients), driven by
    geometry.ellipse_loop with the tilted_ellipse timing: dwell at home, then ``cycles`` x (inhale
    phi 0 -> pi, exhale pi -> 2 pi, dwell at home). tilted_ellipse cannot express it (it forces the
    sin term orthogonal to the cos term). End-inhale is phi = pi, the reference axis's (lag 0)
    peak; sampled exactly when the motion part has an even sample count (default 300). Each breath is
    ``period_s`` to within one sample; the phase starts and ends at rest at home.

    Ellipse: p = c + U cos phi + V sin phi with c = A, U = -A, V = B; semi-axis vectors from the
    SVD of [U V] (semi_major_m, semi_minor_m), normal = U x V normalised (None when the loop is a
    line, all lags 0 or pi). loop_width_m = 2 |semi_minor|: the largest separation of the inhale and
    exhale halves measured normal to the major axis. range_min_m / range_max_m are the sampled per-axis
    extremes (a lagged axis passes home); geometry.validate_trajectory sees the same samples, so the
    clearance check uses the true minimum z. Segments as sweep_trajectory: "lead_in" (first dwell),
    "c<NN>_inhale" / "c<NN>_exhale" / "c<NN>_dwell" with inclusive i0 / i1 and t0_s / t1_s; a dwell
    segment's t0_s / t1_s are where the dwell at home starts and ends.

    Breath-to-breath variation (resp_breath_scales): breath k has every displacement times a_k and its
    whole period (motion and dwell, dwell fraction unchanged) times q_k; the lead-in dwell is nominal.
    meta["breaths"] has one row per breath (index from 1, amp_scale, period_scale, realised period_s,
    start_s, end_inhale_s, dwell_start_s, end_s and the sample indices i_start, i_end_inhale,
    i_dwell_start, i_end), the same indices as the segments. peak speed / acceleration, ranges and
    duration are of the realised path; the ellipse geometry keys (A_m ... loop_width_m) are nominal.
    With both ranges (1, 1) the samples equal the unvaried loop exactly.

    :param extent_m: RESP_EXTENT_M override (resp_coefficients)
    :type extent_m: sequence of 3 float or None, m
    :param sign: RESP_SIGN override
    :type sign: sequence of 3 float or None
    :param lag_rad: RESP_LAG_RAD override
    :type lag_rad: sequence of 3 float or None, rad
    :param period_s: RESP_PERIOD_S override, one breath including the dwell
    :type period_s: float or None, s
    :param dwell_frac: RESP_DWELL_FRAC override, fraction of the period held at home
    :type dwell_frac: float or None, [0, 1)
    :param cycles: RESP_CYCLES override, breaths
    :type cycles: int or None
    :param amp_range: RESP_AMP_SCALE_RANGE override (resp_breath_scales)
    :type amp_range: sequence of 2 float or None
    :param period_range: RESP_PERIOD_SCALE_RANGE override
    :type period_range: sequence of 2 float or None
    :param seed: RESP_VAR_SEED override
    :type seed: int or None
    :returns: trajectory starting and ending at rest at home
    :rtype: G.Trajectory
    :raises ValueError: bad extent / sign / lag, period <= 0, dwell outside [0, 1), cycles < 1, a bad
        range or seed, or a motion part shorter than 2 samples
    """
    A, B = resp_coefficients(extent_m, sign, lag_rad)
    T = float(RESP_PERIOD_S if period_s is None else period_s)
    f = float(RESP_DWELL_FRAC if dwell_frac is None else dwell_frac)
    n = int(RESP_CYCLES if cycles is None else cycles)
    if T <= 0 or not 0 <= f < 1 or n < 1:
        raise ValueError(f"resp needs period > 0, 0 <= dwell < 1, cycles >= 1 (got {T}, {f}, {n})")
    amp, per = resp_breath_scales(n, amp_range, period_range, seed)
    tr = G.ellipse_loop(A, B, T, f, n, amp_scales=amp, period_scales=per)
    rate, n_dwell = tr.rate_hz, tr.meta["n_dwell"]
    segments = [{"label": "lead_in", "kind": "dwell", "cycle": None, "i0": 0, "i1": n_dwell}]
    breaths, i0 = [], n_dwell
    for c, (nm, nd) in enumerate(zip(tr.meta["n_move_k"], tr.meta["n_dwell_k"]), start=1):
        ip = i0 + nm // 2                                           # phi = pi (exact for even motion samples)
        segments += [{"label": f"c{c:02d}_inhale", "kind": "inhale", "cycle": c, "i0": i0, "i1": ip},
                     {"label": f"c{c:02d}_exhale", "kind": "exhale", "cycle": c, "i0": ip, "i1": i0 + nm},
                     {"label": f"c{c:02d}_dwell", "kind": "dwell", "cycle": c, "i0": i0 + nm, "i1": i0 + nm + nd}]
        breaths.append({"index": c, "amp_scale": float(amp[c - 1]), "period_scale": float(per[c - 1]),
                        "period_s": (nm + nd) / rate, "start_s": i0 / rate, "end_inhale_s": ip / rate,
                        "dwell_start_s": (i0 + nm) / rate, "end_s": (i0 + nm + nd) / rate, "i_start": i0,
                        "i_end_inhale": ip, "i_dwell_start": i0 + nm, "i_end": i0 + nm + nd})
        i0 += nm + nd
    if segments[-1]["i1"] != len(tr) - 1:
        raise RuntimeError("geometry.ellipse_loop layout changed: resp segment indices would be wrong")
    for g in segments:
        g.update(t0_s=g["i0"] / rate, t1_s=g["i1"] / rate)
    W, sv, _ = np.linalg.svd(np.column_stack([-A, B]))             # W (3, 3), sv (2,) m
    nrm = np.cross(-A, B)                                          # (3,) m^2
    nn = float(np.linalg.norm(nrm))
    dt = 1.0 / rate
    v = np.linalg.norm(np.diff(tr.p, axis=0), axis=1) / dt        # (n_samples - 1,) m/s
    acc = np.linalg.norm(np.diff(tr.p, 2, axis=0), axis=1) / dt**2  # (n_samples - 2,) m/s^2
    peaks = [g["i1"] for g in segments if g["kind"] == "inhale"]
    ext, sg, lag = (np.array(x if y is None else y, dtype=float) for x, y in
                    ((RESP_EXTENT_M, extent_m), (RESP_SIGN, sign), (RESP_LAG_RAD, lag_rad)))
    tr.meta = {"kind": "resp", "dof": "translation", "extent_m": ext.tolist(), "sign": sg.tolist(),
               "lag_rad": lag.tolist(), "period_s": T, "dwell_frac": f, "cycles": n,
               "A_m": A.tolist(), "B_m": B.tolist(), "center_m": A.tolist(),
               "semi_major_m": (W[:, 0] * sv[0]).tolist(), "semi_minor_m": (W[:, 1] * sv[1]).tolist(),
               "plane_normal": (nrm / nn).tolist() if nn > 1e-18 else None, "loop_width_m": float(2 * sv[1]),
               "range_min_m": tr.p.min(axis=0).tolist(), "range_max_m": tr.p.max(axis=0).tolist(),
               "move_s": tr.meta["n_move"] / rate, "dwell_s": n_dwell / rate,
               "cycle_s": (tr.meta["n_move"] + n_dwell) / rate,
               "amp_scale_range": list(map(float, RESP_AMP_SCALE_RANGE if amp_range is None else amp_range)),
               "period_scale_range": list(map(float, RESP_PERIOD_SCALE_RANGE if period_range is None else period_range)),
               "var_seed": int(RESP_VAR_SEED if seed is None else seed), "draw_order": "amplitudes then periods",
               "breaths": breaths,
               "end_inhale_m": tr.p[peaks[0]].tolist(), "end_inhale_s": [i / rate for i in peaks],
               "peak_speed_m_s": float(v.max()), "peak_accel_m_s2": float(acc.max()),
               "segments": segments, "duration_s": tr.duration_s}
    return tr


RESP_PARAM_KEYS = ("kind", "extent_m", "sign", "lag_rad", "period_s", "dwell_frac", "cycles", "semi_major_m",
                   "semi_minor_m", "plane_normal", "loop_width_m", "range_min_m", "range_max_m", "end_inhale_m",
                   "end_inhale_s", "peak_speed_m_s", "peak_accel_m_s2", "segments", "duration_s", "amp_scale_range",
                   "period_scale_range", "var_seed", "draw_order", "breaths")   # trajectory_meta keys copied to params as resp_<key>


def still_trajectory(duration_s: float, kind: str) -> G.Trajectory:
    """Arm holding at home; it is still streamed so the pose is logged.

    :param duration_s: hold time
    :type duration_s: float, s
    :param kind: trajectory_meta "kind" ("reference_still" or "drift_still")
    :type kind: str
    :returns: pure hold at p = 0, R = I
    :rtype: G.Trajectory
    """
    tr = G.hold(np.zeros(3), np.eye(3), duration_s)
    tr.meta = {"kind": kind, "duration_s": duration_s}
    return tr


def build_phases(prf_hz: float, events: list, mode: str = C.MODE_LIVE, repeat: int = 1
                 ) -> tuple[list[session.PhaseSpec], dict]:
    """Still reference, breaths, and (live) still drift phase at one PRF in one mode, plus params["exp2"].

    The reference and test trajectories do not depend on mode or PRF (pairing). The still phases
    carry settle_s = STILL_SETTLE_S (session waits that long, arm still at home, before recording).

    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param events: events per iteration (events.event_list(prf_hz, mode))
    :type events: list of EventSpec
    :param mode: "live" or "raw"
    :type mode: str
    :param repeat: run repeat number (motion id "resp-r<repeat>")
    :type repeat: int
    :returns: (phases, params["exp2"])
    :rtype: tuple
    """
    if mode not in (C.MODE_LIVE, C.MODE_RAW):
        raise ValueError(f"mode {mode!r}: build_phases is for live / raw (arm only: build_armonly_phases)")
    test, ref = resp_trajectory(), still_trajectory(REF_STILL_S, "reference_still")
    drift = mode == C.MODE_LIVE
    phases = [session.PhaseSpec("reference", "reference", ref, events, prf_hz, mode=mode, settle_s=STILL_SETTLE_S),
              session.PhaseSpec("test", "test", test, events, prf_hz, reference_phase="reference", mode=mode)]
    if drift:
        phases.append(session.PhaseSpec("drift", C.ROLE_DRIFT, still_trajectory(DRIFT_STILL_S, "drift_still"), events,
                                        prf_hz, reference_phase="reference", mode=mode, settle_s=STILL_SETTLE_S))
    m = test.meta
    params = {"regime": REGIME, "resp": True, "dof": "translation", "prf_hz": prf_hz, "mode": mode, "repeat": repeat,
              "ref_motion": "still", "ref_still_s": REF_STILL_S, "drift_still_s": DRIFT_STILL_S, "drift_phase": drift,
              "still_settle_s": STILL_SETTLE_S, "settle_s": {p.name: p.settle_s for p in phases},
              "events": [e.name for e in events]}
    params.update({f"resp_{k}": m[k] for k in RESP_PARAM_KEYS})
    return phases, params


def build_armonly_phases(repeat: int = 1) -> tuple[list[session.PhaseSpec], dict]:
    """The arm-only run: one phase "test" in C.MODE_ARM_ONLY, STILL_SETTLE_S still at home (settle_s),
    the breaths, then ARMONLY_TAIL_S held at home, no events and no array program.

    :param repeat: run repeat number (motion id "resp-r<repeat>")
    :type repeat: int
    :returns: (phases, params["exp2"])
    :rtype: tuple
    """
    breaths = resp_trajectory()
    tr = breaths.then(G.hold(np.zeros(3), np.eye(3), ARMONLY_TAIL_S))
    tr.meta = {**breaths.meta, "armonly_tail_s": ARMONLY_TAIL_S, "breaths_duration_s": breaths.duration_s,
               "duration_s": tr.duration_s}
    phases = [session.PhaseSpec("test", "test", tr, [], 0.0, mode=C.MODE_ARM_ONLY, settle_s=STILL_SETTLE_S)]
    m = tr.meta
    params = {"regime": REGIME, "resp": True, "dof": "translation", "prf_hz": None, "mode": C.MODE_ARM_ONLY,
              "repeat": repeat, "arm_only": True, "ref_motion": None, "drift_phase": False,
              "still_settle_s": STILL_SETTLE_S, "armonly_tail_s": ARMONLY_TAIL_S, "settle_s": {"test": STILL_SETTLE_S},
              "events": []}
    params.update({f"resp_{k}": m[k] for k in RESP_PARAM_KEYS})
    return phases, params


def motion_id(repeat: int, phases: list[session.PhaseSpec]) -> str:
    """:returns: runfile.motion_id("resp-r<repeat>", commanded paths), e.g. "resp-r1-1a2b3c4d"
    :rtype: str
    """
    return runfile.motion_id(f"{REGIME}-r{repeat}", [p.trajectory for p in phases])


def check_plan(phases: list[session.PhaseSpec]) -> tuple[dict, list[str]]:
    """session.plan at the full stored channel count; problems = raw phases needing > 1 segment
    (a second segment would leave a transfer gap of minutes inside the breaths).

    :param phases: phases
    :type phases: list of session.PhaseSpec
    :returns: (plan, problems)
    :rtype: tuple
    """
    pl = session.plan(phases, len(array_io.load_channel_map()))
    problems = []
    for ph in phases:
        p = pl[ph.name]
        if p["kind"] == "raw" and p["n_seg"] > 1:
            problems.append(f"raw phase {ph.name}: {ph.acq_duration_s:.1f} s at {ph.prf_hz:g} Hz needs "
                            f"{p['n_seg']} segments (one holds {p['n_per'] / ph.prf_hz:.0f} s); shorten the motion "
                            "(RESP_CYCLES, RESP_PERIOD_S, RESP_PERIOD_SCALE_RANGE, REF_STILL_S), turn the speckle "
                            "events off (RAW_NO_SPECKLE) or lower the rate")
    return pl, problems


def print_plan(mode: str, prf_hz: float | None, events: list, repeat: int) -> list[str]:
    """Durations, iterations and segments of each phase (no device is touched); returns problems."""
    if mode == C.MODE_ARM_ONLY:
        phases, _ = build_armonly_phases(repeat)
    else:
        phases, _ = build_phases(prf_hz, events, mode, repeat)
    pl, problems = check_plan(phases)
    for ph in phases:
        p = pl[ph.name]
        tag = run_tag(motion_id(repeat, phases), mode, prf_hz)
        warn = "  <- MORE THAN ONE SEGMENT" if p["kind"] == "raw" and p["n_seg"] > 1 else ""
        warn += f"  (+ {ph.settle_s:g} s settle at home before recording)" if ph.settle_s else ""
        print(f"{tag:<40} {ph.name:<10} {p['kind']:<9} {ph.acq_duration_s:6.1f} s {p['n_iter']:7d} iter  "
              f"{p['n_seg']} x {p['n_per']}  {len(ph.events)} event(s){warn}")
    return problems


def run_tag(mid: str, mode: str, prf_hz: float | None) -> str:
    """:returns: file-name tag: runfile.paired_tag for live / raw, "<motion id>_armonly" for an arm-only run
    :rtype: str
    """
    return f"{mid}_{C.MODE_ARM_ONLY}" if mode == C.MODE_ARM_ONLY else runfile.paired_tag(mid, mode, prf_hz)


def main(argv: list[str] | None = None) -> list[str]:
    """Run the breathing motion in one mode (at one PRF unless arm only).

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :returns: run-file paths written
    :rtype: list of str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--mode", choices=MODES, required=True,
                    help="live (board norms), raw (all waveforms) or armonly (arm motion only, no array)")
    ap.add_argument("--rate", type=float, default=None, help="PRF, Hz (live / raw; protocol: events.rates(mode))")
    ap.add_argument("--repeat", type=int, default=1, help="run repeat number (motion id resp-r<repeat>)")
    ap.add_argument("--out-dir", default=None, help="directory for the run file (default save_data/<day>)")
    ap.add_argument("--no-speckle", action="store_true", help="raw mode: interrogation pulse only (also RAW_NO_SPECKLE)")
    ap.add_argument("--plan", action="store_true", help="print phase durations and segments, run nothing")
    args = ap.parse_args(argv)

    arm_only = args.mode == C.MODE_ARM_ONLY
    if arm_only:
        bad = [f for f, on in (("--rate", args.rate is not None), ("--array", args.array),
                               ("--power-supply", args.power_supply), ("--no-speckle", args.no_speckle)) if on]
        if bad:
            ap.error(f"--mode armonly never uses the array or the supply: drop {' '.join(bad)}")
        events = []
    else:
        if args.rate is None:
            ap.error("--rate is required for live and raw")
        if args.rate not in EV.rates(args.mode):
            print(f"note: {args.rate:g} Hz is not a protocol rate for {args.mode} mode {EV.rates(args.mode)}")
        events = EV.event_list(args.rate, args.mode, speckle=False if (args.no_speckle or RAW_NO_SPECKLE) else None)
    if args.plan:
        try:
            problems = print_plan(args.mode, args.rate, events, args.repeat)
        except ValueError as exc:
            problems = [str(exc)]
        for p in problems:
            print("PROBLEM:", p)
        return []
    if args.out and args.out_dir:
        ap.error("use --out or --out-dir, not both")
    try:
        phases, params = (build_armonly_phases(args.repeat) if arm_only else
                          build_phases(args.rate, events, args.mode, args.repeat))
    except ValueError as exc:
        ap.error(str(exc))
    _, problems = check_plan(phases)
    if problems:
        ap.error("; ".join(problems))
    devices = session.devices_from_args(args)
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": DRY_ARM_NOISE_M}
    mid = motion_id(args.repeat, phases)
    tag = run_tag(mid, args.mode, args.rate)
    if args.out:
        out = args.out
    elif args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out = os.path.join(args.out_dir, f"{EXPERIMENT}_{tag}.h5")
    else:
        out = runfile.new_run_path(EXPERIMENT, tag)
    if os.path.exists(out):
        ap.error(f"{out} exists; run files are never overwritten")
    print(f"{tag}: " + ", ".join(f"{p.name} {p.acq_duration_s:.1f} s" for p in phases) + f" -> {out}", flush=True)
    path = session.run(EXPERIMENT, phases, devices, args.calibration, out,
                       params={EXPERIMENT: {**params, "motion_id": mid, "run_tag": tag}})
    print(path, flush=True)
    return [path]


if __name__ == "__main__":
    main(sys.argv[1:])
