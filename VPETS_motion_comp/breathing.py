"""The breathing path the arm runs in every stage of this experiment (DESIGN.md D10).

Copied from ``vpets_in_vitro_2026/exp2_respiration.py`` (resp_coefficients, resp_breath_scales,
resp_trajectory, still_trajectory, RESP_PARAM_KEYS) on 2026-12-03, unchanged except for the
settings below and the removal of run_vpets.py's override hook: this directory owns its copy.

The path: a planar ellipse through home (end-exhale). Per array axis i the displacement is
s_i r_i [cos(lag_i) - cos(phi - lag_i)], r_i = RESP_EXTENT_M[i] / 2, driven by
geometry.ellipse_loop with a dwell of RESP_DWELL_FRAC of each breath at home. Breath k is scaled
in displacement by a_k and in period by q_k, both drawn uniformly from the scale ranges with
RESP_VAR_SEED (resp_breath_scales), so the per-breath variation is reproducible.

Two paths, chosen by the function called, never by a flag:

- ``resp_trajectory`` (S3 references and S6 treatment): breaths vary per RESP_AMP_SCALE_RANGE and
  RESP_PERIOD_SCALE_RANGE.
- ``imaging_trajectory_no_variation`` (S2 motion imaging only): every breath identical, both
  scales fixed at 1 (S2_AMP_SCALE_RANGE / S2_PERIOD_SCALE_RANGE), because pigMotion aligns every
  probe angle's clip at its start frame and assumes the same breath in each.

meta["breath_variation"] says which one built a path.

``excursion_pose`` maps the excursion phase of DESIGN.md D8 (0 = leaving rest, 1 = back at rest)
to the nominal breath's displacement, for checks that park the arm where a reference was taken.
"""

from __future__ import annotations

import numpy as np

from common import geometry as G

# ---- breaths (D10, starting from exp2; all PLACEHOLDER until the bench says otherwise) ------------
RESP_EXTENT_M       = (0.004, 0.013, 0.005)                           # m, peak-to-peak per A axis (x, y, z): 4 / 13 / 5 mm (D10:
                                                                      #   y cut from exp2's 15 so the 1.1-scaled peak speed stays near 30 mm/s)
RESP_SIGN           = (1.0, 1.0, -1.0)                                # +-1 per A axis, direction at inhale: +x, +y (bench down), -z = toward the array
RESP_LAG_RAD        = (0.0, 0.0, np.deg2rad(30.0))                    # rad, per-axis phase lag re the loop phase (y = reference); z 30 deg as exp2
RESP_PERIOD_S       = 4.0                                             # s, one nominal breath (motion + dwell)
RESP_DWELL_FRAC     = 0.4                                             # of the period, held at home (end-exhale)
RESP_CYCLES         = 5                                               # breaths, default only: each stage passes its own count
RESP_AMP_SCALE_RANGE = (0.9, 1.1)                                     # (lo, hi), per-breath displacement scale, uniform
RESP_PERIOD_SCALE_RANGE = (0.9, 1.1)                                  # (lo, hi), per-breath period scale (motion and dwell), uniform
RESP_VAR_SEED       = 1                                               # numpy default_rng seed of the per-breath draws

# ---- S2 motion imaging: no per-breath variation (pigMotion assumes the same breath at every angle) ----
S2_AMP_SCALE_RANGE  = (1.0, 1.0)                                      # (lo, hi), fixed: every breath at nominal displacement
S2_PERIOD_SCALE_RANGE = (1.0, 1.0)                                    # (lo, hi), fixed: every breath at nominal period


def resp_coefficients(extent_m=None, sign=None, lag_rad=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-axis respiration loop as p(phi) = A (1 - cos phi) + B sin phi (geometry.ellipse_loop).

    Axis i: d_i(phi) = s_i r_i [cos(lag_i) - cos(phi - lag_i)], r_i = extent_i / 2, which expands to
    A_i = s_i r_i cos(lag_i), B_i = -s_i r_i sin(lag_i). Every axis spans exactly extent_i p-p and
    d(0) = 0 (home = end-exhale); with lag_i != 0 axis i passes home by r_i (1 - cos lag_i).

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
    """Per-breath amplitude and period scales, reproducible from the seed.

    Draw order (stable): one numpy.random.default_rng(seed); first all ``cycles`` amplitude scales,
    then all ``cycles`` period scales from the same generator, so the amplitude sequence for a seed
    does not depend on the period range, and lo == hi gives exactly lo.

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
    """Respiration-like loop: a planar ellipse through home (end-exhale), starting and ending at rest.

    Dwell at home, then ``cycles`` x (inhale phi 0 -> pi, exhale pi -> 2 pi, dwell at home).
    End-inhale is phi = pi, sampled exactly when the motion part has an even sample count. Segments
    "lead_in", "c<NN>_inhale" / "c<NN>_exhale" / "c<NN>_dwell" with inclusive i0 / i1 and t0_s / t1_s.
    meta["breaths"] has one row per breath (amp_scale, period_scale, realised period_s, start_s,
    end_inhale_s, dwell_start_s, end_s and the matching sample indices). Peak speed / acceleration
    and ranges are of the realised path; the ellipse geometry keys are nominal.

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
               "segments": segments, "duration_s": tr.duration_s,
               "breath_variation": bool(np.ptp(amp) > 0 or np.ptp(per) > 0)}
    return tr


def imaging_trajectory_no_variation(cycles: int, **resp_kw) -> G.Trajectory:
    """The S2 motion-imaging path: resp_trajectory with every breath identical (S2_AMP_SCALE_RANGE,
    S2_PERIOD_SCALE_RANGE = (1, 1)). Not for S3 or S6, which keep the per-breath variation.

    :param cycles: breaths
    :type cycles: int
    :param resp_kw: resp_trajectory overrides other than the scale ranges (extent_m, sign, lag_rad,
        period_s, dwell_frac, seed)
    :type resp_kw: dict
    :returns: trajectory starting and ending at rest at home; meta["breath_variation"] False
    :rtype: G.Trajectory
    :raises ValueError: a scale range passed in resp_kw
    """
    if "amp_range" in resp_kw or "period_range" in resp_kw:
        raise ValueError("the S2 path fixes both scale ranges; use resp_trajectory for a varied path")
    tr = resp_trajectory(cycles=cycles, amp_range=S2_AMP_SCALE_RANGE, period_range=S2_PERIOD_SCALE_RANGE, **resp_kw)
    assert not tr.meta["breath_variation"]
    return tr


RESP_PARAM_KEYS = ("kind", "extent_m", "sign", "lag_rad", "period_s", "dwell_frac", "cycles", "semi_major_m",
                   "semi_minor_m", "plane_normal", "loop_width_m", "range_min_m", "range_max_m", "end_inhale_m",
                   "end_inhale_s", "peak_speed_m_s", "peak_accel_m_s2", "segments", "duration_s", "amp_scale_range",
                   "period_scale_range", "var_seed", "draw_order", "breaths", "breath_variation")   # trajectory_meta keys copied to params as resp_<key>


def still_trajectory(duration_s: float, kind: str) -> G.Trajectory:
    """Arm holding at home; it is still streamed so the pose is logged.

    :param duration_s: hold time
    :type duration_s: float, s
    :param kind: trajectory_meta "kind"
    :type kind: str
    :returns: pure hold at p = 0, R = I
    :rtype: G.Trajectory
    """
    tr = G.hold(np.zeros(3), np.eye(3), duration_s)
    tr.meta = {"kind": kind, "duration_s": duration_s}
    return tr


def excursion_pose(phase: np.ndarray, **resp_kw) -> np.ndarray:
    """Displacement of the nominal breath (unscaled: amplitude and period scales (1, 1)) at
    excursion phase ``phase`` (DESIGN.md D8: 0 = leaving rest, 1 = back at rest, time-normalised
    over the motion part). NaN (the rest reference's phase) maps to home.

    :param phase: excursion phases, (n,) in [0, 1] or NaN
    :type phase: ndarray
    :param resp_kw: resp_trajectory overrides other than cycles / ranges (extent_m, sign, lag_rad,
        period_s, dwell_frac)
    :type resp_kw: dict
    :returns: phantom displacement in A, (n, 3) m
    :rtype: ndarray
    """
    tr = resp_trajectory(cycles=1, amp_range=(1.0, 1.0), period_range=(1.0, 1.0), **resp_kw)
    b = tr.meta["breaths"][0]
    i0, i1 = b["i_start"], b["i_dwell_start"]
    ph = np.atleast_1d(np.asarray(phase, float))                  # (n,)
    out = np.zeros((len(ph), 3))
    ok = np.isfinite(ph)
    idx = np.rint(i0 + np.clip(ph[ok], 0.0, 1.0) * (i1 - i0)).astype(int)
    out[ok] = tr.p[idx]
    return out
