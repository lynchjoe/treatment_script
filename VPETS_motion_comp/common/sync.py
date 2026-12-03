"""Offline clock fitting: board clocks and the robot controller clock onto host perf_counter.

Inputs are the raw values in the run file; nothing here runs during acquisition.

- Board -> reference board: each board stamps its records with its own CLOCK_MONOTONIC
  (offsets up to 0.23 s, ~50 ppm skew; scout_array Q3). All boards fire on the same sync
  line, so a per-board linear fit onto one reference board over the run removes offset
  and skew; the residuals measure cross-board spread.
- Reference board -> host: anchors only. Each segment's first pulse fires ~``start_latency``
  after ``executeCommand`` returns (midpoint of the before/after perf_counter stamps is
  used); with >= 2 segments the skew is fitted, otherwise taken as 1 (52 ppm over 20 s is
  1 ms). ``start_latency`` is NOT measured yet (config.START_LATENCY_S, open question:
  the one-time TTL validation is what fixes it). Realtime markers, if an event set them,
  give a lower-envelope fit instead.
- Controller -> host: lower envelope of host receipt time vs controller timestamp over
  windows of CTRL_FIT_WINDOW_S (receipt = sample + latency >= minimum latency). The
  residual is the receipt latency above the minimum; the minimum itself (network + parse,
  likely < 1 ms) is not removable and is reported as unknown.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import config as C


@dataclass
class LinearFit:
    """y = a + b (x - x0).

    :ivar a: intercept at x0
    :ivar b: slope
    :ivar x0: conditioning origin
    :ivar residual: y - fit(x) of the points used, s
    :ivar method: description
    """
    a: float
    b: float
    x0: float
    residual: np.ndarray
    method: str
    bound_s: float = 0.0    # worst-case error not captured by the residual (unfitted skew), s

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.a + self.b * (np.asarray(x, float) - self.x0)

    def summary(self) -> dict:
        """:returns: slope ppm, residual statistics in ms
        :rtype: dict
        """
        r = self.residual
        return {"method": self.method, "skew_ppm": (self.b - 1.0) * 1e6, "n": int(len(r)),
                "resid_ms_p50": float(np.median(r) * 1e3) if len(r) else np.nan,
                "resid_ms_p99": float(np.percentile(r, 99) * 1e3) if len(r) else np.nan,
                "resid_ms_max": float(np.max(np.abs(r)) * 1e3) if len(r) else np.nan,
                "bound_ms": self.bound_s * 1e3}


def least_squares(x: np.ndarray, y: np.ndarray, method: str = "least squares") -> LinearFit:
    """:param x: abscissae, (n,)
    :type x: ndarray
    :param y: ordinates, (n,)
    :type y: ndarray
    :param method: label
    :type method: str
    :returns: fit (slope 1 when n == 1)
    :rtype: LinearFit
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0 = float(x[0])
    if len(x) == 1:
        return LinearFit(float(y[0]), 1.0, x0, np.zeros(1), method + " (1 point, slope 1)")
    b, a = np.polyfit(x - x0, y, 1)
    return LinearFit(float(a), float(b), x0, y - (a + b * (x - x0)), method)


def lower_envelope(x: np.ndarray, y: np.ndarray, window: float, n_iter: int = 3) -> LinearFit:
    """Line under the cloud y >= fit(x): fit through the per-window minima of y - fit(x).

    :param x: e.g. controller timestamps, (n,) s
    :type x: ndarray
    :param y: e.g. host receipt times, (n,) s
    :type y: ndarray
    :param window: bin width on x, s
    :type window: float
    :param n_iter: refinements
    :type n_iter: int
    :returns: fit; residual = y - fit(x) >= ~0
    :rtype: LinearFit
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0 = float(x[0])
    a, b = float(np.min(y - (x - x0))), 1.0
    bins = np.floor((x - x0) / window).astype(np.int64)
    for _ in range(n_iter):
        r = y - (a + b * (x - x0))
        order = np.lexsort((r, bins))
        first = np.r_[True, bins[order][1:] != bins[order][:-1]]
        pick = order[first]
        if len(pick) >= 2:
            b, a = np.polyfit(x[pick] - x0, y[pick], 1)
        else:
            a = float(y[pick][0] - (x[pick][0] - x0))
    r = y - (a + b * (x - x0))
    a += float(r.min())
    return LinearFit(float(a), float(b), x0, y - (a + b * (x - x0)), f"lower envelope, {window} s windows")


def fit_board_clocks(board_t: np.ndarray, board: np.ndarray) -> dict:
    """Map every board's stamps onto the lowest-numbered board.

    :param board_t: per-channel stamps, (n_pulses, n_ch) s
    :type board_t: ndarray
    :param board: board of each channel, (n_ch,)
    :type board: ndarray
    :returns: ref_board, fits {board: LinearFit(board time -> ref time)}, ref_t (n_pulses,)
        per-pulse median across boards on the reference clock, spread_s (n_pulses,) max-min
        across boards after mapping
    :rtype: dict
    """
    board_t = np.asarray(board_t, float)
    boards = np.unique(board)
    per = {b: np.median(board_t[:, board == b], axis=1) for b in boards}
    ref = int(boards[0])
    fits = {int(b): least_squares(per[b], per[ref], f"board {b} -> board {ref}") for b in boards}
    mapped = np.stack([fits[int(b)](per[b]) for b in boards], axis=1)
    return {"ref_board": ref, "fits": fits, "ref_t": np.median(mapped, axis=1),
            "spread_s": mapped.max(axis=1) - mapped.min(axis=1)}


SKEW_BOUND_PPM = 100.0       # board clock vs host, bound used when the skew cannot be fitted (seen ~52 ppm)
MIN_ANCHOR_SPAN_S = 5.0      # anchors closer than this in time do not fit a slope


def fit_array_to_host(ref_t: np.ndarray, first_pulse: np.ndarray, host_t_before: np.ndarray,
                      host_t_after: np.ndarray, start_latency_s: float = C.START_LATENCY_S,
                      marks: np.ndarray | None = None, mark_pulses: np.ndarray | None = None) -> LinearFit:
    """Reference-board time -> host perf_counter from segment anchors.

    With anchors spanning >= MIN_ANCHOR_SPAN_S the skew is fitted; otherwise the slope is 1
    and ``bound_s`` = SKEW_BOUND_PPM x the span of ``ref_t`` (the skew's worst-case drift).
    Prefer ``fit_run_array_to_host``, which pools anchors from every raw phase of the run.

    :param ref_t: per-pulse reference-board time, (n_pulses,) s
    :type ref_t: ndarray
    :param first_pulse: first pulse index of each segment, (n_seg,)
    :type first_pulse: ndarray
    :param host_t_before: perf_counter before each executeCommand, (n_seg,) s
    :type host_t_before: ndarray
    :param host_t_after: perf_counter after it returned, (n_seg,) s
    :type host_t_after: ndarray
    :param start_latency_s: assumed executeCommand -> first fire, s
    :type start_latency_s: float
    :param marks: realtime-marker host arrival times, (k,) s, or None
    :type marks: ndarray or None
    :param mark_pulses: pulse index of each mark, (k,)
    :type mark_pulses: ndarray or None
    :returns: fit
    :rtype: LinearFit
    """
    if marks is not None and mark_pulses is not None and len(marks) >= 2:
        return lower_envelope(ref_t[np.asarray(mark_pulses, int)], np.asarray(marks, float), 1.0)
    x = np.asarray(ref_t)[np.asarray(first_pulse, int)]
    y = 0.5 * (np.asarray(host_t_before) + np.asarray(host_t_after)) + start_latency_s
    return _anchor_fit(x, y, float(np.ptp(ref_t)) if len(ref_t) else 0.0, start_latency_s)


def _anchor_fit(x: np.ndarray, y: np.ndarray, span_s: float, latency: float) -> LinearFit:
    label = f"segment anchors, start latency {latency * 1e3:.2f} ms assumed"
    if len(x) >= 2 and np.ptp(x) >= MIN_ANCHOR_SPAN_S:
        return least_squares(x, y, label + f", skew fitted over {np.ptp(x):.0f} s")
    f = LinearFit(float(y[0]), 1.0, float(x[0]), np.zeros(1), label + ", slope 1 (skew bounded)")
    f.bound_s = SKEW_BOUND_PPM * 1e-6 * span_s
    return f


def file_timing(run) -> dict:
    """Latencies a run assumed (root attr ``timing``); legacy files fall back to the config
    value matching their array (synthetic -> SYN_*).

    :param run: open run file
    :type run: runfile.RunFile
    :returns: {"start_latency_s", "result_latency_s"}
    :rtype: dict
    """
    t = dict(getattr(run, "timing", {}) or {})
    syn = run.devices.get("array") == "synthetic"
    t.setdefault("start_latency_s", C.SYN_START_LATENCY_S if syn else C.START_LATENCY_S)
    t.setdefault("result_latency_s", C.SYN_RESULT_LATENCY_S if syn else C.RESULT_LATENCY_S)
    return t


def run_anchors(run) -> dict:
    """Segment anchors of every raw-record phase of a run on one reference-board clock.

    :param run: open run file
    :type run: runfile.RunFile
    :returns: phase -> {"ref_t", "fits", "spread_s"}, plus "x" (ref-board time of each
        segment's first pulse) and "y" (midpoint of the executeCommand stamps), and "span_s"
    :rtype: dict
    """
    out, xs, ys = {}, [], []
    for name in run.phase_names:
        ph = run.phase(name)
        bt = ph.board_t
        if bt.size == 0:
            continue
        bc = fit_board_clocks(bt, run.channels.board)
        seg = ph.table("segments")
        out[name] = bc
        xs.append(bc["ref_t"][np.asarray(seg["first_pulse"], int) - 0])
        ys.append(0.5 * (seg["host_t_before"] + seg["host_t_after"]))
    x = np.concatenate(xs) if xs else np.zeros(0)
    y = np.concatenate(ys) if ys else np.zeros(0)
    allt = np.concatenate([v["ref_t"] for v in out.values()]) if out else np.zeros(0)
    return {"phases": out, "x": x, "y": y, "span_s": float(np.ptp(allt)) if len(allt) else 0.0}


def fit_run_array_to_host(run, start_latency_s: float | None = None) -> LinearFit:
    """Reference-board clock -> host perf_counter from the anchors of ALL raw phases of the run
    (the boards' CLOCK_MONOTONIC runs on across phases), so the skew is fitted whenever the
    anchors span MIN_ANCHOR_SPAN_S; otherwise slope 1 with ``bound_s``.

    :param run: open run file
    :type run: runfile.RunFile
    :param start_latency_s: None = the run's own (file_timing)
    :type start_latency_s: float or None
    :returns: fit
    :rtype: LinearFit
    """
    lat = file_timing(run)["start_latency_s"] if start_latency_s is None else start_latency_s
    a = run_anchors(run)
    if len(a["x"]) == 0:
        raise ValueError("no board-stamped phase in this run")
    return _anchor_fit(a["x"], a["y"] + lat, a["span_s"], lat)


def fit_controller_to_host(ctrl_t: np.ndarray, host_t: np.ndarray, window: float = C.CTRL_FIT_WINDOW_S) -> LinearFit:
    """Controller timestamp -> host perf_counter (lower envelope of receipt times).

    :param ctrl_t: controller timestamps, (n,) s
    :type ctrl_t: ndarray
    :param host_t: host receipt times, (n,) s
    :type host_t: ndarray
    :param window: envelope window, s
    :type window: float
    :returns: fit; residual = receipt latency above the minimum
    :rtype: LinearFit
    """
    return lower_envelope(ctrl_t, host_t, window)


def interp_pose(t_query: np.ndarray, t: np.ndarray, p: np.ndarray, rotvec: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """Phantom state at arbitrary times: linear in p, slerp in rotation; NaN outside the log.

    :param t_query: query times, (m,) s
    :type t_query: ndarray
    :param t: sample times, increasing, (n,) s
    :type t: ndarray
    :param p: positions, (n, 3) m
    :type p: ndarray
    :param rotvec: rotations, (n, 3) rad
    :type rotvec: ndarray
    :returns: (p (m, 3), R (m, 3, 3))
    :rtype: tuple of ndarray
    """
    tq = np.asarray(t_query, float)
    inside = (tq >= t[0]) & (tq <= t[-1])
    pq = np.full((len(tq), 3), np.nan)
    Rq = np.full((len(tq), 3, 3), np.nan)
    if inside.any():
        for k in range(3):
            pq[inside, k] = np.interp(tq[inside], t, p[:, k])
        keep = np.r_[True, np.diff(t) > 0]
        Rq[inside] = Slerp(t[keep], Rotation.from_rotvec(rotvec[keep]))(tq[inside]).as_matrix()
    return pq, Rq


@dataclass
class Aligned:
    """One phase on the host time base.

    :ivar pulse_host_t: estimated fire time of every pulse, (n_pulses,) s perf_counter
    :ivar event_index: (n_pulses,)
    :ivar p_m: logged phantom-point position at each pulse, (n_pulses, 3) m (NaN outside the log)
    :ivar R: logged phantom rotation at each pulse, (n_pulses, 3, 3)
    :ivar arm_host_t: controller-fitted host time of every arm packet, (n_log,) s
    :ivar report: fit summaries and residuals
    """
    pulse_host_t: np.ndarray
    event_index: np.ndarray
    p_m: np.ndarray
    R: np.ndarray
    arm_host_t: np.ndarray
    report: dict

    def for_event(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:param k: event index
        :type k: int
        :returns: (host_t, p, R) of that event's pulses in iteration order
        :rtype: tuple
        """
        m = self.event_index == k
        return self.pulse_host_t[m], self.p_m[m], self.R[m]


def align_phase(run, phase: str, start_latency_s: float | None = None, result_latency_s: float | None = None) -> Aligned:
    """Pulse times and logged poses of one phase on host perf_counter.

    Raw-record phases: board stamps -> reference board (fit_board_clocks) -> host via the
    run-wide anchors (fit_run_array_to_host). Live test phases: each result's host arrival
    minus ``result_latency_s`` (a real per-pulse host time). Latencies default to the values
    stored in the run file (``timing``), see file_timing.

    :param run: open run file
    :type run: runfile.RunFile
    :param phase: phase name
    :type phase: str
    :param start_latency_s: override, s (None = from the file)
    :type start_latency_s: float or None
    :param result_latency_s: override for live phases, s (None = from the file)
    :type result_latency_s: float or None
    :returns: aligned data
    :rtype: Aligned
    """
    ph = run.phase(phase)
    tim = file_timing(run)
    live = ph.live
    if live and len(live.get("host_t", [])):
        lat = tim["result_latency_s"] if result_latency_s is None else result_latency_s
        pulse_host = np.asarray(live["host_t"], float) - lat
        jit = least_squares(np.arange(len(pulse_host)), pulse_host, "live arrivals vs pulse index") \
            if len(pulse_host) > 1 else None
        rep = {"array_to_host": {"method": f"live result arrivals, result latency {lat * 1e3:.2f} ms assumed",
                                 "arrival_jitter_ms_p99": float(np.percentile(np.abs(jit.residual), 99) * 1e3)
                                 if jit is not None else np.nan,
                                 "period_ms": float(jit.b * 1e3) if jit is not None else np.nan}}
        event_index = np.zeros(len(pulse_host), np.uint8)
    else:
        bc = fit_board_clocks(ph.board_t, run.channels.board)
        fit = fit_run_array_to_host(run, start_latency_s)
        pulse_host = fit(bc["ref_t"])
        rep = {"board": {b: f.summary() for b, f in bc["fits"].items()},
               "board_spread_ms_max": float(bc["spread_s"].max() * 1e3), "array_to_host": fit.summary()}
        event_index = ph.event_index
    log = run.arm_log()
    if log and len(log.get("host_t", [])) > 1:
        cf = fit_controller_to_host(log["ctrl_t"], log["host_t"])
        arm_t = cf(log["ctrl_t"])
        p, R = interp_pose(pulse_host, arm_t, log["p_m"], log["rotvec"])
        rep["controller_to_host"] = cf.summary()
    else:
        arm_t = np.zeros(0)
        p = np.full((len(pulse_host), 3), np.nan)
        R = np.full((len(pulse_host), 3, 3), np.nan)
    return Aligned(pulse_host, event_index, p, R, arm_t, rep)


# ---- time offset from the data itself -----------------------------------------------
def motion_magnitude(p_m: np.ndarray, R: np.ndarray, lever_m: float = 0.03,
                     p_ref: np.ndarray | None = None, R_ref: np.ndarray | None = None) -> np.ndarray:
    """|p - p_ref| + lever x rotation angle from R_ref: one number for "how far from the reference".

    :param p_m: positions, (n, 3) m
    :type p_m: ndarray
    :param R: rotations, (n, 3, 3)
    :type R: ndarray
    :param lever_m: rotation-to-distance factor, m/rad
    :type lever_m: float
    :returns: (n,) m
    :rtype: ndarray
    """
    from .geometry import rot_angle
    p_ref = np.zeros(3) if p_ref is None else np.asarray(p_ref)
    R_ref = np.eye(3) if R_ref is None else np.asarray(R_ref)
    return np.linalg.norm(np.asarray(p_m) - p_ref, axis=1) + lever_m * rot_angle(np.swapaxes(R_ref, -1, -2) @ np.asarray(R))


def _rank(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


MODEL_M0_M = np.geomspace(20e-6, 3e-3, 14)   # m, saturation scales tried by the "model" measure


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else np.nan


def _corr_curve(t: np.ndarray, x: np.ndarray, arm_t: np.ndarray, m: np.ndarray, taus: np.ndarray,
                measure: str) -> np.ndarray:
    out = np.full(len(taus), np.nan)
    for i, tau in enumerate(taus):
        mi = np.interp(t + tau, arm_t, m)
        if measure == "model":
            out[i] = np.nanmax([_pearson(x, 1.0 - np.exp(-(mi / m0) ** 2)) for m0 in MODEL_M0_M])
            continue
        if measure == "change":
            a, b = np.abs(np.diff(x)), np.abs(np.diff(mi))
        else:
            a, b = x, mi
        ra, rb = _rank(a), _rank(b)
        ra -= ra.mean()
        rb -= rb.mean()
        den = np.sqrt((ra @ ra) * (rb @ rb))
        out[i] = (ra @ rb) / den if den > 0 else np.nan
    return out


def _peak(taus: np.ndarray, c: np.ndarray) -> float:
    i = int(np.nanargmax(c))
    if 0 < i < len(c) - 1 and np.all(np.isfinite(c[i - 1:i + 2])):
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        if den < 0:
            return float(taus[i] + 0.5 * (c[i - 1] - c[i + 1]) / den * (taus[1] - taus[0]))
    return float(taus[i])


def estimate_time_offset(pulse_t: np.ndarray, score: np.ndarray, arm_t: np.ndarray, p_m: np.ndarray,
                         R: np.ndarray, max_offset_s: float = 0.2, step_s: float = 1e-3, measure: str = "model",
                         lever_m: float = 0.03, n_boot: int = 0, n_blocks: int = 20,
                         seed: int = 0) -> dict:
    """Offset between the pulse time base and the pose log, from the data alone.

    Finds tau maximising the agreement between the per-pulse score and the logged motion at
    pulse_t + tau. "model" (default): Pearson correlation of the score with the saturating
    model 1 - exp(-(m / m0)^2) of the motion magnitude m (best m0 of MODEL_M0_M): the VPETS
    distance grows with displacement from the reference and saturates once the echoes have
    decorrelated, so the information is in the departures and returns. "score": rank
    correlation of score and m. "change": rank correlation of |score| and |m| increments. The true fire time is ``pulse_t + offset``; for raw
    runs the implied start latency is the assumed one + offset, for live runs the implied
    result latency is the assumed one - offset. Uncertainty: delete-one-block jackknife over
    ``n_blocks`` contiguous blocks (``std_s``); ``n_boot`` > 0 adds a block bootstrap std
    (``boot_std_s``), which overstates it when few blocks hold a departure or return. Needs motion with clear
    onsets (an excursion), not a hold.

    :param pulse_t: pulse times on the host clock (sync.align_phase), (n,) s
    :type pulse_t: ndarray
    :param score: per-pulse distance score, (n,)
    :type score: ndarray
    :param arm_t: pose-log times on the host clock (Aligned.arm_host_t), (m,) s
    :type arm_t: ndarray
    :param p_m: logged positions, (m, 3) m
    :type p_m: ndarray
    :param R: logged rotations, (m, 3, 3)
    :type R: ndarray
    :param max_offset_s: search +/- this, s
    :type max_offset_s: float
    :param step_s: grid step, s (peak refined by a parabola)
    :type step_s: float
    :param measure: "score" or "change"
    :type measure: str
    :param lever_m: rotation weight in motion_magnitude, m/rad
    :type lever_m: float
    :param n_boot: bootstrap repeats (0 = none)
    :type n_boot: int
    :param n_blocks: jackknife / bootstrap blocks
    :type n_blocks: int
    :returns: offset_s, std_s (jackknife), boot_std_s, peak_corr, taus, corr (curve), measure
    :rtype: dict
    """
    t = np.asarray(pulse_t, float)
    x = np.asarray(score, float)
    m = motion_magnitude(p_m, R, lever_m)
    ok = (t - max_offset_s >= arm_t[0]) & (t + max_offset_s <= arm_t[-1]) & np.isfinite(x)
    t, x = t[ok], x[ok]
    if len(t) < 20:
        raise ValueError("too few pulses inside the pose log")
    taus = np.arange(-max_offset_s, max_offset_s + step_s / 2, step_s)
    c = _corr_curve(t, x, arm_t, m, taus, measure)
    off = _peak(taus, c)
    blocks = np.array_split(np.arange(len(t)), n_blocks)
    fine = np.arange(off - 0.05, off + 0.05 + step_s / 2, step_s)
    jack = []
    for j in range(len(blocks)):
        pick = np.concatenate([b for i, b in enumerate(blocks) if i != j])
        jack.append(_peak(fine, _corr_curve(t[pick], x[pick], arm_t, m, fine, measure)))
    jack = np.asarray(jack)
    nj = len(jack)
    boots = []
    if n_boot:
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            pick = np.sort(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]))
            boots.append(_peak(fine, _corr_curve(t[pick], x[pick], arm_t, m, fine, measure)))
    return {"offset_s": off, "std_s": float(np.sqrt((nj - 1) / nj * np.sum((jack - jack.mean()) ** 2))),
            "boot_std_s": float(np.std(boots)) if boots else np.nan,
            "peak_corr": float(np.nanmax(c)), "taus": taus, "corr": c, "measure": measure}
