"""Legacy closed-loop analysis (formerly the experiment 2 analysis; reads legacy_closed_loop.py files only): configuration classification on a respiration-like loop, scored against the
LOGGED phantom-point position. Reads run files only; handles both acquisition modes.

- RAW runs (every waveform): multi-configuration classification, references chosen here.
- LIVE runs (board norms against the one reference chosen at acquisition): dwell-only
  classification (in reference versus not) at the operating rate.
- A live and a raw run of the same motion (runfile.parse_paired_name) are compared: dwell
  result side by side and agreement of the two LOGGED paths (pulses are not simultaneous).

Definitions (constants below):

- Loop coordinates. Logged position p (A frame) is projected on the loop's major axis u1
  (run params ``legacy_loop``): phi0 = arccos(1 - p.u1 / a) in [0, pi]. Branch: dwell when
  |p| < MOVE_RADIUS_M, else inhale (outbound) when the logged velocity along u1 is >= 0, exhale
  otherwise; loop angle phi = phi0 (inhale) or 2 pi - phi0 (exhale), 0 in the dwell. Path
  coordinate s = arc length of the nominal ellipse at phi. Only this parametrisation uses
  the nominal a, b; positions are logged.
- Configurations (raw). C0 = medoid of the whole reference phase (the paper's single
  reference; it lands in the end-exhale dwell). C1..C(N-1) at s = kP/N (SELECT_BY "path") or
  phi = 2 pi k/N ("phase"): in each reference cycle the pulse closest to the target, then the
  medoid of those. Live: C0 only, the reference the boards held (its logged pose as recorded).
- Thresholds, two schemes, both reported; every number says which:
  "refcal" (headline): per configuration, the threshold leaving 1 - REF_SPEC of the
  reference-phase pulses that are NOT in that configuration (logged truth) below it.
  "upper": the paper's rule mean(U) - k std(U) on the distances of all reference-phase
  pulses to that reference (common/vpets.py), k = K_DEFAULT. For C1.. this lands inside the
  decorrelated band (most reference pulses are far from a mid-loop configuration).
- Classification. Pulse i matches Cj when d_ij < thr_j. Ties: "normalised" (default) takes the
  smallest d_ij / thr_j, "order" the lowest j; both reported. No match = untracked (U).
- Ground truth. argmin_j |p_i - p_j| if <= TOL_M, else U; the direction-aware variant also
  requires the pulse's branch to equal the configuration's (C0 accepts any). Rotation is not
  part of the truth (the loop has none; its logged maximum is reported).
- Passes: contiguous logged intervals (arm log) with |p - p_j| <= TOL_M; detections within
  PASS_WINDOW_S belong to the pass; onset = first detection - entry, offset = last - exit,
  centre = detection centre - closest approach (C0: dwell midpoint).
- Coverage = fraction of test pulses with predicted == true configuration (not U); for C0
  alone the predicted in-reference fraction is the gating duty cycle.
- Matched specificity ("oracle"): the same per-configuration rule but on the TEST truth; for
  comparison only.
- Time base: sync.align_phase with the latencies stored in the file; sync.estimate_time_offset
  (C0 score against the logged motion) is reported next to the assumed latency. Every timing
  error carries the ASSUMED start (raw) / result (live) latency as a separate systematic
  uncertainty, unmeasured until hw_checkout.py --steps latency has run (``timing_systematic``).
- Live pulses with a missing board value have a NaN score: they never match (not in
  reference) and are counted (``n_invalid``).
- Pairing: runs whose motion name (runfile.motion_id without its hash) agrees are compared; the
  comparison is labelled "same commanded path" only when runfile.check_pair finds identical
  phase lists and hashes, otherwise it is a logged-path comparison only.

Speckle events in raw files are ignored (exp4).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import config as C, figstyle, geometry as G, runfile, sync, vpets as V

EXPERIMENT       = "legacy_loop"
EVENT            = "interrogation"

N_TOTAL          = 4                                  # configurations incl. C0 (paper: 4)
N_TOTAL_SWEEP    = (1, 2, 4, 8)                       # configurations, coverage sweep (raw)
SELECT_BY        = "path"                             # "path": equal arc length; "phase": equal loop angle
SCHEMES          = ("refcal", "upper")                # threshold schemes; the first is the headline
SCHEME           = "refcal"
REF_SPEC         = 0.99                               # refcal: target per-configuration specificity on the reference phase
K_DEFAULT        = 1.0                                # upper: threshold multiplier (RGH used 1)
K_PER_CONFIG     = None                               # upper: tuple of N multipliers, or None -> K_DEFAULT for all
K_SWEEP          = np.round(np.linspace(-1.0, 3.0, 17), 3)
REF_SPEC_SWEEP   = (0.9, 0.95, 0.99, 0.995, 0.999)    # refcal: targets swept
TIE_RULES        = ("normalised", "order")
TIE_RULE         = "normalised"

TOL_M            = 1.0e-3                             # m, phantom-point distance to a configuration's pose
TOL_SWEEP_M      = np.array([0.25, 0.5, 1.0, 2.0, 3.0]) * 1e-3   # m
MOVE_RADIUS_M    = 0.5e-3                             # m, |p| above this = out of the end-exhale dwell
VEL_SMOOTH_S     = 0.04                               # s, moving average on the logged velocity
PASS_WINDOW_S    = 0.5                                # s, detections this close to a pass belong to it
PASS_MERGE_S     = 0.05                               # s, in-tolerance runs closer than this are one pass
MATCHED_SPEC     = (0.95, 0.99)
CHUNK_PULSES     = 256                                # pulses read per HDF5 block when scoring
OFFSET_SEARCH_S  = 0.2                                # s, sync.estimate_time_offset search half-width

FIG9_CYCLES      = 4                                  # cycles in the zoomed Fig. 9
COLOR_UNTRACKED  = "0.6"
BRANCH_NAMES     = ("dwell", "inhale", "exhale")
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "legacy_closed_loop_analysis")



# ---- loop geometry -----------------------------------------------------------------------
class Loop:
    """Nominal loop (u1, u2, a, b) used to parametrise logged positions.

    :param prm: run params["legacy_loop"] (u1, u2, a_m, b_m, period_s)
    :type prm: dict
    """

    def __init__(self, prm: dict) -> None:
        self.u1 = np.asarray(prm["u1"], float)
        self.u2 = np.asarray(prm["u2"], float)
        self.a, self.b = float(prm["a_m"]), float(prm["b_m"])
        self.period_s = float(prm["period_s"])
        self.phi_grid = np.linspace(0.0, 2 * np.pi, 4097)
        xy = self.nominal(self.phi_grid)
        self.s_grid = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        self.perimeter_m = float(self.s_grid[-1])

    def nominal(self, phi: np.ndarray) -> np.ndarray:
        """:param phi: loop angle, (n,) rad
        :type phi: ndarray
        :returns: nominal positions in A, (n, 3) m (geometry.py tilted_ellipse)
        :rtype: ndarray
        """
        phi = np.asarray(phi, float)[:, None]
        return self.a * (1 - np.cos(phi)) * self.u1 + self.b * np.sin(phi) * self.u2

    def s_of_phi(self, phi: np.ndarray) -> np.ndarray:
        return np.interp(phi, self.phi_grid, self.s_grid)

    def plane(self, p: np.ndarray) -> np.ndarray:
        """:param p: positions, (n, 3) m
        :type p: ndarray
        :returns: (p.u1, p.u2), (n, 2) m
        :rtype: ndarray
        """
        return np.stack([p @ self.u1, p @ self.u2], axis=1)

    def coords(self, p: np.ndarray, v1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Loop angle, path coordinate and branch of logged positions.

        :param p: positions, (n, 3) m
        :type p: ndarray
        :param v1: logged velocity along u1, (n,) m/s
        :type v1: ndarray
        :returns: phi (n,) rad, s (n,) m, branch (n,) 0 dwell / 1 inhale / 2 exhale
        :rtype: tuple of ndarray
        """
        phi0 = np.arccos(np.clip(1.0 - (p @ self.u1) / self.a, -1.0, 1.0))
        branch = np.where(np.linalg.norm(p, axis=1) < MOVE_RADIUS_M, 0, np.where(v1 >= 0, 1, 2))
        phi = np.where(branch == 2, 2 * np.pi - phi0, np.where(branch == 0, 0.0, phi0))
        return phi, self.s_of_phi(phi), branch

    def ds_wrap(self, s: np.ndarray, s0: float) -> np.ndarray:
        """Signed path offset s - s0 wrapped to (-P/2, P/2], m."""
        P = self.perimeter_m
        return (np.asarray(s) - s0 + P / 2) % P - P / 2


# ---- data -----------------------------------------------------------------------------------
@dataclass
class PhaseData:
    """One phase's interrogation pulses with logged states, plus its arm log.

    :ivar name: phase name
    :ivar mode: "raw" or "live"
    :ivar prf_hz: iteration rate
    :ivar ds: lazy waveform dataset (n_iter, n_ch, n_samples), None for a live test phase
    :ivar rows: pulse rows kept (logged state finite), (n,)
    :ivar t: pulse host times, (n,) s
    :ivar p: logged phantom-point positions, (n, 3) m
    :ivar rot_rad: logged rotation angles, (n,) rad
    :ivar v1: logged velocity along u1, (n,) m/s
    :ivar phi, s, branch: loop coordinates (Loop.coords)
    :ivar score: live test: board score of each kept pulse, (n,); else None
    :ivar log_t, log_p, log_R: arm log on the host clock around the phase, (m,), (m, 3), (m, 3, 3)
    :ivar cyc_start, cyc_end: motion intervals of the loop from the arm log, (n_cyc,) s
    :ivar cycle: cycle of each pulse (-1 before the first), (n,)
    :ivar sync_report: sync.align_phase report
    """
    name: str
    mode: str
    prf_hz: float
    ds: object
    rows: np.ndarray
    t: np.ndarray
    p: np.ndarray
    rot_rad: np.ndarray
    v1: np.ndarray
    phi: np.ndarray
    s: np.ndarray
    branch: np.ndarray
    score: np.ndarray | None
    log_t: np.ndarray
    log_p: np.ndarray
    log_R: np.ndarray
    cyc_start: np.ndarray
    cyc_end: np.ndarray
    cycle: np.ndarray
    sync_report: dict = field(default_factory=dict)

    def wfs(self, idx: np.ndarray | None = None) -> np.ndarray:
        """:param idx: pulse indices (into this object's arrays), default all
        :type idx: ndarray or None
        :returns: records, (k, n_ch, n_samples) int16
        :rtype: ndarray
        """
        r = self.rows if idx is None else self.rows[np.asarray(idx, int)]
        if len(r) and np.array_equal(r, np.arange(r[0], r[0] + len(r))):
            return self.ds[int(r[0]):int(r[0]) + len(r)]   # contiguous: one slice read
        order = np.argsort(r)
        out = np.empty((len(r),) + self.ds.shape[1:], self.ds.dtype)
        if len(r):
            out[order] = self.ds[np.sort(r)]               # h5py needs increasing indices
        return out


def runs_of(mask: np.ndarray) -> np.ndarray:
    """:param mask: (n,) bool
    :type mask: ndarray
    :returns: [start, stop) index pairs of True runs, (k, 2)
    :rtype: ndarray
    """
    m = np.r_[False, np.asarray(mask, bool), False].astype(np.int8)
    d = np.diff(m)
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], axis=1)


def time_runs(t: np.ndarray, mask: np.ndarray, max_gap_s: float) -> list[tuple[int, int]]:
    """True runs that also break where consecutive times are farther apart than ``max_gap_s``.

    :returns: [start, stop) index pairs
    :rtype: list of tuple
    """
    out = []
    for a, b in runs_of(mask):
        cut = a + 1 + np.flatnonzero(np.diff(t[a:b]) > max_gap_s)
        edges = np.r_[a, cut, b]
        out += [(int(edges[i]), int(edges[i + 1])) for i in range(len(edges) - 1)]
    return out


def motion_cycles(log_t: np.ndarray, log_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Loop cycles = logged excursions beyond MOVE_RADIUS_M (runs closer than 0.1 s merged).

    :returns: start and end host times, (n_cyc,) s each
    :rtype: tuple of ndarray
    """
    rr = runs_of(np.linalg.norm(log_p, axis=1) > MOVE_RADIUS_M)
    if len(rr) == 0:
        return np.zeros(0), np.zeros(0)
    st, en = [log_t[rr[0, 0]]], [log_t[rr[0, 1] - 1]]
    for a, b in rr[1:]:
        if log_t[a] - en[-1] < 0.1:
            en[-1] = log_t[b - 1]
        else:
            st.append(log_t[a])
            en.append(log_t[b - 1])
    return np.array(st), np.array(en)


def load_phase(rf: runfile.RunFile, name: str, loop: Loop) -> PhaseData:
    """Interrogation pulses of one phase with logged states (sync.align_phase, file latencies).

    :param rf: open run file
    :type rf: runfile.RunFile
    :param name: phase name
    :type name: str
    :param loop: loop geometry
    :type loop: Loop
    :returns: phase data
    :rtype: PhaseData
    """
    ph = rf.phase(name)
    al = sync.align_phase(rf, name)
    live = ph.live
    t, p, R = al.for_event(ph.event_names.index(EVENT))
    ok = np.isfinite(p).all(axis=1)
    log = rf.arm_log()
    lt, lp, lr = al.arm_host_t, log["p_m"], log["rotvec"]
    keep = (lt >= t[ok][0] - 1.0) & (lt <= t[ok][-1] + 1.0)
    lt, lp, lR = lt[keep], lp[keep], G.rotvec_to_R(lr[keep])
    v1 = np.gradient(lp @ loop.u1, lt)
    n_s = max(1, int(round(VEL_SMOOTH_S * C.RTDE_RATE_HZ)))
    v1 = np.convolve(v1, np.ones(n_s) / n_s, mode="same")
    rows = np.flatnonzero(ok)
    t, p, R = t[ok], p[ok], R[ok]
    v1p = np.interp(t, lt, v1)
    phi, s, br = loop.coords(p, v1p)
    cs, ce = motion_cycles(lt, lp)
    cyc = np.searchsorted(cs, t, side="right") - 1
    score = np.asarray(live["score"], float)[rows] if live else None
    ds = None if live else ph.wfs_dataset(EVENT)
    return PhaseData(name, ph.mode, ph.prf_hz, ds, rows, t, p, G.rot_angle(R), v1p, phi, s, br, score,
                     lt, lp, lR, cs, ce, cyc, al.report)


def chunked_scores(ph: PhaseData, ref_wfs: np.ndarray) -> np.ndarray:
    """Squared distance of every pulse to every reference, reading the file in blocks.

    :param ph: phase (with waveforms)
    :type ph: PhaseData
    :param ref_wfs: references, (J, n_ch, n_samples)
    :type ref_wfs: ndarray
    :returns: scores, (n, J) float64 (exact integers)
    :rtype: ndarray
    """
    out = np.empty((len(ph.rows), len(ref_wfs)))
    for a in range(0, len(ph.rows), CHUNK_PULSES):
        w = ph.wfs(np.arange(a, min(a + CHUNK_PULSES, len(ph.rows))))
        out[a:a + len(w)] = np.stack([V.sq_distance(w, r) for r in ref_wfs], axis=1)
    return out


# ---- configurations ----------------------------------------------------------------------
@dataclass
class Config:
    """One reference configuration.

    :ivar name: "C0", "C1", ...
    :ivar ref: vpets reference (index into the reference phase's stored pulses)
    :ivar p: logged pose of the reference pulse, (3,) m
    :ivar s: path coordinate, m
    :ivar phi: loop angle, rad
    :ivar branch: 0 dwell / 1 inhale / 2 exhale
    :ivar target_s: requested path coordinate, m (C0: 0)
    :ivar candidates: per-cycle candidate pulses, (n_cand,)
    :ivar cand_spread_m: max distance of the candidates' logged positions from p, m
    """
    name: str
    ref: V.Reference
    p: np.ndarray
    s: float
    phi: float
    branch: int
    target_s: float
    candidates: np.ndarray
    cand_spread_m: float


def target_coords(loop: Loop, n_total: int, select_by: str = SELECT_BY) -> np.ndarray:
    """:returns: path coordinates of C1..C(n-1), (n - 1,) m
    :rtype: ndarray
    """
    k = np.arange(1, n_total)
    if select_by == "path":
        return k * loop.perimeter_m / n_total
    if select_by == "phase":
        return loop.s_of_phi(2 * np.pi * k / n_total)
    raise ValueError(f"select_by {select_by!r}")


def _pulse_of_row(ph: PhaseData, row: int) -> int:
    i = int(np.searchsorted(ph.rows, row))
    if i >= len(ph.rows) or ph.rows[i] != row:
        raise ValueError(f"reference pulse {row} of {ph.name} has no logged pose")
    return i


def choose_configs(ref: PhaseData, W: np.ndarray, loop: Loop, n_total: int,
                   select_by: str = SELECT_BY) -> list[Config]:
    """C0 = medoid of the reference phase; C1.. at equally spaced logged loop positions.

    :param ref: reference phase (raw)
    :type ref: PhaseData
    :param W: its interrogation records of the kept pulses, (n, n_ch, n_samples)
    :type W: ndarray
    :param loop: loop geometry
    :type loop: Loop
    :param n_total: configurations incl. C0
    :type n_total: int
    :param select_by: "path" or "phase"
    :type select_by: str
    :returns: configurations
    :rtype: list of Config
    """
    r0 = V.make_reference(W)
    i0 = r0.index
    cfgs = [Config("C0", r0, ref.p[i0].copy(), float(ref.s[i0]), float(ref.phi[i0]), int(ref.branch[i0]), 0.0,
                   np.array([i0]), 0.0)]
    for j, s_t in enumerate(target_coords(loop, n_total, select_by), start=1):
        cand = []
        for c in range(len(ref.cyc_start)):
            m = np.flatnonzero((ref.cycle == c) & (ref.branch != 0) & (ref.t <= ref.cyc_end[c]))
            if len(m):
                cand.append(m[np.argmin(np.abs(loop.ds_wrap(ref.s[m], s_t)))])
        if not cand:
            raise ValueError(f"no reference pulse near s = {s_t * 1e3:.1f} mm")
        cand = np.array(cand)
        mi = cand[V.medoid(W[cand])] if len(cand) > 1 else cand[0]
        d = V.sq_distance(W, W[mi])
        rj = V.Reference(W[mi].copy(), int(mi), np.arange(len(W)), np.delete(d, mi))
        spread = float(np.max(np.linalg.norm(ref.p[cand] - ref.p[mi], axis=1)))
        cfgs.append(Config(f"C{j}", rj, ref.p[mi].copy(), float(ref.s[mi]), float(ref.phi[mi]),
                           int(ref.branch[mi]), float(s_t), cand, spread))
    return cfgs


def live_config(rf: runfile.RunFile, ref: PhaseData, loop: Loop) -> Config:
    """C0 of a live run: the reference the boards held (vpets.reference_from_live).

    :returns: configuration; pose = logged pose of the reference pulse (as aligned here)
    :rtype: Config
    """
    info = rf.phase(ref.name).live_reference
    r = V.reference_from_live(info)
    i = _pulse_of_row(ref, r.index)
    return Config("C0", r, ref.p[i].copy(), float(ref.s[i]), float(ref.phi[i]), int(ref.branch[i]), 0.0,
                  np.array([i]), 0.0)


def upper_thresholds(cfgs: list[Config], k: float | tuple | None) -> np.ndarray:
    """Paper's rule. :param k: one multiplier, one per configuration, or None (K_PER_CONFIG / K_DEFAULT)
    :returns: thresholds, (J,)
    :rtype: ndarray
    """
    if k is None:
        k = K_PER_CONFIG if K_PER_CONFIG is not None else K_DEFAULT
    ks = np.broadcast_to(np.asarray(k, float), (len(cfgs),))
    return np.array([float(c.ref.threshold(kj)) for c, kj in zip(cfgs, ks)])


def spec_thresholds(sc: np.ndarray, truth: np.ndarray, spec: float) -> np.ndarray:
    """Per configuration, the threshold leaving ``1 - spec`` of the not-Cj pulses below it.

    :param sc: scores, (n, J)
    :type sc: ndarray
    :param truth: labels, (n,)
    :type truth: ndarray
    :param spec: target specificity
    :type spec: float
    :returns: thresholds, (J,) (-inf when Cj has no negatives: never matches)
    :rtype: ndarray
    """
    thr = np.full(sc.shape[1], -np.inf)
    for j in range(sc.shape[1]):
        neg = sc[truth != j, j]
        neg = neg[np.isfinite(neg)]                    # invalid (NaN) pulses never match anyway
        if len(neg):
            thr[j] = float(np.quantile(neg, 1.0 - spec, method="lower"))
    return thr


def classify(sc: np.ndarray, thr: np.ndarray, rule: str = TIE_RULE) -> tuple[np.ndarray, np.ndarray]:
    """Per-pulse configuration label (-1 = untracked).

    :param sc: scores, (n, J)
    :type sc: ndarray
    :param thr: thresholds, (J,)
    :type thr: ndarray
    :param rule: "normalised" (smallest score / threshold) or "order" (lowest index)
    :type rule: str
    :returns: labels (n,) int, number of matched configurations (n,) int
    :rtype: tuple of ndarray
    """
    m = sc < thr[None, :]                              # NaN scores compare False: never in a configuration
    n_match = m.sum(axis=1)
    if rule == "order":
        lab = np.argmax(m, axis=1)
    elif rule == "normalised":
        lab = np.argmin(np.where(m, sc / np.where(thr > 0, thr, np.inf)[None, :], np.inf), axis=1)
    else:
        raise ValueError(f"tie rule {rule!r}")
    return np.where(n_match > 0, lab, -1), n_match


def truth_labels(ph: PhaseData, cfgs: list[Config], tol_m: float = TOL_M,
                 require_direction: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Nearest configuration within ``tol_m`` of the logged position, else -1.

    :returns: labels (n,), distance to the nearest configuration (n,) m
    :rtype: tuple of ndarray
    """
    P = np.stack([c.p for c in cfgs])
    d = np.linalg.norm(ph.p[:, None, :] - P[None], axis=2)
    if require_direction:
        br = np.array([c.branch for c in cfgs])
        bad = (br[None, :] != 0) & (ph.branch[:, None] != br[None, :])
        d = np.where(bad, np.inf, d)
    j = np.argmin(d, axis=1)
    dmin = d[np.arange(len(j)), j]
    return np.where(dmin <= tol_m, j, -1), dmin


# ---- metrics -------------------------------------------------------------------------------
def confusion_matrix(truth: np.ndarray, pred: np.ndarray, J: int) -> np.ndarray:
    """:returns: counts [truth + 1, pred + 1], (J + 1, J + 1); index 0 = untracked
    :rtype: ndarray
    """
    M = np.zeros((J + 1, J + 1), np.int64)
    np.add.at(M, (truth + 1, pred + 1), 1)
    return M


def per_config(truth: np.ndarray, pred: np.ndarray, J: int) -> list[dict]:
    """One-vs-rest metrics per configuration (positive = in Cj).

    :returns: per configuration: n_true, n_pred, tp, fp, sensitivity, specificity, fpr, precision
    :rtype: list of dict
    """
    nan = float("nan")
    out = []
    for j in range(J):
        t, p = truth == j, pred == j
        tp, fp = int(np.sum(t & p)), int(np.sum(~t & p))
        out.append({"n_true": int(t.sum()), "n_pred": int(p.sum()), "tp": tp, "fp": fp,
                    "sensitivity": tp / t.sum() if t.sum() else nan,
                    "fpr": fp / (~t).sum() if (~t).sum() else nan,
                    "specificity": 1 - fp / (~t).sum() if (~t).sum() else nan,
                    "precision": tp / p.sum() if p.sum() else nan})
    return out


def summary_metrics(truth: np.ndarray, pred: np.ndarray, J: int) -> dict:
    """Label accuracy, coverage, wrong-configuration and untracked fractions.

    :returns: dict of fractions of all pulses
    :rtype: dict
    """
    pc = per_config(truth, pred, J)
    return {"accuracy": float(np.mean(truth == pred)),
            "coverage": float(np.mean((pred == truth) & (truth >= 0))),
            "coverage_possible": float(np.mean(truth >= 0)),
            "wrong_config": float(np.mean((pred >= 0) & (truth >= 0) & (pred != truth))),
            "matched_between": float(np.mean((pred >= 0) & (truth < 0))),
            "untracked": float(np.mean(pred < 0)),
            "macro_sensitivity": float(np.nanmean([d["sensitivity"] for d in pc])),
            "macro_specificity": float(np.nanmean([d["specificity"] for d in pc]))}


def fractions(lab: np.ndarray, J: int) -> dict:
    """:returns: fraction of pulses per label ("U", "C0", ...)
    :rtype: dict
    """
    return {("U" if j < 0 else f"C{j}"): float(np.mean(lab == j)) for j in range(-1, J)}


def interval_durations(t: np.ndarray, mask: np.ndarray, prf_hz: float) -> np.ndarray:
    """Durations of runs of ``mask`` (one pulse = 1 / prf), broken at acquisition gaps.

    :returns: durations, (k,) s
    :rtype: ndarray
    """
    rr = time_runs(t, mask, 1.5 / prf_hz)
    return np.array([t[b - 1] - t[a] + 1.0 / prf_hz for a, b in rr])


def dist_stats(x: np.ndarray, scale: float = 1.0) -> dict:
    """n, mean, std, median, p5, p25, p75, p95, min, max of finite values times ``scale``."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)] * scale
    if not len(x):
        return {"n": 0}
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()), "median": float(q[2]),
            "p5": float(q[0]), "p25": float(q[1]), "p75": float(q[3]), "p95": float(q[4]),
            "min": float(x.min()), "max": float(x.max())}


def capture_ranges(ph: PhaseData, pred: np.ndarray, cfgs: list[Config], loop: Loop) -> list[dict]:
    """Where along the path each configuration is reported, per branch of the pulse.

    :returns: per configuration: {branch: stats of the signed path offset (mm) and of the
        3-D distance (mm) of the pulses reported as that configuration}
    :rtype: list of dict
    """
    out = []
    for j, c in enumerate(cfgs):
        row = {}
        for b, bn in enumerate(BRANCH_NAMES):
            m = (pred == j) & (ph.branch == b)
            row[bn] = {"ds_mm": dist_stats(loop.ds_wrap(ph.s[m], c.s), 1e3),
                       "dist_mm": dist_stats(np.linalg.norm(ph.p[m] - c.p, axis=1), 1e3)}
        out.append(row)
    return out


def passes(ph: PhaseData, cfg: Config, tol_m: float = TOL_M) -> list[dict]:
    """Logged passes of a configuration (in-tolerance intervals of the arm log).

    :returns: per pass: t_in, t_out, t_pass, d_min_m, cycle
    :rtype: list of dict
    """
    d = np.linalg.norm(ph.log_p - cfg.p, axis=1)
    merged = []
    for a, b in runs_of(d <= tol_m):
        if merged and ph.log_t[a] - ph.log_t[merged[-1][1] - 1] < PASS_MERGE_S:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        t_in, t_out = ph.log_t[a], ph.log_t[b - 1]
        if t_in < ph.t[0] or t_out > ph.t[-1]:
            continue  # pass not fully inside the recorded pulses
        k = a + int(np.argmin(d[a:b]))
        if cfg.branch == 0:
            t_pass = 0.5 * (t_in + t_out)
        elif 0 < k < len(d) - 1:
            # parabolic refinement of the closest approach on d^2
            y0, y1, y2 = d[k - 1] ** 2, d[k] ** 2, d[k + 1] ** 2
            den = y0 - 2 * y1 + y2
            frac = 0.5 * (y0 - y2) / den if den > 0 else 0.0
            t_pass = ph.log_t[k] + float(np.clip(frac, -1, 1)) * (ph.log_t[k + 1] - ph.log_t[k - 1]) / 2
        else:
            t_pass = ph.log_t[k]
        out.append({"t_in": float(t_in), "t_out": float(t_out), "t_pass": float(t_pass),
                    "d_min_m": float(d[k]), "cycle": int(np.searchsorted(ph.cyc_start, t_pass, "right") - 1)})
    return out


def pass_timing(ph: PhaseData, pred: np.ndarray, cfgs: list[Config], loop: Loop,
                tol_m: float = TOL_M) -> list[dict]:
    """Detections of each configuration matched to its logged passes.

    :returns: one row per pass: config, cycle, logged times, pulses inside the pass, detected,
        onset/offset/centre errors (s), path offsets at first/last detection (m)
    :rtype: list of dict
    """
    rows = []
    for j, c in enumerate(cfgs):
        det = time_runs(ph.t, pred == j, 1.5 / ph.prf_hz)
        for ps in passes(ph, c, tol_m):
            lo, hi = ps["t_in"] - PASS_WINDOW_S, ps["t_out"] + PASS_WINDOW_S
            mine = [(a, b) for a, b in det if ph.t[b - 1] >= lo and ph.t[a] <= hi]
            pulses_in = int(np.sum((ph.t >= ps["t_in"]) & (ph.t <= ps["t_out"])))
            r = {"config": c.name, **ps, "pulses_in_pass": pulses_in, "detected": bool(mine)}
            if mine:
                a, b = mine[0][0], mine[-1][1]
                tf, tl = ph.t[a], ph.t[b - 1]
                r.update(onset_s=tf - ps["t_in"], offset_s=tl - ps["t_out"], centre_s=0.5 * (tf + tl) - ps["t_pass"],
                         ds_first_m=float(loop.ds_wrap(ph.s[a], c.s)), ds_last_m=float(loop.ds_wrap(ph.s[b - 1], c.s)))
            rows.append(r)
    return rows


def timing_summary(rows: list[dict], cfgs: list[Config]) -> list[dict]:
    """Per configuration: passes, passes sampled, detection rate, error statistics (ms) and the
    cycle-to-cycle spread of the detection window along the path (mm)."""
    out = []
    for c in cfgs:
        r = [x for x in rows if x["config"] == c.name]
        sampled = [x for x in r if x["pulses_in_pass"] > 0]
        det = [x for x in r if x["detected"]]
        g = lambda k: np.array([x[k] for x in det], float)
        out.append({"config": c.name, "n_passes": len(r), "n_sampled": len(sampled),
                    "detect_rate": len(det) / len(r) if r else float("nan"),
                    "detect_rate_sampled": (sum(x["detected"] for x in sampled) / len(sampled)
                                            if sampled else float("nan")),
                    "onset_ms": dist_stats(g("onset_s"), 1e3), "offset_ms": dist_stats(g("offset_s"), 1e3),
                    "centre_ms": dist_stats(g("centre_s"), 1e3),
                    "ds_first_mm": dist_stats(g("ds_first_m"), 1e3), "ds_last_mm": dist_stats(g("ds_last_m"), 1e3),
                    "path_d_min_mm": dist_stats([x["d_min_m"] for x in r], 1e3)})
    return out


def cycle_paths(ph: PhaseData, dt_s: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Logged path of every complete cycle on a common grid from its start.

    :returns: tau (n_tau,) s, paths (n_cyc, n_tau, 3) m
    :rtype: tuple of ndarray
    """
    full = [(a, b) for a, b in zip(ph.cyc_start, ph.cyc_end) if a > ph.log_t[0] and b < ph.log_t[-1]]
    if not full:
        return np.zeros(0), np.zeros((0, 0, 3))
    tau = np.arange(0.0, min(b - a for a, b in full), dt_s)
    return tau, np.stack([np.stack([np.interp(a + tau, ph.log_t, ph.log_p[:, k]) for k in range(3)], 1)
                          for a, _ in full])


def path_repeatability(ph: PhaseData) -> dict:
    """Cycle-to-cycle repeatability of the logged robot path, aligned at each cycle start.

    :returns: period statistics (s), per-cycle RMS / max 3-D deviation from the mean path (mm)
    :rtype: dict
    """
    tau, paths = cycle_paths(ph)
    if len(paths) < 2:
        return {"n_cycles": len(paths)}
    dev = np.linalg.norm(paths - paths.mean(axis=0), axis=2)
    st = ph.cyc_start[(ph.cyc_start > ph.log_t[0])]
    return {"n_cycles": len(paths), "period_s": dist_stats(np.diff(st)),
            "motion_duration_s": dist_stats(ph.cyc_end - ph.cyc_start),
            "rms_dev_mm": dist_stats(np.sqrt((dev ** 2).mean(axis=1)), 1e3),
            "max_dev_mm": dist_stats(dev.max(axis=1), 1e3)}


def time_offset(rf: runfile.RunFile, ph: PhaseData, score: np.ndarray) -> dict:
    """sync.estimate_time_offset of the C0 score against the logged motion, next to the
    latency the alignment assumed.

    :returns: offset_ms, std_ms, peak_corr, assumed latencies (ms), implied latency (ms)
    :rtype: dict
    """
    tim = sync.file_timing(rf)
    try:
        e = sync.estimate_time_offset(ph.t, score, ph.log_t, ph.log_p, ph.log_R, max_offset_s=OFFSET_SEARCH_S)
    except ValueError as exc:
        return {"error": str(exc)}
    out = {"offset_ms": e["offset_s"] * 1e3, "std_ms": e["std_s"] * 1e3, "peak_corr": e["peak_corr"],
           "assumed_start_latency_ms": tim["start_latency_s"] * 1e3,
           "assumed_result_latency_ms": tim["result_latency_s"] * 1e3}
    if ph.mode == C.MODE_LIVE:
        out["implied_result_latency_ms"] = (tim["result_latency_s"] - e["offset_s"]) * 1e3
    else:
        out["implied_start_latency_ms"] = (tim["start_latency_s"] + e["offset_s"]) * 1e3
    for k in ("true_start_latency_s", "true_result_latency_s"):
        if k in tim:
            out[k.replace("_s", "_ms")] = tim[k] * 1e3
    return out


# ---- evaluation ----------------------------------------------------------------------------
def evaluate(ph: PhaseData, cfgs: list[Config], sc: np.ndarray, thr: np.ndarray, rule: str, loop: Loop,
             truth: np.ndarray, truth_dir: np.ndarray, tol_m: float) -> tuple[dict, dict]:
    """All per-classification numbers for one threshold set and tie rule.

    :returns: (JSON-able numbers, arrays for figures: pred, timing rows, untracked durations)
    :rtype: tuple of dict
    """
    J = len(cfgs)
    pred, nm = classify(sc, thr, rule)
    rows = pass_timing(ph, pred, cfgs, loop, tol_m)
    un = interval_durations(ph.t, pred < 0, ph.prf_hz)
    num = {"thresholds": thr.tolist(), "summary": summary_metrics(truth, pred, J),
           "per_config": per_config(truth, pred, J), "confusion": confusion_matrix(truth, pred, J).tolist(),
           "summary_direction_truth": summary_metrics(truth_dir, pred, J),
           "per_config_direction_truth": per_config(truth_dir, pred, J),
           "fractions_pred": fractions(pred, J), "n_multi": int(np.sum(nm > 1)), "frac_multi": float(np.mean(nm > 1)),
           "untracked_s": dist_stats(un), "capture": capture_ranges(ph, pred, cfgs, loop),
           "timing": timing_summary(rows, cfgs)}
    return num, {"pred": pred, "timing_rows": rows, "un_pred": un}


def scheme_thresholds(scheme: str, cfgs: list[Config], ref_sc: np.ndarray, ref_truth: np.ndarray,
                      spec: float = REF_SPEC, k=None) -> np.ndarray:
    """:param scheme: "refcal" or "upper"
    :returns: thresholds, (J,)
    :rtype: ndarray
    """
    if scheme == "refcal":
        return spec_thresholds(ref_sc, ref_truth, spec)
    if scheme == "upper":
        return upper_thresholds(cfgs, k)
    raise ValueError(f"scheme {scheme!r}")


def analyse(rf: runfile.RunFile, test_name: str, n_total: int = N_TOTAL, tol_m: float = TOL_M,
            select_by: str = SELECT_BY) -> dict:
    """All numbers for one test phase against its reference phase (raw or live).

    :returns: results (JSON-able under "numbers") plus arrays for the figures under "_arrays"
    :rtype: dict
    """
    prm = rf.params[EXPERIMENT]
    loop = Loop(prm)
    test = load_phase(rf, test_name, loop)
    ref = load_phase(rf, rf.phase(test_name).reference_phase, loop)
    live = test.mode == C.MODE_LIVE
    W = ref.wfs()                                                               # (n_ref, n_ch, n_s)

    if live:
        sets = {1: [live_config(rf, ref, loop)]}
        n_total = 1
        sc_of = lambda cs: test.score[:, None]
    else:
        sets = {n: choose_configs(ref, W, loop, n, select_by) for n in sorted(set(N_TOTAL_SWEEP) | {n_total})}
        uniq = sorted({c.ref.index for cs in sets.values() for c in cs})
        sc_all = chunked_scores(test, W[uniq])
        col = {i: k for k, i in enumerate(uniq)}
        sc_of = lambda cs: sc_all[:, [col[c.ref.index] for c in cs]]
    ref_sc_of = lambda cs: np.stack([V.sq_distance(W, c.ref.wf) for c in cs], axis=1)

    cfgs = sets[n_total]
    J = len(cfgs)
    sc, ref_sc = sc_of(cfgs), ref_sc_of(cfgs)
    truth, _ = truth_labels(test, cfgs, tol_m)
    truth_dir, _ = truth_labels(test, cfgs, tol_m, require_direction=True)
    ref_truth, _ = truth_labels(ref, cfgs, tol_m)

    results, arrays_by = {}, {}
    for sch in SCHEMES:
        thr = scheme_thresholds(sch, cfgs, ref_sc, ref_truth)
        results[sch], arrays_by[sch] = {}, {}
        for rule in TIE_RULES:
            results[sch][rule], arrays_by[sch][rule] = evaluate(test, cfgs, sc, thr, rule, loop, truth, truth_dir, tol_m)
        po, pn = arrays_by[sch]["order"]["pred"], arrays_by[sch]["normalised"]["pred"]
        multi = classify(sc, thr)[1] > 1
        results[sch]["tie_agree_on_multi"] = float(np.mean(po[multi] == pn[multi])) if multi.any() else None

    # dwell only (C0 alone): the single-reference result, comparable between modes
    dwell = {}
    t0, _ = truth_labels(test, cfgs[:1], tol_m)
    rt0, _ = truth_labels(ref, cfgs[:1], tol_m)
    for sch in SCHEMES:
        th0 = scheme_thresholds(sch, cfgs[:1], ref_sc[:, :1], rt0)
        d_num, d_arr = evaluate(test, cfgs[:1], sc[:, :1], th0, TIE_RULE, loop, t0, t0, tol_m)
        dwell[sch] = {"threshold": float(th0[0]), "sensitivity": d_num["per_config"][0]["sensitivity"],
                      "specificity": d_num["per_config"][0]["specificity"],
                      "duty_pred": d_num["fractions_pred"]["C0"], "duty_true": float(np.mean(t0 == 0)),
                      "timing": d_num["timing"][0], "capture": d_num["capture"][0],
                      "untracked_s": d_num["untracked_s"]}

    k_rows = []
    for k in K_SWEEP:
        lk, nm = classify(sc, upper_thresholds(cfgs, k), TIE_RULE)
        k_rows.append({"scheme": "upper", "k": float(k), **summary_metrics(truth, lk, J),
                       "frac_multi": float(np.mean(nm > 1)),
                       "sens": [d["sensitivity"] for d in per_config(truth, lk, J)],
                       "spec": [d["specificity"] for d in per_config(truth, lk, J)]})
    spec_rows = []
    for s in REF_SPEC_SWEEP:
        ls, nm = classify(sc, spec_thresholds(ref_sc, ref_truth, s), TIE_RULE)
        spec_rows.append({"scheme": "refcal", "ref_spec": s, **summary_metrics(truth, ls, J),
                          "frac_multi": float(np.mean(nm > 1)),
                          "sens": [d["sensitivity"] for d in per_config(truth, ls, J)],
                          "spec": [d["specificity"] for d in per_config(truth, ls, J)]})
    n_rows = []
    for n, cs in (sets.items() if not live else []):
        tn, _ = truth_labels(test, cs, tol_m)
        rtn, _ = truth_labels(ref, cs, tol_m)
        scn, rscn = sc_of(cs), ref_sc_of(cs)
        for sch in SCHEMES:
            ln, nm = classify(scn, scheme_thresholds(sch, cs, rscn, rtn), TIE_RULE)
            n_rows.append({"scheme": sch, "n_total": n, **summary_metrics(tn, ln, len(cs)),
                           "frac_multi": float(np.mean(nm > 1)),
                           "coverage_per_config": [float(np.mean((ln == j) & (tn == j))) for j in range(len(cs))],
                           "true_frac_per_config": [float(np.mean(tn == j)) for j in range(len(cs))]})
    head_pred = arrays_by[SCHEME][TIE_RULE]["pred"]
    tol_rows = []
    for tl in TOL_SWEEP_M:
        tt, _ = truth_labels(test, cfgs, tl)
        tol_rows.append({"scheme": SCHEME, "tol_mm": float(tl * 1e3), **summary_metrics(tt, head_pred, J),
                         "sens": [d["sensitivity"] for d in per_config(tt, head_pred, J)],
                         "spec": [d["specificity"] for d in per_config(tt, head_pred, J)]})
    oracle_rows = []
    for s in MATCHED_SPEC:
        th = spec_thresholds(sc, truth, s)
        ls, _ = classify(sc, th, TIE_RULE)
        oracle_rows.append({"scheme": "oracle", "specificity": s, "thresholds": th.tolist(),
                            **summary_metrics(truth, ls, J), "per_config": per_config(truth, ls, J)})

    tim = sync.file_timing(rf)
    lat_key = "result_latency_s" if live else "start_latency_s"
    systematic = {"assumed_latency": lat_key.replace("_s", ""), "assumed_ms": tim[lat_key] * 1e3,
                  "status": "UNMEASURED until hw_checkout.py --steps latency; every onset/offset/centre error "
                            "carries an unknown offset of this order as a separate systematic uncertainty"}
    for sch in SCHEMES:
        for rule in TIE_RULES:
            for tm_ in results[sch][rule]["timing"]:
                tm_["latency_systematic_ms"] = systematic["assumed_ms"]
        dwell[sch]["timing"]["latency_systematic_ms"] = systematic["assumed_ms"]

    cfg_rows = [{"name": c.name, "p_mm": (c.p * 1e3).tolist(), "s_mm": c.s * 1e3, "target_s_mm": c.target_s * 1e3,
                 "phi_deg": float(np.rad2deg(c.phi)), "branch": BRANCH_NAMES[c.branch], "ref_pulse": c.ref.index,
                 "n_candidates": len(c.candidates), "cand_spread_mm": c.cand_spread_m * 1e3,
                 "threshold_refcal": results["refcal"][TIE_RULE]["thresholds"][j],
                 "threshold_upper": results["upper"][TIE_RULE]["thresholds"][j]}
                for j, c in enumerate(cfgs)]
    if live:
        cfg_rows[0]["live_reference"] = {k: v for k, v in rf.phase(ref.name).live_reference.items()
                                         if k not in ("wf", "set_idx", "d_set")}
    numbers = {
        "run": Path(rf.path).name, "mode": test.mode, "pair": runfile.parse_paired_name(rf.path, EXPERIMENT),
        "test_phase": test_name, "reference_phase": ref.name, "prf_hz": test.prf_hz,
        "trajectory_sha256": rf.phase(test_name).trajectory_hash,
        "settings": {"n_total": n_total, "select_by": select_by, "headline_scheme": SCHEME, "headline_tie_rule": TIE_RULE,
                     "ref_spec": REF_SPEC, "k_default": K_DEFAULT, "k_per_config": K_PER_CONFIG, "tol_mm": tol_m * 1e3,
                     "move_radius_mm": MOVE_RADIUS_M * 1e3, "pass_window_s": PASS_WINDOW_S},
        "loop": {**prm, "perimeter_mm": loop.perimeter_m * 1e3},
        "n_test_pulses": len(test.t), "n_ref_pulses": len(ref.t), "n_test_cycles": len(test.cyc_start),
        "max_logged_rotation_deg": float(np.rad2deg(np.nanmax(test.rot_rad))),
        "n_invalid": int(np.sum(~np.isfinite(sc[:, 0]))), "timing_systematic": systematic,
        "sync": test.sync_report, "time_offset": time_offset(rf, test, sc[:, 0]),
        "configs": cfg_rows, "fractions_true": fractions(truth, J),
        "untracked_s_true": dist_stats(interval_durations(test.t, truth < 0, test.prf_hz)),
        "results": results, "dwell_only": dwell, "robot_path": path_repeatability(test),
        "sweep_k_upper": k_rows, "sweep_refspec": spec_rows, "sweep_n": n_rows, "sweep_tol": tol_rows,
        "oracle_matched_spec": oracle_rows,
    }
    arrays = {"test": test, "ref": ref, "loop": loop, "cfgs": cfgs, "sc": sc, "truth": truth,
              "by": arrays_by, "un_true": interval_durations(test.t, truth < 0, test.prf_hz)}
    return {"numbers": numbers, "_arrays": arrays}


def compare_pair(live: dict, raw: dict) -> dict:
    """Dwell result of a live and a raw run of the same motion, and agreement of their logged paths.

    :param live: analyse() result of the live run
    :type live: dict
    :param raw: analyse() result of the raw run
    :type raw: dict
    :returns: hashes, mean-path difference (mm), each run's own repeatability, dwell metrics side by side
    :rtype: dict
    """
    (ta, pa), (tb, pb) = cycle_paths(live["_arrays"]["test"]), cycle_paths(raw["_arrays"]["test"])
    n = min(len(ta), len(tb))
    chk = runfile.check_pair(live["path"], raw["path"])
    same = bool(chk["same_paths"])
    out = {"live": live["numbers"]["run"], "raw": raw["numbers"]["run"], "same_commanded_path": same,
           "label": "same commanded path" if same else
                    "NOT the same commanded path: logged-path comparison only, dwell numbers not paired",
           "phase_hashes": chk["phases"],
           "latency_systematic_ms": {"live_result": live["numbers"]["timing_systematic"]["assumed_ms"],
                                     "raw_start": raw["numbers"]["timing_systematic"]["assumed_ms"]}}
    if n and len(pa) and len(pb):
        diff = np.linalg.norm(pa.mean(axis=0)[:n] - pb.mean(axis=0)[:n], axis=1)
        out.update(mean_path_rms_diff_mm=float(np.sqrt((diff ** 2).mean()) * 1e3),
                   mean_path_max_diff_mm=float(diff.max() * 1e3),
                   live_rms_dev_mm=live["numbers"]["robot_path"].get("rms_dev_mm", {}).get("median"),
                   raw_rms_dev_mm=raw["numbers"]["robot_path"].get("rms_dev_mm", {}).get("median"))
    out["c0_pose_diff_mm"] = float(np.linalg.norm(live["_arrays"]["cfgs"][0].p - raw["_arrays"]["cfgs"][0].p) * 1e3)
    if not same:
        return out
    keys = ("sensitivity", "specificity", "duty_pred", "duty_true")
    out["dwell"] = {sch: {"live": {k: live["numbers"]["dwell_only"][sch][k] for k in keys},
                          "raw": {k: raw["numbers"]["dwell_only"][sch][k] for k in keys},
                          "onset_ms_median": (live["numbers"]["dwell_only"][sch]["timing"]["onset_ms"].get("median"),
                                              raw["numbers"]["dwell_only"][sch]["timing"]["onset_ms"].get("median")),
                          "offset_ms_median": (live["numbers"]["dwell_only"][sch]["timing"]["offset_ms"].get("median"),
                                               raw["numbers"]["dwell_only"][sch]["timing"]["offset_ms"].get("median"))}
                    for sch in SCHEMES}
    out["prf_hz"] = (live["numbers"]["prf_hz"], raw["numbers"]["prf_hz"])
    return out


# ---- figures ----------------------------------------------------------------------------
def cfg_colors(J: int) -> list:
    cmap = plt.get_cmap("tab10")
    return [cmap(j % 10) for j in range(J)]


def label_colors(lab: np.ndarray, J: int) -> list:
    cols = cfg_colors(J)
    return [COLOR_UNTRACKED if l < 0 else cols[l] for l in lab]


def _head(res: dict) -> np.ndarray:
    return res["_arrays"]["by"][SCHEME][TIE_RULE]["pred"]


def _title(res: dict) -> str:
    n = res["numbers"]
    return (f"{n['mode']} {n['prf_hz']:g} Hz, {len(n['configs'])} config, thresholds {SCHEME} "
            f"(spec {REF_SPEC:g} on reference), tie {TIE_RULE}")


def fig_timeline(res: dict, t_window: tuple[float, float] | None = None) -> plt.Figure:
    """Fig. 9 equivalent: logged position, true and detected configuration on one time axis."""
    a = res["_arrays"]
    ph, loop, cfgs, pred = a["test"], a["loop"], a["cfgs"], _head(res)
    J = len(cfgs)
    t0 = ph.cyc_start[0] if len(ph.cyc_start) else ph.t[0]
    t = ph.t - t0
    m = np.ones(len(t), bool) if t_window is None else (t >= t_window[0]) & (t <= t_window[1])
    lt = ph.log_t - t0
    lm = np.ones(len(lt), bool) if t_window is None else (lt >= t_window[0]) & (lt <= t_window[1])
    xy = loop.plane(ph.log_p) * 1e3
    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1]})
    ax[0].plot(lt[lm], xy[lm, 0], "k-", lw=1.5, label="major axis $u_1$")
    ax[0].plot(lt[lm], xy[lm, 1], "-", color="0.5", lw=1.5, label="minor axis $u_2$")
    ax[0].set_ylabel("logged\nposition (mm)")
    ax[0].legend(fontsize=14, loc="upper right")
    for k, (lab, name) in enumerate(((a["truth"], f"true\n(tol {res['numbers']['settings']['tol_mm']:g} mm)"),
                                     (pred, "detected"))):
        ax[k + 1].scatter(t[m], lab[m], c=label_colors(lab[m], J), s=10 if m.sum() > 2000 else 18, lw=0)
        ax[k + 1].set_yticks(range(-1, J), ["U"] + [c.name for c in cfgs], fontsize=14)
        ax[k + 1].set_ylim(-1.6, J - 0.4)
        ax[k + 1].set_ylabel(name)
        ax[k + 1].grid(axis="y", alpha=0.3)
    ax[2].set_xlabel("time from first cycle start (s)")
    fig.suptitle(_title(res), fontsize=16)
    fig.align_ylabels(ax)
    return fig


def fig_path(res: dict) -> plt.Figure:
    """Logged test path in the loop plane coloured by detected configuration."""
    a = res["_arrays"]
    ph, loop, cfgs, pred = a["test"], a["loop"], a["cfgs"], _head(res)
    J = len(cfgs)
    tol_mm = res["numbers"]["settings"]["tol_mm"]
    xy = loop.plane(ph.p) * 1e3
    nom = loop.plane(loop.nominal(np.linspace(0, 2 * np.pi, 400))) * 1e3
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(nom[:, 0], nom[:, 1], "-", color="0.85", lw=6, zorder=0, label="nominal loop")
    u = pred < 0
    ax.scatter(xy[u, 0], xy[u, 1], s=6, c=COLOR_UNTRACKED, lw=0, label="untracked")
    for j, col in enumerate(cfg_colors(J)):
        m = pred == j
        ax.scatter(xy[m, 0], xy[m, 1], s=12, color=col, lw=0, label=f"detected {cfgs[j].name}")
    for c, col in zip(cfgs, cfg_colors(J)):
        q = loop.plane(c.p[None])[0] * 1e3
        ax.add_patch(plt.Circle(q, tol_mm, fill=False, ec=col, lw=1.5, ls="--"))
        ax.plot(*q, "*", ms=20, mfc=col, mec="k", zorder=5)
        ax.annotate(c.name, q, xytext=(8, 8), textcoords="offset points", fontsize=16)
    k = int(len(nom) * 0.2)
    ax.annotate("", nom[k + 5], nom[k], arrowprops={"arrowstyle": "->", "lw": 2})
    ax.set_aspect("equal")
    ax.set_xlabel("along $u_1$ (mm)")
    ax.set_ylabel("along $u_2$ (mm)")
    ax.legend(fontsize=11, loc="center left", bbox_to_anchor=(1.01, 0.5), markerscale=2)
    ax.set_title(_title(res) + f"\nstars = configuration poses, dashed = {tol_mm:g} mm tolerance", fontsize=12)
    return fig


def fig_confusion(res: dict) -> plt.Figure:
    """Confusion matrices for both threshold schemes (headline tie rule), row-normalised colour."""
    n = res["numbers"]
    names = ["U"] + [c["name"] for c in n["configs"]]
    fig, axs = plt.subplots(1, len(SCHEMES), figsize=(8 * len(SCHEMES), 7))
    for ax, sch in zip(np.atleast_1d(axs), SCHEMES):
        M = np.asarray(n["results"][sch][TIE_RULE]["confusion"], float)
        R = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(M)):
            for j in range(len(M)):
                ax.text(j, i, f"{int(M[i, j])}\n{R[i, j]:.2f}", ha="center", va="center", fontsize=11,
                        color="w" if R[i, j] > 0.6 else "k")
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("detected")
        ax.set_ylabel("true")
        ax.set_title(f"thresholds {sch}, tie {TIE_RULE}", fontsize=16)
    fig.colorbar(im, ax=axs, fraction=0.03, label="fraction of true row")
    fig.suptitle(f"{n['mode']} {n['prf_hz']:g} Hz, tol {n['settings']['tol_mm']:g} mm", fontsize=18)
    return fig


def fig_sweeps(res: dict) -> plt.Figure:
    """Coverage vs number of configurations, metrics vs k / reference specificity, vs tolerance,
    untracked durations."""
    n = res["numbers"]
    a = res["_arrays"]
    fig, ax = plt.subplots(2, 2, figsize=(15, 11))
    if n["sweep_n"]:
        for sch, ls in zip(SCHEMES, ("-", "--")):
            sn = [r for r in n["sweep_n"] if r["scheme"] == sch]
            x = [r["n_total"] for r in sn]
            for key, mk in (("coverage", "o"), ("wrong_config", "^"), ("untracked", "v")):
                ax[0, 0].plot(x, [r[key] for r in sn], mk + ls, label=f"{key.replace('_', ' ')} ({sch})")
        ax[0, 0].plot(x, [r["coverage_possible"] for r in sn], "s:", color="k", label="truly at a config")
        ax[0, 0].set_xticks(x)
        ax[0, 0].set_xlabel("configurations")
    else:
        sp = n["sweep_refspec"]
        x = [r["ref_spec"] for r in sp]
        for key, mk in (("accuracy", "o"), ("coverage", "s"), ("untracked", "v")):
            ax[0, 0].plot(range(len(x)), [r[key] for r in sp], mk + "-", label=key)
        ax[0, 0].set_xticks(range(len(x)), [f"{v:g}" for v in x])
        ax[0, 0].set_xlabel("refcal: specificity target on reference")
    ax[0, 0].set_ylabel("fraction of pulses")
    ax[0, 0].legend(fontsize=10)
    sk = n["sweep_k_upper"]
    k = [r["k"] for r in sk]
    for key, st in (("accuracy", "o-"), ("coverage", "s-"), ("wrong_config", "^-"), ("matched_between", "d-"),
                    ("untracked", "v-"), ("frac_multi", "x-")):
        ax[0, 1].plot(k, [r[key] for r in sk], st, label=key.replace("_", " "), ms=5)
    ax[0, 1].axvline(n["settings"]["k_default"], color="k", lw=0.8, ls=":")
    ax[0, 1].set_xlabel("upper-cluster multiplier k")
    ax[0, 1].set_ylabel("fraction of pulses")
    ax[0, 1].legend(fontsize=10)
    st_ = n["sweep_tol"]
    tl = [r["tol_mm"] for r in st_]
    for j, col in enumerate(cfg_colors(len(n["configs"]))):
        ax[1, 0].plot(tl, [r["sens"][j] for r in st_], "o-", color=col, label=f"C{j} sensitivity")
        ax[1, 0].plot(tl, [r["spec"][j] for r in st_], "s--", color=col, alpha=0.6)
    ax[1, 0].set_xticks(tl, [f"{v:g}" for v in tl])
    ax[1, 0].set_xlabel(f"truth tolerance (mm), {SCHEME}")
    ax[1, 0].set_ylabel("sensitivity (o) / specificity (s)")
    ax[1, 0].legend(fontsize=11)
    up, ut = a["by"][SCHEME][TIE_RULE]["un_pred"], a["un_true"]
    hi = max([1.0 / n["prf_hz"]] + list(up) + list(ut))
    bins = np.linspace(0, hi * 1.05, 30)
    ax[1, 1].hist(up, bins, alpha=0.7, label=f"detected (n={len(up)})")
    ax[1, 1].hist(ut, bins, histtype="step", lw=2, color="k", label=f"true (n={len(ut)})")
    ax[1, 1].set_xlabel(f"untracked interval (s), {SCHEME}")
    ax[1, 1].set_ylabel("intervals")
    ax[1, 1].legend(fontsize=12)
    for x_ in ax.ravel():
        x_.tick_params(labelsize=14)
        x_.xaxis.label.set_size(17)
        x_.yaxis.label.set_size(17)
    fig.suptitle(f"{n['mode']} {n['prf_hz']:g} Hz", fontsize=18)
    fig.tight_layout()
    return fig


def fig_timing(res: dict) -> plt.Figure:
    """Timing errors per configuration and the capture window along the path per branch (headline)."""
    n = res["numbers"]
    rows = res["_arrays"]["by"][SCHEME][TIE_RULE]["timing_rows"]
    cap = n["results"][SCHEME][TIE_RULE]["capture"]
    cfgs = n["configs"]
    cols = cfg_colors(len(cfgs))
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    rng = np.random.default_rng(0)
    for j, c in enumerate(cfgs):
        for q, (key, mk) in enumerate((("onset_s", "o"), ("centre_s", "s"), ("offset_s", "^"))):
            v = np.array([r[key] for r in rows if r["config"] == c["name"] and r["detected"]]) * 1e3
            x = j + (q - 1) * 0.25 + rng.uniform(-0.05, 0.05, len(v))
            ax[0].plot(x, v, mk, color=cols[j], ms=6, alpha=0.8, label=key[:-2] if j == 0 else None)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xticks(range(len(cfgs)), [c["name"] for c in cfgs])
    ax[0].set_ylabel("detection - logged (ms)")
    ax[0].legend(fontsize=12)
    for j, c in enumerate(cfgs):
        for b, bn in enumerate(BRANCH_NAMES):
            st = cap[j][bn]["ds_mm"]
            if st.get("n", 0):
                y = j + (b - 1) * 0.25
                ax[1].plot([st["min"], st["max"]], [y, y], "-", color=cols[j], lw=2, alpha=0.5)
                ax[1].plot([st["p5"], st["p95"]], [y, y], "-", color=cols[j], lw=7)
                ax[1].plot(st["median"], y, "|", color="k", ms=14, mew=2)
                ax[1].text(st["max"], y, f" {bn[0]} ({st['n']})", va="center", fontsize=10)
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_yticks(range(len(cfgs)), [c["name"] for c in cfgs])
    ax[1].set_xlabel("path offset of detections (mm)")
    ax[1].set_title("thick p5-p95, thin min-max, | median; d/i/e = dwell/inhale/exhale pulses", fontsize=12)
    for x_ in ax:
        x_.tick_params(labelsize=14)
        x_.xaxis.label.set_size(18)
        x_.yaxis.label.set_size(18)
    fig.suptitle(_title(res), fontsize=15)
    fig.tight_layout()
    return fig


def fig_pair(live: dict, raw: dict) -> plt.Figure:
    """Mean logged cycle path of the live and the raw run, and their difference."""
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    loop = live["_arrays"]["loop"]
    for res, col, lab in ((live, "C0", "live"), (raw, "C3", "raw")):
        tau, paths = cycle_paths(res["_arrays"]["test"])
        if len(paths):
            xy = loop.plane(paths.reshape(-1, 3)).reshape(len(paths), -1, 2) * 1e3
            for c in xy:
                ax[0].plot(c[:, 0], c[:, 1], "-", color=col, lw=0.5, alpha=0.4)
            ax[0].plot(*xy.mean(axis=0).T, "-", color=col, lw=2, label=f"{lab} {res['numbers']['prf_hz']:g} Hz")
    (ta, pa), (tb, pb) = cycle_paths(live["_arrays"]["test"]), cycle_paths(raw["_arrays"]["test"])
    n = min(len(ta), len(tb))
    if n and len(pa) and len(pb):
        ax[1].plot(ta[:n], np.linalg.norm(pa.mean(0)[:n] - pb.mean(0)[:n], axis=1) * 1e3, "k-")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("along $u_1$ (mm)")
    ax[0].set_ylabel("along $u_2$ (mm)")
    ax[0].legend(fontsize=12)
    ax[1].set_xlabel("time from cycle start (s)")
    ax[1].set_ylabel("|mean live - mean raw| (mm)")
    for x_ in ax:
        x_.tick_params(labelsize=14)
        x_.xaxis.label.set_size(17)
        x_.yaxis.label.set_size(17)
    fig.tight_layout()
    return fig


# ---- output -----------------------------------------------------------------------------------
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, bytes):
        return o.decode()
    return o


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(_jsonable(v)) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def write_outputs(res: dict, out_dir: Path, tag: str) -> list[Path]:
    """JSON of every number, CSVs (per configuration x scheme x tie rule, sweeps, passes), figures.

    :returns: written PNG paths
    :rtype: list of Path
    """
    n = res["numbers"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{EXPERIMENT}_{tag}.json").write_text(json.dumps(_jsonable(n), indent=1))
    pc = []
    for sch in SCHEMES:
        for rule in TIE_RULES:
            r = n["results"][sch][rule]
            pc += [{"scheme": sch, "tie_rule": rule, "config": c["name"], "branch": c["branch"], "s_mm": c["s_mm"],
                    "threshold": t, **m, **{f"timing_{k}": v for k, v in tm.items() if k != "config"}}
                   for c, t, m, tm in zip(n["configs"], r["thresholds"], r["per_config"], r["timing"])]
    write_csv(out_dir / f"{EXPERIMENT}_{tag}_per_config.csv", pc)
    write_csv(out_dir / f"{EXPERIMENT}_{tag}_sweeps.csv", n["sweep_k_upper"] + n["sweep_refspec"] + n["sweep_n"] + n["sweep_tol"])
    write_csv(out_dir / f"{EXPERIMENT}_{tag}_passes.csv", res["_arrays"]["by"][SCHEME][TIE_RULE]["timing_rows"])
    figstyle.apply_style()
    fd = out_dir / "figures"
    t_end = FIG9_CYCLES * float(n["loop"]["period_s"]) + 0.5
    return [figstyle.save(fig_timeline(res), fd, f"{EXPERIMENT}_{tag}_fig9_full"),
            figstyle.save(fig_timeline(res, (-0.5, t_end)), fd, f"{EXPERIMENT}_{tag}_fig9"),
            figstyle.save(fig_path(res), fd, f"{EXPERIMENT}_{tag}_path"),
            figstyle.save(fig_confusion(res), fd, f"{EXPERIMENT}_{tag}_confusion"),
            figstyle.save(fig_sweeps(res), fd, f"{EXPERIMENT}_{tag}_sweeps"),
            figstyle.save(fig_timing(res), fd, f"{EXPERIMENT}_{tag}_timing")]


def print_summary(n: dict) -> None:
    print(f"{n['run']} [{n['mode']} {n['test_phase']}] {n['prf_hz']:g} Hz: {n['n_test_pulses']} pulses, "
          f"{n['n_test_cycles']} cycles, tol {n['settings']['tol_mm']:g} mm")
    for sch in SCHEMES:
        for rule in TIE_RULES:
            r = n["results"][sch][rule]
            s = r["summary"]
            star = "*" if (sch, rule) == (SCHEME, TIE_RULE) else " "
            print(f" {star}[{sch:6s} {rule:10s}] acc {s['accuracy']:.3f} cov {s['coverage']:.3f}/{s['coverage_possible']:.3f} "
                  f"wrong {s['wrong_config']:.3f} untr {s['untracked']:.3f} multi {r['frac_multi']:.3f}  sens "
                  + " ".join(f"{d['sensitivity']:.2f}" for d in r["per_config"]) + "  spec "
                  + " ".join(f"{d['specificity']:.3f}" for d in r["per_config"]))
    for sch in SCHEMES:
        d = n["dwell_only"][sch]
        tm = d["timing"]
        print(f"  dwell only [{sch}]: sens {d['sensitivity']:.3f} spec {d['specificity']:.3f} duty "
              f"{d['duty_pred']:.3f} (true {d['duty_true']:.3f}) entry {tm['onset_ms'].get('median', float('nan')):.0f} ms "
              f"exit {tm['offset_ms'].get('median', float('nan')):.0f} ms (median, {tm['n_passes']} dwells)")
    sy = n["timing_systematic"]
    print(f"  timing errors above +/- systematic: {sy['assumed_latency']} assumed {sy['assumed_ms']:.1f} ms, UNMEASURED "
          f"until the hardware latency check; invalid pulses (NaN score, counted not in reference): {n['n_invalid']}")
    rp, to = n["robot_path"], n["time_offset"]
    if "rms_dev_mm" in rp:
        print(f"  robot path rms dev median {rp['rms_dev_mm']['median']:.3f} mm, period sd {rp['period_s']['std'] * 1e3:.2f} ms")
    if "offset_ms" in to:
        lat = "implied_result_latency_ms" if n["mode"] == C.MODE_LIVE else "implied_start_latency_ms"
        print(f"  time offset {to['offset_ms']:.1f} +/- {to['std_ms']:.1f} ms (corr {to['peak_corr']:.2f}); "
              f"{lat.replace('_ms', '')} {to[lat]:.1f} ms vs assumed start {to['assumed_start_latency_ms']:.1f} / "
              f"result {to['assumed_result_latency_ms']:.1f} ms")
    if n["sweep_n"]:
        print("  coverage vs configurations [refcal]: " + ", ".join(
            f"{r['n_total']}: {r['coverage']:.3f}" for r in n["sweep_n"] if r["scheme"] == "refcal"))


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="legacy_closed_loop.py run files (raw and/or live)")
    ap.add_argument("--out", default=None, help="output folder (default <run dir>/data/<run name>/)")
    ap.add_argument("--n-total", type=int, default=N_TOTAL, help="raw: configurations incl. C0")
    ap.add_argument("--tol-mm", type=float, default=TOL_M * 1e3)
    ap.add_argument("--select-by", choices=("path", "phase"), default=SELECT_BY)
    args = ap.parse_args(argv)
    out = []
    for path in args.runs:
        with runfile.RunFile(path) as rf:
            for name in [p for p in rf.phase_names if rf.phase(p).role == "test"]:
                res = analyse(rf, name, args.n_total, args.tol_mm * 1e-3, args.select_by)
                res["path"] = path
                stem = Path(path).stem
                od = Path(args.out) / stem if args.out else Path(path).parent / "data" / stem
                print_summary(res["numbers"])
                tag = f"n{len(res['numbers']['configs'])}_{name}"
                res["pngs"] = write_outputs(res, od, tag)
                res["out_dir"] = od
                print(f"  wrote {od}")
                out.append(res)
    # pair live and raw runs of the same motion
    lives = [r for r in out if r["numbers"]["mode"] == C.MODE_LIVE]
    raws = [r for r in out if r["numbers"]["mode"] == C.MODE_RAW]
    for lv in lives:
        for rw in raws:
            name_of = lambda r: r["numbers"]["pair"].get("motion_id", "").rsplit("-", 1)[0]
            if not name_of(lv) or name_of(lv) != name_of(rw):
                continue
            cmp_ = compare_pair(lv, rw)
            od = (Path(args.out) if args.out else Path(args.runs[0]).parent / "data") / \
                f"pair_{Path(lv['numbers']['run']).stem}__{Path(rw['numbers']['run']).stem}"
            od.mkdir(parents=True, exist_ok=True)
            (od / f"{EXPERIMENT}_pair.json").write_text(json.dumps(_jsonable(cmp_), indent=1))
            figstyle.apply_style()
            figstyle.save(fig_pair(lv, rw), od / "figures", f"{EXPERIMENT}_pair_paths")
            d = cmp_.get("dwell", {}).get(SCHEME)
            print(f"pair {cmp_['live']} vs {cmp_['raw']}: {cmp_['label']}, "
                  f"mean-path rms diff {cmp_.get('mean_path_rms_diff_mm', float('nan')):.3f} mm, C0 pose diff "
                  f"{cmp_['c0_pose_diff_mm']:.3f} mm")
            if d:
                print(f"  dwell [{SCHEME}] sens live {d['live']['sensitivity']:.3f} / raw {d['raw']['sensitivity']:.3f}, "
                      f"spec {d['live']['specificity']:.3f} / {d['raw']['specificity']:.3f}, "
                      f"duty {d['live']['duty_pred']:.3f} / {d['raw']['duty_pred']:.3f}")
            print(f"  wrote {od}")
            out.append({"pair": cmp_, "out_dir": od})
    return out


if __name__ == "__main__":
    main()
