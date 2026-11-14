"""VPETS scoring: distance, medoid reference, upper-cluster threshold, multi-reference
classification, threshold sweeps and detection metrics.

Arithmetic follows the pig host code (RGH = ~/research/treatment_script/pig/17_19Nov2026/
resp_gating_host.py:169-205), always widened: int16 differences squared in int16 wrap
above 181 counts (RGH:172), so waveforms are cast to int64 before subtracting.

- distance(a, b) = sum over channels and samples of (a - b)^2, exact.
- reference = medoid of the reference set: argmin of the summed distance to all others (RGH:176-182).
- threshold(k) = mean(U) - k std(U), U = distances to the reference (reference itself
  excluded) above their mean (RGH:184-196; RGH used k = 1). A pulse "matches" a reference
  when its distance is below the threshold (RGH:247); "moved" means it matches none. This
  "upper cluster" rule assumes the reference set contains motion.
- noise-floor rule, for a STATIONARY reference set (exp1 staircases): threshold(k) =
  mean(d) + k std(d), d = the set's distances to its medoid (reference excluded).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EXACT_LIMIT = 2.0 ** 53     # float64 sums of integer products are exact below this
CHUNK = 64                  # pulses per int64 block
CH_BLOCK = 16               # channels per float64 Gram block (16 ch x 400 samples x 1600 pulses = 82 MB)
REF_MAX_PULSES = 2000       # reference sets larger than this are evenly subsampled for the medoid
RULE_UPPER = "upper_cluster"    # threshold rule of a reference set that contains motion (RGH:184-196)
RULE_FLOOR = "noise_floor"      # threshold rule of a stationary reference set


def _flat(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w)
    return w.reshape(w.shape[0], -1) if w.ndim > 1 else w[None]


def sq_distance(wfs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Squared distance of each record to ``ref``, in int64.

    :param wfs: records, (n, n_ch, n_samples) int16 (or any shape with pulses first)
    :type wfs: ndarray
    :param ref: one record, (n_ch, n_samples)
    :type ref: ndarray
    :returns: distances, (n,) float64 (exact integers)
    :rtype: ndarray
    """
    r = np.asarray(ref).astype(np.int64).ravel()
    w = _flat(wfs)
    out = np.empty(len(w), np.float64)
    for s in range(0, len(w), CHUNK):
        d = w[s:s + CHUNK].astype(np.int64) - r
        out[s:s + CHUNK] = np.einsum("ij,ij->i", d, d)
    return out


def distance_matrix(wfs: np.ndarray, ch_block: int = CH_BLOCK) -> np.ndarray:
    """All pairwise squared distances of a reference set.

    Float64 Gram matrix accumulated over blocks of ``ch_block`` channels (axis 1), so only
    one block is ever float64 (the idea of exp1_analysis.reference_from_dataset). Exact for
    these integers: every partial sum is an integer below 2^53 (checked on the whole record);
    falls back to int64 rows otherwise.

    :param wfs: records, (n, n_ch, n_samples) or (n, m)
    :type wfs: ndarray
    :param ch_block: channels per block
    :type ch_block: int
    :returns: distances, (n, n) float64
    :rtype: ndarray
    """
    w = np.asarray(wfs)
    if w.ndim == 2:
        w = w[:, None, :]
    n = len(w)
    amax = float(np.abs(w).max()) if w.size else 0.0
    if w[0].size * amax * amax * 4 >= EXACT_LIMIT:
        f = _flat(w)
        return np.stack([sq_distance(f, f[i]) for i in range(n)])
    g = np.zeros((n, n))
    for c in range(0, w.shape[1], ch_block):
        f = w[:, c:c + ch_block].reshape(n, -1).astype(np.float64)
        g += f @ f.T
    n2 = np.diag(g).copy()
    D = n2[:, None] + n2[None, :] - 2.0 * g
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def medoid(wfs: np.ndarray, D: np.ndarray | None = None) -> int:
    """:param wfs: reference set, (n, ...)
    :type wfs: ndarray
    :param D: precomputed distance matrix
    :type D: ndarray or None
    :returns: index of the medoid (RGH:176-181)
    :rtype: int
    """
    D = distance_matrix(wfs) if D is None else D
    return int(np.argmin(D.sum(axis=1)))


def upper_cluster_threshold(d: np.ndarray, k: float | np.ndarray) -> np.ndarray:
    """mean(U) - k std(U), U = d[d > mean(d)] (population std, as np.std in RGH:192).

    :param d: distances of the reference set to its reference, reference excluded, (m,)
    :type d: ndarray
    :param k: multiplier(s)
    :type k: float or ndarray
    :returns: threshold(s)
    :rtype: ndarray
    """
    d = np.asarray(d, float)
    up = d[d > d.mean()]
    if up.size == 0:
        up = d
    return up.mean() - np.asarray(k, float) * up.std()


def noise_floor_threshold(d: np.ndarray, k: float | np.ndarray) -> np.ndarray:
    """mean(d) + k std(d) (population std): the noise-floor rule for a stationary reference set,
    where every distance is noise and upper_cluster_threshold has no motion cluster to find.

    :param d: distances of the stationary set to its reference, reference excluded, (m,)
    :type d: ndarray
    :param k: multiplier(s)
    :type k: float or ndarray
    :returns: threshold(s)
    :rtype: ndarray
    """
    d = np.asarray(d, float)
    return d.mean() + np.asarray(k, float) * d.std()


def rule_threshold(d: np.ndarray, k: float | np.ndarray, rule: str = RULE_UPPER) -> np.ndarray:
    """:param d: reference-set distances to the reference, reference excluded, (m,)
    :type d: ndarray
    :param k: multiplier(s)
    :type k: float or ndarray
    :param rule: RULE_UPPER or RULE_FLOOR
    :type rule: str
    :returns: threshold(s) of that rule
    :rtype: ndarray
    """
    if rule == RULE_UPPER:
        return upper_cluster_threshold(d, k)
    if rule == RULE_FLOOR:
        return noise_floor_threshold(d, k)
    raise ValueError(f"unknown threshold rule {rule!r}")


@dataclass
class Reference:
    """One reference: the medoid of its set and that set's distances to it.

    :ivar wf: reference record, (n_ch, n_samples) int16
    :ivar index: index of the medoid in the array passed to make_reference
    :ivar set_idx: indices (into that array) of the reference set
    :ivar d_set: distances of the set to wf, medoid excluded, (m - 1,)
    """
    wf: np.ndarray
    index: int
    set_idx: np.ndarray
    d_set: np.ndarray
    rule: str = "medoid"
    n_candidates: int = 0

    def threshold(self, k: float | np.ndarray) -> np.ndarray:
        """:param k: multiplier(s)
        :type k: float or ndarray
        :returns: threshold(s)
        :rtype: ndarray
        """
        return upper_cluster_threshold(self.d_set, k)


def even_subsample(idx: np.ndarray, max_n: int | None) -> np.ndarray:
    """:param idx: sorted indices
    :type idx: ndarray
    :param max_n: keep at most this many, evenly spaced (None = all)
    :type max_n: int or None
    :returns: subset
    :rtype: ndarray
    """
    if max_n is None or len(idx) <= max_n:
        return idx
    return idx[np.unique(np.linspace(0, len(idx) - 1, max_n).round().astype(int))]


def _read(wfs, idx: np.ndarray) -> np.ndarray:
    if isinstance(wfs, np.ndarray):
        return wfs[idx]
    if len(idx) and np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))):
        return np.asarray(wfs[int(idx[0]):int(idx[0]) + len(idx)])
    return np.asarray(wfs[idx])


def make_reference(wfs: np.ndarray, set_idx: np.ndarray | None = None, candidates: np.ndarray | None = None,
                   max_n: int | None = REF_MAX_PULSES) -> Reference:
    """Medoid reference of ``wfs[set_idx]``.

    ``candidates`` (indices into ``wfs``, e.g. pulses whose logged pose is within a home
    tolerance, see ``home_candidates``) restricts the choice: the reference is the medoid of
    the candidates among themselves ("home_medoid"); ``d_set`` is still its distance to the
    whole set. Sets above ``max_n`` pulses are evenly subsampled first (``Reference.set_idx``
    says which were used); the subsample keeps every candidate.

    :param wfs: records, (n, n_ch, n_samples) int16 (ndarray or h5py dataset)
    :type wfs: ndarray
    :param set_idx: indices forming the reference set (default all)
    :type set_idx: ndarray or None
    :param candidates: allowed reference indices (default: the whole set)
    :type candidates: ndarray or None
    :param max_n: subsample limit (None = no limit)
    :type max_n: int or None
    :returns: reference
    :rtype: Reference
    """
    idx = np.arange(len(wfs)) if set_idx is None else np.sort(np.asarray(set_idx, int))
    idx = even_subsample(idx, max_n)
    if candidates is not None:
        cand = np.intersect1d(np.asarray(candidates, int), np.arange(len(wfs)))
        if cand.size == 0:
            raise ValueError("no candidate reference pulses (none within the home tolerance?)")
        idx = np.union1d(idx, cand)
    S = _read(wfs, idx)
    D = distance_matrix(S)
    if candidates is None:
        m = medoid(S, D)
        rule = "medoid"
    else:
        ci = np.searchsorted(idx, cand)
        m = int(ci[np.argmin(D[np.ix_(ci, ci)].sum(axis=1))])
        rule = "home_medoid"
    d = np.delete(D[m], m)
    return Reference(S[m].copy(), int(idx[m]), idx, d, rule, 0 if candidates is None else int(len(cand)))


def home_candidates(p_m: np.ndarray, R: np.ndarray, tol_m: float, tol_rad: float,
                    p_ref: np.ndarray | None = None, R_ref: np.ndarray | None = None) -> np.ndarray:
    """Indices of pulses whose logged state is within tolerance of home (or a reference state).

    :param p_m: logged positions at the pulses, (n, 3) m
    :type p_m: ndarray
    :param R: logged rotations, (n, 3, 3)
    :type R: ndarray
    :param tol_m: translation tolerance, m
    :type tol_m: float
    :param tol_rad: rotation tolerance, rad
    :type tol_rad: float
    :returns: indices, (k,)
    :rtype: ndarray
    """
    return np.flatnonzero(~truth_moved(p_m, R, tol_m, tol_rad, p_ref, R_ref))


def reference_pose(ref: Reference, p_m: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logged phantom state of the chosen reference pulse.

    :param ref: reference made from the same pulse array the poses describe
    :type ref: Reference
    :param p_m: logged positions of those pulses, (n, 3) m (sync.Aligned.for_event)
    :type p_m: ndarray
    :param R: logged rotations, (n, 3, 3)
    :type R: ndarray
    :returns: (p (3,), R (3, 3))
    :rtype: tuple of ndarray
    """
    return np.asarray(p_m)[ref.index].copy(), np.asarray(R)[ref.index].copy()


def choose_reference(wfs: np.ndarray, rule: str = "medoid", p_m: np.ndarray | None = None,
                     R: np.ndarray | None = None, tol_m: float = 0.25e-3, tol_rad: float = np.deg2rad(0.1),
                     max_n: int | None = REF_MAX_PULSES) -> Reference:
    """The acquisition-time rule (config.LIVE_REF_RULE) and its offline equivalent.

    :param wfs: reference-phase records, (n, n_ch, n_samples)
    :type wfs: ndarray
    :param rule: "medoid" (as used in vivo) or "home_medoid" (needs p_m, R)
    :type rule: str
    :param p_m: logged positions at the pulses, (n, 3) m
    :type p_m: ndarray or None
    :param R: logged rotations, (n, 3, 3)
    :type R: ndarray or None
    :param tol_m: home tolerance, m
    :type tol_m: float
    :param tol_rad: home tolerance, rad
    :type tol_rad: float
    :param max_n: subsample limit
    :type max_n: int or None
    :returns: reference
    :rtype: Reference
    """
    if rule == "medoid":
        return make_reference(wfs, max_n=max_n)
    if rule == "home_medoid":
        if p_m is None or R is None:
            raise ValueError("home_medoid needs the logged poses")
        return make_reference(wfs, candidates=home_candidates(p_m, R, tol_m, tol_rad), max_n=max_n)
    raise ValueError(f"unknown reference rule {rule!r}")


# ---- live-mode (stored scores) ------------------------------------------------------
def reference_from_live(ref_info: dict) -> Reference:
    """Reference object from a run file's ``live_reference`` (PhaseView.live_reference): wf and
    the host-computed reference-phase distances, so threshold/classify/sweep_k apply to the
    stored board scores unchanged.

    :param ref_info: PhaseView.live_reference
    :type ref_info: dict
    :returns: reference
    :rtype: Reference
    """
    return Reference(np.asarray(ref_info["wf"]), int(ref_info["index"]), np.asarray(ref_info["set_idx"]),
                     np.asarray(ref_info["d_set"], float), str(ref_info.get("rule", "medoid")),
                     int(ref_info.get("n_candidates", 0)))


def sweep_k_scores(score: np.ndarray, d_set: np.ndarray, ks: np.ndarray, truth_moved_: np.ndarray,
                   rule: str = RULE_UPPER) -> dict:
    """sweep_k for one stored score per pulse (live mode): moved = score >= threshold(k).

    :param score: per-pulse scores, (n,)
    :type score: ndarray
    :param d_set: reference-phase distances to the reference (reference excluded)
    :type d_set: ndarray
    :param ks: multipliers
    :type ks: ndarray
    :param truth_moved_: ground truth, (n,) bool
    :type truth_moved_: ndarray
    :param rule: threshold rule (rule_threshold)
    :type rule: str
    :returns: k, threshold, sensitivity, specificity, accuracy arrays
    :rtype: dict
    """
    thr = rule_threshold(d_set, np.asarray(ks, float), rule)
    rows = [confusion(~(np.asarray(score) < t), truth_moved_) for t in np.atleast_1d(thr)]   # NaN -> moved
    return {"k": np.asarray(ks, float), "threshold": np.atleast_1d(thr), "n_invalid": np.int64(n_invalid(score)),
            **{m: np.array([r[m] for r in rows]) for m in ("sensitivity", "specificity", "accuracy")}}


def n_invalid(score: np.ndarray) -> int:
    """:param score: scores (live mode: NaN = a board did not answer)
    :type score: ndarray
    :returns: pulses without a valid score (always treated as "not in reference")
    :rtype: int
    """
    return int(np.sum(~np.isfinite(np.asarray(score, float))))


def make_references(wfs: np.ndarray, groups: list) -> list[Reference]:
    """One reference per group of indices (e.g. several loop positions).

    :param wfs: records, (n, ...)
    :type wfs: ndarray
    :param groups: index arrays
    :type groups: list of ndarray
    :returns: references
    :rtype: list of Reference
    """
    return [make_reference(wfs, g) for g in groups]


def scores(wfs: np.ndarray, refs: list[Reference]) -> np.ndarray:
    """:param wfs: test records, (n, ...)
    :type wfs: ndarray
    :param refs: references
    :type refs: list of Reference
    :returns: distance to each reference, (n, n_refs)
    :rtype: ndarray
    """
    return np.stack([sq_distance(wfs, r.wf) for r in refs], axis=1)


def classify(sc: np.ndarray, refs: list[Reference], k: float) -> np.ndarray:
    """:param sc: scores, (n, n_refs)
    :type sc: ndarray
    :param refs: references
    :type refs: list of Reference
    :param k: threshold multiplier
    :type k: float
    :returns: matches[i, j] = pulse i is in reference configuration j, (n, n_refs) bool
    :rtype: ndarray
    """
    thr = np.array([float(r.threshold(k)) for r in refs])
    return np.asarray(sc) < thr[None, :]


def confusion(pred_moved: np.ndarray, truth_moved: np.ndarray) -> dict:
    """Detection metrics with "moved" as the positive class.

    :param pred_moved: detector output, (n,) bool
    :type pred_moved: ndarray
    :param truth_moved: ground truth, (n,) bool
    :type truth_moved: ndarray
    :returns: tp, fp, tn, fn, sensitivity, specificity, accuracy (NaN when undefined)
    :rtype: dict
    """
    p, t = np.asarray(pred_moved, bool), np.asarray(truth_moved, bool)
    tp, fp = int(np.sum(p & t)), int(np.sum(p & ~t))
    tn, fn = int(np.sum(~p & ~t)), int(np.sum(~p & t))
    div = lambda a, b: a / b if b else np.nan
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "sensitivity": div(tp, tp + fn),
            "specificity": div(tn, tn + fp), "accuracy": div(tp + tn, len(p))}


def sweep_k(sc: np.ndarray, refs: list[Reference], ks: np.ndarray, truth_moved: np.ndarray) -> dict:
    """Metrics as functions of k (moved = matches no reference).

    :param sc: scores, (n, n_refs)
    :type sc: ndarray
    :param refs: references
    :type refs: list of Reference
    :param ks: multipliers, (n_k,)
    :type ks: ndarray
    :param truth_moved: ground truth, (n,) bool
    :type truth_moved: ndarray
    :returns: k, sensitivity, specificity, accuracy arrays (n_k,)
    :rtype: dict
    """
    rows = [confusion(~classify(sc, refs, k).any(axis=1), truth_moved) for k in ks]
    return {"k": np.asarray(ks, float), **{m: np.array([r[m] for r in rows])
                                           for m in ("sensitivity", "specificity", "accuracy")}}


def threshold_at_specificity(score: np.ndarray, truth_moved: np.ndarray, specificity: float) -> float:
    """Scalar threshold giving ``specificity`` on the truly-still pulses (moved = score > threshold).

    :param score: one score per pulse, e.g. min over references, (n,)
    :type score: ndarray
    :param truth_moved: ground truth, (n,) bool
    :type truth_moved: ndarray
    :param specificity: target in (0, 1]
    :type specificity: float
    :returns: threshold
    :rtype: float
    """
    still = np.asarray(score, float)[~np.asarray(truth_moved, bool)]
    still = np.where(np.isfinite(still), still, np.inf)       # invalid pulses count as "moved"
    if still.size == 0:
        raise ValueError("no truly-still pulses")
    return float(np.quantile(still, specificity, method="higher"))


def metrics_at_specificity(score: np.ndarray, truth_moved: np.ndarray, specificity: float) -> dict:
    """:param score: one score per pulse, (n,)
    :type score: ndarray
    :param truth_moved: ground truth, (n,) bool
    :type truth_moved: ndarray
    :param specificity: target
    :type specificity: float
    :returns: confusion() plus the threshold used
    :rtype: dict
    """
    thr = threshold_at_specificity(score, truth_moved, specificity)
    out = confusion(~(np.asarray(score) <= thr), truth_moved)   # NaN -> moved
    out["n_invalid"] = n_invalid(score)
    out["threshold"] = thr
    return out


def truth_moved(p_m: np.ndarray, R: np.ndarray, tol_m: float, tol_rad: float,
                p_ref: np.ndarray | None = None, R_ref: np.ndarray | None = None) -> np.ndarray:
    """Ground truth from the LOGGED phantom state: moved if the phantom point is farther than
    ``tol_m`` from the reference state or rotated more than ``tol_rad`` from it.

    :param p_m: phantom-point positions in A, (n, 3) m
    :type p_m: ndarray
    :param R: rotations, (n, 3, 3)
    :type R: ndarray
    :param tol_m: translation tolerance, m
    :type tol_m: float
    :param tol_rad: rotation tolerance, rad
    :type tol_rad: float
    :param p_ref: reference position (default home 0)
    :type p_ref: ndarray or None
    :param R_ref: reference rotation (default identity)
    :type R_ref: ndarray or None
    :returns: moved, (n,) bool (NaN states count as moved)
    :rtype: ndarray
    """
    from .geometry import rot_angle
    p_ref = np.zeros(3) if p_ref is None else np.asarray(p_ref)
    R_ref = np.eye(3) if R_ref is None else np.asarray(R_ref)
    d = np.linalg.norm(np.asarray(p_m) - p_ref, axis=1)
    a = rot_angle(np.swapaxes(R_ref, -1, -2) @ np.asarray(R))
    ok = (d <= tol_m) & (a <= tol_rad)
    return ~ok
