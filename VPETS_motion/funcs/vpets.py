"""The VPETS side: how a frame's K distances become a decision, the interrogation pulse that
produces them, and how the K references are chosen from the capture.

Mental model. Every frame the array fires the interrogation pulse and each board compares its
echo, channel by channel, with the K reference echoes held in its slots: per slot the exact sum of
squared differences over its channels and samples (client ch op 3, board op 8). The host adds the
boards into K numbers, ``d[k]`` (counts^2, squared L2: 0 = identical echo). Reference k was taken
at one moment of the breath, so a small ``d[k]`` says "the phantom is where it was when reference k
was taken". Each reference has a threshold: ``d[k] < threshold[k]`` is a match.

A decision has two halves, both pure functions at the top of this file:

1. A selection RULE picks one slot (or none, -1) from d:
   ``ratio``   the slot with the smallest d / threshold, if that is under 1 (thresholds scale with
               each reference's energy here, so this is "nearest in normalised distance, if close").
   ``nearest`` the slot with the smallest d / energy, always (no threshold: fires every frame).
   ``argmin``  the slot with the smallest raw d, if under its own threshold.
2. The ARM rule turns the selection into fire / where:
   ``none``    fire every frame at the home cube (slot 0); the distances are only logged.
   ``gated``   fire, at the home cube, only when the selected slot is 0 (rest).
   ``comp``    fire at the selected slot's cube (its partition); withhold when nothing is selected.

On 2026-12-06: site3 none, site4 gated + ratio, site2 comp + ratio, site5 comp + nearest.

References (``choose_references``, from VPETS_motion_comp references.py, the rule its
``--k-thr 3 --k-thr-motion 10`` used for every treatment that day). Rest = medoid of the capture's
dwell pulses (found by splitting the distances to a first medoid in two, 1-D 2-means on log10 d);
rest threshold = mean + k_thr std of the dwell distances. Pulses beyond the rest threshold are in
motion; runs of them are excursions, each given a phase 0 (leaving rest) .. 1 (back at rest); K-1
equal phase bins, each bin's medoid a reference. Motion thresholds use the home floor: (mean +
k_thr_motion std of the dwell distances over the rest reference's energy) x the reference's own
energy. A bin's own spread is motion, not noise, and put thresholds above the distance between
unrelated echoes (1-10 x energy against a floor of 0.034 +- 0.040, site2 2026-12-06).

Targets. Reference k's target is where the phantom is at its phase: from the nominal breath of
the arm's path (``targets_source = "path"``, the in vitro truth), or a targets file written by
funcs/targets.py (keys phase, target_A_m, home_A_m; the imaging route used in vivo).
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

ARMS          = ("none", "gated", "comp")
RULES         = ("ratio", "nearest", "argmin")


# ======== decision rules: edit these =================================================================
# Contract of a rule: rule(d, threshold, energy) -> int, the selected slot in [-1, K) (-1 = none).
# d, threshold and energy are (K,) float arrays and d is finite. It must be pure and fast (it runs
# once per 10 ms frame, while every board waits for the answer). An exception or a slot outside
# [-1, K) means STOP: the frame does not fire and the run ends (funcs/session.py Recorder).
def rule_ratio(d: np.ndarray, threshold: np.ndarray, energy: np.ndarray) -> int:
    """The slot with the smallest d / threshold, if that ratio is under 1; else -1.

    :param d: distances, (K,) counts^2, all finite
    :type d: ndarray
    :param threshold: (K,) counts^2
    :type threshold: ndarray
    :param energy: (K,) counts^2 (unused)
    :type energy: ndarray
    :returns: selected slot, -1 = none
    :rtype: int
    """
    best = int(np.argmin(d / threshold))
    return best if d[best] < threshold[best] else -1


def rule_nearest(d: np.ndarray, threshold: np.ndarray, energy: np.ndarray) -> int:
    """The slot with the smallest d / energy (the reference's own sum of squares), always.

    :param d: distances, (K,) counts^2, all finite
    :type d: ndarray
    :param threshold: (K,) counts^2 (unused)
    :type threshold: ndarray
    :param energy: (K,) counts^2
    :type energy: ndarray
    :returns: selected slot
    :rtype: int
    """
    return int(np.argmin(d / energy))


def rule_argmin(d: np.ndarray, threshold: np.ndarray, energy: np.ndarray) -> int:
    """The slot with the smallest raw d, if under its own threshold; else -1.

    :param d: distances, (K,) counts^2, all finite
    :type d: ndarray
    :param threshold: (K,) counts^2
    :type threshold: ndarray
    :param energy: (K,) counts^2 (unused)
    :type energy: ndarray
    :returns: selected slot, -1 = none
    :rtype: int
    """
    k = int(np.argmin(d))
    return k if d[k] < threshold[k] else -1


SELECT = {"ratio": rule_ratio, "nearest": rule_nearest, "argmin": rule_argmin}


# ======== below this line: used by the controller every frame. Do not edit without reading ==========
# ======== funcs/treat.py Controller.on_frame, which turns decide()'s answer into the resume. =========
def decide(arm: str, rule: str, d: np.ndarray, threshold: np.ndarray, energy: np.ndarray) -> tuple:
    """One frame's wish, before the dose cap. A frame with a missing board (NaN in d) selects
    nothing; arm ``none`` fires anyway.

    :param arm: "none", "gated" or "comp"
    :type arm: str
    :param rule: "ratio", "nearest" or "argmin"
    :type rule: str
    :param d: distances, (K,) counts^2, NaN = a board missing
    :type d: ndarray
    :param threshold: (K,) counts^2
    :type threshold: ndarray
    :param energy: (K,) counts^2
    :type energy: ndarray
    :returns: (want, slot, nearest, selected): want = fire this frame; slot = partition to fire
        at (-1 = none); nearest = argmin d (-1 invalid); selected = the rule's pick (-1 none; for
        arm none with rule nearest, the ratio rule's pick, which is what is logged)
    :rtype: tuple
    """
    if np.all(np.isfinite(d)):
        # "nearest" applies to comp only; arm none logs the ratio rule's pick, as VPETS_motion_comp did
        pick = SELECT["ratio" if (rule == "nearest" and arm != "comp") else rule]
        nearest, selected = int(np.argmin(d)), int(pick(d, threshold, energy))
        if not -1 <= selected < len(d):
            raise ValueError(f"rule {rule!r} returned slot {selected}, outside [-1, {len(d)})")
    else:
        nearest = selected = -1
    if arm == "none":
        return True, 0, nearest, selected
    if arm == "gated":
        return selected == 0, 0 if selected == 0 else -1, nearest, selected
    return selected >= 0, selected, nearest, selected


def check_arm_rule(arm: str, rule: str) -> None:
    """Refuse a combination this experiment does not define.

    :param arm: arm rule
    :type arm: str
    :param rule: selection rule
    :type rule: str
    :raises ValueError: unknown, or gated with nearest (it would gate with no threshold at all)
    """
    if arm not in ARMS or rule not in RULES:
        raise ValueError(f"ARM {arm!r} / DECISION_RULE {rule!r}: ARM in {ARMS}, DECISION_RULE in {RULES}")
    if arm == "gated" and rule == "nearest":
        raise ValueError("gated + nearest would fire whenever rest is the nearest, with no threshold: not defined")


# ======== the interrogation pulse ====================================================================
N_GROUPS        = 8                               # group m = elements m, m+8, m+16, ...
GROUP_FIRE_US   = np.array([0, 0.2, 0.3, 0.5, 0.7, 1.1, 1.3, 1.7]) * 0.5e6 / 700e3   # us, fire time of each group
GROUP_LOC_MM    = np.array([[0, 0, 0], [-3, -11, -5], [3, 11, 5], [-5, -5, -7], [5, 5, 7],
                            [-7, -3, -5], [7, 3, 5], [-11, 7, 3]], float)            # mm, focus of each group
N_ELEMENTS      = 260
TRIG_NUM        = 0                               # TTL output (for the imager / scope)
TRIG_AT_US      = 27.5                            # us, TTL edge after the pulse's time zero
TRIG_DURATION_S = 10e-6                           # s, TTL high time
EVENT_GUARD_S   = 20e-6                           # s, after the receive window before the next command


@dataclass(frozen=True)
class Interrogation:
    """The VPETS pulse: 8 interleaved element groups, each steered to its own point and fired
    0-1.21 us apart (an incoherent background; the pig gate's pulse, 17_19Nov2026
    treatment_funcs.py:686-711), and one receive window on every element.

    :ivar ct_us: charge time, us
    :ivar gain_db: ADC gain, dB
    :ivar rx_start_us: receive start after the pulse's time zero, us
    :ivar rx_duration_us: receive length, us
    :ivar fs_hz: sampling rate, Hz (50 MHz / integer)
    :ivar trigger: emit the TTL each pulse
    """
    ct_us: float
    gain_db: float
    rx_start_us: float
    rx_duration_us: float
    fs_hz: float
    trigger: bool = True

    @property
    def n_samples(self) -> int:
        """:returns: samples per record
        :rtype: int
        """
        return int(round(self.rx_duration_us * 1e-6 * self.fs_hz))

    @property
    def min_duration_s(self) -> float:
        """:returns: shortest command holding it: receive end + EVENT_GUARD_S, s
        :rtype: float
        """
        return (self.rx_start_us + self.rx_duration_us) * 1e-6 + EVENT_GUARD_S

    def emit(self, s, **acq) -> None:
        """The pulse's commands inside an open sync block ``s``; ``acq`` goes to beginDataAcq
        (transfer_data, ops, host_data_ops). The caller closes the block's time.

        :param s: open sync command
        :type s: sukesChip sync block
        :param acq: beginDataAcq keyword arguments
        :type acq: dict
        """
        for m in range(N_GROUPS):
            s.at_usec(float(GROUP_FIRE_US[m]))
            s.fireAt(loc=tuple(GROUP_LOC_MM[m]), ct=self.ct_us * 1e-6, elements=np.arange(m, N_ELEMENTS, N_GROUPS, dtype=int))
        if self.trigger:
            s.at_usec(TRIG_AT_US)
            s.setTrig(trig_num=TRIG_NUM, duration=TRIG_DURATION_S)
        s.at_usec(self.rx_start_us)
        s.beginDataAcq(duration=self.rx_duration_us * 1e-6, sampling_freq=self.fs_hz, gain=self.gain_db, **acq)

    def check(self) -> None:
        """Refuse what the boards or the house limits would.

        :raises ValueError: any problem
        """
        div = 50e6 / self.fs_hz
        if abs(div - round(div)) > 1e-9:
            raise ValueError(f"fs {self.fs_hz} Hz is not 50 MHz / integer")
        if not 0 < self.n_samples <= 32767:
            raise ValueError(f"{self.n_samples} samples")
        if not 0.12 <= self.ct_us < 2.0:
            raise ValueError(f"interrogation charge time {self.ct_us} us outside [0.12, 2) us")


# ======== distances ==================================================================================
MEDOID_MAX_PULSES = 2000                          # sets larger than this are evenly subsampled for a medoid
                                                  #   (= VPETS_motion_comp's REF_MAX_PULSES; 1000 changed slots and thresholds)
CH_BLOCK          = 16                            # channels per float64 Gram block


def sq_distance(wfs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Exact squared distance of each record to ``ref`` (int64 arithmetic: int16 squares wrap).

    :param wfs: records, (n_pls, n_ch, n_sample) int16
    :type wfs: ndarray
    :param ref: one record, (n_ch, n_sample)
    :type ref: ndarray
    :returns: (n_pls,) counts^2, float64 (exact integers)
    :rtype: ndarray
    """
    r = np.asarray(ref).astype(np.int64).ravel()
    w = np.asarray(wfs).reshape(len(wfs), -1)
    out = np.empty(len(w))
    for i in range(0, len(w), 64):
        d = w[i:i + 64].astype(np.int64) - r
        out[i:i + 64] = np.einsum("ij,ij->i", d, d)
    return out


def distance_matrix(wfs: np.ndarray) -> np.ndarray:
    """All pairwise squared distances, as a float64 Gram matrix accumulated over channel blocks
    (exact for these integers: every partial sum stays below 2^53 for 12-bit counts; a matrix
    product releases the GIL, so the arm's heartbeat thread keeps running).

    :param wfs: records, (n, n_ch, n_sample)
    :type wfs: ndarray
    :returns: (n, n) counts^2
    :rtype: ndarray
    """
    w = np.asarray(wfs)
    n = len(w)
    g = np.zeros((n, n))
    for c in range(0, w.shape[1], CH_BLOCK):
        f = w[:, c:c + CH_BLOCK].reshape(n, -1).astype(np.float64)
        g += f @ f.T
    n2 = np.diag(g).copy()
    D = n2[:, None] + n2[None, :] - 2.0 * g
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


def medoid(wfs: np.ndarray, idx: np.ndarray) -> int:
    """Medoid of ``wfs[idx]`` (evenly subsampled above MEDOID_MAX_PULSES).

    :param wfs: records, (n, n_ch, n_sample)
    :type wfs: ndarray
    :param idx: the set, indices into wfs
    :type idx: ndarray
    :returns: index into wfs of the medoid
    :rtype: int
    """
    idx = np.sort(np.asarray(idx, int))
    if len(idx) > MEDOID_MAX_PULSES:
        idx = idx[np.unique(np.linspace(0, len(idx) - 1, MEDOID_MAX_PULSES).round().astype(int))]
    return int(idx[np.argmin(distance_matrix(wfs[idx]).sum(axis=1))])


def noise_floor_threshold(d: np.ndarray, k: float) -> float:
    """:param d: distances of a still set to its reference, reference excluded, (m,)
    :type d: ndarray
    :param k: multiplier
    :type k: float
    :returns: mean(d) + k std(d)
    :rtype: float
    """
    d = np.asarray(d, float)
    return float(d.mean() + k * d.std())


def board_distances(board_vals: np.ndarray, K: int, expected_boards: np.ndarray) -> np.ndarray:
    """One frame's K distances: per slot, the sum over the expected boards of their f[k]. Fails
    safe: a frame missing any expected board is NaN in every slot (a silent board would otherwise
    add 0 and pull the distance toward a match).

    :param board_vals: per-board f[], (n_boards, 10) float32
    :type board_vals: ndarray
    :param K: live slots
    :type K: int
    :param expected_boards: boards that must answer
    :type expected_boards: ndarray
    :returns: (K,) counts^2
    :rtype: ndarray
    """
    v = np.asarray(board_vals)[np.asarray(expected_boards, int), :K].astype(np.float64)   # (n_exp, K)
    return v.sum(axis=0) if np.isfinite(v).all() else np.full(K, np.nan)


# ======== references =================================================================================
GAP_MERGE_S     = 0.25                            # s, in-motion runs closer than this are one excursion
MIN_EXCURSION_S = 0.5                             # s, shorter excursions are dropped (noise spikes)
MIN_BIN_PULSES  = 10                              # members a phase bin needs, else refused
MIN_DWELL_FRAC  = 0.2                             # fraction of the capture the dwell set needs, else refused
K_MAX           = 10                              # f[] holds 10 floats; board op 8 writes f[k] unchecked


@dataclass
class References:
    """The K references of one capture, slot 0 = rest.

    :ivar index: captured pulse of each slot, (K,)
    :ivar wf: their records, (K, n_ch, n_sample) int16
    :ivar threshold: (K,) counts^2
    :ivar energy: sum of squares of each record, (K,) counts^2
    :ivar phase: excursion phase of each motion reference, (K,), NaN for rest
    :ivar bin_centre: centre of each slot's phase bin, (K,), NaN for rest
    :ivar n_members: pulses in each slot's set (rest: the dwell set), (K,)
    :ivar d_rest: every captured pulse's distance to the rest reference, (n_pls,)
    :ivar in_motion: (n_pls,) bool
    :ivar pulse_phase: (n_pls,), NaN = not in a kept excursion
    :ivar rest_split: boundary of the dwell cluster, counts^2
    :ivar n_excursions: excursions kept
    :ivar target_A_m: (K, 3) m, set by set_targets
    :ivar targets_source: what the targets came from
    """
    index: np.ndarray
    wf: np.ndarray
    threshold: np.ndarray
    energy: np.ndarray
    phase: np.ndarray
    bin_centre: np.ndarray
    n_members: np.ndarray
    d_rest: np.ndarray
    in_motion: np.ndarray
    pulse_phase: np.ndarray
    rest_split: float
    n_excursions: int
    target_A_m: np.ndarray | None = None
    targets_source: str = ""

    @property
    def K(self) -> int:
        """:returns: references, rest included
        :rtype: int
        """
        return int(len(self.index))


def two_cluster_split(d: np.ndarray) -> tuple:
    """Low / high split of distances: exact 1-D 2-means on log10(d) over every split of the sorted
    values (no bins, deterministic). Log scale because the dwell cluster is compact noise while
    motion spans decades: a linear split admitted pulses 0.56 mm off rest into the dwell set.

    :param d: distances, (m,) counts^2
    :type d: ndarray
    :returns: (low (m,) bool, split counts^2)
    :rtype: tuple
    """
    d = np.asarray(d, float)
    pos = d > 0
    x = np.sort(np.log10(d[pos]))
    n = len(x)
    if n < 2:
        raise ValueError("fewer than 2 positive distances to split")
    c1, c2 = np.cumsum(x), np.cumsum(x ** 2)
    i = np.arange(1, n)
    cost = (c2[i - 1] - c1[i - 1] ** 2 / i) + ((c2[-1] - c2[i - 1]) - (c1[-1] - c1[i - 1]) ** 2 / (n - i))
    j = int(i[np.argmin(cost)])
    split = float(10 ** (0.5 * (x[j - 1] + x[j])))
    return (d <= split) | ~pos, split


def find_excursions(in_motion: np.ndarray, t_s: np.ndarray) -> tuple:
    """Debounced runs of in-motion pulses (gaps under GAP_MERGE_S merged, runs under MIN_EXCURSION_S
    and runs touching either end of the capture dropped) and each in-motion pulse's phase
    (t - t_start) / (t_end - t_start) inside its run.

    :param in_motion: (n,) bool
    :type in_motion: ndarray
    :param t_s: pulse times, (n,) s
    :type t_s: ndarray
    :returns: (phase (n,) NaN outside, n_excursions)
    :rtype: tuple
    """
    m, t = np.asarray(in_motion, bool), np.asarray(t_s, float)
    n = len(m)
    e = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts, ends = list(np.flatnonzero(e == 1)), list(np.flatnonzero(e == -1) - 1)
    runs = []
    for a, b in zip(starts, ends):
        if runs and t[a] - t[runs[-1][1]] < GAP_MERGE_S:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    phase = np.full(n, np.nan)
    kept = 0
    for a, b in runs:
        if t[b] - t[a] < MIN_EXCURSION_S or a == 0 or b == n - 1:
            continue
        i = np.arange(a, b + 1)
        i = i[m[i]]
        phase[i] = (t[i] - t[a]) / (t[b] - t[a])
        kept += 1
    return phase, kept


def choose_references(wfs: np.ndarray, t_s: np.ndarray, K: int, k_thr: float, k_thr_motion: float) -> References:
    """The K references of a capture (module docstring). Refuses (ValueError) a capture without a
    real dwell at rest, or a phase bin with fewer than MIN_BIN_PULSES pulses (lower K or capture
    more breaths): bins are never merged, so K and the phase layout are what was asked for.

    :param wfs: captured records, (n_pls, n_ch, n_sample) int16
    :type wfs: ndarray
    :param t_s: their times, (n_pls,) s
    :type t_s: ndarray
    :param K: references, rest included, 2..K_MAX
    :type K: int
    :param k_thr: rest threshold = mean + k_thr std of the dwell distances
    :type k_thr: float
    :param k_thr_motion: motion thresholds: (floor mean + k_thr_motion std) x reference energy
    :type k_thr_motion: float
    :returns: references in slot order
    :rtype: References
    """
    if not 2 <= K <= K_MAX:
        raise ValueError(f"K = {K}: 2..{K_MAX}")
    n = len(wfs)
    energy_of = lambda w: float(np.sum(np.asarray(w, np.float64) ** 2))                    # counts^2
    first = medoid(wfs, np.arange(n))
    d0 = sq_distance(wfs, wfs[first])
    low0, _ = two_cluster_split(np.delete(d0, first))
    dwell0 = np.delete(np.arange(n), first)[low0]
    if len(dwell0) < 3:
        raise ValueError("no dwell at rest found in the capture")
    rest = medoid(wfs, dwell0)
    d_rest = sq_distance(wfs, wfs[rest])                                                   # (n,)
    low, split = two_cluster_split(np.delete(d_rest, rest))
    dwell = np.delete(np.arange(n), rest)[low]
    if len(dwell) < max(3, MIN_DWELL_FRAC * n):
        raise ValueError(f"dwell set {len(dwell)} of {n} pulses (< {MIN_DWELL_FRAC:.0%}): no rest in the capture?")
    thr_rest = noise_floor_threshold(d_rest[dwell], k_thr)
    in_motion = d_rest > thr_rest
    phase, n_exc = find_excursions(in_motion, t_s)
    edges = np.linspace(0.0, 1.0, K)
    ok = np.isfinite(phase)
    b = np.full(n, -1)
    b[ok] = np.clip(np.searchsorted(edges, phase[ok], side="right") - 1, 0, K - 2)
    counts = np.bincount(b[b >= 0], minlength=K - 1)
    if counts.min() < MIN_BIN_PULSES:
        raise ValueError(f"phase bins with fewer than {MIN_BIN_PULSES} pulses: {counts.tolist()} ({n_exc} excursions); "
                         "lower K or capture more breaths")
    floor = d_rest[dwell] / energy_of(wfs[rest])                                           # (n_dwell,)
    idx, thr, n_mem = [rest], [thr_rest], [len(dwell)]
    for j in range(K - 1):
        r = medoid(wfs, np.flatnonzero(b == j))
        idx.append(r)
        thr.append(noise_floor_threshold(floor, k_thr_motion) * energy_of(wfs[r]))
        n_mem.append(int(counts[j]))
    idx = np.asarray(idx)
    wf = np.asarray(wfs[idx], np.int16)                                                    # (K, n_ch, n_sample)
    return References(idx, wf, np.asarray(thr), np.array([energy_of(w) for w in wf]),
                      np.concatenate([[np.nan], phase[idx[1:]]]),
                      np.concatenate([[np.nan], 0.5 * (edges[:-1] + edges[1:])]), np.asarray(n_mem),
                      d_rest, in_motion, phase, split, n_exc)


COLD_THRESHOLD_FACTOR = 10.0                     # COLD stand-in thresholds: this x the median distance between slots


def cold_references(wfs: np.ndarray, K: int) -> References:
    """COLD only: K captured pulses spread evenly over the capture, phases spread over 0..1, and
    thresholds COLD_THRESHOLD_FACTOR x their median mutual distance, so every rule selects some slot
    and a cold ``comp`` run switches partitions and fires (nothing transmits). Used when a COLD
    capture, which holds noise and no echoes, has no dwell for choose_references to find.

    :param wfs: captured records, (n_pls, n_ch, n_sample) int16
    :type wfs: ndarray
    :param K: slots
    :type K: int
    :returns: stand-in references
    :rtype: References
    """
    n = len(wfs)
    idx = np.linspace(0, n - 1, K).round().astype(int)                                     # (K,)
    wf = np.asarray(wfs[idx], np.int16)
    D = distance_matrix(wf)
    thr = np.full(K, COLD_THRESHOLD_FACTOR * max(float(np.median(D[~np.eye(K, dtype=bool)])), 1.0))
    energy = np.maximum([float(np.sum(np.asarray(w, np.float64) ** 2)) for w in wf], 1.0)
    phase = np.concatenate([[np.nan], (np.arange(1, K) - 0.5) / (K - 1)])
    return References(idx, wf, thr, np.asarray(energy), phase, phase.copy(), np.ones(K, int),
                      sq_distance(wfs, wf[0]), np.zeros(n, bool), np.full(n, np.nan), np.nan, 0)


def pulse_times(board_t: np.ndarray) -> np.ndarray:
    """Capture pulse times from the boards' own clocks: per channel the time since its first
    record, then the median over channels (each board's clock offset cancels).

    :param board_t: per-record board time stamps, (n_pls, n_ch) s
    :type board_t: ndarray
    :returns: (n_pls,) s from the first pulse
    :rtype: ndarray
    """
    bt = np.asarray(board_t, float)
    return np.median(bt - bt[:1], axis=1)


def set_targets(refs: References, source: str, breath=None) -> None:
    """Give each reference its target: home for rest, the phantom position at its phase otherwise.

    :param refs: references (target_A_m set here)
    :type refs: References
    :param source: "path" (the nominal breath of ``breath``) or a targets JSON path (funcs/targets.py:
        keys phase (L,), target_A_m (L, 3) m, home_A_m (3,) m)
    :type source: str
    :param breath: the arm's BreathPath, for source "path"
    :type breath: funcs.arm.BreathPath or None
    """
    if source == "path":
        tg = breath.excursion_pose(refs.phase)                                              # (K, 3) m, rest -> 0
        refs.targets_source = "path: nominal breath of the arm's path at each reference's phase"
    else:
        import json
        with open(source) as f:
            j = json.load(f)
        ph, pts, home = np.asarray(j["phase"], float), np.asarray(j["target_A_m"], float), np.asarray(j["home_A_m"], float)
        tg = np.stack([home if not np.isfinite(p) else
                       np.array([np.interp(np.clip(p, 0, 1), ph, pts[:, i]) for i in range(3)]) for p in refs.phase])
        refs.targets_source = f"file: {source} (schema {j.get('schema')})"
    if not np.isfinite(tg).all():
        raise ValueError("a reference target is not finite")
    refs.target_A_m = tg


def print_table(refs: References) -> None:
    """The references as the operator checks them before the treatment."""
    D = distance_matrix(refs.wf)
    near = (D + np.diag(np.full(refs.K, np.inf))).min(axis=1)                              # (K,)
    print(f"\n{refs.K} references ({refs.n_excursions} excursions; {int(refs.in_motion.sum())} of "
          f"{len(refs.in_motion)} pulses in motion)")
    print(" slot  phase  pulse  members  threshold/energy  nearest-other/threshold  target (mm)")
    for k in range(refs.K):
        ph = "rest " if k == 0 else f"{refs.phase[k]:.3f}"
        print(f" {k:4d}  {ph}  {refs.index[k]:5d}  {refs.n_members[k]:7d}  {refs.threshold[k] / refs.energy[k]:16.3f}  "
              f"{near[k] / refs.threshold[k]:23.2f}  {np.round(refs.target_A_m[k] * 1e3, 2).tolist()}")
    print("  (nearest-other / threshold under 1: another reference already matches this slot)\n", flush=True)


def reference_figure(refs: References, t_s: np.ndarray, title: str) -> plt.Figure:
    """Distance to rest over the capture with the references marked; phase histogram with the bin
    edges; the targets in the array frame.

    :param refs: references with targets
    :type refs: References
    :param t_s: capture pulse times, (n_pls,) s
    :type t_s: ndarray
    :param title: figure title
    :type title: str
    :returns: figure (not shown)
    :rtype: matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    d = np.maximum(refs.d_rest, 1.0)
    ax[0].semilogy(t_s[~refs.in_motion], d[~refs.in_motion], ".", ms=3, color="tab:blue", label="at rest")
    ax[0].semilogy(t_s[refs.in_motion], d[refs.in_motion], ".", ms=3, color="tab:red", label="in motion")
    ax[0].axhline(refs.threshold[0], color="k", lw=1, label="rest threshold")
    ax[0].plot(t_s[refs.index], d[refs.index], "k*", ms=11, label="references")
    for k, i in enumerate(refs.index):
        ax[0].annotate(str(k), (t_s[i], d[i]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax[0].set_xlabel("capture time (s)")
    ax[0].set_ylabel("distance to rest (counts$^2$)")
    ax[0].legend(fontsize=8)
    ph = refs.pulse_phase[np.isfinite(refs.pulse_phase)]
    ax[1].hist(ph, bins=50, range=(0, 1), color="tab:gray")
    for e in np.linspace(0, 1, refs.K):
        ax[1].axvline(e, color="tab:red", lw=1)
    ax[1].set_xlabel("excursion phase")
    ax[1].set_ylabel("pulses")
    tg = refs.target_A_m * 1e3
    for i, lab in enumerate("xyz"):
        ax[2].plot(np.nan_to_num(refs.phase, nan=0.0), tg[:, i], "o-", label=f"array {lab}")
    ax[2].set_xlabel("reference phase (rest at 0)")
    ax[2].set_ylabel("target (mm)")
    ax[2].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
