"""S4: the K VPETS references of one site, chosen offline from its S3 reference run (DESIGN.md S4).

Input is a raw run file laid out as exp2 ``--no-speckle`` (common/runfile.py): the breathing phase
(role "test") is "the recording"; a still phase at home (role "reference", exp2 REF_STILL_S), if
present, is used only for the comparison threshold of D9. Steps, all on the interrogation event:

1. Rest reference (D1.1): medoid of the whole recording (vpets.make_reference, evenly subsampled
   above vpets.REF_MAX_PULSES); its distances split by ``two_cluster_split`` (exact 1-D 2-means,
   i.e. Otsu without histogram bins, on log10 distance); the low cluster is a first dwell set,
   and the rest reference is RE-TAKEN as the medoid of that dwell set (the whole-recording
   medoid is pulled toward the motion: 0.09 mm off rest in the synthetic test).
2. Rest threshold (D9): distances to the re-taken medoid, split once more the same way; the low
   cluster is the dwell set (refused under MIN_DWELL_FRAC of the recording); threshold = mean + k_thr std over it (vpets.noise_floor_threshold). The still
   set's own noise-floor threshold is computed for comparison only.
3. In motion = distance to rest above the rest threshold (D1.2).
4. Excursions (D8): runs of consecutive in-motion pulses; runs separated by less than
   GAP_MERGE_S are merged, excursions shorter than MIN_EXCURSION_S are dropped, and so is an
   excursion touching the first or last pulse of the recording (its phase would be wrong).
   Each in-motion pulse of a kept excursion gets phase (t - t_start) / (t_end - t_start),
   t_start / t_end = its first / last in-motion pulse; pulses in a merged gap get none.
5. K-1 equal phase bins on [0, 1], pooled over excursions; each bin's medoid is a reference,
   threshold = mean + k_thr std of the bin's distances to it (noise-floor rule). A bin with fewer
   than MIN_BIN_PULSES members is REFUSED (ValueError naming every short bin) rather than
   merged: merging would silently change K and the equal-phase layout the targets depend on;
   lower K or record more breaths instead.
6. I3 file (DESIGN.md 9): slot 0 = rest, slots 1..K-1 = bins in phase order; ``phase`` is each
   medoid pulse's own excursion phase (``bin_centre`` also stored) and target_A_m is the I1
   targets file at that phase (D1.4), home_A_m for rest (NaN without a targets file).

Distance units. Everything here is vpets.sq_distance: the exact sum over stored channels and
samples of the squared int16 difference (squared L2, counts^2, not its root). The boards' live
score is the same quantity: ch op 6 returns per channel the int64 sum of squared differences cast
to float32, board op 0 sums a board's channels in float32 into f[8] (array_io.board_norms), and
the host adds the boards' f[8] (array_io.live_score). They agree to float32 rounding (~1e-7
relative; ``board_score_check``), so the thresholds written here need no conversion, PROVIDED the
boards sum exactly the channels stored in the run file over the same receive window; that is
what ``hw_checkout.py live_check`` (vpets_in_vitro_2026) measures on hardware, and it is the
check to rerun if the S3 run stored a channel subset. The K-slot (multi-reference) return
layout is unconfirmed on hardware (DESIGN.md 8); each slot is assumed to return this same sum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

from common import vpets as V
from common.array_io import ChannelMap

EVENT               = "interrogation"                 # the VPETS pulse; other events ignored
K_DEFAULT           = 8                               # references incl. rest (D1)
K_MAX               = 10                              # each board returns 10 values per pulse (D1; treat.py refuses more)

GAP_MERGE_S         = 0.25                            # s, in-motion runs closer than this are one excursion
MIN_EXCURSION_S     = 0.5                             # s, shorter excursions are dropped (noise spikes)
MIN_BIN_PULSES      = 10                              # members a phase bin needs, else refused
MIN_DWELL_FRAC      = 0.2                             # fraction of the recording the dwell set needs, else refused
TARGETS_PHASE_TOL   = 1e-6                            # I1 phase grid must reach 0 and 1 within this
TARGETS_SCHEMA      = "VPETS_motion_comp/targets/1"   # = targets.SCHEMA (not imported: targets pulls in pigMotion I/O)

# Debounce defaults are sized to D10's path: 4 s breaths, 40 % dwell -> ~1.6 s dwell, ~2.4 s
# excursion. A merged gap must stay well under the dwell, a dropped excursion well under 2.4 s.


@dataclass
class RestSplit:
    """Rest reference and its D9 threshold.

    :ivar ref: the rest reference, medoid of the first dwell set (vpets.Reference)
    :ivar d: distance of every pulse to ref.wf, (n,) counts^2
    :ivar dwell: dwell set (low cluster of d, medoid excluded), (n,) bool
    :ivar split: boundary of the two clusters of d, counts^2
    :ivar threshold: mean + k_thr std of d[dwell], counts^2
    :ivar first_index: the whole-recording medoid the first split was made from
    :ivar first_split: boundary of that first split, counts^2
    """
    ref: V.Reference
    d: np.ndarray
    dwell: np.ndarray
    split: float
    threshold: float
    first_index: int = -1
    first_split: float = np.nan


@dataclass
class Excursions:
    """D8 excursions of one recording.

    :ivar start: first in-motion pulse of each kept excursion, (n_exc,)
    :ivar end: last in-motion pulse of each kept excursion, (n_exc,) inclusive
    :ivar phase: normalised excursion phase of each pulse, (n,); NaN = not a binned pulse
    :ivar n_merged: gaps merged
    :ivar n_short: excursions dropped as shorter than min_excursion_s
    :ivar n_truncated: excursions dropped as touching the start or end of the recording
    """
    start: np.ndarray
    end: np.ndarray
    phase: np.ndarray
    n_merged: int = 0
    n_short: int = 0
    n_truncated: int = 0


@dataclass
class ReferenceSet:
    """The K references of one site, in slot order (0 = rest).

    :ivar wf: reference records, (K, n_ch, n_samples) int16
    :ivar threshold: (K,) counts^2
    :ivar phase: excursion phase of each reference's medoid pulse, (K,); NaN for rest (targets use it, D1.4)
    :ivar bin_centre: centre of each reference's phase bin, (K,); NaN for rest
    :ivar is_rest: (K,) bool, True at slot 0 only
    :ivar source_index: pulse of the recording each reference is, (K,)
    :ivar n_members: pulses in each reference set (rest: dwell set), (K,)
    :ivar bin_edges: (K,) phase edges of the K-1 bins
    :ivar k_thr: threshold multiplier
    :ivar rest: rest split
    :ivar excursions: D8 excursions
    :ivar in_motion: (n,) bool
    :ivar t_s: pulse times, (n,) s
    :ivar rest_threshold_still: noise-floor threshold of the still set at home, NaN if none
    :ivar settings: debounce and bin settings used
    """
    wf: np.ndarray
    threshold: np.ndarray
    phase: np.ndarray
    bin_centre: np.ndarray
    is_rest: np.ndarray
    source_index: np.ndarray
    n_members: np.ndarray
    bin_edges: np.ndarray
    k_thr: float
    rest: RestSplit
    excursions: Excursions
    in_motion: np.ndarray
    t_s: np.ndarray
    rest_threshold_still: float = np.nan
    settings: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        """:returns: number of references, rest included
        :rtype: int
        """
        return int(len(self.wf))


# ---- rest (D1.1, D9) --------------------------------------------------------------------
def two_cluster_split(d: np.ndarray) -> tuple[np.ndarray, float]:
    """Split distances into a low and a high cluster: exact 1-D 2-means on log10(d).

    2-means in 1-D is Otsu's criterion; it is solved exactly over every split of the sorted
    values (no histogram bins, no initialisation), so the result is deterministic. Log scale
    (DESIGN.md D9 additions) because the dwell cluster is compact (noise only) while motion
    distances span decades: on a linear scale the long upper tail pulls the split up into the
    motion, and a linear split admitted pulses 0.56 mm off rest into the dwell set. Distances
    <= 0 (identical records) go to the low cluster.

    :param d: distances, (m,) counts^2, m >= 2
    :type d: ndarray
    :returns: (low, split): low-cluster mask (m,) bool, and the boundary (geometric mean of the
        largest low and smallest high value), counts^2
    :rtype: tuple
    """
    d = np.asarray(d, float)
    pos = d > 0
    if pos.sum() < 2:
        raise ValueError("two_cluster_split needs at least 2 positive distances")
    x = np.sort(np.log10(d[pos]))
    n = len(x)
    c1, c2 = np.cumsum(x), np.cumsum(x ** 2)
    i = np.arange(1, n)                                      # low = x[:i]
    ss_lo = c2[i - 1] - c1[i - 1] ** 2 / i
    ss_hi = (c2[-1] - c2[i - 1]) - (c1[-1] - c1[i - 1]) ** 2 / (n - i)
    j = int(i[np.argmin(ss_lo + ss_hi)])
    split = float(10 ** (0.5 * (x[j - 1] + x[j])))
    return (d <= split) | ~pos, split


def _dwell_split(d: np.ndarray, medoid: int) -> tuple[np.ndarray, float]:
    """Low cluster of ``d`` with the medoid itself excluded, as an (n,) mask, and the boundary."""
    others = np.ones(len(d), bool)
    others[medoid] = False
    low, split = two_cluster_split(d[others])
    dwell = np.zeros(len(d), bool)
    dwell[np.flatnonzero(others)[low]] = True
    return dwell, split


def rest_reference(wfs: np.ndarray, k_thr: float, max_n: int | None = V.REF_MAX_PULSES,
                   min_dwell_frac: float = MIN_DWELL_FRAC) -> RestSplit:
    """Rest reference re-taken inside the dwell set; D9 threshold over the dwell cluster.

    The whole-recording medoid is split first; its low cluster is a first dwell set, whose own
    medoid becomes the rest reference (D1.1: with motion distances saturating, a pulse slightly
    off rest is closer to every motion pulse, so the whole-recording medoid misses rest). The
    distances to it are split once more and the threshold is taken over that dwell set. A dwell
    set under ``min_dwell_frac`` of the recording is refused: the split always returns a low
    cluster, and without a real dwell it is only the closest motion.

    :param wfs: the recording, (n, n_ch, n_samples) int16
    :type wfs: ndarray
    :param k_thr: threshold multiplier
    :type k_thr: float
    :param max_n: medoid subsample limit (vpets.make_reference)
    :type max_n: int or None
    :param min_dwell_frac: smallest dwell set accepted, fraction of the recording's pulses
    :type min_dwell_frac: float
    :returns: rest split
    :rtype: RestSplit
    """
    first = V.make_reference(wfs, max_n=max_n)
    dwell0, split0 = _dwell_split(V.sq_distance(wfs, first.wf), first.index)
    if dwell0.sum() < 3:
        raise ValueError(f"first dwell cluster has {int(dwell0.sum())} pulses; no dwell at rest in this recording? (refused)")
    ref = V.make_reference(wfs, np.flatnonzero(dwell0), max_n=max_n)
    d = V.sq_distance(wfs, ref.wf)                           # (n,)
    dwell, split = _dwell_split(d, ref.index)
    if dwell.sum() < max(2, min_dwell_frac * len(d)):
        raise ValueError(f"dwell cluster has {int(dwell.sum())} of {len(d)} pulses (< {min_dwell_frac:.0%}); "
                         "no dwell at rest in this recording? (refused)")
    return RestSplit(ref, d, dwell, split, float(V.noise_floor_threshold(d[dwell], k_thr)), int(first.index), split0)


def still_threshold(still_wfs: np.ndarray | None, k_thr: float) -> float:
    """Noise-floor threshold of the still set at home (D9, comparison only).

    :param still_wfs: still phase records, (m, n_ch, n_samples) int16, or None
    :type still_wfs: ndarray or None
    :param k_thr: threshold multiplier
    :type k_thr: float
    :returns: mean + k_thr std of the set's distances to its own medoid, counts^2; NaN if no set
    :rtype: float
    """
    if still_wfs is None or len(still_wfs) < 3:
        return np.nan
    r = V.make_reference(still_wfs)
    return float(V.noise_floor_threshold(r.d_set, k_thr))


# ---- excursions and phase (D8) --------------------------------------------------------
def find_excursions(in_motion: np.ndarray, t_s: np.ndarray, gap_merge_s: float = GAP_MERGE_S,
                    min_excursion_s: float = MIN_EXCURSION_S) -> Excursions:
    """Debounced runs of in-motion pulses and each binned pulse's normalised phase.

    :param in_motion: (n,) bool
    :type in_motion: ndarray
    :param t_s: pulse times, (n,) s, increasing
    :type t_s: ndarray
    :param gap_merge_s: runs whose gap (first pulse of the next - last of the previous) is
        below this are merged, s
    :type gap_merge_s: float
    :param min_excursion_s: excursions with t_end - t_start below this are dropped, s
    :type min_excursion_s: float
    :returns: excursions; phase is set on in-motion pulses of kept excursions only
    :rtype: Excursions
    """
    m = np.asarray(in_motion, bool)
    t = np.asarray(t_s, float)
    n = len(m)
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    s, e = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    n_merged = 0
    if len(s):
        keep_s, keep_e = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if t[a] - t[keep_e[-1]] < gap_merge_s:
                keep_e[-1] = b
                n_merged += 1
            else:
                keep_s.append(a)
                keep_e.append(b)
        s, e = np.array(keep_s), np.array(keep_e)
    long_ = (t[e] - t[s]) >= min_excursion_s if len(s) else np.zeros(0, bool)
    inner = (s > 0) & (e < n - 1) if len(s) else np.zeros(0, bool)
    n_short, n_trunc = int(np.sum(~long_)), int(np.sum(long_ & ~inner))
    s, e = s[long_ & inner], e[long_ & inner]
    phase = np.full(n, np.nan)
    for a, b in zip(s, e):
        i = np.arange(a, b + 1)
        i = i[m[i]]
        phase[i] = (t[i] - t[a]) / (t[b] - t[a])
    return Excursions(s.astype(int), e.astype(int), phase, n_merged, n_short, n_trunc)


def phase_bins(phase: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """K-1 equal bins on [0, 1]; phase 1 falls in the last bin.

    :param phase: (n,), NaN = not binned
    :type phase: ndarray
    :param K: references including rest
    :type K: int
    :returns: (edges (K,), bin of each pulse (n,) int, -1 = not binned)
    :rtype: tuple
    """
    edges = np.linspace(0.0, 1.0, K)
    ph = np.asarray(phase, float)
    ok = np.isfinite(ph)
    b = np.full(len(ph), -1, int)
    b[ok] = np.clip(np.searchsorted(edges, ph[ok], side="right") - 1, 0, K - 2)
    return edges, b


# ---- the reference set --------------------------------------------------------------
def select_references(wfs: np.ndarray, t_s: np.ndarray, K: int, k_thr: float, still_wfs: np.ndarray | None = None,
                      gap_merge_s: float = GAP_MERGE_S, min_excursion_s: float = MIN_EXCURSION_S,
                      min_bin_pulses: int = MIN_BIN_PULSES, max_n: int | None = V.REF_MAX_PULSES,
                      k_thr_motion: float | None = None) -> ReferenceSet:
    """Steps 1-5 of the module docstring on one recording.

    ``k_thr_motion`` (home-floor rule for the motion references): each motion reference's threshold is
    (m + k_thr_motion s) x its own energy, m and s the mean and std of the dwell set's distances to the
    rest reference over the rest reference's energy (energy = sum of squared counts). A phase bin's own
    spread is motion, not noise, and puts the threshold above the distance between unrelated waveforms
    (1-2 x energy): measured on the 2026-12-06 site2 run, bin thresholds 1-10 x energy, home floor
    0.034 +- 0.040. Same rule as vpets_in_vitro_2026/analysis_15Nov26/resp_vpets_study.py (l2_to, home_study).

    :param wfs: the recording's interrogation records, (n, n_ch, n_samples) int16
    :type wfs: ndarray
    :param t_s: pulse times, (n,) s
    :type t_s: ndarray
    :param K: references including rest, 2..K_MAX
    :type K: int
    :param k_thr: threshold multiplier (every reference)
    :type k_thr: float
    :param still_wfs: still set at home, (m, n_ch, n_samples) int16, or None
    :type still_wfs: ndarray or None
    :param gap_merge_s: excursion debounce, s
    :type gap_merge_s: float
    :param min_excursion_s: excursion debounce, s
    :type min_excursion_s: float
    :param min_bin_pulses: fewest members a bin may have
    :type min_bin_pulses: int
    :param max_n: medoid subsample limit
    :type max_n: int or None
    :returns: references in slot order
    :rtype: ReferenceSet
    """
    if not 2 <= K <= K_MAX:
        raise ValueError(f"K = {K}: must be 2..{K_MAX} (rest + at least one motion bin, at most {K_MAX} slots)")
    min_bin_pulses = max(int(min_bin_pulses), 3)             # a threshold needs >= 2 distances besides the medoid
    t = np.asarray(t_s, float)
    rest = rest_reference(wfs, k_thr, max_n)
    in_motion = rest.d > rest.threshold                       # (n,)
    exc = find_excursions(in_motion, t, gap_merge_s, min_excursion_s)
    edges, b = phase_bins(exc.phase, K)
    counts = np.bincount(b[b >= 0], minlength=K - 1)
    short = np.flatnonzero(counts < min_bin_pulses)
    if short.size:
        bad = ", ".join(f"bin {j} [{edges[j]:.3f}, {edges[j + 1]:.3f}): {counts[j]}" for j in short)
        raise ValueError(f"K = {K}: {short.size} phase bin(s) under {min_bin_pulses} pulses ({bad}); "
                         f"{len(exc.start)} excursion(s) kept. Lower K or record more breaths "
                         "(bins are refused, not merged)")
    wf = [rest.ref.wf]
    thr, src, n_mem = [rest.threshold], [rest.ref.index], [int(rest.dwell.sum())]
    energy = lambda w: float(np.sum(np.asarray(w, np.float64) ** 2))                     # counts^2
    floor_n = rest.d[rest.dwell] / energy(rest.ref.wf)       # (n_dwell,) dwell distances over the rest reference's energy
    for j in range(K - 1):
        r = V.make_reference(wfs, np.flatnonzero(b == j), max_n=max_n)
        wf.append(r.wf)
        if k_thr_motion is None:
            thr.append(float(V.noise_floor_threshold(r.d_set, k_thr)))
        else:
            thr.append(float(V.noise_floor_threshold(floor_n, k_thr_motion)) * energy(r.wf))
        src.append(r.index)
        n_mem.append(int(counts[j]))
    src = np.asarray(src, int)
    centre = np.concatenate([[np.nan], 0.5 * (edges[:-1] + edges[1:])])
    is_rest = np.zeros(K, bool)
    is_rest[0] = True
    return ReferenceSet(np.stack(wf).astype(np.int16), np.asarray(thr), np.where(is_rest, np.nan, exc.phase[src]),
                        centre, is_rest, src, np.asarray(n_mem), edges, float(k_thr),
                        rest, exc, in_motion, t, still_threshold(still_wfs, k_thr),
                        {"gap_merge_s": float(gap_merge_s), "min_excursion_s": float(min_excursion_s),
                         "min_bin_pulses": int(min_bin_pulses), "max_n": -1 if max_n is None else int(max_n),
                         "k_thr_motion": np.nan if k_thr_motion is None else float(k_thr_motion)})


def board_score_check(refs: ReferenceSet, wfs: np.ndarray, channels: ChannelMap) -> float:
    """Largest relative difference between the boards' emulated live score and sq_distance.

    :param refs: references
    :type refs: ReferenceSet
    :param wfs: records to score, (n, n_ch, n_samples) int16
    :type wfs: ndarray
    :param channels: the stored channels (reg_idx required), common.array_io.ChannelMap
    :type channels: ChannelMap
    :returns: max |board - host| / host over records and references (~1e-7 = same units)
    :rtype: float
    """
    from common import array_io
    worst = 0.0
    for w in refs.wf:
        host = V.sq_distance(wfs, w)
        board = array_io.live_score(array_io.board_norms(wfs, w, channels), np.unique(channels.board))
        ok = host > 0
        worst = max(worst, float(np.max(np.abs(board[ok] - host[ok]) / host[ok])) if ok.any() else 0.0)
    return worst


# ---- I/O ------------------------------------------------------------------------------
def _sha256(path: str, chunk_b: int = 1 << 24) -> str:
    """:param path: file
    :type path: str
    :param chunk_b: read size, bytes
    :type chunk_b: int
    :returns: hex sha256 of the file's bytes
    :rtype: str
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_b), b""):
            h.update(block)
    return h.hexdigest()


def load_reference_run(path: str, phase: str | None = None, still_phase: str | None = None,
                       site: str | None = None) -> dict:
    """Interrogation records and host times of an S3 raw run (waveforms read into memory).

    Refused: a run whose root ``aborted`` is not False (an aborted run, or one written before the
    flag), a run whose params name another site than ``site``, and a phase whose record count
    differs from its pulse-time count. An aborted run is not trimmed into use: its breaths stop
    part way, so its phase bins would not span the excursion the treatment will see.

    :param path: run file
    :type path: str
    :param phase: breathing phase (None = the only raw phase with role "test")
    :type phase: str or None
    :param still_phase: still phase at home (None = the only raw phase with role "reference",
        if any; "" = none)
    :type still_phase: str or None
    :param site: the site the references are for (None: not checked)
    :type site: str or None
    :returns: wfs (n, n_ch, n_samples) int16, t_s (n,) s host perf_counter, still_wfs or None,
        element (n_ch,), events_json, phase, still_phase, run_file (absolute)
    :rtype: dict
    """
    from common import sync
    from common.runfile import RunFile

    def raw(rf, name: str) -> bool:
        g = rf.f["phases"][name]
        return "wfs" in g and EVENT in g["wfs"] and len(g["wfs"][EVENT]) > 0

    with RunFile(path) as rf:
        attrs = rf.f.attrs
        if "aborted" not in attrs or bool(attrs["aborted"]):
            raise ValueError(f"{path}: aborted = {attrs.get('aborted')} ({attrs.get('abort_reason', '')!s}); "
                             "an aborted S3 run is never used for references: rerun S3")
        if site is not None:
            params = json.loads(attrs.get("params", "{}"))
            sites = {v["site"] for v in params.values() if isinstance(v, dict) and "site" in v}       # the stage entries; others name no site
            if sites != {site}:
                raise ValueError(f"{path}: run params name site(s) {sorted(map(str, sites))}, not {site!r}")
        names = rf.phase_names
        if phase is None:
            cand = [n for n in names if rf.phase(n).role == "test" and raw(rf, n)]
            if len(cand) != 1:
                raise ValueError(f"{path}: {len(cand)} raw test phases {cand}; name one with --phase")
            phase = cand[0]
        if still_phase is None:
            cand = [n for n in names if rf.phase(n).role == "reference" and raw(rf, n)]
            still_phase = cand[0] if len(cand) == 1 else ""
        ph = rf.phase(phase)
        k = ph.event_names.index(EVENT)
        wfs = ph.wfs(EVENT)
        t_s = np.asarray(sync.align_phase(rf, phase).for_event(k)[0], float)
        if len(t_s) != len(wfs):
            raise ValueError(f"{path} phase {phase!r}: {len(wfs)} records but {len(t_s)} pulse times")
        still = rf.phase(still_phase).wfs(EVENT) if still_phase else None
        return {"wfs": wfs, "t_s": t_s, "still_wfs": still, "element": rf.channels.element.copy(),
                "events_json": str(ph.g.attrs["events_json"]), "phase": phase, "still_phase": still_phase,
                "run_file": os.path.abspath(path)}


def read_targets(path: str) -> dict:
    """I1 targets file (DESIGN.md 9).

    :param path: <site>_targets.json
    :type path: str
    :returns: phase (n,), target_A_m (n, 3) m, home_A_m (3,) m, path, sha256 (of the file's bytes)
    :rtype: dict
    :raises ValueError: schema other than TARGETS_SCHEMA, or malformed arrays
    """
    with open(path, "rb") as f:
        raw = f.read()
    j = json.loads(raw)
    if j.get("schema") != TARGETS_SCHEMA:
        raise ValueError(f"{path}: schema {j.get('schema')!r}, expected {TARGETS_SCHEMA!r}")
    ph = np.asarray(j["phase"], float)
    tg = np.asarray(j["target_A_m"], float)
    home = np.asarray(j["home_A_m"], float)
    if ph.ndim != 1 or tg.shape != (len(ph), 3) or home.shape != (3,):
        raise ValueError(f"{path}: need phase (n,), target_A_m (n, 3), home_A_m (3,); got {ph.shape}, {tg.shape}, "
                         f"{home.shape}")
    for name, a in (("phase", ph), ("target_A_m", tg), ("home_A_m", home)):
        if not np.isfinite(a).all():
            raise ValueError(f"{path}: {name} has {int(np.sum(~np.isfinite(a)))} non-finite value(s)")
    if np.any(np.diff(ph) <= 0):
        raise ValueError(f"{path}: phase is not strictly increasing")
    if abs(ph[0]) > TARGETS_PHASE_TOL or abs(ph[-1] - 1) > TARGETS_PHASE_TOL:
        raise ValueError(f"{path}: phase spans [{ph[0]:.6g}, {ph[-1]:.6g}], must cover [0, 1]")
    return {"phase": ph, "target_A_m": tg, "home_A_m": home, "path": os.path.abspath(path),
            "sha256": hashlib.sha256(raw).hexdigest()}


def check_targets_link(i3_path: str) -> dict:
    """Read an I3 file's targets back and check they are the bytes it was built from.

    :param i3_path: I3 .npz
    :type i3_path: str
    :returns: read_targets of its targets_file, or {} for an I3 written without targets
    :rtype: dict
    :raises ValueError: targets_file missing, or its sha256 differs from the recorded targets_sha256
    """
    with np.load(i3_path, allow_pickle=False) as d:
        tf = str(d["targets_file"]) if "targets_file" in d else ""
        want = str(d["targets_sha256"]) if "targets_sha256" in d else ""
    if not tf:
        return {}
    if not want:
        raise ValueError(f"{i3_path}: records targets_file {tf} but no targets_sha256 (written before hashing)")
    if not os.path.exists(tf):
        raise ValueError(f"{i3_path}: its targets_file {tf} does not exist")
    tg = read_targets(tf)
    if tg["sha256"] != want:
        raise ValueError(f"{i3_path}: {tf} has changed since the references were built (sha256 differs)")
    return tg


def target_at(targets: dict, phase: float) -> np.ndarray:
    """I1 ``target_at``: linear interpolation, phase clipped to [0, 1].

    :param targets: read_targets output
    :type targets: dict
    :param phase: normalised excursion phase
    :type phase: float
    :returns: target in A, (3,) m
    :rtype: ndarray
    """
    p = float(np.clip(phase, 0.0, 1.0))
    return np.array([np.interp(p, targets["phase"], targets["target_A_m"][:, i]) for i in range(3)])


def default_path(out_dir: str, site: str, K: int, k_thr: float, has_targets: bool = True) -> str:
    """Default I3 path; a file without targets gets "_notargets" so it is never taken for the final one.

    :param out_dir: directory
    :type out_dir: str
    :param site: site name
    :type site: str
    :param K: references
    :type K: int
    :param k_thr: threshold multiplier
    :type k_thr: float
    :param has_targets: an I1 targets file was given
    :type has_targets: bool
    :returns: <out_dir>/<site>_refs_K<KK>_kthr<k_thr>[_notargets].npz
    :rtype: str
    """
    return os.path.join(out_dir, f"{site}_refs_K{K:02d}_kthr{k_thr:g}{'' if has_targets else '_notargets'}.npz")


def write_references(path: str, refs: ReferenceSet, site: str, run_file: str, targets: dict | None = None,
                     element: np.ndarray | None = None, events_json: str = "", save_dir: str = "") -> dict:
    """Write the I3 file whole to a temp name, then link it to ``path``: never replaces an existing
    file, and ``path`` never holds a partial one.

    I3 keys: wf, threshold, phase, is_rest, target_A_m, run_file, K, k_thr, bin_edges,
    rest_threshold_dwell, rest_threshold_still, bin_centre. Extra keys (readers may ignore): site,
    targets_file ("" = none, targets NaN), targets_sha256 (check_targets_link), save_dir, element (stored channel of each wf row), events_json,
    source_index, n_members, rest_split, gap_merge_s, min_excursion_s,
    min_bin_pulses, n_excursions. Every array is plain (np.load needs no pickle).

    :param path: new .npz path
    :type path: str
    :param refs: references
    :type refs: ReferenceSet
    :param site: site name
    :type site: str
    :param run_file: the S3 run file
    :type run_file: str
    :param targets: read_targets output, or None (target_A_m all NaN)
    :type targets: dict or None
    :param element: devIdx of each wf channel row, (n_ch,)
    :type element: ndarray or None
    :param events_json: the run's events (array_io.events_to_json)
    :type events_json: str
    :param save_dir: the writer's resolved SAVE_DIR (recorded)
    :type save_dir: str
    :returns: the arrays written
    :rtype: dict
    """
    if targets is None:
        tg = np.full((refs.K, 3), np.nan)
    else:
        tg = np.stack([targets["home_A_m"] if r else target_at(targets, p) for r, p in zip(refs.is_rest, refs.phase)])
    out = {"wf": refs.wf.astype(np.int16), "threshold": refs.threshold.astype(np.float64),
           "phase": refs.phase.astype(np.float64), "bin_centre": refs.bin_centre.astype(np.float64),
           "is_rest": refs.is_rest.astype(bool), "target_A_m": tg,
           "run_file": np.array(os.path.abspath(run_file)), "K": np.int64(refs.K), "k_thr": np.float64(refs.k_thr),
           "bin_edges": refs.bin_edges.astype(np.float64),
           "rest_threshold_dwell": np.float64(refs.rest.threshold),
           "rest_threshold_still": np.float64(refs.rest_threshold_still),
           "site": np.array(site), "targets_file": np.array("" if targets is None else targets["path"]),
           "targets_sha256": np.array("" if targets is None else targets["sha256"]),
           "save_dir": np.array(save_dir),
           "element": np.asarray(element if element is not None else np.full(refs.wf.shape[1], -1), np.int64),
           "events_json": np.array(events_json), "source_index": refs.source_index.astype(np.int64),
           "n_members": refs.n_members.astype(np.int64),
           "rest_split": np.float64(refs.rest.split), "gap_merge_s": np.float64(refs.settings["gap_merge_s"]),
           "k_thr_motion": np.float64(refs.settings.get("k_thr_motion", np.nan)),
           "min_excursion_s": np.float64(refs.settings["min_excursion_s"]),
           "min_bin_pulses": np.int64(refs.settings["min_bin_pulses"]),
           "n_excursions": np.int64(len(refs.excursions.start))}
    _write_linked(path, lambda f: np.savez(f, **out))
    return out


def _write_linked(path: str, write) -> None:
    """Write through ``write(fileobj)`` to a temp name next to ``path``, then common/runfile.py
    link_into_place.

    :param path: final name; FileExistsError if it exists (never replaced)
    :type path: str
    :param write: callable taking a binary file object
    :type write: callable
    """
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "xb") as f:
            write(f)
        from common import runfile
        runfile.link_into_place(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---- diagnostics ----------------------------------------------------------------------
def diagnostic_figure(refs: ReferenceSet) -> plt.Figure:
    """Distance to rest over time, phase histogram with bin edges, reference overlap matrix.

    The matrix is log10(d(ref j, ref i) / threshold_i): row i, column j below 0 means reference
    j's record already matches slot i, i.e. the two references overlap.

    :param refs: references
    :type refs: ReferenceSet
    :returns: figure (not shown)
    :rtype: matplotlib.figure.Figure
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax0 = fig.add_subplot(gs[0, :])
    t = refs.t_s - refs.t_s[0]
    d = np.maximum(refs.rest.d, 1.0)
    ax0.semilogy(t[~refs.in_motion], d[~refs.in_motion], ".", ms=3, color="tab:blue", label="at rest")
    ax0.semilogy(t[refs.in_motion], d[refs.in_motion], ".", ms=3, color="tab:red", label="in motion")
    ax0.axhline(refs.rest.threshold, color="k", lw=1, label="rest threshold (dwell)")
    if np.isfinite(refs.rest_threshold_still):
        ax0.axhline(refs.rest_threshold_still, color="k", ls="--", lw=1, label="still-set threshold")
    for a, b in zip(refs.excursions.start, refs.excursions.end):
        ax0.axvspan(t[a], t[b], color="tab:orange", alpha=0.2, lw=0)
    ax0.plot(t[refs.source_index], d[refs.source_index], "k*", ms=10, label="references")
    pos = refs.rest.d[refs.rest.d > 0]
    if pos.size:
        ax0.set_ylim(bottom=0.3 * pos.min())                  # the rest medoid's own 0 sits at the bottom edge
    ax0.set_xlabel("time (s)")
    ax0.set_ylabel("distance to rest (counts$^2$)")
    ax0.legend(fontsize=9, loc="upper right")

    ax1 = fig.add_subplot(gs[1, 0])
    ph = refs.excursions.phase[np.isfinite(refs.excursions.phase)]
    ax1.hist(ph, bins=50, range=(0, 1), color="tab:gray")
    for e in refs.bin_edges:
        ax1.axvline(e, color="tab:red", lw=1.5, zorder=3)
    ax1.set_xlabel(f"excursion phase ({len(refs.excursions.start)} excursions)")
    ax1.set_ylabel("in-motion pulses")

    ax2 = fig.add_subplot(gs[1, 1])
    D = V.distance_matrix(refs.wf)                            # (K, K)
    R = np.log10(np.maximum(D, 1.0) / refs.threshold[:, None])
    np.fill_diagonal(R, np.nan)
    lim = float(np.nanmax(np.abs(R))) if np.isfinite(R).any() else 1.0
    im = ax2.imshow(R, cmap="RdBu", vmin=-lim, vmax=lim)
    labels = ["rest"] + [f"{p:.2f}" for p in refs.phase[1:]]
    ax2.set_xticks(range(refs.K), labels, rotation=90, fontsize=8)
    ax2.set_yticks(range(refs.K), labels, fontsize=8)
    ax2.set_xlabel("reference j (medoid phase)")
    ax2.set_ylabel("slot i")
    fig.colorbar(im, ax=ax2, label="log10(d(j, i) / threshold$_i$)  (< 0: overlap)")
    fig.tight_layout()
    return fig


def reference_waveforms_figure(refs: ReferenceSet) -> plt.Figure:
    """The K chosen references themselves, one panel per slot: the record as a stacked image
    (stored channel x sample, counts, one symmetric colour scale for all slots), titled with where
    in the breath it was taken (medoid phase and bin centre, pulse index and time), its threshold,
    its members, its distance to the rest reference and to the nearest other reference, the last
    two over its threshold (< 1: that reference already passes this slot). Below, per slot,
    threshold and nearest-other distance on one log axis.

    :param refs: references
    :type refs: ReferenceSet
    :returns: figure (not shown)
    :rtype: matplotlib.figure.Figure
    """
    K = refs.K
    D = V.distance_matrix(refs.wf)                            # (K, K) counts^2
    off = D + np.diag(np.full(K, np.inf))
    near = off.min(axis=1)                                     # (K,) counts^2
    lim = float(np.percentile(np.abs(refs.wf), 99.5)) or 1.0
    ncol = int(np.ceil(K / 2))
    fig = plt.figure(figsize=(4 * ncol, 10))
    gs = fig.add_gridspec(3, ncol, height_ratios=[1, 1, 0.8])
    t = refs.t_s - refs.t_s[0]
    for k in range(K):
        ax = fig.add_subplot(gs[k // ncol, k % ncol])
        im = ax.imshow(refs.wf[k], aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim, interpolation="nearest")
        where = "rest" if refs.is_rest[k] else f"phase {refs.phase[k]:.3f} (bin {refs.bin_centre[k]:.3f})"
        ax.set_title(f"slot {k}: {where}\npulse {refs.source_index[k]} at {t[refs.source_index[k]]:.2f} s, "
                     f"n {refs.n_members[k]}\nthr {refs.threshold[k]:.3g}; d_rest/thr {D[k, 0] / refs.threshold[k]:.2f}, "
                     f"d_near/thr {near[k] / refs.threshold[k]:.2f}", fontsize=8)
        ax.set_xlabel("sample", fontsize=8)
        if k % ncol == 0:
            ax.set_ylabel("stored channel", fontsize=8)
    fig.colorbar(im, ax=fig.axes, shrink=0.6, label="counts")
    ax = fig.add_subplot(gs[2, :])
    x = np.arange(K)
    ax.semilogy(x, refs.threshold, "ko-", label="threshold")
    ax.semilogy(x, np.maximum(near, 1.0), "C3s--", label="distance to the nearest other reference")
    ax.semilogy(x, np.maximum(D[:, 0], 1.0), "C0^:", label="distance to rest")
    ax.set_xticks(x, ["rest"] + [f"{p:.2f}" for p in refs.phase[1:]])
    ax.set_xlabel("slot (medoid phase)")
    ax.set_ylabel("counts$^2$")
    ax.legend(fontsize=8)
    return fig


# ---- CLI ------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> str:
    """CLI: read the S3 run, select the references, write the I3 file and its diagnostic PNG.

    :param argv: command line (None = sys.argv[1:])
    :type argv: list of str or None
    :returns: path of the I3 file written
    :rtype: str
    """
    ap = argparse.ArgumentParser(description="S4: K VPETS references from an S3 reference run (writes I3)")
    ap.add_argument("run", help="S3 raw run file (.h5)")
    ap.add_argument("--site", required=True, help="site name (file name and I3 'site')")
    ap.add_argument("--k", type=int, default=K_DEFAULT, help=f"references incl. rest, 2..{K_MAX}")
    ap.add_argument("--k-thr", type=float, required=True, help="threshold = mean + k_thr std (every reference)")
    ap.add_argument("--k-thr-motion", type=float, default=None,
                    help="motion references: threshold = (home floor mean + this x std, over the rest reference's "
                         "energy) x the reference's energy, instead of the phase bin's own spread")
    ap.add_argument("--targets", default=None, help="I1 <site>_targets.json (omit: NaN targets)")
    ap.add_argument("--phase", default=None, help="breathing phase (default: the raw 'test' phase)")
    ap.add_argument("--still-phase", default=None, help="still phase at home (default: the raw 'reference' phase; '' = none)")
    ap.add_argument("--out", default=None, help="I3 path (default <run dir>/<site>_refs_K<K>_kthr<k_thr>[_notargets].npz)")
    ap.add_argument("--gap-merge-s", type=float, default=GAP_MERGE_S)
    ap.add_argument("--min-excursion-s", type=float, default=MIN_EXCURSION_S)
    ap.add_argument("--min-bin-pulses", type=int, default=MIN_BIN_PULSES)
    ap.add_argument("--no-figure", action="store_true", help="do not write the diagnostic PNG nor the references PNG")
    a = ap.parse_args(argv)
    if not 2 <= a.k <= K_MAX:
        ap.error(f"--k {a.k}: must be 2..{K_MAX} (each board returns 10 values per pulse)")

    out = a.out or default_path(os.path.dirname(os.path.abspath(a.run)), a.site, a.k, a.k_thr, a.targets is not None)
    png = os.path.splitext(out)[0] + ".png"
    png_wf = os.path.splitext(out)[0] + "_wfs.png"
    for p in [out] + ([] if a.no_figure else [png, png_wf]):
        if os.path.exists(p):
            raise FileExistsError(f"{p} exists; never overwritten (pass --out)")
    from common import config as C
    print(f"save dir: {C.SAVE_DIR} (VPETS_SETTINGS={os.environ.get('VPETS_SETTINGS') or 'unset: in-file default'})")
    targets = read_targets(a.targets) if a.targets else None
    run = load_reference_run(a.run, a.phase, a.still_phase, site=a.site)
    refs = select_references(run["wfs"], run["t_s"], a.k, a.k_thr, run["still_wfs"], a.gap_merge_s,
                             a.min_excursion_s, a.min_bin_pulses, k_thr_motion=a.k_thr_motion)
    write_references(out, refs, a.site, run["run_file"], targets, run["element"], run["events_json"], C.SAVE_DIR)
    if targets is None:
        print("NO TARGETS FILE: target_A_m is NaN in every slot")
    e = refs.excursions
    print(f"{out}\n  phase {run['phase']!r} ({len(run['wfs'])} pulses), still {run['still_phase'] or 'none'}; "
          f"{len(e.start)} excursions kept ({e.n_merged} gaps merged, {e.n_short} short and "
          f"{e.n_truncated} truncated dropped)")
    print(f"  rest: pulse {refs.source_index[0]}, dwell {refs.n_members[0]} pulses, threshold "
          f"{refs.rest.threshold:.4g} (still set {refs.rest_threshold_still:.4g}) counts^2")
    for k in range(1, refs.K):
        print(f"  slot {k:2d}: phase {refs.phase[k]:.3f} (bin centre {refs.bin_centre[k]:.3f}), "
              f"{refs.n_members[k]} pulses, threshold {refs.threshold[k]:.4g}")
    if not a.no_figure:
        fig = diagnostic_figure(refs)
        _write_linked(png, lambda f: fig.savefig(f, format="png"))
        plt.close(fig)
        fig = reference_waveforms_figure(refs)
        _write_linked(png_wf, lambda f: fig.savefig(f, format="png"))
        plt.close(fig)
        print(f"  figure {png}\n  references {png_wf}")
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
