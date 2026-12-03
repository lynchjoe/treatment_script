"""Derived table for the method-comparison figure: onset of a breath and loop positions, three methods.

Experiment 2 (simulated breathing, 15 Nov 2026). Writes `derived/method_comparison.npz` with

  * one ROW per (method, variant, threshold): the per-breath logged 3-D displacement at onset
    detection and the per-breath delay after the logged departure, their 25th / 50th / 75th
    percentiles over breaths, the number of breaths detected and the number detected before the
    departure ("early", kept in the statistics as negative delays), and the medians under the
    alternative timing assumption;
  * one REGION entry per (method, variant, k): loop positions of 32 found on more than 90 % of
    breaths and the worst-region false-positive fraction (key `reg_false_frac`).

One time reference for all three methods: the logged departure of a breath (`departure_index`), the
last time before the breath that the logged 3-D distance from that rest's own median position rises
through `DEPART_MM`. The rest runs from the previous breath's return under `BREATH_MM` (or the start
of the motion phase) to this breath's rise over it, without its first `REST_SKIP_S`. The earlier
rule measured the distance from home instead; on 7 of 30 array-run breaths the arm rested more than
`DEPART_MM` from home, so that rule put the departure on the previous breath's return
(`method_comparison_departure_check.md`). It is kept behind the environment variable
`VPETS_PAPER_OLD_DEPARTURE=1`, which writes `derived/method_comparison_old_departure.npz` instead.
The displacement at detection is stored both from home (`disp_*`, drawn) and from the rest position
(`disp_rest_*`). Breaths in `UNREPAIRED` keep a departure far from their rise under the default
rule; rows are also stored without them (`*_excl`).

VPETS: `onset_vpets.exp2_onsets` re-run per breath (it only returns percentiles): home reference =
blind medoid of the other run, threshold = floor mean + k SD, detection = first `N_CONSEC`
consecutive pulses over threshold, searched from `SEARCH_S` before the departure. Both test
directions pooled. Central pulse-to-arm clock lag `LAGS_S[1]`; alternatives `LAGS_S[0]`, `LAGS_S[2]`.
Departure and detection are pulse indices, so delays are multiples of the 10 ms pulse period.

Speckle: layout `SPECKLE_LAYOUT`, both runs pooled, same lags, scored as `speckle_compare.exp2_config`
does (track re-zeroed `SEARCH_S` before each departure, first `N_CONSEC` consecutive pulses over k
noise units), with the departure of `departure_index`. Its region entries are computed by
`speckle_compare.exp2_config` itself with that re-zero (under the old rule they equal the columns of
`speckle_compare.csv`).

Edge tracker: `edge_tracker.onset_delays` itself: per planned breath, the first video frame between
the planned inhale start and the start of the following dwell at which |dz_i| > k x rest noise (>=
for the 1 mm gate), and the logged 3-D displacement at that frame; k = `EDGE_K` (3, 5 and 10, the
last being the k of the VPETS respiration threshold, so that all three methods have a row at one k).
A breath with no such frame is counted in `n_breath` and not in `n_detected`. Only the time reference differs:
the delay is taken from the logged departure (125-per-second arm log of the filmed run) instead of
the planned inhale start. Central estimate: "shape" alignment of the video on the arm clock
(`t_arm_shape_s` of the aligned track table); alternative: first-motion alignment (`t_arm_s`).

Edge variants (`EDGE_VARIANTS`): the interface threshold T. T = 0.5 is the existing track; T = 0.25
is tracked here from the scanner recording with the same ROI, the same two alignments and the same
rest frames, its rest noise recomputed, and its 32-region study run with
`edge_region_study.region_rows`. The new track is kept in `derived/method_comparison_edge_track.csv`
and reused when that file exists (delete it to re-track).

Zero of the edge track. Every edge variant is scored on dz_i measured from its mean over the rest
frames, the same "rest mean + k SD" rule as the other thresholds (the rest frames come from the arm
log). As published, dz_i is measured from the first image; at T = 0.25 that image lies 0.144 mm
from the level the track then holds at rest, more than 3 rest-noise SD, so the 3 SD criterion is
already met at rest. The as-published scoring is stored too, under the variant name with
`PUBLISHED_SUFFIX` appended, for the alternative figure. The region study does not depend on the
zero and is stored once per threshold.

`row_variant` / `reg_variant` name the variant ("" where a method has only one).

    ~/.venvs/vpets_in_vitro/bin/python derive_method_comparison.py
"""
import csv
import functools
import os
import pathlib
import sys

import numpy as np

import paper_style as ps

sys.path.insert(0, ps.ANALYSIS_DIR)
import edge_region_study as ers      # noqa: E402
import edge_tracker as et            # noqa: E402
import onset_vpets as ov                # noqa: E402
import resp_vpets_study as rv           # noqa: E402
import speckle_compare as sc            # noqa: E402

SPECKLE_LAYOUT = (4, 7)                 # -, (sub-apertures, elements per sub-aperture)
N_REGIONS      = 32                     # -, loop positions asked for
K_REGIONS      = (3, 5, 10, 20)         # -, thresholds of the regions panel
FOUND_FRAC     = 0.9                    # -, a position counts if found on more than this share of breaths
EDGE_K         = (3.0, 5.0, 10.0)       # -, edge thresholds k in rest SD (3, 5: edge_tracker.ONSET_K_SIGMA; 10: the VPETS respiration threshold)
EDGE_GATE_MM   = 1.0                    # mm, the published gating value (edge_tracker.ONSET_GATE_MM)
EDGE_VARIANTS  = (("T = 0.5", 0.5), ("T = 0.25", 0.25))   # (name, interface threshold T); the first is the existing track
PUBLISHED_SUFFIX = ", as published"                      # variant suffix: dz_i from the first image instead of the rest mean
EDGE_TRACK_CSV = "edge_track_image18_aligned.csv"       # T = 0.5 track, both alignments, rest frames
EDGE_TRACK_OUT = "method_comparison_edge_track.csv"     # tracks of the further variants, in the derived folder
VIDEO_REL      = "exp2/vpets/2026_NOV/15/Image18.wmv"   # scanner recording, relative to the raw root
ARM_REL        = "exp2/15Nov26/exp2_resp-r1-9700ca15_armonly_141834.h5"   # arm log of the filmed run
REST_SKIP_S    = 0.30                   # s, start of each rest left out of its median position
OLD_DEPARTURE  = os.environ.get("VPETS_PAPER_OLD_DEPARTURE", "") == "1"   # departure from the distance to home
TABLE_SUFFIX   = "_old_departure" if OLD_DEPARTURE else ""              # appended to the derived table name
UNREPAIRED     = (("A", 13),)           # (run, 1-based breath) whose departure stays far from its rise
N_MAX          = 30                     # -, per-breath arrays are padded with NaN to this length


def departure_index(t: np.ndarray, dist: np.ndarray, pos: np.ndarray, i_first: list, i_end: list, i_start: int) -> tuple:
    """Logged departure of every breath of one logged series (the one definition used everywhere).

    Default: the first sample after the logged distance from the rest's median position was last
    under `DEPART_MM` before the breath. With `OLD_DEPARTURE`: the same on the distance from home.

    :param t: (n,) s, sample times.
    :param dist: (n,) mm, logged 3-D distance from home.
    :param pos: (n, 3) mm, logged position.
    :param i_first: per breath, index of its first sample over `BREATH_MM`.
    :param i_end: per breath, index of the first sample after it.
    :param i_start: index where the first rest starts.
    :returns: (i_dep (n_breath,) int, rest_pos (n_breath, 3) mm, median logged position over each rest).
    """
    i_dep, rest_pos = np.zeros(len(i_first), int), np.zeros((len(i_first), 3))
    for b, i_b in enumerate(i_first):
        i_r = i_end[b - 1] if b else i_start
        rest = np.arange(i_r, i_b)[t[i_r:i_b] >= t[i_r] + REST_SKIP_S]
        rest_pos[b] = np.median(pos[rest], axis=0)
        d = dist[:i_b] if OLD_DEPARTURE else np.linalg.norm(pos[:i_b] - rest_pos[b], axis=1)   # (i_b,)
        i_dep[b] = int(np.flatnonzero(d < ov.DEPART_MM)[-1]) + 1
    return i_dep, rest_pos


def run_departures(r: dict, motion_only: bool = False) -> tuple:
    """Departures of one array run.

    :param r: run dict of `resp_vpets_study.load`.
    :param motion_only: True indexes the motion-phase pulses only (as the speckle tracks do).
    :returns: (i_dep (n_breath,), rest_pos (n_breath, 3) mm, i_first (n_breath,)) on the chosen indexing.
    """
    m = r["phase"] == 1 if motion_only else np.ones(len(r["t"]), bool)
    breath = r["breath"][m]
    idx = [np.flatnonzero(breath == b) for b in range(breath.max() + 1)]
    i_start = 0 if motion_only else int(np.flatnonzero(r["phase"] == 1)[0])
    i_first = [int(i[0]) for i in idx]
    i_dep, rest_pos = departure_index(r["t"][m], r["dist_mm"][m], r["pos_mm"][m], i_first, [int(i[-1]) + 1 for i in idx], i_start)
    return i_dep, rest_pos, np.array(i_first)


def relative_tracks(z, c: int, r: dict) -> tuple:
    """`speckle_compare.relative_tracks` with the departure of `departure_index`.

    :param z: track file of the run.
    :param c: layout index.
    :param r: run dict of `resp_vpets_study.load`.
    :returns: (rel_mm (n_motion, 3), i_dep per breath, i_zero per breath, motion-pulse views of dist, u, breath, t).
    """
    m = r["phase"] == 1
    dist, u, breath, t = r["dist_mm"][m], r["u"][m], r["breath"][m], r["t"][m]
    d = z["motion_d_m"][c] * 1e3                                  # (n_motion, 3)
    i_dep = [int(i) for i in run_departures(r, True)[0]]
    i_zero = [int(np.searchsorted(t, t[i] - ov.SEARCH_S)) for i in i_dep]
    rel = np.full_like(d, np.nan)
    for b in range(len(i_dep)):
        i1 = i_zero[b + 1] if b + 1 < len(i_dep) else len(d)
        rel[i_zero[b]:i1] = d[i_zero[b]:i1] - d[i_zero[b]]
    return rel, i_dep, i_zero, dist, u, breath, t


def new_row() -> dict:
    """Empty per-breath record of one row."""
    return dict(disp=[], disp_rest=[], delay=[], run=[], breath=[], early=0, n=0)


def add_breath(o: dict, run: str, breath: int, disp: float, disp_rest: float, delay_ms: float) -> None:
    """Append one detected breath to a row record.

    :param o: record of `new_row`.
    :param run: "A", "B" or "F" (filmed run).
    :param breath: 1-based breath number within the run.
    :param disp: mm, logged 3-D distance from home at detection.
    :param disp_rest: mm, logged 3-D distance from the rest position at detection.
    :param delay_ms: ms, detection time minus departure time.
    """
    o["disp"].append(float(disp))
    o["disp_rest"].append(float(disp_rest))
    o["delay"].append(float(delay_ms))
    o["run"].append(run)
    o["breath"].append(int(breath))
    o["early"] += int(delay_ms < 0)


def vpets_breaths(lag_s: float) -> dict:
    """Per-breath VPETS onsets for one clock lag, both test directions pooled.

    :param lag_s: pulse-to-arm clock lag, s.
    :returns: {k: row record (`new_row`)}.
    """
    rv.LAG_S = lag_s
    runs, energy, gram = rv.load()
    out = {k: new_row() for k in ov.K_ONSET}
    for ref, test in (("A", "B"), ("B", "A")):
        h = rv.home_study(runs, energy, gram, ref, test)
        r = runs[test]
        i_dep, rest_pos, i_first = run_departures(r)
        for k in ov.K_ONSET:
            over = h["l2"] > h["mu"] + k * h["sd"]                # (n_pls,)
            for b in range(len(i_dep)):
                # detection as onset_vpets.exp2_onsets
                i0 = int(np.searchsorted(r["t"], r["t"][i_dep[b]] - ov.SEARCH_S))
                i_det = ov.first_run(over, i0, i_first[b] + 200)
                out[k]["n"] += 1
                if i_det >= 0:
                    add_breath(out[k], test, b + 1, r["dist_mm"][i_det], np.linalg.norm(r["pos_mm"][i_det] - rest_pos[b]),
                               1e3 * (r["t"][i_det] - r["t"][i_dep[b]]))
    return out


def speckle_breaths(lag_s: float) -> tuple:
    """Per-breath speckle-tracker onsets for one clock lag, layout `SPECKLE_LAYOUT`, both runs pooled.

    :param lag_s: pulse-to-arm clock lag, s.
    :returns: ({k: row record (`new_row`)}, regions of `speckle_compare.exp2_config` on the same re-zero).
    """
    rv.LAG_S = lag_s
    runs, _, _ = rv.load()
    tracks = {k: np.load(os.path.join(ps.CACHE_DIR, "speckle_tracks_%s.npz" % v), allow_pickle=True) for k, v in sc.EXP2.items()}
    cfg = tracks["A"]["cfg"]                                      # (n_layout, 2)
    c = int(np.flatnonzero((cfg[:, 0] == SPECKLE_LAYOUT[0]) & (cfg[:, 1] == SPECKLE_LAYOUT[1]))[0])
    out = {k: new_row() for k in ov.K_ONSET}
    for run in "AB":
        z, r = tracks[run], runs[run]
        rel, i_dep, i_zero, dist, _, breath, t = relative_tracks(z, c, r)
        pos = r["pos_mm"][r["phase"] == 1]                        # (n_motion, 3)
        rest_pos = run_departures(r, True)[1]
        sig, mag = sc.noise_mm(z, c), np.linalg.norm(rel, axis=1)
        for b in range(len(i_dep)):
            i_b = int(np.flatnonzero(breath == b)[0])
            for k in ov.K_ONSET:
                # detection as speckle_compare.exp2_config
                i_det = ov.first_run(mag > k * sig, i_zero[b], i_b + 200)
                out[k]["n"] += 1
                if i_det >= 0:
                    add_breath(out[k], run, b + 1, dist[i_det], np.linalg.norm(pos[i_det] - rest_pos[b]), 1e3 * (t[i_det] - t[i_dep[b]]))
    # regions: exp2_config with its relative track replaced by the one above
    keep, sc.relative_tracks = sc.relative_tracks, relative_tracks
    try:
        regions = sc.exp2_config(c, tracks, runs)["regions"]
    finally:
        sc.relative_tracks = keep
    return out, regions


def track_edge(threshold: float) -> np.ndarray:
    """Interface displacement per video frame from `edge_tracker.track` at one threshold T.

    `edge_tracker.track` calls `interface_position` with its default threshold, so the module-level
    name is replaced by a version with the requested threshold for the duration of the call.

    :param threshold: T, fraction of the normalised ROI signal.
    :returns: dz_i (n_frame,) mm, NaN where no crossing was found.
    """
    orig = et.interface_position
    et.interface_position = functools.partial(orig, threshold=threshold)
    try:
        trk = et.track(pathlib.Path(ps.RAW_DIR) / VIDEO_REL)
    finally:
        et.interface_position = orig
    print("edge T = %g: %d frames, %d tracking failures, %d jumps >= %g mm, dz_i %.3f .. %.3f mm" % (
        threshold, len(trk["dz_i_mm"]), trk["fail"].sum(), trk["jump_xi"].sum(), et.XI_JUMP_MM,
        np.nanmin(trk["dz_i_mm"]), np.nanmax(trk["dz_i_mm"])))
    return trk["dz_i_mm"]


def load_edge() -> dict:
    """Edge tracks of every variant on the two time alignments, with the arm log of that run.

    The T = 0.5 track, both alignments and the rest frames come from the aligned track table; other
    thresholds are tracked here on the same frames and written to `EDGE_TRACK_OUT` (reused if
    present). Rest noise is the SD of dz_i over the same rest frames for every variant. Each
    threshold appears twice: under its name with dz_i measured from its rest mean, and with
    `PUBLISHED_SUFFIX` with dz_i measured from the first image.

    :returns: dict with arm (`edge_tracker.load_arm`), t_first and t_shape (n_frame,) s on the arm
        trajectory clock, in_rest (n_frame,) bool, dz {variant: (n_frame,) mm}, and per variant the
        SD (sigma) and mean (rest_mean) of dz_i over the rest frames, mm.
    """
    rows = list(csv.DictReader(open(os.path.join(ps.ANALYSIS_DIR, EDGE_TRACK_CSV))))
    in_rest = np.array([x["in_rest"] == "1" for x in rows])
    dz = {EDGE_VARIANTS[0][0]: np.array([float(x["dz_i_mm"]) for x in rows])}
    extra = [(name, thr) for name, thr in EDGE_VARIANTS[1:]]
    path = ps.derived(EDGE_TRACK_OUT)
    if extra and os.path.exists(path):
        tab = np.genfromtxt(path, delimiter=",", names=True)
        for j, (name, thr) in enumerate(extra):
            dz[name] = tab["dz_i_mm_T%g" % thr if len(extra) > 1 else tab.dtype.names[1]]
    elif extra:
        for name, thr in extra:
            dz[name] = track_edge(thr)
            assert len(dz[name]) == len(rows)
        np.savetxt(path, np.column_stack([np.arange(len(rows))] + [dz[name] for name, _ in extra]), delimiter=",", comments="",
                   fmt=["%d"] + ["%.4f"] * len(extra), header=",".join(["frame"] + ["dz_i_mm_T%g" % thr for _, thr in extra]))
    # plain names: zero at the mean over the rest frames; suffixed names: zero at the first image
    raw = dict(dz)
    dz = {name: v - v[in_rest].mean() for name, v in raw.items()}
    dz.update({name + PUBLISHED_SUFFIX: v for name, v in raw.items()})
    return dict(arm=et.load_arm(pathlib.Path(ps.RAW_DIR) / ARM_REL), dz=dz, sigma={k: float(v[in_rest].std()) for k, v in dz.items()},
                in_rest=in_rest, rest_mean={k: float(v[in_rest].mean()) for k, v in dz.items()},
                t_first=np.array([float(x["t_arm_s"]) for x in rows]), t_shape=np.array([float(x["t_arm_shape_s"]) for x in rows]))


def arm_departures(arm: dict) -> tuple:
    """Departure and rest position of every planned breath, from the 125-per-second arm log.

    :param arm: output of `edge_tracker.load_arm`.
    :returns: (t_dep (n_breath,) s on the trajectory clock, rest_pos (n_breath, 3) mm).
    """
    dist = np.linalg.norm(arm["disp_mm"], axis=1)                 # (n_log,)
    i_first, i_end = [], []
    for b in arm["breaths"]:
        i_b = int(np.flatnonzero((arm["t_s"] >= b["start_s"]) & (dist > rv.BREATH_MM))[0])
        i_pk = i_b + int(np.argmax(dist[i_b:int(np.searchsorted(arm["t_s"], b["dwell_start_s"]))]))
        i_first.append(i_b)
        i_end.append(i_pk + int(np.flatnonzero(dist[i_pk:] < rv.BREATH_MM)[0]))
    i_dep, rest_pos = departure_index(arm["t_s"], dist, arm["disp_mm"], i_first, i_end, int(np.searchsorted(arm["t_s"], 0.0)))
    return arm["t_s"][i_dep], rest_pos


def departures(arm: dict) -> np.ndarray:
    """Logged departure of every planned breath of the filmed run (`departure_index`).

    :param arm: output of `edge_tracker.load_arm`.
    :returns: (n_breath,) s on the trajectory clock.
    """
    return arm_departures(arm)[0]


def edge_breaths(e: dict, variant: str, t_frame: np.ndarray) -> dict:
    """Per-breath edge-tracker onsets for one variant and one placement of the video on the arm clock.

    :param e: output of `load_edge`.
    :param variant: key of e["dz"].
    :param t_frame: (n_frame,) s, arm-clock time of every video frame under the alignment used.
    :returns: {label: row record (`new_row`) plus pre, rest_over} for "<k> SD" per k of `EDGE_K` and "1 mm gate";
        pre = breaths already past the level at the last frame before the planned start,
        rest_over = rest frames past the level.
    """
    arm, dz, sig = e["arm"], e["dz"][variant], e["sigma"][variant]
    t_dep, rest_pos = arm_departures(arm)                         # (n_breath,), (n_breath, 3)
    t_start = np.array([b["start_s"] for b in arm["breaths"]])
    seen = np.array([t_frame[0] <= b["start_s"] and t_frame[-1] >= b["end_inhale_s"] for b in arm["breaths"]])
    out = {}
    for name, level, inc in [("%.0f SD" % k, k * sig, False) for k in EDGE_K] + [("1 mm gate", EDGE_GATE_MM, True)]:
        d = et.onset_delays(t_frame, dz, arm, level, inc)
        o = new_row()
        o["n"] = int(seen.sum())
        for b in np.flatnonzero(np.isfinite(d["delay_s"])):
            add_breath(o, "F", b + 1, d["disp3d_mm"][b], np.linalg.norm(d["xyz_mm"][b] - rest_pos[b]), 1e3 * (t_start[b] + d["delay_s"][b] - t_dep[b]))
        a = np.abs(np.nan_to_num(dz))
        o.update(pre=int(d["pre"].sum()), rest_over=int(((a >= level) if inc else (a > level))[e["in_rest"]].sum()))
        out[name] = o
    return out


def edge_regions(e: dict, variant: str) -> list:
    """Region study of `edge_region_study.region_rows` on one variant's track, both parities.

    :param e: output of `load_edge`.
    :param variant: key of e["dz"].
    :returns: rows as dicts, same fields as `edge_regions.csv`.
    """
    t, dz = e["t_shape"], e["dz"][variant]
    pos = et.arm_at(e["arm"], t)                                  # (n_frame, 3) mm
    ok = np.isfinite(pos).all(1) & np.isfinite(dz)
    r = dict(t=t[ok], dz_mm=dz[ok], pos_mm=pos[ok], dist_mm=np.linalg.norm(pos[ok], axis=1), phase=np.ones(ok.sum(), int))
    r["u"], r["breath"] = rv.progress(r)
    # region_rows reads the rest noise from its module
    keep, ers.REST_STD_MM = ers.REST_STD_MM, e["sigma"][variant]
    try:
        rows = ers.region_rows(r, 0) + ers.region_rows(r, 1)
    finally:
        ers.REST_STD_MM = keep
    return rows


def region_counts(rows: list, group: str) -> dict:
    """Positions found and worst false-positive fraction per k from a per-region table.

    :param rows: rows of `resp_vpets_regions.csv` or of an `edge_regions.csv`-style table.
    :param group: column that separates the two reference / test splits ("ref" or "ref_parity").
    :returns: {k: (mean count, min count, max count, worst false fraction)}.
    """
    rows = [x for x in rows if int(x["n_regions"]) == N_REGIONS]
    out = {}
    for k in K_REGIONS:
        rk = [x for x in rows if int(x["k"]) == k]
        cnt = [sum(float(x["found"]) > FOUND_FRAC * float(x["passes"]) for x in rk_g) for g in sorted({str(x[group]) for x in rk}) for rk_g in [[x for x in rk if str(x[group]) == g]]]
        out[k] = (float(np.mean(cnt)), min(cnt), max(cnt), max(float(x["false_frac"]) for x in rk))
    return out


def speckle_regions(regions: dict) -> dict:
    """Same as `region_counts` for the speckle layout, as `speckle_compare.main` counts them.

    :param regions: the "regions" entry of `speckle_compare.exp2_config`.
    :returns: {k: (mean count, min count, max count, worst false fraction)}.
    """
    out = {}
    for k in K_REGIONS:
        n_reg = np.array([f > FOUND_FRAC * n for f, n, _ in regions[k]]).reshape(2, sc.N_SHOW).sum(1)   # (2,)
        out[k] = (float(n_reg.mean()), int(n_reg.min()), int(n_reg.max()), float(max(x[2] for x in regions[k])))
    return out


def without(o: dict, skip: tuple) -> dict:
    """Row record with some breaths left out.

    :param o: record of `new_row`.
    :param skip: (run, breath) pairs to drop.
    :returns: dict(disp, disp_rest, delay lists, early, touched = number of breaths dropped).
    """
    keep = [i for i in range(len(o["disp"])) if (o["run"][i], o["breath"][i]) not in skip]
    out = {key: [o[key][i] for i in keep] for key in ("disp", "disp_rest", "delay")}
    out.update(early=int(sum(x < 0 for x in out["delay"])), touched=len(o["disp"]) - len(keep))
    return out


def pad(x: list, fill=np.nan) -> np.ndarray:
    """Per-breath values padded to `N_MAX` (NaN, or `fill`)."""
    out = np.full(N_MAX, fill)
    out[:len(x)] = x
    return out


def main() -> None:
    rv.CACHE_DIR = sc.CACHE_DIR = ps.CACHE_DIR
    rows = []                                                     # (method, variant, label, k, central, alt list, alt names)
    lags = ov.LAGS_S
    alt_lag = ["lag %+.0f ms" % (1e3 * lags[0]), "lag %+.0f ms" % (1e3 * lags[2])]
    v = [vpets_breaths(lag) for lag in lags]
    for k in ov.K_ONSET:
        rows.append(("VPETS", "", "%d SD" % k, k, v[1][k], [v[0][k], v[2][k]], alt_lag))
    e = load_edge()
    for name in e["dz"]:
        print("edge %s: rest-noise SD %.4f mm, mean over the %d rest frames %+.4f mm" % (name, e["sigma"][name], e["in_rest"].sum(), e["rest_mean"][name]))
        cen, alt = edge_breaths(e, name, e["t_shape"]), edge_breaths(e, name, e["t_first"])
        for lab in cen:
            k = float(lab.split()[0]) if "SD" in lab else np.nan
            rows.append(("Edge", name, lab, k, cen[lab], [alt[lab], None], ["first-motion alignment", ""]))
    s, s_regions = zip(*[speckle_breaths(lag) for lag in lags])
    for k in ov.K_ONSET:
        rows.append(("Speckle", "%dx%d" % SPECKLE_LAYOUT, "%d noise units" % k, k, s[1][k], [s[0][k], s[2][k]], alt_lag))
    rv.LAG_S = lags[1]

    q = lambda x: np.percentile(x, [25, 50, 75]) if len(x) else np.full(3, np.nan)
    med = lambda o, key: float(np.median(o[key])) if o is not None and len(o[key]) else np.nan
    excl = [without(r[4], UNREPAIRED) for r in rows]
    out = dict(
        row_method=np.array([r[0] for r in rows]), row_variant=np.array([r[1] for r in rows]),
        row_label=np.array([r[2] for r in rows]), row_k=np.array([r[3] for r in rows], float),
        disp_mm=np.stack([pad(r[4]["disp"]) for r in rows]),           # (n_row, N_MAX)
        delay_ms=np.stack([pad(r[4]["delay"]) for r in rows]),         # (n_row, N_MAX)
        disp_q_mm=np.stack([q(r[4]["disp"]) for r in rows]),           # (n_row, 3) 25 / 50 / 75 %
        delay_q_ms=np.stack([q(r[4]["delay"]) for r in rows]),         # (n_row, 3)
        n_breath=np.array([r[4]["n"] for r in rows]), n_detected=np.array([len(r[4]["disp"]) for r in rows]),
        n_early=np.array([r[4]["early"] for r in rows]),
        disp_rest_mm=np.stack([pad(r[4]["disp_rest"]) for r in rows]),      # (n_row, N_MAX), from the rest position
        disp_rest_q_mm=np.stack([q(r[4]["disp_rest"]) for r in rows]),      # (n_row, 3)
        breath_run=np.stack([np.array(r[4]["run"] + [""] * (N_MAX - len(r[4]["run"]))) for r in rows]),   # (n_row, N_MAX) "A", "B", "F"
        breath_no=np.stack([pad(r[4]["breath"], 0).astype(int) for r in rows]),                           # (n_row, N_MAX), 1-based, 0 = none
        disp_q_mm_excl=np.stack([q(x["disp"]) for x in excl]), disp_rest_q_mm_excl=np.stack([q(x["disp_rest"]) for x in excl]),
        delay_q_ms_excl=np.stack([q(x["delay"]) for x in excl]), n_early_excl=np.array([x["early"] for x in excl]),
        n_excluded=np.array([x["touched"] for x in excl]), unrepaired=np.array(["%s%d" % u for u in UNREPAIRED]),
        departure_rule="distance from home" if OLD_DEPARTURE else "distance from the rest position",
        n_pre=np.array([r[4].get("pre", -1) for r in rows]),           # edge only, -1 elsewhere
        n_rest_over=np.array([r[4].get("rest_over", -1) for r in rows]), n_rest=int(e["in_rest"].sum()),
        edge_variant=np.array(list(e["dz"])), edge_sigma_mm=np.array([e["sigma"][k] for k in e["dz"]]),
        edge_rest_mean_mm=np.array([e["rest_mean"][k] for k in e["dz"]]),
        alt_name=np.array([r[6] for r in rows]),                       # (n_row, 2)
        alt_disp_med_mm=np.array([[med(o, "disp") for o in r[5]] for r in rows]),     # (n_row, 2)
        alt_delay_med_ms=np.array([[med(o, "delay") for o in r[5]] for r in rows]),   # (n_row, 2)
        alt_early=np.array([[o["early"] if o is not None else -1 for o in r[5]] for r in rows]),
        depart_mm=ov.DEPART_MM, n_regions=N_REGIONS)
    table = lambda f: list(csv.DictReader(open(os.path.join(ps.ANALYSIS_DIR, f))))
    reg = [("VPETS", "", region_counts(table("resp_vpets_regions.csv"), "ref"))]
    reg += [("Edge", EDGE_VARIANTS[0][0], region_counts(table("edge_regions.csv"), "ref_parity"))]
    reg += [("Edge", name, region_counts(edge_regions(e, name), "ref_parity")) for name, _ in EDGE_VARIANTS[1:]]
    reg += [("Speckle", "%dx%d" % SPECKLE_LAYOUT, speckle_regions(s_regions[1]))]
    flat = [(m, var, k) + d[k] for m, var, d in reg for k in K_REGIONS]
    out.update(reg_method=np.array([x[0] for x in flat]), reg_variant=np.array([x[1] for x in flat]),
               reg_k=np.array([x[2] for x in flat]), reg_found=np.array([x[3] for x in flat]),
               reg_found_min=np.array([x[4] for x in flat]), reg_found_max=np.array([x[5] for x in flat]),
               reg_false_frac=np.array([x[6] for x in flat]))
    np.savez(ps.derived("method_comparison%s.npz" % TABLE_SUFFIX), **out)

    print("departure rule: %s" % out["departure_rule"])
    print("row | n det / n, early | displacement from home mm 25/50/75 | from rest mm 25/50/75 | delay ms 25/50/75 | alt: disp median, delay median, early")
    for i, r in enumerate(rows):
        print("%-8s %-22s %-15s | %2d/%2d %2d | %.3f / %.3f / %.3f | %.3f / %.3f / %.3f | %+5.0f / %+5.0f / %+5.0f | " % (
            r[0], r[1], r[2], out["n_detected"][i], out["n_breath"][i], out["n_early"][i], *out["disp_q_mm"][i], *out["disp_rest_q_mm"][i], *out["delay_q_ms"][i])
            + ("pre %d, rest frames over %d/%d | " % (out["n_pre"][i], out["n_rest_over"][i], out["n_rest"]) if r[0] == "Edge" else "")
            + "; ".join("%s: %.3f mm, %+.0f ms, %d early" % (out["alt_name"][i, j], out["alt_disp_med_mm"][i, j], out["alt_delay_med_ms"][i, j],
                                                           out["alt_early"][i, j]) for j in range(2) if out["alt_name"][i, j]))
    print("without %s (rows it touches): row | displacement from home | from rest | delay | early / n" % ", ".join(out["unrepaired"]))
    for i, r in enumerate(rows):
        if out["n_excluded"][i]:
            print("%-8s %-22s %-15s | %.3f / %.3f / %.3f | %.3f / %.3f / %.3f | %+5.0f / %+5.0f / %+5.0f | %d / %d" % (
                r[0], r[1], r[2], *out["disp_q_mm_excl"][i], *out["disp_rest_q_mm_excl"][i], *out["delay_q_ms_excl"][i],
                out["n_early_excl"][i], out["n_detected"][i] - out["n_excluded"][i]))
    print("regions: method variant k | found mean (min-max) of %d | worst false positive %%" % N_REGIONS)
    for x in flat:
        print("%-8s %-10s %2d | %4.1f (%d-%d) | %.4g" % (x[0], x[1], x[2], x[3], x[4], x[5], 100 * x[6]))


if __name__ == "__main__":
    main()
