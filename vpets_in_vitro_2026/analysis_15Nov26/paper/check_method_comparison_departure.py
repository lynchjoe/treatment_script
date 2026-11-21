"""Check of the logged-departure rule behind panels (a) and (b) of the method-comparison figure.

The figure's time reference is the logged departure: the last time before a breath that the logged
3-D distance from home rises through `DEPART_MM`. If the arm rests farther than that from home, the
distance never comes back under the level and the "departure" lands on the previous breath's
return. This script measures how often that happens and what it does to every row.

Per breath (VPETS / speckle: array runs A and B; edge tracker: the filmed arm-only run):

  * rise: the last logged sample under `BREATH_MM` before the breath's peak (the breath boundary);
  * rest: the stretch from the previous breath's return under `BREATH_MM` (or the start of the
    motion phase) to the rise, without its first `REST_SKIP_S`; rest level = median logged 3-D
    distance from home over it, rest position = median logged position over it;
  * old departure: first sample after the distance was last under `DEPART_MM`;
  * robust departure: first sample after the distance was last under rest level + `DEPART_MM`;
  * rest-position departure (a further candidate): first sample after the logged distance from the
    REST POSITION was last under `DEPART_MM`; this removes the rest offset as a vector and keeps
    the level at `DEPART_MM` of real displacement;
  * gap = rise - old departure; a breath is abnormal if the gap exceeds `ABNORMAL_GAP_S`.

Rows are then recomputed four ways: old rule, old rule without the abnormal breaths, robust rule,
rest-position rule.
Everything but the departure is as in `derive_method_comparison.py` (central clock lag, shape
alignment, edge dz_i from its rest mean). For VPETS and speckle the detection search starts
`SEARCH_S` before the departure, and the speckle track is re-zeroed there, so both move with the
departure; the edge detection (first frame after the planned inhale start) does not depend on it.
The displacement at detection is given from home and from the rest position.

Writes `method_comparison_departure_check.md` and `derived/method_comparison_departure.npz`: the
per-row statistics of every rule (suffix `_<rule>`), with the rows of `FIG_RULE` under the
unsuffixed names the figure script reads and the region entries copied from the main table.

    ~/.venvs/vpets_in_vitro/bin/python check_method_comparison_departure.py
"""
import os

import numpy as np

import paper_style as ps
import derive_method_comparison as dm
from derive_method_comparison import et, ov, rv, sc

REST_SKIP_S    = 0.30                   # s, start of each rest left out of the rest level
ABNORMAL_GAP_S = 0.50                   # s, rise - old departure above this marks an abnormal breath
RULES          = ("old", "old_excl", "robust", "rest_pos")
DEP_KEY        = {"old": "i_dep_old", "robust": "i_dep_new", "rest_pos": "i_dep_pos"}
RULE_NAME      = {"old": "old", "old_excl": "old, abnormal excluded", "robust": "robust (rest level + 0.05 mm)",
                  "rest_pos": "0.05 mm from the rest position"}
FIG_RULE       = "rest_pos"             # rule whose rows take the unsuffixed names the figure script reads
OUT_MD         = os.path.join(ps.HERE, "method_comparison_departure_check.md")


def breath_table(t: np.ndarray, dist: np.ndarray, pos: np.ndarray, i_first: list, i_end: list, i_start: int) -> list:
    """Rise, rest level and both departures for every breath of one logged series.

    :param t: (n,) s, sample times.
    :param dist: (n,) mm, logged 3-D distance from home.
    :param pos: (n, 3) mm, logged position.
    :param i_first: per breath, index of its first sample over `BREATH_MM`.
    :param i_end: per breath, index of the first sample after it (back under `BREATH_MM`).
    :param i_start: index where the first rest starts.
    :returns: one dict per breath: i_b, i_dep_old, i_dep_new, i_dep_pos, t_rise, gap_s, gap_new_s,
        gap_pos_s, rest_mm, rest_pos (3,), abnormal.
    """
    out = []
    for b, i_b in enumerate(i_first):
        i_r = i_end[b - 1] if b else i_start
        rest = np.arange(i_r, i_b)[t[i_r:i_b] >= t[i_r] + REST_SKIP_S]
        level = float(np.median(dist[rest]))
        i_old = int(np.flatnonzero(dist[:i_b] < ov.DEPART_MM)[-1]) + 1
        i_new = int(np.flatnonzero(dist[:i_b] < level + ov.DEPART_MM)[-1]) + 1
        rest_pos = np.median(pos[rest], axis=0)                   # (3,)
        i_pos = int(np.flatnonzero(np.linalg.norm(pos[:i_b] - rest_pos, axis=1) < ov.DEPART_MM)[-1]) + 1
        gap = float(t[i_b - 1] - t[i_old])
        out.append(dict(i_b=int(i_b), i_dep_old=i_old, i_dep_new=i_new, i_dep_pos=i_pos, t_rise=float(t[i_b - 1]), gap_s=gap,
                        gap_new_s=float(t[i_b - 1] - t[i_new]), gap_pos_s=float(t[i_b - 1] - t[i_pos]), rest_mm=level, rest_pos=rest_pos,
                        abnormal=gap > ABNORMAL_GAP_S))
    return out


def run_breaths(r: dict, motion_only: bool) -> tuple:
    """Breath table of one array run.

    :param r: run dict of `resp_vpets_study.load`.
    :param motion_only: True indexes the motion-phase pulses only (speckle tracks), False all pulses.
    :returns: (table, t, dist, pos) on the chosen indexing.
    """
    m = r["phase"] == 1 if motion_only else np.ones(len(r["t"]), bool)
    t, dist, pos, breath = r["t"][m], r["dist_mm"][m], r["pos_mm"][m], r["breath"][m]
    idx = [np.flatnonzero(breath == b) for b in range(breath.max() + 1)]
    i_start = 0 if motion_only else int(np.flatnonzero(r["phase"] == 1)[0])
    return breath_table(t, dist, pos, [i[0] for i in idx], [i[-1] + 1 for i in idx], i_start), t, dist, pos


def detections(key: str) -> dict:
    """Per-breath detections of one rule for the VPETS and speckle rows.

    :param key: "i_dep_old", "i_dep_new" or "i_dep_pos", the departure used.
    :returns: {(method, label): list of per-breath dicts (run, breath, det, disp, disp_rest, delay, early)}.
    """
    rv.LAG_S = ov.LAGS_S[1]
    runs, energy, gram = rv.load()
    out = {}
    for ref, test in (("A", "B"), ("B", "A")):
        h = rv.home_study(runs, energy, gram, ref, test)
        tab, t, dist, pos = run_breaths(runs[test], False)
        for k in ov.K_ONSET:
            over = h["l2"] > h["mu"] + k * h["sd"]                # (n_pls,)
            for b, x in enumerate(tab):
                i_dep = x[key]
                i_det = ov.first_run(over, int(np.searchsorted(t, t[i_dep] - ov.SEARCH_S)), x["i_b"] + 200)
                out.setdefault(("VPETS", "%d SD" % k), []).append(dict(
                    run=test, breath=b + 1, det=i_det, dep=i_dep, disp=dist[i_det], disp_rest=np.linalg.norm(pos[i_det] - x["rest_pos"]),
                    delay=1e3 * (t[i_det] - t[i_dep]), early=i_det < i_dep, abnormal=x["abnormal"]))
    tracks = {k: np.load(os.path.join(ps.CACHE_DIR, "speckle_tracks_%s.npz" % v), allow_pickle=True) for k, v in sc.EXP2.items()}
    cfg = tracks["A"]["cfg"]                                      # (n_layout, 2)
    c = int(np.flatnonzero((cfg[:, 0] == dm.SPECKLE_LAYOUT[0]) & (cfg[:, 1] == dm.SPECKLE_LAYOUT[1]))[0])
    for run in "AB":
        tab, t, dist, pos = run_breaths(runs[run], True)
        d = tracks[run]["motion_d_m"][c] * 1e3                    # (n_motion, 3)
        sig = sc.noise_mm(tracks[run], c)
        # relative track exactly as speckle_compare.relative_tracks, re-zeroed SEARCH_S before each departure
        i_zero = [int(np.searchsorted(t, t[x[key]] - ov.SEARCH_S)) for x in tab]
        rel = np.full_like(d, np.nan)
        for b in range(len(tab)):
            i1 = i_zero[b + 1] if b + 1 < len(tab) else len(d)
            rel[i_zero[b]:i1] = d[i_zero[b]:i1] - d[i_zero[b]]
        mag = np.linalg.norm(rel, axis=1)                         # (n_motion,)
        for k in ov.K_ONSET:
            for b, x in enumerate(tab):
                i_det = ov.first_run(mag > k * sig, i_zero[b], x["i_b"] + 200)
                out.setdefault(("Speckle", "%d noise units" % k), []).append(dict(
                    run=run, breath=b + 1, det=i_det, dep=x[key], disp=dist[i_det], disp_rest=np.linalg.norm(pos[i_det] - x["rest_pos"]),
                    delay=1e3 * (t[i_det] - t[x[key]]), early=i_det < x[key], abnormal=x["abnormal"]))
    return out


def edge_detections(e: dict, tab: list, key: str) -> dict:
    """Per-breath edge-tracker detections with the delay taken from one rule's departure.

    :param e: output of `derive_method_comparison.load_edge`.
    :param tab: breath table of the filmed run's arm log (one entry per planned breath).
    :param key: "i_dep_old", "i_dep_new" or "i_dep_pos".
    :returns: {("Edge <variant>", label): list of per-breath dicts}.
    """
    arm, out = e["arm"], {}
    t_start = np.array([b["start_s"] for b in arm["breaths"]])
    for name, _ in dm.EDGE_VARIANTS:
        dz, sig = e["dz"][name], e["sigma"][name]
        for lab, level, inc in [("%.0f SD" % k, k * sig, False) for k in dm.EDGE_K] + [("1 mm gate", dm.EDGE_GATE_MM, True)]:
            d = et.onset_delays(e["t_shape"], dz, arm, level, inc)
            for b in np.flatnonzero(np.isfinite(d["delay_s"])):
                t_det, x = t_start[b] + d["delay_s"][b], tab[b]
                t_dep = arm["t_s"][x[key]]
                out.setdefault(("Edge " + name, lab), []).append(dict(
                    run="filmed", breath=int(b) + 1, det=t_det, dep=x[key], disp=d["disp3d_mm"][b], disp_rest=np.linalg.norm(d["xyz_mm"][b] - x["rest_pos"]),
                    delay=1e3 * (t_det - t_dep), early=t_det < t_dep, abnormal=x["abnormal"]))
    return out


def stats(rows: list) -> dict:
    """Median and quartiles of one row's per-breath values.

    :param rows: per-breath dicts.
    :returns: dict with disp, disp_rest, delay (each (3,): 25 / 50 / 75 %), early, n.
    """
    q = lambda key: np.percentile([x[key] for x in rows], [25, 50, 75])
    return dict(disp=q("disp"), disp_rest=q("disp_rest"), delay=q("delay"), early=int(sum(x["early"] for x in rows)), n=len(rows))


def fmt(s: dict) -> str:
    """One markdown table cell group for a row's statistics."""
    return "%.3f (%.3f–%.3f) | %.3f (%.3f–%.3f) | %+.0f (%+.0f to %+.0f) | %d / %d" % (
        s["disp"][1], s["disp"][0], s["disp"][2], s["disp_rest"][1], s["disp_rest"][0], s["disp_rest"][2],
        s["delay"][1], s["delay"][0], s["delay"][2], s["early"], s["n"])


def main() -> None:
    rv.CACHE_DIR = sc.CACHE_DIR = ps.CACHE_DIR
    rv.LAG_S = ov.LAGS_S[1]
    runs, _, _ = rv.load()
    e = dm.load_edge()
    arm = e["arm"]
    dist_arm = np.linalg.norm(arm["disp_mm"], axis=1)             # (n_log,)
    i_first, i_end = [], []
    for b in arm["breaths"]:
        i_b = int(np.flatnonzero((arm["t_s"] >= b["start_s"]) & (dist_arm > rv.BREATH_MM))[0])
        i_pk = i_b + int(np.argmax(dist_arm[i_b:int(np.searchsorted(arm["t_s"], b["dwell_start_s"]))]))
        i_first.append(i_b)
        i_end.append(i_pk + int(np.flatnonzero(dist_arm[i_pk:] < rv.BREATH_MM)[0]))
    tabs = {"A": run_breaths(runs["A"], False)[0], "B": run_breaths(runs["B"], False)[0],
            "filmed": breath_table(arm["t_s"], dist_arm, arm["disp_mm"], i_first, i_end, int(np.searchsorted(arm["t_s"], 0.0)))}
    filmed = {x["breath"] for x in edge_detections(e, tabs["filmed"], "i_dep_old")[("Edge " + dm.EDGE_VARIANTS[0][0], "3 SD")]}

    det = {}
    for rule, key in DEP_KEY.items():
        det[rule] = detections(key)
        det[rule].update(edge_detections(e, tabs["filmed"], key))
    keys = [k for k in det["old"] if k[0] == "VPETS"] + [k for k in det["old"] if k[0].startswith("Edge")] + [k for k in det["old"] if k[0] == "Speckle"]

    L = ["# Logged-departure rule: check for `method_comparison` panels (a) and (b)", "",
         "Written by `check_method_comparison_departure.py`. Old rule: departure = last rise of the logged 3-D distance from home through "
         "%.2f mm before the breath. Robust rule: last rise through (rest level + %.2f mm), rest level = median logged distance over the rest "
         "before the breath (from the previous return under %.1f mm to the rise over %.1f mm, without its first %.1f s). "
         "Gap = time from the old-rule departure to the breath's rise (last sample under %.1f mm before the peak)." % (
             ov.DEPART_MM, ov.DEPART_MM, rv.BREATH_MM, rv.BREATH_MM, REST_SKIP_S, rv.BREATH_MM), "",
         "## 1. Gap between the departure and the breath's rise", "",
         "| Data set | Breaths | Gap, old rule: median (min–max), s | Gap, robust rule, s | Gap, rest-position rule, s | Rest level: median (min–max), mm | Abnormal (gap > %.1f s) |" % ABNORMAL_GAP_S,
         "|---|---|---|---|---|---|---|"]
    for name, tab in tabs.items():
        tab = [x for b, x in enumerate(tab) if name != "filmed" or b + 1 in filmed]
        g, gn, gp, rl = [x["gap_s"] for x in tab], [x["gap_new_s"] for x in tab], [x["gap_pos_s"] for x in tab], [x["rest_mm"] for x in tab]
        L.append("| %s | %d | %.2f (%.2f–%.2f) | %.2f (%.2f–%.2f) | %.2f (%.2f–%.2f) | %.3f (%.3f–%.3f) | %d |" % (
            {"A": "Run A (VPETS, speckle)", "B": "Run B (VPETS, speckle)", "filmed": "Filmed run (edge)"}[name], len(tab),
            np.median(g), min(g), max(g), np.median(gn), min(gn), max(gn), np.median(gp), min(gp), max(gp), np.median(rl), min(rl), max(rl), sum(x["abnormal"] for x in tab)))
    L += ["", "Abnormal breaths:", "", "| Data set | Breath | Gap, old rule (s) | Gap, robust rule (s) | Gap, rest-position rule (s) | Rest level (mm) |", "|---|---|---|---|---|---|"]
    for name, tab in tabs.items():
        for b, x in enumerate(tab):
            if x["abnormal"] and (name != "filmed" or b + 1 in filmed):
                L.append("| %s | %d | %.2f | %.2f | %.2f | %.3f |" % ({"A": "Run A", "B": "Run B", "filmed": "Filmed run"}[name], b + 1, x["gap_s"], x["gap_new_s"], x["gap_pos_s"], x["rest_mm"]))
    L += ["", "Breath numbers count from 1 within the run (filmed run: planned breath number; the video holds breaths 2–29).", "",
          "## 2. Rows of panels (a) and (b) under each rule", "",
          "Median (25th–75th percentile) over breaths. \"From rest\" is the logged 3-D distance from the rest position (median logged position over "
          "the rest before the breath). \"Changed\": breaths whose departure moved / whose detection is a different pulse (against the old rule; "
          "the edge detection does not depend on the departure).", "",
          "| Row | Rule | Displacement from home (mm) | Displacement from rest (mm) | Delay (ms) | Early | Changed: departure / detection |", "|---|---|---|---|---|---|---|"]
    res = {}
    for key in keys:
        old = det["old"][key]
        res[key] = {"old": stats(old), "old_excl": stats([x for x in old if not x["abnormal"]])}
        res[key].update({rule: stats(det[rule][key]) for rule in ("robust", "rest_pos")})
        for rule in RULES:
            chg = ""
            if rule in ("robust", "rest_pos"):
                chg = "%d / %d" % (sum(a["dep"] != b["dep"] for a, b in zip(old, det[rule][key])), sum(a["det"] != b["det"] for a, b in zip(old, det[rule][key])))
            L.append("| %s %s | %s | %s | %s |" % (key[0], key[1], RULE_NAME[rule], fmt(res[key][rule]), chg))
    v10, v3, s3, e3 = res[("VPETS", "10 SD")], res[("VPETS", "3 SD")], res[("Speckle", "3 noise units")], res[("Edge " + dm.EDGE_VARIANTS[0][0], "3 SD")]
    n_abn = sum(x["abnormal"] for name in "AB" for x in tabs[name])
    L += ["", "## 3. Reading", "",
          "- The old rule misplaces the departure on %d of 30 array-run breaths (rests %.2f–%.2f mm from home) and on none of the 28 filmed breaths. "
          "Dropping those breaths moves the published medians little: VPETS 10 SD %+.0f -> %+.0f ms, VPETS 3 SD %+.0f -> %+.0f ms (lower quartile %+.0f -> %+.0f ms, "
          "early %d/30 -> %d/%d), speckle 3 units %+.0f -> %+.0f ms; displacements move by under 0.02 mm except speckle 10 units (%.2f -> %.2f mm)." % (
              n_abn, min(x["rest_mm"] for name in "AB" for x in tabs[name] if x["abnormal"]), max(x["rest_mm"] for name in "AB" for x in tabs[name] if x["abnormal"]),
              v10["old"]["delay"][1], v10["old_excl"]["delay"][1], v3["old"]["delay"][1], v3["old_excl"]["delay"][1], v3["old"]["delay"][0], v3["old_excl"]["delay"][0],
              v3["old"]["early"], v3["old_excl"]["early"], v3["old_excl"]["n"], s3["old"]["delay"][1], s3["old_excl"]["delay"][1],
              res[("Speckle", "10 noise units")]["old"]["disp"][1], res[("Speckle", "10 noise units")]["old_excl"]["disp"][1]),
          "- The robust rule (rest level + %.2f mm) does more than repair those breaths: because the rest level is above zero in every rest, it raises the bar for every breath "
          "and moves the departure later in almost all of them (median gap to the rise %.2f -> %.2f s in run A, %.2f -> %.2f s in the filmed run). Every delay drops by "
          "about 60–90 ms (VPETS 10 SD %+.0f -> %+.0f ms, edge T = 0.5 3 SD %+.0f -> %+.0f ms, speckle 3 units %+.0f -> %+.0f ms) and VPETS becomes \"early\" on most breaths "
          "(3 SD %d/30, 10 SD %d/30), although the phantom was by then a median %.2f mm from its rest position at the 3 SD detection. This is a change of definition, not only a repair." % (
              ov.DEPART_MM, np.median([x["gap_s"] for x in tabs["A"]]), np.median([x["gap_new_s"] for x in tabs["A"]]),
              np.median([x["gap_s"] for b, x in enumerate(tabs["filmed"]) if b + 1 in filmed]), np.median([x["gap_new_s"] for b, x in enumerate(tabs["filmed"]) if b + 1 in filmed]),
              v10["old"]["delay"][1], v10["robust"]["delay"][1], e3["old"]["delay"][1], e3["robust"]["delay"][1], s3["old"]["delay"][1], s3["robust"]["delay"][1],
              v3["robust"]["early"], v10["robust"]["early"], v3["robust"]["disp_rest"][1]),
          "- The rest-position rule (%.2f mm of logged displacement from the rest position) repairs the abnormal breaths without raising the bar: VPETS 10 SD %+.0f ms (%d/30 early), "
          "VPETS 3 SD %+.0f ms (%d/30 early), edge T = 0.5 3 SD %+.0f ms, speckle 3 units %+.0f ms (%d/30 early). It leaves %d breath(s) with a gap over %.1f s "
          "(the arm wandered more than %.2f mm about its rest position during that rest)." % (
              ov.DEPART_MM, v10["rest_pos"]["delay"][1], v10["rest_pos"]["early"], v3["rest_pos"]["delay"][1], v3["rest_pos"]["early"],
              e3["rest_pos"]["delay"][1], s3["rest_pos"]["delay"][1], s3["rest_pos"]["early"],
              sum(x["gap_pos_s"] > ABNORMAL_GAP_S for name in "AB" for x in tabs[name]), ABNORMAL_GAP_S, ov.DEPART_MM),
          "- Rows materially affected by the flaw itself (old against old without the abnormal breaths): the VPETS 3 SD lower quartile and early count only; "
          "the edge rows are not affected at all. The displacement at detection is insensitive to the rule for VPETS and the edge tracker; for the speckle tracker it moves because the "
          "re-zero time moves with the departure."]
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))

    # per-rule statistics; FIG_RULE in the layout fig_method_comparison.py reads; regions copied from the main table
    z = dict(np.load(ps.derived("method_comparison.npz")))
    split = lambda k: ("Edge", k[0][5:]) if k[0].startswith("Edge") else (k[0], "%dx%d" % dm.SPECKLE_LAYOUT if k[0] == "Speckle" else "")
    out = {k: z[k] for k in z if k.startswith("reg_") or k in ("n_regions", "depart_mm")}
    out.update(row_method=np.array([split(k)[0] for k in keys]), row_variant=np.array([split(k)[1] for k in keys]),
               row_label=np.array([k[1] for k in keys]))
    for rule in RULES:
        suffix = "" if rule == FIG_RULE else "_" + rule
        out.update({"disp_q_mm" + suffix: np.stack([res[k][rule]["disp"] for k in keys]),            # (n_row, 3)
                    "disp_rest_q_mm" + suffix: np.stack([res[k][rule]["disp_rest"] for k in keys]),  # (n_row, 3)
                    "delay_q_ms" + suffix: np.stack([res[k][rule]["delay"] for k in keys]),          # (n_row, 3)
                    "n_early" + suffix: np.array([res[k][rule]["early"] for k in keys]),
                    "n_detected" + suffix: np.array([res[k][rule]["n"] for k in keys])})
    np.savez(ps.derived("method_comparison_departure.npz"), **out)


if __name__ == "__main__":
    main()
