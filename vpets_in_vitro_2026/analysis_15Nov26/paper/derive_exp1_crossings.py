"""Experiment 1 threshold crossings at 3, 5 and 10 SD for every sweep run, and the still holds
against the same thresholds.

Threshold cases, all from the quiet reference phase of the same run (`CASES`):

    k3, k5, k10     mu_rest + k sigma_rest over ALL quiet pulses, k = 3, 5, 10
    k3_noslip       mu_rest + 3 sigma_rest over the quiet pulses below `sweep_first_look.SLIP_L2`

Crossing rule, unchanged from `exp1_report.py`: each pass is split at the logged zero crossing
(`sweep_first_look.half_passes`, which keeps the pulses within `SEARCH_MM` / `SEARCH_DEG` of home);
walking outward from home, the crossing is the first point where `N_CONSEC` consecutive pulses are
over threshold, linearly interpolated (`sweep_first_look.leave_floor`); median and quartiles over
the half-passes of one side of home that have a crossing at a distance > 0.

Every half-pass falls in exactly one of three classes: `n_cross` (crossing at a distance > 0),
`n_over_home` (`leave_floor` returns 0: the `N_CONSEC` pulses nearest logged home are all over
threshold, so there is no floor to leave) and `n_never` (no crossing inside the search limit, which
is the smaller of the search range and the sweep extent; nothing is extrapolated).
`n_first_pulse_over` counts, separately, the half-passes whose single pulse nearest home is over
threshold; it includes `n_over_home` and can also include half-passes that still have a crossing.

Sides (+ / -) and hold levels are in the element-table frame (`paper_style.to_element_frame`):
lateral x and lateral y change sign relative to the log, axial z and rotation about z do not.

Outputs:

    derived/exp1_crossings_all_runs.csv   one row per run x threshold case x side
    derived/exp1_crossings_holds.csv      one row per hold: level, logged offset, median, thresholds
    exp1_crossings_table.md               readable tables of both

    ~/.venvs/vpets_in_vitro/bin/python derive_exp1_crossings.py
"""
import csv
import glob
import json
import os
import sys

import h5py
import numpy as np

import paper_style

sys.path.insert(0, paper_style.ANALYSIS_DIR)
from holds_first_look import HOLD_FILES, USE_LAST_S, load_holds  # noqa: E402
from sweep_first_look import N_CONSEC, SEARCH_DEG, SEARCH_MM, SLIP_L2, half_passes, leave_floor, load_run  # noqa: E402

EXP1_DIR    = os.path.join(paper_style.RAW_DIR, "exp1", "15Nov26")
OUT_CSV     = "exp1_crossings_all_runs.csv"
OUT_HOLDS   = "exp1_crossings_holds.csv"
OUT_MD      = os.path.join(paper_style.HERE, "exp1_crossings_table.md")

CASES       = (("k3", 3.0, False), ("k5", 5.0, False), ("k10", 10.0, False), ("k3_noslip", 3.0, True))   # name, k (SD), slip pulses excluded
CASE_TEXT   = {"k3": "3 SD, all rest pulses", "k5": "5 SD, all rest pulses", "k10": "10 SD, all rest pulses",
               "k3_noslip": "3 SD, slip pulses excluded"}
MOTIONS     = ("axial", "lateral y", "lateral x", "rotation")   # table order
MOTION_TEXT = {"axial": "axial z", "lateral y": "lateral y", "lateral x": "lateral x", "rotation": "rotation about z"}


def case_thresholds(fl: np.ndarray) -> dict:
    """Threshold of every case from the quiet-phase distances of one run.

    :param fl: normalised distance of the quiet pulses.
    :type fl: (n_quiet,)
    :returns: {case name: dict(k, noslip, n, mean, sd, thr)}.
    """
    out = {}
    for name, k, noslip in CASES:
        v = fl[fl < SLIP_L2] if noslip else fl                     # (n_used,)
        out[name] = dict(k=k, noslip=noslip, n=len(v), mean=float(v.mean()), sd=float(v.std()), thr=float(v.mean() + k * v.std()))
    return out


def side_sign(axis: np.ndarray) -> float:
    """+1 when the logged + side of a motion axis is the element-table + side, -1 when it is reversed.

    :param axis: motion axis from `trajectory_meta`, (3,).
    :returns: +1.0 or -1.0.
    """
    return float(paper_style.to_element_frame(axis) @ np.asarray(axis, float))


def run_crossings(r: dict) -> dict:
    """Crossing statistics of one sweep run for every threshold case and side of home.

    :param r: run from `sweep_first_look.load_run`.
    :returns: {case name: dict(thr, ..., -1 | +1: dict(med, q25, q75, n, n_cross, n_over_home,
              n_never, n_first_pulse_over, x_max, reach_min))}; sides in the element-table frame,
              distances in the run's native unit (mm or deg). `x_max` is the largest single
              crossing, `reach_min` the smallest outermost pulse distance of the half-passes.
    """
    hp = half_passes(r)
    sgn = side_sign(r["axis"])
    # an outbound half lies on the side the pass moves toward, an inbound half on the other
    side = np.array([(h["sgn"] if h["kind"] == "out" else -h["sgn"]) * sgn for h in hp])   # (n_half,) element frame
    reach = np.array([h["x"].max() if len(h["x"]) else np.nan for h in hp])                # (n_half,)
    out = case_thresholds(r["floor_ref"])
    for name, c in out.items():
        x = np.array([leave_floor(h["x"], h["l2"], c["thr"]) for h in hp])                 # (n_half,)
        first = np.array([len(h["l2"]) > 0 and h["l2"][0] > c["thr"] for h in hp])         # (n_half,)
        for s in (-1, 1):
            xs = x[side == s]
            ok = np.isfinite(xs) & (xs > 0)
            q = np.percentile(xs[ok], [50, 25, 75]) if ok.any() else np.full(3, np.nan)
            c[s] = dict(med=float(q[0]), q25=float(q[1]), q75=float(q[2]), n=len(xs), n_cross=int(ok.sum()),
                        n_over_home=int((xs == 0).sum()), n_never=int(np.isnan(xs).sum()),
                        n_first_pulse_over=int(first[side == s].sum()),
                        x_max=float(xs[ok].max()) if ok.any() else np.nan, reach_min=float(np.nanmin(reach[side == s])))
    return out


def sweep_rows() -> list:
    """One table row per sweep run x threshold case x side, every sweep run of the day.

    :returns: list of dicts; crossings in um (deg for rotation), sorted by motion then time.
    """
    paths = [p for p in sorted(glob.glob(os.path.join(EXP1_DIR, "exp1_*.h5"))) if os.path.basename(p) not in HOLD_FILES]
    rows = []
    for p in paths:
        r = load_run(p)
        scale, unit = (1.0, "deg") if r["rot"] else (1e3, "um")
        limit = min(SEARCH_DEG if r["rot"] else SEARCH_MM, r["extent"])
        for name, c in run_crossings(r).items():
            for s in (-1, 1):
                d = c[s]
                rows.append(dict(
                    file_time=r["name"][-9:-3], motion=r["motion"], rate_hz=r["rate_hz"], speed=r["speed"],
                    speed_unit=r["unit"] + "/s", extent=r["extent"], search_limit=limit, extent_unit=r["unit"],
                    case=name, k=c["k"], slip_excluded=int(c["noslip"]), n_quiet=c["n"], floor_mean=c["mean"], floor_sd=c["sd"],
                    thr=c["thr"], side="+" if s > 0 else "-", cross_unit=unit, med=d["med"] * scale, q25=d["q25"] * scale,
                    q75=d["q75"] * scale, n_half=d["n"], n_cross=d["n_cross"], n_over_home=d["n_over_home"],
                    n_first_pulse_over=d["n_first_pulse_over"], n_never=d["n_never"], largest_crossing=d["x_max"] * scale,
                    reach_min=d["reach_min"] * scale, file=r["name"]))
        print("read %s" % r["name"])
    rows.sort(key=lambda x: (MOTIONS.index(x["motion"]), x["file_time"]))
    return rows


def hold_rows() -> list:
    """One row per still hold of the two hold runs, with that run's thresholds.

    The hold median is `holds_first_look.load_holds`' `l2_med` (last `USE_LAST_S` of the hold).

    :returns: list of dicts: motion, unit, level (element frame, mm or deg; 0 = home), offset (logged,
              element frame, um or deg), median, thr_<case> and over_<case> for every case.
    """
    rows = []
    for name in HOLD_FILES:
        path = os.path.join(EXP1_DIR, name)
        h = load_holds(path)
        with h5py.File(path, "r") as f:
            axis = np.array(json.loads(f["phases/test"].attrs["trajectory_meta"])["axis"], float)   # (3,)
        thr = case_thresholds(h["floor_ref"])
        for row in h["rows"]:
            # frame correction: logged array frame -> element-table frame
            vec = paper_style.to_element_frame(row["ang_mdeg"] * 1e-3 if h["rot"] else row["fid_um"])   # deg or um
            d = dict(file_time=name[-9:-3], motion=h["motion"], level=side_sign(axis) * row["level"] + 0.0, level_unit=h["unit"],
                     offset=float(vec @ axis), offset_unit="deg" if h["rot"] else "um", t_mid_s=row["t_mid"],
                     median=float(row["l2_med"]), n=row["n"])
            for case, c in thr.items():
                d["thr_" + case] = c["thr"]
                d["over_" + case] = int(row["l2_med"] > c["thr"])
            rows.append(d)
        print("read %s" % name)
    rows.sort(key=lambda x: (x["motion"], x["level"], x["t_mid_s"]))
    return rows


def write_csv(name: str, rows: list) -> None:
    """Write rows to a table in the derived folder, floats with 5 significant digits.

    :param name: file name inside `paper_style.DERIVED_DIR`.
    :param rows: list of dicts with identical keys.
    """
    with open(paper_style.derived(name), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in row.items()} for row in rows])


def fmt_cross(row: dict) -> str:
    """Median [q25, q75] of one side, or the reason there is none.

    :param row: row of `sweep_rows`.
    :returns: table cell text.
    """
    if row["n_cross"] == 0:
        return "none"
    f = "%.3f [%.3f, %.3f]" if row["cross_unit"] == "deg" else "%.0f [%.0f, %.0f]"
    return f % (row["med"], row["q25"], row["q75"])


def range_text(rows: list, motion: str, case: str, keep=lambda r: True) -> str:
    """Range of the per-side medians over runs, with the number of sides that have a median.

    :param rows: `sweep_rows()`.
    :param motion: one of `MOTIONS`.
    :param case: threshold case name.
    :param keep: extra row filter.
    :returns: "lo-hi unit (m of n sides)" or "none".
    """
    sel = [r for r in rows if r["motion"] == motion and r["case"] == case and keep(r)]
    v = np.array([r["med"] for r in sel if r["n_cross"] > 0])
    if not len(v):
        return "none (0 of %d sides)" % len(sel)
    f = "%.3f–%.3f°" if motion == "rotation" else "%.0f–%.0f µm"
    return (f + " (%d of %d sides)") % (v.min(), v.max(), len(v), len(sel))


def markdown(rows: list, holds: list) -> str:
    """The readable tables: sweeps per threshold case, summary per motion, holds per level.

    :param rows: `sweep_rows()`.
    :param holds: `hold_rows()`.
    :returns: markdown text.
    """
    L = ["# Experiment 1: threshold crossings at 3, 5 and 10 SD, all sweep runs, and the still holds", "",
         "Written by `derive_exp1_crossings.py`; the same numbers are in `derived/exp1_crossings_all_runs.csv` and "
         "`derived/exp1_crossings_holds.csv`.", "",
         "Threshold = μ_rest + k σ_rest over the quiet reference phase of the same run (all quiet pulses for k = 3, 5, 10; "
         "the fourth case leaves out the quiet pulses above %g). " % SLIP_L2 +
         "Crossing rule: each pass split at the logged zero crossing; walking outward from home, the first point where "
         "%d consecutive pulses are over threshold, linearly interpolated; median [25th, 75th percentile] over the "
         "half-passes of one side. Sides are in the element-table frame. Translation in µm, rotation in degrees." % N_CONSEC, "",
         "Counts per side, `c / h / n`: half-passes with a crossing / already over threshold at home (the %d pulses nearest "
         "logged home are over threshold, no floor to leave; left out of the median) / never crossing inside the search "
         "limit. The three add up to the number of half-passes (20 per side in every run). `1st` is the number of "
         "half-passes whose single pulse nearest logged home is over threshold (it includes `h`)." % N_CONSEC, "",
         "Search limit: crossings are looked for within %g mm / %g° of home, or the sweep extent when that is smaller "
         "(the ±0.5 mm, ±1 mm and ±1° runs). Nothing is extrapolated beyond it." % (SEARCH_MM, SEARCH_DEG), ""]
    for case, _, _ in CASES:
        L += ["## %s" % CASE_TEXT[case], "",
              "| run | motion | rate (Hz) | speed | extent | search limit | threshold | − side | − c / h / n (1st) | + side | + c / h / n (1st) | largest single crossing |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        sel = [r for r in rows if r["case"] == case]
        for m, p in zip(sel[0::2], sel[1::2]):
            assert (m["side"], p["side"], m["file_time"]) == ("-", "+", p["file_time"])
            big = np.nanmax([m["largest_crossing"], p["largest_crossing"]]) if (m["n_cross"] + p["n_cross"]) else np.nan
            L.append("| %s | %s | %g | %g %s | ±%g %s | %g %s | %.4f | %s | %d / %d / %d (%d) | %s | %d / %d / %d (%d) | %s |" % (
                m["file_time"], MOTION_TEXT[m["motion"]], m["rate_hz"], m["speed"], m["speed_unit"], m["extent"], m["extent_unit"],
                m["search_limit"], m["extent_unit"], m["thr"],
                fmt_cross(m), m["n_cross"], m["n_over_home"], m["n_never"], m["n_first_pulse_over"],
                fmt_cross(p), p["n_cross"], p["n_over_home"], p["n_never"], p["n_first_pulse_over"],
                "none" if np.isnan(big) else ("%.3f°" % big if m["cross_unit"] == "deg" else "%.0f µm" % big)))
        L.append("")
    L += ["## Summary per motion: range of the per-side medians over runs", "",
          "Each run gives two per-side medians (− and +). In brackets: sides that have a median, of all sides. "
          "Half-pass totals: with a crossing / over at home / never, summed over the runs of that motion.", "",
          "| motion | case | all runs | 100 Hz, 1 mm/s (1 °/s) runs | half-passes c / h / n, all runs |", "|---|---|---|---|---|"]
    for motion in MOTIONS:
        for case, _, _ in CASES:
            sel = [r for r in rows if r["motion"] == motion and r["case"] == case]
            L.append("| %s | %s | %s | %s | %d / %d / %d of %d |" % (
                MOTION_TEXT[motion], CASE_TEXT[case], range_text(rows, motion, case),
                range_text(rows, motion, case, lambda r: r["rate_hz"] == 100 and r["speed"] == 1),
                sum(r["n_cross"] for r in sel), sum(r["n_over_home"] for r in sel), sum(r["n_never"] for r in sel),
                sum(r["n_half"] for r in sel)))
    L += ["", "## Still holds against the thresholds of the same run", "",
          "Hold value: median of the normalized distance over the last %g s of the hold. Levels are the planned offsets in "
          "the element-table frame; every offset level has 3 visits. Cells give the number of holds whose median is over "
          "the threshold." % USE_LAST_S, ""]
    for motion in ("lateral x", "rotation"):
        sel = [h for h in holds if h["motion"] == motion]
        h0 = sel[0]
        L += ["### %s holds (run %s)" % (MOTION_TEXT[motion], h0["file_time"]), "",
              "Thresholds: " + ", ".join("%s %.4f" % (CASE_TEXT[c], h0["thr_" + c]) for c, _, _ in CASES) + ".", "",
              "| level | holds | logged offset | hold medians | over 10 SD | over 5 SD | over 3 SD | over 3 SD, slip excluded |",
              "|---|---|---|---|---|---|---|---|"]
        for lev in sorted({h["level"] for h in sel}):
            g = [h for h in sel if h["level"] == lev]
            off, med = np.array([h["offset"] for h in g]), np.array([h["median"] for h in g])
            fo = "%+.3f to %+.3f°" if motion == "rotation" else "%+.0f to %+.0f µm"
            L.append("| %s | %d | %s | %.3f–%.3f | %s |" % (
                "home" if lev == 0 else ("%+g %s" % (lev, h0["level_unit"])), len(g), fo % (off.min(), off.max()), med.min(), med.max(),
                " | ".join("%d of %d" % (sum(h["over_" + c] for h in g), len(g)) for c in ("k10", "k5", "k3", "k3_noslip"))))
        L.append("")
    return "\n".join(L)


def main() -> None:
    """Write both tables and the markdown file, and print the markdown."""
    rows, holds = sweep_rows(), hold_rows()
    write_csv(OUT_CSV, rows)
    write_csv(OUT_HOLDS, holds)
    text = markdown(rows, holds)
    with open(OUT_MD, "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
