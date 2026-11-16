"""Experiment 1 report figures and resolution table (through-home sweeps and still holds, 15 Nov 2026).

For each of the 17 sweep runs: L2 against the LOGGED arm coordinate along the swept axis, relative
to home (home = mean logged pose over the quiet reference phase), and the distance from home at
which L2 crosses a threshold taken from that run's own quiet phase. Translation runs use the logged
displacement; rotation runs use the logged rotation angle in degrees. The two still-hold runs are
drawn as a static check: L2 per hold against the logged offset, with the same threshold lines.

L2 is always divided by the reference energy (sum over channels and samples of the reference
waveform squared): 0 is identical to the reference, 1 a difference as large as the echo, about 2 a
fully decorrelated echo of equal strength.

Thresholds, both from the quiet reference phase of the same run:
  (a) mean + 3 std over ALL quiet-phase pulses;
  (b) mean + 3 std over the quiet-phase pulses below `SLIP_L2` ("normal pulses"); the headline.
About 6 % of still pulses sit near L2 = 0.12 instead of 0.01 (a one-sample timing slip, mostly on
one receive board); they inflate (a) and are left out of (b).

Crossing rule: every pass is split at the logged zero crossing; each half is walked from home
outward and the crossing is the first point where `N_CONSEC` consecutive pulses are above the
threshold, linearly interpolated (`sweep_first_look.leave_floor`). Half-passes are grouped by the
SIDE of home they lie on (+ or -); a side therefore pools halves the arm traversed outbound and
halves it traversed inbound, and the outbound / inbound split is printed separately. The median
and quartiles are over half-passes with a crossing found at a distance > 0. This per-pass rule
reads slightly low at very slow speeds: many pulses per micron give more chances for two noisy
pulses in a row. It is reported as is.

Loaders and the crossing code are imported from `sweep_first_look.py` and `holds_first_look.py`.
Run files are opened read-only; outputs go next to this file and under `figures/exp1/`.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/exp1_report.py
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep_first_look import (DATA_DIR, N_CONSEC, OUT_DIR, SLIP_L2, binned, half_passes, load_run,
                              offaxis_std_um, resolution_rows)
from holds_first_look import HOLD_FILES, load_holds

FIG_DIR       = os.path.join(OUT_DIR, "figures", "exp1")
TABLE_CSV     = os.path.join(OUT_DIR, "exp1_resolution_table.csv")
TABLE_MD      = os.path.join(OUT_DIR, "exp1_resolution_table.md")

K_SIGMA       = 3.0                                             # -, threshold = quiet mean + K_SIGMA x quiet std
FLOOR_KEY     = {"a": "ref", "b": "ref_body"}                   # threshold label -> `resolution_rows` floor name
THR_LABEL     = {"a": "all pulses", "b": "normal pulses"}
THR_COLOR     = {"a": "k", "b": "C2"}
MOTIONS       = ("axial", "lateral x", "lateral y", "rotation")

ZOOM_FACTOR   = 2.5                                             # -, zoom half-width = this x largest median crossing
ZOOM_MIN      = {"axial": 0.15, "lateral x": 0.3, "lateral y": 0.3, "rotation": 0.3}   # mm or deg, smallest zoom half-width
N_BINS_ZOOM   = 50                                              # bins across the zoomed panel
N_BINS_FULL   = 80                                              # bins across the full-extent panel
DPI           = 130                                             # dots per inch of the saved figures

SLOW_NOTE     = ("Per-pass rule (first %d consecutive pulses above threshold) reads slightly low at very slow speeds: "
                 "many pulses per micron give more chances for two noisy pulses in a row." % N_CONSEC)


def sweep_paths() -> list:
    """The sweep run files: every `exp1_*.h5` in the data folder except the still-hold runs.

    :returns: sorted list of paths.
    """
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "exp1_*.h5")))
    return [p for p in paths if os.path.basename(p) not in HOLD_FILES]


def file_time(name: str) -> str:
    """HHMMSS stamp at the end of a run file name.

    :param name: file name ending in `_HHMMSS.h5`.
    :returns: the six digits.
    """
    return name[-9:-3]


def disp_scale(r: dict) -> tuple:
    """Factor and unit for showing a crossing: translation in um, rotation in deg.

    :param r: run from `load_run` or `load_holds`.
    :returns: (factor from the run's native unit, unit string).
    """
    return (1.0, "deg") if r["rot"] else (1e3, "um")


def crossings(r: dict) -> dict:
    """Crossing distance per threshold and side of home, from `resolution_rows` at K_SIGMA.

    The per-half-pass distances of `resolution_rows` are in the order of `half_passes` filtered by
    kind, so the side of each is recovered from the pass direction: an outbound half lies on the
    side the pass moves toward, an inbound half on the opposite side.

    :param r: run from `load_run`.
    :returns: {"a" | "b": {"thr": float, +1 | -1: dict(x, med, q25, q75, n, n_no_cross,
              n_never_floor, med_out, med_in, n_out, n_in)}}, distances in the run's native unit.
    """
    hp = half_passes(r)
    rows = resolution_rows(r)
    out = {}
    for lab, floor_name in FLOOR_KEY.items():
        x_all, side_all, kind_all = [], [], []
        thr = np.nan
        for row in rows:
            if row["floor"] != floor_name or row["k"] != K_SIGMA:
                continue
            thr = row["thr"]
            sg = np.array([h["sgn"] for h in hp if h["kind"] == row["kind"]])   # (n_pass,)
            x_all.append(row["x"])
            side_all.append(sg if row["kind"] == "out" else -sg)
            kind_all.append(np.full(len(sg), row["kind"]))
        x = np.concatenate(x_all)            # (n_half,)
        side = np.concatenate(side_all)      # (n_half,)
        kind = np.concatenate(kind_all)      # (n_half,)
        out[lab] = {"thr": thr}
        for s in (1, -1):
            xs = x[side == s]
            ok = np.isfinite(xs) & (xs > 0)
            d = dict(x=xs, n=len(xs), n_no_cross=int(np.isnan(xs).sum()), n_never_floor=int((xs == 0).sum()))
            for key, q in (("med", 50), ("q25", 25), ("q75", 75)):
                d[key] = float(np.percentile(xs[ok], q)) if ok.any() else np.nan
            for kd in ("out", "in"):
                xk = x[(side == s) & (kind == kd)]
                okk = np.isfinite(xk) & (xk > 0)
                d["med_" + kd] = float(np.median(xk[okk])) if okk.any() else np.nan
                d["n_" + kd] = int(okk.sum())
            out[lab][s] = d
    return out


def run_label(r: dict) -> str:
    """Short run label: time, rate, speed.

    :param r: run from `load_run`.
    :returns: the label.
    """
    return "%s  %g Hz  %g %s/s" % (file_time(r["name"]), r["rate_hz"], r["speed"], r["unit"])


def zoom_half_width(r: dict, cr: dict) -> float:
    """Half-width of the zoomed panel: a multiple of the largest median crossing, within the sweep.

    :param r: run from `load_run`.
    :param cr: `crossings(r)`.
    :returns: half-width in the run's native unit (mm or deg).
    """
    meds = [cr[lab][s]["med"] for lab in cr for s in (1, -1)]
    big = np.nanmax(meds) if np.isfinite(meds).any() else 0.0
    return float(min(max(ZOOM_FACTOR * big, ZOOM_MIN[r["motion"]]), r["extent"] * 1.05))


def draw_run_panel(ax: plt.Axes, r: dict, cr: dict, half_width: float, n_bins: int, scale: float, unit: str) -> None:
    """One L2-against-logged-coordinate panel: pulses, binned median and band, thresholds, crossings.

    :param ax: axes to draw on.
    :param r: run from `load_run`.
    :param cr: `crossings(r)`.
    :param half_width: x half-range in the run's native unit.
    :param n_bins: bins across the panel.
    :param scale: native unit to plotted unit.
    :param unit: plotted unit string.
    """
    m = (r["seg"] >= 0) & (np.abs(r["d"]) <= half_width)
    ax.plot(r["d"][m] * scale, r["l2"][m], ".", ms=2, color="0.6", alpha=0.35, zorder=1, label="every pulse", rasterized=True)
    c, med, lo, hi, n = binned(r["d"][m], r["l2"][m], np.linspace(-half_width, half_width, n_bins + 1))
    ok = np.isfinite(med)
    ax.fill_between(c[ok] * scale, lo[ok], hi[ok], color="C0", alpha=0.25, zorder=2, label="10 to 90 % of pulses in bin")
    ax.plot(c[ok] * scale, med[ok], "-", color="C0", lw=1.4, zorder=3, label="binned median")
    cs, cu = disp_scale(r)
    for lab in ("a", "b"):
        col = THR_COLOR[lab]
        ax.axhline(cr[lab]["thr"], color=col, ls="--", lw=1.0, zorder=4,
                   label="(%s) quiet mean + %g std, %s: %.4f" % (lab, K_SIGMA, THR_LABEL[lab], cr[lab]["thr"]))
        for s in (1, -1):
            d = cr[lab][s]
            if not np.isfinite(d["med"]):
                continue
            ax.axvline(s * d["med"] * scale, color=col, ls="-" if lab == "b" else ":", lw=1.4 if lab == "b" else 0.9, zorder=4,
                       label="(%s) %s side: %.3g [%.3g, %.3g] %s, %d of %d half-passes" % (
                           lab, "+" if s > 0 else "-", d["med"] * cs, d["q25"] * cs, d["q75"] * cs, cu,
                           d["n"] - d["n_no_cross"] - d["n_never_floor"], d["n"]))
    ax.set_yscale("log")
    ax.set_xlim(-half_width * scale, half_width * scale)
    ax.set_xlabel("logged %s from home (%s)" % ("angle" if r["rot"] else "displacement", unit))
    ax.set_ylabel("L2 / reference energy")


def fig_run(r: dict, cr: dict) -> plt.Figure:
    """One sweep run: zoomed panel around home (crossings readable) and the full sweep extent.

    :param r: run from `load_run`.
    :param cr: `crossings(r)`.
    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
    scale, unit = disp_scale(r)
    draw_run_panel(ax[0], r, cr, zoom_half_width(r, cr), N_BINS_ZOOM, scale, unit)
    draw_run_panel(ax[1], r, cr, r["extent"] * 1.05, N_BINS_FULL, 1.0, r["unit"])
    ax[0].set_title("near home", fontsize=9)
    ax[1].set_title("full sweep", fontsize=9)
    ax[0].legend(fontsize=7, loc="lower left", framealpha=0.9, markerscale=4)
    fig.suptitle("%s sweep  %g Hz  %g %s/s  +-%g %s  (%s)\nvertical lines: median crossing over half-passes "
                 "[25th, 75th percentile] over the half-passes that start below the threshold.\n%s" % (r["motion"], r["rate_hz"], r["speed"], r["unit"], r["extent"],
                                                  r["unit"], r["name"], SLOW_NOTE), fontsize=8)
    fig.tight_layout()
    return fig


def fig_motion(runs: list, crs: list) -> plt.Figure:
    """All runs of one motion: binned median L2 near home overlaid, and the crossings side by side.

    :param runs: runs of one motion, from `load_run`.
    :param crs: `crossings` of each run, same order.
    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=(1.3, 1)))
    scale, unit = disp_scale(runs[0])
    half_width = max(zoom_half_width(r, cr) for r, cr in zip(runs, crs))
    for i, (r, cr) in enumerate(zip(runs, crs)):
        col = "C%d" % i
        m = (r["seg"] >= 0) & (np.abs(r["d"]) <= half_width)
        c, med, lo, hi, n = binned(r["d"][m], r["l2"][m], np.linspace(-half_width, half_width, N_BINS_ZOOM + 1))
        ok = np.isfinite(med)
        ax[0].plot(c[ok] * scale, med[ok], "-", color=col, lw=1.3, label=run_label(r))
        ax[0].axhline(cr["b"]["thr"], color=col, ls="--", lw=0.7)
        ax[0].axhline(cr["a"]["thr"], color=col, ls=":", lw=0.7)
        # crossings: threshold (b) filled, (a) open; + side right of the tick, - side left
        for lab, off, fill in (("b", -0.12, col), ("a", 0.12, "none")):
            for s in (1, -1):
                d = cr[lab][s]
                if not np.isfinite(d["med"]):
                    continue
                ax[1].errorbar([s * d["med"] * scale], [i + off], xerr=[[(d["med"] - d["q25"]) * scale], [(d["q75"] - d["med"]) * scale]],
                               fmt="o", ms=6, color=col, mfc=fill, capsize=3, lw=1)
    ax[0].plot([], [], "k--", lw=0.7, label="(b) threshold, normal pulses (per run)")
    ax[0].plot([], [], "k:", lw=0.7, label="(a) threshold, all pulses (per run)")
    ax[0].set_yscale("log")
    ax[0].set_xlim(-half_width * scale, half_width * scale)
    ax[0].set_xlabel("logged %s from home (%s)" % ("angle" if runs[0]["rot"] else "displacement", unit))
    ax[0].set_ylabel("binned median L2 / reference energy")
    ax[0].legend(fontsize=7, loc="lower left", framealpha=0.9)
    ax[1].errorbar([], [], xerr=[], fmt="o", color="k", label="(b) normal pulses: median, 25th to 75th")
    ax[1].errorbar([], [], xerr=[], fmt="o", color="k", mfc="none", label="(a) all pulses")
    ax[1].axvline(0, color="0.7", lw=0.8)
    ax[1].set_yticks(range(len(runs)))
    ax[1].set_yticklabels([run_label(r) for r in runs], fontsize=8)
    ax[1].set_ylim(len(runs) - 0.5, -0.5)
    ax[1].set_xlabel("crossing, signed by side of home (%s)" % unit)
    ax[1].legend(fontsize=7, loc="best")
    fig.suptitle("%s: all sweep runs. Threshold = quiet-phase mean + %g std of the same run. %s" % (
        runs[0]["motion"], K_SIGMA, SLOW_NOTE), fontsize=8)
    fig.tight_layout()
    return fig


def hold_thresholds(h: dict) -> dict:
    """Thresholds (a) and (b) from the quiet reference phase of a hold run.

    :param h: run from `load_holds`.
    :returns: {"a": float, "b": float} on L2 / reference energy.
    """
    fl = h["floor_ref"]              # (n_quiet,)
    fb = fl[fl < SLIP_L2]            # (n_normal,)
    return {"a": float(fl.mean() + K_SIGMA * fl.std()), "b": float(fb.mean() + K_SIGMA * fb.std())}


def fig_hold(h: dict) -> plt.Figure:
    """Still-hold run: L2 of each hold against its logged offset, with thresholds (a) and (b).

    :param h: run from `load_holds`.
    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    rows = h["rows"]
    d = np.array([x["d"] for x in rows])               # (n_hold,) mm or deg
    med = np.array([x["l2_med"] for x in rows])        # (n_hold,)
    w = np.array([x["l2_w"] for x in rows])            # (n_hold,)
    home = np.array([x["level"] == 0 for x in rows])   # (n_hold,)
    thr = hold_thresholds(h)
    lim = 1.15 * np.abs(d).max()
    scale, unit = disp_scale(h)
    for a, xl in zip(ax, (lim, 0.06 * lim)):
        a.plot(h["d"] * scale, h["l2"], ".", ms=1.5, color="0.6", alpha=0.25, zorder=1, label="every pulse (incl. moves)", rasterized=True)
        a.errorbar(d[~home] * scale, med[~home], yerr=w[~home], fmt="o", ms=4, color="C1", zorder=3, label="offset holds: median, MAD width")
        a.errorbar(d[home] * scale, med[home], yerr=w[home], fmt="s", ms=4, color="C0", zorder=3, label="home holds")
        for lab in ("a", "b"):
            a.axhline(thr[lab], color=THR_COLOR[lab], ls="--", lw=1.0, zorder=2,
                      label="(%s) quiet mean + %g std, %s: %.4f" % (lab, K_SIGMA, THR_LABEL[lab], thr[lab]))
        a.set_yscale("log")
        a.set_xlim(-xl * scale, xl * scale)
        a.set_xlabel("logged %s during the hold, from home (%s)" % ("angle" if h["rot"] else "x offset", unit))
        a.set_ylabel("L2 / reference energy")
    ax[0].set_title("all holds", fontsize=9)
    ax[1].set_title("home holds", fontsize=9)
    ax[0].legend(fontsize=7, loc="lower right", framealpha=0.9)
    fig.suptitle("%s still holds, static check (%s)" % (h["motion"], h["name"]), fontsize=9)
    fig.tight_layout()
    return fig


def table_row(r: dict, cr: dict) -> dict:
    """One row of the resolution table.

    :param r: run from `load_run`.
    :param cr: `crossings(r)`.
    :returns: flat dict; crossings in um (translation) or deg (rotation).
    """
    fl, fb = r["floor_ref"], r["floor_ref_body"]
    cs, cu = disp_scale(r)
    row = dict(file_time=file_time(r["name"]), motion=r["motion"], rate_hz=r["rate_hz"], speed=r["speed"],
               speed_unit=r["unit"] + "/s", extent=r["extent"], extent_unit=r["unit"],
               step_per_pulse=r["speed"] / r["rate_hz"] * cs, offaxis_rms_um=offaxis_std_um(r),
               n_quiet_all=len(fl), n_quiet_normal=len(fb), quiet_slip_frac=float(np.mean(fl > SLIP_L2)),
               floor_mean_all=fl.mean(), floor_std_all=fl.std(), floor_mean_normal=fb.mean(), floor_std_normal=fb.std(),
               thr_a=cr["a"]["thr"], thr_b=cr["b"]["thr"], cross_unit=cu)
    for lab in ("b", "a"):
        for s, sn in ((1, "plus"), (-1, "minus")):
            d = cr[lab][s]
            pre = "%s_%s_" % (lab, sn)
            row.update({pre + "med": d["med"] * cs, pre + "q25": d["q25"] * cs, pre + "q75": d["q75"] * cs,
                        pre + "n": d["n"], pre + "n_no_cross": d["n_no_cross"], pre + "n_never_floor": d["n_never_floor"]})
    row["file"] = r["name"]
    return row


def fmt_cross(row: dict, pre: str) -> str:
    """Median [q25, q75] of one crossing column group as text.

    :param row: row from `table_row`.
    :param pre: column prefix, e.g. "b_plus_".
    :returns: the text; "none" when no half-pass crossed.
    """
    if not np.isfinite(row[pre + "med"]):
        return "none"
    f = "%.3f [%.3f, %.3f]" if row["cross_unit"] == "deg" else "%.0f [%.0f, %.0f]"
    return f % (row[pre + "med"], row[pre + "q25"], row[pre + "q75"])


def markdown_table(table: list) -> str:
    """The resolution table as markdown.

    :param table: rows from `table_row`.
    :returns: markdown text.
    """
    head = ["time", "motion", "rate (Hz)", "speed", "extent", "floor all (mean +- std)", "floor normal (mean +- std)",
            "thr (a)", "thr (b)", "(b) + side", "(b) - side", "(a) + side", "(a) - side", "unit",
            "n half-passes (+ / -)", "no crossing (b +/-, a +/-)", "never at floor (b +/-, a +/-)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for x in table:
        cells = [x["file_time"], x["motion"], "%g" % x["rate_hz"], "%g %s" % (x["speed"], x["speed_unit"]),
                 "+-%g %s" % (x["extent"], x["extent_unit"]),
                 "%.4f +- %.4f" % (x["floor_mean_all"], x["floor_std_all"]),
                 "%.4f +- %.4f" % (x["floor_mean_normal"], x["floor_std_normal"]),
                 "%.4f" % x["thr_a"], "%.4f" % x["thr_b"],
                 fmt_cross(x, "b_plus_"), fmt_cross(x, "b_minus_"), fmt_cross(x, "a_plus_"), fmt_cross(x, "a_minus_"),
                 x["cross_unit"], "%d / %d" % (x["b_plus_n"], x["b_minus_n"]),
                 "%d/%d, %d/%d" % (x["b_plus_n_no_cross"], x["b_minus_n_no_cross"], x["a_plus_n_no_cross"], x["a_minus_n_no_cross"]),
                 "%d/%d, %d/%d" % (x["b_plus_n_never_floor"], x["b_minus_n_never_floor"], x["a_plus_n_never_floor"], x["a_minus_n_never_floor"])]
        lines.append("| " + " | ".join(cells) + " |")
    notes = [
        "",
        "- L2 is divided by the reference energy. Floors and thresholds come from the quiet reference phase of the same run: "
        "(a) mean + %g std over all quiet pulses, (b) the same over quiet pulses below %g (\"normal pulses\")." % (K_SIGMA, SLIP_L2),
        "- Crossing: logged displacement (um) or logged rotation angle (deg) from home at which L2 first stays above the threshold "
        "for %d consecutive pulses, walking each half-pass from the logged zero crossing outward, linearly interpolated. "
        "Entries are median [25th, 75th percentile] over the half-passes on that side of home (outbound and inbound halves pooled)." % N_CONSEC,
        "- \"no crossing\": half-passes that never went above the threshold within the search range. \"never at floor\": half-passes "
        "whose pulse nearest home was already above the threshold (crossing = 0); both are left out of the median.",
        "- " + SLOW_NOTE,
    ]
    return "\n".join(lines + notes) + "\n"


def main() -> None:
    """Load every run, write the figures and the table, print the numbers.

    :returns: None.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    runs = [load_run(p) for p in sweep_paths()]
    runs.sort(key=lambda r: (MOTIONS.index(r["motion"]), file_time(r["name"])))
    crs = [crossings(r) for r in runs]
    table = [table_row(r, cr) for r, cr in zip(runs, crs)]

    print("EXP 1 SWEEPS: %d runs. Threshold = quiet mean + %g std; crossing = first %d consecutive pulses above." % (len(runs), K_SIGMA, N_CONSEC))
    print(SLOW_NOTE)
    for r, cr, x in zip(runs, crs, table):
        cs, cu = disp_scale(r)
        print("\n%s  %-9s %3g Hz  %g %s/s  +-%g %s  step %.3g %s/pulse  off-axis rms %.0f um  (%s)" % (
            x["file_time"], r["motion"], r["rate_hz"], r["speed"], r["unit"], r["extent"], r["unit"], x["step_per_pulse"], cu,
            x["offaxis_rms_um"], r["name"]))
        print("  quiet floor all %.4f +- %.4f (n %d, %.1f %% above %g) | normal %.4f +- %.4f (n %d) | thr (a) %.4f  (b) %.4f" % (
            x["floor_mean_all"], x["floor_std_all"], x["n_quiet_all"], 100 * x["quiet_slip_frac"], SLIP_L2,
            x["floor_mean_normal"], x["floor_std_normal"], x["n_quiet_normal"], x["thr_a"], x["thr_b"]))
        for lab in ("b", "a"):
            for s in (1, -1):
                d = cr[lab][s]
                print("  (%s) %s side: %8.4g [%8.4g, %8.4g] %s | n %2d, no crossing %2d, never at floor %2d | outbound %8.4g (n %d)  inbound %8.4g (n %d)" % (
                    lab, "+" if s > 0 else "-", d["med"] * cs, d["q25"] * cs, d["q75"] * cs, cu, d["n"], d["n_no_cross"], d["n_never_floor"],
                    d["med_out"] * cs, d["n_out"], d["med_in"] * cs, d["n_in"]))
        fig = fig_run(r, cr)
        fig.savefig(os.path.join(FIG_DIR, "exp1_sweep_%s_%gHz_%g%s-per-s_%s.png" % (
            r["motion"].replace(" ", "-"), r["rate_hz"], r["speed"], r["unit"], x["file_time"])), dpi=DPI)
        plt.close(fig)

    for motion in MOTIONS:
        sel = [i for i, r in enumerate(runs) if r["motion"] == motion]
        fig = fig_motion([runs[i] for i in sel], [crs[i] for i in sel])
        fig.savefig(os.path.join(FIG_DIR, "exp1_overview_%s.png" % motion.replace(" ", "-")), dpi=DPI)
        plt.close(fig)

    print("\nEXP 1 STILL HOLDS (static check): hold L2 = median over the last part of each hold")
    for name in HOLD_FILES:
        h = load_holds(os.path.join(DATA_DIR, name))
        thr = hold_thresholds(h)
        cs, cu = disp_scale(h)
        fl = h["floor_ref"]          # (n_quiet,)
        fb = fl[fl < SLIP_L2]        # (n_normal,)
        print("\n%s  %s  %d holds | quiet floor all %.4f +- %.4f, normal %.4f +- %.4f | thr (a) %.4f  (b) %.4f" % (
            file_time(name), h["motion"], len(h["rows"]), fl.mean(), fl.std(), fb.mean(), fb.std(), thr["a"], thr["b"]))
        print("  planned level | n holds | logged offset mean (%s) | hold L2 median: min .. max | holds above (b) | above (a)" % cu)
        for level in sorted({x["level"] for x in h["rows"]}):
            rows = [x for x in h["rows"] if x["level"] == level]
            med = np.array([x["l2_med"] for x in rows])    # (n_hold,)
            print("  %+6.2f %s | %2d | %+9.4g | %.4f .. %.4f | %2d | %2d" % (
                level, h["unit"], len(rows), np.mean([x["d"] for x in rows]) * cs, med.min(), med.max(),
                int((med > thr["b"]).sum()), int((med > thr["a"]).sum())))
        fig = fig_hold(h)
        fig.savefig(os.path.join(FIG_DIR, "exp1_holds_%s_%s.png" % (h["motion"].replace(" ", "-"), file_time(name))), dpi=DPI)
        plt.close(fig)

    with open(TABLE_CSV, "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(table[0]))
        wr.writeheader()
        wr.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in row.items()} for row in table])
    md = markdown_table(table)
    with open(TABLE_MD, "w") as fh:
        fh.write("# Exp 1 resolution table, 15 Nov 2026: 3-sigma crossing per sweep run\n\n" + md)
    print("\n" + md)


if __name__ == "__main__":
    main()
