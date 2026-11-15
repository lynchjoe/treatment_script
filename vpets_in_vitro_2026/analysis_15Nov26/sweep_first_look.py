"""First look at the exp1 through-home sweep runs of 15 Nov 2026 (phantom on the arm, liver array).

Per run: the at-rest L2 floor (reference phase and end-of-run recording, both scored on the host
against the boards' reference waveform), L2 against the logged phantom displacement, and the
displacement at which L2 leaves the floor on each half pass. Writes PNG figures and two CSV tables
next to this file. Opens the run files read-only and writes nothing under the data folder.

L2 is always divided by the energy of the boards' reference waveform, so 0 is a perfect match and
2 is what two uncorrelated echoes of equal energy give. Displacement is the LOGGED phantom point
(`arm_log/p_m`, array frame) minus its mean over the reference recording, read at each pulse's
arrival stamp `live/host_t`; pulse count x period is not used (it drifts late when the host stalls).

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/sweep_first_look.py
"""
import csv
import glob
import json
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR    = "/Volumes/T7/VPETS_invitro/exp1/15Nov26"
OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
FIG_DIR     = os.path.join(OUT_DIR, "figures")

K_SIGMA     = (3.0, 5.0)        # -, candidate thresholds: floor mean + k x floor std
N_CONSEC    = 2                 # pulses, consecutive pulses above threshold that count as "left the floor"
SEARCH_MM   = 1.5               # mm, half-pass search range from home (translation)
SEARCH_DEG  = 1.5               # deg, half-pass search range from home (rotation)
SLIP_L2     = 0.06              # -, still pulses above this are the second floor population (see floor_outliers.py)

AXIS_NAME   = {(0, 0, 1): "axial", (1, 0, 0): "lateral x", (0, 1, 0): "lateral y"}


def host_l2(wfs: h5py.Dataset, ref: np.ndarray, chunk: int = 100) -> np.ndarray:
    """L2 of each stored pulse against the reference waveform, divided by the reference energy.

    :param wfs: stored waveforms.
    :type wfs: int16 dataset (n_pls, n_ch, n_sample)
    :param ref: the boards' reference waveform.
    :type ref: (n_ch, n_sample)
    :returns: normalised L2 per pulse.
    :rtype: float64 (n_pls,)
    """
    ref = ref.astype(np.float64)
    e_ref = (ref ** 2).sum()
    out = np.empty(wfs.shape[0])
    for i0 in range(0, wfs.shape[0], chunk):
        w = wfs[i0:i0 + chunk].astype(np.float64)  # (n, n_ch, n_sample)
        out[i0:i0 + chunk] = ((w - ref[None]) ** 2).sum((1, 2)) / e_ref
    return out


def load_run(path: str) -> dict:
    """Read one sweep run into plain arrays.

    Keys: name, motion, rot, rate_hz, speed (mm/s or deg/s), unit, extent, t_arm, p_um (n, 3 array
    frame, home-subtracted), ang_deg (n, 3), t, l2 (test phase, per pulse), d (swept coordinate at
    each pulse, mm or deg), fid_um (pulse, 3), seg (per pulse: pass index or -1), sgn (pass
    direction), floor_ref / floor_end (host L2 of the still sets, the reference pulse itself
    removed), floor_ref_body / floor_end_body (the same without the pulses above `SLIP_L2`),
    end_off_um (rest offset of the end recording from home, array frame), gaps.

    :param path: run file.
    :returns: the run.
    """
    with h5py.File(path, "r") as f:
        g = f["phases/test"]
        meta = json.loads(g.attrs["trajectory_meta"])
        rot = meta.get("dof") == "rotation"
        axis = np.array(meta["axis"], float)
        a = f["arm_log"]
        t_arm = a["host_t"][:]
        p_m = a["p_m"][:]                        # (n, 3) array frame
        rv = a["rotvec"][:]                      # (n, 3) array frame
        ref_g = f["phases/reference"]
        sr = json.loads(ref_g.attrs["stream_result"])
        m_home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
        p_um = (p_m - p_m[m_home].mean(0)) * 1e6
        ang_deg = np.rad2deg(rv - rv[m_home].mean(0))
        sd = json.loads(f["phases/drift"].attrs["stream_result"])
        m_end = (t_arm >= sd["t_first"]) & (t_arm <= sd["t_last"])

        ref = ref_g["live_reference/wf"][:]
        e_ref = (ref.astype(np.float64) ** 2).sum()
        i_ref = int(ref_g["live_reference"].attrs["index"])
        floor_ref = np.delete(host_l2(ref_g["wfs/interrogation"], ref), i_ref)
        floor_end = host_l2(f["phases/drift/wfs/interrogation"], ref)

        t = g["live/host_t"][:]
        l2 = g["live/score"][:].astype(float) / e_ref
        coord = (ang_deg @ axis) if rot else (p_um @ axis) * 1e-3   # deg or mm
        d = np.interp(t, t_arm, coord)
        fid_um = np.stack([np.interp(t, t_arm, p_um[:, i]) for i in range(3)], 1)

        # pass index per pulse from the trajectory's own clock (first setpoint + i / rate)
        t0 = json.loads(g.attrs["stream_result"])["t_first"]
        seg = np.full(len(t), -1)
        sgn = []
        for s in meta["segments"]:
            if s["kind"] != "pass":
                continue
            seg[(t >= t0 + s["t0_s"]) & (t < t0 + s["t1_s"])] = len(sgn)
            sgn.append(s["direction"])
        rate_hz = float(g.attrs["prf_hz"])
        return dict(
            name=os.path.basename(path), hhmm=os.path.basename(path)[-9:-5],
            motion="rotation" if rot else AXIS_NAME[tuple(int(x) for x in axis)], rot=rot, axis=axis,
            rate_hz=rate_hz, unit="deg" if rot else "mm",
            speed=np.rad2deg(meta["speed_rad_s"]) if rot else meta["speed_m_s"] * 1e3,
            extent=np.rad2deg(meta["extent_rad"]) if rot else meta["extent_m"] * 1e3,
            t_arm=t_arm, p_um=p_um, ang_deg=ang_deg, t=t, l2=l2, d=d, fid_um=fid_um,
            seg=seg, sgn=np.array(sgn), floor_ref=floor_ref, floor_end=floor_end,
            floor_ref_body=floor_ref[floor_ref < SLIP_L2], floor_end_body=floor_end[floor_end < SLIP_L2],
            end_off_um=p_um[m_end].mean(0), home_std_um=p_um[m_home].std(0),
            gap_max_ms=np.diff(t).max() * 1e3, n_gaps=int((np.diff(t) > 2.5 / rate_hz).sum()),
        )


def leave_floor(x: np.ndarray, l2: np.ndarray, thr: float) -> float:
    """Distance from home at which L2 leaves the floor, walking away from home along one half pass.

    `x` is the distance from home (>= 0), ordered from home outward. The answer is the first point
    where L2 is above `thr` for `N_CONSEC` pulses in a row, linearly interpolated back to the
    threshold from the pulse before. NaN when the half pass never crosses; 0 when its first pulse
    (the one nearest home) is already above, i.e. the pass never reached the floor.

    :param x: distance from home, ascending.
    :type x: (n,) mm or deg
    :param l2: normalised L2 at those pulses.
    :param thr: threshold on normalised L2.
    :returns: distance in the unit of `x`.
    """
    above = l2 > thr
    run = above.copy()
    for j in range(1, N_CONSEC):
        run[:-j] &= above[j:]
        run[-j:] = False
    hit = np.flatnonzero(run)
    if hit.size == 0:
        return np.nan
    i = hit[0]
    if i == 0:
        return 0.0
    return float(x[i - 1] + (thr - l2[i - 1]) * (x[i] - x[i - 1]) / (l2[i] - l2[i - 1]))


def half_passes(r: dict) -> list:
    """Split every pass at its home crossing into an inbound and an outbound half.

    The crossing is where the LOGGED coordinate changes sign, so distances are from logged home,
    not from the L2 minimum.

    :param r: run from `load_run`.
    :returns: list of dicts (pass, direction, kind "in" | "out", x ascending from home, l2, d_min:
              signed coordinate of the pass's lowest L2 within the search range).
    """
    lim = SEARCH_DEG if r["rot"] else SEARCH_MM
    out = []
    for k, sg in enumerate(r["sgn"]):
        m = (r["seg"] == k) & (np.abs(r["d"]) < lim)
        if m.sum() < 4:
            continue
        d, l2 = r["d"][m], r["l2"][m]
        d_min = float(d[np.argmin(l2)])
        before = d * sg < 0                       # pulses before the crossing, in time order
        out.append(dict(k=k, sgn=sg, kind="in", x=-d[before][::-1] * sg, l2=l2[before][::-1], d_min=d_min))
        out.append(dict(k=k, sgn=sg, kind="out", x=d[~before] * sg, l2=l2[~before], d_min=d_min))
    return out


def resolution_rows(r: dict) -> list:
    """Leave-the-floor distance of every half pass for each candidate threshold.

    :param r: run from `load_run`.
    :returns: one dict per (floor, k, kind) with the per-pass distances and their summary.
    """
    hp = half_passes(r)
    rows = []
    for floor_name in ("ref", "end", "ref_body", "end_body"):
        fl = r["floor_" + floor_name]
        for k in K_SIGMA:
            thr = fl.mean() + k * fl.std()
            for kind in ("out", "in"):
                x = np.array([leave_floor(h["x"], h["l2"], thr) for h in hp if h["kind"] == kind])
                ok = np.isfinite(x) & (x > 0)
                rows.append(dict(
                    floor=floor_name, k=k, kind=kind, thr=thr, n=len(x), n_at_floor=int(ok.sum()),
                    n_never_at_floor=int((x == 0).sum()), x=x,
                    med=np.median(x[ok]) if ok.any() else np.nan,
                    q25=np.percentile(x[ok], 25) if ok.any() else np.nan,
                    q75=np.percentile(x[ok], 75) if ok.any() else np.nan))
    return rows


def binned(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple:
    """Median and 10th / 90th percentile of y in bins of x.

    :returns: (centres, median, p10, p90, n), NaN where a bin is empty.
    """
    c = 0.5 * (edges[:-1] + edges[1:])
    med, lo, hi, n = (np.full(len(c), np.nan) for _ in range(4))
    idx = np.digitize(x, edges) - 1
    for i in range(len(c)):
        v = y[idx == i]
        n[i] = v.size
        if v.size:
            med[i], lo[i], hi[i] = np.median(v), np.percentile(v, 10), np.percentile(v, 90)
    return c, med, lo, hi, n


def offaxis_std_um(r: dict) -> float:
    """Std of the logged fiducial motion that is NOT the swept coordinate, over the passes.

    Translation: the two components perpendicular to the sweep axis (norm). Rotation: all three.

    :param r: run from `load_run`.
    :returns: um.
    """
    m = r["seg"] >= 0
    fid = r["fid_um"][m]
    if not r["rot"]:
        fid = fid - np.outer(fid @ r["axis"], r["axis"])
    return float(np.sqrt((fid ** 2).sum(1).mean()))


def fig_run(r: dict, rows: list) -> plt.Figure:
    """One run: L2 against the logged swept coordinate, full range and near home, with both floors.

    :param r: run from `load_run`.
    :param rows: `resolution_rows(r)`.
    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    m = r["seg"] >= 0
    vel = np.zeros(len(r["d"]))
    vel[m] = r["sgn"][r["seg"][m]]
    outb = m & (r["d"] * vel > 0)
    inb = m & (r["d"] * vel < 0)
    for a, lim in zip(ax[:2], (r["extent"] * 1.05, 0.4)):
        a.plot(r["d"][inb], r["l2"][inb], ".", ms=2, color="C0", label="inbound (toward home)")
        a.plot(r["d"][outb], r["l2"][outb], ".", ms=2, color="C1", label="outbound")
        a.set_xlim(-lim, lim)
        a.set_xlabel("logged %s from home (%s)" % ("angle" if r["rot"] else "displacement", r["unit"]))
        a.set_ylabel("L2 / reference energy")
    ax[0].set_yscale("log")
    ax[0].legend(loc="lower right", markerscale=4, fontsize=8)
    near = m & (np.abs(r["d"]) < 0.4)
    ax[1].set_ylim(0, max(0.3, np.percentile(r["l2"][near], 90)) if near.any() else 1)
    for row, ls in zip([x for x in rows if x["kind"] == "out" and x["floor"] == "ref"], ("--", ":")):
        ax[1].axhline(row["thr"], color="k", ls=ls, lw=0.8, label="ref floor + %g std, all pulses" % row["k"])
    for row, ls in zip([x for x in rows if x["kind"] == "out" and x["floor"] == "ref_body"], ("--", ":")):
        ax[1].axhline(row["thr"], color="C2", ls=ls, lw=0.8, label="ref floor + %g std, body only" % row["k"])
    ax[1].axhline(r["floor_end"].mean(), color="C3", lw=0.8, label="end-of-run floor mean")
    ax[1].legend(fontsize=8, loc="upper center")
    bins = np.linspace(0, 0.15, 60)
    ax[2].hist(r["floor_ref"], bins, alpha=0.6, label="reference phase (n %d)" % len(r["floor_ref"]))
    ax[2].hist(r["floor_end"], bins, alpha=0.6, label="end of run (n %d)" % len(r["floor_end"]))
    ax[2].set_yscale("log")
    ax[2].set_xlabel("L2 / reference energy, arm still")
    ax[2].set_ylabel("pulses")
    ax[2].legend(fontsize=8)
    fig.suptitle("%s  %g Hz  %g %s/s  (%s)" % (r["motion"], r["rate_hz"], r["speed"], r["unit"], r["name"]), fontsize=10)
    fig.tight_layout()
    return fig


def fig_overview(runs: list) -> plt.Figure:
    """All translation runs: median L2 against |logged displacement|, one panel per axis.

    :param runs: runs from `load_run`.
    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    edges = np.concatenate([np.arange(0, 0.2, 0.01), np.arange(0.2, 1.0, 0.05), np.arange(1.0, 3.11, 0.1)])
    for a, motion in zip(ax, ("axial", "lateral x", "lateral y")):
        for r in [x for x in runs if x["motion"] == motion]:
            m = r["seg"] >= 0
            c, med, lo, hi, n = binned(np.abs(r["d"][m]), r["l2"][m], edges)
            a.plot(c, med, "-", lw=1.2, label="%s  %g Hz  %g mm/s" % (r["hhmm"], r["rate_hz"], r["speed"]))
        fl = np.concatenate([x["floor_ref"] for x in runs if x["motion"] == motion])
        a.axhline(fl.mean() + 5 * fl.std(), color="k", ls=":", lw=0.8, label="ref floor + 5 std, all pulses")
        fb = fl[fl < SLIP_L2]
        a.axhline(fb.mean() + 5 * fb.std(), color="C2", ls=":", lw=0.8, label="ref floor + 5 std, body only")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.005, 3.1)
        a.set_title(motion); a.set_xlabel("|logged displacement from home| (mm)"); a.legend(fontsize=8)
    ax[0].set_ylabel("median L2 / reference energy")
    fig.tight_layout()
    return fig


def fig_rotation(r: dict) -> plt.Figure:
    """Rotation run: L2 against logged angle and against the logged fiducial displacement.

    :param r: rotation run from `load_run`.
    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    m = r["seg"] >= 0
    fid = np.linalg.norm(r["fid_um"], axis=1)
    s = ax[0].scatter(r["d"][m], r["l2"][m], s=3, c=fid[m], cmap="viridis", vmax=np.percentile(fid[m], 98))
    fig.colorbar(s, ax=ax[0], label="|fiducial displacement| (um)")
    ax[0].set_xlabel("logged angle from home (deg)"); ax[0].set_ylabel("L2 / reference energy"); ax[0].set_yscale("log")
    s = ax[1].scatter(fid[m], r["l2"][m], s=3, c=np.abs(r["d"][m]), cmap="plasma")
    fig.colorbar(s, ax=ax[1], label="|angle| (deg)")
    ax[1].set_xlabel("|logged fiducial displacement| (um)"); ax[1].set_yscale("log")
    tt = r["t"][m] - r["t"][m][0]
    for i, lab in enumerate(("x", "y", "z (axial)")):
        ax[2].plot(tt, r["fid_um"][m, i], lw=0.6, label=lab)
    ax[2].plot(tt, r["d"][m] * 50, "k", lw=0.5, alpha=0.5, label="angle x 50 um/deg")
    ax[2].set_xlabel("time in test phase (s)"); ax[2].set_ylabel("logged fiducial displacement (um)"); ax[2].legend(fontsize=8)
    fig.suptitle("rotation  %g Hz  %g deg/s  (%s)" % (r["rate_hz"], r["speed"], r["name"]), fontsize=10)
    fig.tight_layout()
    return fig


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    runs = [load_run(p) for p in sorted(glob.glob(os.path.join(DATA_DIR, "exp1_*.h5")))]
    runs.sort(key=lambda r: (("axial", "lateral x", "lateral y", "rotation").index(r["motion"]), r["hhmm"]))
    floor_tab, res_tab = [], []
    for r in runs:
        rows = resolution_rows(r)
        hp = half_passes(r)
        dmin = np.array([h["d_min"] for h in hp if h["kind"] == "out"])
        sg = np.array([h["sgn"] for h in hp if h["kind"] == "out"])
        l2min = np.array([min(h["l2"].min(), g["l2"].min()) for h, g in zip(hp[0::2], hp[1::2])])
        fr, fe = r["floor_ref"], r["floor_end"]
        step = r["speed"] / r["rate_hz"]
        floor_tab.append(dict(
            run=r["hhmm"], motion=r["motion"], rate_hz=r["rate_hz"], speed=r["speed"], unit=r["unit"],
            ref_n=len(fr), ref_mean=fr.mean(), ref_median=np.median(fr), ref_std=fr.std(), ref_p99=np.percentile(fr, 99), ref_max=fr.max(),
            ref_slip_frac=np.mean(fr > SLIP_L2), ref_body_mean=r["floor_ref_body"].mean(), ref_body_std=r["floor_ref_body"].std(),
            end_slip_frac=np.mean(fe > SLIP_L2), end_body_mean=r["floor_end_body"].mean(), end_body_std=r["floor_end_body"].std(),
            test_offaxis_std_um=offaxis_std_um(r),
            end_n=len(fe), end_mean=fe.mean(), end_median=np.median(fe), end_std=fe.std(), end_max=fe.max(),
            end_off_x_um=r["end_off_um"][0], end_off_y_um=r["end_off_um"][1], end_off_z_um=r["end_off_um"][2],
            cross_l2min_median=np.median(l2min), cross_l2min_max=l2min.max(),
            dmin_plus=np.mean(dmin[sg > 0]), dmin_minus=np.mean(dmin[sg < 0]), dmin_std=dmin.std(),
            step_per_pulse=step, gap_max_ms=r["gap_max_ms"], n_gaps=r["n_gaps"]))
        for row in rows:
            res_tab.append(dict(run=r["hhmm"], motion=r["motion"], rate_hz=r["rate_hz"], speed=r["speed"], unit=r["unit"],
                                **{k: v for k, v in row.items() if k != "x"}))
        fig = fig_run(r, rows)
        fig.savefig(os.path.join(FIG_DIR, "run_%s_%s_%gHz.png" % (r["hhmm"], r["motion"].replace(" ", "_"), r["rate_hz"])), dpi=110)
        plt.close(fig)
        if r["rot"]:
            fig = fig_rotation(r)
            fig.savefig(os.path.join(FIG_DIR, "rotation_%s_%gHz.png" % (r["hhmm"], r["rate_hz"])), dpi=110)
            plt.close(fig)
    fig = fig_overview(runs)
    fig.savefig(os.path.join(FIG_DIR, "overview_translation.png"), dpi=120)
    plt.close(fig)
    for name, tab in (("floors.csv", floor_tab), ("resolution.csv", res_tab)):
        with open(os.path.join(OUT_DIR, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(tab[0]))
            w.writeheader()
            w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in row.items()} for row in tab])

    print("FLOORS (L2 / reference energy)")
    for x in floor_tab:
        print("%s %-9s %3g Hz %g %s/s | ref all %.4f+-%.4f body %.4f+-%.4f slip %.1f%% | end all %.4f+-%.4f body %.4f+-%.4f slip %.1f%% off um (%.0f %.0f %.0f) | crossing min L2 med %.4f max %.4f | L2-min at %+.3f (+pass) %+.3f (-pass) sd %.3f %s | step %.3f | off-axis rms %.0f um | gaps %d max %.0f ms" % (
            x["run"], x["motion"], x["rate_hz"], x["speed"], x["unit"], x["ref_mean"], x["ref_std"], x["ref_body_mean"], x["ref_body_std"], 100 * x["ref_slip_frac"],
            x["end_mean"], x["end_std"], x["end_body_mean"], x["end_body_std"], 100 * x["end_slip_frac"], x["end_off_x_um"], x["end_off_y_um"], x["end_off_z_um"],
            x["cross_l2min_median"], x["cross_l2min_max"], x["dmin_plus"], x["dmin_minus"], x["dmin_std"], x["unit"], x["step_per_pulse"], x["test_offaxis_std_um"], x["n_gaps"], x["gap_max_ms"]))
    print("\nRESOLUTION: median [q25, q75] over half passes; (n at floor / never at floor)")
    for x in res_tab:
        print("%s %-9s %3g Hz %g | %-8s floor +%g sd thr %.4f %-3s | %.3f [%.3f, %.3f] %s (%d / %d of %d)" % (
            x["run"], x["motion"], x["rate_hz"], x["speed"], x["floor"], x["k"], x["thr"], x["kind"], x["med"], x["q25"], x["q75"], x["unit"],
            x["n_at_floor"], x["n_never_at_floor"], x["n"]))


if __name__ == "__main__":
    main()
