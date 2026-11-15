"""First look at the exp1 still-hold runs of 15 Nov 2026 (lateral x offsets, rotation angles).

Each run steps from home to an offset, holds, returns home, holds, with L2 recorded throughout.
A hold is a stretch where the PLANNED coordinate (`phases/test/trajectory`, sample i at
`stream_result.t_first` + i / rate) is constant for at least `HOLD_MIN_S`. Per hold: the logged
phantom state (`arm_log/p_m`, `rotvec`, array frame, home = mean over the reference recording) and
the L2 statistics over the last `USE_LAST_S`, plus the first `SKIP_S` for comparison. L2 is divided
by the reference waveform's energy. Medians and MAD-based widths are used because about 5 % of
pulses are the high (board 11) population. Writes `holds.csv` and figures; data is read-only.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/holds_first_look.py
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

from sweep_first_look import DATA_DIR, FIG_DIR, OUT_DIR, SLIP_L2, binned, host_l2, load_run

HOLD_FILES  = ("exp1_stair-lateral-x-r1-e00679de_live_100hz_114739.h5",
               "exp1_stair-rotation-r1-11d8c3e0_live_100hz_120058.h5")
SWEEP_FILES = {"lateral x": "exp1_stair-lateral-x-sweep-r1-cfcd8145_live_100hz_105001.h5",   # 0.2 mm/s
               "rotation":  "exp1_stair-rotation-sweep-r1-683e8ab2_live_100hz_105901.h5"}    # 0.2 deg/s

HOLD_MIN_S  = 12.0              # s, planned-constant stretch that counts as a hold
SKIP_S      = 5.0               # s, start of a hold left out of its level
USE_LAST_S  = 10.0              # s, end of a hold used as its level
MAD_TO_STD  = 1.4826            # -, MAD to std for a normal distribution


def load_holds(path: str) -> dict:
    """Read one hold run and reduce each hold to a row.

    Row keys: level (planned, mm or deg; 0 = home), visit time t_mid (s from test start), d (logged
    swept coordinate, mm or deg), fid_um (logged fiducial x, y, z), ang_mdeg (logged rotation
    x, y, z, millidegrees), d_std (std of the logged coordinate), l2_med / l2_w (median and
    MAD-based width, last `USE_LAST_S`), l2_first (median of the first `SKIP_S`), l2_halves
    (medians of the two halves of the used window), slip (fraction of pulses more than 0.06 above
    the median), n.

    :param path: run file.
    :returns: dict with motion, unit, rows, floor_ref, floor_end, t, l2, d (per pulse).
    """
    with h5py.File(path, "r") as f:
        g = f["phases/test"]
        meta = json.loads(g.attrs["trajectory_meta"])
        rot = meta["dof"] == "rotation"
        axis = np.array(meta["axis"], float)
        a = f["arm_log"]
        t_arm, p_m, rv = a["host_t"][:], a["p_m"][:], a["rotvec"][:]
        ref_g = f["phases/reference"]
        sr = json.loads(ref_g.attrs["stream_result"])
        m_home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
        p_um = (p_m - p_m[m_home].mean(0)) * 1e6             # (n, 3)
        ang_deg = np.rad2deg(rv - rv[m_home].mean(0))        # (n, 3)
        ref = ref_g["live_reference/wf"][:]
        e_ref = (ref.astype(np.float64) ** 2).sum()
        floor_ref = np.delete(host_l2(ref_g["wfs/interrogation"], ref), int(ref_g["live_reference"].attrs["index"]))
        floor_end = host_l2(f["phases/drift/wfs/interrogation"], ref)
        t = g["live/host_t"][:]
        l2 = g["live/score"][:].astype(float) / e_ref
        st = json.loads(g.attrs["stream_result"])
        rate = float(g["trajectory"].attrs["rate_hz"])
        plan = (np.rad2deg(g["trajectory/rotvec"][:]) if rot else g["trajectory/p_m"][:] * 1e3) @ axis   # deg or mm
    coord = (ang_deg @ axis) if rot else (p_um @ axis) * 1e-3
    # planned-constant stretches
    change = np.flatnonzero(np.abs(np.diff(plan)) > 1e-9)
    starts = np.concatenate([[0], change + 1])
    ends = np.concatenate([change, [len(plan) - 1]])
    rows = []
    for i0, i1 in zip(starts, ends):
        if (i1 - i0) / rate < HOLD_MIN_S:
            continue
        h0, h1 = st["t_first"] + i0 / rate, st["t_first"] + i1 / rate
        use = (t >= h1 - USE_LAST_S) & (t <= h1)
        first = (t >= h0) & (t < h0 + SKIP_S)
        ma = (t_arm >= h1 - USE_LAST_S) & (t_arm <= h1)
        v = l2[use]
        med = np.median(v)
        half = len(v) // 2
        rows.append(dict(
            level=float(np.round(plan[i0] - plan[0], 4)), t_mid=0.5 * (h0 + h1) - st["t_first"], hold_s=h1 - h0,
            d=coord[ma].mean(), d_std=coord[ma].std(), fid_um=p_um[ma].mean(0), ang_mdeg=ang_deg[ma].mean(0) * 1e3,
            l2_med=med, l2_w=MAD_TO_STD * np.median(np.abs(v - med)), l2_first=np.median(l2[first]),
            l2_halves=(np.median(v[:half]), np.median(v[half:])), slip=np.mean(v > med + SLIP_L2), n=len(v)))
    return dict(name=os.path.basename(path), motion="rotation" if rot else "lateral x", rot=rot, unit="deg" if rot else "mm",
                rows=rows, floor_ref=floor_ref, floor_end=floor_end, t=t - st["t_first"], l2=l2,
                d=np.interp(t, t_arm, coord), gap_lost_s=float(np.diff(t)[np.diff(t) > 0.025].sum()))


def fig_holds(h: dict, sweep: dict) -> plt.Figure:
    """Hold levels against the logged offset, with the slow sweep's median curve, and the time course.

    :param h: run from `load_holds`.
    :param sweep: the slow sweep of the same motion, from `sweep_first_look.load_run`.
    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    rows = h["rows"]
    d = np.array([r["d"] for r in rows])
    med = np.array([r["l2_med"] for r in rows])
    w = np.array([r["l2_w"] for r in rows])
    home = np.array([r["level"] == 0 for r in rows])
    m = sweep["seg"] >= 0
    lim = 0.5 if not h["rot"] else 0.4
    c, smed, lo, hi, n = binned(sweep["d"][m], sweep["l2"][m], np.linspace(-lim, lim, 41))
    for a in ax[:2]:
        a.fill_between(c, lo, hi, color="0.85", label="slow sweep, 10th to 90th percentile")
        a.plot(c, smed, color="0.5", lw=1, label="slow sweep, median")
        a.errorbar(d[~home], med[~home], yerr=w[~home], fmt="o", ms=4, color="C1", label="offset holds (median, MAD width)")
        a.errorbar(d[home], med[home], yerr=w[home], fmt="s", ms=4, color="C0", label="home holds")
        a.set_xlabel("logged %s during the hold (%s)" % ("angle" if h["rot"] else "x offset", h["unit"]))
        a.set_ylabel("L2 / reference energy")
    fl = h["floor_ref"]
    ax[0].axhline(fl.mean() + 5 * fl.std(), color="k", ls=":", lw=0.8, label="ref floor + 5 std, all pulses")
    fb = fl[fl < SLIP_L2]
    ax[0].axhline(fb.mean() + 5 * fb.std(), color="C2", ls=":", lw=0.8, label="ref floor + 5 std, normal pulses")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=7)
    ax[1].set_xlim(-0.1 if not h["rot"] else -0.03, 0.1 if not h["rot"] else 0.03)
    ax[1].set_ylim(0, 0.12)
    ax[1].set_title("home holds", fontsize=9)
    ax[2].plot(h["t"], h["l2"], ".", ms=1, color="0.6")
    for r in rows:
        ax[2].plot([r["t_mid"] - r["hold_s"] / 2, r["t_mid"] + r["hold_s"] / 2], [r["l2_med"]] * 2, color="C0" if r["level"] == 0 else "C1", lw=2)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("time in test phase (s)")
    ax[2].set_ylabel("L2 / reference energy")
    fig.suptitle("%s still holds (%s)" % (h["motion"], h["name"]), fontsize=10)
    fig.tight_layout()
    return fig


def main() -> None:
    table = []
    for name in HOLD_FILES:
        h = load_holds(os.path.join(DATA_DIR, name))
        sweep = load_run(os.path.join(DATA_DIR, SWEEP_FILES[h["motion"]]))
        fig = fig_holds(h, sweep)
        fig.savefig(os.path.join(FIG_DIR, "holds_%s.png" % h["motion"].replace(" ", "_")), dpi=120)
        plt.close(fig)
        fl, fe = h["floor_ref"], h["floor_end"]
        print("\n%s  %d holds | ref floor all %.4f+-%.4f normal %.4f+-%.4f | end floor normal %.4f | pulsing lost %.2f s" % (
            h["name"], len(h["rows"]), fl.mean(), fl.std(), fl[fl < SLIP_L2].mean(), fl[fl < SLIP_L2].std(), fe[fe < SLIP_L2].mean(), h["gap_lost_s"]))
        print(" level   t_mid  logged  (std)   fid x   y   z um | rot x  y  z mdeg | L2 med  width  first5s  half1  half2  slip%")
        for r in sorted(h["rows"], key=lambda r: (r["level"], r["t_mid"])):
            print("%+6.2f  %6.0f  %+7.4f %.4f  %+5.0f %+4.0f %+4.0f | %+4.0f %+4.0f %+4.0f | %.4f %.4f  %.4f  %.4f %.4f  %4.1f" % (
                r["level"], r["t_mid"], r["d"], r["d_std"], *r["fid_um"], *r["ang_mdeg"], r["l2_med"], r["l2_w"], r["l2_first"], *r["l2_halves"], 100 * r["slip"]))
            table.append(dict(motion=h["motion"], unit=h["unit"], level=r["level"], t_mid_s=round(r["t_mid"], 1), logged=r["d"], logged_std=r["d_std"],
                              fid_x_um=r["fid_um"][0], fid_y_um=r["fid_um"][1], fid_z_um=r["fid_um"][2],
                              rot_x_mdeg=r["ang_mdeg"][0], rot_y_mdeg=r["ang_mdeg"][1], rot_z_mdeg=r["ang_mdeg"][2],
                              l2_median=r["l2_med"], l2_width=r["l2_w"], l2_first5s=r["l2_first"], l2_half1=r["l2_halves"][0], l2_half2=r["l2_halves"][1],
                              slip_frac=r["slip"], n=r["n"]))
    with open(os.path.join(OUT_DIR, "holds.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(table[0]))
        w.writeheader()
        w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in row.items()} for row in table])


if __name__ == "__main__":
    main()
