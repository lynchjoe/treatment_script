"""3-D plot of the logged phantom path in the breathing-loop (`resp`) arm rehearsal of 15 Nov 2026.

Arm-only rehearsal (simulated array): only the arm log is used. The logged path is `arm_log/p_m`
(phantom point, array frame), relative to its mean over the reference recording (home = end-exhale).
The commanded path is `phases/test/trajectory/p_m` (array frame, relative to home), sample i at
`stream_result.t_first` + i / rate. Tracking error is logged minus commanded at the same host time.
Data is read-only.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/resp_path_3d.py
"""
import json
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_FILE = "/Volumes/T7/VPETS_invitro/rehearsal_15Nov26/exp1/15Nov26/exp1_resp-r1-4c812eb1_live_10hz_133039.h5"
FIG_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

KIND_COLOR = {"inhale": "C3", "exhale": "C0", "dwell": "0.45"}
AXIS_LABEL = ("x, lateral", "y, cranio-caudal", "z, axial")


def load_resp(path: str) -> dict:
    """Read the logged and commanded phantom path of the test phase.

    :param path: run file.
    :returns: dict with t (s from test start), act_mm and cmd_mm (n, 3) on the arm-log samples of the
        test phase, kind (n,) segment kind per sample, plan_t / plan_mm (the commanded path at its own
        125 Hz), segments, meta.
    """
    with h5py.File(path, "r") as f:
        a = f["arm_log"]
        t_arm, p_m = a["host_t"][:], a["p_m"][:]
        sr = json.loads(f["phases/reference"].attrs["stream_result"])
        g = f["phases/test"]
        st = json.loads(g.attrs["stream_result"])
        meta = json.loads(g.attrs["trajectory_meta"])
        plan_mm = g["trajectory/p_m"][:] * 1e3                    # (n_plan, 3)
        rate_hz = float(g["trajectory"].attrs["rate_hz"])
    m_home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
    plan_t = np.arange(len(plan_mm)) / rate_hz
    m = (t_arm >= st["t_first"]) & (t_arm <= st["t_first"] + plan_t[-1])
    t = t_arm[m] - st["t_first"]
    act_mm = (p_m[m] - p_m[m_home].mean(0)) * 1e3                 # (n, 3)
    cmd_mm = np.stack([np.interp(t, plan_t, plan_mm[:, k]) for k in range(3)], 1)   # (n, 3)
    kind = np.full(len(t), "dwell", dtype=object)
    for s in meta["segments"]:
        kind[(t >= s["t0_s"]) & (t < s["t1_s"])] = s["kind"]
    return dict(t=t, act_mm=act_mm, cmd_mm=cmd_mm, kind=kind, plan_t=plan_t, plan_mm=plan_mm,
                segments=meta["segments"], meta=meta, name=os.path.basename(path))


def fig_resp(r: dict) -> plt.Figure:
    """Logged and commanded path in 3-D, with the three components and the tracking error against time.

    :param r: run from `load_resp`.
    :returns: the figure.
    """
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(4, 2, width_ratios=(1.25, 1))
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    ax3.plot(*r["plan_mm"].T, color="k", lw=0.8, ls="--", label="commanded")
    for s in r["segments"]:
        m = (r["t"] >= s["t0_s"]) & (r["t"] <= s["t1_s"])
        if s["kind"] != "dwell":
            ax3.plot(*r["act_mm"][m].T, color=KIND_COLOR[s["kind"]], lw=1.3,
                     label="logged, %s" % s["kind"] if s["cycle"] == 1 else None)
    ax3.scatter([0], [0], [0], color="k", s=45, marker="o", label="home (end-exhale)")
    ax3.scatter(*(np.array(r["meta"]["end_inhale_m"]) * 1e3), color="k", s=45, marker="^", label="commanded end-inhale")
    ax3.set_xlabel("x, lateral (mm)")
    ax3.set_ylabel("y, cranio-caudal (mm)")
    ax3.set_zlabel("z, axial (mm)")
    span = tuple(float(v) for v in np.ptp(r["plan_mm"], axis=0))
    ax3.set_box_aspect(span)                                      # tuple: see CLAUDE.md section 8
    ax3.view_init(elev=22, azim=-58)
    ax3.legend(fontsize=8, loc="upper left")
    ax3.set_title("phantom path, array frame, equal scale on all axes", fontsize=9)

    err = r["act_mm"] - r["cmd_mm"]                               # (n, 3)
    axes = [fig.add_subplot(gs[k, 1]) for k in range(4)]
    for k in range(3):
        axes[k].plot(r["plan_t"], r["plan_mm"][:, k], color="k", lw=0.8, ls="--", label="commanded")
        axes[k].plot(r["t"], r["act_mm"][:, k], color="C1", lw=1.2, label="logged")
        axes[k].set_ylabel("%s (mm)" % AXIS_LABEL[k], fontsize=8)
    axes[0].legend(fontsize=7, ncol=2, loc="upper right")
    axes[3].plot(r["t"], np.linalg.norm(err, axis=1), color="k", lw=1.2, label="3-D")
    for k in range(3):
        axes[3].plot(r["t"], err[:, k], lw=0.7, label="xyz"[k])
    axes[3].set_ylabel("logged - commanded (mm)", fontsize=8)
    axes[3].set_xlabel("time in test phase (s)")
    axes[3].legend(fontsize=7, ncol=4, loc="upper right")
    for a in axes:
        for s in r["segments"]:
            if s["kind"] != "dwell":
                a.axvspan(s["t0_s"], s["t1_s"], color=KIND_COLOR[s["kind"]], alpha=0.10, lw=0)
        a.set_xlim(0, r["plan_t"][-1])
    for a in axes[:3]:
        a.tick_params(labelbottom=False)
    fig.suptitle("breathing-loop arm rehearsal (%s): red = inhale, blue = exhale" % r["name"], fontsize=10)
    fig.tight_layout()
    return fig


def main() -> None:
    r = load_resp(RUN_FILE)
    fig = fig_resp(r)
    fig.savefig(os.path.join(FIG_DIR, "resp_rehearsal_path_3d.png"), dpi=130)
    plt.close(fig)
    act, err, t = r["act_mm"], r["act_mm"] - r["cmd_mm"], r["t"]
    e3 = np.linalg.norm(err, axis=1)
    print("logged range mm  x %+.2f..%+.2f  y %+.2f..%+.2f  z %+.2f..%+.2f" % tuple(np.ravel([act.min(0), act.max(0)], "F")))
    print("tracking error 3-D: peak %.2f mm at t = %.2f s, rms while moving %.2f mm" % (
        e3.max(), t[e3.argmax()], np.sqrt((e3[r["kind"] != "dwell"] ** 2).mean())))
    # lag: shift of the commanded y that best matches the logged y
    lags_s = np.arange(0, 0.2, 0.002)
    cost = [np.mean((act[:, 1] - np.interp(t - L, r["plan_t"], r["plan_mm"][:, 1])) ** 2) for L in lags_s]
    L = lags_s[int(np.argmin(cost))]
    res = act - np.stack([np.interp(t - L, r["plan_t"], r["plan_mm"][:, k]) for k in range(3)], 1)
    print("best-fit lag of logged behind commanded (y): %.0f ms; 3-D error left after that shift: peak %.2f mm, rms %.2f mm" % (
        L * 1e3, np.linalg.norm(res, axis=1).max(), np.sqrt((res ** 2).sum(1).mean())))
    print("turning point of each breath (logged y maximum) and rest position (last 1 s of each dwell), mm:")
    for s in r["segments"]:
        if s["kind"] == "inhale":
            m = (t >= s["t0_s"]) & (t < s["t0_s"] + 2.4)
            i = np.flatnonzero(m)[act[m, 1].argmax()]
            print("  breath %d  turn at t0 + %.3f s  x %+.3f y %+.3f z %+.3f" % (s["cycle"], t[i] - s["t0_s"], *act[i]))
        if s["kind"] == "dwell":
            m = (t >= s["t1_s"] - 1.0) & (t < s["t1_s"])
            print("  %-9s rest  x %+.3f y %+.3f z %+.3f" % (s["label"], *act[m].mean(0)))


if __name__ == "__main__":
    main()
