"""L2 over time for the exp2 (breathing loop) and exp3 (cone pivot) full-waveform runs of 15 Nov 2026.

A look at whether the traces are clean, not an analysis. Per pulse, L2 = sum over channels and
samples of (waveform - reference)^2 / reference energy, with the reference the per-sample MEDIAN of
the still (reference-phase) waveforms. Pulse times: `segments/host_t_after` of the phase plus the
board timestamps of channel 0 relative to its first pulse (one channel only: each board's clock has
its own zero). The start latency of the array program is unmeasured, so L2 and the arm log can be
offset by some tens of ms. Motion is the arm log (`arm_log/p_m`, `rotvec`, array frame) relative to
its mean over the reference recording.

Board-11 slip pulses (that board's channels one sample early or late) are flagged by comparing each
pulse's board-11 channels with the mean of its two neighbours at shifts of -1, 0, +1 sample: a slip
is a pulse matching better by `SLIP_RATIO` at +-1 than at 0. The test cannot fire where the echo
changes a lot between pulses, so it undercounts during fast motion. Data is read-only.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/raw_l2_trace.py
"""
import json
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_FILES  = ("/Volumes/T7/VPETS_invitro/exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5",
              "/Volumes/T7/VPETS_invitro/exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5",
              "/Volumes/T7/VPETS_invitro/exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_144756.h5",
              "/Volumes/T7/VPETS_invitro/exp3/15Nov26/exp3_cone-r1-aa8a4629_raw_100hz_145013.h5")
FIG_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

SLIP_BOARD = 11                 # -, `channels/board` index of the board that slips
SLIP_RATIO = 0.5                # -, cost at +-1 sample over cost at 0 below which a pulse is a slip
CHUNK      = 200                # pulses read at a time
HOME_UM    = 50.0               # um, exp2: phantom counted as back at home within this distance
HOME_DEG   = 0.02               # deg, exp3: same for the tilt


def phase_l2(g: h5py.Group, ref: np.ndarray, m_b: np.ndarray) -> tuple:
    """L2 against the reference and the board-slip flag for every pulse of a phase.

    :param g: phase group (`phases/reference` or `phases/test`).
    :param ref: reference waveform, (n_ch, n_sample) float32.
    :param m_b: (n_ch,) bool, channels of the slipping board.
    :returns: (l2 (n,), l2 without that board's channels (n,), slip (n,) bool, max |sample| (n,)).
    """
    d = g["wfs/interrogation"]
    n = d.shape[0]
    e_ref, e_rest = (ref.astype(np.float64) ** 2).sum(), (ref[~m_b].astype(np.float64) ** 2).sum()
    l2, l2_rest, peak = np.empty(n), np.empty(n), np.empty(n)
    wb = np.empty((n, int(m_b.sum()), d.shape[2]), np.float32)        # (n, n_ch_board, n_sample)
    for i in range(0, n, CHUNK):
        w = d[i:i + CHUNK].astype(np.float32)                         # (chunk, n_ch, n_sample)
        r2 = ((w - ref[None]) ** 2).sum(2, dtype=np.float64)          # (chunk, n_ch)
        l2[i:i + CHUNK] = r2.sum(1) / e_ref
        l2_rest[i:i + CHUNK] = r2[:, ~m_b].sum(1) / e_rest
        peak[i:i + CHUNK] = np.abs(w).max((1, 2))
        wb[i:i + CHUNK] = w[:, m_b]
    nb = 0.5 * (wb[:-2] + wb[2:])                                     # neighbour mean for pulses 1..n-2
    cost = {s: ((np.roll(wb[1:-1], s, axis=2)[:, :, 2:-2] - nb[:, :, 2:-2]) ** 2).sum((1, 2), dtype=np.float64) for s in (-1, 0, 1)}
    slip = np.zeros(n, bool)
    slip[1:-1] = np.minimum(cost[-1], cost[1]) < SLIP_RATIO * cost[0]
    return l2, l2_rest, slip, peak


def load_trace(path: str) -> dict:
    """Compute the L2 trace of both phases of a run and read the arm motion.

    :param path: run file.
    :returns: dict with, per phase name, t (s, host clock minus t0), l2, l2_rest, slip, peak, dt_ms
        (board period), page_t (time of the first pulse of each fetch page after the first); and
        t_arm, p_um (n, 3), tilt_deg (n,), kind ("resp" or "cone_pivot"), name.
    """
    out = dict(name=os.path.basename(path))
    with h5py.File(path, "r") as f:
        m_b = f["channels/board"][:] == SLIP_BOARD
        gr = f["phases/reference"]
        ref = np.median(gr["wfs/interrogation"][:], axis=0).astype(np.float32)   # (n_ch, n_sample)
        t0 = float(gr["segments/host_t_after"][0])
        for ph in ("reference", "test"):
            g = f["phases"][ph]
            l2, l2_rest, slip, peak = phase_l2(g, ref, m_b)
            bt = g["board_t"][:, 0]
            t = float(g["segments/host_t_after"][0]) + (bt - bt[0]) - t0
            n_page = np.cumsum(g["pages/n"][:])[:-1]
            out[ph] = dict(t=t, l2=l2, l2_rest=l2_rest, slip=slip, peak=peak, dt_ms=np.diff(bt) * 1e3,
                           page_t=t[n_page[n_page < len(t)]], page_i=n_page)
        a = f["arm_log"]
        t_arm, p_m, rv = a["host_t"][:], a["p_m"][:], a["rotvec"][:]
        sr = json.loads(gr.attrs["stream_result"])
        out["kind"] = json.loads(f["phases/test"].attrs["trajectory_meta"])["kind"]
    m_home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
    out["t_arm"] = t_arm - t0
    out["p_um"] = (p_m - p_m[m_home].mean(0)) * 1e6                   # (n, 3)
    out["tilt_deg"] = np.rad2deg(np.linalg.norm(rv - rv[m_home].mean(0), axis=1))
    return out


def fig_trace(r: dict) -> plt.Figure:
    """L2 over time for the still and motion phases, with the logged arm motion under it.

    :param r: run from `load_trace`.
    :returns: the figure.
    """
    cone = r["kind"] == "cone_pivot"
    fig, ax = plt.subplots(3 if cone else 2, 1, figsize=(17, 9.5 if cone else 7.5), sharex=True,
                           gridspec_kw=dict(height_ratios=(2.2, 1, 1) if cone else (2.2, 1.2)))
    for ph, col in (("reference", "C2"), ("test", "C0")):
        p = r[ph]
        ax[0].plot(p["t"], p["l2"], "-", lw=0.4, color=col, alpha=0.5)
        ax[0].plot(p["t"][~p["slip"]], p["l2"][~p["slip"]], ".", ms=2, color=col,
                   label="%s phase" % ("still" if ph == "reference" else "motion"))
        ax[0].plot(p["t"][p["slip"]], p["l2"][p["slip"]], ".", ms=3, color="C3",
                   label="board %d slip pulses" % SLIP_BOARD if ph == "test" else None)
        ax[0].plot(p["t"], p["l2_rest"], "-", lw=0.5, color="k", alpha=0.6,
                   label="without board %d's channels" % SLIP_BOARD if ph == "test" else None)
        for tp in p["page_t"]:
            ax[0].axvline(tp, color="C1", lw=0.8, ls="--", label="fetch page join" if ph == "test" else None)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("L2 / reference energy")
    ax[0].legend(fontsize=8, ncol=5, loc="upper left")
    m = (r["t_arm"] >= r["reference"]["t"][0] - 1) & (r["t_arm"] <= r["test"]["t"][-1] + 1)
    if cone:
        ax[1].plot(r["t_arm"][m], r["tilt_deg"][m], color="k", lw=0.9)
        ax[1].set_ylabel("logged tilt (deg)")
        for k in range(3):
            ax[2].plot(r["t_arm"][m], r["p_um"][m, k], lw=0.7, label="fiducial %s" % "xyz"[k])
        ax[2].set_ylabel("logged fiducial (um)")
        ax[2].legend(fontsize=8, ncol=3, loc="upper left")
    else:
        for k in (1, 0, 2):
            ax[1].plot(r["t_arm"][m], r["p_um"][m, k] * 1e-3, lw=0.9, label="array %s" % "xyz"[k])
        ax[1].set_ylabel("logged phantom offset (mm)")
        ax[1].legend(fontsize=8, ncol=3, loc="upper left")
    ax[-1].set_xlabel("time since the start of the still recording (s)")
    ax[-1].set_xlim(r["reference"]["t"][0] - 1, r["test"]["t"][-1] + 1)
    fig.suptitle("%s: host-computed L2 against the median still waveform" % r["name"], fontsize=10)
    fig.tight_layout()
    return fig


def summary(r: dict) -> str:
    """Numbers behind the "is it clean" reading of one run.

    :param r: run from `load_trace`.
    :returns: text block.
    """
    s, t = r["reference"], r["test"]
    cone = r["kind"] == "cone_pivot"
    dist = np.interp(t["t"], r["t_arm"], r["tilt_deg"]) if cone else np.interp(t["t"], r["t_arm"], np.linalg.norm(r["p_um"], axis=1))
    home = dist < (HOME_DEG if cone else HOME_UM)
    ok = ~s["slip"]
    half = len(s["l2"]) // 2
    lines = ["\n" + r["name"],
             "  still: n %d | L2 no-slip median %.4f, 5-95 %% %.4f-%.4f | first half %.4f, second half %.4f | slips %d (%.1f %%), slip L2 median %.3f | no-slip pulses above 0.06: %d" % (
                 len(s["l2"]), np.median(s["l2"][ok]), *np.percentile(s["l2"][ok], [5, 95]), np.median(s["l2"][:half][ok[:half]]),
                 np.median(s["l2"][half:][ok[half:]]), s["slip"].sum(), 100 * s["slip"].mean(),
                 np.median(s["l2"][s["slip"]]) if s["slip"].any() else np.nan, int((s["l2"][ok] > 0.06).sum())),
             "  motion: n %d | L2 max %.2f, 99th pct %.2f | at home (%s): n %d, no-slip median %.4f, 95th pct %.4f | slips flagged %d (%.1f %%)" % (
                 len(t["l2"]), t["l2"].max(), np.percentile(t["l2"], 99), "tilt < %.2f deg" % HOME_DEG if cone else "< %.0f um" % HOME_UM,
                 home.sum(), np.median(t["l2"][home & ~t["slip"]]), np.percentile(t["l2"][home & ~t["slip"]], 95), t["slip"].sum(), 100 * t["slip"].mean())]
    for ph in ("reference", "test"):
        p = r[ph]
        lines.append("  %-9s board period median %.4f ms, pulses more than 0.1 ms off: %d, largest %.3f ms | peak |sample| min %d max %d | identical consecutive L2: %d" % (
            ph, np.median(p["dt_ms"]), int((np.abs(p["dt_ms"] - np.median(p["dt_ms"])) > 0.1).sum()), np.abs(p["dt_ms"] - np.median(p["dt_ms"])).max(),
            p["peak"].min(), p["peak"].max(), int((np.diff(p["l2"]) == 0).sum())))
    for i in t["page_i"]:
        if 2 < i < len(t["l2"]) - 2:
            lines.append("  page join at pulse %d: L2 %s | board dt %s ms" % (
                i, np.array2string(t["l2"][i - 3:i + 3], precision=4), np.array2string(t["dt_ms"][i - 3:i + 2], precision=3)))
    return "\n".join(lines)


def main() -> None:
    for path in RUN_FILES:
        r = load_trace(path)
        fig = fig_trace(r)
        fig.savefig(os.path.join(FIG_DIR, "l2_trace_%s.png" % r["name"][:-3]), dpi=120)
        plt.close(fig)
        print(summary(r), flush=True)


if __name__ == "__main__":
    main()
