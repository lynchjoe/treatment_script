"""VPETS detection of the onset of motion: exp2 breaths and exp3 tilt (15 Nov 2026).

Exp2. The home reference is the blind medoid of the OTHER run (`resp_vpets_study.home_study`); the
floor is that run's still recording against it, and a threshold k is floor mean + k std (all still
pulses). For every breath the logged departure is the last time the logged 3-D distance from home
rises through `DEPART_MM` before the breath; the detection is the first pulse from `SEARCH_S` before
the departure at which `N_CONSEC` consecutive pulses are over threshold. Reported per threshold: the
logged 3-D displacement at detection, the delay after the logged departure, and how often the
detector was already over threshold before the departure (the rests are not quiet: the arm is still
settling). Each number is given for the pulse-to-arm clock lag of `LAGS_S`, whose spread is the
uncertainty of that lag.

Exp3. The reference is the per-sample median of the run's own still recording (`raw_l2_trace`);
thresholds as above from the same still recording. Detection on the spiral out is the first
`N_CONSEC` consecutive pulses over threshold; on the spiral back it is the last such pulse. Reported
as the logged tilt angle at those moments.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/onset_vpets.py
"""
import os

import numpy as np

import resp_vpets_study as rv
from raw_l2_trace import RUN_FILES, load_trace

K_ONSET   = (3, 5, 10)          # -, thresholds in floor standard deviations
N_CONSEC  = 2                   # pulses in a row over threshold that count as a detection
DEPART_MM = 0.05                # mm, logged distance that marks the departure from home
SEARCH_S  = 0.30                # s, the search for a detection starts this long before the departure
LAGS_S    = (-0.015, 0.005, 0.025)   # s, pulse-to-arm clock lag: low, central, high


def first_run(over: np.ndarray, i0: int, i1: int) -> int:
    """First index in [i0, i1) starting `N_CONSEC` consecutive True values, or -1."""
    run = np.convolve(over[i0:i1].astype(int), np.ones(N_CONSEC, int), "valid") == N_CONSEC
    return i0 + int(np.argmax(run)) if run.any() else -1


def exp2_onsets(lag_s: float) -> list:
    """Onset detection on both exp2 runs for one clock lag.

    :param lag_s: pulse-to-arm clock lag, s.
    :returns: rows, one per (test run, k): displacement and delay at detection, early detections.
    """
    rv.LAG_S = lag_s
    runs, energy, gram = rv.load()
    rows = []
    for ref, test in (("A", "B"), ("B", "A")):
        h = rv.home_study(runs, energy, gram, ref, test)
        r = runs[test]
        for k in K_ONSET:
            over = h["l2"] > h["mu"] + k * h["sd"]
            disp, delay, early = [], [], 0
            for b in range(r["breath"].max() + 1):
                i_b = int(np.flatnonzero(r["breath"] == b)[0])            # first pulse beyond BREATH_MM
                below = np.flatnonzero(r["dist_mm"][:i_b] < DEPART_MM)
                i_dep = int(below[-1]) + 1
                i0 = int(np.searchsorted(r["t"], r["t"][i_dep] - SEARCH_S))
                i_det = first_run(over, i0, i_b + 200)
                if i_det < 0:
                    continue
                early += i_det < i_dep
                disp.append(r["dist_mm"][i_det])
                delay.append(r["t"][i_det] - r["t"][i_dep])
            rest = (r["phase"] == 1) & (r["dist_mm"] < DEPART_MM)
            rows.append(dict(test=test, k=k, thr=h["mu"] + k * h["sd"], n=len(disp), early=early,
                             disp_mm=np.percentile(disp, [25, 50, 75]), delay_ms=1e3 * np.percentile(delay, [25, 50, 75]),
                             rest_over=float((over[rest][:-1] & over[rest][1:]).mean())))
    return rows


def exp3_onsets(path: str) -> list:
    """Tilt angle at which L2 leaves and regains the floor on one cone-pivot run.

    :param path: run file.
    :returns: rows, one per (k, lag): angle at detection going out, angle at the last detection coming back.
    """
    r = load_trace(path)
    s, t = r["reference"], r["test"]
    mu, sd = s["l2"].mean(), s["l2"].std()
    rows = []
    for k in K_ONSET:
        over = t["l2"] > mu + k * sd
        i_out = first_run(over, 0, len(over))
        run = np.convolve(over.astype(int), np.ones(N_CONSEC, int), "valid") == N_CONSEC
        i_back = int(np.flatnonzero(run)[-1]) + N_CONSEC - 1
        for lag in LAGS_S:
            ang = np.interp(t["t"] + lag, r["t_arm"], r["tilt_deg"])
            fid = np.interp(t["t"] + lag, r["t_arm"], np.linalg.norm(r["p_um"], axis=1))
            rows.append(dict(run=r["name"][-9:-3], k=k, thr=mu + k * sd, lag_ms=1e3 * lag, out_deg=ang[i_out], out_fid_um=fid[i_out],
                             back_deg=ang[i_back], back_fid_um=fid[i_back], floor=mu, sd=sd,
                             rest_over=float((s["l2"][:-1] > mu + k * sd).__and__(s["l2"][1:] > mu + k * sd).mean())))
    return rows


def main() -> None:
    print("exp2: VPETS onset per breath (home reference = blind medoid of the other run)")
    print(" lag ms  test  k   thr    n  early | logged 3-D displacement at detection, mm (25/50/75 %) | delay after departure, ms (25/50/75 %) | rest pulse pairs over thr")
    for lag in LAGS_S:
        for x in exp2_onsets(lag):
            print("  %+4.0f    %s   %2d  %.3f  %2d   %2d   |  %.3f / %.3f / %.3f  |  %+5.0f / %+5.0f / %+5.0f  | %.3f" % (
                1e3 * lag, x["test"], x["k"], x["thr"], x["n"], x["early"], *x["disp_mm"], *x["delay_ms"], x["rest_over"]))
    print("\nexp3: VPETS, logged tilt at detection (reference = median of the run's own still recording)")
    print(" run     k   thr    lag ms | out: tilt deg, fiducial um | back: tilt deg, fiducial um | still pulse pairs over thr")
    for path in RUN_FILES[2:]:
        for x in exp3_onsets(path):
            print(" %s  %2d  %.3f  %+4.0f   |  %.4f   %4.0f  |  %.4f   %4.0f  | %.3f" % (
                x["run"], x["k"], x["thr"], x["lag_ms"], x["out_deg"], x["out_fid_um"], x["back_deg"], x["back_fid_um"], x["rest_over"]))


if __name__ == "__main__":
    main()
