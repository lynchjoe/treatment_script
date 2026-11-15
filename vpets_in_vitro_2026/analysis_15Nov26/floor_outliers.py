"""What the second population of the at-rest L2 floor is (exp1 sweep runs, 15 Nov 2026).

About 5 % of the pulses recorded with the arm still score L2 near 0.1 instead of 0.012. For each
run this prints how many, which receive board carries the difference between the mean high pulse
and the mean normal pulse, and whether shifting that board's channels by one sample (200 ns at
5 MHz) removes the difference. Reads the reference phase only; read-only.

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/floor_outliers.py
"""
import glob
import os

import h5py
import numpy as np

from sweep_first_look import DATA_DIR, SLIP_L2


def slip_report(path: str) -> str:
    """One line on the high-L2 still pulses of a run's reference phase.

    :param path: run file.
    :returns: the report line.
    """
    with h5py.File(path, "r") as f:
        rr = f["phases/reference"]
        ref = rr["live_reference/wf"][:].astype(np.float64)
        e_ref = (ref ** 2).sum()
        w = rr["wfs/interrogation"][:].astype(np.float32)   # (n_pls, n_ch, n_sample)
        board = f["channels/board"][:]
    l2 = ((w - ref[None]) ** 2).sum((1, 2)) / e_ref
    hi, lo = np.flatnonzero(l2 > SLIP_L2), np.flatnonzero(l2 <= SLIP_L2)
    m_hi, m_lo = w[hi].mean(0), w[lo].mean(0)               # (n_ch, n_sample)
    per_ch = ((m_hi - m_lo) ** 2).sum(1)
    share = np.array([per_ch[board == b].sum() for b in np.unique(board)]) / per_ch.sum()
    b_top = int(np.unique(board)[np.argmax(share)])
    m = board == b_top
    e_b = (m_lo[m] ** 2).sum()
    resid = {s: ((np.roll(m_hi[m], s, axis=1) - m_lo[m]) ** 2).sum() / e_b for s in (-1, 0, 1)}
    gaps = np.diff(hi)
    return ("%s  high pulses %d of %d (%.1f %%), L2 %.3f vs %.4f | board %d holds %.0f %% of the difference "
            "(%.1f %% of the echo energy) | that board's residual at shift -1 / 0 / +1 sample: %.2f / %.2f / %.2f "
            "| spacing between high pulses, median %d pulses, %d back to back" % (
                os.path.basename(path)[10:-3], len(hi), len(l2), 100 * len(hi) / len(l2), l2[hi].mean(), l2[lo].mean(),
                b_top, 100 * share.max(), 100 * e_b / (m_lo ** 2).sum(), resid[-1], resid[0], resid[1],
                np.median(gaps) if len(gaps) else -1, int((gaps == 1).sum())))


if __name__ == "__main__":
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "exp1_*.h5"))):
        print(slip_report(p))
