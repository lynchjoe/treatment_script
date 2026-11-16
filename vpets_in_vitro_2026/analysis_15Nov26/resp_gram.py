"""Pairwise L2 between every pair of pulses of the two exp2 breathing runs (15 Nov 2026), cached.

Every VPETS question asked of these runs (a home reference found as a medoid, references taken at
regions of the breathing loop in one run and looked for in the other) reduces to the L2 between two
recorded pulses: sum over channels and samples of (w_i - w_j)^2 = G_ii + G_jj - 2 G_ij, with G the
matrix of inner products. This script computes G once for the stacked pulses of both runs
(still phase then motion phase of run A, then the same of run B) and stores it with the pulse times
and the logged arm state, so the studies themselves are table lookups. Data is read-only.

Pulse times are `segments/host_t_after` of the phase plus the board timestamps of channel 0 relative
to its first pulse; the array program's start latency is not in them (see `LAG_S` in the studies).

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/resp_gram.py
"""
import json
import os

import h5py
import numpy as np

RUN_FILES = {"A": "/Volumes/T7/VPETS_invitro/exp2/15Nov26/exp2_resp-r1-f1c7f3fa_raw_100hz_142820.h5",
             "B": "/Volumes/T7/VPETS_invitro/exp2/15Nov26/exp2_resp-r1-7a3846db_raw_100hz_143404.h5"}
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
CHUNK     = 500                 # pulses read at a time


def load_pulses(path: str) -> dict:
    """Read both phases of a run as one float32 matrix, with times and the arm log.

    :param path: run file.
    :returns: dict with x (n_pls, n_ch * n_sample) float32, t (n_pls,) host clock s, phase (n_pls,)
        0 = still, 1 = motion, t_arm, p_m (n, 3) and rotvec (n, 3) zeroed on the still recording,
        meta (trajectory_meta of the motion phase), t_first (host time of trajectory sample 0).
    """
    with h5py.File(path, "r") as f:
        xs, ts, ph = [], [], []
        for k, name in enumerate(("reference", "test")):
            g = f["phases"][name]
            d = g["wfs/interrogation"]
            x = np.empty((d.shape[0], d.shape[1] * d.shape[2]), np.float32)   # (n_pls, n_ch * n_sample)
            for i in range(0, d.shape[0], CHUNK):
                x[i:i + CHUNK] = d[i:i + CHUNK].reshape(-1, x.shape[1])
            bt = g["board_t"][:, 0]
            xs.append(x)
            ts.append(float(g["segments/host_t_after"][0]) + (bt - bt[0]))
            ph.append(np.full(len(bt), k, np.int8))
        a = f["arm_log"]
        t_arm, p_m, rv = a["host_t"][:], a["p_m"][:], a["rotvec"][:]
        sr = json.loads(f["phases/reference"].attrs["stream_result"])
        st = json.loads(f["phases/test"].attrs["stream_result"])
        meta = f["phases/test"].attrs["trajectory_meta"]
    m_home = (t_arm >= sr["t_first"]) & (t_arm <= sr["t_last"])
    return dict(x=np.concatenate(xs), t=np.concatenate(ts), phase=np.concatenate(ph), t_arm=t_arm,
                p_m=p_m - p_m[m_home].mean(0), rotvec=rv - rv[m_home].mean(0), meta=meta, t_first=st["t_first"])


def gram(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Inner products between the rows of x and the rows of y, by blocks.

    Single precision is enough: the smallest L2 of interest is about 0.5 % of a pulse's energy and
    the rounding of G_ii + G_jj - 2 G_ij is about 1e-6 of it.

    :param x: (n, d) float32.
    :param y: (m, d) float32.
    :returns: (n, m) float32.
    """
    g = np.empty((len(x), len(y)), np.float32)
    for i in range(0, len(x), CHUNK):
        g[i:i + CHUNK] = x[i:i + CHUNK] @ y.T
    return g


def main() -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    runs = {k: load_pulses(p) for k, p in RUN_FILES.items()}
    for k, r in runs.items():
        np.savez(os.path.join(CACHE_DIR, "resp_run_%s.npz" % k), t=r["t"], phase=r["phase"], t_arm=r["t_arm"],
                 p_m=r["p_m"], rotvec=r["rotvec"], meta=r["meta"], t_first=r["t_first"],
                 energy=(r["x"].astype(np.float64) ** 2).sum(1))
        print(k, r["x"].shape, flush=True)
    for a, b in (("A", "A"), ("B", "B"), ("A", "B")):
        g = gram(runs[a]["x"], runs[b]["x"])
        np.save(os.path.join(CACHE_DIR, "resp_gram_%s%s.npy" % (a, b)), g)
        print("gram", a, b, g.shape, flush=True)


if __name__ == "__main__":
    main()
