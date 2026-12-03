"""Check behind the supplement's sentence on pulses below two references' thresholds at once.

Not a figure stage. Reads only the analysis cache (`resp_run_*.npz`, `resp_gram_*.npy`) through
`resp_vpets_study`, prints one table, and writes nothing.

For each pairing of the two simulated-respiration runs (references from one, pulses of the other)
the 32 loop references of `resp_vpets_study.region_study` are rebuilt (position 0 is the home
medoid, the others the medoid of the reference run's pulses within `HALF_U` of u = j/32), and every
pulse of the test run's breathing phase is compared with all 32 at the threshold mu + k sd of the
home floor. Printed per pairing and k: pulses below at least one threshold, below two or more
(count and per cent of the breathing-phase pulses), the largest number of references matched by one
pulse, and how many of the multiple matches involve two positions that are not neighbours on the
loop (position 31 and position 0 are neighbours).

    ~/.venvs/vpets_in_vitro/bin/python check_multi_reference_overlap.py
"""
import sys

import numpy as np

import paper_style as ps

sys.path.insert(0, ps.ANALYSIS_DIR)
import resp_vpets_study as rv           # noqa: E402

N_REGIONS = 32                          # -, loop positions, as in the manuscript
K_LIST    = (3, 5, 10, 20)              # -, thresholds in home-floor standard deviations
PAIRINGS  = (("A", "B"), ("B", "A"))    # (reference run, test run)


def reference_distances(runs: dict, energy: dict, gram, ref: str, test: str, h: dict) -> np.ndarray:
    """Normalised Euclidean distance of every test pulse to each loop reference.

    :param h: `resp_vpets_study.home_study` result of the pairing (home medoid).
    :returns: (N_REGIONS, n_pls of test) float64.
    """
    rr = runs[ref]
    out = []
    for j in range(N_REGIONS):
        j_ref = h["med"] if j == 0 else rv.medoid(gram, energy, ref, np.flatnonzero(np.abs(rr["u"] - j / N_REGIONS) < rv.HALF_U))
        out.append(rv.l2_to(gram, energy, ref, j_ref, test))
    return np.array(out)


def non_adjacent(match: np.ndarray) -> int:
    """Number of pulses whose matched positions are not all neighbours on the loop.

    :param match: (N_REGIONS, n) bool, columns with two or more True.
    :returns: count of columns holding a pair of matched positions more than one step apart (circular).
    """
    n = 0
    for col in match.T:
        j = np.flatnonzero(col)
        step = np.diff(np.append(j, j[0] + N_REGIONS))      # (n_match,) circular steps between matched positions
        n += int(np.sort(step)[:-1].max() > 1)              # largest step closes the circle; the others must be 1
    return n


def main() -> None:
    """Print the table."""
    runs, energy, gram = rv.load()
    print("ref->test  k   thr    pulses  >=1 ref  >=2 refs  (%)   max refs  non-adjacent")
    for ref, test in PAIRINGS:
        h = rv.home_study(runs, energy, gram, ref, test)
        dist = reference_distances(runs, energy, gram, ref, test, h)[:, runs[test]["phase"] == 1]   # (32, n_breathing)
        for k in K_LIST:
            thr = h["mu"] + k * h["sd"]
            match = dist < thr
            n_match = match.sum(0)                           # (n_breathing,)
            multi = n_match >= 2
            print("%s->%s      %2d  %.3f  %6d  %7d  %8d  %4.2f  %8d  %12d"
                  % (ref, test, k, thr, match.shape[1], (n_match >= 1).sum(), multi.sum(), 100.0 * multi.mean(),
                     n_match.max(), non_adjacent(match[:, multi])))


if __name__ == "__main__":
    main()
