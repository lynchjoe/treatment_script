"""Derived table for the figure `exp2_home`: VPETS home detection on the exp2 breathing runs.

A home reference is found blind in one run (the medoid of its motion-phase pulses) and applied to
the other. The floor is the normalised distance of the reference run's still recording against that
medoid (mean `mu_rest`, standard deviation `sigma_rest`, all still pulses, timing-slip pulses
included); a threshold "k SD" is `mu_rest + k * sigma_rest`. All numbers come from
`resp_vpets_study.home_study`, which reads the inner-product cache written by `resp_gram.py`;
nothing is recomputed differently here.

Written to `derived/exp2_home.npz`:

    t_s, disp_mm, dist     run B motion phase, reference from run A, one entry per pulse
    breath                 breath index of each of those pulses, -1 at rest
    directions             ("A->B", "B->A"), the order of every per-direction array below
    mu_rest, sigma_rest    home floor of the reference run, per direction
    med_home_mm            logged distance of the medoid from home, per direction
    k                      thresholds in SD
    thr, home_frac, rests_half, rests_any, away_frac, farthest_mm    (n_direction, n_k)
    n_rests, n_breaths     per direction
    home_mm, away_mm, lag_s    constants of the analysis, copied for the caption

    ~/.venvs/vpets_in_vitro/bin/python derive_exp2_home.py
"""
import sys

import numpy as np

import paper_style

sys.path.insert(0, paper_style.ANALYSIS_DIR)
import resp_vpets_study as study  # noqa: E402

DIRECTIONS = (("A", "B"), ("B", "A"))   # (reference run, test run); the first one is plotted
K_SD       = (3, 5, 10, 20)             # -, thresholds kept, in SD of the home floor
ROW_KEYS   = ("thr", "home_frac", "rests_half", "rests_any", "away_frac", "farthest_mm")


def derive() -> dict:
    """Run the home study in both directions and collect the plotted series and caption numbers.

    :returns: dict of arrays, as listed in the module docstring.
    """
    runs, energy, gram = study.load()
    out = dict(directions=np.array(["%s->%s" % d for d in DIRECTIONS]), k=np.array(K_SD),
               home_mm=study.HOME_MM, away_mm=study.AWAY_MM, lag_s=study.LAG_S)
    per = {key: [] for key in ROW_KEYS + ("mu_rest", "sigma_rest", "med_home_mm", "n_rests", "n_breaths")}
    for i, (ref, test) in enumerate(DIRECTIONS):
        h = study.home_study(runs, energy, gram, ref, test)
        rows = {r["k"]: r for r in h["rows"]}
        for key in ROW_KEYS:
            per[key].append([rows[k][key] for k in K_SD])
        per["mu_rest"].append(h["mu"])
        per["sigma_rest"].append(h["sd"])
        per["med_home_mm"].append(np.linalg.norm(h["med_pos_mm"]))
        per["n_rests"].append(rows[K_SD[0]]["rests"])
        per["n_breaths"].append(runs[test]["breath"].max() + 1)
        if i == 0:
            rt = runs[test]
            mot = rt["phase"] == 1
            out["t_s"] = (rt["t"][mot] - rt["t"][mot][0]).astype(np.float32)   # (n_pls,)
            out["disp_mm"] = rt["dist_mm"][mot].astype(np.float32)            # (n_pls,)
            out["dist"] = h["l2"][mot].astype(np.float32)                     # (n_pls,)
            out["breath"] = rt["breath"][mot].astype(np.int16)                # (n_pls,)
    out.update({key: np.array(v) for key, v in per.items()})                  # (n_direction[, n_k])
    return out


def main() -> None:
    """Write the table and print the caption numbers."""
    out = derive()
    np.savez(paper_style.derived("exp2_home.npz"), **out)
    print("pulses %d, span %.1f s, breaths %s" % (len(out["t_s"]), out["t_s"][-1], out["n_breaths"]))
    for i, d in enumerate(out["directions"]):
        print("%s  mu_rest %.4f  sigma_rest %.4f  medoid %.3f mm from home  rests %d" % (
            d, out["mu_rest"][i], out["sigma_rest"][i], out["med_home_mm"][i], out["n_rests"][i]))
        for j, k in enumerate(out["k"]):
            print("   %2d SD  thr %.4f  at-home under %.4f  rests >half %.4f  any %.4f  away under %.5f  farthest %.3f mm" % (
                k, out["thr"][i, j], out["home_frac"][i, j], out["rests_half"][i, j], out["rests_any"][i, j],
                out["away_frac"][i, j], out["farthest_mm"][i, j]))


if __name__ == "__main__":
    main()
