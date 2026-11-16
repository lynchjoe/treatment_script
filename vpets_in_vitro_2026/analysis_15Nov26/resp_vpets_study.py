"""VPETS on the exp2 breathing runs (15 Nov 2026): finding home, and finding regions of the loop.

Two array runs of 15 varied breaths each; one supplies the reference waveforms, the other is the
test, in both directions. All L2 values come from the cached inner products of `resp_gram.py` and
are divided by the energy of the reference waveform used.

Home. The home reference is the MEDOID of the reference run's motion-phase pulses (the pulse with
the smallest summed distance to all others), found without the arm log; it lands in the rest
between breaths because that is where the phantom spends most time. The floor is the L2 of the
reference run's own still recording against that medoid; a threshold "k" is its mean + k std (all
still pulses, the high population included). Truth is the logged distance from home.

Regions. Each breath is cut from the arm log (distance from home above `BREATH_MM`), split at its
largest cranio-caudal excursion, and given a progress u in (0, 1): inhale 0 to 0.5, exhale 0.5 to 1,
by arc length within that breath. For N positions, region 0 is home and the others are centred at
u = j / N with half-width `HALF_U`. A region's reference is the medoid of the reference run's pulses
inside it. On each breath of the test run the region is FOUND if any pulse inside it has L2 against
that reference under the threshold; a FALSE MATCH is a pulse under threshold more than `GUARD_U`
away in u (or at home). Thresholds are in the same home-floor units.

Pulse times carry the array program's unmeasured start latency; `LAG_S` is added before looking up
the arm log (estimated from cross-breath waveform matches: the logged positions of best-matching
pulses of different breaths agree best at about this lag, within about 20 ms).

    ~/.venvs/vpets_in_vitro/bin/python analysis_15Nov26/resp_vpets_study.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE      = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache")
FIG_DIR   = os.path.join(HERE, "figures", "exp2")

LAG_S     = 0.005               # s, added to pulse times before the arm-log lookup
K_SIGMA   = (3, 5, 10, 20, 50)  # -, thresholds in home-floor standard deviations
HOME_MM   = 0.10                # mm, logged distance counted as at home
AWAY_MM   = 0.50                # mm, logged distance counted as clearly away
BREATH_MM = 0.30                # mm, distance from home that delimits a breath
BREATH_S  = 1.0                 # s, shortest excursion counted as a breath
N_REGIONS = (1, 2, 4, 8, 16, 32)
HALF_U    = 1.0 / 64            # -, half-width of a region in progress u (about 0.5 mm of path)
GUARD_U   = 2.0 / 64            # -, distance in u beyond which a match is a false match


def load() -> tuple:
    """Read the cached runs and inner products.

    :returns: (runs, energy, gram) with runs[k] a dict of t, phase, pos_mm (n_pls, 3), dist_mm,
        u (progress, NaN outside breaths), breath (index, -1 outside); energy[k] (n_pls,);
        gram(ref_run, run) a function returning the (n_ref_run, n_run) inner products.
    """
    runs, energy, g = {}, {}, {}
    for k in "AB":
        z = np.load(os.path.join(CACHE_DIR, "resp_run_%s.npz" % k), allow_pickle=True)
        t = z["t"] + LAG_S
        pos_mm = np.stack([np.interp(t, z["t_arm"], z["p_m"][:, i]) for i in range(3)], 1) * 1e3   # (n_pls, 3)
        runs[k] = dict(t=z["t"], phase=z["phase"], pos_mm=pos_mm, dist_mm=np.linalg.norm(pos_mm, axis=1))
        runs[k]["u"], runs[k]["breath"] = progress(runs[k])
    for a, b in (("A", "A"), ("B", "B"), ("A", "B")):
        g[a + b] = np.load(os.path.join(CACHE_DIR, "resp_gram_%s%s.npy" % (a, b)), mmap_mode="r")
    for k in "AB":
        energy[k] = np.diag(g[k + k]).astype(np.float64)
    return runs, energy, lambda a, b: g[a + b] if a + b in g else g[b + a].T


def progress(r: dict) -> tuple:
    """Progress u through each breath, from the logged path.

    :param r: run dict with t, phase, pos_mm, dist_mm.
    :returns: (u (n_pls,) in (0, 1) or NaN, breath index (n_pls,) or -1).
    """
    u, breath = np.full(len(r["t"]), np.nan), np.full(len(r["t"]), -1)
    out = (r["dist_mm"] > BREATH_MM) & (r["phase"] == 1)
    edges = np.flatnonzero(np.diff(out.astype(int)))
    starts, ends = edges[::2] + 1, edges[1::2] + 1
    b = 0
    for i0, i1 in zip(starts, ends):
        if r["t"][i1 - 1] - r["t"][i0] < BREATH_S:
            continue
        p = r["pos_mm"][i0:i1]
        turn = int(np.argmax(p[:, 1]))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])   # arc length, mm
        u[i0:i0 + turn + 1] = 0.5 * s[:turn + 1] / max(s[turn], 1e-9)
        u[i0 + turn + 1:i1] = 0.5 + 0.5 * (s[turn + 1:] - s[turn]) / max(s[-1] - s[turn], 1e-9)
        breath[i0:i1] = b
        b += 1
    return u, breath


def l2_to(gram, energy: dict, ref_run: str, j: int, run: str) -> np.ndarray:
    """L2 of every pulse of `run` against pulse j of `ref_run`, over that reference's energy.

    :returns: (n_pls of run,) float64.
    """
    return (energy[run] + energy[ref_run][j] - 2.0 * np.asarray(gram(ref_run, run)[j], np.float64)) / energy[ref_run][j]


def medoid(gram, energy: dict, run: str, idx: np.ndarray) -> int:
    """Index (into the run) of the pulse of `idx` with the smallest summed L2 distance to the others.

    :param idx: (n,) pulse indices of `run`.
    :returns: pulse index.
    """
    g = np.asarray(gram(run, run)[np.ix_(idx, idx)], np.float64)
    e = energy[run][idx]
    d = np.sqrt(np.maximum(e[:, None] + e[None, :] - 2.0 * g, 0.0))   # (n, n)
    return int(idx[np.argmin(d.sum(1))])


def home_study(runs: dict, energy: dict, gram, ref: str, test: str) -> dict:
    """Home reference from `ref` (blind medoid), applied to `test`.

    :returns: dict with med (pulse index in ref), mu, sd (home floor), l2 (test run, all pulses),
        rows (one per k: threshold, fraction of at-home pulses under it, fraction of rests detected,
        fraction of away pulses under it, farthest logged distance under it).
    """
    rr, rt = runs[ref], runs[test]
    med = medoid(gram, energy, ref, np.flatnonzero(rr["phase"] == 1))
    floor = l2_to(gram, energy, ref, med, ref)[rr["phase"] == 0]
    mu, sd = floor.mean(), floor.std()
    l2 = l2_to(gram, energy, ref, med, test)
    mot = rt["phase"] == 1
    home, away = mot & (rt["dist_mm"] < HOME_MM), mot & (rt["dist_mm"] > AWAY_MM)
    # rests: the at-home pulses between two breaths (and before the first, after the last)
    rest_id = np.where(home & (rt["breath"] < 0), np.maximum.accumulate(rt["breath"]) + 2, 0)
    rows = []
    for k in K_SIGMA:
        thr = mu + k * sd
        under = l2 < thr
        rest_hit = [under[rest_id == i].mean() for i in np.unique(rest_id[rest_id > 0]) if (rest_id == i).sum() >= 20]
        rows.append(dict(ref=ref, test=test, k=k, thr=thr, home_frac=under[home].mean(), rests=len(rest_hit),
                         rests_half=np.mean(np.array(rest_hit) > 0.5), rests_any=np.mean(np.array(rest_hit) > 0),
                         away_frac=under[away].mean(), farthest_mm=rt["dist_mm"][mot & under].max()))
    return dict(med=med, med_pos_mm=rr["pos_mm"][med], mu=mu, sd=sd, l2=l2, rows=rows)


def region_study(runs: dict, energy: dict, gram, ref: str, test: str, h: dict) -> list:
    """Regions of the loop referenced in `ref` and looked for in `test`.

    :param h: `home_study` result for the same pair (home floor mu, sd and the home reference).
    :returns: rows, one per (N, region, k): centre u, reference position, spread of the reference
        run's in-region positions, breaths with the region present, breaths found, logged distance
        between the found pulse and the reference position, false-match fraction.
    """
    rr, rt = runs[ref], runs[test]
    n_breath = rt["breath"].max() + 1
    rows = []
    for n in N_REGIONS:
        for j in range(n):
            if j == 0:
                in_ref = (rr["phase"] == 1) & (rr["dist_mm"] < HOME_MM)
                in_test = (rt["phase"] == 1) & (rt["dist_mm"] < HOME_MM)
                far = (rt["phase"] == 1) & (rt["dist_mm"] > AWAY_MM)
                j_ref, uc = h["med"], 0.0
                grp = np.where(in_test & (rt["breath"] < 0), np.maximum.accumulate(rt["breath"]) + 1, -1)   # rest between breaths
            else:
                uc = j / n
                in_ref = np.abs(rr["u"] - uc) < HALF_U
                in_test = np.abs(rt["u"] - uc) < HALF_U
                far = (rt["phase"] == 1) & ~(np.abs(rt["u"] - uc) < GUARD_U)
                j_ref = medoid(gram, energy, ref, np.flatnonzero(in_ref))
                grp = np.where(in_test, rt["breath"], -1)
            l2 = l2_to(gram, energy, ref, j_ref, test)
            p_ref = rr["pos_mm"][j_ref]
            d_ref = np.linalg.norm(rt["pos_mm"] - p_ref, axis=1)   # (n_pls,) mm
            passes = [np.flatnonzero(grp == b) for b in np.unique(grp[grp >= 0])]
            best = np.array([i[np.argmin(l2[i])] for i in passes])
            for k in K_SIGMA:
                thr = h["mu"] + k * h["sd"]
                found = l2[best] < thr
                fm = far & (l2 < thr)
                rows.append(dict(ref=ref, test=test, n_regions=n, region=j, u=uc, k=k, thr=thr,
                                 ref_x_mm=p_ref[0], ref_y_mm=p_ref[1], ref_z_mm=p_ref[2],
                                 ref_spread_mm=np.sqrt(((rr["pos_mm"][in_ref] - rr["pos_mm"][in_ref].mean(0)) ** 2).sum(1).mean()),
                                 passes=len(passes), found=int(found.sum()), n_breath=int(n_breath),
                                 pass_dist_mm=np.median(d_ref[best]), found_dist_mm=np.median(d_ref[best][found]) if found.any() else np.nan,
                                 best_l2_median=np.median(l2[best]), false_frac=fm.sum() / max(far.sum(), 1),
                                 false_far_mm=d_ref[fm].max() if fm.any() else 0.0))
    return rows


def bank_study(runs: dict, energy: dict, gram, ref: str, test: str) -> dict:
    """Best match of every moving test pulse among ALL moving reference pulses (an upper bound).

    :returns: dict with the median and 95th percentile of the best L2 and of the logged distance
        between each test pulse and its best-matching reference pulse, in bins of distance from home.
    """
    rr, rt = runs[ref], runs[test]
    ir, it = np.flatnonzero(rr["phase"] == 1), np.flatnonzero(rt["phase"] == 1)
    g = np.asarray(gram(ref, test)[np.ix_(ir, it)], np.float64)
    d = (energy[test][it][None, :] + energy[ref][ir][:, None] - 2.0 * g) / energy[ref][ir][:, None]   # (n_ref, n_test)
    j = d.argmin(0)
    best = d[j, np.arange(len(it))]
    err = np.linalg.norm(rt["pos_mm"][it] - rr["pos_mm"][ir[j]], axis=1)
    out = []
    for a, b in ((0, 0.3), (0.3, 2), (2, 5), (5, 10), (10, 20)):
        m = (rt["dist_mm"][it] >= a) & (rt["dist_mm"][it] < b)
        out.append((a, b, int(m.sum()), np.median(best[m]), np.percentile(best[m], 95), np.median(err[m]), np.percentile(err[m], 95)))
    return dict(bins=out)


def fig_home(runs: dict, studies: dict) -> plt.Figure:
    """L2 against the cross-run home reference, by logged distance from home and over time.

    :returns: the figure.
    """
    fig, ax = plt.subplots(2, 2, figsize=(15, 8.5), gridspec_kw=dict(width_ratios=(1, 1.6)))
    for row, ((ref, test), h) in enumerate(studies.items()):
        rt = runs[test]
        m = rt["phase"] == 1
        ax[row, 0].plot(rt["dist_mm"][m], h["l2"][m], ".", ms=2, color="C0")
        ax[row, 0].set_xscale("log")
        ax[row, 0].set_xlabel("logged distance from home (mm)")
        t = rt["t"][m] - rt["t"][m][0]
        ax[row, 1].plot(t, h["l2"][m], "-", lw=0.5, color="C0")
        ax[row, 1].set_xlabel("time in motion phase (s)")
        for a in ax[row]:
            for k, c in zip((3, 10, 50), ("C2", "C1", "C3")):
                a.axhline(h["mu"] + k * h["sd"], color=c, ls="--", lw=0.9, label="floor mean + %d std" % k)
            a.set_yscale("log")
            a.set_ylabel("L2 / reference energy")
            a.set_title("home reference: medoid of run %s; test: run %s" % (ref, test), fontsize=9)
        ax[row, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_regions(runs: dict, rows: list, ref: str, test: str, k: int) -> plt.Figure:
    """Where on the loop the regions are, how often each is found, and the count found against N.

    :returns: the figure.
    """
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.3))
    rr = runs[ref]
    m = rr["breath"] >= 0
    sel = [r for r in rows if r["ref"] == ref and r["test"] == test and r["k"] == k and r["n_regions"] == max(N_REGIONS)]
    for a, (i, j, lab) in zip(ax[:2], ((1, 2, ("y, cranio-caudal (mm)", "z, axial (mm)")), (1, 0, ("y, cranio-caudal (mm)", "x, lateral (mm)")))):
        a.plot(rr["pos_mm"][m, i], rr["pos_mm"][m, j], ".", ms=1, color="0.8")
        sc = a.scatter([r["ref_%s_mm" % "xyz"[i]] for r in sel], [r["ref_%s_mm" % "xyz"[j]] for r in sel], c=[r["found"] / max(r["passes"], 1) for r in sel],
                       cmap="viridis", vmin=0, vmax=1, s=45, edgecolor="k", lw=0.5, zorder=3)
        a.set_xlabel(lab[0])
        a.set_ylabel(lab[1])
        a.set_title("%d regions, threshold %d std: fraction of breaths found" % (max(N_REGIONS), k), fontsize=9)
    fig.colorbar(sc, ax=ax[1])
    for kk in K_SIGMA:
        tot = []
        for n in N_REGIONS:
            rs = [r for r in rows if r["ref"] == ref and r["test"] == test and r["k"] == kk and r["n_regions"] == n]
            tot.append(sum(r["found"] > 0.9 * r["passes"] for r in rs))
        ax[2].plot(N_REGIONS, tot, "o-", label="threshold %d std" % kk)
    ax[2].plot(N_REGIONS, N_REGIONS, "k:", label="all")
    ax[2].set_xscale("log", base=2)
    ax[2].set_yscale("log", base=2)
    ax[2].set_xlabel("positions asked for (home included)")
    ax[2].set_ylabel("positions found on more than 90 % of breaths")
    ax[2].legend(fontsize=8)
    fig.suptitle("VPETS regions of the breathing loop: references from run %s, test run %s" % (ref, test), fontsize=10)
    fig.tight_layout()
    return fig


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    runs, energy, gram = load()
    studies, rows = {}, []
    for ref, test in (("A", "B"), ("B", "A")):
        h = home_study(runs, energy, gram, ref, test)
        studies[(ref, test)] = h
        print("\nhome reference from run %s (pulse %d, logged %s mm from home), floor %.4f +- %.4f; test run %s, %d breaths" % (
            ref, h["med"], np.round(h["med_pos_mm"], 3), h["mu"], h["sd"], test, runs[test]["breath"].max() + 1))
        print("   k   thr    at-home pulses under   rests >half under   rests any   away pulses under   farthest under (mm)")
        for r in h["rows"]:
            print("  %2d  %.3f        %.3f               %.2f (of %d)        %.2f         %.5f            %.2f" % (
                r["k"], r["thr"], r["home_frac"], r["rests_half"], r["rests"], r["rests_any"], r["away_frac"], r["farthest_mm"]))
        rg = region_study(runs, energy, gram, ref, test, h)
        rows += rg
        print("  regions: N, k -> positions found on >90 %% of breaths / on any breath | worst false-match fraction | median distance of the pass from the reference (mm)")
        for n in N_REGIONS:
            for k in K_SIGMA:
                rs = [r for r in rg if r["n_regions"] == n and r["k"] == k]
                print("   N %2d k %2d: %2d / %2d of %2d | false %.4f | pass distance %.2f | found/passes %d/%d" % (
                    n, k, sum(r["found"] > 0.9 * r["passes"] for r in rs), sum(r["found"] > 0 for r in rs), n,
                    max(r["false_frac"] for r in rs), np.median([r["pass_dist_mm"] for r in rs]), sum(r["found"] for r in rs), sum(r["passes"] for r in rs)))
        b = bank_study(runs, energy, gram, ref, test)
        print("  best match among all moving reference pulses: distance bin (mm), n, best L2 median / 95th, position error median / 95th (mm)")
        for row in b["bins"]:
            print("   %4.1f-%4.1f  %5d  %.3f / %.3f   %.3f / %.3f" % row)
        for k in (10, 50):
            fig = fig_regions(runs, rows, ref, test, k)
            fig.savefig(os.path.join(FIG_DIR, "vpets_regions_ref%s_test%s_k%d.png" % (ref, test, k)), dpi=120)
            plt.close(fig)
    fig = fig_home(runs, studies)
    fig.savefig(os.path.join(FIG_DIR, "vpets_home_detection.png"), dpi=120)
    plt.close(fig)
    with open(os.path.join(HERE, "resp_vpets_regions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    with open(os.path.join(HERE, "resp_vpets_home.csv"), "w", newline="") as fh:
        hr = [r for h in studies.values() for r in h["rows"]]
        w = csv.DictWriter(fh, list(hr[0]))
        w.writeheader()
        w.writerows([{k: ("%.5g" % v if isinstance(v, float) else v) for k, v in r.items()} for r in hr])


if __name__ == "__main__":
    main()
