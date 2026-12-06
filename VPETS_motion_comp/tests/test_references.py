"""references.py (S4) on a synthetic breathing recording: rest at the dwell, D9 split, D8 phases,
thresholds by their stated rules, I3 schema, no-overwrite, K variants."""

import json
import os

import numpy as np
import pytest

import references as RF
from common import array_io, vpets as V
from common.array_io import SegmentData
from common.runfile import RunWriter

PRF_HZ      = 25.0                       # Hz
PERIOD_S    = 4.0                        # s, one breath (D10)
DWELL_FRAC  = 0.4                        # of the period, at rest (D10)
N_BREATHS   = 6
STILL_S     = 2.0                        # s, still set at home before the breaths
EXTENT_M    = np.array([1e-3, 8e-3, 2e-3])   # m, peak excursion x / y / z
K_THR       = 3.0
PHASE_TOL   = 0.1                        # detected vs true excursion phase: VPETS phase 0 is the threshold
                                         #   crossing (~0.2 mm here), ~0.07 after the true motion onset


def breathing_path(rate_hz: float = PRF_HZ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dwell, raised-cosine excursion, repeated; starts and ends at rest.

    :returns: t (n,) s, p (n, 3) m, true excursion phase u (n,) (NaN at rest)
    """
    dwell, exc = DWELL_FRAC * PERIOD_S, (1 - DWELL_FRAC) * PERIOD_S
    t = np.arange(0.0, N_BREATHS * PERIOD_S + dwell, 1.0 / rate_hz)
    tb = t % PERIOD_S
    u = np.where((tb >= dwell) & (t < N_BREATHS * PERIOD_S), (tb - dwell) / exc, np.nan)
    s = np.where(np.isfinite(u), 0.5 * (1 - np.cos(2 * np.pi * np.nan_to_num(u))), 0.0)
    return t, s[:, None] * EXTENT_M[None], u


@pytest.fixture(scope="module")
def recording(model_small):
    ev = array_io.interrogation_event()
    t, p, u = breathing_path()
    R = np.repeat(np.eye(3)[None], len(p), 0)
    rng = np.random.default_rng(11)
    wfs = model_small.render(ev, p, R, rng=rng)
    n_still = int(STILL_S * PRF_HZ)
    still = model_small.render(ev, np.zeros((n_still, 3)), R[:n_still], rng=rng)
    return {"t": t, "p": p, "u": u, "wfs": wfs, "still": still, "ev": ev}


@pytest.fixture(scope="module")
def refs8(recording):
    return RF.select_references(recording["wfs"], recording["t"], 8, K_THR, recording["still"])


# ---- unit pieces --------------------------------------------------------------------
def test_two_cluster_split_mixture():
    rng = np.random.default_rng(0)
    lo = 1000 + 10 * rng.standard_normal(400)
    hi = 10 ** rng.normal(5.0, 0.25, 600)                    # motion: spread over decades
    d = rng.permutation(np.concatenate([lo, hi]))
    low, split = RF.two_cluster_split(d)
    assert np.array_equal(np.sort(d[low]), np.sort(lo))
    assert lo.max() < split < hi.min()


def test_find_excursions_debounce():
    t = np.arange(130) * 0.04                                # 25 Hz
    m = np.zeros(130, bool)
    m[0:3] = True                                            # short (0.08 s): dropped
    m[10:30] = True
    m[32:50] = True                                          # 1-pulse gap (0.08 s): merged with 10:30
    m[60:62] = True                                          # 0.04 s spike: dropped
    m[70:90] = True
    m[100:130] = True                                        # touches the end: truncated
    exc = RF.find_excursions(m, t, gap_merge_s=0.25, min_excursion_s=0.5)
    assert exc.start.tolist() == [10, 70] and exc.end.tolist() == [49, 89]
    assert (exc.n_merged, exc.n_short, exc.n_truncated) == (1, 2, 1)
    assert np.isnan(exc.phase[30:32]).all() and np.isnan(exc.phase[60:62]).all() and np.isnan(exc.phase[100:]).all()
    assert exc.phase[10] == 0 and exc.phase[49] == 1
    np.testing.assert_allclose(exc.phase[70:90], np.linspace(0, 1, 20))


def test_phase_bins_edges():
    edges, b = RF.phase_bins(np.array([0.0, 0.1, 1 / 7, 0.5, 1.0, np.nan]), 8)
    np.testing.assert_allclose(edges, np.linspace(0, 1, 8))
    assert b.tolist() == [0, 0, 1, 3, 6, -1]


# ---- the reference set on the synthetic recording -------------------------------------
def test_rest_found_at_dwell(recording, refs8):
    """The re-taken rest medoid is a true-rest pulse, and the dwell set is the rest dwell.

    The whole-recording medoid alone misses rest: with motion distances saturating (~1 mm
    here), a pulse slightly off rest is closer to every motion pulse (0.09 mm off here)."""
    disp = np.linalg.norm(recording["p"], axis=1)
    assert disp[refs8.rest.first_index] > 0                  # the case the re-take exists for
    assert disp[refs8.source_index[0]] == 0
    dwell = refs8.rest.dwell
    assert (disp[dwell] < 0.3e-3).all()                      # the low cluster holds no real motion
    at_rest = np.setdiff1d(np.flatnonzero(disp == 0), [refs8.source_index[0]])
    assert dwell[at_rest].all()


def brute_dwell(d: np.ndarray) -> np.ndarray:
    """Low cluster by brute force (every split of sorted log10 d, np.var), independent of the module."""
    x = np.log10(d)
    xs = np.sort(x)
    cost = [i * np.var(xs[:i]) + (len(xs) - i) * np.var(xs[i:]) for i in range(1, len(xs))]
    i = int(np.argmin(cost)) + 1
    return x <= xs[i - 1]


def test_rest_threshold_rule(recording, refs8):
    """Rest by its rule, recomputed without the module: medoid, brute split, medoid of the dwell
    set, brute split again, mean + k std over that dwell set."""
    w = recording["wfs"]
    n = len(w)

    def dwell_of(i: int) -> np.ndarray:
        d = V.sq_distance(w, w[i])
        others = np.flatnonzero(np.arange(n) != i)
        return others[brute_dwell(d[others])], d

    first = int(np.argmin(V.distance_matrix(w).sum(axis=1)))
    dw0, _ = dwell_of(first)
    rest = int(dw0[np.argmin(V.distance_matrix(w[dw0]).sum(axis=1))])
    dw, d = dwell_of(rest)
    assert refs8.rest.first_index == first and refs8.source_index[0] == rest
    assert np.array_equal(np.flatnonzero(refs8.rest.dwell), dw)
    assert refs8.threshold[0] == pytest.approx(d[dw].mean() + K_THR * d[dw].std())
    assert np.isfinite(refs8.rest_threshold_still) and refs8.rest_threshold_still > 0


def test_still_threshold_rule(recording, refs8):
    s = recording["still"]
    m = V.medoid(s)
    d = np.delete(V.sq_distance(s, s[m]), m)
    assert refs8.rest_threshold_still == pytest.approx(d.mean() + K_THR * d.std())


def test_excursions_and_phases(recording, refs8):
    exc = refs8.excursions
    assert len(exc.start) == N_BREATHS
    ok = np.isfinite(exc.phase)
    assert np.isfinite(recording["u"][ok]).all()             # only true-motion pulses are binned
    assert np.max(np.abs(exc.phase[ok] - recording["u"][ok])) < PHASE_TOL


def test_bin_reference_thresholds_and_phases(recording, refs8):
    _, b = RF.phase_bins(refs8.excursions.phase, 8)
    for k in range(1, 8):
        mem = np.flatnonzero(b == k - 1)
        assert refs8.source_index[k] in mem and refs8.n_members[k] == len(mem)
        d = V.sq_distance(recording["wfs"][mem], refs8.wf[k])
        d = d[mem != refs8.source_index[k]]
        assert refs8.threshold[k] == pytest.approx(d.mean() + K_THR * d.std())
        lo, hi = refs8.bin_edges[k - 1], refs8.bin_edges[k]
        assert refs8.bin_centre[k] == pytest.approx(0.5 * (lo + hi))
        assert refs8.phase[k] == refs8.excursions.phase[refs8.source_index[k]] and lo <= refs8.phase[k] <= hi
        assert lo - PHASE_TOL <= recording["u"][refs8.source_index[k]] <= hi + PHASE_TOL


@pytest.mark.parametrize("K", [2, 4, 8, 10])
def test_k_variants(recording, K):
    r = RF.select_references(recording["wfs"], recording["t"], K, K_THR)
    assert r.wf.shape == (K,) + recording["wfs"].shape[1:] and r.wf.dtype == np.int16
    assert r.is_rest.tolist() == [True] + [False] * (K - 1)
    assert len(r.bin_edges) == K and np.isnan(r.bin_centre[0])
    np.testing.assert_allclose(r.bin_centre[1:], (np.arange(K - 1) + 0.5) / (K - 1))
    assert len(np.unique(r.source_index)) == K
    assert np.isnan(r.phase[0]) and np.isfinite(r.phase[1:]).all()
    assert all(r.bin_edges[k - 1] <= r.phase[k] <= r.bin_edges[k] for k in range(1, K))


def test_truncated_recording(recording):
    """Starts mid-excursion (2.4 s, first excursion 1.6-4.0 s) and ends mid-excursion (23 s, last
    excursion from 21.6 s): both partial excursions are dropped as truncated."""
    t = recording["t"]
    sel = (t >= 2.4) & (t < 23.0)
    r = RF.select_references(recording["wfs"][sel], t[sel], 8, K_THR)
    exc = r.excursions
    assert len(exc.start) == N_BREATHS - 2 and exc.n_truncated == 2
    tt = t[sel]
    assert tt[exc.start[0]] > 5.6 - 0.1 and tt[exc.end[-1]] < 21.6
    assert np.isnan(exc.phase[tt < 4.0]).all() and np.isnan(exc.phase[tt > 21.6]).all()


@pytest.mark.parametrize("shape", ["triangle", "raised_cosine"])
def test_no_dwell_refused(model_small, shape):
    """Continuous motion, no dwell. Triangle: the low cluster is a few pulses. Raised cosine: its
    slow turning points form a low cluster of ~12 %, under MIN_DWELL_FRAC = 0.2."""
    t = np.arange(0.0, 8.0, 1 / PRF_HZ)
    ph = (t / 2.4) % 1
    s_ = 1 - np.abs(2 * ph - 1) if shape == "triangle" else 0.5 * (1 - np.cos(2 * np.pi * ph))
    wfs = model_small.render(array_io.interrogation_event(), s_[:, None] * EXTENT_M[None],
                             np.repeat(np.eye(3)[None], len(t), 0), rng=np.random.default_rng(2))
    with pytest.raises(ValueError, match="no dwell at rest"):
        RF.select_references(wfs, t, 4, K_THR)


def test_bad_k_and_short_bins_refused(recording):
    with pytest.raises(ValueError, match="2..10"):
        RF.select_references(recording["wfs"], recording["t"], 11, K_THR)
    with pytest.raises(ValueError, match="refused, not merged"):
        RF.select_references(recording["wfs"], recording["t"], 8, K_THR, min_bin_pulses=10_000)


def test_board_units_match_host(recording, refs8, channels_small):
    assert RF.board_score_check(refs8, recording["wfs"][::20], channels_small) < 1e-6


def test_figure_returns_without_showing(refs8, monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *a, **k: pytest.fail("diagnostic_figure called plt.show"))
    fig = RF.diagnostic_figure(refs8)
    assert len(fig.axes) == 4                                # 3 panels + colorbar
    plt.close(fig)
    fig = RF.reference_waveforms_figure(refs8)
    assert len(fig.axes) == refs8.K + 2                      # one image per slot + colorbar + distances
    assert "slot 0: rest" in fig.axes[0].get_title() and "phase" in fig.axes[1].get_title()
    plt.close(fig)


# ---- run file in, I3 out ------------------------------------------------------------
def make_run(path: str, recording: dict, fake_cal: dict, extra_event: bool = False, site: str = "siteA") -> str:
    """An S3-shaped raw run file of ``site``: still "reference" phase, then the breathing "test" phase.
    ``extra_event`` adds a second event per iteration (interrogation first, then "other")."""
    from conftest import N_CH_TEST
    ch = array_io.load_channel_map(max_channels=N_CH_TEST)
    w = RunWriter(path, experiment="VPETS_motion_comp", params={"s3": {"site": site}}, calibration=fake_cal, channels=ch,
                  devices={"array": "synthetic"}, script="test")
    ev = recording["ev"]
    events = [ev, array_io.interrogation_event(name="other")] if extra_event else [ev]
    off = 0.1 * ch.board[None, :]                            # per-board clock offset, s
    t0 = 100.0
    for name, role, wfs, t in (("reference", "reference", recording["still"], np.arange(len(recording["still"])) / PRF_HZ),
                               ("test", "test", recording["wfs"], recording["t"] + STILL_S + 1.0)):
        w.begin_phase(name, role, events, PRF_HZ, name, len(wfs), 1,
                      reference_phase="" if role == "reference" else "reference")
        tp = (t[:, None] + np.arange(len(events))[None] * 1e-3).ravel()      # pulses in firing order
        bt = tp[:, None] + off
        data = {e.name: (wfs if e.name == ev.name else wfs[::-1].copy()) for e in events}
        seg = SegmentData(name, [e.name for e in events], len(wfs), data, bt,
                          t0 + t[0], t0 + t[0], t0 + t[-1], np.array([t0 + t[-1]]), np.array([len(tp)]))
        w.add_segment(name, seg)
        w.end_phase(name)
    w.close()
    return path


@pytest.fixture(scope="module")
def run_file(tmp_path_factory, recording, fake_cal):
    return make_run(str(tmp_path_factory.mktemp("s3") / "ref_run.h5"), recording, fake_cal)


def write_targets(path: str) -> dict:
    ph = np.linspace(0, 1, 21)
    tg = np.column_stack([ph, 2 * ph, -ph]) * 1e-3 + np.array([0.0, 0.0, 0.01])
    j = {"schema": RF.TARGETS_SCHEMA, "phase": ph.tolist(), "target_A_m": tg.tolist(), "home_A_m": [0.0, 0.0, 0.01],
         "T_AW": np.eye(4).tolist(), "registration_rms_m": 0.0, "source": {}}
    with open(path, "w") as f:
        json.dump(j, f)
    return j


def test_load_multi_event_run(tmp_path, recording, fake_cal):
    run = RF.load_reference_run(make_run(str(tmp_path / "two_events.h5"), recording, fake_cal, extra_event=True))
    assert np.array_equal(run["wfs"], recording["wfs"]) and np.array_equal(run["still_wfs"], recording["still"])
    np.testing.assert_allclose(np.diff(run["t_s"]), np.diff(recording["t"]), atol=1e-6)


def test_load_reference_run(run_file, recording):
    run = RF.load_reference_run(run_file)
    assert run["phase"] == "test" and run["still_phase"] == "reference"
    assert np.array_equal(run["wfs"], recording["wfs"]) and np.array_equal(run["still_wfs"], recording["still"])
    np.testing.assert_allclose(np.diff(run["t_s"]), np.diff(recording["t"]), atol=1e-6)


def test_cli_writes_i3_and_never_overwrites(run_file, tmp_path, recording):
    tj = write_targets(str(tmp_path / "siteA_targets.json"))
    out = str(tmp_path / "siteA_refs.npz")
    assert RF.main([run_file, "--site", "siteA", "--k", "8", "--k-thr", str(K_THR),
                    "--targets", str(tmp_path / "siteA_targets.json"), "--out", out]) == out
    assert os.path.exists(os.path.splitext(out)[0] + ".png") and os.path.exists(os.path.splitext(out)[0] + "_wfs.png")
    z = np.load(out)                                         # no allow_pickle: plain arrays only
    K, n_ch, n_s = 8, recording["wfs"].shape[1], recording["wfs"].shape[2]
    assert z["wf"].shape == (K, n_ch, n_s) and z["wf"].dtype == np.int16
    assert z["threshold"].shape == (K,) and np.all(z["threshold"] > 0)
    assert z["is_rest"].dtype == bool and z["is_rest"].tolist() == [True] + [False] * 7
    assert np.isnan(z["phase"][0]) and np.all((z["phase"][1:] >= 0) & (z["phase"][1:] <= 1))
    assert np.isnan(z["bin_centre"][0])
    np.testing.assert_allclose(z["bin_centre"][1:], (np.arange(K - 1) + 0.5) / (K - 1))
    assert not np.allclose(z["phase"][1:], z["bin_centre"][1:])          # targets follow the medoid, not the centre
    assert int(z["K"]) == K and float(z["k_thr"]) == K_THR and z["bin_edges"].shape == (K,)
    assert str(z["run_file"]) == os.path.abspath(run_file)
    assert float(z["rest_threshold_dwell"]) == z["threshold"][0] and np.isfinite(z["rest_threshold_still"])
    np.testing.assert_allclose(z["target_A_m"][0], tj["home_A_m"])
    exp = np.column_stack([z["phase"][1:], 2 * z["phase"][1:], -z["phase"][1:]]) * 1e-3 + [0, 0, 0.01]
    np.testing.assert_allclose(z["target_A_m"][1:], exp, atol=1e-12)
    run = RF.load_reference_run(run_file)                   # file times: board-clock fit, ~1 us off the true ones,
    ref = RF.select_references(run["wfs"], run["t_s"], K, K_THR, run["still_wfs"])   # enough to move a bin-edge pulse
    np.testing.assert_array_equal(z["wf"], ref.wf)
    np.testing.assert_allclose(z["threshold"], ref.threshold)

    before = os.stat(out).st_mtime_ns, open(out, "rb").read()
    with pytest.raises(FileExistsError):
        RF.main([run_file, "--site", "siteA", "--k-thr", str(K_THR), "--out", out])
    with pytest.raises(FileExistsError):
        RF.write_references(out, ref, "siteA", run_file)
    assert (os.stat(out).st_mtime_ns, open(out, "rb").read()) == before


def test_no_targets_writes_nan(run_file, tmp_path, capsys):
    out = RF.main([run_file, "--site", "siteA", "--k", "4", "--k-thr", str(K_THR), "--out",
                   str(tmp_path / "b.npz"), "--no-figure"])
    assert "NO TARGETS FILE" in capsys.readouterr().out
    z = np.load(out)
    assert np.isnan(z["target_A_m"]).all() and str(z["targets_file"]) == ""
    assert not os.path.exists(str(tmp_path / "b.png"))


def test_png_exists_refused(run_file, tmp_path):
    out = str(tmp_path / "c.npz")
    open(str(tmp_path / "c.png"), "wb").close()
    with pytest.raises(FileExistsError, match="c.png"):
        RF.main([run_file, "--site", "siteA", "--k-thr", str(K_THR), "--out", out])
    assert not os.path.exists(out)


def test_default_name_marks_missing_targets(run_file):
    out = RF.main([run_file, "--site", "siteA", "--k", "4", "--k-thr", str(K_THR), "--no-figure"])
    assert out == os.path.join(os.path.dirname(run_file), f"siteA_refs_K04_kthr{K_THR:g}_notargets.npz")
    assert RF.default_path("/x", "siteD", 4, K_THR, True) == f"/x/siteD_refs_K04_kthr{K_THR:g}.npz"


@pytest.mark.parametrize("bad, match", [
    ({"phase": [0.0, np.nan, 1.0]}, "phase has 1 non-finite"),
    ({"target_A_m": [[0, 0, 0], [np.inf, 0, 0], [0, 0, 0]]}, "target_A_m has 1 non-finite"),
    ({"phase": [0.0, 0.5, 0.9]}, "must cover"),
    ({"phase": [0.01, 0.5, 1.0]}, "must cover"),
    ({"phase": [0.0, 0.6, 0.5]}, "strictly increasing"),
    ({"target_A_m": [[0, 0, 0], [0, 0, 0]]}, "need phase"),
    ({"schema": "VPETS_motion_comp/targets/0"}, "schema"),
])
def test_read_targets_validation(tmp_path, bad, match):
    j = {"schema": RF.TARGETS_SCHEMA, "phase": [0.0, 0.5, 1.0], "target_A_m": [[0, 0, 0], [1e-3, 0, 0], [0, 0, 0]],
         "home_A_m": [0, 0, 0]}
    j.update(bad)
    path = tmp_path / "t.json"
    path.write_text(json.dumps(j))                          # json writes NaN / Infinity literals
    with pytest.raises(ValueError, match=match):
        RF.read_targets(str(path))


def test_read_targets_tolerance(tmp_path):
    j = {"schema": RF.TARGETS_SCHEMA, "phase": [5e-7, 0.5, 1.0 - 5e-7], "target_A_m": [[0, 0, 0]] * 3,
         "home_A_m": [0, 0, 0]}
    (tmp_path / "t.json").write_text(json.dumps(j))
    assert RF.read_targets(str(tmp_path / "t.json"))["phase"].shape == (3,)


def test_cli_refuses_k_over_10(run_file, tmp_path, capsys):
    with pytest.raises(SystemExit):
        RF.main([run_file, "--site", "siteA", "--k", "11", "--k-thr", str(K_THR), "--out", str(tmp_path / "e.npz")])
    assert "must be 2..10" in capsys.readouterr().err and not os.path.exists(str(tmp_path / "e.npz"))


def test_aborted_or_other_site_run_refused(tmp_path, recording, fake_cal):
    """An aborted S3 run is refused, not trimmed; so is a run of another site."""
    import h5py
    run = make_run(str(tmp_path / "other.h5"), recording, fake_cal, site="siteZ")
    with pytest.raises(ValueError, match="site"):
        RF.load_reference_run(run, site="siteA")
    assert RF.load_reference_run(run, site="siteZ")["phase"] == "test"
    with h5py.File(run, "a") as fh:                         # a test file of this test's own
        fh.attrs["aborted"] = True
    with pytest.raises(ValueError, match="aborted"):
        RF.load_reference_run(run, site="siteZ")
    with h5py.File(run, "a") as fh:
        del fh.attrs["aborted"]
    with pytest.raises(ValueError, match="aborted"):
        RF.load_reference_run(run)


def test_targets_hash_recorded_and_checked(run_file, tmp_path):
    import targets as TG
    assert RF.TARGETS_SCHEMA == TG.SCHEMA
    tp = str(tmp_path / "siteA_targets.json")
    write_targets(tp)
    out = RF.main([run_file, "--site", "siteA", "--k", "4", "--k-thr", str(K_THR), "--targets", tp,
                   "--out", str(tmp_path / "h.npz"), "--no-figure"])
    z = np.load(out)
    assert str(z["targets_sha256"]) == RF.read_targets(tp)["sha256"] and str(z["save_dir"])
    assert RF.check_targets_link(out)["path"] == tp
    with open(tp, "a") as fh:                               # the targets file changes after the I3 was built
        fh.write(" ")
    with pytest.raises(ValueError, match="changed"):
        RF.check_targets_link(out)
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]
