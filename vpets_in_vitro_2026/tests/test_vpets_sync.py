import numpy as np
import pytest

from common import geometry as G, sync, vpets as V


def test_distance_is_widened():
    a = np.full((1, 4, 100), 2000, np.int16)
    b = np.full((4, 100), -2000, np.int16)
    exact = 4 * 100 * 4000 ** 2
    assert V.sq_distance(a, b)[0] == exact
    naive = int(np.sum((a[0] - b) ** 2))  # the int16 bug the decisions warn about
    assert naive != exact


def test_distance_matrix_exact(rng):
    w = rng.integers(-2048, 2048, (12, 30, 50)).astype(np.int16)
    D = V.distance_matrix(w)
    brute = np.array([[np.sum((w[i].astype(np.int64) - w[j]) ** 2) for j in range(12)] for i in range(12)])
    assert np.array_equal(D, brute.astype(float))


def _pig_reference(ref):
    """RGH:176-197 verbatim in substance (k = 1)."""
    n = ref.shape[0]
    s = np.zeros(n)
    for i in range(n):
        s[i] = np.sum((ref - ref[i].astype(np.int32)) ** 2)
    m = int(np.argmin(s))
    amps = np.array([np.sum((ref[m].astype(np.int32) - ref[g]) ** 2) for g in range(n)], float)
    amps = np.delete(amps, m)
    mid = np.mean(amps)
    thr = np.mean(amps[amps > mid]) - np.std(amps[amps > mid]) * 1
    return m, thr


def test_reference_matches_pig(rng):
    base = rng.integers(-200, 200, (8, 40))
    ref = (base[None] + rng.normal(0, 5, (30, 8, 40)) + np.linspace(0, 30, 30)[:, None, None]).astype(np.int16)
    r = V.make_reference(ref)
    m, thr = _pig_reference(ref)
    assert r.index == m
    assert float(r.threshold(1.0)) == pytest.approx(thr, rel=1e-12)
    sc = V.scores(ref, [r])
    assert sc[m, 0] == 0


def test_classify_sweep_and_matched_specificity(rng):
    base = rng.integers(-300, 300, (6, 60)).astype(float)
    still = (base[None] + rng.normal(0, 3, (60, 6, 60))).astype(np.int16)
    moved = (base[None] + 40 + rng.normal(0, 3, (40, 6, 60))).astype(np.int16)
    refs = V.make_references(still[:30], [np.arange(30)])
    test = np.concatenate([still[30:], moved])
    truth = np.r_[np.zeros(30, bool), np.ones(40, bool)]
    sc = V.scores(test, refs)
    sw = V.sweep_k(sc, refs, np.array([-3.0, 0.0, 1.0, 3.0]), truth)
    assert sw["sensitivity"][-1] == 1.0
    assert np.all(np.diff(sw["specificity"]) <= 0)  # larger k -> lower threshold -> fewer matches
    m = V.metrics_at_specificity(sc.min(axis=1), truth, 0.9)
    assert m["specificity"] >= 0.9 and m["sensitivity"] == 1.0
    assert V.confusion(np.array([1, 0], bool), np.array([1, 1], bool))["sensitivity"] == 0.5


def test_truth_moved():
    p = np.array([[0, 0, 0], [0, 0, 0.0004], [0, 0, 0.0006], [0, 0, 0]])
    R = np.stack([np.eye(3)] * 3 + [G.axis_angle_R([1, 0, 0], np.deg2rad(1))])
    assert list(V.truth_moved(p, R, 5e-4, np.deg2rad(0.5))) == [False, False, True, True]


def test_board_clock_fit(rng):
    n = 500
    t = np.arange(n) * 0.01
    boards = np.repeat([0, 1, 2], 4)
    off, skew = {0: 1000.0, 1: 1000.2, 2: 999.9}, {0: 0, 1: 40e-6, 2: -30e-6}
    bt = np.stack([off[b] + t * (1 + skew[b]) for b in boards], axis=1) + rng.normal(0, 5e-6, (n, len(boards)))
    fit = sync.fit_board_clocks(bt, boards)
    assert fit["ref_board"] == 0
    assert fit["fits"][1].b == pytest.approx(1 / (1 + 40e-6), abs=2e-6)
    assert fit["spread_s"].max() < 1e-4
    assert np.allclose(fit["ref_t"] - fit["ref_t"][0], t, atol=5e-5)


def test_lower_envelope_recovers_line(rng):
    x = np.sort(rng.uniform(0, 60, 7500))
    y = 3.0 + (1 + 25e-6) * x + rng.exponential(0.001, len(x))
    f = sync.fit_controller_to_host(x, y)
    assert f.b == pytest.approx(1 + 25e-6, abs=3e-6)
    assert np.abs(f(x) - (3.0 + (1 + 25e-6) * x)).max() < 3e-4
    assert f.residual.min() >= -1e-12


def test_array_to_host_anchors():
    ref_t = 500.0 + np.arange(300) * 0.01
    first = np.array([0, 150])
    hb = np.array([10.0, 10.0 + 1.5 + 0.3])
    f = sync.fit_array_to_host(ref_t, first, hb, hb + 0.002, start_latency_s=0.004)
    assert f(ref_t[0]) == pytest.approx(10.005)
    f1 = sync.fit_array_to_host(ref_t, first[:1], hb[:1], hb[:1] + 0.002, 0.004)
    assert f1.b == 1.0


def test_interp_pose():
    t = np.array([0.0, 1.0, 2.0])
    p = np.array([[0, 0, 0], [0, 0, 1.0], [0, 0, 1.0]])
    rv = np.array([[0, 0, 0], [0, 0, 0.2], [0, 0, 0.2]])
    pq, Rq = sync.interp_pose(np.array([0.5, 1.5, 3.0]), t, p, rv)
    assert pq[0, 2] == pytest.approx(0.5) and np.isnan(pq[2]).all()
    assert G.rot_angle(Rq[0]) == pytest.approx(0.1)
