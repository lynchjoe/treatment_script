"""PoseLogger.window / since and the mid-run pose readers built on them (no O(n) GIL holds)."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from armctl import MotionParams, Pose

from common import arm_io, array_io as A, config as C, geometry as G, session
from common.sync import interp_pose


def _filled_logger(n: int, seed: int = 0) -> arm_io.PoseLogger:
    """A PoseLogger (thread never started) holding ``n`` synthetic rows: jittered 8 ms stamps, a
    moving TCP near the rotvec flip at pi."""
    rng = np.random.default_rng(seed)
    plog = arm_io.PoseLogger(None, arm_io.SetpointBox())
    host = 100.0 + np.cumsum(rng.uniform(0.004, 0.012, n))
    s = np.linspace(0.0, 1.0, n)
    rv = np.column_stack([np.pi - 0.01 * np.sin(7 * s), 0.01 * np.cos(5 * s), 0.005 * s])
    pos = np.column_stack([0.40 + 1e-3 * np.sin(3 * s), -0.35 + 1e-3 * s, 0.45 + 1e-4 * rng.normal(size=n)])
    plog._rows = [(host[i], 5000.0 + 0.008 * i, float(i + 1), *pos[i], *rv[i], *(np.nan,) * 6, 0.0, *(0.0,) * 6)
                  for i in range(n)]
    plog._lag = [1e-4] * n
    return plog


def _old_pose(plog: arm_io.PoseLogger, frames, t: np.ndarray):
    """The pre-window pose_provider body: full-log copy, clipped to the log ends."""
    log = plog.log()
    p, R = frames.array_from_tcp(log.actual)
    tq = np.clip(np.asarray(t, float), log.host_t[0], log.host_t[-1])
    return interp_pose(tq, log.host_t, p, G.R_to_rotvec(R))


def _same(a, b) -> None:
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def test_window_matches_full_log(frames):
    plog = _filled_logger(3000)
    full = plog.log()
    h = full.host_t
    rng = np.random.default_rng(1)
    cases = [(h[0] - 5, h[0] - 1), (h[-1] + 1, h[-1] + 5), (h[0] - 1, h[-1] + 1), (h[10], h[10]), (h[0], h[0]),
             (h[-1], h[-1]), (h[5] + 1e-4, h[6] - 1e-4), (h[100], h[50])]
    for _ in range(200):
        a, b = np.sort(rng.uniform(h[0] - 1, h[-1] + 1, 2))
        cases.append((a, min(b, a + rng.exponential(0.5))))
    for t0, t1 in cases:
        w = plog.window(t0, t1)
        lo, hi = min(t0, t1), max(t0, t1)
        assert len(w.host_t) >= 2
        assert np.all((h >= lo) & (h <= hi) <= np.isin(h, w.host_t))     # every row in [t0, t1] is in the window
        i0 = int(np.searchsorted(h, w.host_t[0]))
        np.testing.assert_array_equal(w.host_t, h[i0:i0 + len(w.host_t)])  # a contiguous slice of the log
        np.testing.assert_array_equal(w.actual, full.actual[i0:i0 + len(w.host_t)])
        assert w.host_t[0] <= max(lo, h[0]) and w.host_t[-1] >= min(hi, h[-1])  # brackets the query
        tq = np.linspace(t0, t1, 7)
        log_w = plog.window(t0, t1)
        p, R = frames.array_from_tcp(log_w.actual)
        new = interp_pose(np.clip(tq, log_w.host_t[0], log_w.host_t[-1]), log_w.host_t, p, G.R_to_rotvec(R))
        _same(new, _old_pose(plog, frames, tq))


def test_window_edges():
    empty = arm_io.PoseLogger(None, arm_io.SetpointBox())
    assert len(empty.window(0.0, 1.0).host_t) == 0
    assert empty.window(0.0, 1.0).actual.shape == (0, 6)
    one = _filled_logger(1)
    assert len(one.window(-1e9, -1e9).host_t) == 1 and len(one.window(1e9, 1e9).host_t) == 1
    plog = _filled_logger(50)
    h = plog.log().host_t
    np.testing.assert_array_equal(plog.window(h[0] - 10, h[0] - 9).host_t, h[:2])      # before the first row
    np.testing.assert_array_equal(plog.window(h[-1] + 9, h[-1] + 10).host_t, h[-2:])   # after the last row
    np.testing.assert_array_equal(plog.window(h[0] - 1, h[-1] + 1).host_t, h)
    np.testing.assert_array_equal(plog.since(45).host_t, h[45:])
    assert len(plog.since(50).host_t) == 0


def test_log_carries_logger_lag():
    plog = _filled_logger(20)
    log = plog.log()
    assert log.logger_lag_s.dtype == np.float32 and len(log.logger_lag_s) == 20
    assert plog.window(0, 1e9).logger_lag_s is None


@pytest.fixture(scope="module")
def recorded_log():
    """A real FakeURArm log through PoseLogger: two blocking moves with a rotation, then stopped."""
    with arm_io.open_arm(None) as arm:
        plog = arm_io.PoseLogger(arm, arm_io.SetpointBox()).start()
        home = np.asarray(arm_io.FAKE_HOME_TCP, float)
        R = G.rotvec_to_R(home[3:]) @ G.rotvec_to_R(np.array([0.0, 0.0, np.deg2rad(0.5)]))
        tgt = np.concatenate([home[:3] + [2e-3, 0, 0], G.R_to_rotvec(R)])
        arm.move_pose(Pose.from_vec(tgt), MotionParams(velocity=0.01, acceleration=0.1, blend_radius=0.0))
        arm.move_pose(Pose.from_vec(home), MotionParams(velocity=0.01, acceleration=0.1, blend_radius=0.0))
        plog.stop()
    assert plog.n_rows() > 50
    return plog


def test_pose_provider_and_chooser_match_full_copy(recorded_log, frames, channels_small, monkeypatch):
    plog = recorded_log
    h = plog.log().host_t
    span = h[-1] - h[0]
    queries = [np.linspace(h[0] + 0.1 * span, h[0] + 0.3 * span, 64), np.linspace(h[0] - 1, h[0] + 0.05, 10),
               np.linspace(h[-1] - 0.05, h[-1] + 1, 10), np.linspace(h[0] - 1, h[-1] + 1, 40), np.array([h[17]]),
               np.array([h[3], np.nan, h[40]]), np.zeros(0)]
    new_f = session.pose_provider(plog, frames)
    new = [new_f(q) for q in queries]
    prf = 50.0
    n = int(0.6 * span * prf)
    rng = np.random.default_rng(3)
    wfs = rng.integers(-500, 500, (n, len(channels_small), 64)).astype(np.int16)
    board_t = 2000.0 + np.arange(n)[:, None] / prf + 1e-7 * rng.normal(size=(n, len(channels_small)))
    src = SimpleNamespace(channels=channels_small, seg_h1=h[0] + 0.1 * span)
    new_ref = {r: session.reference_chooser(r, plog, frames, src, 0.01)(wfs, board_t) for r in ("medoid", "home_medoid")}
    monkeypatch.setattr(session, "_log_window", lambda pl, t: pl.log())                  # the old full-copy path
    old_f = session.pose_provider(plog, frames)
    for q, got in zip(queries, new):
        _same(got, old_f(q))
        _same(got, _old_pose(plog, frames, q))
    for r, got in new_ref.items():
        old = session.reference_chooser(r, plog, frames, src, 0.01)(wfs, board_t)
        assert got["index"] == old["index"] and got["rule"] == old["rule"]
        np.testing.assert_array_equal(got["set_idx"], old["set_idx"])
        np.testing.assert_allclose(got["p_m"], old["p_m"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(got["rotvec"], old["rotvec"], rtol=0, atol=1e-12)


@pytest.mark.clock_speedup(1)
def test_pose_provider_cost_does_not_grow_with_log(frames):
    """Per-call cost at 100k rows vs 5k rows (the full-copy version was ~20x: 8 vs 160 ms)."""
    def cost(n: int) -> float:
        plog = _filled_logger(n, seed=n)
        f = session.pose_provider(plog, frames)
        h_end = plog._rows[-1][0]
        tq = h_end - 0.5 + np.arange(C.WRITE_CHUNK_PULSES) / 100.0      # one render block near the end of the log
        f(tq)
        best = np.inf
        for _ in range(15):
            t0 = time.perf_counter()
            f(tq)
            best = min(best, time.perf_counter() - t0)
        return best
    small, big = cost(5_000), cost(100_000)
    assert big < 3.0 * small + 2e-3, f"pose_provider {small * 1e3:.2f} ms at 5k rows, {big * 1e3:.2f} ms at 100k"


def test_loop_stall_log_is_bounded(monkeypatch):
    clock = iter(np.arange(0.0, 100.0, 0.05))                            # every iteration 50 ms
    monkeypatch.setattr(A, "time", SimpleNamespace(perf_counter=lambda: float(next(clock))))
    s = A.LoopStallLog(threshold_s=0.02, max_n=3)
    s.begin()
    for _ in range(5):
        s.tick()
    s.end()
    s.tick()                                                             # after end(): restarts, not counted
    tab = s.table()
    assert len(tab["host_t"]) == 3 and tab["attrs"]["n_total"] == 5 and tab["attrs"]["n_iterations"] == 5
    np.testing.assert_allclose(tab["dur_s"], 0.05)
    assert tab["attrs"]["max_s"] == pytest.approx(0.05)
