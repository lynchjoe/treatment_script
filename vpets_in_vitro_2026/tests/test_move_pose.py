"""exp1 staircases as blocking moves (STAIR_MOVE_MODE "move_pose"): plans, validation, the move
worker's fence and stop, the run file, and live results written as they arrive. Fake arm and
synthetic array only; the dry runs are real time, so every motion here is short."""

import threading
import time

import numpy as np
import pytest

import exp1_motion_regimes as M
from common import arm_io, array_io as A, config as C, events, geometry as G, runfile, session


def _short_bound(d, ang, v, a):
    """Stand-in for arm_io.move_time_bound: armctl's 3 s timeout floor would make each dry run minutes long."""
    return arm_io.trapezoid_time(max(d, ang), v, a) + 0.6


@pytest.fixture
def short_stairs(monkeypatch):
    for k, v in {"STAIR_MOVE_MODE": "move_pose", "STAIR_STEPS_M": np.array([0.3e-3, 1.5e-3]), "STAIR_REPEATS": 1,
                 "STAIR_HOLD_S": 0.3, "REF_STILL_S": 1.0, "DRIFT_STILL_S": 1.0}.items():
        monkeypatch.setattr(M, k, v)
    monkeypatch.setattr(arm_io, "move_time_bound", _short_bound)


@pytest.fixture
def fake_arms(monkeypatch):
    made = []

    class Recording(arm_io.FakeURArm):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    monkeypatch.setattr(arm_io, "FakeURArm", Recording)
    return made


# ---- plans --------------------------------------------------------------------------------
def test_plan_and_bound(frames, envelope, monkeypatch):
    monkeypatch.setattr(M, "STAIR_MOVE_MODE", "move_pose")                     # module default is "servo"
    ev = events.event_list(100.0, C.MODE_LIVE)
    phases, params = M.build_phases("stair_axial", 100.0, ev, C.MODE_LIVE)
    ref, test, drift = phases
    assert [p.move_mode for p in phases] == ["move_pose"] * 3 and params["stair_move_mode"] == "move_pose"
    assert ref.move_plan.steps == [] and drift.move_plan.steps == []
    steps = test.move_plan.steps
    n_vis = len(M.STAIR_STEPS_M) * M.STAIR_REPEATS
    assert len(steps) == 2 * n_vis and [s.label for s in steps[:2]] == ["step", "home"]
    assert np.allclose([s.level for s in steps[::2]], test.trajectory.meta["order"])
    assert all(np.allclose(s.target_p_m, [0, 0, s.level]) for s in steps)
    # bound: per move armctl's timeout (3 s floor here) + its 2 s settle timeout + overhead, plus every hold
    per_move = 3.0 + arm_io.AC_SETTLE_TIMEOUT_S + C.MOVE_OVERHEAD_S
    assert test.move_plan.duration_bound_s == pytest.approx(M.STAIR_HOLD_S + 2 * n_vis * (per_move + M.STAIR_HOLD_S))
    assert session.plan(phases, 238)["test"]["n_iter"] == int(test.move_plan.duration_bound_s * 100)
    assert test.move_plan.duration_bound_s > test.trajectory.duration_s
    arm_io.validate_plan(test.move_plan, frames, envelope, arm_io.default_limits())
    assert M.motion_id("stair_axial", 1, phases).startswith("stair-axial-movepose-r1-")
    with pytest.raises(ValueError, match="servo"):
        M.build_phases("stair_rotation", 100.0, ev, C.MODE_LIVE)
    excursion, ep = M.build_phases("axial", 100.0, ev, C.MODE_LIVE)
    assert all(p.move_plan is None for p in excursion) and ep["stair_move_mode"] == "servo"


def test_target_outside_envelope_refused_before_motion(frames, envelope, cal_path, tmp_path, fake_arms, model_small):
    far = envelope.max_excursion_m[2] + 1e-3
    bad = arm_io.MovePlan([arm_io.MoveStep(np.array([0, 0, far]), np.eye(3), 0.1, far),
                           arm_io.MoveStep(np.zeros(3), np.eye(3), 0.1, 0.0, "home")], 0.005, 0.1, 0.0, 10.0)
    with pytest.raises(G.EnvelopeError, match="move 0"):
        arm_io.validate_plan(bad, frames, envelope, arm_io.default_limits())
    fast = arm_io.MovePlan([arm_io.MoveStep(np.array([0, 0, 1e-3]), np.eye(3), 0.1),
                            arm_io.MoveStep(np.zeros(3), np.eye(3), 0.1)], envelope.max_speed_m_s * 1.5, 0.1, 0.0, 10.0)
    with pytest.raises(G.EnvelopeError, match="speed"):
        arm_io.validate_plan(fast, frames, envelope, None)
    # session.run refuses before any device is touched
    tr = G.hold(np.zeros(3), np.eye(3), 1.0)
    ph = [session.PhaseSpec("a", "test", tr, [A.interrogation_event()], 10.0, move_plan=bad)]
    with pytest.raises(G.EnvelopeError):
        session.run("x", ph, session.Devices(n_channels=8, synthetic_model=model_small), cal_path,
                    out_path=str(tmp_path / "bad.h5"))
    assert fake_arms == [] and not (tmp_path / "bad.h5").exists()
    # the worker re-validates from the measured pose and sends nothing for a bad target
    with arm_io.open_arm(None) as arm:
        plog = arm_io.PoseLogger(arm, arm_io.SetpointBox()).start()
        w = arm_io.MoveSequenceWorker(arm, bad, frames=frames, env=envelope, fence=G.RuntimeFence(frames, envelope),
                                      plog=plog).start()
        while not w.sequence_done():
            time.sleep(0.01)
        with pytest.raises(G.EnvelopeError):
            w.finish()
        plog.stop()
        assert arm.moves == [] and np.isnan(w.rec["t_issue"]).all()


# ---- the worker ---------------------------------------------------------------------------
def _worker(arm, frames, envelope, steps, v=0.005, hold0=0.0):
    plog = arm_io.PoseLogger(arm, arm_io.SetpointBox()).start()
    plan = arm_io.MovePlan(steps, v, 0.1, hold0, 30.0)
    return plog, arm_io.MoveSequenceWorker(arm, plan, frames=frames, env=envelope,
                                           fence=G.RuntimeFence(frames, envelope), plog=plog).start()


def test_request_stop_interrupts_move_in_flight(frames, envelope):
    with arm_io.open_arm(None) as arm:
        plog, w = _worker(arm, frames, envelope, [arm_io.MoveStep(np.array([0, 0, 5e-3]), np.eye(3), 0.1, 5e-3),
                                                  arm_io.MoveStep(np.zeros(3), np.eye(3), 0.1)], v=0.002)
        time.sleep(0.5)                                          # 5 mm at 2 mm/s: mid-move
        w.request_stop()
        w.wait(3.0)
        plog.stop()
        assert w.outcome == "stopped" and "exc" not in w.box and arm.n_stop >= 1
        assert np.isfinite(w.rec["t_issue"][0]) and np.isnan(w.rec["t_return"]).all()


def test_monitor_stops_on_measured_excursion(frames, envelope):
    with arm_io.open_arm(None) as arm:
        plog, w = _worker(arm, frames, envelope, [arm_io.MoveStep(np.array([0, 0, 0.5e-3]), np.eye(3), 2.0, 0.5e-3),
                                                  arm_io.MoveStep(np.zeros(3), np.eye(3), 0.1)])
        time.sleep(0.5)                                          # holding at the step
        arm.inject_offset_m = np.array([0.0, 0.0, 0.05])         # 50 mm: outside envelope and tracking limit
        t0 = time.perf_counter()
        while not w.sequence_done() and time.perf_counter() - t0 < 3.0:
            time.sleep(0.01)
        with pytest.raises(G.FenceViolation):
            w.finish()
        plog.stop()
        assert arm.n_stop >= 1 and w.rec["hold_t1"][0] - w.rec["hold_t0"][0] < 1.5


# ---- live results reach the file as they arrive -----------------------------------------
def test_live_sink_then_segment_no_duplicates(tmp_path, fake_cal, channels_small):
    ev = A.interrogation_event()
    w = runfile.RunWriter(str(tmp_path / "l.h5"), experiment="t", params={}, calibration=fake_cal,
                          channels=channels_small, devices={})
    w.begin_phase("p", "test", [ev], 10.0, "p_loop", 6, 1, mode="live")
    bv = np.random.default_rng(0).random((6, 34, 10)).astype(np.float32)
    full = A.live_chunk(np.arange(6.0), np.arange(6), bv, channels_small)
    sink = w.live_sink("p")
    sink({k: v[:4] for k, v in full.items()} | {"host_t_before": -1.0, "host_t_after": -0.5})
    lg = w.f["phases/p/live"]                                  # flushed mid-segment: 4 rows, incomplete
    assert lg["score"].shape == (4,) and not lg.attrs["complete"] and lg.attrs["host_t_after"] == -0.5
    seg = A.SegmentData("p_loop", [ev.name], 6, {}, np.zeros((0, len(channels_small))), 0.0, 0.1, 1.0, np.zeros(0),
                        np.zeros(0, np.int64), live=full)
    w.add_segment("p", seg)
    w.close()
    with runfile.RunFile(str(tmp_path / "l.h5")) as rf:
        live = rf.phase("p").live
        assert np.array_equal(live["host_t"], np.arange(6.0)) and np.allclose(live["board_vals"], bv)
        assert rf.phase("p").g["live"].attrs["complete"]



# ---- end to end -----------------------------------------------------------------------------
def test_move_pose_staircase_end_to_end(tmp_path, cal_path, short_stairs, fake_arms):
    (path,) = M.main(["--calibration", cal_path, "--regime", "stair_axial", "--mode", "live", "--rate", "10",
                      "--channels", "16", "--out-dir", str(tmp_path)])
    (arm,) = fake_arms
    assert arm.commands == [] and len(arm.moves) == 4             # no servo setpoint, one move_pose per step
    assert all(v == M.STAIR_SPEED_M_S and a == M.EXCURSION_ACCEL_M_S2 for _, v, a in arm.moves)
    with runfile.RunFile(path) as rf:
        assert not rf.attrs["aborted"] and rf.phase_names == ["reference", "test", "drift"]
        assert [rf.phase(n).move_mode for n in rf.phase_names] == ["move_pose"] * 3
        assert "movepose" in rf.params["exp1"]["motion_id"] and rf.params["exp1"]["stair_move_mode"] == "move_pose"
        for n in ("reference", "drift"):
            mv = rf.phase(n).moves
            assert len(mv["t_issue"]) == 0 and mv["attrs"]["reason"] == "done"   # still: no motion command
        test = rf.phase("test")
        mv = test.moves
        at = mv["attrs"]
        assert at["n_returned"] == 4 and at["reason"] == "done" and at["arm_finished_before_array_end"] is True
        assert list(mv["label"]) == ["step", "home"] * 2 and np.allclose(mv["level"][::2], test.trajectory_meta["order"])
        ti, tr_, h0, h1 = mv["t_issue"], mv["t_return"], mv["hold_t0"], mv["hold_t1"]
        assert np.all(ti < tr_) and np.array_equal(tr_, h0) and np.all(h1 - h0 == pytest.approx(M.STAIR_HOLD_S, abs=0.05))
        assert np.all(ti[1:] >= h1[:-1]) and at["initial_hold_t1"] - at["initial_hold_t0"] == pytest.approx(M.STAIR_HOLD_S, abs=0.05)
        assert at["array_end_t"] > h1[-1]
        live = test.live
        n_plan = int(test.g.attrs["n_iter_per_segment"])
        assert len(live["score"]) == n_plan and test.g["live"].attrs["complete"] and test.g["live"].attrs["streamed"]
        log = rf.arm_log()
        assert np.isnan(log["commanded_tcp"]).all()               # no setpoints in this mode
        for i in range(len(ti)):                                  # logged pose at mid-hold = the commanded target
            k = np.searchsorted(log["host_t"], 0.5 * (h0[i] + h1[i]))
            assert np.linalg.norm(log["p_m"][k] - mv["target_p_m"][i]) < 0.1e-3
    tr = arm_io.tracking_report(arm_io.PoseLog(log["host_t"], log["ctrl_t"], log["seq"], log["actual_tcp"],
                                               log["commanded_tcp"], log["qd"]), None)
    assert tr == {"n": 0}


def test_stale_pose_abort_keeps_partial_live(tmp_path, cal_path, short_stairs, fake_arms, model_small):
    ev = events.event_list(20.0, C.MODE_LIVE)
    phases, params = M.build_phases("stair_axial", 20.0, ev, C.MODE_LIVE)
    dev = session.Devices(n_channels=16, synthetic_model=model_small, fake_arm={"freeze_after_moves": 3})
    out = str(tmp_path / "stale.h5")
    with pytest.raises(RuntimeError, match="stale"):
        session.run("exp1", phases, dev, cal_path, out_path=out, params={"exp1": params})
    (arm,) = fake_arms
    assert arm.frozen and arm.n_stop >= 1
    with runfile.RunFile(out) as rf:
        assert rf.attrs["aborted"] and "stale" in rf.attrs["abort_reason"]
        test = rf.phase("test")
        g = test.g["live"]
        n = len(test.live["score"])
        assert 10 < n < int(test.g.attrs["n_iter_per_segment"]) and not g.attrs["complete"] and g.attrs["n_flushed"] == n
        assert np.all(np.diff(test.live["host_t"]) > 0)
        mv = test.moves
        assert mv["attrs"]["aborted"] and np.isfinite(mv["t_issue"][:3]).all() and np.isnan(mv["t_return"][2:]).all()
        assert "stale" in mv["attrs"]["reason"]


def test_servo_staircase_still_runs(tmp_path, cal_path, short_stairs, fake_arms, monkeypatch):
    monkeypatch.setattr(M, "STAIR_MOVE_MODE", "servo")
    (path,) = M.main(["--calibration", cal_path, "--regime", "stair_axial", "--mode", "live", "--rate", "10",
                      "--channels", "16", "--out-dir", str(tmp_path)])
    (arm,) = fake_arms
    assert arm.moves == [] and len(arm.commands) > 100
    with runfile.RunFile(path) as rf:
        assert not rf.attrs["aborted"] and [rf.phase(n).move_mode for n in rf.phase_names] == ["servo"] * 3
        assert rf.phase("test").moves == {} and "movepose" not in rf.params["exp1"]["motion_id"]
        assert np.isfinite(rf.arm_log()["commanded_tcp"]).all(axis=1).any()


def test_ctrl_c_mid_move_stops_arm(tmp_path, cal_path, short_stairs, fake_arms, model_small):
    """A real SIGINT while the first blocking move is in flight: RunAborted after cleanup, the move
    interrupted by arm.stop(), live results so far in the file."""
    import os
    import signal
    ev = events.event_list(20.0, C.MODE_LIVE)
    phases, params = M.build_phases("stair_axial", 20.0, ev, C.MODE_LIVE)
    slow = arm_io.MovePlan(phases[1].move_plan.steps, 0.001, 0.1, 1.2, phases[1].move_plan.duration_bound_s + 5)
    phases[1].move_plan = slow                                 # 1 mm/s: the first move lasts ~0.3 s

    def press():
        t0 = time.perf_counter()
        while not (fake_arms and fake_arms[0].moves) and time.perf_counter() - t0 < 20:
            time.sleep(0.005)
        time.sleep(0.1)
        os.kill(os.getpid(), signal.SIGINT)
    th = threading.Thread(target=press, daemon=True)
    th.start()
    out = str(tmp_path / "ctrlc.h5")
    with pytest.raises(session.RunAborted):
        session.run("exp1", phases, session.Devices(n_channels=16, synthetic_model=model_small), cal_path,
                    out_path=out, params={"exp1": params})
    th.join(1.0)
    (arm,) = fake_arms
    assert arm.n_stop >= 1 and len(arm.moves) == 1
    with runfile.RunFile(out) as rf:
        test = rf.phase("test")
        mv = test.moves
        assert rf.attrs["aborted"] and mv["attrs"]["reason"] == "stopped" and mv["attrs"]["aborted"]
        assert np.isfinite(mv["t_issue"][0]) and np.isnan(mv["t_return"]).all()
        assert len(test.live["score"]) > 10 and not test.g["live"].attrs["complete"]
