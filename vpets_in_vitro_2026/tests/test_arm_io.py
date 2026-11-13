import threading
import time

import numpy as np
import pytest

from common import arm_io, config as C, geometry as G


@pytest.fixture
def fake_arm():
    with arm_io.open_arm(None) as arm:
        yield arm


def _ctx(arm, frames, envelope):
    sp = arm_io.SetpointBox()
    plog = arm_io.PoseLogger(arm, sp).start()
    return dict(arm=arm, fence=G.RuntimeFence(frames, envelope), plog=plog, setpoints=sp,
                limits=arm_io.default_limits())


def test_preflight_and_packets(fake_arm):
    assert arm_io.preflight(fake_arm)["safety_mode"] == "NORMAL"
    plog = arm_io.PoseLogger(fake_arm, arm_io.SetpointBox()).start()
    time.sleep(1.0)
    log = plog.stop()
    rep = arm_io.packet_report(log)
    assert 110 <= rep["n_packets"] <= 135
    # under CPU load the logger thread can wake late and miss a packet; that is real loss and
    # must be reported, consistently: every missing controller tick is a logger miss here
    assert rep["ctrl_dropped"] == rep["logger_missed"] <= 0.02 * rep["n_packets"]
    assert np.all(np.diff(log.ctrl_t) > 0) and np.all(np.diff(log.host_t) > 0)
    assert np.all(np.isnan(log.commanded))


def test_packet_loss_is_reported():
    with arm_io.open_arm(None, fake_kwargs={"drop_prob": 0.1, "seed": 3}) as arm:
        plog = arm_io.PoseLogger(arm, arm_io.SetpointBox()).start()
        time.sleep(1.0)
        rep = arm_io.packet_report(plog.stop())
    assert rep["ctrl_dropped"] > 3


def test_stream_tracks_with_lag(fake_arm, frames, envelope):
    ctx = _ctx(fake_arm, frames, envelope)
    tr = G.excursion((0, 0, 1), dist_m=0.01, speed_m_s=0.02, repeats=1, hold_s=0.3)
    tcp = frames.tcp_from_array(tr.p, tr.R)
    res = arm_io.stream_trajectory(tcp_poses=tcp, stop_event=threading.Event(), **ctx)
    assert res.reason == "done" and res.n_sent == len(tcp) and res.settled
    log = ctx["plog"].stop()
    rep = arm_io.tracking_report(log, frames)
    assert rep["best_lag_s"] == pytest.approx(C.TRACKING_LAG_S, abs=0.012)
    assert rep["rms_err_at_lag_m"] < 2e-4
    assert rep["max_disp_m"] == pytest.approx(0.01, abs=2e-4)
    # commanded column holds the setpoints that were written
    cmd = log.commanded[np.all(np.isfinite(log.commanded), axis=1)]
    assert len(cmd) >= len(tcp) - 2


def test_fence_stops_on_measured_excursion(fake_arm, frames, envelope):
    ctx = _ctx(fake_arm, frames, envelope)
    tr = G.excursion((0, 0, 1), dist_m=0.005, speed_m_s=0.01, repeats=2, hold_s=0.3)
    tcp = frames.tcp_from_array(tr.p, tr.R)
    w = arm_io.ArmWorker(tcp_poses=tcp, **ctx).start()
    w.started.wait(2.0)
    time.sleep(0.3)
    fake_arm.inject_offset_m = np.array([0.0, 0.0, 0.05])  # measured pose jumps 50 mm in base z
    with pytest.raises(G.FenceViolation):
        w.join(5.0)
    assert not fake_arm.servo_active
    ctx["plog"].stop()


def test_stop_event_ends_stream(fake_arm, frames, envelope):
    ctx = _ctx(fake_arm, frames, envelope)
    tr = G.excursion((0, 0, 1), dist_m=0.005, speed_m_s=0.005, repeats=1, hold_s=1.0)
    w = arm_io.ArmWorker(tcp_poses=frames.tcp_from_array(tr.p, tr.R), **ctx).start()
    w.started.wait(2.0)
    time.sleep(0.2)
    w.stop_event.set()
    res = w.join(3.0)
    assert res.reason == "stop_event" and res.n_sent < res.n_total
    assert ctx["setpoints"].get() is None
    ctx["plog"].stop()


def test_guard_refuses_far_first_pose(fake_arm, frames, envelope):
    from armctl.core.exceptions import SafetyError
    ctx = _ctx(fake_arm, frames, envelope)
    tr = G.hold(np.array([0, 0, 0.004]), np.eye(3), 0.2)
    with pytest.raises(SafetyError):
        arm_io.stream_trajectory(tcp_poses=frames.tcp_from_array(tr.p, tr.R), stop_event=threading.Event(), **ctx)
    assert fake_arm.commands == []
    ctx["plog"].stop()
