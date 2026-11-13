"""Regression tests for the safety gates (review 2026-11-13). All fakes; nothing touches hardware."""

import datetime
import json

import numpy as np
import pytest

from common import array_io as A, arm_io, calibration, config as C, geometry as G, runfile, session, sync
from common import vpets as V


def _phase(prf=10.0, dist=0.002):
    tr = G.excursion((0, 0, 1), dist_m=dist, speed_m_s=0.01, hold_s=0.3, repeats=1)
    return [session.PhaseSpec("a", "test", tr, [A.interrogation_event()], prf)]


# ---- 1. Ctrl-C ends the invocation; one real run per process ------------------------------
def test_ctrl_c_raises_after_cleanup(cal_path, tmp_path, monkeypatch, model_small):
    def boom(self, *a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(A.SyntheticSource, "run_segment", boom)
    started = []
    with pytest.raises(session.RunAborted) as ei:
        for prf in (10.0, 20.0):                                      # an experiment's rate loop
            started.append(prf)
            session.run("x", _phase(prf), session.Devices(n_channels=8, synthetic_model=model_small), cal_path,
                        out_path=str(tmp_path / f"r{prf:g}.h5"))
    assert started == [10.0] and ei.value.path.endswith("r10.h5")
    with runfile.RunFile(ei.value.path) as rf:
        assert rf.attrs["aborted"]


def test_one_real_device_run_per_process(monkeypatch):
    monkeypatch.setattr(session, "_REAL_RUN_CLAIMED", None)
    session.claim_real_device_run("first")
    with pytest.raises(RuntimeError, match="one real-device run"):
        session.claim_real_device_run("second")


# ---- 2. explicit affirmative --------------------------------------------------------------
@pytest.mark.parametrize("ans", ["", "n", "no", "q", "yes", "Go "])
def test_require_word_refuses(ans):
    if ans.strip() == "go":
        return
    with pytest.raises(KeyboardInterrupt):
        session.require_word(lambda s: ans, "move?")


def test_require_word_eof_and_go():
    def eof(s):
        raise EOFError
    with pytest.raises(KeyboardInterrupt):
        session.require_word(eof, "move?")
    session.require_word(lambda s: "go", "move?")


# ---- 3./4. calibration freshness, confirmation, caps, clearance ------------------------------
def test_calibration_caps_reject_not_clamp(fake_cal):
    for key, val in (("fence_margin_m", 1.0), ("max_tracking_error_m", 10.0), ("max_tcp_excursion_m", 0.5),
                     ("max_accel_m_s2", 5.0), ("max_ang_accel_rad_s2", 10.0), ("fence_margin_rad", 1.0),
                     ("clearance_m", 5.0), ("clearance_m", None)):
        c = json.loads(json.dumps(fake_cal))
        c["envelope"][key] = val
        with pytest.raises(calibration.CalibrationError):
            calibration.validate(c)


def test_calibration_freshness_and_confirmation(fake_cal):
    calibration.check_fresh(fake_cal)
    old = dict(fake_cal, created_utc=(datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=2)).isoformat())
    with pytest.raises(calibration.CalibrationError, match="old"):
        calibration.check_fresh(old)
    calibration.check_fresh(old, allow_old=True)
    for ans in ("", "y", "yes"):
        with pytest.raises(KeyboardInterrupt):
            calibration.confirm_for_invocation(fake_cal, lambda s, a=ans: a)
    calibration.confirm_for_invocation(fake_cal, lambda s: "confirm")


def test_real_arm_refuses_unconfirmed_axes(fake_cal, tmp_path, monkeypatch):
    c = dict(fake_cal, dry_run=False, axes_confirmed=False, robot_host="192.0.2.1")
    p = tmp_path / "c.json"
    p.write_text(json.dumps(c))
    with pytest.raises(calibration.CalibrationError, match="axes"):
        session.run("x", _phase(), session.Devices(arm_host="192.0.2.1"), str(p), out_path=str(tmp_path / "o.h5"),
                    confirm=lambda s: "confirm")


def test_clearance_enforced(frames, envelope):
    toward = G.excursion((0, 0, -1), dist_m=0.02, speed_m_s=0.01, repeats=1, hold_s=0.2)
    env = G.Envelope(**{**envelope.to_dict(), "max_excursion_m": (0.025,) * 3, "clearance_m": 0.02})
    with pytest.raises(G.EnvelopeError, match="toward the array"):
        G.validate_trajectory(toward, frames, env)
    fence = G.RuntimeFence(frames, env)
    with pytest.raises(G.FenceViolation, match="toward the array"):
        fence.check_target(frames.tcp_from_array(np.array([0, 0, -0.0165]), np.eye(3)))


# ---- 5./6. supply only around acquisition; cleanup survives write errors ----------------------
class _HVSource(A.SyntheticSource):
    """Synthetic records, but it says it is the real array with a supply (tests the session flow)."""
    real = True
    instances: list = []

    def __init__(self, channels, use_power_supply=False, ps_voltage=None, ps_current=None, **kw):
        super().__init__(channels, realtime=True)
        self.closed = False
        _HVSource.instances.append(self)

    def close(self, kill=False):
        self.closed = True


def _hv_run(tmp_path, cal_path, monkeypatch, answers):
    monkeypatch.setattr(session, "_REAL_RUN_CLAIMED", None)
    monkeypatch.setattr(A, "TransducerSource", _HVSource)
    _HVSource.instances.clear()
    log = []

    def ask(prompt):
        log.append(("prompt", prompt))
        return answers(prompt)
    dev = session.Devices(real_array=True, use_power_supply=True, ps_voltage=40, ps_current=5)
    return dev, ask, log


def test_hv_on_only_around_acquisition(cal_path, tmp_path, monkeypatch):
    dev, ask, log = _hv_run(tmp_path, cal_path, monkeypatch, lambda p: "ENABLE" if "'ENABLE'" in p else "go")
    session.run("x", _phase(), dev, cal_path, out_path=str(tmp_path / "hv.h5"), confirm=ask)
    src = _HVSource.instances[0]
    states = [s for s, _ in src.hv_log]
    assert states[0] == "on" and states[-1] == "off" and not src.hv_live and src.closed
    assert any("'ENABLE'" in p for _, p in log)


def test_hv_refused_without_enable(cal_path, tmp_path, monkeypatch):
    dev, ask, log = _hv_run(tmp_path, cal_path, monkeypatch, lambda p: "go")
    with pytest.raises(session.RunAborted):
        session.run("x", _phase(), dev, cal_path, out_path=str(tmp_path / "hv2.h5"), confirm=ask)
    src = _HVSource.instances[0]
    assert "on" not in [s for s, _ in src.hv_log] and src.closed


def test_supply_off_even_if_file_writing_fails(cal_path, tmp_path, monkeypatch):
    dev, ask, log = _hv_run(tmp_path, cal_path, monkeypatch, lambda p: "ENABLE" if "'ENABLE'" in p else "go")

    def disk_full(*a, **k):
        raise OSError("No space left on device")
    monkeypatch.setattr(runfile.RunWriter, "write_arm_log", disk_full)
    monkeypatch.setattr(runfile.RunWriter, "add_segment", disk_full)
    with pytest.raises(OSError):
        session.run("x", _phase(), dev, cal_path, out_path=str(tmp_path / "hv3.h5"), confirm=ask)
    src = _HVSource.instances[0]
    assert not src.hv_live and src.closed and [s for s, _ in src.hv_log][-1] == "off"


# ---- 6. stale measured pose -------------------------------------------------------------
def test_fence_stops_on_stale_pose(frames, envelope, monkeypatch):
    import threading
    with arm_io.open_arm(None) as arm:
        sp = arm_io.SetpointBox()
        plog = arm_io.PoseLogger(arm, sp).start()
        tr = G.excursion((0, 0, 1), dist_m=0.003, speed_m_s=0.01, repeats=1, hold_s=0.3)
        row = plog.latest()
        frozen = (row[0] - 1.0,) + tuple(row[1:])                     # logger "froze" one second ago
        monkeypatch.setattr(plog, "latest", lambda: frozen)
        with pytest.raises(G.FenceViolation, match="stale"):
            arm_io.stream_trajectory(arm, frames.tcp_from_array(tr.p, tr.R), fence=G.RuntimeFence(frames, envelope),
                                     plog=plog, setpoints=sp, stop_event=threading.Event())
        plog.stop()


# ---- 8. charge time -----------------------------------------------------------------------
def test_charge_time_gate():
    ev = lambda ct: A.EventSpec("x", (A.TxGroup((0, 1), 0.0, ct),))
    ev(1.9e-6).validate()
    with pytest.raises(ValueError, match="override"):
        ev(2.0e-6).validate()
    A.allow_high_ct(True)
    try:
        ev(2.5e-6).validate()
        with pytest.raises(ValueError, match="always refused"):
            ev(3.0e-6).validate()
    finally:
        A.allow_high_ct(False)


# ---- 10.-13. files and scores ----------------------------------------------------------------
def test_partial_streamed_segment_is_consistent(tmp_path, fake_cal, channels_small):
    ev = [A.interrogation_event(), A.EventSpec("b", (A.TxGroup((0, 1), 0.0, 0.3e-6),), rx_start_s=170e-6,
                                               rx_duration_s=40e-6)]
    w = runfile.RunWriter(str(tmp_path / "p.h5"), experiment="x", params={}, calibration=fake_cal,
                          channels=channels_small, devices={"array": "synthetic"})
    w.begin_phase("p", "test", ev, 10.0, "L", 3, 1)
    sink = w.pulse_sink("p", ev)
    n_ch = len(channels_small)
    sink(np.zeros((5, n_ch, 500), np.int16), 1000.0 + np.arange(5)[:, None] * 0.05 + np.zeros((1, n_ch)),
         {"reclen": np.full((5, n_ch), 500)})                         # 5 pulses = 2 iterations + 1 orphan
    seg = A.SegmentData("L", ["interrogation", "b"], 2, {}, np.zeros((0, n_ch)), 1.0, 1.001, 2.0, np.array([2.0]),
                        np.array([5]), extra={"streamed": True}, complete=False)
    w.add_segment("p", seg)
    w.close()
    with runfile.RunFile(str(tmp_path / "p.h5")) as rf:
        ph = rf.phase("p")
        assert len(ph.event_index) == ph.board_t.shape[0] == 4
        assert ph.wfs("interrogation").shape[0] == ph.wfs("b").shape[0] == 2
        assert not ph.table("segments")["complete"][0]
        al = sync.align_phase(rf, "p")
        assert len(al.for_event(0)[0]) == 2


def test_missing_board_fails_safe(channels_small):
    bv = np.ones((4, 34, 10), np.float32)
    bv[:, 33] = np.nan                                                # trigger board never answers
    bv[2, 5, 8] = np.nan                                              # board 5 silent on pulse 2
    expected = np.arange(33)                                          # receive boards
    s = A.live_score(bv, expected)
    assert np.isnan(s[2]) and np.isfinite(s[[0, 1, 3]]).all()
    truth = np.zeros(4, bool)
    sw = V.sweep_k_scores(s, np.array([1.0, 2.0, 30.0, 40.0]), np.array([0.0]), truth)
    assert sw["n_invalid"] == 1 and sw["specificity"][0] == 0.75     # the invalid pulse counts as "moved"
    m = V.metrics_at_specificity(s, truth, 0.5)
    assert m["n_invalid"] == 1 and m["fp"] >= 1


def test_runfile_round_trips_channel_map(tmp_path, fake_cal):
    ch = A.load_channel_map(max_channels=8, tx_dead=(17, 40))
    w = runfile.RunWriter(str(tmp_path / "c.h5"), experiment="x", params={}, calibration=fake_cal, channels=ch, devices={})
    w.close()
    with runfile.RunFile(str(tmp_path / "c.h5")) as rf:
        assert rf.channels.tx_dead == (17, 40) and np.array_equal(rf.channels.reg_idx, ch.reg_idx)


def test_pairing_strict_and_motion_id():
    a = G.excursion((0, 0, 1), repeats=1, hold_s=0.3)
    b = G.excursion((0, 0, 1), dist_m=0.02, repeats=1, hold_s=0.3)
    ida, idb = runfile.motion_id("axial", [a, a]), runfile.motion_id("axial", [b, b])
    assert ida != idb and ida.startswith("axial-") and runfile.motion_id("axial", [a, a]) == ida
    with pytest.raises(ValueError):
        runfile.motion_id("ax_ial", [a])


def test_check_pair_requires_identical_phase_sets(tmp_path, fake_cal, channels_small):
    tr = G.excursion((0, 0, 1), repeats=1, hold_s=0.3)
    paths = []
    for name, phases in (("a", ["reference", "test"]), ("b", ["reference"])):
        w = runfile.RunWriter(str(tmp_path / f"{name}.h5"), experiment="x", params={}, calibration=fake_cal,
                              channels=channels_small, devices={})
        for ph in phases:
            w.begin_phase(ph, ph, [A.interrogation_event()], 10.0, "L", 1, 1, tr)
        w.close()
        paths.append(str(tmp_path / f"{name}.h5"))
    r = runfile.check_pair(*paths)
    assert not r["same_paths"] and r["unmatched"] == ["test"]
    assert runfile.check_pair(paths[0], paths[0])["same_paths"]


# ---- fifth pass ---------------------------------------------------------------------------
def test_calibration_return_home_eof_exits_cleanly(tmp_path, monkeypatch, capsys):
    import session_calibration as SC
    orig = SC.scripted_ask

    def ask(prompt):
        if "[return]" in prompt:
            raise EOFError
        return orig(prompt)
    monkeypatch.setattr(SC, "scripted_ask", ask)
    out = tmp_path / "c.json"
    rc = SC.main(["--dry-run", "--yes", "--mount", "m", "--offset-mm", "0", "0", "200", "--out", str(out)])
    assert rc == 1 and not out.exists() and "NOT SAVED" in capsys.readouterr().out


def test_calibration_waits_until_back_home(tmp_path, monkeypatch, capsys):
    """The fake arm is NOT reset to home: the operator's return jog must bring it within tolerance."""
    import session_calibration as SC
    monkeypatch.setattr(SC, "DRY_RETURN_JOGS_M", (SC.DRY_LATERAL_BASE, np.array([0, 0, 0.009]), np.array([0, 0.003, 0])))
    out = tmp_path / "c.json"
    assert SC.main(["--dry-run", "--yes", "--mount", "m", "--offset-mm", "0", "0", "200", "--out", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "15.00 mm" in txt and "9.00 mm" in txt and "3.00 mm" in txt and out.exists()


def test_prompt_phantom_no_default():
    import session_calibration as SC
    ans = iter(["", "200 200 100", "0 0 0", "", "front face"])
    ph = SC.prompt_phantom(lambda s: next(ans))
    c = np.asarray(ph["phantom_corners_m"])
    assert c.shape == (8, 3) and c[:, 2].min() == pytest.approx(-0.05) and ph["phantom_face_toward_array"] == "front face"
    assert SC.prompt_phantom(lambda s: "unknown") == {}


def test_corner_clearance_under_rotation(frames, envelope, fake_cal):
    tr = G.pivot(axes=((1, 0, 0),), angle_rad=np.deg2rad(4.0), hold_s=0.2)
    env_pt = G.Envelope(**{**envelope.to_dict(), "clearance_m": 0.010})
    G.validate_trajectory(tr, frames, env_pt)                         # the point never moves: passes
    corners = tuple(map(tuple, calibration.corners_from_box(np.array([0.2, 0.2, 0.1]), np.zeros(3))))
    env_c = G.Envelope(**{**envelope.to_dict(), "clearance_m": 0.010, "phantom_corners_m": corners})
    with pytest.raises(G.EnvelopeError, match="corner"):              # a corner 0.1 m off axis dips 7 mm at 4 deg
        G.validate_trajectory(tr, frames, env_c)
    fence = G.RuntimeFence(frames, env_c)
    with pytest.raises(G.FenceViolation, match="corner"):
        fence.check_target(frames.tcp_from_array(np.zeros(3), G.axis_angle_R([1, 0, 0], np.deg2rad(4.0))))
    c = dict(fake_cal, phantom_corners_m=[list(x) for x in corners], phantom_face_toward_array="f")
    calibration.validate(c)
    assert calibration.envelope(c).phantom_corners_m is not None
    assert "NOT known" in calibration.summary(fake_cal) and "nearest corner" in calibration.summary(c)


def test_future_calibration_refused(fake_cal):
    fut = dict(fake_cal, created_utc=(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=2)).isoformat())
    with pytest.raises(calibration.CalibrationError, match="future"):
        calibration.check_fresh(fut, allow_old=True)


def test_hw_checkout_moving_steps_need_confirmed_axes(fake_cal, tmp_path):
    import hw_checkout
    p = tmp_path / "c.json"
    p.write_text(json.dumps(dict(fake_cal, axes_confirmed=False)))
    for step in ("arm_rotation", "arm_speed", "arm_long"):
        with pytest.raises(SystemExit, match="axes are not confirmed"):
            hw_checkout.main(["--steps", step, "--calibration", str(p), "--dry-run", "--yes", "--out-dir", str(tmp_path)])


def test_supply_output_forced_off_at_connect(monkeypatch, channels_small):
    import histotripsy
    calls = []

    class FakeT:
        nEls = 260

        def __init__(self, rec):
            self.arrayCoords = np.zeros((262, 3))
            self.arrayCoords[channels_small.element] = channels_small.xyz_m
            self.deleted = False

        def __getattr__(self, name):
            return lambda *a, **k: calls.append(name)
    monkeypatch.setattr(histotripsy, "Transducer", FakeT)
    src = A.TransducerSource(channels_small, use_power_supply=True, ps_voltage=40, ps_current=5)
    src.connect()
    i = calls.index("connectToPowerSupply")
    assert "disablePowerSupplyOutput" in calls[i:] and "enablePowerSupplyOutput" not in calls
    assert calls.index("disablePowerSupplyOutput") < calls.index("setActiveTransducers")
