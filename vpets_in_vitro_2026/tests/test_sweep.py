"""exp1 continuous sweep through home (STAIR_MODE "sweep") and the still settle wait before the
still reference / drift phases. Fake arm and synthetic array only; dry runs are real time, so
every motion here is short."""

import json

import numpy as np
import pytest

import exp1_motion_regimes as M
from common import arm_io, config as C, events, geometry as G, runfile, session, settings as S

SWEEP_REGIMES = ("stair_axial", "stair_lateral_x", "stair_lateral_y")


@pytest.fixture
def sweep_mode(monkeypatch):
    monkeypatch.setattr(M, "STAIR_MODE", "sweep")
    monkeypatch.setattr(M, "STAIR_MOVE_MODE", "servo")
    monkeypatch.setattr(M, "STAIR_REF_MOTION", "still")


@pytest.fixture
def fake_arms(monkeypatch):
    made = []

    class Recording(arm_io.FakeURArm):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    monkeypatch.setattr(arm_io, "FakeURArm", Recording)
    return made


def _cal_with(tmp_path, fake_cal, **env) -> str:
    cal = json.loads(json.dumps(fake_cal, default=float))
    cal["envelope"].update(env)
    p = tmp_path / "cal_env.json"
    p.write_text(json.dumps(cal))
    return str(p)


# ---- trajectory ------------------------------------------------------------------------------
@pytest.mark.parametrize("regime", SWEEP_REGIMES)
def test_sweep_trajectory(regime, frames, envelope):
    """Both extents reached, 2 x cycles home crossings at cruise speed, labelled contiguous segments,
    total duration = lead-in + passes + return, no holds, valid in the dry-run envelope."""
    E, v, n, a = M.SWEEP_EXTENT_M, M.SWEEP_SPEED_M_S, M.SWEEP_CYCLES, M.EXCURSION_ACCEL_M_S2
    tr = M.sweep_trajectory(regime)
    u = np.asarray(M.regime_info(regime)["axis"], float)
    s = tr.p @ u                                                         # (n,) m along the axis
    assert np.allclose(tr.p - np.outer(s, u), 0) and np.all(tr.R == np.eye(3))
    assert np.all(tr.p[[0, 1, -2, -1]] == 0) and np.all(tr.mark[2:-1] == G.MARK_MOVE)
    assert s.max() == pytest.approx(E) and s.min() == pytest.approx(-E)
    nz = s[s != 0]
    assert np.sum(np.diff(np.sign(nz)) != 0) == 2 * n                    # crossings of home
    cross = np.asarray(tr.meta["home_crossings_s"])
    assert len(cross) == 2 * n and np.all(np.diff(cross) > 0)
    speed = np.abs(np.gradient(s, 1.0 / tr.rate_hz))
    assert np.allclose(np.interp(cross, tr.t, speed), v, rtol=0.01)      # cruise speed at home
    assert np.allclose(np.interp(cross, tr.t, s), 0, atol=v / tr.rate_hz)
    Ta = np.pi * v / (2 * a)                                             # raised-cosine ramp (geometry.smooth_ramp)
    nominal = 2 * (Ta + E / v) + 2 * n * (Ta + 2 * E / v) + 2 / tr.rate_hz   # + the two rest samples
    assert tr.duration_s == pytest.approx(nominal, abs=(2 * n + 2) / tr.rate_hz)
    run0 = np.flatnonzero(np.diff(s) == 0)                               # zero-velocity steps: ends + <= 1 per turnaround
    assert len(run0) <= 2 * n + 4
    segs = tr.meta["segments"]
    assert [g["label"] for g in segs] == (["lead_in"] + [f"c{c:02d}_{d}" for c in range(1, n + 1)
                                                         for d in ("plus", "minus")] + ["return_home"])
    assert [g["direction"] for g in segs] == [-1] + [1, -1] * n + [1]
    assert segs[0]["i0"] == 1 and segs[-1]["i1"] == len(tr) - 2
    assert all(g1["i0"] == g0["i1"] for g0, g1 in zip(segs, segs[1:]))
    for g in segs:
        assert s[g["i0"]] == pytest.approx(g["from_m"]) and s[g["i1"]] == pytest.approx(g["to_m"])
        assert g["t1_s"] == pytest.approx(g["i1"] / tr.rate_hz)
    for k, g in enumerate(segs[1:-1]):
        assert g["t0_s"] < cross[k] < g["t1_s"]                           # one crossing per pass
    m = tr.meta
    assert (m["kind"], m["extent_m"], m["speed_m_s"], m["cycles"], m["axis"]) == ("sweep", E, v, n, list(u))
    G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())


def test_sweep_trajectory_rotation(frames, envelope):
    """stair_rotation: a pivot about ROT_AXIS_A through the phantom point. Both extents reached, 2 x
    cycles crossings of angle 0 at cruise angular speed, p at home throughout, the same segment layout
    and duration formula as the translation sweep, angles in rad keys only, valid in the envelope."""
    E, w, n, a = M.SWEEP_EXTENT_RAD, M.SWEEP_ROT_SPEED_RAD_S, M.SWEEP_CYCLES, M.ROT_ACCEL_RAD_S2
    tr = M.sweep_trajectory("stair_rotation")
    u = np.asarray(M.ROT_AXIS_A, float)
    th = tr.rotvec @ u                                                   # (n,) rad about the axis
    assert np.abs(tr.p).max() < 1e-12                                    # pivot: the phantom point stays home
    assert np.allclose(tr.rotvec - np.outer(th, u), 0, atol=1e-12)
    assert np.allclose(tr.R[[0, 1, -2, -1]], np.eye(3), atol=0) and np.all(tr.mark[2:-1] == G.MARK_MOVE)
    assert th.max() == pytest.approx(E) and th.min() == pytest.approx(-E)
    nz = th[np.abs(th) > 1e-12]
    assert np.sum(np.diff(np.sign(nz)) != 0) == 2 * n
    cross = np.asarray(tr.meta["home_crossings_s"])
    assert len(cross) == 2 * n and np.all(np.diff(cross) > 0)
    wv = np.abs(np.gradient(th, 1.0 / tr.rate_hz))
    assert np.allclose(np.interp(cross, tr.t, wv), w, rtol=0.01)         # cruise angular speed at home
    assert np.allclose(np.interp(cross, tr.t, th), 0, atol=w / tr.rate_hz)
    Ta = np.pi * w / (2 * a)
    nominal = 2 * (Ta + E / w) + 2 * n * (Ta + 2 * E / w) + 2 / tr.rate_hz
    assert tr.duration_s == pytest.approx(nominal, abs=(2 * n + 2) / tr.rate_hz)
    segs = tr.meta["segments"]
    assert [g["label"] for g in segs] == (["lead_in"] + [f"c{c:02d}_{d}" for c in range(1, n + 1)
                                                         for d in ("plus", "minus")] + ["return_home"])
    assert [g["direction"] for g in segs] == [-1] + [1, -1] * n + [1]
    assert segs[0]["i0"] == 1 and segs[-1]["i1"] == len(tr) - 2
    assert all(g1["i0"] == g0["i1"] for g0, g1 in zip(segs, segs[1:]))
    for g in segs:
        assert "from_m" not in g and "to_m" not in g
        assert th[g["i0"]] == pytest.approx(g["from_rad"], abs=1e-12) and th[g["i1"]] == pytest.approx(g["to_rad"], abs=1e-12)
    for k, g in enumerate(segs[1:-1]):
        assert g["t0_s"] < cross[k] < g["t1_s"]
    m = tr.meta
    assert (m["kind"], m["dof"], m["extent_rad"], m["speed_rad_s"], m["accel_rad_s2"], m["cycles"], m["axis"]) == (
        "sweep", "rotation", E, w, a, n, list(u))
    assert not {"extent_m", "speed_m_s", "accel_m_s2"} & set(m) and m["center_m"] == [0.0, 0.0, 0.0]
    rep = G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())
    assert rep["rotation (rad)"] == pytest.approx(E) and rep["|p| (m)"] < 1e-12
    # the fake calibration's phantom point is 200 mm from the TCP, normal to A z: TCP chord 2 x 0.2 x sin(E / 2)
    assert rep["tcp_excursion_m"] == pytest.approx(2 * 0.2 * np.sin(E / 2), rel=1e-6)


def test_sweep_overrides_and_bad_values():
    tr = M.sweep_trajectory("stair_lateral_x", extent_m=1e-3, speed_m_s=0.002, cycles=2)
    assert tr.meta["cycles"] == 2 and len(tr.meta["segments"]) == 6 and np.abs(tr.p[:, 0]).max() == pytest.approx(1e-3)
    for kw in ({"extent_m": 0.0}, {"speed_m_s": -1.0}, {"cycles": 0}):
        with pytest.raises(ValueError):
            M.sweep_trajectory("stair_axial", **kw)
    with pytest.raises(ValueError, match="sweep_trajectory"):
        M.staircase_trajectory("stair_axial", mode="sweep")
    tr = M.sweep_trajectory("stair_rotation", extent_rad=np.deg2rad(1.0), speed_rad_s=np.deg2rad(4.0), cycles=2)
    assert tr.meta["cycles"] == 2 and len(tr.meta["segments"]) == 6
    assert np.abs(tr.rotvec[:, 2]).max() == pytest.approx(np.deg2rad(1.0))
    for regime, kw in (("stair_rotation", {"extent_m": 1e-3}), ("stair_rotation", {"speed_m_s": 0.002}),
                       ("stair_axial", {"extent_rad": 0.01}), ("stair_rotation", {"extent_rad": 0.0}),
                       ("rotation", {}), ("axial", {})):
        with pytest.raises(ValueError):
            M.sweep_trajectory(regime, **kw)


# ---- phases, refusals, labels ------------------------------------------------------------------
def test_sweep_phases_params_and_label(sweep_mode, monkeypatch):
    ev = events.event_list(100.0, C.MODE_LIVE)
    phases, params = M.build_phases("stair_lateral_y", 100.0, ev, C.MODE_LIVE)
    ref, test, drift = phases
    assert test.trajectory.meta["kind"] == "sweep" and test.move_plan is None
    assert (ref.trajectory.meta["kind"], drift.trajectory.meta["kind"]) == ("reference_still", "drift_still")
    assert params["sweep"] and params["stair_mode"] == "sweep" and params["stair_move_mode"] == "servo"
    assert (params["sweep_extent_m"], params["sweep_speed_m_s"], params["sweep_cycles"], params["sweep_axis"],
            params["sweep_accel_m_s2"]) == (M.SWEEP_EXTENT_M, M.SWEEP_SPEED_M_S, M.SWEEP_CYCLES, [0.0, 1.0, 0.0],
                                            M.EXCURSION_ACCEL_M_S2)
    mid = M.motion_id("stair_lateral_y", 1, phases)
    assert mid.startswith("stair-lateral-y-sweep-r1-")
    tag = runfile.paired_tag(mid, C.MODE_LIVE, 100.0)
    assert runfile.parse_paired_name(f"/x/exp1_{tag}_101502.h5", "exp1")["motion_id"] == mid
    # a stepped run of the same regime is named without "-sweep" and never pairs with it
    with monkeypatch.context() as mp:
        mp.setattr(M, "STAIR_MODE", "from_home")
        stepped = M.build_phases("stair_lateral_y", 100.0, ev, C.MODE_LIVE)[0]
        assert "-sweep-" not in M.motion_id("stair_lateral_y", 1, stepped)
    assert params["sweep_dof"] == "translation" and "sweep_extent_rad" not in params
    # stair_rotation: the same structure with the angle in rad keys only
    rphases, rp = M.build_phases("stair_rotation", 100.0, ev, C.MODE_LIVE)
    assert [p.name for p in rphases] == ["reference", "test", "drift"] and rphases[1].move_plan is None
    assert rphases[1].trajectory.meta["kind"] == "sweep" and rphases[1].trajectory.meta["dof"] == "rotation"
    assert (rp["sweep_dof"], rp["sweep_extent_rad"], rp["sweep_speed_rad_s"], rp["sweep_cycles"], rp["sweep_axis"],
            rp["sweep_accel_rad_s2"]) == ("rotation", M.SWEEP_EXTENT_RAD, M.SWEEP_ROT_SPEED_RAD_S, M.SWEEP_CYCLES,
                                          list(M.ROT_AXIS_A), M.ROT_ACCEL_RAD_S2)
    assert not {"sweep_extent_m", "sweep_speed_m_s", "sweep_accel_m_s2"} & set(rp)
    assert M.motion_id("stair_rotation", 1, rphases).startswith("stair-rotation-sweep-r1-")
    # excursion regimes ignore STAIR_MODE
    exc, ep = M.build_phases("axial", 100.0, ev, C.MODE_LIVE)
    assert exc[1].trajectory.meta["kind"] == "excursion" and not ep["sweep"]


def test_sweep_refusals(sweep_mode, cal_path, monkeypatch, capsys):
    ev = events.event_list(100.0, C.MODE_LIVE)
    M.main(["--calibration", cal_path, "--regime", "stair_rotation", "--mode", "live", "--rate", "100", "--plan"])
    assert "PROBLEM" not in capsys.readouterr().out                      # the rotation sweep is built
    monkeypatch.setattr(M, "STAIR_MOVE_MODE", "move_pose")
    for regime in ("stair_axial", "stair_rotation"):
        with pytest.raises(ValueError, match="needs STAIR_MOVE_MODE 'servo'"):
            M.build_phases(regime, 100.0, ev, C.MODE_LIVE)
    with monkeypatch.context() as mp:                                    # move_pose + rotation stays refused
        mp.setattr(M, "STAIR_MODE", "from_home")
        with pytest.raises(ValueError, match="stair_rotation with STAIR_MOVE_MODE 'move_pose' is not built"):
            M.build_phases("stair_rotation", 100.0, ev, C.MODE_LIVE)
    with pytest.raises(SystemExit):
        M.main(["--calibration", cal_path, "--regime", "stair_axial", "--mode", "live", "--rate", "100"])
    monkeypatch.setattr(M, "STAIR_MOVE_MODE", "servo")
    monkeypatch.setattr(M, "STAIR_REF_MOTION", "staircase")
    with pytest.raises(ValueError, match="STAIR_REF_MOTION 'staircase'"):
        M.build_phases("stair_axial", 100.0, ev, C.MODE_LIVE)
    # the settings file accepts the new mode and the sweep values, and range-checks them
    assert S.convert("EXP1_STAIR_MODE", "sweep") == "sweep"
    with pytest.raises(S.SettingsError):
        S.convert("EXP1_STAIR_MODE", "sweeping")
    assert S.convert("EXP1_SWEEP_EXTENT_RAD", float(np.deg2rad(2.0))) == pytest.approx(np.deg2rad(2.0))
    for name, bad in (("EXP1_SWEEP_EXTENT_M", 0.0), ("EXP1_SWEEP_SPEED_M_S", 1.0), ("EXP1_SWEEP_CYCLES", 0),
                      ("EXP1_SWEEP_CYCLES", 2.5), ("EXP1_STILL_SETTLE_S", -1.0), ("EXP1_SWEEP_EXTENT_RAD", 0.0),
                      ("EXP1_SWEEP_EXTENT_RAD", float(C.HARD_MAX_ROT_RAD) * 1.01), ("EXP1_SWEEP_ROT_SPEED_RAD_S", -0.01),
                      ("EXP1_SWEEP_ROT_SPEED_RAD_S", float(C.HARD_MAX_ANG_RAD_S) * 1.01)):
        with pytest.raises(S.SettingsError):
            S.convert(name, bad)


def test_sweep_raw_follows_staircase_rule(sweep_mode, monkeypatch):
    """Raw sweep phases are checked against one board segment exactly as a raw staircase is."""
    for prf in events.rates(C.MODE_RAW):
        phases, params = M.build_phases("stair_axial", prf, events.event_list(prf, C.MODE_RAW), C.MODE_RAW)
        assert [p.name for p in phases] == ["reference", "test"] and not params["drift_phase"]
        assert not M.check_plan(phases)[1]                                # 27 s fits one segment
    monkeypatch.setattr(M, "SWEEP_CYCLES", 100)
    monkeypatch.setattr(M, "SWEEP_SPEED_M_S", 0.001)
    phases, _ = M.build_phases("stair_axial", C.RAW_FAST_HZ, events.event_list(C.RAW_FAST_HZ, C.MODE_RAW), C.MODE_RAW)
    (problem,) = M.check_plan(phases)[1]
    assert "raw phase test" in problem


# ---- safety: the validation sees the full -extent .. +extent -----------------------------------
def test_sweep_envelope_refusals(sweep_mode, tmp_path, fake_cal, frames, envelope, fake_arms, monkeypatch):
    """Axial: the sweep goes SWEEP_EXTENT_M toward the array, which a from_home staircase (all +z) never
    does; with a clearance leaving 2 mm the sweep is refused before any device, the staircase is not."""
    tight = G.Envelope(**{**envelope.to_dict(), "clearance_m": C.CLEARANCE_MARGIN_M + 2e-3})
    with pytest.raises(G.EnvelopeError, match="toward the array"):
        G.validate_trajectory(M.sweep_trajectory("stair_axial"), frames, tight, arm_io.default_limits())
    G.validate_trajectory(M.staircase_trajectory("stair_axial", mode="from_home", repeats=1), frames, tight,
                          arm_io.default_limits())
    cal = _cal_with(tmp_path, fake_cal, clearance_m=C.CLEARANCE_MARGIN_M + 2e-3)
    ev = events.event_list(10.0, C.MODE_LIVE)
    phases, params = M.build_phases("stair_axial", 10.0, ev, C.MODE_LIVE)
    out = tmp_path / "refused.h5"
    with pytest.raises(G.EnvelopeError, match="toward the array"):
        session.run("exp1", phases, session.Devices(n_channels=8), cal, out_path=str(out), params={"exp1": params})
    assert fake_arms == [] and not out.exists()
    # a lateral sweep wider than the per-axis excursion limit is refused on |p.x|
    monkeypatch.setattr(M, "SWEEP_EXTENT_M", envelope.max_excursion_m[0] + 1e-3)
    with pytest.raises(G.EnvelopeError, match=r"\|p\.x\|"):
        G.validate_trajectory(M.sweep_trajectory("stair_lateral_x"), frames, envelope, arm_io.default_limits())


def test_rotation_sweep_envelope_refusals(sweep_mode, tmp_path, fake_cal, frames, envelope, fake_arms):
    """stair_rotation: a rotation bound below the half-angle refuses the sweep, in validate_trajectory
    and in session.run before any device; so do angular speed and TCP excursion limits it exceeds.
    A pivot about A z leaves every corner's z unchanged, so a tight corner clearance does not refuse it."""
    E = M.SWEEP_EXTENT_RAD
    tr = M.sweep_trajectory("stair_rotation")
    lim = arm_io.default_limits()
    for field, val, what in (("max_rotation_rad", 0.9 * E, "rotation"),
                             ("max_ang_speed_rad_s", 0.9 * M.SWEEP_ROT_SPEED_RAD_S, "angular speed"),
                             ("max_tcp_excursion_m", 0.9 * 2 * 0.2 * np.sin(E / 2), "TCP distance from home")):
        with pytest.raises(G.EnvelopeError, match=what):
            G.validate_trajectory(tr, frames, G.Envelope(**{**envelope.to_dict(), field: val}), lim)
    corners = [(sx * 0.02, sy * 0.02, sz * 0.02) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    tight = G.Envelope(**{**envelope.to_dict(), "clearance_m": C.CLEARANCE_MARGIN_M + 1e-4, "phantom_corners_m": corners})
    assert np.abs(tight.corner_approach_m(tr.p, tr.R)).max() < 1e-12
    G.validate_trajectory(tr, frames, tight, lim)
    cal = _cal_with(tmp_path, fake_cal, max_rotation_rad=0.9 * E)
    phases, params = M.build_phases("stair_rotation", 10.0, events.event_list(10.0, C.MODE_LIVE), C.MODE_LIVE)
    out = tmp_path / "refused_rot.h5"
    with pytest.raises(G.EnvelopeError, match="rotation"):
        session.run("exp1", phases, session.Devices(n_channels=8), cal, out_path=str(out), params={"exp1": params})
    assert fake_arms == [] and not out.exists()


# ---- settle wait --------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["from_home", "cumulative", "sweep"])
def test_settle_on_still_phases_only(mode, monkeypatch):
    monkeypatch.setattr(M, "STAIR_MODE", mode)
    monkeypatch.setattr(M, "STAIR_MOVE_MODE", "servo")
    ev = events.event_list(100.0, C.MODE_LIVE)
    phases, params = M.build_phases("stair_axial", 100.0, ev, C.MODE_LIVE)
    assert [p.settle_s for p in phases] == [M.STILL_SETTLE_S, 0.0, M.STILL_SETTLE_S] and M.STILL_SETTLE_S == 5.0
    assert params["still_settle_s"] == 5.0 and params["settle_s"] == {"reference": 5.0, "test": 0.0, "drift": 5.0}
    raw, _ = M.build_phases("stair_axial", 10.0, events.event_list(10.0, C.MODE_RAW), C.MODE_RAW)
    assert [p.settle_s for p in raw] == [M.STILL_SETTLE_S, 0.0]
    monkeypatch.setattr(M, "STAIR_REF_MOTION", "excursion")                 # a moving reference gets none
    assert [p.settle_s for p in M.build_phases("stair_axial", 100.0, ev, C.MODE_LIVE)[0]] == [0.0, 0.0, M.STILL_SETTLE_S]
    assert all(p.settle_s == 0.0 for p in M.build_phases("axial", 100.0, ev, C.MODE_LIVE)[0])
    if mode != "sweep":                                                      # blocking-move staircases too
        monkeypatch.setattr(M, "STAIR_REF_MOTION", "still")
        monkeypatch.setattr(M, "STAIR_MOVE_MODE", "move_pose")
        mp = M.build_phases("stair_axial", 100.0, ev, C.MODE_LIVE)[0]
        assert [p.settle_s for p in mp] == [M.STILL_SETTLE_S, 0.0, M.STILL_SETTLE_S]


# ---- end to end -----------------------------------------------------------------------------
@pytest.fixture
def short_sweep(monkeypatch, sweep_mode):
    for k, v in {"SWEEP_EXTENT_M": 1.0e-3, "SWEEP_SPEED_M_S": 0.004, "SWEEP_CYCLES": 2, "REF_STILL_S": 1.0,
                 "DRIFT_STILL_S": 1.0, "STILL_SETTLE_S": 0.8}.items():
        monkeypatch.setattr(M, k, v)


def test_sweep_live_end_to_end(tmp_path, cal_path, short_sweep, fake_arms):
    """A full fake-device live sweep: name, stored parameters and segment labels, the arm log follows
    the sweep, and each still phase starts recording only after its settle with no setpoint sent."""
    (path,) = M.main(["--calibration", cal_path, "--regime", "stair_axial", "--mode", "live", "--rate", "10",
                      "--channels", "16", "--out-dir", str(tmp_path)])
    assert "-sweep-r1-" in runfile.parse_paired_name(path, "exp1")["motion_id"]
    (arm,) = fake_arms
    assert arm.moves == [] and len(arm.commands) > 100
    with runfile.RunFile(path) as rf:
        assert not rf.attrs["aborted"] and rf.phase_names == ["reference", "test", "drift"]
        p = rf.params["exp1"]
        assert p["sweep"] and p["stair_mode"] == "sweep" and "-sweep-" in p["motion_id"]
        assert (p["sweep_extent_m"], p["sweep_speed_m_s"], p["sweep_cycles"], p["sweep_axis"]) == (1e-3, 0.004, 2,
                                                                                                   [0.0, 0.0, 1.0])
        assert p["still_settle_s"] == 0.8 and p["settle_s"] == {"reference": 0.8, "test": 0.0, "drift": 0.8}
        test = rf.phase("test")
        tm = test.trajectory_meta
        assert tm["kind"] == "sweep" and tm["extent_m"] == 1e-3 and tm["cycles"] == 2 and len(tm["home_crossings_s"]) == 4
        assert [g["label"] for g in tm["segments"]] == ["lead_in", "c01_plus", "c01_minus", "c02_plus", "c02_minus",
                                                        "return_home"]
        z = test.g["trajectory/p_m"][:, 2]
        assert z.min() == pytest.approx(-1e-3) and z.max() == pytest.approx(1e-3)
        live = test.live
        assert len(live["score"]) == int(test.g.attrs["n_iter_per_segment"]) and test.g["live"].attrs["complete"]
        sr = test.stream_result
        assert sr["reason"] == "done" and sr["n_sent"] == len(z)
        log = rf.arm_log()
        t = log["host_t"]
        during = (t >= sr["t_first"]) & (t <= sr["t_last"])
        assert log["p_m"][during, 2].min() < -0.8e-3 and log["p_m"][during, 2].max() > 0.8e-3   # logged sweep
        assert np.all(live["host_t"] > sr["t_first"])
        # settle: no setpoint in effect, arm at home, and the recording starts after it
        assert test.settle == {}
        for name in ("reference", "drift"):
            ph = rf.phase(name)
            st = ph.settle
            assert st["settle_s"] == 0.8 and st["t1"] - st["t0"] >= 0.8
            w = (t >= st["t0"]) & (t <= st["t1"])
            assert w.sum() > 50 and np.isnan(log["commanded_tcp"][w]).all()
            assert np.abs(log["p_m"][w]).max() < 0.1e-3
            assert ph.table("segments")["host_t_before"][0] >= st["t1"]
        assert rf.phase("drift").settle["t0"] >= sr["t_last"]               # drift settle follows the return home


def test_rotation_sweep_live_end_to_end(tmp_path, cal_path, short_sweep, fake_arms, monkeypatch):
    """A short fake-device live rotation sweep: name, rad-keyed parameters and segments, the streamed
    path pivots about A z with the phantom point at home, and the arm log follows the commanded TCP."""
    for k, v in {"SWEEP_EXTENT_RAD": np.deg2rad(0.5), "SWEEP_ROT_SPEED_RAD_S": np.deg2rad(4.0)}.items():
        monkeypatch.setattr(M, k, v)
    (path,) = M.main(["--calibration", cal_path, "--regime", "stair_rotation", "--mode", "live", "--rate", "10",
                      "--channels", "16", "--out-dir", str(tmp_path)])
    assert "stair-rotation-sweep-r1-" in runfile.parse_paired_name(path, "exp1")["motion_id"]
    (arm,) = fake_arms
    assert arm.moves == [] and len(arm.commands) > 100
    with runfile.RunFile(path) as rf:
        assert not rf.attrs["aborted"] and rf.phase_names == ["reference", "test", "drift"]
        p = rf.params["exp1"]
        assert p["sweep"] and p["sweep_dof"] == "rotation" and "sweep_extent_m" not in p
        assert p["sweep_extent_rad"] == pytest.approx(np.deg2rad(0.5)) and p["sweep_cycles"] == 2
        assert p["sweep_speed_rad_s"] == pytest.approx(np.deg2rad(4.0)) and p["sweep_axis"] == [0.0, 0.0, 1.0]
        test = rf.phase("test")
        tm = test.trajectory_meta
        assert tm["dof"] == "rotation" and tm["extent_rad"] == pytest.approx(np.deg2rad(0.5))
        assert len(tm["home_crossings_s"]) == 4 and "from_rad" in tm["segments"][1]
        assert [g["label"] for g in tm["segments"]] == ["lead_in", "c01_plus", "c01_minus", "c02_plus", "c02_minus",
                                                        "return_home"]
        assert np.abs(test.g["trajectory/p_m"][:]).max() < 1e-12
        sr = test.stream_result
        assert sr["reason"] == "done" and sr["n_sent"] == len(test.g["trajectory/p_m"])
        log = rf.arm_log()
        t = log["host_t"]
        during = (t >= sr["t_first"]) & (t <= sr["t_last"])
        cmd = log["commanded_tcp"][during]
        cmd = cmd[~np.isnan(cmd).any(axis=1)]
        Rc = G.rotvec_to_R(cmd[:, 3:])
        ang = G.rot_angle(np.swapaxes(Rc[:1], -1, -2) @ Rc)                 # TCP rotation re the first setpoint
        assert ang.max() == pytest.approx(np.deg2rad(0.5), rel=0.05)        # first setpoint is home: reaches +-0.5 deg
        assert np.linalg.norm(log["p_m"][during], axis=1).max() < 0.1e-3    # logged phantom point stays home
