"""Experiment 3 (cone pivot about the fiducial, exp3_cone_pivot.py): the trajectory, settings,
envelope refusals, run-file metadata, fake-device live / raw-100-no-speckle / arm-only runs, and
the master's command lines. Fake arm and synthetic array only; nothing on the external drive."""

import datetime
import json
import os

import numpy as np
import pytest

import exp3_cone_pivot as M
import run_vpets as RV
from common import array_io, arm_io, config as C, events, geometry as G, runfile, session, settings as S


class Stop(Exception):
    pass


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


# ---- trajectory ---------------------------------------------------------------------------------
def test_cone_defaults_path(frames, envelope):
    """Defaults: phantom point fixed, tilt reaches 1 deg, the azimuth advances CONE_REVS revolutions at the
    half-angle (plus the ramps), rest at home at both ends, no twist about the cone axis, continuous angular
    velocity, valid in the dry-run envelope."""
    assert M.CONE_HALF_ANGLE_RAD == pytest.approx(np.deg2rad(1.0)) and M.CONE_AXIS_A == (0.0, 1.0, 0.0)
    assert (M.CONE_PERIOD_S, M.CONE_REVS, M.CONE_RAMP_S, M.CONE_DIRECTION) == (20.0, 3, 5.0, 1)
    tr = M.cone_trajectory()
    m, rate = tr.meta, tr.rate_hz
    a = np.array(m["axis"])
    assert np.abs(tr.p).max() < 1e-15                                          # pivot about the phantom point
    assert np.allclose(tr.R[[0, 1, -2, -1]], np.eye(3), atol=0)                # rest at home at both ends
    tilt = G.rot_angle(tr.R)
    assert tilt.max() == pytest.approx(M.CONE_HALF_ANGLE_RAD, rel=1e-9)
    lean_tilt = np.arccos(np.clip(tr.R @ a @ a, -1, 1))                        # angle of R a from a
    assert np.allclose(lean_tilt, tilt, atol=1e-7)                             # the whole rotation is lean
    assert np.abs(tr.rotvec @ a).max() < 1e-15                                 # no twist about the cone axis
    th, ph = G.cone_angles(m, len(tr))
    assert np.allclose(th, tilt, atol=1e-12)
    lean = np.cross(tr.rotvec, a)                                              # theta * lean direction
    ok = th > 1e-6
    az = np.arctan2(lean[ok] @ m["e2"], lean[ok] @ m["e1"])
    assert np.abs(np.angle(np.exp(1j * (az - ph[ok])))).max() < 1e-9         # azimuth reconstructs exactly
    seg = {g["label"]: g for g in m["segments"]}
    assert [g["label"] for g in m["segments"]] == ["ramp_out", "rev_01", "rev_02", "rev_03", "ramp_in"]
    for k in range(1, 4):
        g = seg[f"rev_{k:02d}"]
        assert ph[g["i1"]] - ph[g["i0"]] == pytest.approx(2 * np.pi) and np.allclose(th[g["i0"]:g["i1"] + 1],
                                                                                        M.CONE_HALF_ANGLE_RAD)
        assert g["t1_s"] - g["t0_s"] == pytest.approx(M.CONE_PERIOD_S)
    assert seg["ramp_out"]["i0"] == 1 and seg["ramp_in"]["i1"] == len(tr) - 2
    assert all(g1["i0"] == g0["i1"] for g0, g1 in zip(m["segments"], m["segments"][1:]))
    assert tr.duration_s == pytest.approx(2 * M.CONE_RAMP_S + M.CONE_REVS * M.CONE_PERIOD_S + 2 / rate)
    w = G.R_to_rotvec(np.swapaxes(tr.R[:-1], -1, -2) @ tr.R[1:]) * rate       # (n - 1, 3) body angular velocity
    assert np.linalg.norm(np.diff(w, axis=0), axis=1).max() < 1e-4            # continuous: no step in velocity
    rep = G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())
    assert rep["angular speed (rad/s)"] == pytest.approx(m["peak_ang_speed_rad_s"])
    assert rep["angular acceleration (rad/s^2)"] == pytest.approx(m["peak_ang_accel_rad_s2"])
    assert rep["|p| (m)"] < 1e-12 and rep["tcp_excursion_m"] > 0               # the tool point moves; the fiducial does not
    rev = M.cone_trajectory(direction=-1, revs=1, axis=(0.0, 0.0, 1.0))
    th2, ph2 = G.cone_angles(rev.meta, len(rev))
    assert ph2[-1] < 0 and rev.meta["e1"] == [1.0, 0.0, 0.0]                    # axis along A z: azimuth from A x


def test_cone_bad_values_and_settings():
    for kw in ({"half_angle_rad": 0.0}, {"revs": 0}, {"direction": 2}, {"ramp_s": 0.0}, {"period_s": 0.0},
               {"axis": (0.0, 0.0, 0.0)}):
        with pytest.raises(ValueError):
            M.cone_trajectory(**kw)
    assert S.convert("EXP3_CONE_AXIS_A", [0.0, 0.6, 0.8]) == (0.0, 0.6, 0.8)
    assert S.convert("EXP3_CONE_DIRECTION", -1) == -1 and S.convert("EXP3_RAW_NO_SPECKLE", True) is True
    cap = float(C.HARD_MAX_ROT_RAD)
    for name, bad in (("EXP3_CONE_HALF_ANGLE_RAD", 0.0), ("EXP3_CONE_HALF_ANGLE_RAD", cap * 1.01),
                      ("EXP3_CONE_AXIS_A", [0.0, 2.0, 0.0]), ("EXP3_CONE_AXIS_A", [0.0, 1.0]),
                      ("EXP3_CONE_PERIOD_S", 0.0), ("EXP3_CONE_REVS", 0), ("EXP3_CONE_REVS", 1.5),
                      ("EXP3_CONE_RAMP_S", 0.0), ("EXP3_CONE_DIRECTION", 0), ("EXP3_CONE_DIRECTION", 1.0),
                      ("EXP3_STILL_SETTLE_S", -1.0), ("EXP3_ARMONLY_TAIL_S", -1.0), ("EXP3_RAW_NO_SPECKLE", 1)):
        with pytest.raises(S.SettingsError):
            S.convert(name, bad)


# ---- safety -------------------------------------------------------------------------------------
def test_cone_envelope_refusals(tmp_path, fake_cal, frames, envelope, fake_arms, monkeypatch):
    """A half-angle beyond the rotation bound, and a clearance too small for the phantom corners (a tilt
    about a horizontal axis moves the top and bottom edges toward the array), are refused, in
    validate_trajectory and in session.run before any device."""
    lim = arm_io.default_limits()
    big = M.cone_trajectory(half_angle_rad=envelope.max_rotation_rad * 1.1, period_s=60.0, ramp_s=10.0, revs=1)
    with pytest.raises(G.EnvelopeError, match="rotation"):
        G.validate_trajectory(big, frames, envelope, lim)
    corners = [(sx * 0.0875, sy * 0.095, sz * 0.03) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    tr = M.cone_trajectory()
    reach = G.Envelope(**{**envelope.to_dict(), "phantom_corners_m": corners}).corner_approach_m(tr.p, tr.R).max()
    assert reach == pytest.approx(0.095 * np.sin(M.CONE_HALF_ANGLE_RAD), rel=0.02)   # ~1.65 mm: the 95 mm half-height swings
    tight = G.Envelope(**{**envelope.to_dict(), "phantom_corners_m": corners,
                          "clearance_m": C.CLEARANCE_MARGIN_M + 0.5 * reach})
    with pytest.raises(G.EnvelopeError, match="toward the array of the nearest phantom corner"):
        G.validate_trajectory(tr, frames, tight, lim)
    G.validate_trajectory(tr, frames, G.Envelope(**{**tight.to_dict(), "phantom_corners_m": corners,
                                                    "clearance_m": C.CLEARANCE_MARGIN_M + 1.5 * reach}), lim)
    cal = json.loads(json.dumps(fake_cal, default=float))
    cal["envelope"]["clearance_m"] = C.CLEARANCE_MARGIN_M + 0.5 * reach
    cal["phantom_corners_m"] = corners
    p = tmp_path / "cal_tight.json"
    p.write_text(json.dumps(cal))
    phases, params = M.build_phases(10.0, events.event_list(10.0, C.MODE_LIVE), C.MODE_LIVE)
    out = tmp_path / "refused.h5"
    with pytest.raises(G.EnvelopeError, match="toward the array"):
        session.run("exp3", phases, session.Devices(n_channels=8), str(p), out_path=str(out), params={"exp3": params})
    assert fake_arms == [] and not out.exists()


# ---- phases, params, raw sizing -----------------------------------------------------------------
def test_cone_phases_params_and_raw_sizing():
    phases, p = M.build_phases(100.0, events.event_list(100.0, C.MODE_LIVE), C.MODE_LIVE)
    ref, test, drift = phases
    assert (ref.trajectory.meta["kind"], test.trajectory.meta["kind"], drift.trajectory.meta["kind"]) == (
        "reference_still", "cone_pivot", "drift_still")
    assert [ph.settle_s for ph in phases] == [M.STILL_SETTLE_S, 0.0, M.STILL_SETTLE_S]
    assert p["cone"] and p["regime"] == "cone" and p["dof"] == "rotation" and p["drift_phase"]
    for k in M.CONE_PARAM_KEYS:
        assert p[f"cone_{k}"] == test.trajectory.meta[k], k
    mid = M.motion_id(1, phases)
    assert mid.startswith("cone-r1-")
    for prf, sp in ((100.0, False), (50.0, None), (10.0, None), (100.0, None)):
        raw, rp = M.build_phases(prf, events.event_list(prf, C.MODE_RAW, speckle=sp), C.MODE_RAW)
        assert [ph.name for ph in raw] == ["reference", "test"] and not rp["drift_phase"]
        assert G.trajectory_hash(raw[1].trajectory) == G.trajectory_hash(test.trajectory)
        problems = M.check_plan(raw)[1]
        assert bool(problems) == (prf == 100.0 and sp is None)                 # 70 s > one 100 Hz speckle segment (40 s)
    arm, ap = M.build_armonly_phases()
    assert [ph.mode for ph in arm] == ["armonly"] and ap["prf_hz"] is None and ap["cone_segments"]
    assert arm[0].trajectory.meta["armonly_tail_s"] == M.ARMONLY_TAIL_S


# ---- master command lines ----------------------------------------------------------------------
def test_master_exp3_entries_parse(tmp_path, cal_path, monkeypatch):
    """exp3 entries: labels, folder; armonly never gets --array / --power-supply even with them set in the
    master; every emitted line parses; analyze(3) refuses; the legacy pivot keeps its own folder."""
    monkeypatch.setattr(RV, "REAL_ARM", False)
    monkeypatch.setattr(RV, "REAL_ARRAY", True)
    monkeypatch.setattr(RV, "USE_POWER_SUPPLY", True)
    monkeypatch.setattr(RV, "EXP3_RAW_NO_SPECKLE", False)                      # independent of the bench SETTINGS
    live, arm = RV.exp3("live", 100), RV.exp3("armonly")
    assert (live.label, arm.label) == ("exp3 cone live 100 Hz", "exp3 cone armonly")
    assert live.folder == arm.folder == "exp3" and arm.array is False
    assert RV.legacy_pivot("pivot_x", "live", 10).folder == "legacy_pivot"
    c_live, c_arm = RV.command(live, str(tmp_path)), RV.command(arm, str(tmp_path))
    assert "--array" in c_live and "--array" not in c_arm and "--power-supply" not in c_arm
    monkeypatch.setattr(RV, "EXP3_RAW_NO_SPECKLE", True)
    c_raw = RV.command(RV.exp3("raw", 100), str(tmp_path))
    assert "--no-speckle" in c_raw
    seen = []

    def stop(args):
        seen.append((args.mode, args.rate, args.array))
        raise Stop
    monkeypatch.setattr(M.session, "devices_from_args", stop)
    for cmd in (c_live, c_raw, c_arm):
        i = cmd.index("--calibration")
        with pytest.raises(Stop):
            M.main(cmd[2:i] + ["--calibration", cal_path] + cmd[i + 2:])
    assert seen == [("live", 100.0, True), ("raw", 100.0, True), ("armonly", None, False)]
    for bad in (lambda: RV.exp3("armonly", 10), lambda: RV.exp3("live"), lambda: RV.analyze(3, "today")):
        with pytest.raises(SystemExit):
            bad()
    assert RV.out_dir(str(tmp_path), arm) == os.path.join(str(tmp_path), "exp3", datetime.datetime.now().strftime("%d%b%y"))


# ---- end to end ---------------------------------------------------------------------------------
@pytest.fixture
def short_cone(monkeypatch):
    for k, v in {"CONE_HALF_ANGLE_RAD": np.deg2rad(0.5), "CONE_PERIOD_S": 2.0, "CONE_REVS": 1, "CONE_RAMP_S": 0.5, "REF_STILL_S": 0.5, "DRIFT_STILL_S": 0.5,
                 "STILL_SETTLE_S": 0.3, "ARMONLY_TAIL_S": 0.3}.items():
        monkeypatch.setattr(M, k, v)


def _common_checks(path: str, mode: str) -> None:
    assert os.path.basename(os.path.dirname(path)) == "exp3" and os.path.basename(path).startswith("exp3_cone-r1-")


def test_cone_live_end_to_end(tmp_path, cal_path, short_cone, fake_arms):
    """Fake-device live run: exp3_ file under exp3/, parameters, segments, and an arm log that shows the
    tilt and the fixed fiducial."""
    (path,) = M.main(["--calibration", cal_path, "--mode", "live", "--rate", "10", "--channels", "16",
                      "--out-dir", str(tmp_path / "exp3")])
    _common_checks(path, "live")
    assert runfile.parse_paired_name(path, "exp3")["mode"] == "live"
    with runfile.RunFile(path) as rf:
        assert rf.attrs["experiment"] == "exp3" and not rf.attrs["aborted"]
        assert rf.phase_names == ["reference", "test", "drift"]
        p = rf.params["exp3"]
        assert p["cone"] and p["cone_revs"] == 1 and p["motion_id"].startswith("cone-r1-")
        test = rf.phase("test")
        tm = test.trajectory_meta
        assert tm["kind"] == "cone_pivot" and [g["label"] for g in tm["segments"]] == ["ramp_out", "rev_01", "ramp_in"]
        rv = test.g["trajectory/rotvec"][()]
        th, _ = G.cone_angles(tm, len(rv))
        assert np.allclose(np.linalg.norm(rv, axis=1), th, atol=1e-12)          # stored path reconstructs the tilt
        assert test.live["score"].size and test.stream_result["reason"] == "done"
        log = rf.arm_log()
        sr = test.stream_result
        during = (log["host_t"] >= sr["t_first"]) & (log["host_t"] <= sr["t_last"])
        assert G.rot_angle(G.rotvec_to_R(log["rotvec"][during])).max() > 0.8 * np.deg2rad(0.5)
        assert np.linalg.norm(log["p_m"][during], axis=1).max() < 0.2e-3         # the fiducial stays put
        assert {"actual_tcp", "commanded_tcp", "p_m", "rotvec"} <= set(log)


def test_cone_raw_100hz_no_speckle_end_to_end(tmp_path, cal_path, short_cone):
    (path,) = M.main(["--calibration", cal_path, "--mode", "raw", "--rate", "100", "--channels", "16", "--no-speckle",
                      "--out-dir", str(tmp_path / "exp3")])
    _common_checks(path, "raw")
    assert "_raw_100hz" in path
    with runfile.RunFile(path) as rf:
        assert rf.attrs["experiment"] == "exp3" and rf.phase_names == ["reference", "test"]
        test = rf.phase("test")
        assert [e.name for e in test.events] == ["interrogation"]
        assert test.wfs("interrogation").shape[:2] == (int(test.trajectory_meta["duration_s"] * 100), 16)


def test_cone_armonly_end_to_end(tmp_path, cal_path, short_cone, fake_arms, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("an array source was constructed in an arm-only run")
    monkeypatch.setattr(array_io, "TransducerSource", refuse)
    monkeypatch.setattr(array_io, "SyntheticSource", refuse)
    (path,) = M.main(["--calibration", cal_path, "--mode", "armonly", "--out-dir", str(tmp_path / "exp3")])
    _common_checks(path, "armonly")
    assert path.endswith("_armonly.h5")
    with runfile.RunFile(path) as rf:
        assert rf.attrs["experiment"] == "exp3" and rf.phase_names == ["test"] and not rf.attrs["aborted"]
        assert rf.params["exp3"]["mode"] == "armonly" and rf.devices["array"] == "none (arm only)"
        test = rf.phase("test")
        assert test.mode == "armonly" and len(test.g["wfs"]) == 0 and "live" not in test.g
        assert test.trajectory_meta["armonly_tail_s"] == 0.3 and len(rf.arm_log()["host_t"]) > 100
