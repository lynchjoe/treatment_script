"""Experiment 2, breathing motion (exp2_respiration.py, motion "resp"): the per-axis ellipse, settings, envelope refusals, run-file
metadata, the master's no-speckle switch, and short fake-device live and raw runs. Fake arm and
synthetic array only."""

import json
import os

import numpy as np
import pytest

import exp2_respiration as M
import run_vpets as RV
from common import arm_io, config as C, events, geometry as G, runfile, session, settings as S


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


def _closed_form(ext, sign, lag, phi):
    """d_i(phi) = s_i r_i [cos(lag_i) - cos(phi - lag_i)], (n, 3) m."""
    r = np.asarray(ext) / 2
    lag = np.asarray(lag)
    return np.asarray(sign) * r * (np.cos(lag) - np.cos(np.asarray(phi)[:, None] - lag))


def _check_layout(tr: G.Trajectory) -> None:
    """Contiguous labelled segments; inhale ends at phi = pi; dwell segments at home."""
    m, rate = tr.meta, tr.rate_hz
    segs, n = m["segments"], m["cycles"]
    assert [g["label"] for g in segs] == ["lead_in"] + [f"c{c:02d}_{k}" for c in range(1, n + 1)
                                                        for k in ("inhale", "exhale", "dwell")]
    assert segs[0]["i0"] == 0 and segs[-1]["i1"] == len(tr) - 1
    assert all(g1["i0"] == g0["i1"] for g0, g1 in zip(segs, segs[1:]))
    pi_pt = _closed_form(m["extent_m"], m["sign"], m["lag_rad"], [np.pi])[0]
    for g in segs:
        assert g["t0_s"] == pytest.approx(g["i0"] / rate) and g["t1_s"] == pytest.approx(g["i1"] / rate)
        if g["kind"] == "dwell":
            assert np.all(tr.p[g["i0"]:g["i1"] + 1] == 0)
        if g["kind"] == "inhale":
            assert np.allclose(tr.p[g["i1"]], pi_pt, atol=1e-9)


# ---- path ---------------------------------------------------------------------------------------
def test_resp_defaults_path(frames, envelope):
    """Defaults: every axis spans its stated p-p extent in its signed direction, z lags 30 deg (passes
    home by r (1 - cos 30 deg) away from the array), 5 breaths of 4 s with 40 % dwell at home, rest at
    both ends, a planar ellipse, valid in the dry-run envelope."""
    assert M.RESP_EXTENT_M == (0.004, 0.015, 0.005) and M.RESP_SIGN == (1.0, 1.0, -1.0)
    assert M.RESP_LAG_RAD == pytest.approx((0.0, 0.0, np.deg2rad(30.0)))
    assert (M.RESP_PERIOD_S, M.RESP_DWELL_FRAC, M.RESP_CYCLES) == (4.0, 0.4, 5)
    tr = M.resp_trajectory()
    m = tr.meta
    ext, r = np.array(M.RESP_EXTENT_M), np.array(M.RESP_EXTENT_M) / 2
    assert np.all(tr.p[[0, 1, -2, -1]] == 0) and np.all(tr.R == np.eye(3))
    assert np.allclose(tr.p.max(axis=0) - tr.p.min(axis=0), ext, rtol=1e-6)        # p-p per axis
    zmin = -r[2] * (np.cos(np.deg2rad(30)) + 1)                                     # toward the array
    assert tr.p[:, 2].min() == pytest.approx(zmin, rel=1e-6) and tr.p[:, 2].max() == pytest.approx(
        r[2] * (1 - np.cos(np.deg2rad(30))), rel=1e-4)
    assert np.allclose(tr.p[:, :2].min(axis=0), 0) and np.allclose(tr.p[:, :2].max(axis=0), ext[:2])
    assert m["range_min_m"] == tr.p.min(axis=0).tolist() and m["range_max_m"] == tr.p.max(axis=0).tolist()
    nrm = np.asarray(m["plane_normal"])
    assert np.allclose(tr.p @ nrm, 0, atol=1e-15)                                  # planar
    assert m["loop_width_m"] == pytest.approx(2 * np.linalg.norm(m["semi_minor_m"]))
    assert abs(np.dot(m["semi_major_m"], m["semi_minor_m"])) < 1e-15
    assert tr.duration_s == pytest.approx(M.RESP_PERIOD_S * (M.RESP_DWELL_FRAC + M.RESP_CYCLES))   # 21.6 s
    assert np.allclose(np.diff(m["end_inhale_s"]), M.RESP_PERIOD_S) and len(m["end_inhale_s"]) == M.RESP_CYCLES
    _check_layout(tr)
    for c in range(1, M.RESP_CYCLES + 1):                                          # period and dwell fraction
        seg = {g["kind"]: g for g in m["segments"] if g["cycle"] == c}
        span = seg["dwell"]["t1_s"] - seg["inhale"]["t0_s"]
        assert span == pytest.approx(M.RESP_PERIOD_S)
        assert (seg["dwell"]["t1_s"] - seg["dwell"]["t0_s"]) / span == pytest.approx(M.RESP_DWELL_FRAC)
    rep = G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())
    assert rep["speed (m/s)"] == pytest.approx(m["peak_speed_m_s"])
    assert rep["acceleration (m/s^2)"] == pytest.approx(m["peak_accel_m_s2"])
    assert rep["max_abs_z_m"] == pytest.approx(-zmin, rel=1e-6)                    # validation sees the true min z


def test_resp_matches_closed_form_signs_and_lags():
    """Samples equal d_i(phi) on the tilted_ellipse timing; a negative sign and a lag on x are honoured;
    zero lags give a straight line out and back (no plane normal)."""
    ext, sign, lag = (0.003, 0.010, 0.002), (-1.0, 1.0, 1.0), (np.deg2rad(-20.0), 0.0, np.deg2rad(45.0))
    tr = M.resp_trajectory(extent_m=ext, sign=sign, lag_rad=lag, period_s=2.0, dwell_frac=0.25, cycles=3)
    m = tr.meta
    c1 = m["segments"][1]["i0"]
    n_move = m["segments"][2]["i1"] - c1
    s = np.arange(n_move + 1) / n_move
    phi = np.pi * (1 - np.cos(np.pi * s))
    assert np.allclose(tr.p[c1:c1 + n_move + 1], _closed_form(ext, sign, lag, phi), atol=1e-15)
    assert tr.p[:, 0].min() == pytest.approx(-0.0015 * (np.cos(np.deg2rad(20)) + 1), rel=2e-4)   # extremum between samples
    assert np.allclose(tr.p.max(axis=0) - tr.p.min(axis=0), ext, rtol=0, atol=1e-6)   # sampled extremes
    assert m["cycles"] == 3 and tr.duration_s == pytest.approx(2.0 * 3.25, abs=1 / tr.rate_hz)   # 62.5-sample dwell rounds
    _check_layout(tr)
    line = M.resp_trajectory(extent_m=ext, sign=sign, lag_rad=(0.0, 0.0, 0.0), cycles=1)
    u = np.array(ext) * sign / np.linalg.norm(ext)
    assert np.allclose(line.p - np.outer(line.p @ u, u), 0, atol=1e-15)
    assert np.allclose(line.meta["end_inhale_m"], np.array(ext) * sign) and line.meta["plane_normal"] is None
    assert line.meta["loop_width_m"] == pytest.approx(0, abs=1e-15)
    one_axis = M.resp_trajectory(extent_m=(0.0, 0.0, 0.004), cycles=1)                 # zero extents allowed
    assert np.all(one_axis.p[:, :2] == 0) and one_axis.p[:, 2].min() == pytest.approx(-0.002 * (1 + np.cos(np.deg2rad(30))))
    assert M.RESP_EXTENT_M == (0.004, 0.015, 0.005)                                    # module constant untouched


def test_resp_loop_width_is_branch_separation():
    """loop_width_m (2 |semi_minor|) equals the largest inhale/exhale separation normal to the major axis."""
    tr = M.resp_trajectory(cycles=1)
    m = tr.meta
    u = np.asarray(m["semi_major_m"]) / np.linalg.norm(m["semi_major_m"])
    w = np.asarray(m["semi_minor_m"]) / np.linalg.norm(m["semi_minor_m"])
    a, b = m["segments"][1], m["segments"][2]
    inh, exh = tr.p[a["i0"]:a["i1"] + 1], tr.p[b["i0"]:b["i1"] + 1]
    grid = np.linspace(-0.9, 0.9, 400) * np.linalg.norm(m["semi_major_m"]) + np.asarray(m["center_m"]) @ u
    sep = []
    for P in (inh, exh):
        x, y = P @ u, P @ w
        k = np.argsort(x)
        sep.append(np.interp(grid, x[k], y[k]))
    assert np.abs(sep[0] - sep[1]).max() == pytest.approx(m["loop_width_m"], rel=0.01)


def test_resp_bad_values_and_settings():
    for kw in ({"extent_m": (0.0, 0.0, 0.0)}, {"extent_m": (0.001, 0.002)}, {"extent_m": (-0.001, 0.002, 0.0)},
               {"sign": (1.0, 0.5, -1.0)}, {"sign": (1.0, 0.0, -1.0)}, {"lag_rad": (0.0, np.nan, 0.0)},
               {"period_s": 0.0}, {"dwell_frac": 1.0}, {"dwell_frac": -0.1}, {"cycles": 0},
               {"period_s": 0.01, "dwell_frac": 0.5}):
        with pytest.raises(ValueError):
            M.resp_trajectory(**kw)
    assert S.convert("EXP2_RESP_EXTENT_M", [0.004, 0.0, 0.005]) == (0.004, 0.0, 0.005)
    assert S.convert("EXP2_RESP_SIGN", [-1, 1, -1]) == (-1.0, 1.0, -1.0)
    assert S.convert("EXP2_RESP_LAG_RAD", [0.0, -0.5, np.pi]) == (0.0, -0.5, np.pi)
    assert S.convert("EXP2_RESP_DWELL_FRAC", 0.0) == 0.0 and S.convert("EXP2_RESP_CYCLES", 200) == 200
    assert S.convert("EXP2_RAW_NO_SPECKLE", True) is True
    cap = float(C.HARD_MAX_EXCURSION_M)
    for name, bad in (("EXP2_RESP_EXTENT_M", [0.0, 0.0, 0.0]), ("EXP2_RESP_EXTENT_M", [0.001, 0.002]),
                      ("EXP2_RESP_EXTENT_M", [0.0, cap * 1.01, 0.0]), ("EXP2_RESP_EXTENT_M", [-0.001, 0.01, 0.0]),
                      ("EXP2_RESP_EXTENT_M", 0.004), ("EXP2_RESP_SIGN", [1, 0, 1]), ("EXP2_RESP_SIGN", [1, 1]),
                      ("EXP2_RESP_SIGN", [1, 2, 1]), ("EXP2_RESP_LAG_RAD", [0.0, 0.0, 4.0]),
                      ("EXP2_RESP_LAG_RAD", [0.0, 0.0]), ("EXP2_RESP_PERIOD_S", 0.0), ("EXP2_RESP_DWELL_FRAC", 1.0),
                      ("EXP2_RESP_DWELL_FRAC", -0.1), ("EXP2_RESP_CYCLES", 0), ("EXP2_RESP_CYCLES", 201),
                      ("EXP2_RESP_CYCLES", 2.5), ("EXP2_RAW_NO_SPECKLE", 1)):
        with pytest.raises(S.SettingsError):
            S.convert(name, bad)


# ---- safety -------------------------------------------------------------------------------------
def test_resp_envelope_refusals(tmp_path, fake_cal, frames, envelope, fake_arms, monkeypatch):
    """An extent beyond a per-axis limit, or a toward-the-array reach (true min z, lag included) beyond
    the clearance, refuses the path in validate_trajectory and in session.run before any device."""
    lim = arm_io.default_limits()
    too_far = (0.0, 2 * envelope.max_excursion_m[1] + 2e-3, 0.0)
    with pytest.raises(G.EnvelopeError, match=r"\|p\.y\|"):
        G.validate_trajectory(M.resp_trajectory(extent_m=too_far, period_s=10.0, cycles=1), frames, envelope, lim)
    # default z: 5 mm p-p, true reach toward the array 2.5 (1 + cos 30 deg) = 4.665 mm: 4.7 mm allowed passes,
    # 4.6 mm refuses (the checked value is the sampled minimum z, not the p-p extent)
    tr = M.resp_trajectory(cycles=1)
    G.validate_trajectory(tr, frames, G.Envelope(**{**envelope.to_dict(), "clearance_m": C.CLEARANCE_MARGIN_M + 4.7e-3}),
                          lim)
    tight = G.Envelope(**{**envelope.to_dict(), "clearance_m": C.CLEARANCE_MARGIN_M + 4.6e-3})
    with pytest.raises(G.EnvelopeError, match="toward the array"):
        G.validate_trajectory(tr, frames, tight, lim)
    G.validate_trajectory(M.resp_trajectory(sign=(1.0, 1.0, 1.0), cycles=1), frames, tight, lim)   # away: fine
    monkeypatch.setattr(M, "RESP_CYCLES", 1)
    phases, params = M.build_phases(10.0, events.event_list(10.0, C.MODE_LIVE), C.MODE_LIVE)
    cal = _cal_with(tmp_path, fake_cal, clearance_m=C.CLEARANCE_MARGIN_M + 4.6e-3)
    out = tmp_path / "refused.h5"
    with pytest.raises(G.EnvelopeError, match="toward the array"):
        session.run("exp2", phases, session.Devices(n_channels=8), cal, out_path=str(out), params={"exp2": params})
    assert fake_arms == [] and not out.exists()


# ---- phases, params, raw sizing, no-speckle switch -----------------------------------------------
def test_resp_phases_params_and_raw_sizing(monkeypatch):
    ev = events.event_list(100.0, C.MODE_LIVE)
    phases, p = M.build_phases(100.0, ev, C.MODE_LIVE)
    ref, test, drift = phases
    assert (ref.trajectory.meta["kind"], test.trajectory.meta["kind"], drift.trajectory.meta["kind"]) == (
        "reference_still", "resp", "drift_still")
    assert [ph.settle_s for ph in phases] == [M.STILL_SETTLE_S, 0.0, M.STILL_SETTLE_S] and test.move_plan is None
    assert p["resp"] and p["regime"] == "resp" and p["ref_motion"] == "still" and p["drift_phase"]
    tm = test.trajectory.meta
    assert (p["resp_kind"], p["resp_extent_m"], p["resp_sign"], p["resp_period_s"], p["resp_dwell_frac"],
            p["resp_cycles"]) == ("resp", list(M.RESP_EXTENT_M), list(M.RESP_SIGN), 4.0, 0.4, 5)
    for k in ("lag_rad", "semi_major_m", "semi_minor_m", "plane_normal", "loop_width_m", "range_min_m", "range_max_m",
              "segments", "peak_speed_m_s", "peak_accel_m_s2"):
        assert p[f"resp_{k}"] == tm[k], k
    mid = M.motion_id(1, phases)
    assert mid.startswith("resp-r1-")
    assert runfile.parse_paired_name(f"/x/exp2_{runfile.paired_tag(mid, 'live', 100.0)}_101502.h5", "exp2")[
        "motion_id"] == mid
    for prf in (*events.rates(C.MODE_RAW), 100.0):                                # defaults fit one segment
        for sp in (None, False):
            raw, rp = M.build_phases(prf, events.event_list(prf, C.MODE_RAW, speckle=sp), C.MODE_RAW)
            assert [ph.name for ph in raw] == ["reference", "test"] and not rp["drift_phase"]
            assert not M.check_plan(raw)[1]
            assert G.trajectory_hash(raw[1].trajectory) == G.trajectory_hash(test.trajectory)   # pairs with live
    monkeypatch.setattr(M, "RESP_CYCLES", 30)                                     # 121.6 s > one 50 Hz speckle segment
    raw, _ = M.build_phases(C.RAW_FAST_HZ, events.event_list(C.RAW_FAST_HZ, C.MODE_RAW), C.MODE_RAW)
    (problem,) = M.check_plan(raw)[1]
    assert "raw phase test" in problem
    nosp, _ = M.build_phases(100.0, events.event_list(100.0, C.MODE_RAW, speckle=False), C.MODE_RAW)
    assert not M.check_plan(nosp)[1]                                              # interrogation only at 100 Hz: fits


def test_master_no_speckle_switch(tmp_path, cal_path, monkeypatch):
    """EXP2_RAW_NO_SPECKLE adds --no-speckle to exp2 raw entries only; the emitted line parses and builds
    interrogation-only events; the module's RAW_NO_SPECKLE does the same without the flag."""
    for name in ("REAL_ARM", "REAL_ARRAY", "USE_POWER_SUPPLY"):
        monkeypatch.setattr(RV, name, False)
    monkeypatch.setattr(RV, "EXP2_RAW_NO_SPECKLE", False)                       # independent of the bench SETTINGS
    assert M.RAW_NO_SPECKLE is False
    assert "--no-speckle" not in RV.exp2("raw", 100).args
    monkeypatch.setattr(RV, "EXP2_RAW_NO_SPECKLE", True)
    e = RV.exp2("raw", 100)
    assert "--no-speckle" in e.args and "--no-speckle" not in RV.exp2("live", 100).args
    assert e.raw_bytes < RV.exp2("raw", 50).raw_bytes * 10 and e.raw_bytes > 0
    seen = []

    class Stop(Exception):
        pass

    def capture(phases):
        seen.append([ev.name for ev in phases[0].events])
        raise Stop
    monkeypatch.setattr(M, "check_plan", capture)
    cmd = RV.command(e, str(tmp_path))
    i = cmd.index("--calibration")
    with pytest.raises(Stop):
        M.main(cmd[2:i] + ["--calibration", cal_path] + cmd[i + 2:])
    monkeypatch.setattr(M, "RAW_NO_SPECKLE", True)
    with pytest.raises(Stop):
        M.main(["--calibration", cal_path, "--mode", "raw", "--rate", "50"])
    monkeypatch.setattr(M, "RAW_NO_SPECKLE", False)
    with pytest.raises(Stop):
        M.main(["--calibration", cal_path, "--mode", "raw", "--rate", "50"])
    assert seen[0] == seen[1] == ["interrogation"] and len(seen[2]) > 1


# ---- end to end ---------------------------------------------------------------------------------
SHORT_EXTENT_M = (0.0005, 0.002, 0.0005)


@pytest.fixture
def short_resp(monkeypatch):
    for k, v in {"RESP_EXTENT_M": SHORT_EXTENT_M, "RESP_PERIOD_S": 1.5, "RESP_DWELL_FRAC": 0.4, "RESP_CYCLES": 2,
                 "REF_STILL_S": 1.0, "DRIFT_STILL_S": 1.0, "STILL_SETTLE_S": 0.3}.items():
        monkeypatch.setattr(M, k, v)


def test_resp_live_end_to_end(tmp_path, cal_path, short_resp, fake_arms):
    """Fake-device live run: name, stored parameters and segments, the arm log follows the loop."""
    (path,) = M.main(["--calibration", cal_path, "--mode", "live", "--rate", "10",
                      "--channels", "16", "--out-dir", str(tmp_path / "exp2")])
    assert runfile.parse_paired_name(path, "exp2")["motion_id"].startswith("resp-r1-")
    (arm,) = fake_arms
    assert arm.moves == []
    peak = _closed_form(SHORT_EXTENT_M, M.RESP_SIGN, M.RESP_LAG_RAD, [np.pi])[0]   # (3,) m, phi = pi
    assert os.path.basename(os.path.dirname(path)) == "exp2" and os.path.basename(path).startswith("exp2_resp-r1-")
    with runfile.RunFile(path) as rf:
        assert rf.attrs["experiment"] == "exp2" and set(rf.params) >= {"exp2"} and "exp1" not in rf.params
        assert not rf.attrs["aborted"] and rf.phase_names == ["reference", "test", "drift"]
        p = rf.params["exp2"]
        assert p["resp"] and p["resp_extent_m"] == list(SHORT_EXTENT_M) and p["resp_cycles"] == 2
        assert p["resp_sign"] == [1.0, 1.0, -1.0] and p["resp_lag_rad"] == pytest.approx([0, 0, np.deg2rad(30)])
        assert p["resp_period_s"] == 1.5 and p["motion_id"].startswith("resp-r1-")
        test = rf.phase("test")
        tm = test.trajectory_meta
        assert tm["kind"] == "resp" and tm["cycles"] == 2 and len(tm["plane_normal"]) == 3
        assert [g["label"] for g in tm["segments"]] == ["lead_in", "c01_inhale", "c01_exhale", "c01_dwell",
                                                        "c02_inhale", "c02_exhale", "c02_dwell"]
        pm = test.g["trajectory/p_m"][()]
        assert np.allclose(pm[tm["segments"][1]["i1"]], peak)
        live = test.live
        assert len(live["score"]) == int(test.g.attrs["n_iter_per_segment"]) and test.g["live"].attrs["complete"]
        sr = test.stream_result
        assert sr["reason"] == "done" and sr["n_sent"] == len(pm)
        log = rf.arm_log()
        during = (log["host_t"] >= sr["t_first"]) & (log["host_t"] <= sr["t_last"])
        assert np.linalg.norm(log["p_m"][during] - peak, axis=1).min() < 0.3e-3    # logged path reaches end-inhale
        assert rf.phase("drift").settle["settle_s"] == 0.3


def test_resp_raw_100hz_no_speckle_end_to_end(tmp_path, cal_path, short_resp, monkeypatch):
    """Fake-device raw run at 100 Hz with --no-speckle (one breath): interrogation waveforms only, one segment."""
    monkeypatch.setattr(M, "RESP_CYCLES", 1)
    monkeypatch.setattr(M, "REF_STILL_S", 0.5)
    (path,) = M.main(["--calibration", cal_path, "--mode", "raw", "--rate", "100",
                      "--channels", "16", "--no-speckle", "--out-dir", str(tmp_path / "exp2")])
    assert "_raw_100hz" in path and runfile.parse_paired_name(path, "exp2")["motion_id"].startswith("resp-r1-")
    assert os.path.basename(os.path.dirname(path)) == "exp2" and os.path.basename(path).startswith("exp2_resp-r1-")
    with runfile.RunFile(path) as rf:
        assert rf.attrs["experiment"] == "exp2" and rf.params["exp2"]["mode"] == "raw"
        assert not rf.attrs["aborted"] and rf.phase_names == ["reference", "test"]
        test = rf.phase("test")
        assert [e.name for e in test.events] == ["interrogation"] and rf.params["exp2"]["events"] == ["interrogation"]
        seg = test.table("segments")
        assert seg["complete"].all() and len(seg["complete"]) == 1
        n_iter = int(test.trajectory_meta["duration_s"] * 100)
        assert test.wfs("interrogation").shape[:2] == (n_iter, 16)
        assert test.trajectory_meta["kind"] == "resp" and test.stream_result["reason"] == "done"


# ---- breath-to-breath variation -----------------------------------------------------------------
VAR = {"amp_range": (0.8, 1.0), "period_range": (1.0, 1.1)}


def test_resp_variation_identity_at_unit_ranges():
    """Ranges (1, 1): sample-for-sample the unvaried loop, whatever the seed."""
    assert M.RESP_AMP_SCALE_RANGE == (1.0, 1.0) and M.RESP_PERIOD_SCALE_RANGE == (1.0, 1.0) and M.RESP_VAR_SEED == 1
    A, B = M.resp_coefficients()
    plain = G.ellipse_loop(A, B, M.RESP_PERIOD_S, M.RESP_DWELL_FRAC, M.RESP_CYCLES)
    for seed in (1, 7):
        tr = M.resp_trajectory(seed=seed)
        assert np.array_equal(tr.p, plain.p) and np.array_equal(tr.R, plain.R) and np.array_equal(tr.mark, plain.mark)
        assert all(b["amp_scale"] == 1.0 and b["period_scale"] == 1.0 for b in tr.meta["breaths"])


def test_resp_variation_draws_reproducible():
    """Same seed, same sequence; another seed, another; amplitudes drawn first, then periods."""
    a1 = M.resp_trajectory(cycles=6, seed=3, **VAR)
    a2 = M.resp_trajectory(cycles=6, seed=3, **VAR)
    b = M.resp_trajectory(cycles=6, seed=4, **VAR)
    assert np.array_equal(a1.p, a2.p) and a1.meta["breaths"] == a2.meta["breaths"]
    assert [r["amp_scale"] for r in a1.meta["breaths"]] != [r["amp_scale"] for r in b.meta["breaths"]]
    rng = np.random.default_rng(3)
    amp, per = rng.uniform(0.8, 1.0, 6), rng.uniform(1.0, 1.1, 6)
    assert [r["amp_scale"] for r in a1.meta["breaths"]] == amp.tolist()
    assert [r["period_scale"] for r in a1.meta["breaths"]] == per.tolist()
    m = a1.meta
    assert (m["amp_scale_range"], m["period_scale_range"], m["var_seed"]) == ([0.8, 1.0], [1.0, 1.1], 3)


def test_resp_variation_per_breath_path_and_table():
    """Every breath starts and ends at home at rest; its p-p extent is a_k x nominal; its period is
    q_k x nominal to within a sample; the table agrees with the segments and the samples."""
    n, T = 8, M.RESP_PERIOD_S
    tr = M.resp_trajectory(cycles=n, seed=2, **VAR)
    m, rate = tr.meta, tr.rate_hz
    ext = np.array(M.RESP_EXTENT_M)
    assert len(m["breaths"]) == n and m["segments"][0]["i1"] == round(T * M.RESP_DWELL_FRAC * rate)   # nominal lead-in
    segs = {(g["cycle"], g["kind"]): g for g in m["segments"]}
    assert all(g1["i0"] == g0["i1"] for g0, g1 in zip(m["segments"], m["segments"][1:]))
    for b in m["breaths"]:
        k = b["index"]
        i0, ip, idw, i1 = b["i_start"], b["i_end_inhale"], b["i_dwell_start"], b["i_end"]
        assert (segs[k, "inhale"]["i0"], segs[k, "inhale"]["i1"], segs[k, "exhale"]["i1"], segs[k, "dwell"]["i1"]) == (
            i0, ip, idw, i1)
        assert (b["start_s"], b["end_inhale_s"], b["dwell_start_s"], b["end_s"]) == pytest.approx(
            (i0 / rate, ip / rate, idw / rate, i1 / rate))
        assert np.all(tr.p[i0 - 1:i0 + 1] == 0) and np.all(tr.p[idw:i1 + 1] == 0)         # rest at home both ends
        P = tr.p[i0:idw + 1]
        assert np.allclose(P.max(axis=0) - P.min(axis=0), b["amp_scale"] * ext, rtol=0, atol=1e-6)
        assert b["period_s"] == pytest.approx(b["period_scale"] * T, abs=1 / rate)
        assert b["period_s"] == pytest.approx((i1 - i0) / rate)
        assert (i1 - idw) / (i1 - i0) == pytest.approx(M.RESP_DWELL_FRAC, abs=2 / (i1 - i0))
    assert m["breaths"][-1]["i_end"] == len(tr) - 1 and m["duration_s"] == tr.duration_s
    assert tr.duration_s == pytest.approx(T * (M.RESP_DWELL_FRAC + sum(b["period_scale"] for b in m["breaths"])),
                                          abs=n / rate)
    assert m["end_inhale_s"] == [b["end_inhale_s"] for b in m["breaths"]]


def test_resp_variation_envelope_and_settings(frames, envelope, monkeypatch):
    """A larger amplitude or a shorter period raises speed past the 30 mm/s envelope: refused on the
    realised path. The settings range-check both ranges and the seed; params carry the table."""
    lim = arm_io.default_limits()
    for kw in ({"amp_range": (1.2, 1.2)}, {"period_range": (0.9, 0.9)}):
        tr = M.resp_trajectory(cycles=2, **kw)
        assert tr.meta["peak_speed_m_s"] > envelope.max_speed_m_s
        with pytest.raises(G.EnvelopeError, match="speed"):
            G.validate_trajectory(tr, frames, envelope, lim)
    G.validate_trajectory(M.resp_trajectory(cycles=4, **VAR), frames, envelope, lim)
    for kw in ({"amp_range": (0.1, 1.0)}, {"amp_range": (1.1, 1.0)}, {"period_range": (1.0, 2.1)},
               {"seed": -1}, {"seed": 1.5}):
        with pytest.raises(ValueError):
            M.resp_trajectory(cycles=2, **kw)
    assert S.convert("EXP2_RESP_AMP_SCALE_RANGE", [0.2, 2.0]) == (0.2, 2.0)
    assert S.convert("EXP2_RESP_PERIOD_SCALE_RANGE", [1.0, 1.0]) == (1.0, 1.0) and S.convert("EXP2_RESP_VAR_SEED", 0) == 0
    for name, bad in (("EXP2_RESP_AMP_SCALE_RANGE", [0.19, 1.0]), ("EXP2_RESP_AMP_SCALE_RANGE", [1.2, 1.1]),
                      ("EXP2_RESP_AMP_SCALE_RANGE", [1.0, 2.01]), ("EXP2_RESP_AMP_SCALE_RANGE", [1.0]),
                      ("EXP2_RESP_PERIOD_SCALE_RANGE", [0.5, 2.5]), ("EXP2_RESP_PERIOD_SCALE_RANGE", [1.0, 1.0, 1.0]),
                      ("EXP2_RESP_VAR_SEED", -1), ("EXP2_RESP_VAR_SEED", 1.0)):
        with pytest.raises(S.SettingsError):
            S.convert(name, bad)
    monkeypatch.setattr(M, "RESP_AMP_SCALE_RANGE", (0.8, 1.0))
    monkeypatch.setattr(M, "RESP_PERIOD_SCALE_RANGE", (1.0, 1.1))
    monkeypatch.setattr(M, "RESP_VAR_SEED", 9)
    phases, p = M.build_phases(10.0, events.event_list(10.0, C.MODE_RAW), C.MODE_RAW)
    tm = phases[1].trajectory.meta
    assert p["resp_breaths"] == tm["breaths"] and p["resp_var_seed"] == 9 and p["resp_amp_scale_range"] == [0.8, 1.0]
    assert p["resp_period_scale_range"] == [1.0, 1.1] and p["resp_draw_order"] == "amplitudes then periods"
    assert M.check_plan(phases)[0]["test"]["n_iter"] == int(tm["duration_s"] * 10)    # realised duration sizes raw
