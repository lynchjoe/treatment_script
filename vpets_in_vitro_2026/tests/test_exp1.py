"""exp1 (motion regimes): trajectories, CLI refusals, scoring helpers, and a short synthetic
end-to-end run through exp1_motion_regimes.py and exp1_analysis.py. Hardware-free."""

import json

import numpy as np
import pytest

import exp1_analysis as A
import exp1_motion_regimes as M
from common import arm_io, config as C, events, geometry as G, runfile


# ---- acquisition script --------------------------------------------------------------
@pytest.mark.parametrize("mode", ["from_home", "cumulative"])
def test_all_regimes_valid(mode, monkeypatch, frames, envelope):
    monkeypatch.setattr(M, "STAIR_MODE", mode)
    ev = events.event_list(100.0, C.MODE_LIVE)
    for regime in M.REGIMES:
        phases, params = M.build_phases(regime, 100.0, ev, C.MODE_LIVE)
        assert all(p.mode == C.MODE_LIVE for p in phases)
        assert [p.role for p in phases] == ["reference", "test"] and phases[1].reference_phase == "reference"
        for ph in phases:
            tr = ph.trajectory
            assert np.allclose(tr.p[[0, -1]], 0) and np.allclose(tr.R[[0, -1]], np.eye(3))
            G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())
        tr = phases[1].trajectory
        info = M.regime_info(regime)
        if info["dof"] == "rotation":
            assert np.abs(tr.p).max() < 1e-12
            assert G.rot_angle(tr.R).max() == pytest.approx(
                M.STAIR_STEPS_RAD.max() if info["staircase"] else M.ROT_EXCURSION_RAD, rel=1e-6)
        else:
            u = np.asarray(info["axis"])
            assert np.allclose(tr.p - np.outer(tr.p @ u, u), 0)   # motion only along the regime axis
            assert (tr.p @ u).max() == pytest.approx(M.STAIR_STEPS_M.max() if info["staircase"] else M.EXCURSION_M)
        assert params["regime"] == regime and params["prf_hz"] == 100.0


def test_staircase_order():
    tr = M.staircase_trajectory("stair_axial", mode="from_home", repeats=3, seed=5)
    assert M.staircase_trajectory("stair_axial", seed=6).meta["order"] != M.staircase_trajectory(
        "stair_axial", seed=5).meta["order"]
    order = np.array(tr.meta["order"])
    assert len(order) == 3 * len(M.STAIR_STEPS_M)
    assert np.allclose(np.sort(order), np.repeat(M.STAIR_STEPS_M, 3))
    assert not np.all(np.diff(order) >= 0)                                    # shuffled
    assert tr.meta["order"] == M.staircase_trajectory("stair_axial", "from_home", 3, 5).meta["order"]
    # every visit returns to home: home samples between consecutive plateaus
    z = tr.p[:, 2]
    plateaus = np.flatnonzero(np.diff((np.abs(z) < 1e-12).astype(int)) == -1)
    assert len(plateaus) == len(order)
    cum = M.staircase_trajectory("stair_rotation", mode="cumulative")
    assert cum.meta["order"] == sorted(cum.meta["order"])


def test_pairing_and_one_segment():
    """Live and raw runs of one motion share every phase's commanded path; defaults fit one raw segment."""
    for regime in M.REGIMES:
        hashes = []
        for mode in M.MODES:
            for prf in events.rates(mode):
                phases, _ = M.build_phases(regime, prf, events.event_list(prf, mode), mode, repeat=2)
                hashes.append(tuple(G.trajectory_hash(p.trajectory) for p in phases))
                _, problems = M.check_plan(phases)
                assert not problems, problems
        assert len(set(hashes)) == 1
    phases = M.build_phases("stair_axial", 50.0, events.event_list(50.0, "raw"), "raw", repeat=2)[0]
    mid = M.motion_id("stair_axial", 2, phases)
    assert mid.startswith("stair-axial-r2-")
    assert M.motion_id("stair_axial", 3, M.build_phases("stair_axial", 10.0, events.event_list(10.0, "live"), "live",
                                                       repeat=3)[0]) != mid      # other order, other id
    tag = runfile.paired_tag(mid, C.MODE_RAW, 50.0)
    assert runfile.parse_paired_name(f"/x/exp1_{tag}_101502.h5", "exp1") == {
        "motion_id": mid, "mode": "raw", "prf_hz": 50.0}


def test_raw_too_long_refused(cal_path, monkeypatch, capsys):
    monkeypatch.setattr(M, "STAIR_REPEATS", 6)
    phases, _ = M.build_phases("stair_rotation", 50.0, events.event_list(50.0, C.MODE_RAW), C.MODE_RAW)
    assert M.check_plan(phases)[1]
    with pytest.raises(SystemExit):
        M.main(["--calibration", cal_path, "--regime", "stair_rotation", "--mode", "raw", "--rate", "50"])
    M.main(["--calibration", cal_path, "--regime", "stair_rotation", "--mode", "raw", "--rate", "50", "--plan"])
    assert "PROBLEM" in capsys.readouterr().out


def test_cli_refusals(cal_path, capsys):
    with pytest.raises(SystemExit):                                  # --calibration is required
        M.main(["--regime", "axial", "--mode", "live", "--rate", "10"])
    with pytest.raises(SystemExit):                                  # --mode is required
        M.main(["--calibration", cal_path, "--regime", "axial", "--rate", "10"])
    with pytest.raises(SystemExit):
        M.main(["--calibration", cal_path, "--all", "--robot-host", "192.0.2.1"])
    with pytest.raises(SystemExit):
        M.main(["--calibration", cal_path, "--all", "--array"])
    with pytest.raises(SystemExit, match="2"):                       # --all with a real device, even with --plan
        M.main(["--calibration", cal_path, "--all", "--plan", "--robot-host", "192.0.2.1"])
    assert M.main(["--calibration", cal_path, "--all", "--plan"]) == []
    out = capsys.readouterr().out
    assert "_raw_50hz" in out and "stair-rotation-r1-" in out and "_live_100hz" in out and "PROBLEM" not in out


# ---- analysis helpers -----------------------------------------------------------------
def test_truth_labels_guard_band():
    p = np.zeros((6, 3))
    p[:, 0] = [0.0, 0.05e-3, 0.15e-3, 0.3e-3, 0.0, np.nan]
    ang = np.array([0, 0, 0, 0, np.deg2rad(0.06), 0])
    lab = A.truth_labels(p, ang, np.arange(6) * 0.01)
    assert lab.tolist() == [0, 0, -1, 1, -1, -1]
    p2 = np.zeros((6, 3))
    p2[3:, 0] = 1e-3
    lab2 = A.truth_labels(p2, np.zeros(6), np.arange(6) * 0.01, edge_guard_s=0.015)
    assert lab2.tolist() == [0, 0, -1, -1, -1, 1]     # change at t = 0.03 s; +-15 ms excluded


def test_fire_curves():
    s = np.array([0, 0, 1, 2, 3, np.nan])
    pred = np.array([False, True, False, True, True, False])
    fc = A.fire_curves(s, pred, np.array([0.5, 2.5]))
    assert fc["miss_rate"].tolist() == [1 / 3, 0.0]          # of the 3 pulses > 0.5, one called home
    assert fc["unsafe_fire"].tolist() == [0.5, 0.0]          # of the 2 home calls, one displaced > 0.5
    assert fc["n_displaced"].tolist() == [3, 1]


def test_excursion_onset_return():
    prf = 100.0
    t = np.arange(400) / prf
    s = np.where((t > 1.0) & (t < 2.0), np.sin(np.pi * (t - 1.0)) * 5e-3, 0.0)   # one 5 mm excursion
    s[300:350] = np.where((t[300:350] > 3.0), 2e-3, 0)                           # second, with a false alarm before
    pred = s > 1e-3
    pred[296:301] = True
    arm_t = np.arange(0, 4, 1 / 125)
    arm_s = np.interp(arm_t, t, s)
    exc = A.find_excursions(s, t, A.ONSET_M, A.DISPLACED_MIN_M)
    assert len(exc) == 2
    ev = A.onset_return(s, t, pred, exc, arm_t, arm_s, A.ONSET_M)
    e0, e1 = ev
    assert not e0["pre_alarm"] and e0["detected"] and e0["returned"]
    assert e0["onset_disp"] == pytest.approx(1e-3, abs=0.2e-3)
    assert e0["return_disp"] < 1e-3 + 1e-12
    on_true = 1.0 + np.arcsin(1e-3 / 5e-3) / np.pi                              # s crosses 1 mm here
    assert e0["onset_latency_ms"] == pytest.approx((on_true - 1.0) * 1e3, abs=15.0)
    assert e1["pre_alarm"]


def test_psychometric_recovers():
    rng = np.random.default_rng(3)
    lv = np.array([0.25, 0.5, 1, 2, 3, 5]) * 1e-3
    mu, sig, g = np.log(0.8e-3), 0.4, 0.02
    p = g + (1 - g) / (1 + np.exp(-(np.log(lv) - mu) / sig))
    n = np.full(len(lv), 400)
    k = rng.binomial(n, p)
    f = A.fit_psychometric(lv, n, k, g)
    assert f["p50"]["x_fit"] == pytest.approx(np.exp(mu + sig * np.log((0.5 - g) / (1 - 0.5))), rel=0.1)
    assert f["p95"]["x_fit"] > f["p50"]["x_fit"]
    assert f["p50"]["x_interp"] == pytest.approx(f["p50"]["x_fit"], rel=0.25)
    allhit = A.fit_psychometric(lv, n, n, 0.0)
    assert allhit["p50"]["bound"] == "<=" and allhit["p50"]["x_interp"] == pytest.approx(lv[0])


# ---- end to end (fake arm, synthetic array, short motions) ---------------------------------
@pytest.fixture
def short_motion(monkeypatch):
    for k, v in {"EXCURSION_M": 0.004, "EXCURSION_SPEED_M_S": 0.01, "HOLD_S": 0.5, "N_EXCURSIONS": 2,
                 "REF_CYCLES": 1, "ROT_EXCURSION_RAD": np.deg2rad(2.0), "STAIR_STEPS_RAD": np.deg2rad([0.3, 1.5]),
                 "STAIR_STEPS_M": np.array([0.3e-3, 1.5e-3]), "STAIR_REPEATS": 1, "STAIR_HOLD_S": 0.5}.items():
        monkeypatch.setattr(M, k, v)


def test_end_to_end(tmp_path, cal_path, short_motion, capsys, monkeypatch):
    runs = tmp_path / "runs"
    common = ["--calibration", cal_path, "--rate", "10", "--channels", "16", "--no-speckle", "--out-dir", str(runs),
              "--repeat", "2"]
    paths = []
    for regime, mode in (("axial", "live"), ("axial", "raw"), ("stair_rotation", "live")):
        paths += M.main(common + ["--regime", regime, "--mode", mode])
    names = [runfile.parse_paired_name(p, "exp1") for p in paths]
    assert [(n["mode"], n["prf_hz"]) for n in names] == [("live", 10.0), ("raw", 10.0), ("live", 10.0)]
    assert names[0]["motion_id"] == names[1]["motion_id"] != names[2]["motion_id"]
    assert names[0]["motion_id"].startswith("axial-r2-")
    assert runfile.check_pair(paths[0], paths[1])["same_paths"]
    with runfile.RunFile(paths[0]) as rf:
        assert rf.params["exp1"]["motion_id"] == names[0]["motion_id"] and rf.phase("test").mode == "live"
        assert rf.phase_names == ["reference", "test"] and not rf.attrs["aborted"]
    with pytest.raises(SystemExit):                                         # run files are never overwritten
        M.main(common + ["--regime", "axial", "--mode", "live"])

    out = A.main([*paths, "--out", str(tmp_path / "an")])
    live, raw, st = out["runs"]
    for r in (live, raw):
        m = r["metrics"]["k=3"]
        assert r["n_home"] > 15 and r["n_displaced"] > 15
        assert m["specificity"] > 0.8 and m["sensitivity"] > 0.8 and r["metrics"]["oracle_spec=0.99"]["sensitivity"] > 0.8
        assert r["metrics"]["refcal_spec=0.99"]["specificity"] > 0.8 and r["n_invalid"] == 0
        assert "UNMEASURED" in r["excursions"]["k=3"]["latency_systematic"]["systematic_latency_note"]
        ex = r["excursions"]["k=3"]
        assert ex["n"] == 2 and ex["onset"]["n"] >= 1 and ex["onset"]["median"] < 2e-3
        assert np.isfinite(ex["onset_latency_ms"]["median"])
    assert live["mode"] == "live" and live["reference_rule"] == C.LIVE_REF_RULE and not live["alt"]
    assert raw["reference_rule"] == "medoid" and set(raw["alt"]) == {"home_medoid"}
    assert raw["alt"]["home_medoid"]["medoid"]["disp_mm"] <= C.LIVE_HOME_TOL_M * 1e3 + 1e-9
    assert "offset_ms" in raw["time_offset"] and "offset_ms" in live["time_offset"]
    assert st["dof"] == "rotation" and st["staircase_curve"]["n"].min() > 0
    (pair,) = out["pairs"]
    assert pair["same_commanded_paths"] and pair["path"]["max_mm"] < 0.3
    held = pair["scores"]["same_ref"]["held"]
    assert held["n"] >= 6 and held["decision_agreement"] > 0.9 and abs(held["log10_ratio_median"]) < 0.35   # two separate runs: noise differs (0.22 seen)
    for name in ("score_time", "threshold_sweep", "fire_vs_X", "metrics_vs_home_tol", "onset_return"):
        assert (tmp_path / "an" / live["name"] / "figures" / f"{name}.png").exists()
    assert (tmp_path / "an" / st["name"] / "figures" / "psychometric.png").exists()
    summ = json.loads((tmp_path / "an" / "exp1_summary" / "exp1_summary.json").read_text())
    assert len(summ["runs"]) == 3 and summ["home_definition"]["HOME_TOL_M"] == A.HOME_TOL_M and len(summ["pairs"]) == 1
    assert (tmp_path / "an" / "exp1_summary" / f"pair_{names[0]['motion_id']}_live10_raw10.png").exists()
    with pytest.raises(SystemExit, match="overwrite"):
        A.main([*paths, "--out", str(tmp_path / "an")])
    # same names, different commanded paths: logged paths only, kept apart from strict pairs
    with monkeypatch.context() as mp:
        mp.setattr(A.runfile, "check_pair", lambda a, b: {"same_paths": False, "phases": {}, "modes": ("live", "raw")})
        out2 = A.main([paths[0], paths[1], "--out", str(tmp_path / "an2")])
    assert out2["pairs"] == [] and len(out2["nonstrict_pairs"]) == 1
    assert out2["nonstrict_pairs"][0]["label"] == "NOT the same commanded path" and out2["nonstrict_pairs"][0]["scores"] is None
    assert list((tmp_path / "an2" / "exp1_summary").glob("NOT_SAME_PATH_*.png"))
    assert not list((tmp_path / "an2" / "exp1_summary").glob("pair_*.png"))
