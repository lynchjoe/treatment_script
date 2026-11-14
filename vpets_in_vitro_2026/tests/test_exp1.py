"""exp1 (motion regimes): trajectories, CLI refusals, scoring helpers, and a short synthetic
end-to-end run through exp1_motion_regimes.py and exp1_analysis.py. Hardware-free."""

import json

import numpy as np
import pytest

import exp1_analysis as A
import exp1_motion_regimes as M
from common import arm_io, config as C, events, geometry as G, runfile, session, vpets as V


@pytest.fixture(autouse=True)
def servo_staircases(monkeypatch):
    """These tests cover the streamed staircases (STAIR_MOVE_MODE "servo"); blocking moves: test_move_pose.py."""
    monkeypatch.setattr(M, "STAIR_MOVE_MODE", "servo")


# ---- acquisition script --------------------------------------------------------------
@pytest.mark.parametrize("mode", ["from_home", "cumulative"])
def test_all_regimes_valid(mode, monkeypatch, frames, envelope):
    monkeypatch.setattr(M, "STAIR_MODE", mode)
    ev = events.event_list(100.0, C.MODE_LIVE)
    for regime in M.REGIMES:
        phases, params = M.build_phases(regime, 100.0, ev, C.MODE_LIVE)
        assert all(p.mode == C.MODE_LIVE for p in phases)
        roles = ["reference", "test"] + ([C.ROLE_DRIFT] if regime.startswith("stair_") else [])
        assert [p.role for p in phases] == roles and all(p.reference_phase == "reference" for p in phases[1:])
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


def test_pairing_and_segments():
    """Live and raw runs of one motion share the reference and test paths; excursion regimes fit one
    raw segment; a 10-visit raw staircase at RAW_FAST_HZ does not and is refused; live never is."""
    for regime in M.REGIMES:
        hashes = []
        for mode in M.MODES:
            for prf in events.rates(mode):
                phases, _ = M.build_phases(regime, prf, events.event_list(prf, mode), mode, repeat=2)
                hashes.append(tuple(G.trajectory_hash(p.trajectory) for p in phases[:2]))
                assert [p.name for p in phases[2:]] == (["drift"] if regime.startswith("stair_") and mode == "live"
                                                        else [])
                _, problems = M.check_plan(phases)
                if not regime.startswith("stair_") or mode == C.MODE_LIVE:
                    assert not problems, problems
                elif prf == C.RAW_FAST_HZ:
                    assert problems and "raw phase test" in problems[0]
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
    assert "_raw_50hz" in out and "stair-rotation-r1-" in out and "_live_100hz" in out
    probs = [ln for ln in out.splitlines() if ln.startswith("PROBLEM")]
    assert probs and all(ln.startswith("PROBLEM: raw phase test") for ln in probs)   # only raw staircases


def test_staircase_defaults():
    """Translation steps 0.25-3 mm (no 5 mm), 10 visits each, shuffled by the seed; rotation steps untouched."""
    assert np.allclose(M.STAIR_STEPS_M, np.array([0.25, 0.5, 1.0, 2.0, 3.0]) * 1e-3)
    assert np.allclose(C.STAIR_LEVELS_M, M.STAIR_STEPS_M)
    assert np.allclose(M.STAIR_STEPS_RAD, np.deg2rad([0.1, 0.25, 0.5, 1.0, 2.0, 4.0]))
    assert M.STAIR_REPEATS == 10 and M.STAIR_REF_MOTION == "still"
    for regime, levels in (("stair_axial", M.STAIR_STEPS_M), ("stair_rotation", M.STAIR_STEPS_RAD)):
        order = np.array(M.staircase_trajectory(regime, mode="from_home").meta["order"])
        assert len(order) == 10 * len(levels)
        assert all(np.sum(np.isclose(order, lv)) == 10 for lv in levels)
        assert order.tolist() == M.staircase_trajectory(regime, mode="from_home").meta["order"]   # stored seed


def test_still_reference_and_drift_phases():
    """Live staircase: pure-hold reference (live_ref), test (live_test), pure-hold drift fetched as raw."""
    ev = events.event_list(100.0, C.MODE_LIVE)
    phases, params = M.build_phases("stair_axial", 100.0, ev, C.MODE_LIVE)
    ref, test, drift = phases
    for ph, dur in ((ref, M.REF_STILL_S), (drift, M.DRIFT_STILL_S)):
        tr = ph.trajectory
        assert np.all(tr.p == 0) and np.all(tr.R == np.eye(3)) and np.all(tr.mark == G.MARK_HOLD)
        assert tr.duration_s == pytest.approx(dur)
    assert (ref.kind, test.kind, drift.kind) == ("live_ref", "live_test", "raw")
    assert drift.role == C.ROLE_DRIFT and drift.mode == C.MODE_LIVE and drift.reference_phase == "reference"
    session._check_phases(phases)                                         # drift names the loaded reference
    pl = session.plan(phases, 238)
    assert pl["reference"]["n_iter"] == int(M.REF_STILL_S * 100) and pl["drift"]["n_iter"] == int(M.DRIFT_STILL_S * 100)
    assert pl["drift"]["n_seg"] == 1
    assert params["ref_motion"] == "still" and params["drift_phase"]
    assert params["ref_still_s"] == M.REF_STILL_S and params["drift_still_s"] == M.DRIFT_STILL_S
    raw, rp = M.build_phases("stair_axial", 10.0, events.event_list(10.0, C.MODE_RAW), C.MODE_RAW)
    assert [p.name for p in raw] == ["reference", "test"] and not rp["drift_phase"] and rp["ref_motion"] == "still"
    exc, ep = M.build_phases("axial", 100.0, ev, C.MODE_LIVE)
    assert [p.name for p in exc] == ["reference", "test"] and ep["ref_motion"] == "excursion"
    assert exc[0].trajectory.meta["kind"] == "excursion"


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


def test_noise_floor_rule():
    d = np.array([10.0, 12.0, 14.0, 16.0])
    assert V.noise_floor_threshold(d, 2.0) == pytest.approx(d.mean() + 2 * d.std())
    assert np.allclose(V.rule_threshold(d, [0, 1], V.RULE_FLOOR), d.mean() + np.array([0, 1]) * d.std())
    assert V.rule_threshold(d, 1.0, V.RULE_UPPER) == pytest.approx(V.upper_cluster_threshold(d, 1.0))
    with pytest.raises(ValueError):
        V.rule_threshold(d, 1.0, "guess")
    # the rule comes from the stored attribute only; files without it keep the old rule
    assert A.threshold_rule_of({"ref_motion": "still"}) == V.RULE_FLOOR
    assert A.threshold_rule_of({"ref_motion": "excursion"}) == V.RULE_UPPER
    assert A.threshold_rule_of({"stair_ref_motion": "excursion"}) == V.RULE_UPPER == A.threshold_rule_of({})
    ref = V.Reference(np.zeros((1, 1)), 0, np.arange(5), d)
    ops = A.operating_points(ref, np.array([1.0, 50.0]), np.array([0, 1]), rule=V.RULE_FLOOR)
    assert ops["k=3"]["threshold"] == pytest.approx(d.mean() + 3 * d.std())
    assert A.k_equivalent(ref, ops["k=3"]["threshold"], V.RULE_FLOOR) == pytest.approx(3.0)
    sw = V.sweep_k_scores(np.array([11.0, 40.0]), d, np.array([0.0, 3.0]), np.array([False, True]), V.RULE_FLOOR)
    assert np.allclose(sw["threshold"], d.mean() + np.array([0.0, 3.0]) * d.std())
    # practical floor: held home pulses AFTER the first displaced one (initial hold excluded)
    lab = np.array([0, 0, 1, 1, -1, 0, 0, 1, 0])
    held = np.array([1, 1, 1, 0, 0, 1, 0, 1, 1], bool)
    assert A.returned_home_mask(lab, held).tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 1]
    assert not A.returned_home_mask(np.zeros(4, int), np.ones(4, bool)).any()
    fs = A.floor_stats(np.array([1.0, 2.0, 3.0, np.nan]), {"k=3": 2.5})
    assert fs["n"] == 4 and fs["n_invalid"] == 1 and fs["median"] == 2.0
    assert fs["frac_called_displaced"]["k=3"] == pytest.approx(0.5)            # 3.0 and the NaN


def _stair_rd(gain: float) -> dict:
    """Synthetic translation staircase: holds at gain x each commanded step with home holds between;
    the score is 'displaced' exactly when the LOGGED displacement exceeds 0.8 mm."""
    levels = np.array([0.25, 0.5, 1.0, 2.0, 3.0]) * 1e-3
    prf, seg = 50.0, 100                                                # 2 s holds
    disp = np.concatenate([np.zeros(seg)] + [np.r_[np.full(seg, gain * lv), np.zeros(seg)] for lv in levels])
    t = np.arange(len(disp)) / prf
    p = np.zeros((len(t), 3))
    p[:, 2] = disp
    arm_t = np.arange(0, t[-1], 1 / 125)
    arm_p = np.zeros((len(arm_t), 3))
    arm_p[:, 2] = np.interp(arm_t, t, disp)
    return {"params": {"staircase": True, "dof": "translation", "stair_steps_m": levels.tolist()}, "t": t, "p_m": p,
            "ang_rad": np.zeros(len(t)), "arm_t": arm_t, "arm_p": arm_p, "arm_ang": np.zeros(len(arm_t)),
            "score": np.where(disp > 0.8e-3, 100.0, 1.0)}


def test_staircase_curve_uses_logged_displacement():
    """The x axis of detection vs step is the logged displacement; the commanded steps are kept."""
    rd = _stair_rd(0.9)                                                  # the arm reaches 90 % of each step
    s = np.linalg.norm(rd["p_m"], axis=1)
    st = A.staircase_curve(rd, s, A.truth_labels(rd["p_m"], rd["ang_rad"], rd["t"]), {"k=3": {"threshold": 10.0}})
    assert st["x_axis"] == "logged" and np.allclose(st["levels"], np.array([0.25, 0.5, 1, 2, 3]) * 1e-3)
    assert np.allclose(st["x_logged"], 0.9 * st["levels"])
    cu = st["curves"]["k=3"]
    assert cu["p"].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert cu["fit"]["bracket"] == pytest.approx([0.45e-3, 0.9e-3])       # logged, not the commanded 0.5-1 mm


# ---- end to end (fake arm, synthetic array, short motions) ---------------------------------
@pytest.fixture
def short_motion(monkeypatch):
    for k, v in {"EXCURSION_M": 0.004, "EXCURSION_SPEED_M_S": 0.01, "HOLD_S": 0.5, "N_EXCURSIONS": 2,
                 "REF_CYCLES": 1, "ROT_EXCURSION_RAD": np.deg2rad(2.0), "STAIR_STEPS_RAD": np.deg2rad([0.3, 1.5]),
                 "STAIR_STEPS_M": np.array([0.3e-3, 1.5e-3]), "STAIR_REPEATS": 1, "STAIR_HOLD_S": 0.5,
                 "REF_STILL_S": 2.0, "DRIFT_STILL_S": 2.0}.items():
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
    with runfile.RunFile(paths[2]) as rf:                                   # live staircase: still ref, test, drift
        assert rf.phase_names == ["reference", "test", "drift"] and rf.params["exp1"]["ref_motion"] == "still"
        ref, drift = rf.phase("reference"), rf.phase("drift")
        tr = ref.g["trajectory"]
        assert np.all(tr["p_m"][()] == 0) and np.all(tr["rotvec"][()] == 0) and ref.trajectory_meta["kind"] == "reference_still"
        wfs = ref.wfs("interrogation")
        lr = ref.live_reference
        assert wfs.shape[:2] == (20, 16) and lr["n_set"] == 20 and lr["rule"] == "medoid"
        assert lr["index"] == V.medoid(wfs) and np.array_equal(lr["wf"], wfs[lr["index"]])   # the medoid was loaded
        assert np.allclose(lr["d_set"], np.delete(V.sq_distance(wfs, lr["wf"]), lr["index"]))
        dw = drift.wfs("interrogation")
        assert drift.role == C.ROLE_DRIFT and drift.mode == "live" and drift.reference_phase == "reference"
        assert dw.shape == (20, 16, drift.events[0].n_samples) and drift.live == {} and drift.board_t.shape == (20, 16)
        assert drift.table("segments")["complete"].all()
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
    assert live["threshold_rule"] == raw["threshold_rule"] == V.RULE_UPPER and live["noise_floors"] is None
    assert st["threshold_rule"] == V.RULE_FLOOR and st["staircase_curve"]["x_axis"] == "logged"
    assert np.all(np.isfinite(st["staircase_curve"]["x_logged"]))
    nf = st["noise_floors"]
    assert nf["ideal"]["n"] == 19 and nf["ideal"]["n_not_home_logged"] == 0
    assert nf["drift"]["n"] + nf["drift"]["n_not_home_logged"] == 20 and nf["drift"]["n"] > 10
    assert nf["practical"]["n"] > 0 and np.isfinite(nf["practical"]["median"])
    assert nf["drift"]["frac_called_displaced"]["k=3"] < 0.5                  # the floor held in a still synthetic run
    assert nf["drift_own"]["n"] == 19 and nf["drift_own"]["n_set"] == 20      # second set's own floor, medoid excluded
    assert 0 <= nf["drift_own"]["medoid_index"] < 20 and np.isfinite(nf["drift_own"]["median"])
    assert (tmp_path / "an" / st["name"] / "figures" / "noise_floors.png").exists()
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
