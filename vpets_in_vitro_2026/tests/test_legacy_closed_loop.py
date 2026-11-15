"""Legacy closed loop (formerly exp2): trajectory, segment fit, analysis arithmetic, and short synthetic raw and
live runs end to end (including the live/raw pair comparison)."""

import json

import numpy as np
import pytest

import legacy_closed_loop_analysis as X
import legacy_closed_loop as E
from common import arm_io, calibration, config as C, events, geometry as G, runfile, session, vpets as V

# shortened loop for the end-to-end tests: within the default envelope (speed 30 mm/s, accel 0.15 m/s^2)
SHORT = {"LOOP_PERIOD_S": 2.5, "LOOP_A_M": 0.003, "LOOP_B_M": 0.001}
PRF_RAW = 25.0
PRF_LIVE = 50.0


def _loop(**kw) -> X.Loop:
    u1, u2 = E.loop_axes()
    prm = {"u1": u1, "u2": u2, "a_m": E.LOOP_A_M, "b_m": E.LOOP_B_M, "period_s": E.LOOP_PERIOD_S}
    prm.update(kw)
    return X.Loop(prm)


def test_trajectory_shape_and_envelope(frames, envelope):
    u1, u2 = E.loop_axes()
    assert np.isclose(u1 @ u2, 0) and np.isclose(np.linalg.norm(u1), 1)
    assert np.isclose(np.arccos(u1 @ np.array(E.LOOP_PLANE_E1)), E.LOOP_TILT_RAD)
    tr = E.loop(2)
    assert np.allclose(tr.p[[0, -1]], 0) and tr.duration_s == pytest.approx(2 * E.LOOP_PERIOD_S + E.LOOP_DWELL_FRAC
                                                                             * E.LOOP_PERIOD_S, abs=0.02)
    x1, x2 = tr.p @ u1, tr.p @ u2
    assert x1.max() == pytest.approx(2 * E.LOOP_A_M, rel=1e-3)
    assert x2.max() == pytest.approx(E.LOOP_B_M, rel=1e-3) and x2.min() == pytest.approx(-E.LOOP_B_M, rel=1e-3)
    assert np.allclose(tr.p @ np.cross(u1, u2), 0)                     # planar
    G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())


def test_modes_and_segment_fit():
    for mode in C.MODES:
        for prf in events.rates(mode):
            ph = E.build_phases(prf, mode)
            assert [p.mode for p in ph] == [mode, mode] and ph[1].reference_phase == "reference"
            assert G.trajectory_hash(ph[1].trajectory) == G.trajectory_hash(E.build_phases(prf, C.MODE_LIVE)[1].trajectory)
            pl = E.check_segments(ph, 238)                               # defaults fit one raw segment
            assert all(p["n_seg"] == 1 for p in pl.values())
    assert [e.name for e in E.build_phases(100.0, C.MODE_LIVE)[0].events] == ["interrogation"]
    with pytest.raises(ValueError, match="segments"):
        E.check_segments(E.build_phases(C.RAW_FAST_HZ, C.MODE_RAW, test_cycles=40), 238)


def test_loop_coords_recover_phase():
    lp = _loop()
    phi = np.linspace(0.05, 2 * np.pi - 0.05, 200)
    p = lp.nominal(phi)
    ph, s, br = lp.coords(p, np.gradient(p @ lp.u1))
    moving = br > 0
    assert np.allclose(ph[moving], phi[moving], atol=2e-2)
    assert set(br[(phi > 0.5) & (phi < np.pi - 0.1)]) == {1}
    assert set(br[(phi > np.pi + 0.1) & (phi < 2 * np.pi - 0.4)]) == {2}
    assert np.all(np.diff(s[moving]) > 0)
    assert lp.perimeter_m == pytest.approx(lp.s_of_phi(2 * np.pi))
    assert lp.ds_wrap(np.array([lp.perimeter_m - 1e-3]), 0.0)[0] == pytest.approx(-1e-3)
    # hysteresis-free loop (b = 0): branch still from the direction of travel
    flat = _loop(b_m=0.0)
    p0 = flat.nominal(phi)
    _, _, b0 = flat.coords(p0, np.gradient(p0 @ flat.u1))
    assert set(b0[(phi > 0.5) & (phi < np.pi - 0.3)]) == {1} and set(b0[(phi > np.pi + 0.3) & (phi < 5.6)]) == {2}


def test_classify_tie_rules_and_metrics():
    sc = np.array([[1.0, 5.0], [9.0, 2.0], [4.0, 1.0], [20.0, 20.0]])
    thr = np.array([5.0, 10.0])
    lo, nm = X.classify(sc, thr, "order")
    ln, _ = X.classify(sc, thr, "normalised")
    assert X.TIE_RULE == "normalised" and X.SCHEME == "refcal"
    assert lo.tolist() == [0, 1, 0, -1] and nm.tolist() == [2, 1, 2, 0]
    assert ln.tolist() == [0, 1, 1, -1]                                  # 4/5 > 1/10
    truth = np.array([0, 1, 1, -1])
    M = X.confusion_matrix(truth, lo, 2)
    assert M.sum() == 4 and M[0, 0] == 1 and M[2, 1] == 1
    pc = X.per_config(truth, lo, 2)
    assert pc[0]["sensitivity"] == 1.0 and pc[0]["fpr"] == pytest.approx(1 / 3) and pc[1]["sensitivity"] == 0.5
    s = X.summary_metrics(truth, ln, 2)
    assert s["accuracy"] == 1.0 and s["coverage"] == 0.75 and s["untracked"] == 0.25
    d = X.interval_durations(np.arange(10) / 10.0, np.array([1, 1, 0, 1, 0, 0, 0, 1, 1, 1], bool), 10.0)
    assert np.allclose(d, [0.2, 0.1, 0.3])
    d_gap = X.interval_durations(np.r_[np.arange(3), 10 + np.arange(3)] / 10.0, np.ones(6, bool), 10.0)
    assert np.allclose(d_gap, [0.3, 0.3])


def test_truth_labels_direction():
    ph = type("P", (), {})()
    ph.p = np.array([[0, 0, 0], [0.5e-3, 0, 0], [5e-3, 0, 0], [0.0, 0.0, 0.0]])
    ph.branch = np.array([0, 2, 1, 0])
    cfgs = [X.Config("C0", None, np.zeros(3), 0, 0, 0, 0, np.zeros(1), 0),
            X.Config("C1", None, np.array([5e-3, 0, 0]), 0, 0, 2, 0, np.zeros(1), 0)]
    t, d = X.truth_labels(ph, cfgs, 1e-3)
    assert t.tolist() == [0, 0, 1, 0] and d[1] == pytest.approx(0.5e-3)
    td, _ = X.truth_labels(ph, cfgs, 1e-3, require_direction=True)
    assert td.tolist() == [0, 0, -1, 0]                                   # C1 is on the exhale branch


def test_spec_thresholds():
    rng = np.random.default_rng(0)
    sc = rng.uniform(0, 1, (1000, 2))
    truth = rng.integers(-1, 2, 1000)
    thr = X.spec_thresholds(sc, truth, 0.95)
    for j in range(2):
        assert np.mean(sc[truth != j, j] < thr[j]) == pytest.approx(0.05, abs=0.005)
    assert X.spec_thresholds(sc, np.zeros(1000, int), 0.95)[0] == -np.inf   # no negatives: never matches
    sc[:10, 0] = np.nan                                                    # missing board value
    thr2 = X.spec_thresholds(sc, truth, 0.95)
    assert np.isfinite(thr2).all()
    lab, _ = X.classify(sc, thr2)
    assert np.all(lab[:10] != 0)                                          # invalid pulses are never in C0


@pytest.fixture(scope="module")
def short_runs(tmp_path_factory, fake_cal, model_small):
    d = tmp_path_factory.mktemp("legacy_loop")
    cal = d / "calibration.json"
    cal.write_text(json.dumps(fake_cal))
    mp = pytest.MonkeyPatch()
    for k, v in SHORT.items():
        mp.setattr(E, k, v)
    out = {}
    try:
        for mode, prf in ((C.MODE_RAW, PRF_RAW), (C.MODE_LIVE, PRF_LIVE)):
            phases = E.build_phases(prf, mode, ref_cycles=2, test_cycles=2, speckle=False)
            motion = runfile.motion_id(E.MOTION_NAME, [ph.trajectory for ph in phases])
            path = str(d / f"legacy_loop_t_{runfile.paired_tag(motion, mode, prf)}.h5")
            session.run("legacy_loop", phases, session.Devices(n_channels=16, synthetic_model=model_small), str(cal),
                        out_path=path, params=E.params(prf, mode, 2, 2, motion))
            out[mode] = path
    finally:
        mp.undo()
    return out


def test_raw_end_to_end(short_runs, tmp_path):
    with runfile.RunFile(short_runs[C.MODE_RAW]) as rf:
        assert rf.params["legacy_loop"]["a_m"] == SHORT["LOOP_A_M"] and not rf.attrs["aborted"]
        res = X.analyse(rf, "test", n_total=4, tol_m=0.5e-3)
    n, a = res["numbers"], res["_arrays"]
    assert n["mode"] == "raw" and n["pair"]["motion_id"].startswith("t_loop-")
    assert n["n_test_cycles"] == 2 and len(n["configs"]) == 4
    c0 = n["configs"][0]
    assert c0["branch"] == "dwell" and np.linalg.norm(c0["p_mm"]) < X.MOVE_RADIUS_M * 1e3
    # C2 sits at the end-inhale turning point, where the branch is either
    assert n["configs"][1]["branch"] == "inhale" and n["configs"][3]["branch"] == "exhale"
    assert all(c["n_candidates"] == 2 for c in n["configs"][1:])           # one per reference cycle
    head = n["results"]["refcal"]["normalised"]
    assert head["per_config"][0]["sensitivity"] > 0.8 and head["per_config"][0]["specificity"] > 0.9
    assert head["summary"]["accuracy"] > 0.7
    assert set(n["results"]) == {"refcal", "upper"} and set(n["results"]["upper"]) >= {"order", "normalised"}
    assert np.asarray(head["confusion"]).sum() == n["n_test_pulses"]
    assert sum(head["fractions_pred"].values()) == pytest.approx(1.0)
    assert {r["n_total"] for r in n["sweep_n"]} == set(X.N_TOTAL_SWEEP) | {4}
    assert len(n["sweep_k_upper"]) == len(X.K_SWEEP) and len(n["sweep_refspec"]) == len(X.REF_SPEC_SWEEP)
    assert n["robot_path"]["rms_dev_mm"]["median"] < 0.2                  # fake arm repeats the path
    tm = {t["config"]: t for t in head["timing"]}
    assert tm["C0"]["n_passes"] >= 1 and tm["C0"]["detect_rate"] == 1.0
    # upper-cluster thresholds follow the shared rule on all reference pulses
    cfgs = a["cfgs"]
    assert all(len(c.ref.d_set) == n["n_ref_pulses"] - 1 for c in cfgs)
    assert np.isclose(n["results"]["upper"]["order"]["thresholds"][0],
                      V.upper_cluster_threshold(cfgs[0].ref.d_set, X.K_DEFAULT))
    assert "offset_ms" in n["time_offset"] or "error" in n["time_offset"]
    pngs = X.write_outputs(res, tmp_path / "out", "t")
    assert all(p.exists() and p.with_suffix(".pdf").exists() for p in pngs)
    js = json.loads((tmp_path / "out" / "legacy_loop_t.json").read_text())
    assert js["settings"]["tol_mm"] == 0.5 and (tmp_path / "out" / "legacy_loop_t_passes.csv").exists()


def test_live_and_pair(short_runs, tmp_path):
    out = X.main([short_runs[C.MODE_LIVE], short_runs[C.MODE_RAW], "--out", str(tmp_path), "--tol-mm", "0.5"])
    live = next(r for r in out if "numbers" in r and r["numbers"]["mode"] == "live")
    n = live["numbers"]
    assert len(n["configs"]) == 1 and n["sweep_n"] == [] and n["prf_hz"] == PRF_LIVE
    assert n["configs"][0]["branch"] == "dwell" and "live_reference" in n["configs"][0]
    d = n["dwell_only"]["refcal"]
    assert d["sensitivity"] > 0.8 and d["specificity"] > 0.9 and 0.2 < d["duty_pred"] < 0.8
    assert n["n_invalid"] == 0 and "UNMEASURED" in n["timing_systematic"]["status"]
    assert d["timing"]["latency_systematic_ms"] == n["timing_systematic"]["assumed_ms"]
    entry = next(r for r in out if "pair" in r)
    pair = entry["pair"]
    assert pair["same_commanded_path"] and pair["label"] == "same commanded path" and "dwell" in pair
    assert pair["mean_path_rms_diff_mm"] < 0.1 and pair["c0_pose_diff_mm"] < 0.5
    assert (entry["out_dir"] / "legacy_loop_pair.json").exists()


def test_script_refuses_without_calibration(tmp_path):
    with pytest.raises(calibration.CalibrationError):
        E.main(["--mode", "raw", "--calibration", str(tmp_path / "none.json"), "--prf", "10", "--ref-cycles", "1",
                "--test-cycles", "1", "--no-speckle", "--out", str(tmp_path / "x.h5")])
    with pytest.raises(SystemExit):
        E.main(["--calibration", str(tmp_path / "none.json")])           # --mode is required
    with pytest.raises(SystemExit, match="one rate per invocation"):
        E.main(["--mode", "live", "--calibration", str(tmp_path / "none.json"), "--robot-host", "192.0.2.1",
                "--prf", "100", "10"])
    assert not any(tmp_path.glob("*.h5"))
