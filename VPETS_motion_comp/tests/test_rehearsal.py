"""rehearsal.py: the H10 / H11 analysis of treat.py run files. Constructed frames with known
answers, then synthetic treat.py runs (fake arm, synthetic array). Nothing touches a device."""

import json

import matplotlib
import numpy as np
import pytest

import breathing as BR
import rehearsal
import steering
import treat
from common.geometry import R_to_rotvec

TOL_SEMI_M = np.array([1e-3, 1e-3, 2e-3])                                   # m


# ---- constructed frames --------------------------------------------------------------------------
def test_zero_error_when_the_arm_sits_on_the_selected_target():
    tg = np.array([[0.001, 0.0, 0.0], [0.001, 0.004, 0.0], [0.002, 0.008, -0.001]])       # (3, 3) m, home != 0
    nom = tg - tg[0]                                                                       # nominal == target
    slot = np.array([0, 1, 2, -1])
    disp = np.vstack([nom[[0, 1, 2]], [[0.01, 0.01, 0.01]]])                               # (4, 3) m
    tot, sel, tgt = rehearsal.split_errors(disp, slot, tg, nom)
    assert np.allclose(tot[:3], 0) and np.all(np.isnan(tot[3]))
    s = rehearsal.error_stats(tot, TOL_SEMI_M)
    assert s["n"] == 3 and s["max_mm"] == pytest.approx(0) and s["within_tol_frac"] == 1.0


def test_selection_and_target_errors_add_up_and_are_told_apart():
    tg = np.array([[0.0, 0.0, 0.0], [0.0, 0.004, 0.0]])
    nom = np.array([[0.0, 0.0, 0.0], [0.0, 0.0045, 0.0]])                                  # pigMotion 0.5 mm short in y
    disp = np.array([[0.0, 0.0045, 0.0], [0.0, 0.0065, 0.0]])                              # on nominal; 2 mm past it
    tot, sel, tgt = rehearsal.split_errors(disp, np.array([1, 1]), tg, nom)
    assert np.allclose(tot, sel + tgt)
    assert np.allclose(sel[0], 0) and np.allclose(tgt[0], [0, 0.0005, 0])                  # target error only
    assert np.allclose(sel[1], [0, 0.002, 0]) and np.allclose(tgt[1], [0, 0.0005, 0])
    s = rehearsal.error_stats(tot, TOL_SEMI_M)
    assert s["within_tol_frac"] == 0.5 and s["max_mm"] == pytest.approx(2.5)


def test_tolerance_is_an_ellipsoid():
    e = np.array([[0.0, 0.0, 0.0019], [0.0019, 0.0, 0.0], [0.0008, 0.0, 0.0015]])         # in, out, out
    assert rehearsal.error_stats(e, TOL_SEMI_M)["within_tol_frac"] == pytest.approx(1 / 3)
    assert rehearsal.error_stats(np.full((2, 3), np.nan), TOL_SEMI_M)["n"] == 0


def test_fiducial_displacement_uses_rotation_and_masks_outside_the_log():
    h = np.array([0.01, 0.0, 0.0])                                                         # fiducial 10 mm off the phantom point
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])                   # 90 deg about z
    arm = {"host_t": np.array([0.0, 1.0]), "p_m": np.array([[0, 0, 0], [0, 0, 0.001]], float),
           "rotvec": np.vstack([np.zeros(3), R_to_rotvec(Rz[None])[0]])}
    d = rehearsal.fiducial_displacement(np.array([0.0, 1.0, 2.0]), arm, h)
    assert np.allclose(d[0], 0) and np.allclose(d[1], Rz @ h + [0, 0, 0.001] - h)
    assert np.all(np.isnan(d[2]))


def test_nominal_poses_follow_the_recorded_path_not_the_module_constants(monkeypatch):
    resp = {"extent_m": [0.002, 0.006, 0.002], "sign": [1, 1, -1], "lag_rad": [0, 0, 0.5], "period_s": 3.0,
            "dwell_frac": 0.4, "amp_scale_range": [0.9, 1.1]}
    ph = np.array([np.nan, 0.5])
    want = BR.excursion_pose(ph, **{k: resp[k] for k in rehearsal.RESP_POSE_KEYS})
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.01, 0.01, 0.01))
    got = rehearsal.nominal_poses(ph, resp)
    assert np.allclose(got, want) and np.allclose(got[0], 0) and abs(got[1, 1]) > 0.005


def test_stale_reference_drift_gives_a_positive_slope():
    rng = np.random.default_rng(0)
    cum = np.sort(rng.integers(0, 4000, 400)).astype(float)                                # (400,)
    noise = rng.normal(100.0, 5.0, cum.size)                                               # (400,) counts^2
    thr = 115.0
    flat = rehearsal.staleness(noise, cum, thr)
    drift = rehearsal.staleness(noise + 0.01 * cum, cum, thr)                              # +10 per 1000 fires
    assert abs(flat["slope"]) < 1.0
    assert drift["slope"] == pytest.approx(10.0, abs=1.0) and drift["slope_rel"] > 0
    assert drift["late"]["frac_above_thr"] > drift["early"]["frac_above_thr"]
    assert drift["late_over_early_median"] > 1.1
    assert rehearsal.staleness(noise[:2], cum[:2], thr)["slope"] is None
    assert rehearsal.staleness(noise, np.zeros_like(cum), thr)["slope"] is None            # no fires: no fit


def test_post_fire_separates_residual_bubbles():
    d = np.r_[np.full(10, 300.0), np.full(10, 100.0)]
    pf = np.r_[np.ones(10, bool), np.zeros(10, bool)]
    r = rehearsal.post_fire(d, pf, 200.0)
    assert r["after_fire"]["frac_above_thr"] == 1.0 and r["after_withheld"]["frac_above_thr"] == 0.0
    assert r["median_ratio"] == pytest.approx(3.0)
    assert rehearsal.post_fire(d[:10], pf[:10], 200.0)["median_ratio"] is None             # nothing withheld (none arm)


# ---- synthetic treat.py runs ---------------------------------------------------------------------
@pytest.fixture
def small_run(monkeypatch):
    """test_treat.small_run: short path within the fake envelope, six locations, 3 per location."""
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.002, 0.006, 0.002))
    monkeypatch.setattr(BR, "RESP_PERIOD_S", 3.0)
    monkeypatch.setattr(treat, "CAPTURE_BREATHS", 1)
    monkeypatch.setattr(treat, "CAPTURE_PRF_HZ", 50.0)
    monkeypatch.setattr(treat, "SETTLE_S", 0.5)
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate",
                        dict(treat.PARAM_SETS["no_cavitate"], frame_prf_hz=10.0, pulses_per_loc=3))
    cube = steering.cube_locs()[:6]
    monkeypatch.setattr(steering, "cube_locs", lambda: cube)


@pytest.mark.parametrize("arm,variant", [("gated", "partition"), ("comp", "offset")])
def test_synthetic_run_analysed(small_run, cal_path, tmp_path, arm, variant):
    run = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", arm, "--variant", variant,
                      "--params", "no_cavitate", "--channels", "16", "--breaths", "4", "--out-dir", str(tmp_path)])
    r = rehearsal.analyse(run)
    s = treat.summarize(run)
    assert r["summary"] == json.loads(json.dumps(s))
    assert {"h10", "h11", "frames", "interrogation_amplitude"} <= set(r)
    assert r["interrogation_amplitude"]["available"] is False
    t = rehearsal.frame_table(run)
    assert s["fire_fraction"] == pytest.approx(t["fire"].mean())
    assert r["h10"]["duty"]["fire_fraction_active"] == pytest.approx(t["fire"][t["active"]].mean())
    tf = r["h10"]["targeting_fired"]
    assert tf["total"]["n"] == s["fires"] - s["suspect_fires"] > 0
    for part in ("total", "selection", "target"):
        assert np.isfinite(tf[part]["max_mm"])
    assert tf["target"]["max_mm"] < 1e-9                                  # fake refs: targets = the nominal breath
    if arm == "gated":
        assert tf["per_slot_n"][1:] == [0, 0]                             # home only
        f = t["fire"]
        assert np.allclose(t["err_m"][f], t["disp_m"][f])                 # aim = home
    assert r["h10"]["duty"]["projected_treatment_time_s"] > 0
    assert r["h11"]["staleness"]["n"] == r["frames"]["dwell"] > 0
    paths = rehearsal.main(["analyse", run, "--figures"])
    assert len(paths) == 4 and json.load(open(paths[0]))["arm"] == arm
    with pytest.raises(FileExistsError):
        rehearsal.write_report(r, paths[0])                               # never overwritten
    for fn in rehearsal.FIGURES.values():
        fig = fn([t])
        assert isinstance(fig, matplotlib.figure.Figure)
        matplotlib.pyplot.close(fig)


def test_refs_must_be_the_runs(small_run, cal_path, tmp_path):
    run = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "offset",
                      "--params", "no_cavitate", "--channels", "16", "--breaths", "4", "--out-dir", str(tmp_path)])
    other = tmp_path / "other.npz"
    np.savez(other, x=np.zeros(1))
    with pytest.raises(ValueError, match="not the I3 file"):
        rehearsal.analyse(run, str(other))
    r = rehearsal.analyse(run)
    assert r["h10"]["dwell_withheld"]["withheld"] == 0                     # none never withholds
    assert r["h10"]["targeting_fired"]["per_slot_n"][1:] == [0, 0]


ALIGN_TOL_M = 0.25e-3                                                     # m, fake-arm noise + tracking (~0.1 mm seen)
SHIFT_S     = 0.2                                                         # s, injected arm-log time offset


def _shifted_arm_log(monkeypatch, shift_s=0.0, drop=()):
    orig = rehearsal.runfile.RunFile.arm_log

    def arm_log(self):
        a = dict(orig(self))
        a["host_t"] = a["host_t"] + shift_s
        for k in drop:
            a.pop(k, None)
        return a
    monkeypatch.setattr(rehearsal.runfile.RunFile, "arm_log", arm_log)


def test_time_base_checked_against_the_synthetic_truth(small_run, cal_path, tmp_path, monkeypatch):
    """The emulated boards record where the phantom truly was at each interrogation (extra/true_p);
    the arm log read at host_t must agree, and an arm log shifted by SHIFT_S must not."""
    run = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "comp", "--variant", "offset",
                      "--params", "no_cavitate", "--channels", "16", "--breaths", "4", "--out-dir", str(tmp_path)])
    with rehearsal.runfile.RunFile(run) as rf:
        true_p = rf.phase("treat").table("extra")["true_p"]                                 # (n, 3) m, home = 0, R = I
    t = rehearsal.frame_table(run)
    n, f = t["n"], t["fire"]
    true_p = true_p[:n]
    aim = t["target_A_m"][t["slot"][f]] - t["target_A_m"][0]                                 # (n_fired, 3) m
    assert np.linalg.norm(t["disp_m"] - true_p, axis=1).max() < ALIGN_TOL_M
    assert np.linalg.norm(t["err_m"][f] - (true_p[f] - aim), axis=1).max() < ALIGN_TOL_M
    _shifted_arm_log(monkeypatch, SHIFT_S)
    s = rehearsal.frame_table(run)
    off = np.linalg.norm(s["disp_m"] - true_p, axis=1)                                       # (n,) m
    assert np.nanmax(off) > 4 * ALIGN_TOL_M                                                  # misalignment shows
    assert np.allclose(s["err_m"][f] - t["err_m"][f], s["disp_m"][f] - t["disp_m"][f], equal_nan=True)


def test_arm_log_without_pose_is_a_clear_error(small_run, cal_path, tmp_path, monkeypatch, capsys):
    run = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "offset",
                      "--params", "no_cavitate", "--channels", "16", "--breaths", "4", "--out-dir", str(tmp_path)])
    _shifted_arm_log(monkeypatch, drop=("p_m", "rotvec"))
    with pytest.raises(ValueError, match="calibration frames"):
        rehearsal.frame_table(run)
    with pytest.raises(SystemExit):
        rehearsal.main(["analyse", run])
    assert "p_m" in capsys.readouterr().err
