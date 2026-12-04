"""hw_loop.py's cold array run (--fake-refs with --array, no supply): the argument gate, cold_match on
noise, a cold-built run on the emulated boards and analyse's "not judged". Nothing touches a device:
the --array cases stop at a stand-in for session.run."""

import numpy as np
import pytest

import breathing as BR
import hw_loop
import steering
import treat
from common import array_io, session


@pytest.fixture
def small_run(monkeypatch):
    """Short paths and six locations (test_treat.py small_run), short holds."""
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.002, 0.006, 0.002))
    monkeypatch.setattr(BR, "RESP_PERIOD_S", 3.0)
    monkeypatch.setattr(treat, "CAPTURE_BREATHS", 1)
    monkeypatch.setattr(treat, "CAPTURE_PRF_HZ", 50.0)
    monkeypatch.setattr(treat, "SETTLE_S", 0.5)
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate",
                        dict(treat.PARAM_SETS["no_cavitate"], frame_prf_hz=10.0, pulses_per_loc=3))
    cube = steering.cube_locs()[:6]
    monkeypatch.setattr(steering, "cube_locs", lambda: cube)
    monkeypatch.setattr(hw_loop, "HOLD_S", 1.0)


@pytest.fixture
def no_run(monkeypatch):
    """session.run and analyse replaced: records what main would run on the array."""
    seen = {}

    def run(experiment, phases, devices, cal, out, params=None, confirm=None):
        seen.update(phases=phases, devices=devices, params=params)
        return out
    monkeypatch.setattr(hw_loop.session, "run", run)
    monkeypatch.setattr(hw_loop, "analyse", lambda p: {})
    return seen


def noise(n, channels, rng, sigma=30.0):
    ns = array_io.interrogation_event().n_samples
    return np.clip(rng.normal(0.0, sigma, (n, len(channels.element), ns)), -32768, 32767).astype(np.int16)


# ---- argument gate --------------------------------------------------------------------------------
def test_fake_refs_on_array_runs_cold(no_run, cal_path, tmp_path):
    hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "partition", "--array",
                  "--out-dir", str(tmp_path)])
    dev, params = no_run["devices"], no_run["params"][treat.EXPERIMENT]
    assert dev.real_array and not dev.use_power_supply
    assert params["hw_loop"]["cold_fake_refs"] and params["refs"]["threshold"] is None
    assert params["refs"]["path"] == "(cold: captured noise)"
    cap = no_run["phases"][0]
    assert cap.name == "capture" and cap.program.match.__qualname__.startswith("cold_match")


def test_fake_refs_refused_with_supply(no_run, cal_path, capsys):
    with pytest.raises(SystemExit):
        hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "partition", "--array",
                      "--power-supply", "--ps-voltage", "1", "--ps-current", "1"])
    assert "runs cold only" in capsys.readouterr().err and not no_run


def test_synthetic_fake_refs_is_not_cold(no_run, cal_path, tmp_path):
    hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "offset", "--channels", "16",
                  "--out-dir", str(tmp_path)])
    params = no_run["params"][treat.EXPERIMENT]
    assert not params["hw_loop"]["cold_fake_refs"] and params["refs"]["threshold"] is not None


# ---- cold_match on noise --------------------------------------------------------------------------
def test_cold_match_loads_distinct_noise_and_sets_thresholds(channels_small):
    K = 4
    refs = hw_loop.cold_references(K, channels_small)
    phases, _, ctrl = hw_loop.build_phases(refs, "partition", np.unique(channels_small.board), cold=True)
    rng = np.random.default_rng(3)
    cap = noise(100, channels_small, rng)
    info = phases[0].program.match(cap, None, None, None)                    # no ReferenceMatchError
    idx = info["indices"]
    assert len(np.unique(idx)) == K and idx[0] == 0 and idx[-1] == 99
    assert np.array_equal(info["wf"], cap[idx])
    thr = info["threshold"]
    assert np.all(thr == thr[0]) and thr[0] > 0 and np.array_equal(ctrl.thr, thr)
    assert np.all(refs["threshold"] == 1.0)                                  # the I3 dict is not aliased
    test = noise(400, channels_small, rng)
    sel = np.array([ctrl.decide(np.array([float(np.sum((t.astype(np.int64) - w) ** 2)) for w in info["wf"]]))[3]
                    for t in test])
    fired = (sel >= 0).mean()
    assert 0.3 < fired < 0.7 and len(np.unique(sel[sel >= 0])) > 1


def test_cold_match_refuses_identical_pulses(channels_small):
    refs = hw_loop.cold_references(3, channels_small)
    phases, _, _ = hw_loop.build_phases(refs, "offset", np.unique(channels_small.board), cold=True)
    with pytest.raises(treat.ReferenceMatchError, match="identical"):
        phases[0].program.match(np.zeros((30,) + refs["wf"].shape[1:], np.int16), None, None, None)


def test_cold_references_keep_the_fake_targets(channels_small):
    r = hw_loop.cold_references(4, channels_small)
    np.testing.assert_allclose(r["phase"][1:], [1 / 6, 3 / 6, 5 / 6])
    np.testing.assert_allclose(r["target_A_m"], BR.excursion_pose(r["phase"]))
    with pytest.raises(ValueError):
        hw_loop.cold_references(1, channels_small)


# ---- a cold-built run on the emulated boards -------------------------------------------------------
@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_cold_run_fires_withholds_switches_and_is_not_judged(small_run, cal_path, tmp_path, variant):
    dev = session.Devices(n_channels=16, fake_arm={"noise_m": treat.DRY_ARM_NOISE_M})
    channels = treat.run_channels(dev, cal_path)
    refs = hw_loop.cold_references(3, channels)
    phases, params, _ = hw_loop.build_phases(refs, variant, np.unique(channels.board), cold=True)
    path = session.run(hw_loop.EXPERIMENT, phases, dev, cal_path, str(tmp_path / "cold.h5"),
                       params={treat.EXPERIMENT: params})
    r = hw_loop.analyse(path)
    lp = r["loop"]
    assert r["cold_fake_refs"] and r["selection"].startswith("not judged")
    assert r["threshold"] is not None and len(set(r["threshold"])) == 1
    assert lp["fired"] > 0 and lp["withheld"] > 0 and lp["selected_slots"] > 1 and lp["host_steer_switches"] > 0
    assert lp["host_steer_commanded"] == 1.0 and lp["host_flag_eq_fire"] == 1.0
    assert r["frame_rate_hz"] > 0 and r["gap_max_s"] is not None and lp["decide_latency_max_s"] >= 0
    for row in r["per_hold"].values():
        if row["frames"]:
            assert row["selected_eq_k"] is None and row["steer_eq_k"] is None
