"""fire_clouds.py: points from registration.CLOUD_POINTS_A_MM, one cloud per GO, HV only during a cloud."""

import json

import numpy as np
import pytest

import fire_clouds
import registration


def test_points_come_from_registration(monkeypatch):
    pts = fire_clouds.cloud_points()
    assert list(pts) == list(registration.CLOUD_POINTS_A_MM)
    for k, v in registration.CLOUD_POINTS_A_MM.items():
        assert np.allclose(pts[k], np.asarray(v) * 1e-3)
    monkeypatch.setitem(registration.CLOUD_POINTS_A_MM, "zp", (0.0, 0.0, 5.0))
    assert np.allclose(fire_clouds.cloud_points()["zp"], (0, 0, 0.005))
    with pytest.raises(ValueError):
        fire_clouds.cloud_points(["nope"])


def test_dry_run_fires_each_point(tmp_path):
    src = fire_clouds.DrySource()
    ps = fire_clouds.PARAM_SETS["no_cavitate"]
    out = fire_clouds.main(["--params", "no_cavitate", "--yes", "--out-dir", str(tmp_path)], src=src)
    rec = json.load(open(out))
    labels = list(registration.CLOUD_POINTS_A_MM)
    assert rec["complete"] and [c["label"] for c in rec["clouds"]] == labels
    assert all(c["completed"] for c in rec["clouds"])
    fires = [k for _, n, _, k in src.t.calls if n == "fireAt"]
    for f, lab in zip(fires, labels):
        assert np.allclose(f["loc"], registration.CLOUD_POINTS_A_MM[lab]) and f["ct"] == ps["ct_s"]
    loops = [k["endVal"] for _, n, _, k in src.t.calls if n == "startLoop"]
    assert loops == [ps["n_pulses"]] * len(labels)
    assert src.t.executed == [f"cloud_{l}" for l in labels]
    on = [e for e, _ in src.hv_log]
    assert on.count("on") == len(labels) and on[-1] == "off"
    assert all(a == "on" and b == "off" for a, b in zip(on[0::2], on[1::2]))   # output off between clouds


def test_unconfirmed_prompt_fires_nothing(tmp_path):
    src = fire_clouds.DrySource()
    with pytest.raises(KeyboardInterrupt):
        fire_clouds.main(["--params", "no_cavitate", "--out-dir", str(tmp_path)], ask=lambda q: "", src=src)
    assert src.t.executed == [] and "on" not in [e for e, _ in src.hv_log]
    rec = json.load(open(next(tmp_path.glob("clouds_*.json"))))
    assert rec["aborted"] and rec["clouds"] == []


def test_refusals(tmp_path):
    with pytest.raises(SystemExit):                                     # PLACEHOLDER set on the array
        fire_clouds.main(["--params", "cavitate", "--array", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        fire_clouds.main(["--params", "no_cavitate", "--power-supply", "--out-dir", str(tmp_path)])
    bad = dict(fire_clouds.PARAM_SETS["no_cavitate"], ct_s=2.5e-6)
    with pytest.raises(ValueError):
        fire_clouds.validate_params(bad)


def test_never_overwrites(tmp_path):
    a = fire_clouds._out_path(str(tmp_path))
    open(a, "x").write("{}")
    assert fire_clouds._out_path(str(tmp_path)) != a


def test_guard_installed_after_connect(tmp_path):
    """Transducer() replaces the SIGINT handler (SC server/arrayServer.py:415): the guard must go in after."""
    import signal

    def foreign(*a):
        pass
    src = fire_clouds.DrySource()
    connect, seen = src.connect, []

    def replacing_connect():
        out = connect()
        signal.signal(signal.SIGINT, foreign)                           # as Transducer.__init__ does
        return out
    src.connect = replacing_connect
    hv_on = src.hv_on

    def check_on():
        seen.append(getattr(signal.getsignal(signal.SIGINT), "__self__", None))
        hv_on()
    src.hv_on = check_on
    prev = signal.getsignal(signal.SIGINT)
    try:
        fire_clouds.main(["--params", "no_cavitate", "--yes", "--out-dir", str(tmp_path)], src=src)
    finally:
        signal.signal(signal.SIGINT, prev)
    assert seen and all(type(g).__name__ == "SigintGuard" for g in seen)


def test_points_past_max_steer_refused(monkeypatch):
    import steering
    monkeypatch.setitem(registration.CLOUD_POINTS_A_MM, "far", (0.0, 0.0, steering.MAX_STEER_M * 1e3 + 1))
    with pytest.raises(ValueError, match="MAX_STEER_M"):
        fire_clouds.cloud_points()


def test_prf_cap_is_the_named_constant():
    from common import config as C
    ok = dict(fire_clouds.PARAM_SETS["no_cavitate"], prf_hz=C.MAX_PRF_HZ)
    fire_clouds.validate_params(ok)
    with pytest.raises(ValueError, match="PRF"):
        fire_clouds.validate_params(dict(ok, prf_hz=C.MAX_PRF_HZ + 1))


def test_array_without_supply_needs_typed_off(tmp_path, monkeypatch):
    from common import session
    monkeypatch.setitem(fire_clouds.PARAM_SETS, "no_cavitate", dict(fire_clouds.PARAM_SETS["no_cavitate"], chosen=True))
    monkeypatch.setattr(session, "claim_real_device_run", lambda *a: pytest.fail("got past the OFF prompt"))
    with pytest.raises(KeyboardInterrupt, match="supply"):
        fire_clouds.main(["--params", "no_cavitate", "--array", "--out-dir", str(tmp_path)], ask=lambda q: "")
