"""run_vpets.py and common/settings.py: queue, refusals, settings reaching children. No hardware;
nothing is written to the external drive (temp folders only)."""

import importlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

import run_vpets as RV
from common import settings as S

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _all_lines():
    """Every RUNS line of run_vpets.py, uncommented and evaluated."""
    src = open(os.path.join(HERE, "run_vpets.py")).read()
    block = src[src.index("def RUNS():"):src.index("# dispatcher")]
    return [eval(m, vars(RV)) for m in re.findall(r"^\s*# ((?:calibrate|checkout|exp[1-4]|analyze|live_view|view_data)\(.*\)),", block, re.M)]


def test_master_defaults_equal_module_defaults():
    vals = RV.user_settings()
    for name, (mod, attr, kind, _, _) in S.REGISTRY.items():
        if name in S.INTERNAL:
            continue
        cur = getattr(importlib.import_module(mod), attr)
        a = np.asarray(vals[name] if vals[name] is not None else np.nan, float) if kind != "bool" and not kind.startswith("choice") else vals[name]
        b = np.asarray(cur if cur is not None else np.nan, float) if kind != "bool" and not kind.startswith("choice") else cur
        assert np.allclose(a, b, equal_nan=True) if not isinstance(a, (str, bool)) else a == b, name


def test_every_line_parses_and_no_hardware_flag_when_dry(tmp_path):
    entries = _all_lines()
    assert len(entries) > 80
    for e in entries:
        if e.files_from or e.optional_script and e.script == "view_data.py":
            continue
        cmd = RV.command(e, str(tmp_path))
        for flag in ("--robot-host", "--array", "--power-supply", "--hardware", "--ps-voltage"):
            assert flag not in cmd, (e.label, cmd)


def test_missing_drive_refuses(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        RV.main(["--save-root", str(tmp_path / "not_mounted")], runs=[RV.checkout("array_cold")])
    assert not (tmp_path / "not_mounted").exists()


def _queue(monkeypatch, answers, rcs):
    calls = []
    monkeypatch.setattr(RV, "_run_child", lambda cmd, env: (calls.append((cmd, env)), rcs[len(calls) - 1])[1])
    it = iter(answers)
    return calls, (lambda prompt: next(it))


def test_queue_order_skip_quit(tmp_path, monkeypatch):
    runs = [RV.checkout("arm_packets"), RV.checkout("array_cold"), RV.checkout("trigger"), RV.checkout("transfer")]
    calls, ask = _queue(monkeypatch, ["go", "s", "go", "q"], [0, 0, 0])
    assert RV.main(["--save-root", str(tmp_path)], ask=ask, runs=runs) == 1
    steps = [cmd[cmd.index("--steps") + 1] for cmd, _ in calls]
    assert steps == ["arm_packets", "trigger"]
    settings_file = calls[0][1]["VPETS_SETTINGS"]
    assert settings_file.startswith(str(tmp_path / "checkout")) and json.load(open(settings_file))["settings"]["SAVE_DIR"]


def test_failing_child_stops_queue(tmp_path, monkeypatch):
    runs = [RV.checkout("arm_packets"), RV.checkout("array_cold")]
    calls, ask = _queue(monkeypatch, ["go", "", "go"], [2, 0])
    assert RV.main(["--save-root", str(tmp_path)], ask=ask, runs=runs) == 1
    assert len(calls) == 1


def test_unknown_or_bad_settings_are_errors(tmp_path):
    p = tmp_path / "s.json"
    for bad in ({"NOT_A_SETTING": 1}, {"RX_START_S": "130e-6"}, {"EXCURSION_SPEED_M_S": 1.0}, {"N_REPEATS": 2.5},
                {"INTERROG_CT_S": 3e-6}, {"LIVE_REF_RULE": "mean"}):
        p.write_text(json.dumps({"schema": S.SCHEMA, "settings": bad}))
        with pytest.raises(S.SettingsError):
            S.load(str(p))
    p.write_text(json.dumps({"settings": {}}))
    with pytest.raises(S.SettingsError):
        S.load(str(p))


def test_settings_reach_a_child_and_the_run_file(tmp_path, monkeypatch, cal_path, model_small):
    p = S.write(str(tmp_path / "s.json"), {"RX_START_S": 140e-6, "CT_SPECKLE_S": 0.3e-6, "EXP1_STAIR_REPEATS": 3,
                                           "SAVE_DIR": str(tmp_path / "exp1")})
    code = ("import sys; sys.path.insert(0, '.'); from common import config as C, speckle_events as SE; "
            "import exp1_motion_regimes as M; print(C.RX_START_S, SE.CT_SPECKLE_S, M.STAIR_REPEATS, C.SAVE_DIR)")
    out = subprocess.run([sys.executable, "-c", code], cwd=HERE, env={**os.environ, S.ENV_VAR: p},
                         capture_output=True, text=True, check=True).stdout.split()
    assert out[:3] == ["0.00014", "3e-07", "3"] and out[3] == str(tmp_path / "exp1")
    plain = subprocess.run([sys.executable, "-c", code], cwd=HERE, env={k: v for k, v in os.environ.items()
                                                                         if k != S.ENV_VAR},
                           capture_output=True, text=True, check=True).stdout.split()
    assert plain[:3] == ["0.00013", "4e-07", "2"]                      # direct run keeps the in-file defaults
    from common import array_io as A, geometry as G, runfile, session
    monkeypatch.setenv(S.ENV_VAR, p)
    tr = G.excursion((0, 0, 1), dist_m=0.002, speed_m_s=0.01, hold_s=0.2, repeats=1)
    path = session.run("x", [session.PhaseSpec("a", "test", tr, [A.interrogation_event()], 10.0)],
                       session.Devices(n_channels=16, synthetic_model=model_small), cal_path,
                       out_path=str(tmp_path / "r.h5"))
    with runfile.RunFile(path) as rf:
        assert rf.params["settings"]["path"] == p and rf.params["settings"]["settings"]["RX_START_S"] == 140e-6
