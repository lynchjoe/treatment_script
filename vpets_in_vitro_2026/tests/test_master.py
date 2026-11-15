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
    return [eval(m, vars(RV)) for m in re.findall(r"^\s*# ((?:calibrate|checkout|exp[1-4]|analyze|analyze_legacy_closed_loop|legacy_closed_loop|analyze_legacy_pivot|legacy_pivot|live_view|view_data)\(.*\)),", block, re.M)]


def test_master_defaults_equal_module_defaults():
    vals = RV.user_settings()
    for name, (mod, attr, kind, _, _) in S.REGISTRY.items():
        if name in S.INTERNAL:
            continue
        cur = getattr(importlib.import_module(mod), attr)
        a = np.asarray(vals[name] if vals[name] is not None else np.nan, float) if kind != "bool" and not kind.startswith("choice") else vals[name]
        b = np.asarray(cur if cur is not None else np.nan, float) if kind != "bool" and not kind.startswith("choice") else cur
        assert np.allclose(a, b, equal_nan=True) if not isinstance(a, (str, bool)) else a == b, name


def test_every_line_parses_and_no_hardware_flag_when_dry(tmp_path, monkeypatch):
    for name in ("REAL_ARM", "REAL_ARRAY", "USE_POWER_SUPPLY"):          # independent of the bench SETTINGS
        monkeypatch.setattr(RV, name, False)
    entries = _all_lines()
    assert len(entries) > 80
    for e in entries:
        if e.files_from or e.optional_script and e.script == "view_data.py":
            continue
        cmd = RV.command(e, str(tmp_path))
        for flag in ("--robot-host", "--array", "--power-supply", "--hardware", "--ps-voltage"):
            assert flag not in cmd, (e.label, cmd)


def test_legacy_pivot_match_entry_is_one_unit(tmp_path, monkeypatch):
    import legacy_pivot as E3
    for name in ("REAL_ARM", "REAL_ARRAY", "USE_POWER_SUPPLY"):
        monkeypatch.setattr(RV, name, False)
    e = RV.legacy_pivot("match_x", "live", 10, match_mm=20)
    assert e.label == "legacy pivot match_x 20 mm live 10 Hz"
    cmd = RV.command(e, str(tmp_path))
    assert cmd[cmd.index("--match-mm") + 1] == "20" and cmd.count("--match-mm") == 1
    seen = {}

    class Stop(Exception):
        pass

    def fake_devices(args):                                        # stop right after the one-run check
        seen["prf"] = args.prf
        raise Stop

    real_units = E3.units
    monkeypatch.setattr(E3, "units", lambda *a, **k: seen.setdefault("units", real_units(*a, **k)))
    monkeypatch.setattr(E3.session, "devices_from_args", fake_devices)
    with pytest.raises(Stop):
        E3.main(cmd[2:])                                           # the emitted form parses
    assert [u[0] for u in seen["units"]] == ["match_x_20mm"] and seen["prf"] == [10.0]


def test_legacy_pivot_match_mm_required_only_for_match():
    with pytest.raises(SystemExit, match=r'legacy_pivot\("match_y", "raw", 50\).*10, 20, 40 mm'):
        RV.legacy_pivot("match_y", "raw", 50)
    with pytest.raises(SystemExit, match="match_\\* conditions only"):
        RV.legacy_pivot("pivot_x", "live", 100, match_mm=20)
    assert "--match-mm" not in RV.legacy_pivot("pivot_x", "live", 100).args


def test_legacy_pivot_match_mm_must_be_a_listed_distance():
    with pytest.raises(SystemExit, match=r"15 mm is not in LEGACY_PIVOT_MATCH_DISTANCES_M \(10, 20, 40 mm\)"):
        RV.legacy_pivot("match_x", "live", 10, match_mm=15)
    for mm in (10, 20, 40):
        assert RV.legacy_pivot("match_x", "live", 10, match_mm=mm).args[-2:] == ["--match-mm", f"{mm}"]


def test_calibrate_command_passes_axes_base(tmp_path, monkeypatch):
    import session_calibration
    for name, val in (("REAL_ARM", False), ("CALIBRATION_FILE", None), ("CAL_AXES_BASE", None),
                      ("CAL_OFFSET_MM", (0.0, 0.0, 200.0))):
        monkeypatch.setattr(RV, name, val)
    assert not any(a.startswith("--axes-base") for a in RV.command(RV.calibrate(), str(tmp_path)))
    monkeypatch.setattr(RV, "CAL_AXES_BASE", ("-y", "+x"))
    cmd = RV.command(RV.calibrate(), str(tmp_path))
    assert "--axes-base=-y,+x" in cmd and cmd[cmd.index("--out") + 1].startswith(str(tmp_path))
    assert session_calibration.main(cmd[2:]) == 0                     # the emitted form parses (leading '-')
    cal = json.load(open(cmd[cmd.index("--out") + 1]))
    assert cal["axes_base"] == ["-y", "+x"] and np.allclose(np.asarray(cal["R_BA"])[:, 2], [0, -1, 0])
    monkeypatch.setattr(RV, "REAL_ARM", True)
    real = RV.command(RV.calibrate(), str(tmp_path))                  # built only, never run
    assert "--robot-host" in real and "--axes-base=-y,+x" in real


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
    assert plain[:3] == ["0.00012", "4e-07", "10"]                      # direct run keeps the in-file defaults
    from common import array_io as A, geometry as G, runfile, session
    monkeypatch.setenv(S.ENV_VAR, p)
    tr = G.excursion((0, 0, 1), dist_m=0.002, speed_m_s=0.01, hold_s=0.2, repeats=1)
    path = session.run("x", [session.PhaseSpec("a", "test", tr, [A.interrogation_event()], 10.0)],
                       session.Devices(n_channels=16, synthetic_model=model_small), cal_path,
                       out_path=str(tmp_path / "r.h5"))
    with runfile.RunFile(path) as rf:
        assert rf.params["settings"]["path"] == p and rf.params["settings"]["settings"]["RX_START_S"] == 140e-6


def test_exp1_stair_steps_are_signed(tmp_path):
    """A negative step is a hold on the - side of home; zero is refused."""
    import exp1_motion_regimes as M
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"schema": S.SCHEMA, "settings": {"EXP1_STAIR_STEPS_M": [-2e-4, 1e-4],
                                                              "EXP1_STAIR_STEPS_RAD": [-0.002, 0.002]}}))
    S.load(str(p))
    for bad in ({"EXP1_STAIR_STEPS_M": [0.0, 1e-4]}, {"EXP1_STAIR_STEPS_RAD": [0.0]}):
        p.write_text(json.dumps({"schema": S.SCHEMA, "settings": bad}))
        with pytest.raises(S.SettingsError):
            S.load(str(p))
    for regime, levels, attr in (("stair_lateral_x", [-2e-4, 1e-4], "STAIR_STEPS_M"), ("stair_rotation", [-0.002, 0.002], "STAIR_STEPS_RAD")):
        old = getattr(M, attr)
        try:
            setattr(M, attr, np.asarray(levels))
            tr = M.staircase_trajectory(regime, mode="from_home", repeats=1)
        finally:
            setattr(M, attr, old)
        assert sorted(np.asarray(tr.meta["order"]).tolist()) == sorted(levels)
