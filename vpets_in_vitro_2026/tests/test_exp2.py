"""Experiment 2 (breathing motion, exp2_respiration.py) as the master runs it: entries, emitted
command lines, the arm-only mode (no array, no supply, no waveforms), and one master-driven dry run
through a child process. Fake arm and synthetic array only; nothing on the external drive."""

import datetime
import json
import os

import numpy as np
import pytest

import exp2_respiration as M
import run_vpets as RV
from common import array_io, arm_io, config as C, runfile, session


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


@pytest.fixture
def bench_flags(monkeypatch):
    """Real array and supply requested in the master; the arm stays fake (no robot host emitted)."""
    monkeypatch.setattr(RV, "REAL_ARM", False)
    monkeypatch.setattr(RV, "REAL_ARRAY", True)
    monkeypatch.setattr(RV, "USE_POWER_SUPPLY", True)
    monkeypatch.setattr(RV, "EXP2_RAW_NO_SPECKLE", False)                      # independent of the bench SETTINGS


def _with_cal(cmd: list, cal_path: str) -> list:
    """The child's argv (script args) with the calibration replaced by the test's dry one."""
    i = cmd.index("--calibration")
    return cmd[2:i] + ["--calibration", cal_path] + cmd[i + 2:]


def test_entries_and_command_lines_parse(tmp_path, cal_path, bench_flags, monkeypatch):
    """exp2 entries: labels, folder, flags; armonly never gets --array / --power-supply even with them
    set in the master; every emitted line parses and builds its phases."""
    live, raw, arm = RV.exp2("live", 10), RV.exp2("raw", 100), RV.exp2("armonly")
    assert (live.label, raw.label, arm.label) == ("exp2 resp live 10 Hz", "exp2 resp raw 100 Hz", "exp2 resp armonly")
    assert {e.folder for e in (live, raw, arm)} == {"exp2"} and all(e.script == "exp2_respiration.py" for e in (live, raw, arm))
    assert arm.array is False and arm.arm is True and arm.raw_bytes == 0
    for bad in (lambda: RV.exp2("armonly", 10), lambda: RV.exp2("live")):
        with pytest.raises(SystemExit):
            bad()
    c_live, c_arm = RV.command(live, str(tmp_path)), RV.command(arm, str(tmp_path))
    assert "--array" in c_live and "--power-supply" in c_live
    assert "--array" not in c_arm and "--power-supply" not in c_arm and "--ps-voltage" not in c_arm
    assert RV.out_dir(str(tmp_path), arm) == os.path.join(str(tmp_path), "exp2", datetime.datetime.now().strftime("%d%b%y"))
    seen = []

    def stop(args):
        seen.append((args.mode, args.rate, args.array, args.power_supply))
        raise Stop
    monkeypatch.setattr(M.session, "devices_from_args", stop)
    monkeypatch.setattr(RV, "EXP2_RAW_NO_SPECKLE", True)
    c_raw = RV.command(RV.exp2("raw", 100), str(tmp_path))
    assert "--no-speckle" in c_raw
    for cmd in (c_live, c_raw, c_arm):
        with pytest.raises(Stop):
            M.main(_with_cal(cmd, cal_path))
    assert seen == [("live", 10.0, True, True), ("raw", 100.0, True, True), ("armonly", None, False, False)]
    for flag in ("--array", "--power-supply", "--rate"):                    # the script refuses them itself
        extra = {"--rate": ["--rate", "10"]}.get(flag, [flag])
        with pytest.raises(SystemExit):
            M.main(["--calibration", cal_path, "--mode", "armonly", *extra])
    with pytest.raises(SystemExit):
        RV.analyze(2, "today")                                                # no analysis for the new exp2


@pytest.fixture
def short_breaths(monkeypatch):
    for k, v in {"RESP_EXTENT_M": (0.0005, 0.002, 0.0005), "RESP_PERIOD_S": 1.5, "RESP_CYCLES": 2,
                 "RESP_AMP_SCALE_RANGE": (0.85, 1.08), "RESP_PERIOD_SCALE_RANGE": (1.0, 1.1),
                 "STILL_SETTLE_S": 0.3, "ARMONLY_TAIL_S": 0.5}.items():
        monkeypatch.setattr(M, k, v)


def test_armonly_fake_arm_run(tmp_path, cal_path, short_breaths, fake_arms, monkeypatch):
    """Arm-only run: settle, breaths, tail on the (fake) arm; no array or supply object is ever made; the
    file has the arm log, trajectory and per-breath table, mode "armonly", and no waveforms or norms."""
    def refuse(*a, **k):
        raise AssertionError("an array source was constructed in an arm-only run")
    monkeypatch.setattr(array_io, "TransducerSource", refuse)
    monkeypatch.setattr(array_io, "SyntheticSource", refuse)
    (path,) = M.main(["--calibration", cal_path, "--mode", "armonly", "--out-dir", str(tmp_path / "exp2")])
    name = os.path.basename(path)
    assert os.path.basename(os.path.dirname(path)) == "exp2" and name.startswith("exp2_resp-r1-")
    assert name.endswith("_armonly.h5") and "hz" not in name
    (arm,) = fake_arms
    assert len(arm.commands) > 100
    with runfile.RunFile(path) as rf:
        a = rf.attrs
        assert a["experiment"] == "exp2" and not a["aborted"] and rf.phase_names == ["test"]
        p = rf.params["exp2"]
        assert p["mode"] == "armonly" and p["arm_only"] and p["prf_hz"] is None and p["events"] == []
        assert len(p["resp_breaths"]) == 2 and p["armonly_tail_s"] == 0.5
        assert rf.devices["array"] == "none (arm only)" and rf.devices["power_supply"] is False
        info = json.loads(a["array_info"])
        assert info["arm_only"] and "no waveforms" in info["note"]
        test = rf.phase("test")
        assert test.mode == "armonly" and test.events == [] and test.live == {}
        assert len(test.g["wfs"]) == 0 and len(test.g["segments"]) == 0 and "live" not in test.g
        assert int(test.g.attrs["n_segments"]) == 0
        tm = test.trajectory_meta
        assert tm["breaths"] == p["resp_breaths"] and tm["armonly_tail_s"] == 0.5
        pm = test.g["trajectory/p_m"][()]
        assert len(pm) - 1 - tm["breaths"][-1]["i_end"] == round(0.5 * 125) and np.all(pm[tm["breaths"][-1]["i_end"]:] == 0)
        assert test.settle["settle_s"] == 0.3
        sr = test.stream_result
        assert sr["reason"] == "done" and sr["n_sent"] == len(pm)
        log = rf.arm_log()
        assert len(log["host_t"]) > 100 and np.abs(log["p_m"]).max() > 1e-3     # the breaths were logged
    assert not session.plan(M.build_armonly_phases()[0], 16)["test"]["n_seg"]


def test_master_dry_run_writes_exp2_files(tmp_path, fake_cal, monkeypatch):
    """The master runs exp2 live and armonly as child processes (dry: fake arm, synthetic array) and the
    files land in <root>/exp2/<ddMonyy>/ as exp2_resp-r1-<hash>_<mode>[_<rate>hz]_<HHMMSS>.h5."""
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(fake_cal))
    root = tmp_path / "root"
    root.mkdir()
    for k, v in {"REAL_ARM": False, "REAL_ARRAY": False, "USE_POWER_SUPPLY": False, "CALIBRATION_FILE": str(cal),
                 "EXP2_RESP_EXTENT_M": (0.0005, 0.002, 0.0005), "EXP2_RESP_PERIOD_S": 1.5, "EXP2_RESP_CYCLES": 1,
                 "EXP2_REF_STILL_S": 0.5, "EXP2_DRIFT_STILL_S": 0.5, "EXP2_STILL_SETTLE_S": 0.2,
                 "EXP2_ARMONLY_TAIL_S": 0.2}.items():
        monkeypatch.setattr(RV, k, v)
    assert RV.main(["--save-root", str(root)], ask=lambda _: "go",
                   runs=[RV.exp2("armonly"), RV.exp2("live", 10)]) == 0
    day = root / "exp2" / datetime.datetime.now().strftime("%d%b%y")
    files = sorted(p.name for p in day.glob("*.h5"))
    assert len(files) == 2 and all(f.startswith("exp2_resp-r1-") for f in files)
    arm = next(f for f in files if "_armonly_" in f)
    live = next(f for f in files if "_live_10hz_" in f)
    assert runfile.parse_paired_name(str(day / live), "exp2")["mode"] == "live"
    for f, mode in ((arm, "armonly"), (live, "live")):
        with runfile.RunFile(str(day / f)) as rf:
            assert rf.attrs["experiment"] == "exp2" and rf.params["exp2"]["mode"] == mode and not rf.attrs["aborted"]
            assert rf.params["settings"]["settings"]["EXP2_RESP_CYCLES"] == 1
    assert sorted(p.name for p in day.glob("settings_*.json"))[0].endswith(".json")
    assert any("exp2_resp_armonly" in p.name for p in day.glob("settings_*.json"))
