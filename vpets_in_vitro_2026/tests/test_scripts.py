"""session_calibration.py and hw_checkout.py in dry-run mode, plus their refusals."""

import glob
import json
import os

import numpy as np
import pytest

import hw_checkout
import session_calibration
from common import calibration


def test_session_calibration_dry_run(tmp_path):
    out = tmp_path / "cal.json"
    args = ["--dry-run", "--yes", "--mount", "dry", "--offset-mm", "0", "0", "200", "--out", str(out)]
    assert session_calibration.main(args) == 0
    cal = calibration.load(str(out), allow_dry_run=True)
    R = np.asarray(cal["R_BA"])
    assert np.allclose(R[:, 2], [0, -1, 0], atol=1e-4) and np.allclose(R[:, 0], [0, 0, 1], atol=1e-4)
    assert cal["axes_confirmed"] and cal["mount"] == "dry" and cal["envelope"]["clearance_m"] > 0
    with pytest.raises(calibration.CalibrationError):
        calibration.load(str(out))
    with pytest.raises(FileExistsError):
        session_calibration.main(args)
    with pytest.raises(SystemExit):                                   # --yes only for dry runs
        session_calibration.main(["--robot-host", "192.0.2.1", "--yes", "--mount", "m", "--offset-mm", "0", "0", "200",
                                  "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):                                   # --out has no default
        session_calibration.main(["--dry-run", "--mount", "m", "--offset-mm", "0", "0", "200"])


def test_axis_check_mismatch_aborts_and_saves_nothing(tmp_path, monkeypatch):
    out = tmp_path / "cal.json"

    def toward(prompt):                                               # operator saw the phantom move TOWARD the array
        print(prompt)
        if "'go'" in prompt:
            return "go"
        if "away / toward" in prompt:
            return "toward"
        return "same"
    monkeypatch.setattr(session_calibration, "scripted_ask", toward)
    rc = session_calibration.main(["--dry-run", "--yes", "--mount", "dry", "--offset-mm", "0", "0", "200",
                                   "--out", str(out)])
    assert rc == 1 and not out.exists()


@pytest.mark.parametrize("flag, z, x", [("--axes-base=+y,-x", [0, 1, 0], [-1, 0, 0]),
                                        ("--axes-base=-y,+z", [0, -1, 0], [0, 0, 1]),
                                        ("--axes-base=+X,-Z", [1, 0, 0], [0, 0, -1])])
def test_session_calibration_stated_axes(tmp_path, capsys, flag, z, x):
    out = tmp_path / "cal.json"
    assert session_calibration.main(["--dry-run", "--yes", flag, "--mount", "dry", "--offset-mm", "10", "-20", "200",
                                     "--offset-rotvec-deg", "5", "0", "30", "--out", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "[axial]" not in txt and "[return]" not in txt              # only HOME is recorded
    cal = calibration.load(str(out), allow_dry_run=True)
    R = np.asarray(cal["R_BA"])
    assert np.allclose(R[:, 2], z, atol=1e-12) and np.allclose(R[:, 0], x, atol=1e-12)
    assert cal["axes_source"] == "stated" and cal["axes_base"] == [t.lower() for t in flag.split("=")[1].split(",")]
    assert cal["axes_confirmed"] is True and "stated as base directions" in calibration.summary(cal)


def test_axes_from_taught_returns_stated_directions_for_any_offset():
    rng = np.random.default_rng(0)
    home = np.array([0.3, -0.2, 0.4, 0.5, -1.2, 2.0])
    for zd, xd in (("+y", "-x"), ("-z", "+y"), ("+x", "+z")):
        T_TP = np.eye(4)
        T_TP[:3, :3] = calibration.rotvec_to_R(rng.normal(size=3))
        T_TP[:3, 3] = rng.normal(size=3) * 0.1
        poses = []
        for d in (zd, xd):
            p = home.copy()
            p[:3] += session_calibration.STATED_JOG_M * np.asarray(session_calibration.BASE_DIRS[d])
            poses.append(p)
        R, _ = calibration.axes_from_taught(home, *poses, T_TP)
        assert np.allclose(R[:, 2], session_calibration.BASE_DIRS[zd], atol=1e-12)
        assert np.allclose(R[:, 0], session_calibration.BASE_DIRS[xd], atol=1e-12)
    assert session_calibration.STATED_JOG_M >= calibration.MIN_TEACH_DIST_M


@pytest.mark.parametrize("value", ["+y,+y", "+y,-y", "+y", "+y,-x,+z", "+w,-x", "y,x", ""])
def test_stated_axes_refused_before_connecting(tmp_path, monkeypatch, value):
    def no_arm(*a, **k):
        raise AssertionError("connected")
    monkeypatch.setattr(session_calibration.arm_io, "FakeURArm", no_arm)
    monkeypatch.setattr(session_calibration.arm_io, "open_arm", no_arm)
    with pytest.raises(SystemExit, match="axes-base"):
        session_calibration.main(["--dry-run", "--yes", f"--axes-base={value}", "--mount", "m", "--offset-mm",
                                  "0", "0", "200", "--out", str(tmp_path / "c.json")])
    assert not (tmp_path / "c.json").exists()


def test_taught_mode_records_source(tmp_path):
    out = tmp_path / "cal.json"
    assert session_calibration.main(["--dry-run", "--yes", "--mount", "dry", "--offset-mm", "0", "0", "200",
                                     "--out", str(out)]) == 0
    cal = calibration.load(str(out), allow_dry_run=True)
    assert cal["axes_source"] == "taught" and "axes_base" not in cal
    assert "taught by jogging" in calibration.summary(cal)
    old = {k: v for k, v in cal.items() if k != "axes_source"}           # files made before the key existed
    calibration.validate(old)
    assert "source not recorded" in calibration.summary(old)


def test_prompt_envelope_has_no_default():
    answers = iter(["", "25 25 25", "30", "6", "30", "8", "150", "40", "60", "4", "1", "5", "50"])
    env = session_calibration.prompt_envelope(lambda s: next(answers))
    assert env.max_excursion_m == pytest.approx((0.025, 0.025, 0.025)) and env.clearance_m == pytest.approx(0.05)

    def eof(s):
        raise EOFError
    with pytest.raises(SystemExit):
        session_calibration.prompt_envelope(eof)


def test_hw_checkout_refusals(tmp_path, cal_path):
    with pytest.raises(SystemExit, match="hardware"):
        hw_checkout.main(["--steps", "arm_packets", "--calibration", cal_path, "--robot-host", "192.0.2.1"])
    with pytest.raises(SystemExit, match="robot-host"):
        hw_checkout.main(["--steps", "arm_packets", "--calibration", cal_path])
    with pytest.raises(SystemExit, match="--yes"):
        hw_checkout.main(["--steps", "arm_packets", "--calibration", cal_path, "--robot-host", "192.0.2.1",
                          "--hardware", "--yes"])
    with pytest.raises(calibration.CalibrationError, match="dry_run"):
        hw_checkout.main(["--steps", "arm_packets", "--calibration", cal_path, "--robot-host", "fake", "--hardware"])
    with pytest.raises(SystemExit, match="one group"):
        hw_checkout.main(["--steps", "array_cold,arm_packets", "--calibration", cal_path, "--array",
                          "--robot-host", "x", "--hardware"])
    with pytest.raises(SystemExit, match="--array"):
        hw_checkout.main(["--steps", "array_cold"])                   # array steps need --array (no robot needed)
    with pytest.raises(SystemExit, match="no defaults"):
        hw_checkout.main(["--steps", "array_hv", "--array", "--power-supply"])
    assert hw_checkout.main(["--list"]) == 0


def test_hw_checkout_step_stop_answers():
    for ans in ("", "n", "no", "q", "yes"):
        with pytest.raises(hw_checkout.StepAborted):
            hw_checkout.ask_step(lambda s, a=ans: a, "X")
    assert hw_checkout.ask_step(lambda s: "go", "X") == "go" and hw_checkout.ask_step(lambda s: "s", "X") == "skip"


def test_hw_checkout_dry_run_writes_json(tmp_path, cal_path, monkeypatch):
    monkeypatch.setattr(hw_checkout, "ROT_STEPS_DEG", (0.5,))
    monkeypatch.setattr(hw_checkout, "ROT_AXES", {"x": (1, 0, 0)})
    monkeypatch.setattr(hw_checkout, "SPEED_STEPS_MM_S", (25.0,))
    monkeypatch.setattr(hw_checkout, "IDLE_S", 0.5)
    monkeypatch.setattr(hw_checkout, "HOLD_CHECK_S", 0.3)
    monkeypatch.setattr(hw_checkout, "ARRAY_ITERS", 5)
    monkeypatch.setattr(hw_checkout, "TRIGGER_S", 0.5)
    monkeypatch.setattr(hw_checkout, "TRANSFER_S", 0.2)
    rc = hw_checkout.main(["--calibration", cal_path, "--dry-run", "--yes", "--out-dir", str(tmp_path), "--steps",
                           "arm_packets,arm_axes,arm_rotation,arm_speed,array_cold,trigger,transfer,live_check,reverb"])
    assert rc == 0
    files = {os.path.basename(p).rsplit("_", 1)[0]: json.load(open(p)) for p in glob.glob(str(tmp_path / "*" / "*.json"))}
    assert {"arm_packets", "arm_axes", "arm_rotation", "arm_speed", "array_cold", "trigger", "transfer", "live_check",
            "reverb"} <= set(files)
    assert files["arm_axes"]["result"]["ok"] and files["live_check"]["result"]["mapping_ok"]
    assert files["arm_rotation"]["result"]["0.5deg_x"]["max_disp_m"] < 1e-4
    assert files["transfer"]["sets"] == "config.BULK_RATE_BYTES_S"
