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
