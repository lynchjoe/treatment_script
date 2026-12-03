"""motion_runs.py: S2 (arm only) and S3 (raw reference run) phases, CLI refusals, and dry runs whose
files are read back by what consumes them (ge_capture / targets for S2, references for S3).
Fake arm and synthetic array only."""

import json
import os

import numpy as np
import pytest

import breathing as BR
import ge_capture as G
import motion_runs as MR
import references as RF
import targets as TG
from common import arm_io, array_io, config as C, events as EV, runfile


class Stop(Exception):
    pass


@pytest.fixture
def short_motion(monkeypatch):
    """Small, short breaths (fake envelope) and short holds."""
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.0005, 0.002, 0.0005))
    monkeypatch.setattr(BR, "RESP_PERIOD_S", 1.5)
    monkeypatch.setattr(MR, "STILL_SETTLE_S", 0.2)
    monkeypatch.setattr(MR, "ARMONLY_TAIL_S", 0.3)
    monkeypatch.setattr(MR, "REF_STILL_S", 0.6)


# ---- phases ---------------------------------------------------------------------------------------
def test_s2_phase_is_arm_only_without_variation():
    phases, params = MR.build_s2_phases(3)
    (ph,) = phases
    m = ph.trajectory.meta
    assert ph.mode == C.MODE_ARM_ONLY and ph.role == "test" and ph.events == [] and ph.settle_s == MR.STILL_SETTLE_S
    assert m["kind"] == "resp" and m["breath_variation"] is False and m["cycles"] == 3
    assert m["move_s"] == pytest.approx(BR.RESP_PERIOD_S * (1 - BR.RESP_DWELL_FRAC), abs=0.02)
    assert m["armonly_tail_s"] == MR.ARMONLY_TAIL_S and np.all(ph.trajectory.p[-1] == 0)
    assert params["resp_breath_variation"] is False and params["path_function"].endswith("no_variation")


def test_s3_phases_match_references_reader():
    ev = EV.event_list(100.0, C.MODE_RAW, speckle=False)
    phases, params = MR.build_s3_phases(100.0, ev, 4)
    assert [(p.name, p.role, p.mode) for p in phases] == [("reference", "reference", "raw"), ("test", "test", "raw")]
    assert [e.name for e in ev] == [RF.EVENT]
    assert phases[1].reference_phase == "reference" and phases[0].settle_s == MR.STILL_SETTLE_S
    assert phases[1].trajectory.meta["breath_variation"] is True and phases[1].trajectory.meta["cycles"] == 4
    assert phases[0].trajectory.meta["kind"] == "reference_still"
    assert params["var_seed"] == MR.S3_VAR_SEED and not MR.check_plan(phases)[1]


# ---- CLI ---------------------------------------------------------------------------------------------
def test_cli_refusals_and_device_flags(cal_path, monkeypatch, capsys):
    for extra in (["--array"], ["--power-supply"], ["--rate", "10"], ["--channels", "16"], ["--seed", "3"],
                  ["--seed=0"]):
        with pytest.raises(SystemExit):
            MR.main(["s2", "--site", "a", "--angle", "0", "--calibration", cal_path, *extra])
    for bad in (["s3", "--site", "a", "--calibration", cal_path],
                ["s3", "--site", "a", "--rate", "100", "--angle", "0", "--calibration", cal_path],
                ["s2", "--site", "a", "--calibration", cal_path],                     # no --angle
                ["s2", "--site", "a", "--angle", "12.34", "--calibration", cal_path],
                ["s2", "--site", "a", "--angle", "360", "--calibration", cal_path],
                ["s2", "--site", "a_b", "--angle", "0", "--calibration", cal_path],
                ["s2", "--site", "a", "--angle", "0", "--calibration", cal_path, "--breaths", "0"]):
        with pytest.raises(SystemExit):
            MR.main(bad)
    seen = []

    def stop(args):
        seen.append((args.stage, args.array, args.power_supply, args.ps_voltage))
        raise Stop
    monkeypatch.setattr(MR.session, "devices_from_args", stop)
    with pytest.raises(Stop):
        MR.main(["s3", "--site", "a", "--rate", "100", "--calibration", cal_path, "--array", "--power-supply",
                 "--ps-voltage", "60", "--ps-current", "5"])
    assert seen == [("s3", True, True, 60.0)]
    assert MR.main(["s3", "--site", "a", "--rate", "100", "--calibration", cal_path, "--plan"]) == []
    out = capsys.readouterr().out
    assert "s3 a_resp-r1-" in out and "_raw_100hz" in out and "PROBLEM" not in out
    assert "s3 envelope: within" in out


def test_envelope_refused_before_any_device(cal_path, monkeypatch, capsys):
    """A path outside the calibration's envelope (here 30 mm p-p in y, the fake envelope allows 25 mm)
    stops both stages before devices are built, and --plan reports it."""
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.004, 0.030, 0.005))
    monkeypatch.setattr(BR, "RESP_PERIOD_S", 8.0)

    def no_devices(args):
        raise AssertionError("devices built for a path outside the envelope")
    monkeypatch.setattr(MR.session, "devices_from_args", no_devices)
    for stage in (["s2", "--angle", "0"], ["s3", "--rate", "20"]):
        with pytest.raises(SystemExit):
            MR.main([*stage, "--site", "a", "--breaths", "1", "--calibration", cal_path])
        assert "session envelope" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:                                    # --plan exits nonzero on a PROBLEM
        MR.main(["s2", "--site", "a", "--angle", "0", "--breaths", "1", "--calibration", cal_path, "--plan"])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "envelope: REFUSED" in out and "PROBLEM: phase test outside the session envelope" in out


# ---- dry runs read back -------------------------------------------------------------------------------
def write_sidecar(clip_dir, arm_run_name, marked_s, n=40, angle_deg=30.0):
    """A minimal ge_capture sidecar for one clip, with its arm-run file resolved as ge_capture does."""
    os.makedirs(clip_dir, exist_ok=True)
    mp4 = os.path.join(clip_dir, "000_s1.mp4")
    run = G.resolve_arm_run(arm_run_name, clip_dir)
    side = {"schema": G.SCHEMA, "angle_deg": angle_deg, "arm_run": arm_run_name,
            "arm_breathing": G.arm_run_breathing(run) if run else None,
            "timestamps": {"scanner_index": list(range(n)), "scanner_time_s": list(np.arange(n) * marked_s / (n - 1))}}
    with open(G.sidecar_path(mp4), "w") as fh:
        json.dump(side, fh)
    return {"path": mp4, "start": 0, "end": n - 1, "angle_deg": angle_deg}


def test_s2_dry_run_satisfies_the_s2_rule(tmp_path, cal_path, short_motion, monkeypatch, capsys):
    """Arm only: no array source is made; the file's resp phase is what ge_capture reads into the sidecar,
    its bare name resolves from the ge_<name> folder, and targets.check_clips accepts a clip of one
    excursion and refuses one with variation."""
    def refuse(*a, **k):
        raise AssertionError("an array source was constructed in an arm-only run")
    monkeypatch.setattr(array_io, "TransducerSource", refuse)
    monkeypatch.setattr(array_io, "SyntheticSource", refuse)
    day = tmp_path / "day"
    (path,) = MR.main(["s2", "--site", "s1", "--angle", "30", "--breaths", "2", "--calibration", cal_path,
                       "--out-dir", str(day)])
    name = os.path.basename(path)
    assert name.startswith("s2_s1_a030_resp-r1-") and "_armonly_" in name
    assert capsys.readouterr().out.count(name) >= 2                         # printed before and after the motion
    with runfile.RunFile(path) as rf:
        assert rf.phase_names == ["test"] and rf.params["s2"]["site"] == "s1" and not rf.attrs["aborted"]
        assert rf.params["s2"]["angle_deg"] == 30.0 and rf.params["s2"]["save_dir"]
        assert rf.devices["array"] == "none (arm only)" and rf.devices["power_supply"] is False
        assert len(rf.arm_log()["host_t"]) > 100
    arm = G.arm_run_breathing(path)
    assert arm["breath_variation"] is False and arm["phase"] == "test" and arm["cycles"] == 2
    assert arm["angle_deg"] == 30.0 and arm["aborted"] is False
    with runfile.RunFile(path) as rf:                                        # window end: closed_utc when written
        closed = rf.attrs.get("closed_utc")
    if closed:
        assert arm["window_utc_s"][1] == G._utc_s(str(closed))
    else:
        assert arm["window_utc_s"][1] == os.path.getmtime(path)
    clip = write_sidecar(str(day / "ge_s1"), name, arm["move_s"])
    clips, _ = TG.check_clips({"videos": [clip]})
    assert clips[0]["arm_breathing"]["path"] == os.path.abspath(path)
    long = write_sidecar(str(day / "ge_s1b"), name, 2 * arm["move_s"])      # two breaths marked
    with pytest.raises(ValueError, match="excursion"):
        TG.check_clips({"videos": [long]})
    other = write_sidecar(str(day / "ge_s1c"), name, arm["move_s"], angle_deg=60.0)   # the 30 deg run, a 60 deg clip
    with pytest.raises(ValueError, match="was run for"):
        TG.check_clips({"videos": [other]})


def test_s2_path_cannot_carry_variation(monkeypatch):
    """The S2 path comes only from breathing.imaging_trajectory_no_variation, which asserts it."""
    monkeypatch.setattr(BR, "S2_AMP_SCALE_RANGE", (0.9, 1.1))
    with pytest.raises(AssertionError):
        MR.build_s2_phases(2)


def test_s3_dry_run_is_read_by_references(tmp_path, cal_path, short_motion):
    (path,) = MR.main(["s3", "--site", "s1", "--rate", "20", "--breaths", "2", "--calibration", cal_path,
                       "--channels", "16", "--out-dir", str(tmp_path)])
    assert os.path.basename(path).startswith("s3_s1_resp-r1-") and "_raw_20hz_" in path
    run = RF.load_reference_run(path)
    assert run["phase"] == "test" and run["still_phase"] == "reference"
    assert run["wfs"].ndim == 3 and len(run["wfs"]) == len(run["t_s"]) > 50
    assert run["still_wfs"] is not None and len(run["still_wfs"]) >= 10
    with runfile.RunFile(path) as rf:
        assert rf.params["s3"]["breaths"] == 2 and rf.phase("test").trajectory_meta["breath_variation"] is True
    clip = write_sidecar(str(tmp_path / "ge_s1"), os.path.basename(path), G.arm_run_breathing(path)["move_s"])
    with pytest.raises(ValueError, match="variation"):                     # an S3 file is refused as an S2 arm run
        TG.check_clips({"videos": [clip]})
