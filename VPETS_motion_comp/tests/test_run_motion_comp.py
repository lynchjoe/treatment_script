"""run_motion_comp.py: every RUNS entry builds a command its child's own argparse accepts, the device
flags follow the SETTINGS (an arm-only or no-array entry never gets array or supply flags), later
stages find earlier outputs by name, and a dry dispatch through child processes. Nothing touches a
device: the children are stopped right after parsing, or run dry."""

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys

import pytest

import fire_clouds
import ge_capture
import hw_ge
import hw_loop
import hw_oneshot
import hw_refs
import motion_runs
import readout
import references
import registration
import run_motion_comp as RM
import targets
import treat

MAINS = {"motion_runs.py": motion_runs.main, "treat.py": treat.main, "hw_loop.py": hw_loop.main,
         "hw_refs.py": hw_refs.main, "hw_oneshot.py": hw_oneshot.main, "hw_ge.py": hw_ge.main, "fire_clouds.py": fire_clouds.main,
         "ge_capture.py": ge_capture.main, "registration.py": registration.main, "targets.py": targets.main,
         "references.py": references.main, "readout.py": readout.main}


class Parsed(Exception):
    def __init__(self, ns):
        self.ns = ns


def parse_child(cmd: list, monkeypatch) -> argparse.Namespace:
    """Run the child's main on its argv with parse_args stopped right after a successful parse."""
    orig = argparse.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):
        ns = orig(self, args, namespace)
        raise Parsed(ns)
    with monkeypatch.context() as m:
        m.setattr(argparse.ArgumentParser, "parse_args", stop)
        with pytest.raises(Parsed) as exc:
            MAINS[os.path.basename(cmd[1])](cmd[2:])
    return exc.value.ns


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A save root with today's folder holding stand-ins of every earlier output (names only)."""
    day = tmp_path / datetime.datetime.now().strftime("%d%b%y")
    day.mkdir()
    for n in ("registration_101010.json", "s1_targets.json", "s3_s1_resp-r1-abcd1234_raw_100hz_101010.h5",
              "treat_s1_none_offset_no_cavitate_101010.h5", "treat_s2_gated_offset_no_cavitate_101010.h5",
              "treat_s3_comp_offset_no_cavitate_101010.h5"):
        (day / n).write_text("")
    for n, params in (("clouds_090000.json", "no_cavitate"), ("clouds_100000.json", RM.CLOUD_PARAMS)):
        (day / n).write_text(json.dumps({"params": params, "clouds": []}))
    photos = tmp_path / "photos"
    photos.mkdir()
    for k in range(3):
        (photos / f"p{k}.jpg").write_text("")
    for k, v in {"SITES": {"s1": "none", "s2": "gated", "s3": "comp"},
                 "TARGET_CSV": {"s1": "/x/s1.csv"}, "SECTION_PHOTOS": {"s1": str(photos / "*.jpg")},
                 "SECTION_MM_PER_PX": 0.05, "SECTION_SPACING_MM": 2.0, "SECTION_FIDUCIAL": {"s1": 1},
                 "SECTION_CUT_AXIS": "-y", "SECTION_IMAGE_RIGHT": "+x", "SECTION_IMAGE_DOWN": "+z",
                 "CALIBRATION_FILES": {"s1": "/cal/s1.json", "s2": None, "s3": None}}.items():
        monkeypatch.setattr(RM, k, v)
    return str(tmp_path)


@pytest.fixture
def bench(monkeypatch):
    """Real arm, array, supply and GE requested in the master (nothing is connected: children stop at parse)."""
    for k, v in {"REAL_ARM": True, "REAL_ARRAY": True, "USE_POWER_SUPPLY": True, "REAL_GE": True,
                 "PS_VOLTAGE": 60, "PS_CURRENT": 5}.items():
        monkeypatch.setattr(RM, k, v)


def entries():
    return [RM.hw_ge(), RM.hw_refs(4), RM.hw_oneshot(), RM.hw_loop("offset", "s1"), RM.fire_clouds("cavitate"),
            RM.ge_stills("clouds", "c0", "xp", position="clouds", second_terminal=True), RM.registration(), RM.ge_clips("s1"),
            *RM.s2_arm("s1"), RM.targets("s1"), RM.s3_run("s1"), RM.references("s1"), RM.treat("s1"),
            RM.treat("s2", variant="partition"), RM.ge_stills("s1-post", position="s1"), RM.readout_bmode("s1"),
            RM.readout_section("s1"), RM.readout_summary()]


def test_every_entry_parses_with_bench_flags(root, bench, monkeypatch):
    day = os.path.join(root, datetime.datetime.now().strftime("%d%b%y"))
    seen = {}
    for e in entries():
        cmd = RM.command(e, root)
        ns = parse_child(cmd, monkeypatch)
        seen.setdefault(e.kind, []).append((e, cmd, ns))
    for e, cmd, ns in seen["motion"]:
        if ns.stage == "s2":                                     # arm only: never array or supply flags
            assert not ns.array and not ns.power_supply and ns.rate is None and ns.robot_host == RM.ROBOT_HOST
        else:
            assert ns.array and ns.power_supply and ns.ps_voltage == 60 and ns.rate == RM.S3_RATE_HZ
            assert e.raw_bytes > 0
        assert ns.calibration == "/cal/s1.json" and ns.out_dir == day and ns.site == "s1"
    assert len(seen["motion"]) == len(RM.S2_ANGLES_DEG) + 1
    assert [ns.angle for e, _, ns in seen["motion"] if ns.stage == "s2"] == list(RM.S2_ANGLES_DEG)
    for e, cmd, ns in seen["treat"]:
        assert ns.array and ns.power_supply and ns.out_dir == day and ns.refs.endswith(".npz") and ns.fake_refs is None
    (_, _, ns), = seen["hw_refs"]
    assert ns.array and not ns.power_supply and ns.channels is None          # never --power-supply
    (_, _, ns), = seen["hw_oneshot"]
    assert ns.array and ns.out_dir == os.path.join(root, "checkout", os.path.basename(day))   # where treat looks
    (_, _, ns), = seen["hw_loop"]
    assert ns.refs and ns.robot_host == RM.ROBOT_HOST and ns.array
    (_, _, ns), = seen["fire_clouds"]
    assert ns.array and ns.power_supply and not ns.yes
    for e, cmd, ns in seen["ge"]:
        assert ns.host == RM.GE_HOST and not ns.synthetic and ns.out_dir == os.path.join(day, f"ge_{ns.name}")
    assert [e.second_terminal for e, _, _ in seen["ge"]] == [True, True, False]
    (_, _, ns), = seen["hw_ge"]
    assert not ns.synthetic and ns.out_dir.startswith(os.path.join(root, "checkout"))
    (_, _, ns), = seen["registration"]
    assert [c.split("=")[0] for c in ns.cloud] == list(RM.CLOUD_TAGS) and ns.fit == RM.REG_FIT
    assert ns.clouds_json.endswith("clouds_100000.json")                    # the CLOUD_PARAMS fire, not the cold check
    (_, _, ns), = seen["targets"]
    assert ns.registration.endswith("registration_101010.json") and ns.csv == ["/x/s1.csv"]   # --csv repeatable
    (_, _, ns), = seen["references"]
    assert ns.run.endswith("_raw_100hz_101010.h5") and ns.targets.endswith("s1_targets.json") and ns.k == RM.REF_K
    (_, _, ns), = seen["readout_bmode"]
    assert ns.stills == os.path.join(day, "ge_s1-post")
    (_, _, ns), = seen["readout_section"]
    assert ns.cut_axis == "-y" and len(ns.photos) == 3 and ns.fiducial_section == 1
    (_, _, ns), = seen["readout_summary"]
    assert [a[:2] for a in ns.arm] == [["none", "s1"], ["gated", "s2"], ["comp", "s3"]]
    ns = parse_child(RM.command(RM.readout_summary({"s1": ["/r/a.h5", "/r/b.h5"]}), root), monkeypatch)
    assert ns.arm[0] == ["none", "s1", "/r/a.h5", "/r/b.h5"]                # a resumed chain, in order


def test_dry_flags(root, monkeypatch):
    """All device constants False: fakes everywhere, no hardware flag anywhere."""
    for e in entries():
        cmd = RM.command(e, root)
        assert not {"--array", "--power-supply", "--robot-host", "--host"} & set(cmd), e.label
        ns = parse_child(cmd, monkeypatch)
        if e.kind in ("ge", "hw_ge"):
            assert ns.synthetic
        if e.kind == "fire_clouds":
            assert ns.yes
    cmd = RM.command(RM.treat("s3"), root)                           # no I3 file yet: synthetic references
    assert "--fake-refs" in cmd and "--refs" not in cmd
    cmd = RM.command(RM.hw_loop("offset", "s1", fake_k=3), root)
    assert cmd[cmd.index("--fake-refs") + 1] == "3"


def parse_calibrate(cmd: list) -> dict:
    """Parse a calibrate command with session_calibration's own argparse, in a child process (its
    imports stay out of this one); parse_args is stopped right after a successful parse."""
    code = ("import argparse, json, sys\n"
            f"sys.path.insert(0, {RM.VPETS_DIR!r})\n"
            "orig = argparse.ArgumentParser.parse_args\n"
            "def stop(self, args=None, namespace=None):\n"
            "    print('NS=' + json.dumps(vars(orig(self, args, namespace)))); sys.exit(0)\n"
            "argparse.ArgumentParser.parse_args = stop\n"
            "import session_calibration\n"
            f"session_calibration.main({cmd[2:]!r})\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=RM.VPETS_DIR, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    line, = [ln for ln in r.stdout.splitlines() if ln.startswith("NS=")]
    return json.loads(line[3:])


def test_calibrate_parses_with_session_calibration(root, monkeypatch):
    cal = RM.command(RM.calibrate("s2"), root)
    assert cal[1] == RM.CALIBRATION_SCRIPT and os.path.exists(RM.CALIBRATION_SCRIPT)
    ns = parse_calibrate(cal)
    assert ns["dry_run"] and ns["robot_host"] is None and not ns["overwrite"]
    assert ns["out"].endswith(f"calibration_s2_{RM._today()}.json")
    monkeypatch.setattr(RM, "REAL_ARM", True)
    monkeypatch.setattr(RM, "CAL_OFFSET_MM", (0.0, 0.0, 120.0))
    ns = parse_calibrate(RM.command(RM.calibrate("s2"), root))
    assert not ns["dry_run"] and ns["robot_host"] == RM.ROBOT_HOST and not ns["overwrite"]


def test_s2_refuses_supply_flags_through_master(root, cal_path, monkeypatch):
    """Supply or synthetic-array flags appended to the master's S2 command are refused by motion_runs."""
    monkeypatch.setattr(RM, "CALIBRATION_FILES", {"s1": cal_path, "s2": None, "s3": None})
    cmd = RM.command(RM.s2_arm("s1")[0], root)
    for extra in (["--power-supply"], ["--power-supply", "--ps-voltage", "60", "--ps-current", "5"],
                  ["--array"], ["--channels", "16"], ["--seed", "1"]):
        with pytest.raises(SystemExit) as exc:
            motion_runs.main([*cmd[2:], *extra])
        assert exc.value.code not in (0, None), extra


def test_summary_discovery_matches_variant_and_param_set(root, monkeypatch):
    """Today's folder holds only *_offset_no_cavitate_* treat files: a cavitate summary finds none."""
    monkeypatch.setattr(RM, "PARAM_SET", "cavitate")
    with pytest.raises(SystemExit, match="0 files match"):
        RM.command(RM.readout_summary(), root)
    monkeypatch.setattr(RM, "PARAM_SET", "no_cavitate")
    monkeypatch.setattr(RM, "VARIANT", "partition")
    with pytest.raises(SystemExit, match="0 files match"):
        RM.command(RM.readout_summary(), root)


def test_ambiguous_or_missing_inputs_stop(root, monkeypatch):
    day = os.path.join(root, datetime.datetime.now().strftime("%d%b%y"))
    open(os.path.join(day, "registration_111111.json"), "w").close()
    with pytest.raises(SystemExit, match="2 files match"):
        RM.command(RM.targets("s1"), root)
    with pytest.raises(SystemExit, match="does not exist"):
        RM.command(RM.references("s2", run="/x/run.h5"), root)       # no s2_targets.json
    with pytest.raises(SystemExit, match="0 files match"):
        RM.command(RM.references("s3"), root)
    with pytest.raises(SystemExit):
        RM.hw_loop("offset", "nosite")
    monkeypatch.setattr(RM, "REAL_ARRAY", True)
    cmd = RM.command(RM.hw_loop("offset", "s1", fake_k=3), root)       # cold array: allowed
    assert "--array" in cmd and "--fake-refs" in cmd and "--power-supply" not in cmd
    monkeypatch.setattr(RM, "USE_POWER_SUPPLY", True)
    with pytest.raises(SystemExit, match="only cold"):
        RM.command(RM.hw_loop("offset", "s1", fake_k=3), root)
    monkeypatch.setattr(RM, "USE_POWER_SUPPLY", False)
    monkeypatch.setattr(RM, "SAVE_ROOT", "PLACEHOLDER")
    with pytest.raises(SystemExit, match="SAVE_ROOT"):
        RM.main([], ask=lambda _: "q", runs=[])


def test_settings_file_and_print(root, monkeypatch, capsys):
    vals = RM.user_settings()
    assert set(vals) == {"RX_START_S", "RX_DURATION_S", "RX_FS_HZ", "INTERROG_CT_S", "INTERROG_GAIN_DB",
                         "BOARD_FILL_FRACTION", "START_LATENCY_S", "RESULT_LATENCY_S", "BULK_RATE_BYTES_S"}
    e = RM.fire_clouds("no_cavitate")
    a = RM.write_settings(e, root, vals)
    assert json.load(open(a))["settings"]["SAVE_DIR"] == root and "master_confirmed" not in json.load(open(a))

    class Frozen(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.datetime(2026, 1, 2, 3, 4, 5)
    monkeypatch.setattr(RM.datetime, "datetime", Frozen)
    b = RM.write_settings(e, root, vals, {"position": "clouds"})
    with open(b) as fh:
        first = fh.read()
    with pytest.raises(FileExistsError):                             # mode "x": an existing file is never replaced
        RM.write_settings(e, root, vals)
    with open(b) as fh:
        assert fh.read() == first
    assert json.loads(first)["master_confirmed"] == {"position": "clouds"}
    RM.print_settings()
    assert "RX_START_S" in capsys.readouterr().out


def test_dry_dispatch_through_children(root, fake_cal, tmp_path, monkeypatch, capsys):
    """The master in a dry run: fire_clouds runs as a child (fake Transducer), an S2 arm run prints its
    plan and is skipped, a second-terminal entry is printed only, and a missing input stops the queue."""
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(fake_cal))
    monkeypatch.setattr(RM, "CALIBRATION_FILES", {"s1": str(cal), "s2": None, "s3": None})
    answers = iter(["clouds", "go", "s", ""])
    runs = [RM.fire_clouds("no_cavitate"), RM.s2_arm("s1")[0], RM.ge_clips("s1"), RM.references("s3")]
    rc = RM.main(["--save-root", root], ask=lambda _: next(answers), runs=runs)
    out = capsys.readouterr().out
    day = os.path.join(root, datetime.datetime.now().strftime("%d%b%y"))
    assert rc == 1 and "references s3" in out and "queue stopped" in out
    assert "DRY RUN" in out and "SECOND TERMINAL" in out and "--synthetic" in out
    assert "ARM POSITION REQUIRED" in out
    assert len([f for f in os.listdir(day) if f.startswith("clouds_")]) == 3                 # 2 stand-ins + this run
    assert not [f for f in os.listdir(day) if f.startswith("s2_")]          # skipped
    sets = sorted(glob.glob(os.path.join(root, "**", "settings_*.json"), recursive=True))
    assert len(sets) == 2                                            # fire_clouds and the clips terminal, not the skipped s2
    confirmed = [json.load(open(f)).get("master_confirmed") for f in sets]
    assert sum(c is not None and c["position"] == "clouds" for c in confirmed) == 1


def test_unconfirmed_position_stops_queue(root, monkeypatch, capsys):
    """Anything but the position's name typed at the prompt stops the queue before a settings file or a child."""
    answers = iter(["s1"])
    rc = RM.main(["--save-root", root], ask=lambda _: next(answers),
                 runs=[RM.ge_stills("s1-post", position="s2"), RM.fire_clouds("no_cavitate")])
    out = capsys.readouterr().out
    assert rc == 1 and "not confirmed" in out and "queue stopped" in out
    assert not glob.glob(os.path.join(root, "**", "settings_*.json"), recursive=True)


def test_clouds_file_choice(root, monkeypatch):
    day = os.path.join(root, datetime.datetime.now().strftime("%d%b%y"))
    with open(os.path.join(day, "clouds_110000.json"), "w") as fh:
        json.dump({"params": RM.CLOUD_PARAMS, "clouds": []}, fh)
    with pytest.raises(SystemExit, match="2 clouds"):
        RM.command(RM.registration(), root)
    monkeypatch.setattr(RM, "CLOUDS_FILE", "/x/clouds.json")
    cmd = RM.command(RM.registration(), root)
    assert cmd[cmd.index("--clouds-json") + 1] == "/x/clouds.json"


def test_session_day_kept_past_midnight(root, monkeypatch):
    """main fixes the day; a later date does not move the session's folder, lookups or calibration name."""
    monkeypatch.setattr(RM, "_SESSION_DAY", None)
    start = datetime.datetime.now().strftime("%d%b%y")
    assert RM.main(["--save-root", root], ask=lambda _: "q", runs=[]) == 0
    real = datetime.datetime

    class NextDay(real):
        @classmethod
        def now(cls, tz=None):
            return real.now(tz) + datetime.timedelta(days=1)
    monkeypatch.setattr(RM.datetime, "datetime", NextDay)
    assert RM._today() == start and RM.day_dir(root) == os.path.join(root, start)
    assert RM.calibration_path(root, "s2").endswith(f"calibration_s2_{start}.json")
    cmd = RM.command(RM.targets("s1"), root)
    assert cmd[cmd.index("--out-dir") + 1] == os.path.join(root, start)


def test_treat_out_dir_is_where_the_summary_looks(root, monkeypatch):
    """treat.py writes into --out-dir as given; readout_summary globs that same folder for its file."""
    cmd = RM.command(RM.treat("s1"), root)
    out = cmd[cmd.index("--out-dir") + 1]
    looked = []
    real_one = RM._one
    monkeypatch.setattr(RM, "_one", lambda pattern, what: (looked.append(os.path.dirname(pattern)),
                                                           real_one(pattern, what))[1])
    RM.command(RM.readout_summary(), root)
    assert out == RM.day_dir(root) and set(looked) == {out}
    for e in (RM.hw_loop("offset", "s1"), RM.hw_refs(4)):                 # bench checks: checkout/<day>, as given
        c = RM.command(e, root)
        assert c[c.index("--out-dir") + 1] == os.path.join(root, "checkout", RM._today())


def test_ge_processing_reaches_every_ge_child(monkeypatch):
    """GE_PROCESSING is passed to hw_ge and ge_capture, so a blank Linux cartesian stream is fixed in one place."""
    assert RM._ge_flags()[-2:] == ["--processing", "cartesian"]
    monkeypatch.setattr(RM, "GE_PROCESSING", "rendered")
    assert RM._ge_flags()[-2:] == ["--processing", "rendered"]
