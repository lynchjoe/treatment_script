"""hw_oneshot.py: the cold one-shot probe, its verdicts, its record and treat.py's cavitate gate."""

import datetime
import json
import os

import numpy as np
import pytest

import fire_clouds
import hw_oneshot as HO
import treat
from common import array_io, config as C, runfile, session

EX = np.arange(33)                                                     # receive boards
N_B = 34


def run(n_iter=5, **kw):
    c = HO.ProbeController(EX)
    HO.emulate(c, N_B, n_iter, **kw)
    return HO.classify(c.ops, EX, n_iter)


def test_program_never_transmits_and_clears_between_the_two_reads():
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    t = fire_clouds.DryTransducer()
    HO.build_probe_program(t, "p", 3)
    calls = [(d, n, k) for d, n, _, k in t.calls]
    assert not any(n == "fireAt" for _, n, _ in calls)
    syncs = [k for _, n, k in calls if n == "beginSyncCmd"]
    assert [s["name"] for s in syncs] == ["p__arm", "p__ctrl_set", "p__ctrl_unset", "p__clear", "p__set", "p__cleared"]
    assert [s.get("clear_user_flag_after") for s in syncs] == [None] * 3 + [USER_FLAG_DEMO_BASE + C.MREF_FIRE_FLAG] + [None] * 2
    assert all(s["allow_bg_rcv_ops"] == 0 for s in syncs)
    tags = [k["host_data_ops"] for _, n, k in calls if n == "beginDataAcq"]
    assert tags == [HO.TAGS[k] for k in ("arm", "ctrl_set", "ctrl_unset", "set", "cleared")]
    conds = [n for _, n, _ in calls if n in ("beginIf", "beginElse")]
    assert conds == ["beginIf", "beginElse", "beginIf", "beginElse"]
    assert [k["endVal"] for _, n, k in calls if n == "startLoop"] == [3]


def test_verdicts():
    assert run()["verdict"] == "confirmed"
    old = run(clears=False)                                            # older client ignores the field
    assert old["verdict"] == "not_supported" and old["boards_set"] == EX.tolist()
    mixed = run(clears=[b != 5 for b in range(N_B)])                   # one board on an old build
    assert mixed["verdict"] == "not_supported" and mixed["boards_set"] == [5]
    assert run(sets_on_resume=False)["verdict"] == "inconclusive"     # the set never landed
    c = HO.ProbeController(EX)
    HO.emulate(c, N_B, 5)
    assert HO.classify(c.ops[:-1], EX, 5)["verdict"] == "inconclusive"   # a result short
    c.ops[4] = c.ops[4].copy()
    c.ops[4][7] = -1
    assert HO.classify(c.ops, EX, 5)["verdict"] == "inconclusive"     # a board missed a result


def test_controller_stamps():
    c = HO.ProbeController(EX)
    z = np.zeros((N_B, 10), np.float32)
    for tag, want in (("arm", 1), ("ctrl_set", 1), ("cleared", 0), ("set", 0)):
        assert c.on_result(0.0, 0, z, np.full(N_B, HO.TAGS[tag])).value == want


def test_recorder_hands_board_tags_to_on_result():
    from tests.test_treat import StubDataProc, StubHeader
    r = array_io._make_recorder_class()()
    c = HO.ProbeController(EX)
    r.reset(np.arange(4), controller=c)
    hs = [None] * N_B
    for b in EX:
        hs[b] = StubHeader(np.zeros(10), op=HO.TAGS["arm"])
    r.dataProc = StubDataProc(hs)
    r.onDataProcRes()
    assert c.ops[0][0] == HO.TAGS["arm"] and c.ops[0][33] == -1
    assert r.dataProc.feedback.calls == [("flag", C.MREF_FIRE_FLAG, 1, True)]


@pytest.mark.parametrize("mode,verdict", [("clears", "confirmed"), ("ignores-clear", "not_supported")])
def test_dry_main_writes_a_record(tmp_path, mode, verdict):
    p = HO.main(["--emulate", mode, "--n-iter", "4", "--out-dir", str(tmp_path)])
    rec = json.load(open(p))
    assert rec["verdict"] == verdict and rec["array"] is False and rec["out_dir"] == str(tmp_path)
    assert HO.probe_status([str(tmp_path)], C.BOARDS)["confirmed"] is False      # emulated never vouches


def _record(d, **over):
    rec = {"array": True, "date": datetime.date.today().isoformat(), "boards": [int(b) for b in C.BOARDS],
           "sukesChip": runfile.histotripsy_git(), "confirmed": True, "verdict": "confirmed", **over}
    p = os.path.join(d, f"hw_oneshot_{len(os.listdir(d))}.json")
    json.dump(rec, open(p, "w"))
    return p


@pytest.mark.parametrize("over,ok", [({}, True), ({"date": "2026-01-01"}, False), ({"boards": [0, 1]}, False),
                                     ({"sukesChip": {"commit": "x"}}, False),
                                     ({"confirmed": False, "verdict": "not_supported"}, False)])
def test_probe_status(tmp_path, over, ok):
    p = _record(str(tmp_path), **over)
    st = HO.probe_status([str(tmp_path)], C.BOARDS)
    assert st["confirmed"] is ok and st["path"] == p
    assert HO.probe_status([str(tmp_path / "none")], C.BOARDS)["confirmed"] is False


@pytest.mark.parametrize("confirmed", [False, True])
def test_treat_cavitate_gate(monkeypatch, cal_path, tmp_path, capsys, confirmed):
    from common import mref
    monkeypatch.setitem(treat.PARAM_SETS, "cavitate", dict(treat.PARAM_SETS["cavitate"], chosen=True))
    monkeypatch.setattr(mref, "one_shot_supported", lambda: True)
    monkeypatch.setattr(HO, "probe_status", lambda *a: {"confirmed": confirmed, "path": "p", "reason": "stale"})
    args = ["--calibration", cal_path, "--refs", str(tmp_path / "missing.npz"), "--arm", "none", "--variant",
            "offset", "--params", "cavitate", "--array", "--out-dir", str(tmp_path)]
    if confirmed:
        with pytest.raises(FileNotFoundError):                         # past the gate, at the references
            treat.main(args)
    else:
        with pytest.raises(SystemExit):
            treat.main(args)
        assert "hw_oneshot" in capsys.readouterr().err


def test_boards_confirmed_reaches_the_flags():
    i3 = treat.check_refs({"wf": np.zeros((3, 4, array_io.interrogation_event().n_samples), np.int16),
                           "threshold": np.ones(3), "is_rest": np.arange(3) == 0, "phase": np.r_[np.nan, 0.3, 0.6],
                           "target_A_m": np.zeros((3, 3)), "element": np.arange(4),
                           "events_json": array_io.events_to_json([array_io.interrogation_event()])})
    for v in (False, True):
        _, params, _ = treat.build_phases(i3, "none", "offset", treat.PARAM_SETS["no_cavitate"], np.array([0]),
                                          breaths=1, boards_confirmed=v)
        assert params["flags"]["one_shot_boards_confirmed"] is v


# ---- item 2: no VPETS_SETTINGS -> explicit absolute --out-dir ---------------------------------
def test_out_dir_required_without_settings(monkeypatch, tmp_path, cal_path):
    import fire_clouds as FC
    import hw_refs
    monkeypatch.delenv("VPETS_SETTINGS", raising=False)
    assert session.out_dir_error(str(tmp_path)) is None
    assert "VPETS_SETTINGS" in session.out_dir_error(None) and session.out_dir_error("rel/dir")
    for main, argv in ((HO.main, []), (hw_refs.main, ["--k", "3", "--channels", "16"]),
                       (FC.main, ["--params", "no_cavitate", "--yes"]),
                       (treat.main, ["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant",
                                     "offset", "--params", "no_cavitate", "--channels", "16"])):
        with pytest.raises(SystemExit):
            main(argv)
        with pytest.raises(SystemExit):
            main(argv + ["--out-dir", "relative/dir"])
    treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "offset",
                "--params", "no_cavitate", "--channels", "16", "--plan"])           # writes nothing: exempt
    monkeypatch.setenv("VPETS_SETTINGS", str(tmp_path / "s.json"))
    assert session.out_dir_error(None) is None
