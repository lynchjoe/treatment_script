"""treat.py and its board side (common/mref.py): decision, dose, stamps, program, synthetic runs.
Also the hardware-test scripts' dry runs (hw_refs.py, hw_loop.py). Nothing touches a device."""

import numpy as np
import pytest

import breathing as BR
import fire_clouds
import hw_loop
import hw_refs
import steering
import treat
from common import array_io, config as C, mref, runfile

N_BOARDS = 34
EXPECTED = np.array([1, 2])
THR = np.array([10.0, 100.0, 100.0])                                       # counts^2


_PULSE = iter(range(1, 10 ** 9))


def board_vals(d):
    """Per-board f[] whose sum over EXPECTED is d (K,); f[9] differs per call, as noise makes two
    real pulses differ (the controller flags bitwise repeats as duplicated results)."""
    bv = np.full((N_BOARDS, 10), np.nan, np.float32)
    bv[EXPECTED] = 0
    bv[1, 9] = next(_PULSE)
    bv[1, :len(d)] = np.asarray(d) / 2
    bv[2, :len(d)] = np.asarray(d) / 2
    return bv


def layout(variant="partition", n=4):
    cube = np.zeros((n, 3)) + np.arange(n)[:, None] * 1e-4
    tg = np.array([[0, 0, 0], [0, 0.004, 0], [0, 0.008, 0]], float)
    return steering.layout(variant, tg, tg[0], cube)


def ctrl(arm, rule="table", ppl=2, variant="partition", n=4, **kw):
    return treat.Controller(arm, layout(variant, n), THR, ppl, EXPECTED, rule, **kw)


# ---- decision ----------------------------------------------------------------------------------
@pytest.mark.parametrize("arm,d,want,slot", [
    ("none", [500, 500, 500], True, 0),
    ("gated", [5, 50, 50], True, 0),
    ("gated", [50, 40, 90], False, -1),        # rest over its threshold
    ("gated", [9, 5, 90], False, -1),          # nearest is not rest
    ("comp", [5, 50, 50], True, 0),
    ("comp", [50, 40, 90], True, 1),           # table: nearest among those under
    ("comp", [500, 500, 500], False, -1),      # nothing under: withheld
])
def test_decide_table(arm, d, want, slot):
    w, s, _, _ = ctrl(arm).decide(np.array(d, float))
    assert (w, s) == (want, slot)


def test_rules_differ_when_nearest_is_over():
    d = np.array([15.0, 40.0, 500.0])                     # nearest 0 is over 10; 1 is under 100
    assert ctrl("comp", "table").decide(d)[:2] == (True, 1)
    assert ctrl("comp", "argmin").decide(d)[:2] == (False, -1)


def test_missing_board_withholds():
    c = ctrl("comp")
    bv = board_vals([1, 50, 50])
    bv[2, 0] = np.nan
    st = c.on_frame(0.0, 0, bv)
    assert st == mref.Stamp(C.MREF_FIRE_FLAG, 0) and not c.table()["valid"][0]


# ---- dose and end of run -----------------------------------------------------------------------
def test_dose_counter_and_stop_sequence():
    c = ctrl("none", ppl=2, n=3)
    stamps = [c.on_frame(0.01 * f, f, board_vals([1, 50, 50])) for f in range(9)]
    fires = [s.value == 1 and s.flag == C.MREF_FIRE_FLAG for s in stamps]
    assert fires[:6] == [True] * 6 and not any(fires[6:])
    assert c.done and c.f_done == 5 and np.all(c.counts == 2)
    assert stamps[6] == mref.STOP_STAMP                                  # RUN = 0 once
    assert all(s == mref.Stamp(C.MREF_FIRE_FLAG, 0) for s in stamps[7:])
    assert c.summary()["dose_complete"] and c.summary()["treatment_time_s"] == pytest.approx(0.05)
    tb = c.table()
    assert np.array_equal(tb["loc"], np.arange(9) % 3) and tb["count"][5] == 2


def test_withheld_frames_do_not_count():
    c = ctrl("gated", ppl=1, n=2)
    c.on_frame(0.00, 0, board_vals([50, 40, 90]))                           # withheld at loc 0
    c.on_frame(0.01, 1, board_vals([1, 40, 90]))                            # fires loc 1
    c.on_frame(0.02, 2, board_vals([1, 40, 90]))                            # fires loc 0
    assert list(c.counts) == [1, 1] and c.done and c.n_fired == 2


def test_partition_and_offset_stamps():
    c = ctrl("comp", variant="partition")
    assert c.on_frame(0, 0, board_vals([50, 40, 90])) == mref.Stamp(C.MREF_FIRE_FLAG, 1, 1, None)
    c = ctrl("comp", variant="offset")
    st = c.on_frame(0, 0, board_vals([50, 90, 40]))
    assert st.partition is None and np.allclose(st.offset_mm, (0, 8, 0))


def test_gap_stops_run_and_stop_after_done_is_ignored():
    c = ctrl("none", ppl=100, max_gap_s=0.1)
    c.on_frame(0.0, 0, board_vals([1, 1, 1]))
    assert c.on_frame(0.5, 1, board_vals([1, 1, 1])) == mref.STOP_STAMP
    assert "replayed resume" in c.summary()["stop_reason"]
    tb = c.table()
    assert list(tb["suspect"]) == [True, True] and list(tb["fault"]) == [False, True]
    c.on_frame(0.6, 2, board_vals([1, 1, 1]))
    c.on_frame(0.7, 3, board_vals([1, 1, 1]))
    assert list(c.table()["suspect"]) == [True, True, True, False]
    e = ctrl("none", ppl=100, max_gap_s=0.1)
    e.on_frame(0.0, 0, board_vals([1, 1, 1]))
    assert "retro_suspect" not in e.rows_since(0)
    e.on_frame(0.5, 1, board_vals([1, 1, 1]))                                   # row 0 already streamed
    chunk = e.rows_since(1)
    assert list(chunk["retro_suspect"]) == [0] and list(chunk["frame"]) == [1]
    assert e.rows_since(2) is None                                              # reported once
    d = ctrl("none", ppl=1, n=1)
    d.on_frame(0.0, 0, board_vals([1, 1, 1]))
    d.request_stop("arm path ended")
    assert d.summary()["stop_reason"] == "dose complete"


class RecordingFeedback:
    def __init__(self):
        self.calls = []

    def setUserFlagOnResume(self, flag_num, value, *, is_demo_flag=False):
        self.calls.append(("flag", flag_num, value, is_demo_flag))

    def steerToPartition(self, idx):
        self.calls.append(("partition", idx))

    def offsetSteering(self, *, dx=0.0, dy=0.0, dz=0.0):
        self.calls.append(("offset", dx, dy, dz))


def test_stamp_apply():
    fb = RecordingFeedback()
    mref.Stamp(C.MREF_FIRE_FLAG, 1, partition=2).apply(fb)
    mref.Stamp(C.MREF_FIRE_FLAG, 1, offset_mm=(1, 2, 3)).apply(fb)
    mref.STOP_STAMP.apply(fb)
    assert fb.calls == [("flag", C.MREF_FIRE_FLAG, 1, True), ("partition", 2), ("flag", C.MREF_FIRE_FLAG, 1, True),
                        ("offset", 1.0, 2.0, 3.0), ("flag", C.MREF_RUN_FLAG, 0, True)]


# ---- the board program -------------------------------------------------------------------------
def program(variant, n=4, lpp="auto"):
    lay = layout(variant, n)
    fb = treat.frame_budget({"frame_prf_hz": 100.0})
    return mref.TreatProgram(array_io.interrogation_event(), lay.n_locs, fb["frame_period_s"], fb["treat_slot_s"], 0.2e-6,
                             tuple(range(C.N_ELEMENTS)), variant == "offset", None,
                             locs_per_partition=(lay.n_locs if variant == "partition" else None) if lpp == "auto" else lpp,
                             rtt_budget_s=fb["rtt_budget_s"])


@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_treat_program_structure(variant):
    t = fire_clouds.DryTransducer()
    mref.build_treat_program(t, "tp", program(variant), 10)
    calls = [(d, n, k) for d, n, _, k in t.calls]
    loops = [(d, k["name"], k.get("endVal")) for d, n, k in calls if n in ("startLoop", "beginWhileLoop")]
    assert loops == [(0, "tp", 1), (1, "tp_passes", None), (2, "s_loop", 4)]
    syncs = [k for d, n, k in calls if n == "beginSyncCmd"]
    assert [s["name"] for s in syncs] == ["tp__interrogation", "tp__treat", "tp__idle"]
    assert all(s["allow_bg_rcv_ops"] == 0 for s in syncs)
    acq = [k for d, n, k in calls if n == "beginDataAcq"]
    assert len(acq) == 1 and acq[0]["ch_data_ops"] == [3] and acq[0]["board_data_ops"] == [8]
    fires = [k for d, n, k in calls if n == "fireAt" and k.get("loc") == "s_loop"]
    assert len(fires) == 1 and fires[0]["ct"] == 0.2e-6
    assert fires[0].get("live_offset", False) == (variant == "offset")
    i_int = next(i for i, c in enumerate(calls) if c[1] == "beginSyncCmd")
    i_if = next(i for i, c in enumerate(calls) if c[1] == "beginIf")
    i_fire = next(i for i, c in enumerate(calls) if c[1] == "fireAt" and c[2].get("loc") == "s_loop")
    assert i_int < i_if < i_fire and calls[i_int][0] == calls[i_if][0] == 3      # both children of s_loop: interrogation every frame
    conds = [(d, n, k["name"]) for d, n, k in calls if n in ("beginIf", "beginElif", "beginElse")]
    assert conds == [(3, "beginIf", "tp_if_fire"), (3, "beginElse", "tp_else_idle")]   # exclusive: one-shot clears FIRE
    at = [a for d, n, a, k in t.calls if n == "at_sec"]
    ev = array_io.interrogation_event()
    assert at[0][0] == pytest.approx(ev.min_duration_s + treat.INTERROG_MARGIN_S)  # interrogation at its minimum
    assert at[-2][0] == at[-1][0] == pytest.approx(0.01 - at[0][0] - treat.FRAME_RTT_BUDGET_S)  # treat and idle: the rest
    assert at[-1][0] == pytest.approx(0.01 - 0.24e-3 - 3.6e-3)                    # 6.16 ms at 100 Hz


def test_end_val_must_equal_partition_length():
    with pytest.raises(ValueError, match="endVal"):
        program("partition", lpp=5).validate()
    with pytest.raises(ValueError, match="endVal"):
        mref.build_treat_program(fire_clouds.DryTransducer(), "tp", program("partition", lpp=5), 10)


# ---- I3 and the substitution ------------------------------------------------------------------
def fake_i3(K=3, ns=None):
    ev = array_io.interrogation_event()
    ns = ns or ev.n_samples
    rng = np.random.default_rng(0)
    return {"wf": rng.integers(-100, 100, (K, 4, ns)).astype(np.int16), "threshold": np.full(K, 1e6),
            "is_rest": np.arange(K) == 0, "phase": np.r_[np.nan, np.linspace(0.2, 0.8, K - 1)],
            "target_A_m": np.zeros((K, 3)), "element": np.arange(4), "events_json": array_io.events_to_json([ev])}


def test_check_refs():
    treat.check_refs(fake_i3())
    with pytest.raises(ValueError, match="K = 11"):
        treat.check_refs(fake_i3(11))
    bad = fake_i3()
    bad["is_rest"] = np.array([False, True, False])
    with pytest.raises(ValueError, match="slot 0"):
        treat.check_refs(bad)
    with pytest.raises(ValueError, match="samples"):
        treat.check_refs(fake_i3(ns=10))


def test_match_picks_nearest_and_refuses_far():
    refs = treat.check_refs(fake_i3())
    rng = np.random.default_rng(1)
    cap = rng.integers(-3000, 3000, (20,) + refs["wf"].shape[1:]).astype(np.int16)
    cap[7], cap[3], cap[12] = refs["wf"][0] + 1, refs["wf"][1], refs["wf"][2] - 1
    info = treat.make_match(refs)(cap, None, None, None)
    assert list(info["indices"]) == [7, 3, 12] and np.all(info["ratio"] < 1)
    cap[12] = 3000
    with pytest.raises(treat.ReferenceMatchError):
        treat.make_match(refs)(cap, None, None, None)


# ---- synthetic end to end ----------------------------------------------------------------------
@pytest.fixture
def small_run(monkeypatch):
    """Short path (within the fake envelope: the D10 extents are not), six locations, 3 per location."""
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.002, 0.006, 0.002))
    monkeypatch.setattr(BR, "RESP_PERIOD_S", 3.0)
    monkeypatch.setattr(treat, "CAPTURE_BREATHS", 1)
    monkeypatch.setattr(treat, "CAPTURE_PRF_HZ", 50.0)                   # dense enough for make_match's limit
    monkeypatch.setattr(treat, "SETTLE_S", 0.5)
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate",
                        dict(treat.PARAM_SETS["no_cavitate"], frame_prf_hz=10.0, pulses_per_loc=3))
    cube = steering.cube_locs()[:6]
    monkeypatch.setattr(steering, "cube_locs", lambda: cube)


def test_synthetic_cavitate_pressure_set(small_run, monkeypatch, cal_path, tmp_path):
    """The pressure set dry: the synthetic stand-in for the charge-time check lands in the run file's
    params (re-written after the prepares), and the program fires by pressure."""
    monkeypatch.setitem(treat.PARAM_SETS, "cavitate", dict(treat.PARAM_SETS["cavitate"], frame_prf_hz=10.0,
                                                           pulses_per_loc=3))
    path = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "partition",
                       "--params", "cavitate", "--channels", "16", "--breaths", "4", "--out-dir", str(tmp_path)])
    p = treat.json.loads(rf_params(path))
    assert p["treat_ct"]["ct_max_s"] == mref.SYN_CT_CHECK_S and "synthetic" in p["treat_ct"]["source"]
    assert p["params"]["treat_pressure_mpa"] == 35.0 and "treat_ct_s" not in p["params"]
    assert p["frame_budget"]["rtt_budget_s"] == treat.FRAME_RTT_BUDGET_S
    assert treat.summarize(path)["dose_complete"]


@pytest.mark.parametrize("arm,variant", [("none", "partition"), ("gated", "partition"), ("comp", "partition"),
                                         ("comp", "offset")])
def test_synthetic_arm(small_run, cal_path, tmp_path, arm, variant):
    path = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", arm, "--variant", variant,
                       "--params", "no_cavitate", "--channels", "16", "--breaths", "4", "--out-dir", str(tmp_path)])
    s = treat.summarize(path)
    assert s["dose_complete"] and s["count_min"] == s["count_max"] == 3 and not s["aborted"]
    with runfile.RunFile(path) as rf:
        ph = rf.phase("treat")
        fr, bf = ph.frames, ph.table("board_fires")
        cap = rf.phase("capture").table("mref_reference")
    fire = fr["fire"]
    assert np.array_equal(bf["frame"], fr["frame"][fire]) and np.array_equal(bf["loc"], fr["loc"][fire])
    assert np.array_equal(fr["loc"], fr["frame"] % 6)
    if variant == "partition":
        assert np.array_equal(bf["partition"], fr["slot"][fire])
    else:
        lay_off = np.asarray(treat.json.loads(rf_params(path))["steering"]["offsets_mm"])
        assert np.allclose(bf["offset_mm"], lay_off[fr["slot"][fire]])
    if arm == "gated":
        assert np.all(fr["selected"][fire] == 0)
    if arm == "none":
        assert np.all(fr["slot"][fire] == 0)
    assert len(cap["indices"]) == 3
    stop = np.flatnonzero(fr["flag"] == C.MREF_RUN_FLAG)
    assert len(stop) == 1 and not fire[stop[0]:].any()


def rf_params(path):
    with runfile.RunFile(path) as rf:
        return treat.json.dumps(treat.json.loads(rf.attrs["params"])[treat.EXPERIMENT])


def test_plan_prints_and_touches_nothing(cal_path, capsys):
    assert treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "gated", "--variant", "partition",
                       "--params", "cavitate", "--channels", "16", "--plan"]) is None
    out = capsys.readouterr().out
    assert "locations" in out and "param set chosen: True" in out and "35 MPa" in out


def test_placeholder_params_refused_on_array(cal_path, capsys):
    with pytest.raises(SystemExit):
        treat.main(["--calibration", cal_path, "--refs", "x.npz", "--arm", "none", "--variant", "partition",
                    "--params", "no_cavitate", "--array"])
    assert "PLACEHOLDER" in capsys.readouterr().err


def test_pressure_set_refused_without_supply_or_with_offset(monkeypatch, cal_path, capsys):
    """Refused at the argument gates, before the references are read or any device is touched."""
    monkeypatch.setattr(mref, "one_shot_supported", lambda: True)
    monkeypatch.setattr(treat.hw_oneshot, "probe_status", lambda *a: {"confirmed": True, "path": "p", "reason": ""})
    with pytest.raises(SystemExit):
        treat.main(["--calibration", cal_path, "--refs", "missing.npz", "--arm", "none", "--variant", "partition",
                    "--params", "cavitate", "--array"])
    assert "--power-supply" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "offset",
                    "--params", "cavitate", "--channels", "16", "--plan"])
    assert "partition" in capsys.readouterr().err


def test_param_set_amplitude_is_exactly_one():
    assert treat.treat_amplitude(treat.PARAM_SETS["cavitate"]) == {"treat_ct_s": None, "treat_pressure_mpa": 35.0}
    assert treat.treat_amplitude(treat.PARAM_SETS["no_cavitate"])["treat_pressure_mpa"] is None
    for bad in ({"treat_ct_s": 1e-6, "treat_pressure_mpa": 35.0}, {}):
        with pytest.raises(ValueError, match="exactly one"):
            treat.treat_amplitude(bad)
    prog = program("partition")
    prog.treat_pressure_mpa = 35.0
    with pytest.raises(ValueError, match="exactly one"):
        prog.validate()


class _CtStub:
    """preflightChargeTime's reply over a fixed per-row ct, recording the query (SC server/arrayServer.py)."""

    nEls = C.N_ELEMENTS

    def __init__(self, ct_s):
        self.ct_s, self.seen = np.asarray(ct_s, float), {}

    def preflightChargeTime(self, pressure, ps_voltage, elements=None, locs=None, search="all", verbose=True):
        self.seen = dict(pressure=pressure, ps_voltage=ps_voltage, elements=elements, locs=locs)
        return {"ct": np.resize(self.ct_s, len(locs))[None], "query_idx": np.arange(len(locs)),
                "ct_window": (0.12e-6, 3.01e-6), "ok": True}


def test_pressure_program_checks_every_row_then_fires_by_pressure(capsys):
    """build_phases' cavitate program: the preflight queries every partition x location row at the
    run's voltage, stores min / median / max in params, applies the house limits, and the build
    fires fireAt(pressure=) with no ct."""
    refs = treat.check_refs(fake_i3())
    refs["target_A_m"] = np.array([[0, 0, 0], [0, 1e-3, 0], [0, 2e-3, 0]], float)
    cube = steering.cube_locs()[:4]
    phases, params, _ = treat.build_phases(refs, "comp", "partition", treat.PARAM_SETS["cavitate"], EXPECTED,
                                           breaths=1, cube_m=cube, ps_voltage=65.0, one_shot=True, stamp=True)
    prog = phases[1].program
    assert prog.treat_ct_s is None and prog.treat_pressure_mpa == 35.0 and prog.ct_max_s is None
    with pytest.raises(ValueError, match="not checked"):
        mref.build_treat_program(fire_clouds.DryTransducer(), "tp", prog, 10)
    stub = _CtStub(np.linspace(1.1e-6, 1.5e-6, 12))
    prog.preflight(stub)
    assert np.allclose(stub.seen["locs"], steering.partition_locs(refs["target_A_m"], cube) * 1e3)   # K x N rows, mm
    assert stub.seen["ps_voltage"] == 65.0 and stub.seen["pressure"] == 35.0 and stub.seen["elements"] is None
    ct = params["treat_ct"]
    assert ct["ct_max_s"] == pytest.approx(1.5e-6) and ct["ct_min_s"] == pytest.approx(1.1e-6)
    assert len(ct["per_partition"]) == 3 and "median" in capsys.readouterr().out
    t = fire_clouds.DryTransducer()
    mref.build_treat_program(t, "tp", prog, 10)
    fires = [k for _, n, _, k in t.calls if n == "fireAt" and k.get("loc") == "s_loop"]
    assert len(fires) == 1 and fires[0]["pressure"] == 35.0 and "ct" not in fires[0]
    with pytest.raises(ValueError, match="allow-high-ct"):
        prog.preflight(_CtStub(np.full(12, 2.2e-6)))
    with pytest.raises(ValueError, match="voltage"):
        treat.build_phases(refs, "comp", "partition", treat.PARAM_SETS["cavitate"], EXPECTED, breaths=1,
                           cube_m=cube, one_shot=True, stamp=True)[0][1].program.preflight(stub)
    with pytest.raises(ValueError, match="partition"):
        treat.build_phases(refs, "comp", "offset", treat.PARAM_SETS["cavitate"], EXPECTED, breaths=1, cube_m=cube)

    class NoVoltage(fire_clouds.DryTransducer):
        pass
    nv = NoVoltage()
    nv.is_dry, nv.voltageSet = False, 0
    prog.preflight(stub)
    with pytest.raises(ValueError, match="setPowerSupplyVoltage"):
        mref.build_treat_program(nv, "tp", prog, 10)


def test_pressure_with_live_offset_refused():
    prog = program("offset")
    prog.treat_ct_s, prog.treat_pressure_mpa, prog.ct_max_s = None, 35.0, 1.3e-6
    with pytest.raises(ValueError, match="live offset"):
        prog.validate()


def test_treat_slot_must_hold_fire_readback_and_budget():
    """At 100 Hz the slot is 6.16 ms; a frame rate that leaves less than the fire + the client's
    inter-command budget is refused (frame_budget refuses no slot at all)."""
    fb = treat.frame_budget({"frame_prf_hz": 100.0})
    assert fb["treat_slot_s"] == pytest.approx(10e-3 - 0.24e-3 - 3.6e-3)
    assert fb["frame_period_s"] == pytest.approx(fb["interrog_slot_s"] + fb["rtt_budget_s"] + fb["treat_slot_s"])
    with pytest.raises(ValueError, match="no treatment slot"):
        treat.frame_budget({"frame_prf_hz": 300.0})
    prog = program("partition")
    ti = prog.interrog_slot_s
    for extra_s, ok in ((-1e-6, False), (1e-6, True)):
        prog.treat_slot_s = prog.treat_ct_s + mref.INTERCOMMAND_FIRE_S + extra_s
        prog.frame_period_s = ti + prog.rtt_budget_s + prog.treat_slot_s
        if ok:
            prog.validate()
        else:
            with pytest.raises(ValueError, match="inter-command"):
                prog.validate()


# ---- hardware-test scripts, dry ----------------------------------------------------------------
def test_hw_refs_dry(tmp_path):
    import json
    js = hw_refs.main(["--k", "4", "--channels", "16", "--n-capture", "30", "--n-check", "10", "--out-dir", str(tmp_path)])
    s = json.load(open(js))
    assert s["checks"]["pass"] and s["indices"][-1] == s["indices"][0]
    assert s["checks"]["recompute"] == hw_refs.RECOMPUTE_NOT_JUDGED and s["stage"] == "done" and s["aborted"] is None
    assert "check_wfs" not in np.load(s["npz"]).files


def test_check_program_requests_distances_only():
    """A realtime pulse returns distances or waveforms, never both (the board client exits on
    "raw_wf,ch_vals,board_val")."""
    t = fire_clouds.DryTransducer()
    mref.build_check_program(t, "chk", array_io.interrogation_event(), 50.0, 3)
    rdt = [k["return_data_type"] for _, n, _, k in t.calls if n == "beginDataAcq"]
    assert rdt and set(rdt) == {"ch_vals,board_val"}


def test_hw_refs_evaluate_flags_a_wrong_duplicate(channels_small):
    """Without check waveforms only the duplicate slot's pulse is checked: a wrong slot K-1 fails,
    a wrong distinct slot (1..K-2) passes, and recompute says it was not judged."""
    rng = np.random.default_rng(0)
    w = rng.integers(-500, 500, (5, len(channels_small), 64)).astype(np.int16)
    bv = mref.board_multi_norms(w, w[[0, 1, 2, 0]], channels_small)
    bv_bad_dup = mref.board_multi_norms(w, w[[0, 1, 2, 3]], channels_small)
    bv_bad_mid = mref.board_multi_norms(w, w[[0, 1, 3, 0]], channels_small)
    ok = hw_refs.evaluate(bv, channels_small, 4)
    assert ok["pass"] and ok["recompute"] == hw_refs.RECOMPUTE_NOT_JUDGED
    assert not hw_refs.evaluate(bv_bad_dup, channels_small, 4)["pass"]
    assert hw_refs.evaluate(bv_bad_mid, channels_small, 4)["pass"]          # not caught without waveforms


def test_exit_record_written_when_a_qt_slot_exits(tmp_path):
    """The Transducer's lost-link exit (sys.exit inside a PySide6 QTimer slot) skips the script's
    finally blocks but runs atexit: runfile.ExitRecord still writes the record, marked aborted."""
    import json
    import subprocess
    import sys
    out = tmp_path / "rec.json"
    code = f"""
import sys, time
sys.path.insert(0, {array_io.__file__.rsplit('/common/', 1)[0]!r})
from PySide6 import QtCore
from common import runfile
app = QtCore.QCoreApplication([])
rec = {{"aborted": None}}
record = runfile.ExitRecord({str(out)!r}, rec)
tm = QtCore.QTimer(); tm.setInterval(5); tm.timeout.connect(lambda: sys.exit(1)); tm.start()
try:
    t0 = time.time()
    while time.time() - t0 < 5:
        app.processEvents(QtCore.QEventLoop.AllEvents, 0)
        time.sleep(0.002)
finally:
    rec["finally_ran"] = True
    record.write()
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"})
    assert r.returncode == 1, r.stderr
    rec = json.load(open(out))
    assert rec["aborted"] == runfile.EXIT_ABORT_NOTE and "finally_ran" not in rec


def test_hw_loop_dry(small_run, monkeypatch, cal_path, tmp_path):
    from test_hw_loop import short_holds
    short_holds(monkeypatch)
    path = hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "partition", "--channels", "16",
                         "--out-dir", str(tmp_path)])
    r = hw_loop.analyse(path)
    assert r["frames"] > 0 and set(r["per_hold"]) == {0, 1, 2}
    for k in (1, 2):
        assert r["per_hold"][k]["frames"] > 0 and r["per_hold"][k]["steer_eq_k"] == r["per_hold"][k]["fired"] == 1.0


@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_steering_uploaded_and_partitioned_before_build(variant):
    """Backend order (sukesChip partitions): rows, then partitions, then any loop-steered command."""
    src = array_io.TransducerSource(array_io.load_channel_map(max_channels=16))
    src.t = t = fire_clouds.DryTransducer()
    lay = layout(variant)
    prog = program(variant)
    prog.upload = lambda tt: steering.upload(tt, lay)
    src.prepare("tp", [array_io.interrogation_event()], 100.0, 10, kind="comp", program=prog)
    names = [n for _, n, _, _ in t.calls]
    i_up, i_build = names.index("uploadSteeringLocs"), names.index("startLoop")
    if variant == "partition":
        i_part = names.index("setSteeringLocPartitionParams")
        assert i_up < i_part < i_build
        assert t.calls[i_part][3]["locs_per_partition"] == lay.n_locs
    else:
        assert names.index("setSteeringLocPartitionParams") < i_up < i_build
        assert names.count("setSteeringLocPartitionParams") == 1
        assert t.calls[names.index("setSteeringLocPartitionParams")][3] == {}           # the clear, no arguments


def test_hw_loop_gate_needs_chosen_only_with_supply(monkeypatch):
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate", dict(treat.PARAM_SETS["no_cavitate"], chosen=False))
    hw_loop.param_gate(False)                                                    # cold array: allowed
    with pytest.raises(ValueError):
        hw_loop.param_gate(True)


# ---- the real-array recorder with a stub Transducer side (no device) --------------------------
class StubFeedback(RecordingFeedback):
    def loadReferenceWaveform(self, slot, pulse, reclen, count):
        self.calls.append(("load", slot, pulse, reclen, count))


class StubHeader:
    def __init__(self, f, op=C.MREF_HOST_OP_FRAME):
        self.header_subcase = 1
        self.host_data_ops = op
        self.f = np.asarray(f, np.float32)


class StubDataProc:
    def __init__(self, headers=(), pls_n=0):
        self.feedback = StubFeedback()
        self.cliProcHeaders = list(headers)
        self.plsN = pls_n
        self.notified = []

    def _notifyBackend(self, msg):
        self.feedback.calls.append(("notify", int(msg.u8[0])))


def recorder():
    r = array_io._make_recorder_class()()
    return r


def test_identify_multi_loads_k_slots_in_order_then_one_resume():
    r = recorder()
    idx = np.array([7, 2, 9, 7])
    r.reset(np.arange(4), chooser=lambda wfs, bt: {"indices": idx}, n_samples=32)
    r.pages = [{"wfs": np.zeros((12, 4, 40), np.int16), "board_t": np.zeros((12, 4))}]
    r.dataProc = StubDataProc()
    r._identify_multi()
    calls = r.dataProc.feedback.calls
    assert calls[:4] == [("load", k, int(i), 32, 4) for k, i in enumerate(idx)]
    assert len(calls) == 5 and calls[4][0] == "notify" and r.live_ref["indices"] is idx


def _headers(d):
    hs = [None] * N_BOARDS
    for b in EXPECTED:
        f = np.zeros(10, np.float32)
        f[:len(d)] = np.asarray(d) / len(EXPECTED)
        hs[b] = StubHeader(f)
    return hs


def test_on_data_proc_res_stamps_the_controllers_decision():
    r = recorder()
    c = ctrl("comp", variant="partition")
    r.reset(np.arange(4), controller=c)
    r.dataProc = StubDataProc(_headers([50.0, 40.0, 90.0]), pls_n=3)
    assert r.onDataProcRes() is True
    assert r.dataProc.feedback.calls == [("flag", C.MREF_FIRE_FLAG, 1, True), ("partition", 1)]
    assert c.n_rows == 1 and c.table()["dist"][0] == pytest.approx([50, 40, 90]) and r.results[0][1] == 3


def test_on_data_proc_res_controller_error_stops():
    class Broken:
        def on_frame(self, *a):
            raise RuntimeError("boom")
    r = recorder()
    r.reset(np.arange(4), controller=Broken())
    r.dataProc = StubDataProc(_headers([1.0]))
    assert r.onDataProcRes() is True
    assert r.dataProc.feedback.calls == [("flag", C.MREF_RUN_FLAG, 0, True)]
    assert "boom" in r.controller_errors[0]


# ---- substitution: two slots from one pulse --------------------------------------------------
def test_match_refuses_one_pulse_for_two_slots():
    refs = treat.check_refs(fake_i3())
    refs["wf"][2] = refs["wf"][1] + 1                                           # two references nearly equal
    refs["threshold"][:] = 1e12
    cap = np.random.default_rng(2).integers(-3000, 3000, (10,) + refs["wf"].shape[1:]).astype(np.int16)
    cap[4], cap[6] = refs["wf"][0], refs["wf"][1]
    with pytest.raises(treat.ReferenceMatchError, match="same pulse"):
        treat.make_match(refs)(cap, None, None, None)


def test_frame_period_equal_fired_or_withheld(small_run, monkeypatch, cal_path, tmp_path):
    """One-shot on: a fired frame lasts as long as a withheld one, frame_budget's period less its
    round-trip budget, apart from the hold for the resume (wall time; in the synthetic mostly render
    time), which the budget stands for."""
    _with_faults(monkeypatch, {}, one_shot=True)
    path = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "gated", "--variant", "partition",
                       "--params", "no_cavitate", "--channels", "16", "--breaths", "4", "--out-dir", str(tmp_path)])
    with runfile.RunFile(path) as rf:
        ph = rf.phase("treat")
        fr, ex = ph.frames, ph.table("extra")
    fb = treat.frame_budget(treat.PARAM_SETS["no_cavitate"])
    period = fb["frame_period_s"] - fb["rtt_budget_s"]                          # the program's own part of the frame
    n = len(fr["fire"])
    fs, hold, fired = ex["board_frame_s"][:n], ex["hold_s"][:n], fr["fire"]
    assert fired.any() and (~fired).any()
    assert np.allclose(fs[fired], period) and np.allclose(fs[~fired], period)
    dt = np.diff(ex["true_host_fire_t"])                                         # wall clock, frame f -> f+1
    assert np.allclose(dt, fs[:-1] + hold[:-1], atol=1e-9)


# ---- faults in the synthetic emulation ------------------------------------------------------
FAULT_BREATHS = "3"     # treatment path of a fault run (9 s): every fault below stops the run by frame ~10 (~2 s of
                        # synthetic frames, ~4 s with an injected timeout); the arm walks the whole path regardless


def _with_faults(monkeypatch, faults, one_shot=None):
    orig = treat.build_phases

    def build(*a, **k):
        k["one_shot"] = one_shot
        phases, params, c = orig(*a, **k)
        phases[1].program.meta["syn_faults"] = faults
        return phases, params, c
    monkeypatch.setattr(treat, "build_phases", build)


def _fires(path):
    with runfile.RunFile(path) as rf:
        ph = rf.phase("treat")
        return ph.frames, ph.table("board_fires")


@pytest.mark.parametrize("kind,one_shot,extra", [("lose", False, 1), ("lose", True, 0),
                                                 ("duplicate", False, 0), ("duplicate", True, 0)])
def test_lost_or_duplicated_result_stops_and_flags(small_run, monkeypatch, cal_path, tmp_path, kind, one_shot, extra):
    """A lost result: the replayed frame fires uncounted at stale steering on main, withholds with
    the one-shot FIRE. A duplicate: detected, stopped, no extra fire."""
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate", dict(treat.PARAM_SETS["no_cavitate"], pulses_per_loc=5))
    _with_faults(monkeypatch, {kind: [8]}, one_shot)
    path = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "partition",
                       "--params", "no_cavitate", "--channels", "16", "--breaths", FAULT_BREATHS, "--out-dir", str(tmp_path)])
    fr, bf = _fires(path)
    s = treat.summarize(path)
    assert not s["dose_complete"] and s["suspect_frames"] >= 1
    i = int(np.flatnonzero(fr["fault"])[0])
    assert fr["flag"][i] == C.MREF_RUN_FLAG and fr["flag_value"][i] == 0          # RUN = 0 on the detecting row
    assert np.array_equal(np.flatnonzero(fr["suspect"]), [i - 1, i, i + 1])
    assert not fr["fire"][i:].any()
    ctrl_counts = np.bincount(fr["loc"][fr["fire"]], minlength=6)
    board_counts = np.bincount(bf["loc"], minlength=6)
    assert int((board_counts - ctrl_counts).sum()) == extra and np.all(board_counts >= ctrl_counts)
    assert np.all(ctrl_counts + treat.fault_margin(fr, 6, one_shot) >= board_counts)


@pytest.mark.parametrize("one_shot", [False, True])
def test_late_resume(small_run, monkeypatch, cal_path, tmp_path, one_shot):
    """Row 8's resume misses the timeout: the replay releases frame 8 (main: fires stamp 7 at loc 2;
    one-shot: withholds), stamp 8 fires frame 9 at loc 3 unlogged, row 9 detects the gap, its STOP
    lands on frame 10. fault_margin covers the unlogged fire exactly here."""
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate", dict(treat.PARAM_SETS["no_cavitate"], pulses_per_loc=5))
    _with_faults(monkeypatch, {"late_resume": [8]}, one_shot)
    path = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "partition",
                       "--params", "no_cavitate", "--channels", "16", "--breaths", FAULT_BREATHS, "--out-dir", str(tmp_path)])
    fr, bf = _fires(path)
    assert np.array_equal(np.flatnonzero(fr["fire"]), np.arange(9))                # rows 0..8 counted
    assert np.array_equal(np.flatnonzero(fr["fault"]), [9])
    assert np.array_equal(np.flatnonzero(fr["suspect"]), [8, 9, 10])
    want = [f for f in range(10) if not (one_shot and f == 8)]
    assert np.array_equal(bf["frame"], want) and np.array_equal(bf["loc"], np.asarray(want) % 6)
    if not one_shot:
        assert bf["partition"][8] == fr["partition"][7]                            # frame 8 ran stamp 7
    ctrl_counts = np.bincount(fr["loc"][fr["fire"]], minlength=6)
    board_counts = np.bincount(bf["loc"], minlength=6)
    margin = treat.fault_margin(fr, 6, one_shot)
    assert np.array_equal(margin, np.eye(6, dtype=np.int64)[3])
    assert np.all(ctrl_counts + margin >= board_counts)
    with runfile.RunFile(path) as rf:
        assert treat.json.loads(rf.attrs["params"])[treat.EXPERIMENT]["flags"]["one_shot_fire"] is one_shot


# ---- --resume-from -------------------------------------------------------------------------
def test_resume_from_completes_without_overdose(small_run, monkeypatch, cal_path, tmp_path):
    import hashlib
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate", dict(treat.PARAM_SETS["no_cavitate"], pulses_per_loc=8))
    args = ["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "partition",
            "--params", "no_cavitate", "--channels", "16", "--site", "s1", "--out-dir", str(tmp_path)]
    first = treat.main(args + ["--breaths", "1"])
    s1 = treat.summarize(first)
    assert not s1["dose_complete"] and s1["count_max"] > 0
    sha = hashlib.sha256(open(first, "rb").read()).hexdigest()
    second = treat.main(args + ["--breaths", "4", "--resume-from", first])
    assert hashlib.sha256(open(first, "rb").read()).hexdigest() == sha             # old file untouched
    s2 = treat.summarize(second)
    assert s2["dose_complete"] and s2["count_max"] == 8 and s2["seed_fires"] == s1["fires"]
    with runfile.RunFile(second) as rf:
        rec = treat.json.loads(rf.attrs["params"])[treat.EXPERIMENT]["resume"]
    assert rec["from_sha256"] == sha and rec["prev_fires"] == s1["fires"]
    with pytest.raises(ValueError, match="site"):
        treat.main([a if a != "s1" else "s2" for a in args] + ["--resume-from", first])


# ---- user flags and the one-shot FIRE -------------------------------------------------------
def test_flags_clear_of_the_clients_mute_rule():
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    assert USER_FLAG_DEMO_BASE == C.USER_FLAG_DEMO_BASE_RAW
    raw = {USER_FLAG_DEMO_BASE + f for f in (C.MREF_RUN_FLAG, C.MREF_FIRE_FLAG)}
    assert not raw & {200, 201, 202} and len(raw) == 2


@pytest.mark.parametrize("one_shot", [False, True])
def test_treat_sync_one_shot_keyword(one_shot):
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    t = fire_clouds.DryTransducer()
    prog = program("partition")
    prog.one_shot = one_shot
    mref.build_treat_program(t, "tp", prog, 10)
    treat_sync = next(k for _, n, _, k in t.calls if n == "beginSyncCmd" and k["name"] == "tp__treat")
    fire_raw = USER_FLAG_DEMO_BASE + C.MREF_FIRE_FLAG
    conds = [k["flag_num"] for _, n, _, k in t.calls if n == "condUserFlagIsSet"]
    assert fire_raw in conds                                                     # same raw index as the condition
    assert treat_sync.get("clear_user_flag_after") == (fire_raw if one_shot else None)


def test_one_shot_refused_where_unsupported(monkeypatch):
    t = fire_clouds.DryTransducer()
    t.is_dry = False                                                             # as a real Transducer
    monkeypatch.setattr(mref, "one_shot_supported", lambda: False)
    prog = program("partition")
    prog.one_shot = True
    with pytest.raises(ValueError, match="one-shot"):
        mref.build_treat_program(t, "tp", prog, 10)


def test_cavitate_refused_on_array_without_one_shot(monkeypatch, cal_path, capsys):
    """Gate order: refused before the references are read, so nothing past argument checks runs."""
    monkeypatch.setitem(treat.PARAM_SETS, "cavitate", dict(treat.PARAM_SETS["cavitate"], chosen=True))
    monkeypatch.setattr(mref, "one_shot_supported", lambda: False)
    with pytest.raises(SystemExit):
        treat.main(["--calibration", cal_path, "--refs", "missing.npz", "--arm", "none", "--variant", "offset",
                    "--params", "cavitate", "--array"])
    assert "one-shot" in capsys.readouterr().err


# ---- connect, supply order, run-file integrity ------------------------------------------------
class _RecordingTransducer:
    """Stands in for histotripsy.Transducer in TransducerSource.connect: records every call."""
    calls: list = []

    def __init__(self, rec, channels=None):
        self.nEls = C.N_ELEMENTS
        self.arrayCoords = _RecordingTransducer.coords

    def __getattr__(self, name):
        def f(*a, **k):
            _RecordingTransducer.calls.append((name, a, k))
        return f


@pytest.mark.parametrize("use_ps", [False, True])
def test_connect_zeroes_mute_flags_and_disables_supply_first(monkeypatch, use_ps):
    import histotripsy
    ch = array_io.load_channel_map(max_channels=16)
    coords = np.zeros((C.N_ELEMENTS, 3))
    coords[ch.element] = ch.xyz_m
    _RecordingTransducer.coords, _RecordingTransducer.calls = coords, []
    monkeypatch.setattr(histotripsy, "Transducer", _RecordingTransducer)
    src = array_io.TransducerSource(ch, use_ps, 10.0 if use_ps else None, 1.0 if use_ps else None)
    info = src.connect()
    names = [n for n, _, _ in _RecordingTransducer.calls]
    flags = [(a, k) for n, a, k in _RecordingTransducer.calls if n == "setUserFlag"]
    assert flags == [((n, 0), {"is_demo_flag": True}) for n in (0, 1, 2)]
    assert info["mute_flags_zeroed_raw"] == [200, 201, 202]
    assert names.index("setUserFlag") < names.index("setActiveTransducers")
    ps = [n for n in names if "PowerSupply" in n]
    assert ps == (["connectToPowerSupply", "disablePowerSupplyOutput", "setPowerSupplyVoltage",
                   "setPowerSupplyCurrent"] if use_ps else [])


def test_session_array_without_supply_needs_typed_off(monkeypatch, cal_path, tmp_path):
    from common import session
    monkeypatch.setattr(session, "claim_real_device_run", lambda *a: pytest.fail("got past the OFF prompt"))
    dev = session.Devices(real_array=True)
    with pytest.raises(KeyboardInterrupt, match="supply"):
        session.run("t", [], dev, cal_path, str(tmp_path / "x.h5"), confirm=lambda q: "no")
    asked = []
    with pytest.raises(KeyboardInterrupt):
        session.confirm_supply_off(lambda q: asked.append(q) or "off")              # exact word only
    session.confirm_supply_off(lambda q: C.SUPPLY_OFF_WORD)


def test_high_ct_flag_reaches_the_build():
    prog = program("partition")
    prog.treat_ct_s = 2.5e-6
    with pytest.raises(ValueError, match="allow-high-ct"):
        mref.build_treat_program(fire_clouds.DryTransducer(), "tp", prog, 10)
    mref.build_treat_program(fire_clouds.DryTransducer(), "tp", prog, 10, high_ct_allowed=True)
    with pytest.raises(ValueError, match="frame rate"):
        mref.TreatProgram(array_io.interrogation_event(), 4, 1.0 / (C.MAX_PRF_HZ * 2), 1e-4, 0.2e-6,
                          tuple(range(C.N_ELEMENTS)), False, None).validate()


def test_run_file_aborted_until_clean_close_and_provenance(tmp_path, channels_small):
    import json as _json
    p = str(tmp_path / "r.h5")
    w = runfile.RunWriter(p, experiment="t", params={}, calibration={}, channels=channels_small, devices={})
    assert bool(w.f.attrs["aborted"])                                            # a crash here reads as aborted
    g = _json.loads(w.f.attrs["git"])["sukesChip"]
    hashes = _json.loads(w.f.attrs["module_sha256"])
    import histotripsy, os
    assert g["histotripsy_file"] == os.path.realpath(histotripsy.__file__) and "branch" in g
    assert "treat.py" in hashes and "common/runfile.py" in hashes and len(hashes["treat.py"]) == 64
    w.close()
    with runfile.RunFile(p) as rf:
        assert not rf.attrs["aborted"]


def test_out_dir_used_as_given(small_run, cal_path, tmp_path):
    import os
    d = tmp_path / "checkout" / "03Dec26"
    p = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "partition",
                    "--params", "no_cavitate", "--channels", "16", "--breaths", "1", "--out-dir", str(d)])
    assert os.path.dirname(p) == str(d)
    assert runfile.new_run_path("x", directory=str(d)).startswith(str(d) + os.sep)
    assert os.path.dirname(os.path.dirname(runfile.new_run_path("x", base=str(tmp_path)))) == str(tmp_path)


def test_load_refs_refuses_another_site(tmp_path):
    d = fake_i3()
    p = str(tmp_path / "r.npz")
    np.savez(p, site=np.array("s1"), **d)
    assert treat.load_refs(p, site="s1")["K"] == 3
    with pytest.raises(ValueError, match="site"):
        treat.load_refs(p, site="s2")
    p2 = str(tmp_path / "r2.npz")
    np.savez(p2, **d)
    with pytest.raises(ValueError, match="site"):
        treat.load_refs(p2, site="s1")


def test_write_linked_never_replaces(tmp_path):
    import os
    p = str(tmp_path / "a.json")
    runfile.write_linked(p, lambda f: f.write("1"))
    with pytest.raises(FileExistsError):
        runfile.write_linked(p, lambda f: f.write("2"))
    assert open(p).read() == "1" and sorted(os.listdir(tmp_path)) == ["a.json"]


def test_write_linked_without_hard_links(tmp_path, monkeypatch):
    """exFAT: os.link raises ENOTSUP; the file is renamed into place and still never replaced."""
    import errno
    import os

    def no_link(*_a):
        raise OSError(errno.ENOTSUP, "Operation not supported")
    monkeypatch.setattr(os, "link", no_link)
    p = str(tmp_path / "a.json")
    runfile.write_linked(p, lambda f: f.write("1"))
    assert open(p).read() == "1" and sorted(os.listdir(tmp_path)) == ["a.json"]
    with pytest.raises(FileExistsError):
        runfile.write_linked(p, lambda f: f.write("2"))
    assert open(p).read() == "1" and sorted(os.listdir(tmp_path)) == ["a.json"]


def test_fault_margin_ignores_host_only_one_shot():
    """Late resume, D_{f-1} = 1, D_f = 0, host built the one-shot but the boards ignore it: frame f
    runs stamp f-1 and fires loc f unlogged, so loc f gets a margin as well as the detecting row's."""
    fr = {"loc": np.array([0, 1, 2, 3]), "fire": np.array([True, True, False, False]),
          "fault": np.array([False, False, False, True])}                      # f = 2, detected at row 3
    assert np.array_equal(treat.fault_margin(fr, 6, False), [0, 0, 1, 1, 0, 0])
    assert np.array_equal(treat.fault_margin(fr, 6, True), [0, 0, 0, 1, 0, 0])   # only with boards confirmed


def test_resume_refused_from_a_never_closed_run(tmp_path, channels_small):
    p = str(tmp_path / "killed.h5")
    w = runfile.RunWriter(p, experiment="t", params={treat.EXPERIMENT: {}}, calibration={}, channels=channels_small,
                          devices={})
    w.f.close()                                                                  # as a SIGKILL leaves it: no close()
    with pytest.raises(ValueError, match="never closed"):
        treat.resume_counts(p, {}, layout(), {})
    q = str(tmp_path / "aborted.h5")
    w = runfile.RunWriter(q, experiment="t", params={}, calibration={}, channels=channels_small, devices={})
    w.close(True, "Ctrl-C")
    with runfile.RunFile(q) as rf:
        assert rf.attrs["closed_utc"] and rf.attrs["abort_reason"] == "Ctrl-C"


# ---- board stamps (stamp_loop) ----------------------------------------------------------------
def _st(f, n=4, lag=(), cnt_off=None):
    """Stamps of host frame f on every board; boards in ``lag`` report frame f-1's."""
    idx, cnt = np.full(N_BOARDS, -1, np.int64), np.full(N_BOARDS, -1, np.int64)
    for b in EXPECTED:
        g = f - 1 if b in lag else f
        idx[b], cnt[b] = g % n, g + 1 + (cnt_off or {}).get(b, 0)
    return idx, cnt


def test_stamps_checked_every_frame():
    c = ctrl("none", ppl=100, stamp=True)
    for f in range(3):
        assert c.on_frame(0.01 * f, f, board_vals([1, 1, 1]), _st(f)).flag == C.MREF_FIRE_FLAG
    st = c.on_frame(0.03, 3, board_vals([1, 1, 1]), _st(3, lag=(2,)))                # board 2 one frame behind
    assert st == mref.STOP_STAMP and "board 2: idx 2 count 3" in c.summary()["stop_reason"]
    tb = c.table()
    assert list(tb["fault"]) == [False, False, False, True] and list(tb["suspect"]) == [False, False, True, True]
    assert (tb["stamp_idx_min"][3], tb["stamp_idx_max"][3], tb["stamp_count_min"][3], tb["stamp_count_max"][3]) == \
        (2, 3, 3, 4)
    d = ctrl("none", ppl=100, stamp=True)
    d.on_frame(0.0, 0, board_vals([1, 1, 1]), _st(0))
    assert d.on_frame(0.01, 1, board_vals([1, 1, 1]), _st(1, cnt_off={1: -1})) == mref.STOP_STAMP   # stale counter
    e = ctrl("none", ppl=100, stamp=True)
    assert e.on_frame(0.0, 0, board_vals([1, 1, 1]), (np.zeros(N_BOARDS), np.zeros(N_BOARDS))) == mref.STOP_STAMP
    g = ctrl("none", ppl=100, stamp=True)
    flg = np.where(np.isin(np.arange(N_BOARDS), EXPECTED), C.STAMP_FLAG_PRESENT, -1)
    assert g.on_frame(0.0, 0, board_vals([1, 1, 1]), (*_st(0), flg)).flag == C.MREF_FIRE_FLAG
    assert g.table()["stamp_present"][0]
    flg[2] = 0                                                                        # board 2: header without a stamp
    assert g.on_frame(0.01, 1, board_vals([1, 1, 1]), (*_st(1), flg)) == mref.STOP_STAMP
    assert "unstamped header from board(s) [2]" in g.summary()["stop_reason"] and not g.table()["stamp_present"][1]
    u = ctrl("none", ppl=100)                                                         # unstamped: f mod N, no check
    u.on_frame(0.0, 0, board_vals([1, 1, 1]), _st(0, lag=(1, 2)))
    assert not u.faults and u.summary()["location_source"].startswith("host frame index")


def test_stamp_built_and_refused_where_unsupported(monkeypatch):
    t = fire_clouds.DryTransducer()
    prog = program("partition")
    prog.stamp = True
    mref.build_treat_program(t, "tp", prog, 10)
    syncs = {k["name"]: k for _, n, _, k in t.calls if n == "beginSyncCmd"}
    assert syncs["tp__interrogation"]["stamp_loop"] == "s_loop" and "stamp_loop" not in syncs["tp__treat"]
    t2 = fire_clouds.DryTransducer()
    t2.is_dry = False
    monkeypatch.setattr(mref, "stamp_supported", lambda: False)
    with pytest.raises(ValueError, match="stamp"):
        mref.build_treat_program(t2, "tp", prog, 10)


def test_recorder_passes_stamps():
    r = recorder()
    seen = []

    class Grab:
        def on_frame(self, *a):
            seen.append(a)
            return mref.Stamp(C.MREF_FIRE_FLAG, 0)
    r.reset(np.arange(4), controller=Grab())
    hs = _headers([1.0])
    hs[1].stamp_loop_idx, hs[1].stamp_count, hs[1].stamp_flags = 3, 7, C.STAMP_FLAG_PRESENT
    r.dataProc = StubDataProc(hs)
    r.onDataProcRes()
    idx, cnt, flg = seen[0][3]
    assert (idx[1], cnt[1], flg[1], idx[0], cnt[0], flg[0]) == (3, 7, C.STAMP_FLAG_PRESENT, -1, -1, -1)
    assert flg[2] == 0                                                         # header without the field: unstamped


@pytest.mark.parametrize("fault,first", [({"stamp_lag": {8: 8}}, 8), ({"stamp_stale": {13: 8}}, 8),
                                         ({"stamp_unflagged": {9: 8}}, 8),
                                         ({"duplicate": [8]}, 9)])
def test_synthetic_stamp_faults_caught_on_the_first_frame(small_run, monkeypatch, cal_path, tmp_path, fault, first):
    """A board lagging one frame or a stale counter (boards 8 / 13 store channels with --channels 16):
    fault on that very frame; a duplicated result: on the row it lands as (count f + 1 again)."""
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate", dict(treat.PARAM_SETS["no_cavitate"], pulses_per_loc=5))
    _with_faults(monkeypatch, fault, True)
    path = treat.main(["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "partition",
                       "--params", "no_cavitate", "--channels", "16", "--breaths", FAULT_BREATHS, "--out-dir", str(tmp_path)])
    fr, bf = _fires(path)
    assert np.array_equal(np.flatnonzero(fr["fault"]), [first])
    assert fr["flag"][first] == C.MREF_RUN_FLAG and not fr["fire"][first:].any()
    assert np.array_equal(np.flatnonzero(fr["fire"]), np.arange(first))
    assert np.array_equal(np.bincount(bf["loc"], minlength=6), np.bincount(fr["loc"][fr["fire"]], minlength=6))
    with runfile.RunFile(path) as rf:
        p = treat.json.loads(rf.attrs["params"])[treat.EXPERIMENT]
    assert p["flags"]["stamp"] is True and p["flags"]["location_source"] == "board stamp"
    assert fr["stamp_present"][:first].all() and fr["stamp_present"][first] == ("stamp_unflagged" not in fault)


def test_no_sync_is_ever_modified():
    """modifySyncCmd(clear_all=...) would drop stamp_loop and clear_user_flag_after (sukesChip)."""
    import glob
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in glob.glob(os.path.join(here, "*.py")) + glob.glob(os.path.join(here, "common", "*.py")):
        assert ".modifySyncCmd(" not in open(p).read(), p
