"""hw_loop.py's cold array run (--fake-refs with --array, no supply): the argument gate, cold_match on
noise, a cold-built run on the emulated boards and analyse's "not judged". Nothing touches a device:
the --array cases stop at a stand-in for session.run."""

import json
import os

import numpy as np
import pytest

import breathing as BR
import hw_loop
import steering
import treat
from common import array_io, session


@pytest.fixture
def small_run(monkeypatch):
    """Short paths and six locations (test_treat.py small_run), short holds."""
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.002, 0.006, 0.002))
    monkeypatch.setattr(BR, "RESP_PERIOD_S", 3.0)
    monkeypatch.setattr(treat, "CAPTURE_BREATHS", 1)
    monkeypatch.setattr(treat, "CAPTURE_PRF_HZ", 50.0)
    monkeypatch.setattr(treat, "SETTLE_S", 0.5)
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate",
                        dict(treat.PARAM_SETS["no_cavitate"], frame_prf_hz=10.0, pulses_per_loc=3))
    cube = steering.cube_locs()[:6]
    monkeypatch.setattr(steering, "cube_locs", lambda: cube)
    short_holds(monkeypatch)


def short_holds(monkeypatch, hold_s: float = 1.0) -> None:
    """Staircase holds of ``hold_s`` (s) instead of hw_loop.HOLD_S. staircase_path binds HOLD_S as its
    default at definition (hw_loop.py:109), so patching the constant alone does not shorten the path."""
    monkeypatch.setattr(hw_loop, "HOLD_S", hold_s)
    monkeypatch.setattr(hw_loop.staircase_path, "__defaults__", (hold_s,) + hw_loop.staircase_path.__defaults__[1:])


@pytest.fixture
def no_run(monkeypatch):
    """session.run and analyse replaced: records what main would run on the array."""
    seen = {}

    def run(experiment, phases, devices, cal, out, params=None, confirm=None):
        seen.update(phases=phases, devices=devices, params=params)
        return out
    monkeypatch.setattr(hw_loop.session, "run", run)
    monkeypatch.setattr(hw_loop, "analyse", lambda p: {})
    return seen


def noise(n, channels, rng, sigma=30.0):
    ns = array_io.interrogation_event().n_samples
    return np.clip(rng.normal(0.0, sigma, (n, len(channels.element), ns)), -32768, 32767).astype(np.int16)


# ---- argument gate --------------------------------------------------------------------------------
def test_fake_refs_on_array_runs_cold(no_run, cal_path, tmp_path):
    hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "partition", "--array",
                  "--out-dir", str(tmp_path)])
    dev, params = no_run["devices"], no_run["params"][treat.EXPERIMENT]
    assert dev.real_array and not dev.use_power_supply
    assert params["hw_loop"]["cold_fake_refs"] and params["refs"]["threshold"] is None
    assert params["refs"]["path"] == "(cold: captured noise)"
    cap = no_run["phases"][0]
    assert cap.name == "capture" and cap.program.match.__qualname__.startswith("cold_match")


def test_fake_refs_refused_with_supply(no_run, cal_path, capsys):
    with pytest.raises(SystemExit):
        hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "partition", "--array",
                      "--power-supply", "--ps-voltage", "1", "--ps-current", "1"])
    assert "runs cold only" in capsys.readouterr().err and not no_run


def test_synthetic_fake_refs_is_not_cold(no_run, cal_path, tmp_path):
    hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "offset", "--channels", "16",
                  "--out-dir", str(tmp_path)])
    params = no_run["params"][treat.EXPERIMENT]
    assert not params["hw_loop"]["cold_fake_refs"] and params["refs"]["threshold"] is not None


# ---- cold_match on noise --------------------------------------------------------------------------
def test_cold_match_loads_distinct_noise_and_sets_thresholds(channels_small):
    K = 4
    refs = hw_loop.cold_references(K, channels_small)
    phases, _, ctrl = hw_loop.build_phases(refs, "partition", np.unique(channels_small.board), cold=True)
    rng = np.random.default_rng(3)
    cap = noise(100, channels_small, rng)
    info = phases[0].program.match(cap, None, None, None)                    # no ReferenceMatchError
    idx = info["indices"]
    assert len(np.unique(idx)) == K and idx[0] == 0 and idx[-1] == 99
    assert np.array_equal(info["wf"], cap[idx])
    thr = info["threshold"]
    assert np.all(thr == thr[0]) and thr[0] > 0 and np.array_equal(ctrl.thr, thr)
    assert np.all(refs["threshold"] == 1.0)                                  # the I3 dict is not aliased
    test = noise(400, channels_small, rng)
    sel = np.array([ctrl.decide(np.array([float(np.sum((t.astype(np.int64) - w) ** 2)) for w in info["wf"]]))[3]
                    for t in test])
    fired = (sel >= 0).mean()
    assert 0.3 < fired < 0.7 and len(np.unique(sel[sel >= 0])) > 1


def test_cold_match_refuses_identical_pulses(channels_small):
    refs = hw_loop.cold_references(3, channels_small)
    phases, _, _ = hw_loop.build_phases(refs, "offset", np.unique(channels_small.board), cold=True)
    with pytest.raises(treat.ReferenceMatchError, match="identical"):
        phases[0].program.match(np.zeros((30,) + refs["wf"].shape[1:], np.int16), None, None, None)


def test_cold_references_keep_the_fake_targets(channels_small):
    r = hw_loop.cold_references(4, channels_small)
    np.testing.assert_allclose(r["phase"][1:], [1 / 6, 3 / 6, 5 / 6])
    np.testing.assert_allclose(r["target_A_m"], BR.excursion_pose(r["phase"]))
    with pytest.raises(ValueError):
        hw_loop.cold_references(1, channels_small)


# ---- a cold-built run on the emulated boards -------------------------------------------------------
@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_cold_run_fires_withholds_switches_and_is_not_judged(small_run, cal_path, tmp_path, variant):
    dev = session.Devices(n_channels=16, fake_arm={"noise_m": treat.DRY_ARM_NOISE_M})
    channels = treat.run_channels(dev, cal_path)
    refs = hw_loop.cold_references(3, channels)
    phases, params, _ = hw_loop.build_phases(refs, variant, np.unique(channels.board), cold=True)
    path = session.run(hw_loop.EXPERIMENT, phases, dev, cal_path, str(tmp_path / "cold.h5"),
                       params={treat.EXPERIMENT: params})
    r = hw_loop.analyse(path)
    lp = r["loop"]
    assert r["cold_fake_refs"] and r["selection"].startswith("not judged")
    assert r["threshold"] is not None and len(set(r["threshold"])) == 1
    assert lp["fired"] > 0 and lp["withheld"] > 0 and lp["selected_slots"] > 1 and lp["host_steer_switches"] > 0
    assert lp["host_steer_commanded"] == 1.0 and lp["host_flag_eq_fire"] == 1.0
    assert r["frame_rate_hz"] > 0 and r["gap_max_s"] is not None and lp["decide_latency_max_s"] >= 0
    for row in r["per_hold"].values():
        if row["frames"]:
            assert row["selected_eq_k"] is None and row["steer_eq_k"] is None


# ---- steering readback ----------------------------------------------------------------------------
import fire_clouds  # noqa: E402
from common import config as C, mref, runfile  # noqa: E402


REF_CALLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "treat_program_off_calls.json")


def canon(x):
    """Call arguments as JSON-comparable values (the reference file's form)."""
    if isinstance(x, np.ndarray):
        return [canon(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in sorted(x.items())}
    if isinstance(x, np.generic):
        return x.item()
    return x


def treat_program(variant, readback=(), one_shot=False, stamp=False):
    tg = np.array([[0, 0, 0], [0, 1e-3, 0], [0, 2e-3, 0]], float)
    lay = steering.layout(variant, tg, tg[0], steering.cube_locs()[:4])
    fb = treat.frame_budget({"frame_prf_hz": 100.0})
    kw = {"readback_elements": readback, "steer_table_m": lay.locs_m} if readback else {}
    return mref.TreatProgram(array_io.interrogation_event(), lay.n_locs, fb["frame_period_s"], fb["treat_slot_s"],
                             0.2e-6, tuple(range(C.N_ELEMENTS)), variant == "offset", None,
                             locs_per_partition=lay.n_locs if variant == "partition" else None,
                             one_shot=one_shot, stamp=stamp, **kw)


def calls_of(prog):
    t = fire_clouds.DryTransducer()
    mref.build_treat_program(t, "tp", prog, 10)
    return [(d, n, repr(a), repr(sorted(k.items()))) for d, n, a, k in t.calls]


@pytest.mark.parametrize("one_shot", [False, True])
@pytest.mark.parametrize("stamp", [False, True])
@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_readback_off_builds_the_program_without_it(variant, one_shot, stamp, channels_small):
    """Against the calls of the builder before the readback existed (commit b3baba9), recorded in
    tests/data/treat_program_off_calls.json. Regenerate only for an intended change to the
    interrogation or the frame program, by running this same build on that change's parent."""
    with open(REF_CALLS) as f:
        ref = json.load(f)[f"{variant}_oneshot{int(one_shot)}_stamp{int(stamp)}"]
    t = fire_clouds.DryTransducer()
    mref.build_treat_program(t, "tp", treat_program(variant, (), one_shot, stamp), 10)
    assert canon([[d, n, a, k] for d, n, a, k in t.calls]) == ref
    refs = hw_loop.cold_references(3, channels_small)
    ps = dict(treat.PARAM_SETS["no_cavitate"])
    _, params, _ = treat.build_phases(refs, "comp", variant, ps, np.unique(channels_small.board), breaths=1)
    assert "steer_readback" not in params
    assert not treat.STEER_READBACK                                         # the experiment's default


@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_readback_on_adds_one_short_buffered_receive_in_the_treat_slot(variant):
    prog = treat_program(variant, (0, 9))
    t = fire_clouds.DryTransducer()
    mref.build_treat_program(t, "tp", prog, 10)
    acq = [(i, k) for i, (d, n, a, k) in enumerate(t.calls) if n == "beginDataAcq"]
    assert len(acq) == 2                                                     # interrogation + readback
    i, k = acq[1]
    assert k["reclen"] == mref.READBACK_RECLEN == 2 and k["elements"] == [0, 9]
    assert k["transfer_data"] == "after_loop" and k["loop_id"] == "tp"
    names = [c[1] for c in t.calls]
    i_treat = max(j for j, c in enumerate(t.calls) if c[1] == "beginSyncCmd" and c[3]["name"] == "tp__treat")
    i_idle = max(j for j, c in enumerate(t.calls) if c[1] == "beginSyncCmd" and c[3]["name"] == "tp__idle")
    assert i_treat < names.index("fireAt", i_treat) < i < i_idle
    assert t.calls[i - 1][2][0] == mref.READBACK_AT_S and t.calls[i + 1][2][0] == pytest.approx(prog.treat_slot_s)
    prog.treat_slot_s = mref.READBACK_AT_S
    with pytest.raises(ValueError, match="readback"):
        prog.validate()


def test_readback_rows_from_bulk_pages(channels_small):
    ch = channels_small
    el = treat.readback_elements(ch)
    assert len(el) == len(np.unique(ch.board))
    n, nc = 3, len(ch.element)
    j0 = int(np.flatnonzero(ch.element == el[0])[0])
    page = {"reclen": np.zeros((n, nc), int), "steering_idx": np.zeros((n, nc), np.int64),
            "steering_m": np.zeros((n, nc, 3)), "board_t": np.zeros((n, nc))}
    page["reclen"][[0, 2], j0] = 2
    page["steering_idx"][:, j0] = [5, 99, 7]
    page["board_t"][:, j0] = [1.0, 2.0, 3.0]
    rows = array_io.readback_rows([page], ch, el)
    assert rows["board"].tolist() == [int(ch.board[j0])] * 2
    assert rows["steering_idx"].tolist() == [5, 7] and rows["pulse"].tolist() == [0, 1]
    assert rows["steering_m"].shape == (2, 3)


def cold_readback_run(cal_path, tmp_path, variant, faults=None):
    """faults: None, or f(boards) -> syn_faults."""
    dev = session.Devices(n_channels=16, fake_arm={"noise_m": treat.DRY_ARM_NOISE_M})
    channels = treat.run_channels(dev, cal_path)
    refs = hw_loop.cold_references(3, channels)
    phases, params, _ = hw_loop.build_phases(refs, variant, np.unique(channels.board), cold=True,
                                             readback_elements=treat.readback_elements(channels))
    if faults:
        phases[1].program.meta["syn_faults"] = faults(np.unique(channels.board))
    path = session.run(hw_loop.EXPERIMENT, phases, dev, cal_path, str(tmp_path / f"rb_{variant}.h5"),
                       params={treat.EXPERIMENT: params})
    return hw_loop.analyse(path), path, np.unique(channels.board)


@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_readback_agrees_with_the_selected_slot(small_run, cal_path, tmp_path, variant):
    r, path, _ = cold_readback_run(cal_path, tmp_path, variant)
    rb = r["steer_readback"]
    assert r["loop"]["fired"] > 0 and r["loop"]["host_steer_switches"] > 0
    assert rb["fired_with_records"] == rb["fired_frames"] == r["loop"]["fired"]
    assert rb["complete_fraction"] == rb["board_slots_agree"] == rb["board_slot_eq_selected"] == 1.0
    assert rb["board_loc_eq_loc"] == 1.0 and rb["records_on_withheld"] == rb["records_unmatched"] == 0
    assert rb["first_disagreeing"] == [] and rb["residual_max_m"] < treat.STEER_TOL_M
    with runfile.RunFile(path) as rf:
        t = rf.phase("loop").table("steer_readback")
        fr = rf.phase("loop").frames
        params = json.loads(rf.attrs["params"])[treat.EXPERIMENT]
    f_r, align = treat.readback_match(fr, t)
    assert np.array_equal(f_r, t["syn_frame"])                              # matched by time and fire pattern
    assert rb["ambiguous_boards"] == [] and all(a["margin"] >= treat.READBACK_MIN_MARGIN for a in align.values())
    assert rb["records"] == rb["records_expected"] and rb["partial"] is False
    assert params["steer_readback"]["reclen"] == 2
    assert r["loop"]["frame_period_after_fired_median_s"] is not None


@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_readback_detects_a_board_one_resume_late(small_run, cal_path, tmp_path, variant):
    r, _, boards = cold_readback_run(cal_path, tmp_path, variant, lambda b: {"readback_stale": {int(b[0]): 0}})
    rb = r["steer_readback"]
    assert rb["board_slots_agree"] < 1.0 and rb["board_slot_eq_selected"] < 1.0
    f = rb["first_disagreeing"][0]
    assert f["board_slots"][int(boards[0])] != f["host_slot"]


@pytest.mark.parametrize("variant", ["partition", "offset"])
def test_readback_detects_a_board_one_location_ahead(small_run, cal_path, tmp_path, variant):
    r, path, boards = cold_readback_run(cal_path, tmp_path, variant, lambda b: {"readback_loc_ahead": {int(b[0]): 0}})
    rb = r["steer_readback"]
    assert rb["board_loc_eq_loc"] < 1.0 and rb["ambiguous_boards"] == []
    f = rb["first_disagreeing"][0]
    assert f["board_locs"][int(boards[0])] == (f["loc"] + 1) % 6
    assert all(v == f["loc"] for b, v in f["board_locs"].items() if b != int(boards[0]))
    with runfile.RunFile(path) as rf:
        t, fr = rf.phase("loop").table("steer_readback"), rf.phase("loop").frames
    assert np.array_equal(treat.readback_match(fr, t)[0], t["syn_frame"])   # not shifted to fit the location


def test_readback_reports_a_board_firing_on_a_withheld_frame(small_run, cal_path, tmp_path):
    r, _, _ = cold_readback_run(cal_path, tmp_path, "partition", lambda b: {"readback_extra": {int(b[1]): 2}})
    assert r["steer_readback"]["records_on_withheld"] == 1


def test_readback_detects_a_board_that_skips_a_fire(small_run, cal_path, tmp_path):
    r, _, boards = cold_readback_run(cal_path, tmp_path, "offset", lambda b: {"readback_skip": {int(b[-1]): 3}})
    rb = r["steer_readback"]
    assert 0 < rb["complete_fraction"] < 1.0                                # the frame lacks that board's record
    assert rb["board_slot_eq_selected"] == 1.0                              # later records still match their frames


def test_readback_switch_defaults(no_run, cal_path, tmp_path):
    base = ["--calibration", cal_path, "--fake-refs", "3", "--variant", "partition", "--out-dir", str(tmp_path)]
    hw_loop.main(base + ["--array"])
    assert "steer_readback" in no_run["params"][treat.EXPERIMENT]           # cold: on
    assert no_run["phases"][1].program.readback_elements
    hw_loop.main(base + ["--array", "--no-steer-readback"])
    assert "steer_readback" not in no_run["params"][treat.EXPERIMENT]
    assert no_run["phases"][1].program.readback_elements == ()
    hw_loop.main(base + ["--channels", "16"])                               # synthetic: off unless asked
    assert "steer_readback" not in no_run["params"][treat.EXPERIMENT]
    hw_loop.main(base + ["--channels", "16", "--steer-readback"])
    assert "steer_readback" in no_run["params"][treat.EXPERIMENT]


def test_treat_readback_reaches_the_summary(small_run, cal_path, tmp_path, capsys):
    args = ["--calibration", cal_path, "--fake-refs", "3", "--arm", "comp", "--variant", "partition",
            "--params", "no_cavitate", "--channels", "16", "--breaths", "4"]
    p_on = treat.main(args + ["--steer-readback", "--out-dir", str(tmp_path / "on")])
    assert "STEER READBACK: judged on all" in capsys.readouterr().out
    s = treat.summarize(p_on)["steer_readback"]
    assert s["fired_frames"] > 0 and s["board_slot_eq_selected"] == s["board_slots_agree"] == 1.0
    assert s["complete_fraction"] == 1.0
    p_off = treat.main(args + ["--out-dir", str(tmp_path / "off")])
    assert "steer_readback" not in treat.summarize(p_off)
    with runfile.RunFile(p_off) as rf:
        assert "steer_readback" not in rf.phase("treat").g


# ---- the real-source readback path, on a stand-in Transducer ----------------------------------------
def source_with_readback(monkeypatch, page=None, fail_poll_at=None):
    ch = array_io.load_channel_map(max_channels=16)
    el = treat.readback_elements(ch)
    src = array_io.TransducerSource(ch)
    src.t = t = fire_clouds.DryTransducer()
    src.rec = array_io._make_recorder_class()()
    tg = np.array([[0, 0, 0], [0, 1e-3, 0], [0, 2e-3, 0]], float)
    lay = steering.layout("partition", tg, tg[0], steering.cube_locs()[:4])
    ctrl = treat.Controller("comp", lay, np.ones(3), 10, np.unique(ch.board))
    ctrl.n_fired = 2
    prog = treat_program("partition", el)
    prog.controller = ctrl
    src.prepare("tp", [array_io.interrogation_event()], 100.0, 10, kind="comp", program=prog)
    pump = t.pumpEvents

    def pump_with_page(timeout=0):
        if page is not None and not src.rec.pages:
            src.rec.pages.append(page)
        pump(timeout)
    t.pumpEvents = pump_with_page
    calls = {"n": 0}

    def poll():
        calls["n"] += 1
        if fail_poll_at is not None and calls["n"] >= fail_poll_at:
            raise KeyboardInterrupt("stop")
    return src, ch, el, poll


def one_page(ch, el, n=2):
    nc = len(ch.element)
    page = {"reclen": np.zeros((n, nc), int), "steering_idx": np.zeros((n, nc), np.int64),
            "steering_m": np.zeros((n, nc, 3)), "board_t": np.zeros((n, nc)), "more": False}
    for e in el:
        page["reclen"][:, int(np.flatnonzero(ch.element == e)[0])] = 2
    return page


def test_source_records_a_readback_page_timeout(monkeypatch):
    monkeypatch.setattr(mref, "READBACK_WAIT_S", 0.05)
    src, ch, el, poll = source_with_readback(monkeypatch)
    seg = src.run_segment("tp", poll)
    info = seg.live["steer_readback_info"]
    assert info["page_timeout"] and info["partial"] and info["records"] == 0 and info["expected"] == 2 * len(el)


def chan_el():
    ch = array_io.load_channel_map(max_channels=16)
    return ch, treat.readback_elements(ch)


def test_source_keeps_the_readback_page(monkeypatch):
    ch, el = chan_el()
    src2, ch, el, poll = source_with_readback(monkeypatch, page=one_page(ch, el))
    seg = src2.run_segment("tp", poll)
    info = seg.live["steer_readback_info"]
    assert not info["partial"] and info["records"] == info["expected"] == 2 * len(el)
    assert len(seg.live["steer_readback"]["board"]) == 2 * len(el)


def test_source_abort_keeps_the_rows_marked_partial(monkeypatch):
    ch, el = chan_el()
    src, ch, el, poll = source_with_readback(monkeypatch, page=one_page(ch, el), fail_poll_at=2)
    src.t._dur["tp"] = 60.0                                                 # still running at the abort
    got = []
    with pytest.raises(KeyboardInterrupt):
        src.run_segment("tp", poll, live_sink=got.append)
    rb = [c for c in got if "steer_readback" in c]
    assert len(rb) == 1 and rb[0]["steer_readback_info"]["aborted"] and rb[0]["steer_readback_info"]["partial"]
    assert len(rb[0]["steer_readback"]["board"]) == 2 * len(el)


def test_report_carries_the_partial_flag(channels_small):
    fr = {"frame": np.arange(3), "fire": np.array([True, False, True]), "decide_t": np.array([0.0, 0.1, 0.2]),
          "slot": np.array([0, -1, 1]), "loc": np.array([0, 1, 2])}
    params = {"expected_boards": [0], "variant": "partition", "steering": {"n_locs": 4, "offsets_mm": None},
              "steer_readback": {"table_m": np.zeros((12, 3)).tolist(), "tol_m": treat.STEER_TOL_M}}
    rb = {"board": np.zeros(0, int), "steering_idx": np.zeros(0, int), "steering_m": np.zeros((0, 3)),
          "board_t": np.zeros(0)}
    r = treat.steer_readback_report(fr, rb, params, mref.readback_info(0, 2, True, False))
    assert r["partial"] and r["page_timeout"] and r["records_expected"] == 2 and r["complete_fraction"] == 0.0


# ---- readback alignment on long runs: clock drift and every-frame-fires -----------------------------
RB_N, RB_K = 6, 3
RB_TABLE = np.zeros((RB_K * RB_N, 3))
RB_TABLE[:, 0] = np.arange(RB_K * RB_N) * 1e-3


def rb_rows(fire, drift_ppm=0.0, boards=(0, 1), skip=None, ahead=(), stale=(), seed=0):
    """Frames at 100 Hz and two boards' readback rows; board b's clock runs drift_ppm x (b + 1) fast."""
    n = len(fire)
    ht = np.arange(n) * 0.01
    slot = np.where(fire, (np.arange(n) // 50) % RB_K, -1)
    loc = np.arange(n) % RB_N
    fr = {"frame": np.arange(n), "fire": fire, "decide_t": ht, "slot": slot, "loc": loc}
    rb = {k: [] for k in ("board", "steering_idx", "steering_m", "board_t", "f")}
    for b in boards:
        prev = None
        for f in np.flatnonzero(fire):
            if skip and f in skip.get(b, ()):
                continue
            s_, p = (loc[f] + 1) % RB_N if b in ahead else loc[f], slot[f]
            if b in stale and prev is not None:
                p, prev = prev, p
            else:
                prev = p
            for key, val in (("board", b), ("steering_idx", p * RB_N + s_), ("steering_m", RB_TABLE[p * RB_N + s_]),
                             ("board_t", 1000.0 * (b + 1) + ht[f] * (1 + drift_ppm * 1e-6 * (b + 1)) + 0.002),
                             ("f", f)):
                rb[key].append(val)
    rb = {k: np.asarray(v) for k, v in rb.items()}
    params = {"expected_boards": list(boards), "variant": "partition", "steering": {"n_locs": RB_N},
              "steer_readback": {"table_m": RB_TABLE.tolist(), "tol_m": treat.STEER_TOL_M}}
    return fr, rb, params


@pytest.mark.parametrize("ppm", [0.0, 20.0, 100.0])
def test_readback_tracks_clock_drift_over_a_long_run(ppm):
    fire = np.random.default_rng(1).random(30000) < 0.6
    fr, rb, params = rb_rows(fire, ppm)
    f_r, align = treat.readback_match(fr, rb)
    assert np.array_equal(f_r, rb["f"])
    r = treat.steer_readback_report(fr, rb, params)
    assert r["board_slots_agree"] == r["board_slot_eq_selected"] == r["board_loc_eq_loc"] == 1.0
    assert r["complete_fraction"] == 1.0 and r["records_on_withheld"] == 0 and r["drift_boards"] == []
    assert r["n_ambiguous"] == 0 and r["verdict"] == "judged on all 2 boards"
    for b, a in align.items():
        assert a["rate_ppm"] == pytest.approx(ppm * (b + 1), abs=0.5)


@pytest.mark.parametrize("fault", ["ahead", "stale"])
def test_readback_faults_still_show_under_drift(fault):
    fire = np.random.default_rng(2).random(30000) < 0.6
    fr, rb, params = rb_rows(fire, 100.0, **{fault: (0,)})
    r = treat.steer_readback_report(fr, rb, params)
    assert r["n_ambiguous"] == 0 and r["records_on_withheld"] == 0
    if fault == "ahead":
        assert r["board_loc_eq_loc"] < 0.01 and r["board_slots_agree"] == 1.0
        assert r["first_disagreeing"][0]["board_locs"][0] == (r["first_disagreeing"][0]["loc"] + 1) % RB_N
    else:
        assert r["board_slots_agree"] < 1.0 and r["board_loc_eq_loc"] == 1.0


@pytest.mark.parametrize("skip_first", [False, True])
def test_every_frame_fires_is_not_judged(skip_first):
    fire = np.ones(3000, bool)
    fr, rb, params = rb_rows(fire, skip={0: {0}} if skip_first else None)
    r = treat.steer_readback_report(fr, rb, params)
    assert r["n_ambiguous"] == 2 and r["ambiguous_boards"] == [0, 1]
    assert r["board_slots_agree"] is r["board_slot_eq_selected"] is r["board_loc_eq_loc"] is None
    assert r["verdict"].startswith("NOT JUDGED") and "hw_loop" in r["verdict"]
    assert r["first_disagreeing"] == []                                    # a missed first fire is not a wrong location


def test_a_board_missing_its_first_fire_in_a_mixed_run_is_placed():
    fire = np.random.default_rng(3).random(3000) < 0.6
    fr, rb, params = rb_rows(fire, 20.0, skip={0: {int(np.flatnonzero(fire)[0])}})
    assert np.array_equal(treat.readback_match(fr, rb)[0], rb["f"])
    r = treat.steer_readback_report(fr, rb, params)
    assert r["board_loc_eq_loc"] == 1.0 and r["complete_fraction"] < 1.0


def test_hw_loop_prints_the_readback_verdict(small_run, cal_path, tmp_path, capsys):
    hw_loop.main(["--calibration", cal_path, "--fake-refs", "3", "--variant", "offset", "--channels", "16",
                  "--steer-readback", "--out-dir", str(tmp_path)])
    assert "STEER READBACK: judged on all" in capsys.readouterr().out
