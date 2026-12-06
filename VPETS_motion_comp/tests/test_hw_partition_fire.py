"""hw_partition_fire.py: the partition schedule, the frame program's structure (pressure fires), the
charge-time check, the cold rehearsal's supply calls, the argument gate, the readback report and a
short synthetic dry run. Nothing touches a device: the --array cases stop at the argument gate or the
typed word, the build runs on fire_clouds.DryTransducer, the query and the supply calls on stubs."""

import json

import numpy as np
import pytest

import fire_clouds
import hw_partition_fire as H
import steering
from common import array_io, config as C


def test_default_schedule_is_the_spec():
    sc = H.schedule()
    assert (sc["K"], sc["pulses_per_frame"], sc["frames_per_partition"]) == (8, 5, 20)
    assert (sc["n_frames"], sc["n_pulses"]) == (480, 2400)
    assert sc["n_frames"] * sc["frame_period_s"] == pytest.approx(24.0)
    f = np.arange(sc["n_frames"])
    assert np.array_equal(H.partition_of_frame(f, 20, 8), (f // 20) % 8)
    N = len(steering.cube_locs())
    assert N == 280 and N % sc["pulses_per_frame"] == 0
    part, loc, row = H.expected_rows(sc["n_pulses"], N, 5, 20, 8)
    p = np.arange(2400)
    assert np.array_equal(part, ((p // 5) // 20) % 8) and np.array_equal(loc, p % N)
    assert np.array_equal(row, part * N + p % N)
    lay = H.partition_layout()
    shift = lay.locs_m.reshape(8, N, 3) - lay.locs_m[:N][None]                       # (K, N, 3) m
    assert np.allclose(shift, np.arange(8)[:, None, None] * np.array([0.125, 0.125, 0.0]) * 1e-3)


def test_build_structure_on_dry_transducer(channels_small):
    prog, params = H.build_run(channels_small, 1.0e-6, stamp=True, readback=True)
    t = fire_clouds.DryTransducer()
    prog.build(t, "pf", params["n_frames"])
    calls = [(d, n, a, k) for d, n, a, k in t.calls]
    whiles = [k for _, n, _, k in calls if n == "beginWhileLoop"]
    assert whiles[0]["maxIters"] == 9                                                 # ceil((2400 + 1) / 280)
    assert [k["endVal"] for _, n, _, k in calls if n == "startLoop" and k["name"] == "s_loop"] == [280]
    assert any(n == "condNotModulo" and a == ("s_loop", 5) for _, n, a, _ in calls)
    fires = [(i, k) for i, (_, n, _, k) in enumerate(calls) if n == "fireAt" and k.get("loc") == "s_loop"]
    assert len(fires) == 2 and all(k["pressure"] == H.P_TREAT_MPA and "ct" not in k for _, k in fires)
    # the fire's at_sec: 0 in "first", X in "rest"; each slot then closes at T - X and T
    at = [a[0] for _, n, a, _ in calls if n == "at_sec"]
    X, T = prog.fire_offset_s, prog.pulse_period_s
    assert X == pytest.approx(prog.interrog_slot_s + H.HOST_RTT_BUDGET_S)
    assert calls[fires[0][0] - 1][2] == (0.0,) and calls[fires[1][0] - 1][2] == (X,)
    assert pytest.approx(T - X) in at and pytest.approx(T) in at
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    flags = {k.get("flag_num") for _, n, _, k in calls if n.startswith("condUserFlag")}
    assert flags == {USER_FLAG_DEMO_BASE + C.MREF_RUN_FLAG}                         # no FIRE flag
    syncs = [k for _, n, _, k in calls if n == "beginSyncCmd"]
    assert syncs[0].get("stamp_loop") == "s_loop" and all(s["allow_bg_rcv_ops"] == 0 for s in syncs)


class _CtStub:
    """preflightChargeTime's reply shape (SC server/arrayServer.py) over a fixed per-location ct."""

    nEls = C.N_ELEMENTS

    def __init__(self, ct_s, window=(0.12e-6, 3.01e-6)):
        self.ct_s, self.window, self.seen = np.asarray(ct_s, float), window, {}

    def preflightChargeTime(self, pressure, ps_voltage, elements=None, locs=None, search="all", verbose=True):
        self.seen = dict(pressure=pressure, ps_voltage=ps_voltage, elements=elements, locs=locs, search=search)
        return {"ct": self.ct_s[None], "query_idx": np.arange(len(locs)), "ct_window": self.window, "ok": True}


def test_build_refuses_without_the_boards_voltage(channels_small):
    prog, params = H.build_run(channels_small, 1.0e-6, stamp=False, readback=False)

    class NoVoltage:
        nEls, is_dry, voltageSet = C.N_ELEMENTS, False, 0
    with pytest.raises(ValueError, match="setPowerSupplyVoltage"):
        prog.build(NoVoltage(), "pf", params["n_frames"])


def test_ct_check_reports_the_largest():
    lay = H.partition_layout(cube_m=steering.cube_locs()[:10])
    ct = np.linspace(0.8e-6, 1.2e-6, len(lay.locs_m))
    stub = _CtStub(ct)
    info = H.check_treat_ct(stub, lay.locs_m, lay.n_locs, 35.0, 60.0)
    assert info["ct_max_s"] == pytest.approx(1.2e-6) and info["ct_min_s"] == pytest.approx(0.8e-6)
    assert len(info["per_partition"]) == 8
    assert stub.seen["elements"] is None and stub.seen["pressure"] == 35.0 and stub.seen["ps_voltage"] == 60.0
    assert np.allclose(stub.seen["locs"], lay.locs_m * 1e3)                          # mm to sukesChip
    with pytest.raises(RuntimeError, match="window"):
        H.check_treat_ct(_CtStub(np.full(len(lay.locs_m), 3.2e-6)), lay.locs_m, lay.n_locs, 35.0, 60.0)
    with pytest.raises(RuntimeError, match="window"):
        H.check_treat_ct(_CtStub(np.r_[0.05e-6, ct[1:]]), lay.locs_m, lay.n_locs, 35.0, 60.0)
    with pytest.raises(RuntimeError, match="unanswered"):
        H.check_treat_ct(_CtStub(np.r_[np.nan, ct[1:]]), lay.locs_m, lay.n_locs, 35.0, 60.0)


def test_ct_limits(channels_small):
    prog, _ = H.build_run(channels_small, None, stamp=True, readback=False)
    prog.validate()                                                                  # unchecked: checked later
    with pytest.raises(ValueError, match="not checked"):
        prog.validate(require_ct=True)
    prog.ct_max_s = 2.5e-6
    with pytest.raises(ValueError, match="allow-high-ct"):
        prog.validate()
    prog.validate(high_ct_allowed=True)
    prog.ct_max_s = 3.0e-6
    with pytest.raises(ValueError, match="always refused"):
        prog.validate(high_ct_allowed=True)


@pytest.mark.parametrize("argv, msg", [
    (["--power-supply", "--ps-voltage", "1", "--ps-current", "1"], "needs --array"),
    (["--array", "--query-ct"], "--query-ct needs"),
    (["--array", "--query-ct", "--ps-voltage", "1", "--power-supply", "--ps-current", "1"], "never --power-supply"),
    (["--array"], "--array needs --ps-voltage"),
    (["--channels", "16"], "absolute"),
    (["--ps-voltage", "65", "--channels", "16"], "for --array runs"),
])
def test_argument_gate(monkeypatch, capsys, argv, msg):
    monkeypatch.delenv("VPETS_SETTINGS", raising=False)
    monkeypatch.setattr(array_io, "TransducerSource", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(SystemExit):
        H.main(argv, ask=lambda q: pytest.fail("prompted"))
    assert msg in capsys.readouterr().err


def test_cold_rehearsal_asks_its_word_before_any_device(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(array_io, "TransducerSource", lambda *a, **k: pytest.fail("connected"))
    with pytest.raises(KeyboardInterrupt):
        H.main(["--array", "--ps-voltage", "65", "--ps-current", "2", "--out-dir", str(tmp_path)],
               ask=lambda q: asked.append(q) or "no")
    assert len(asked) == 1 and f"'{H.COLD_SUPPLY_WORD}'" in asked[0]
    for call in ("connectToPowerSupply()", "OUTP:STAT?", "disablePowerSupplyOutput()",
                 "setPowerSupplyVoltage(65)", "setPowerSupplyCurrent(2)", "enablePowerSupplyOutput() is never called"):
        assert call in asked[0]


class _SupplyStub:
    """The Transducer's supply calls, recorded; ``out`` is the supply's OUTP:STAT? reply."""

    def __init__(self, out):
        self.calls, self.hvps, self._out = [], None, out

    def connectToPowerSupply(self):
        self.calls.append("connect")
        self.hvps = self

    def getOut(self):
        self.calls.append("getOut")
        return self._out

    def disablePowerSupplyOutput(self):
        self.calls.append("disable")

    def setPowerSupplyVoltage(self, v):
        self.calls.append(("V", v))

    def setPowerSupplyCurrent(self, a):
        self.calls.append(("A", a))

    def enablePowerSupplyOutput(self, enable=True):
        pytest.fail("the cold rehearsal enabled the output")


@pytest.mark.parametrize("out", ["0", "OFF"])
def test_cold_supply_order_output_off(out):
    t = _SupplyStub(out)
    rec = H.cold_supply(t, 65.0, None)
    assert t.calls == ["connect", "getOut", "disable", ("V", 65.0)] and rec["output_state_before"] == out
    t = _SupplyStub(out)
    H.cold_supply(t, 65.0, 2.0)
    assert t.calls[-1] == ("A", 2.0)


@pytest.mark.parametrize("out", ["1", "ON", "garbled"])
def test_cold_supply_refuses_unless_off(out):
    t = _SupplyStub(out)
    with pytest.raises(RuntimeError, match="not OFF"):
        H.cold_supply(t, 65.0, 2.0)
    assert t.calls == ["connect", "getOut"]                                           # no setpoint sent
    H.cold_supply_off(t)
    assert t.calls[-1] == "disable"


def test_readback_report_judges_by_count():
    params = {"n_locs": 4, "pulses_per_frame": 2, "frames_per_partition": 1, "K": 2,
              "table_m": np.arange(24.0).reshape(8, 3).tolist(), "tol_m": 1e-9, "readback_boards": [0, 1, 2, 3]}
    _, _, row = H.expected_rows(6, 4, 2, 1, 2)
    rb = {k: [] for k in ("board", "pulse", "steering_idx", "steering_m", "board_t")}
    for b in range(4):
        for j in range(6 - (b == 3)):                                                # board 3 one record short
            idx = -1 if b == 2 else int(row[j])                                      # board 2: no location
            for key, v in (("board", b), ("pulse", j), ("steering_idx", idx), ("board_t", 0.01 * j),
                           ("steering_m", np.full(3, np.nan) if idx < 0 else np.asarray(params["table_m"][idx]))):
                rb[key].append(v)
    rb = {k: np.asarray(v) for k, v in rb.items()}
    rep = H.readback_report(rb, 6, params)
    assert rep["judged_boards"] == [0, 1, 2] and list(rep["not_judged_boards"]) == [3]
    assert "1 records missing" in rep["not_judged_boards"][3]
    assert rep["counts"] == "3 boards: 6; board 3: 5" and rep["count_cause"] is None
    assert rep["pulses_majority_ok"] == 6 and rep["no_location_boards"] == {2: 6} and not rep["wrong_row_boards"]
    assert rep["switch_frames_correct"] == "0/0"


def _rows(boards, n, row, table, extra=0):
    rb = {k: [] for k in ("board", "pulse", "steering_idx", "steering_m", "board_t")}
    for b in boards:
        for j in range(n + extra):
            idx = int(row[j % len(row)])
            for key, v in (("board", b), ("pulse", j), ("steering_idx", idx), ("board_t", 0.01 * j),
                           ("steering_m", np.asarray(table[idx]))):
                rb[key].append(v)
    return {k: np.asarray(v) for k, v in rb.items()}


def test_readback_report_extra_frame_after_stop():
    """Every counting board P records over: a late STOP resume; the first n are judged by order."""
    params = {"n_locs": 4, "pulses_per_frame": 2, "frames_per_partition": 1, "K": 2,
              "table_m": np.arange(24.0).reshape(8, 3).tolist(), "tol_m": 1e-9, "readback_boards": [0, 1, 2, 7]}
    _, _, row = H.expected_rows(8, 4, 2, 1, 2)                                        # frame 3 + the extra frame 4
    rep = H.readback_report(_rows([0, 1, 2], 6, row, params["table_m"], extra=2), 6, params,
                            switch_frames=(1, 2))
    assert rep["count_cause"] == "one extra frame after the stop (late STOP resume)"
    assert rep["counts"] == "3 boards: 8; board 7: 0" and rep["judged_boards"] == [0, 1, 2]
    assert "no records" in rep["not_judged_boards"][7]
    assert rep["pulses_majority_ok"] == 6 and rep["switch_frames_correct"] == "2/2"
    rep = H.readback_report(_rows([0, 1, 2], 6, row, params["table_m"], extra=1), 6, params)
    assert rep["count_cause"] is None and not rep["judged_boards"] and rep["verdict"].startswith("NOT JUDGED")


def test_switch_frame_at_the_old_partition_is_counted():
    params = {"n_locs": 4, "pulses_per_frame": 2, "frames_per_partition": 1, "K": 2,
              "table_m": np.arange(24.0).reshape(8, 3).tolist(), "tol_m": 1e-9, "readback_boards": [0, 1, 2]}
    _, _, row = H.expected_rows(6, 4, 2, 1, 2)
    late = row.copy()
    late[2:4] = row[2:4] - 4                                                          # frame 1 fired at partition 0
    rep = H.readback_report(_rows([0, 1, 2], 6, late, params["table_m"]), 6, params, switch_frames=(1, 2))
    assert rep["switch_frames_correct"] == "1/2" and rep["switch_frames_bad"] == [1]


def test_synthetic_dry_run_schedule(monkeypatch, tmp_path):
    """Short on the test clock: 20 locations (4 frames a pass), 4 frames a partition, one cycle."""
    cube = steering.cube_locs()[:20]
    monkeypatch.setattr(steering, "cube_locs", lambda: cube)
    monkeypatch.setattr(H, "PARTITION_DWELL_S", 0.2)
    monkeypatch.setattr(H, "N_CYCLES", 1)
    monkeypatch.setattr(H, "N_CAPTURE", 16)
    js = H.main(["--channels", "16", "--out-dir", str(tmp_path)])
    rec = json.loads(open(js).read())
    assert rec["stage"] == "done" and rec["aborted"] is None
    n_frames, P, N = 32, 5, 20
    fr = rec["frames"]
    assert len(fr["frame"]) == n_frames + 1 and fr["run"] == [1] * n_frames + [0]
    f = np.arange(n_frames)
    assert fr["partition"][:n_frames] == ((f // 4) % 8).tolist() and fr["partition"][-1] == -1
    assert all(fr["stamp_ok"]) and all(fr["valid"])
    rep = rec["report"]
    assert rep["pulses_commanded"] == n_frames * P == 160 and rep["partition_switches"] == 7
    assert 0 <= rep["host_reply_max_s"] < 1.0
    srb = rep["steer_readback"]
    assert srb["pulses_majority_ok"] == 160 and not srb["not_judged_boards"]
    assert srb["switch_frames_correct"] == "7/7" and srb["count_cause"] is None
    assert rec["ct"]["ct_max_s"] == H.SYN_CT_CHECK_S and rec["cold_supply"] is None
    with np.load(rec["npz"]) as z:
        b, j, idx = z["rb_board"], z["rb_pulse"], z["rb_steering_idx"]
    _, _, row = H.expected_rows(160, N, P, 4, 8)
    for bb in np.unique(b):
        m = b == bb
        assert np.array_equal(idx[m][np.argsort(j[m])], row)                         # partition x N + p mod N
    t = srb["board_timing"]
    assert t["gap_within_frame_median_s"] == pytest.approx(1.0 / H.PRF_TREAT_HZ, rel=1e-3)
    assert H.analyse(js)["steer_readback"]["pulses_majority_ok"] == 160
