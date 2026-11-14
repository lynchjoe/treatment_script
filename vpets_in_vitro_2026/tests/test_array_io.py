from types import SimpleNamespace

import numpy as np
import pytest
from histotripsy.utils.domain.commands import BlockBuilderMixin, SyncCommandsMixin

from common import array_io as A, config as C


# ---- a recording Transducer built on sukesChip's own command mixins (real signatures/checks) ----
class RecSync(SyncCommandsMixin):
    def __init__(self, log, name):
        self.log, self.name = log, name

    def _emitSync(self, name, case, subcase, payload):
        self.log.append((self.name, name, payload))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class RecBlock(BlockBuilderMixin):
    def __init__(self, log, name="<root>"):
        self.log, self.name = log, name

    def _beginLoop(self, loopType, kw):
        self.log.append((self.name, "startLoop", kw))
        return RecBlock(self.log, kw.get("name"))

    def _beginSync(self, kw):
        self.log.append((self.name, "beginSyncCmd", kw))
        return RecSync(self.log, kw.get("name"))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class RecT(RecBlock):
    nEls = 260


def test_element_table_and_channels():
    el = A.load_element_table()
    assert el["xyz_m"].shape == (260, 3)
    assert np.allclose(np.linalg.norm(el["xyz_m"], axis=1), C.ARRAY_RADIUS_M, atol=5e-4)
    assert el["bad_rx"].sum() == 22
    ch = A.load_channel_map()
    assert len(ch) == 238 and 37 not in ch.element and 23 not in ch.element
    assert np.all(el["xyz_m"][:, 2] < 0)  # elements on the -z side; +z is the acoustic axis
    assert ch.rx_offset_s().max() == pytest.approx(C.SYNC_LAG_S_PER_TICK * ch.sync_lag.max())
    sub = A.load_channel_map(max_channels=16)
    assert len(sub) == 16 and set(sub.element) <= set(ch.element)


def test_interrogation_event_matches_pig():
    ev = A.interrogation_event()
    ev.validate()
    assert len(ev.tx) == 8 and ev.n_samples == 400
    assert [len(g.elements) for g in ev.tx] == [33, 33, 33, 33, 32, 32, 32, 32]
    assert ev.tx[3].elements[:3] == (3, 11, 19)
    assert ev.tx[7].at_s == pytest.approx(1.7 * 0.5e6 / 700e3 * 1e-6)
    assert ev.tx[7].focus_m == pytest.approx((-0.011, 0.007, 0.003))
    assert all(g.ct_s == 0.4e-6 for g in ev.tx)
    assert ev.gain_db == 6 and ev.rx_start_s == 120e-6 and ev.trigger
    assert A.EventSpec.from_dict(ev.to_dict()) == ev


@pytest.mark.parametrize("kw, match", [
    (dict(ct_s=3e-6), "ct"),
    (dict(fs_hz=4.9e6), "50 MHz"),
    (dict(rx_duration_s=0.01), "samples"),
])
def test_event_refusals(kw, match):
    g = dict(elements=(0, 1, 2), at_s=0.0, ct_s=kw.pop("ct_s", 0.4e-6))
    with pytest.raises(ValueError, match=match):
        A.EventSpec("x", (A.TxGroup(**g),), **kw).validate()


def test_event_overlap_and_delays():
    a = A.TxGroup((0, 1, 2), 0.0, 0.4e-6)
    with pytest.raises(ValueError, match="overlap"):
        A.EventSpec("x", (a, A.TxGroup((2, 3), 1e-6, 0.4e-6))).validate()
    with pytest.raises(ValueError, match="delays"):
        A.EventSpec("x", (A.TxGroup((0, 1), 0.0, 0.4e-6, None, (0.0,)),)).validate()
    with pytest.raises(ValueError, match="0..259"):
        A.EventSpec("x", (A.TxGroup((259, 260), 0.0, 0.4e-6),)).validate()


def test_iteration_layout_and_segments():
    ev = A.interrogation_event()
    sp = A.EventSpec("speckle_0", (A.TxGroup(tuple(range(0, 30)), 0.0, 0.3e-6, (0.0, 0.0, 0.0)),),
                     rx_start_s=170e-6, rx_duration_s=50e-6)
    d = A.iteration_layout([ev, sp], 100.0)
    assert sum(d) == pytest.approx(0.01) and d[0] == pytest.approx(ev.min_duration_s)
    with pytest.raises(ValueError, match="1/PRF"):
        A.iteration_layout([ev] * 1 + [sp] + [A.EventSpec("y", sp.tx)] * 1, 10000.0)
    n_per, n_seg = A.segment_plan([ev], 2000, 238)
    assert (n_per, n_seg) == (2000, 1)
    n_per, n_seg = A.segment_plan([ev], 200000, 238)
    assert n_seg > 1 and n_per * n_seg >= 200000
    board_cap = C.BOARD_FILL_FRACTION * (C.PARTITION_BYTES_CH - C.FULL_MARGIN_BYTES) / ev.record_bytes()
    assert n_per <= board_cap and n_per * 238 * ev.n_samples * 2 <= C.MAX_SEGMENT_HOST_BYTES   # int16


def test_build_program_mirrors_pig():
    log = []
    t = RecT(log)
    A.build_program(t, "ref_loop", [A.interrogation_event()], 10.0, 172)
    names = [e[1] for e in log]
    assert log[0] == ("<root>", "startLoop", {"name": "ref_loop", "endVal": 172})
    assert names[1] == "beginSyncCmd"
    fires = [e[2] for e in log if e[1] == "fireAt"]
    assert len(fires) == 8
    assert fires[1]["loc"] == pytest.approx((-3.0, -11.0, -5.0)) and fires[1]["ct"] == 0.4e-6
    assert list(fires[1]["elements"]) == list(range(1, 260, 8))
    ats = [e[2]["at_val_usec"] for e in log if e[1] == "at_usec" and not e[2]["is_prf"]]
    assert ats[:8] == pytest.approx(list(C.INTERROG_FIRE_US)) and ats[8] == pytest.approx(27.5) and ats[9] == pytest.approx(120)
    trig = [e[2] for e in log if e[1] == "setTrig"][0]
    assert trig == {"trig_num": 0, "duration": 10e-6, "duration_usec": -1}
    acq = [e[2] for e in log if e[1] == "beginDataAcq"][0]
    assert acq == {"duration": 80e-6, "sampling_freq": 5e6, "gain": 6.0, "transfer_data": "after_loop"}
    prf = [e[2] for e in log if e[1] == "at_usec" and e[2]["is_prf"]]
    assert prf == [{"at_val_usec": 10.0, "do_fast_modify": 0, "is_prf": 1, "wrt_nuc": False}]


def test_build_program_generic_event():
    log = []
    sp = A.EventSpec("sub0", (A.TxGroup((5, 6, 7), 0.0, 0.3e-6, None, (0.0, 1e-6, 2e-6)),),
                     rx_start_s=170e-6, rx_duration_s=50e-6, realtime_marker=True)
    A.build_program(RecT(log), "L", [A.interrogation_event(), sp], 100.0, 10)
    ac = [e for e in log if e[1] == "setAberrationCorrectionDelays"]
    assert ac[0][0] == "L__sub0" and ac[0][2]["elements"] == [5, 6, 7]
    fire = [e[2] for e in log if e[1] == "fireAt" and e[0] == "L__sub0"][0]
    assert fire["memidx"] == 0 and "loc" not in fire
    acq = [e[2] for e in log if e[1] == "beginDataAcq" and e[0] == "L__sub0"][0]
    assert acq["dont_apply_user_ac"] is True and acq["transfer_data"] == ["now", "after_loop"]
    durs = [e[2]["at_val_usec"] for e in log if e[1] == "at_usec" and e[2]["at_val_usec"] > 200]
    assert sum(durs) == pytest.approx(1e4)


def test_split_pulses_and_assemble_order():
    ev1 = A.EventSpec("a", (A.TxGroup((0,), 0.0, 0.4e-6),), rx_duration_s=20e-6)
    ev2 = A.EventSpec("b", (A.TxGroup((1,), 0.0, 0.4e-6),), rx_duration_s=10e-6)
    n_iter, n_ch = 3, 4
    stack = np.zeros((n_iter * 2, n_ch, 100), np.int16)
    for i in range(n_iter * 2):
        stack[i] = i
    out = A.split_pulses(stack, [ev1, ev2])
    assert out["a"].shape == (3, 4, 100) and out["b"].shape == (3, 4, 50)
    assert list(out["a"][:, 0, 0]) == [0, 2, 4] and list(out["b"][:, 0, 0]) == [1, 3, 5]


def test_bulk_recorder_copies_page():
    rec = A._make_recorder_class()()
    els = np.array([0, 2, 5])
    rec.reset(els)
    from histotripsy.utils.domain.models import TransferType
    n, reclen = 4, 8
    data = np.arange(262 * n * reclen, dtype=np.int16).reshape(262, n, reclen)
    rec.dataProc = SimpleNamespace(currentTransferType=TransferType.BULK, data=data, bulkPageIdx=0,
                                   bulkMorePages=False, acq_timestamps=np.arange(262 * 6.0).reshape(262, 6),
                                   reclens=np.full((262, 6), reclen), acq_adc_gain_db=np.zeros((262, 6)),
                                   acq_steering_locs=np.zeros((262, 6, 3), np.float32), rcvIdx=np.arange(260))
    rec.onData()
    p = rec.pages[0]
    assert p["wfs"].shape == (n, 3, reclen) and np.array_equal(p["wfs"][:, 1], data[2].reshape(n, reclen))
    assert p["board_t"].shape == (n, 3) and p["board_t"][1, 2] == 5 * 6 + 1
    assert len(p["rcv_missing"]) == 0


def test_transducer_source_refuses_supply_without_values(channels_small):
    with pytest.raises(ValueError, match="voltage"):
        A.TransducerSource(channels_small, use_power_supply=True)


def test_transducer_source_refuses_mixed_record_lengths(channels_small):
    """A raw loop's events must share one record length (sukesChip cuts a bulk page at one)."""
    ev = A.interrogation_event()
    short = A.EventSpec("short", (A.TxGroup((0, 1), 0.0, 0.3e-6),), rx_start_s=170e-6, rx_duration_s=50e-6)
    same = A.EventSpec("same", (A.TxGroup((0, 1), 0.0, 0.3e-6),), rx_start_s=ev.rx_start_s,
                       rx_duration_s=ev.rx_duration_s)
    src = A.TransducerSource(channels_small)
    src.t = RecT([])
    with pytest.raises(ValueError, match="record length"):
        src.prepare("L", [ev, short], 100.0, 4)
    assert "L" not in src._events
    src.prepare("L", [ev, same], 100.0, 4)              # equal lengths build normally
    assert src._events["L"][3] == "raw" and len(src.t.log) > 0


def test_synthetic_source_segment(channels_small, model_small):
    src = A.SyntheticSource(channels_small, realtime=False, model=model_small)
    src.connect()
    ev = A.interrogation_event()
    src.prepare("p", [ev], 100.0, 12)
    seg = src.run_segment("p", lambda: None)
    assert seg.wfs["interrogation"].shape == (12, 16, 400) and seg.wfs["interrogation"].dtype == np.int16
    assert seg.board_t.shape == (12, 16)
    per = np.diff(seg.board_t[:, 0])
    assert per == pytest.approx(0.01, abs=1e-4)


def test_transducer_calls_bind_to_current_signatures():
    """Every Transducer call TransducerSource makes binds to the current sukesChip signature."""
    import inspect
    from histotripsy import Transducer
    calls = [("connectToFpgas", (), {"boards": C.BOARDS}), ("clearStartupErrorMsgs", (), {}),
             ("connectToPowerSupply", (), {}), ("setPowerSupplyVoltage", (40,), {}),
             ("setPowerSupplyCurrent", (5,), {}), ("enablePowerSupplyOutput", (), {}),
             ("setActiveTransducers", (np.arange(260),), {}), ("setVarAttenRestLvl", (1,), {}),
             ("setAdcReferenceVals", (), {"gain": 0}), ("executeCommand", ("x",), {"return_now": 1}),
             ("pumpEvents", (0,), {}), ("endCurrentExecutionAndGenerateCommandCompletionEvent", (), {}),
             ("disablePowerSupplyOutput", (), {}), ("terminateProgram", (), {"kill": True}),
             ("startLoop", (), {"name": "x", "endVal": 3})]
    for name, args, kw in calls:
        inspect.signature(getattr(Transducer, name)).bind(None, *args, **kw)


class _FakeT:
    """Just enough Transducer for run_segment's pump loop: one page per execution."""

    def __init__(self, rec, n_pulses, reclens):
        from histotripsy.utils.domain.models import TransferType
        self.rec, self.n, self.reclens, self.TT = rec, n_pulses, reclens, TransferType
        self.completed, self.deleted, self.pumps = False, False, 0
        rec.dataProc = None

    def executeCommand(self, name, return_now=0):
        self.completed = False
        self.pumps = 0

    def pumpEvents(self, max_time_ms=0):
        self.pumps += 1
        if self.pumps == 3:
            n, L = self.n, max(self.reclens)
            data = np.zeros((262, n, L), np.int16)
            data[:, :, 0] = np.arange(n)[None, :]
            rl = np.tile(self.reclens, n // len(self.reclens))
            self.rec.dataProc = SimpleNamespace(
                currentTransferType=self.TT.BULK, data=data, bulkPageIdx=0, bulkMorePages=False,
                acq_timestamps=np.tile(np.arange(n) * 0.005, (262, 1)), reclens=np.tile(rl, (262, 1)),
                acq_adc_gain_db=np.zeros((262, n)), acq_steering_locs=np.zeros((262, n, 3), np.float32),
                rcvIdx=np.arange(260))
            self.rec.onData()
        if self.pumps == 4:
            self.completed = True


def test_run_segment_pump_loop(channels_small):
    ev1 = A.interrogation_event()
    ev2 = A.EventSpec("sub", (A.TxGroup((0, 1), 0.0, 0.3e-6),), rx_start_s=170e-6, rx_duration_s=50e-6)
    src = A.TransducerSource(channels_small)
    src.rec = A._make_recorder_class()()
    src.t = _FakeT(src.rec, 8, [ev1.n_samples, ev2.n_samples])
    src._events["L"] = ([ev1, ev2], 100.0, 4, "raw")
    polls = []
    seg = src.run_segment("L", lambda: polls.append(1))
    assert seg.complete and seg.n_iter == 4 and len(polls) >= 4
    assert seg.wfs["interrogation"].shape == (4, 16, 400) and seg.wfs["sub"].shape == (4, 16, 250)
    assert list(seg.wfs["sub"][:, 0, 0]) == [1, 3, 5, 7]
    assert seg.extra["reclen_mismatch"] == 0
    assert seg.host_t_before <= seg.host_t_after <= seg.host_t_done
