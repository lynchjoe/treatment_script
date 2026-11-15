"""Second-pass layer features: live mode, streamed raw mode, modes/rates, paired runs, timing,
reference rules, synthetic fixes. All synthetic; nothing touches hardware."""

import json
import os

import numpy as np
import pytest

from common import array_io as A, calibration, config as C, events as EV, geometry as G, runfile, session, sync
from common import vpets as V
from common.synthetic import SyntheticModel

PRF = 25.0


def _model(ch, el, seed=4, **kw):
    return SyntheticModel(ch.xyz_m, ch.sync_lag, el["xyz_m"], ~el["bad_tx"], n_scatterers=4000, seed=seed,
                          scale_event=A.interrogation_event(), **kw)


# ---- modes, rates, names -----------------------------------------------------------------
def test_event_list_modes_and_rates():
    assert [e.name for e in EV.event_list(100, C.MODE_LIVE)] == ["interrogation"]
    raw = EV.event_list(C.RAW_FAST_HZ, C.MODE_RAW)
    assert raw[0].name == "interrogation" and len(raw) > 1
    assert [e.name for e in EV.event_list(10, C.MODE_RAW, speckle=False)] == ["interrogation"]
    assert [e.name for e in EV.full_event_list(10)] == [e.name for e in EV.event_list(10, C.MODE_RAW)]
    assert EV.rates(C.MODE_LIVE) == (100.0, 10.0) and EV.rates(C.MODE_RAW) == (C.RAW_FAST_HZ, 10.0)
    with pytest.raises(ValueError):
        EV.event_list(10, "both")


def test_paired_names():
    tag = runfile.paired_tag("axial_r1", C.MODE_LIVE, 100)
    assert tag == "axial_r1_live_100hz"
    assert runfile.parse_paired_name(f"/x/exp1_{tag}_101502.h5") == {"motion_id": "axial_r1", "mode": "live",
                                                                       "prf_hz": 100.0}
    assert runfile.parse_paired_name("/x/exp2_closed_loop_ell_raw_50hz_101502.h5", "exp2_closed_loop")["motion_id"] == "ell"
    with pytest.raises(ValueError):
        runfile.paired_tag("a b", C.MODE_RAW, 10)


def test_trajectory_hash():
    a = G.excursion((0, 0, 1), repeats=1, hold_s=0.3)
    b = G.excursion((0, 0, 1), repeats=1, hold_s=0.3)
    c = G.excursion((0, 0, 1), dist_m=0.02, repeats=1, hold_s=0.3)
    assert G.trajectory_hash(a) == G.trajectory_hash(b) != G.trajectory_hash(c)


def test_segment_report_raw_lists():
    for prf in C.RAW_PRFS_HZ:
        r = A.segment_report(EV.event_list(prf, C.MODE_RAW), prf)
        assert r["iterations"] == A.board_max_iterations(EV.event_list(prf, C.MODE_RAW))
        assert r["acq_s"] > 10 and r["transfer_s"] > 0 and 0 < r["duty"] < 1
    n_per, n_seg = A.segment_plan([A.interrogation_event()], 30000, 238, host_limit=False)
    assert n_seg == 1 and n_per == 30000  # no host-RAM cap when streamed


# ---- channel subsets, calibration additions ---------------------------------------------
def test_rim_subset_keeps_speckle_clusters():
    from common import speckle_events as SE
    for k in range(8):
        assert np.array_equal(A.rim_cluster_elements(k), SE.rim_cluster(k))
    ch = A.load_channel_map(max_channels=64, subset="rim")
    allc = set().union(*[set(SE.rim_cluster(k)) for k in range(8)])
    assert len(ch) == 64 and allc <= set(ch.element.tolist())
    assert ch.reg_idx is not None and ch.tx_dead == (17,)
    ex = A.load_channel_map(elements=[0, 1, 2])
    assert list(ex.element) == [0, 1, 2]
    with pytest.raises(ValueError):
        A.load_channel_map(elements=[37])          # BadRx
    with pytest.raises(ValueError):
        A.load_channel_map(max_channels=20, subset="rim")


def test_calibration_optional_keys(fake_cal):
    c = dict(fake_cal, phantom_sound_speed_m_s=1540.0, speckle_t_sys_s=2e-6, tx_dead_elements=[17, 40])
    calibration.validate(c)
    assert calibration.tx_dead(c) == (17, 40) and calibration.tx_dead(fake_cal) == (17,)
    for bad in ({"phantom_sound_speed_m_s": 340.0}, {"speckle_t_sys_s": 0.1}, {"tx_dead_elements": [300]}):
        with pytest.raises(calibration.CalibrationError):
            calibration.validate(dict(fake_cal, **bad))
    src = A.SyntheticSource(A.load_channel_map(max_channels=8, tx_dead=(17, 40)), realtime=False)
    src.connect()
    assert not src.model.tx_ok[17] and not src.model.tx_ok[40] and src.model.tx_ok[41]


# ---- vpets additions ----------------------------------------------------------------------
def test_blockwise_distance_matrix_and_subsample(rng, tmp_path):
    import h5py
    w = rng.integers(-2048, 2048, (40, 37, 60)).astype(np.int16)
    full = np.array([[np.sum((w[i].astype(np.int64) - w[j]) ** 2) for j in range(40)] for i in range(40)], float)
    assert np.array_equal(V.distance_matrix(w, ch_block=5), full)
    with h5py.File(tmp_path / "w.h5", "w") as f:
        f["w"] = w
        a = V.make_reference(f["w"], np.arange(5, 35))
    b = V.make_reference(w, np.arange(5, 35))
    assert a.index == b.index and np.array_equal(a.d_set, b.d_set)
    s = V.make_reference(w, max_n=10)
    assert len(s.set_idx) == 10 and len(s.d_set) == 9


def test_home_medoid_and_reference_pose(channels_small, model_small):
    ev = A.interrogation_event()
    n_d, n_h = 30, 10
    p = np.zeros((n_d + n_h, 3))
    p[:n_d, 2] = 0.3e-3                                     # most of the set slightly displaced
    R = np.repeat(np.eye(3)[None], n_d + n_h, 0)
    w = model_small.render(ev, p, R, rng=np.random.default_rng(2))
    med = V.choose_reference(w, "medoid")
    home = V.choose_reference(w, "home_medoid", p, R, tol_m=0.1e-3, tol_rad=1e-3)
    assert med.index < n_d and home.index >= n_d and home.rule == "home_medoid" and home.n_candidates == n_h
    pr, Rr = V.reference_pose(home, p, R)
    assert np.allclose(pr, 0) and len(home.d_set) == n_d + n_h - 1


# ---- live mode -----------------------------------------------------------------------------
def test_board_norms_equal_vpets(channels_small, model_small):
    ev = A.interrogation_event()
    p = np.zeros((12, 3))
    p[:, 0] = np.linspace(0, 1e-3, 12)
    w = model_small.render(ev, p, np.repeat(np.eye(3)[None], 12, 0))
    ref = w[0]
    bv = A.board_norms(w, ref, channels_small)
    exact_ch = np.einsum("ncs,ncs->nc", *(2 * [w.astype(np.int64) - ref.astype(np.int64)]))
    assert np.array_equal(A.live_ch_vals(bv, channels_small), exact_ch.astype(np.float32))
    score = A.live_score(bv)
    host = V.sq_distance(w, ref)
    assert np.allclose(score, host, rtol=1e-6, atol=0) and score[0] == 0
    assert np.isnan(bv[:, 33, 8]).all()                      # trigger board: no result


def test_live_scores_equal_raw_scores_same_pulses(channels_small, model_small):
    """Live board norms vs vpets on the raw waveforms of the SAME synthetic pulses (live_check)."""
    import hw_checkout
    src = A.SyntheticSource(channels_small, realtime=False, model=model_small)
    src.connect()
    src.pose_at = lambda t: (np.column_stack([np.zeros(len(t)), np.zeros(len(t)), 1e-3 * np.sin(np.asarray(t))]),
                             np.repeat(np.eye(3)[None], len(t), 0))
    src.ref_chooser = lambda w, bt: {"index": V.make_reference(w).index, "wf": V.make_reference(w).wf}
    ev = A.interrogation_event()
    src.prepare("r", [ev], 10.0, 15, kind="live_ref")
    src.prepare("c", [ev], 10.0, 12, kind="live_check")
    seg_r = src.run_segment("r", lambda: None)
    seg = src.run_segment("c", lambda: None)
    ref_wf = seg_r.live["reference"]["wf"]
    host = V.sq_distance(seg.live["check_wfs"], ref_wf)
    assert np.allclose(seg.live["score"], host, rtol=1e-6)
    rep = hw_checkout.live_check_report(seg.live, ref_wf, channels_small)
    assert rep["ch_rel_max"] < 1e-6 and rep["score_rel_max"] < 1e-6
    s2 = A.SyntheticSource(channels_small, realtime=False, model=model_small)
    s2.prepare("c", [ev], 10.0, 3, kind="live_test")
    with pytest.raises(RuntimeError, match="live reference"):
        s2.run_segment("c", lambda: None)


@pytest.fixture(scope="module")
def paired_runs(tmp_path_factory, fake_cal, element_table):
    d = tmp_path_factory.mktemp("paired")
    cal = d / "cal.json"
    cal.write_text(json.dumps(fake_cal))
    ch = A.load_channel_map(max_channels=16)
    tr = G.excursion((0, 0, 1), dist_m=0.003, speed_m_s=0.01, hold_s=0.6, repeats=1)
    out = {}
    for mode in (C.MODE_LIVE, C.MODE_RAW):
        phases = [session.PhaseSpec("reference", "reference", tr, EV.event_list(PRF, mode, speckle=False), PRF, mode=mode),
                  session.PhaseSpec("test", "test", tr, EV.event_list(PRF, mode, speckle=False), PRF,
                                    reference_phase="reference", mode=mode)]
        dev = session.Devices(n_channels=16, synthetic_model=_model(ch, element_table), live_ref_rule="home_medoid")
        path = str(d / "new" / "sub" / f"e2e_{runfile.paired_tag('ax', mode, PRF)}.h5")   # folder does not exist yet
        out[mode] = session.run("e2e", phases, dev, str(cal), out_path=path)
    return out


def test_live_run_file(paired_runs):
    with runfile.RunFile(paired_runs[C.MODE_LIVE]) as rf:
        assert rf.attrs["schema"] == runfile.SCHEMA and not rf.attrs["aborted"]
        assert rf.timing["start_latency_s"] == C.SYN_START_LATENCY_S
        ref, test = rf.phase("reference"), rf.phase("test")
        assert ref.mode == test.mode == C.MODE_LIVE
        lr = ref.live_reference
        assert lr["rule"] == "home_medoid" and lr["wf"].shape == (16, 400)
        assert np.linalg.norm(lr["p_m"]) < C.LIVE_HOME_TOL_M
        assert np.array_equal(ref.wfs("interrogation")[lr["index"]], lr["wf"])
        lv = test.live
        n = len(lv["score"])
        assert n == rf.params["phases"]["test"]["n_iter"] and lv["board_vals"].shape == (n, 34, 10)
        assert test.wfs("interrogation").shape[0] == 0           # no test waveforms in live mode
        al = sync.align_phase(rf, "test")
        assert np.abs(al.pulse_host_t - test.table("extra")["true_host_fire_t"]).max() < 1e-6
        r = V.reference_from_live(lr)
        truth = V.truth_moved(al.p_m, al.R, 0.25e-3, np.deg2rad(0.5))
        sw = V.sweep_k_scores(lv["score"], r.d_set, np.array([0.0, 1.0, 2.0]), truth)
        assert np.nanmax(sw["accuracy"]) > 0.85
        # stored host distances of the reference phase equal vpets on the saved waveforms
        d = V.sq_distance(ref.wfs("interrogation"), lr["wf"])
        assert np.array_equal(np.delete(d, lr["index"]), lr["d_set"])


def test_raw_run_streamed_and_paired(paired_runs):
    pair = runfile.check_pair(paired_runs[C.MODE_LIVE], paired_runs[C.MODE_RAW])
    assert pair["same_paths"] and pair["modes"] == (C.MODE_LIVE, C.MODE_RAW)
    with runfile.RunFile(paired_runs[C.MODE_RAW]) as rf:
        t = rf.phase("test")
        n = rf.params["phases"]["test"]["n_iter"]
        assert t.mode == C.MODE_RAW and t.wfs("interrogation").shape == (n, 16, 400)
        assert t.board_t.shape == (n, 16) and len(t.table("extra")["true_host_fire_t"]) == n
        al = sync.align_phase(rf, "test")
        assert np.abs(al.pulse_host_t - t.table("extra")["true_host_fire_t"]).max() < 1e-3
        assert al.report["array_to_host"]["bound_ms"] >= 0


def test_streaming_equals_memory(channels_small, model_small, fake_cal, tmp_path):
    ev = [A.interrogation_event(), A.EventSpec("sub", (A.TxGroup((0, 1, 2), 0.0, 0.3e-6),), rx_start_s=170e-6,
                                               rx_duration_s=40e-6)]
    segs = []
    for sink_mode in (False, True):
        src = A.SyntheticSource(channels_small, realtime=False, model=model_small, seed=5)
        src.connect()
        src.prepare("L", ev, 50.0, 70)
        if sink_mode:
            w = runfile.RunWriter(str(tmp_path / "s.h5"), experiment="x", params={}, calibration=fake_cal,
                                  channels=channels_small, devices={})
            w.begin_phase("p", "test", ev, 50.0, "L", 70, 1)
            seg = src.run_segment("L", lambda: None, sink=w.pulse_sink("p", ev))
            assert seg.wfs == {} and seg.extra["streamed"]
            w.add_segment("p", seg)
            w.close()
        else:
            seg = src.run_segment("L", lambda: None)
        segs.append(seg)
    with runfile.RunFile(str(tmp_path / "s.h5")) as rf:
        p = rf.phase("p")
        for e in ev:
            assert np.array_equal(p.wfs(e.name), segs[0].wfs[e.name])
        assert np.array_equal(p.board_t, segs[0].board_t) and len(p.event_index) == 140


def test_render_at_fire_time(channels_small, model_small):
    pad = 7.75e-3
    ev = [A.interrogation_event(), A.EventSpec("late", (A.TxGroup((0, 1), pad, 0.3e-6),), rx_start_s=pad + 150e-6,
                                               rx_duration_s=40e-6)]
    src = A.SyntheticSource(channels_small, realtime=False, model=model_small)
    t = src.fire_times(ev, 10.0, np.array([0.0, 0.1]))
    durs = A.iteration_layout(ev, 10.0)
    assert t[1] == pytest.approx(durs[0] + pad) and t[2] == pytest.approx(0.1 + ev[0].tx[0].at_s)


# ---- timing ---------------------------------------------------------------------------------
def test_anchor_fit_skew_and_bound():
    ref_t = 100.0 + np.arange(1000) * 0.01
    one = sync.fit_array_to_host(ref_t, np.array([0]), np.array([5.0]), np.array([5.002]), 0.0)
    assert one.b == 1.0 and one.bound_s == pytest.approx(sync.SKEW_BOUND_PPM * 1e-6 * np.ptp(ref_t))
    x = np.array([100.0, 160.0])
    y = 5.0 + (x - 100.0) * (1 + 50e-6)
    f = sync._anchor_fit(x, y, 60.0, 0.0)
    assert f.b == pytest.approx(1 + 50e-6) and f.bound_s == 0


def test_start_latency_estimator(fake_cal, tmp_path, element_table):
    """Synthetic run with a TRUE start latency of 25 ms while the file assumes 0."""
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(fake_cal))
    ch = A.load_channel_map(max_channels=16)
    tr = G.excursion((0, 0, 1), dist_m=0.004, speed_m_s=0.01, hold_s=0.6, repeats=3)
    ev = EV.event_list(50.0, C.MODE_RAW, speckle=False)
    ph = [session.PhaseSpec("reference", "reference", tr, ev, 50.0),
          session.PhaseSpec("t", "test", tr, ev, 50.0, reference_phase="reference")]
    dev = session.Devices(n_channels=16, synthetic_model=_model(ch, element_table, seed=3), start_latency_s=0.0,
                          syn_start_latency_s=0.025)
    path = session.run("lat", ph, dev, str(cal), out_path=str(tmp_path / "lat.h5"))
    with runfile.RunFile(path) as rf:
        assert rf.timing["start_latency_s"] == 0.0 and rf.timing["synthetic_true_start_latency_s"] == 0.025
        al = sync.align_phase(rf, "t")
        ref = V.make_reference(rf.phase("reference").wfs("interrogation"))
        score = V.sq_distance(rf.phase("t").wfs("interrogation"), ref.wf)
        log = rf.arm_log()
        est = sync.estimate_time_offset(al.pulse_host_t, score, al.arm_host_t, log["p_m"], G.rotvec_to_R(log["rotvec"]))
    print(f"\nlatency estimate {est['offset_s'] * 1e3:.1f} +/- {est['std_s'] * 1e3:.1f} ms (true 25)")
    assert abs(est["offset_s"] - 0.025) < 0.005 and est["std_s"] < 0.008


# ---- session safety -----------------------------------------------------------------------
def test_out_checked_before_devices(cal_path, tmp_path, monkeypatch):
    existing = tmp_path / "x.h5"
    existing.write_bytes(b"keep")

    def boom(*a, **k):
        raise AssertionError("a device was touched")
    monkeypatch.setattr(session.arm_io, "open_arm", boom)
    monkeypatch.setattr(A.SyntheticSource, "connect", boom)
    tr = G.excursion((0, 0, 1), dist_m=0.002, speed_m_s=0.01, hold_s=0.3, repeats=1)
    ph = [session.PhaseSpec("a", "test", tr, [A.interrogation_event()], PRF)]
    with pytest.raises(FileExistsError):
        session.run("x", ph, session.Devices(n_channels=8), cal_path, out_path=str(existing))
    assert existing.read_bytes() == b"keep"


def test_live_phase_order_checked(cal_path, tmp_path):
    tr = G.excursion((0, 0, 1), dist_m=0.002, speed_m_s=0.01, hold_s=0.3, repeats=1)
    ev = EV.event_list(PRF, C.MODE_LIVE)
    bad = [session.PhaseSpec("t", "test", tr, ev, PRF, reference_phase="r", mode=C.MODE_LIVE)]
    with pytest.raises(ValueError, match="most recent live reference"):
        session.run("x", bad, session.Devices(n_channels=8), cal_path, out_path=str(tmp_path / "a.h5"))
    two = [session.PhaseSpec("r", "reference", tr, EV.event_list(PRF, C.MODE_RAW), PRF, mode=C.MODE_LIVE)]
    with pytest.raises(ValueError, match="interrogation event alone"):
        session.run("x", two, session.Devices(n_channels=8), cal_path, out_path=str(tmp_path / "b.h5"))


def test_hw_checkout_combined_steps_dry_run(cal_path, tmp_path, monkeypatch):
    """Smoke test only: latency and pivot_offset are hardware steps (pivot_offset UNTESTED on hardware)."""
    import glob
    import hw_checkout
    monkeypatch.setattr(hw_checkout, "LATENCY_REPEATS", 2)
    monkeypatch.setattr(hw_checkout, "LATENCY_PRF_HZ", 20.0)          # smoke test: fewer synthetic pulses
    monkeypatch.setattr(hw_checkout, "PIVOT_DEG", 0.5)
    monkeypatch.setattr(hw_checkout, "PIVOT_PRF_HZ", 10.0)
    monkeypatch.setattr(runfile, "new_run_path", lambda exp, tag="", base=None: str(tmp_path / f"{exp}.h5"))
    assert hw_checkout.main(["--calibration", cal_path, "--dry-run", "--yes", "--steps", "latency,pivot_offset",
                             "--out-dir", str(tmp_path)]) == 0
    res = {os.path.basename(p).rsplit("_", 1)[0]: json.load(open(p))["result"]
           for p in glob.glob(str(tmp_path / "*" / "*.json"))}
    assert res["latency"]["reported"] in (True, False) and "max_axial_mm" in res["pivot_offset"]
    assert res["pivot_offset"]["untested_on_hardware"]


def test_recorder_live_callbacks(channels_small):
    """The real recorder's live paths against sukesChip's own result struct (no backend)."""
    from types import SimpleNamespace
    from histotripsy.utils.clientObjects.structures import DATAProcResultHeaderMsg_t
    from histotripsy.utils.domain.models import TransferType
    rec = A._make_recorder_class()()
    calls = []
    chooser = lambda w, bt: {"index": 3, "wf": w[3]}
    rec.reset(channels_small.element, chooser=chooser, n_samples=500, channels=channels_small)
    n, L = 6, 500
    data = np.zeros((262, n, L), np.int16)
    dp = SimpleNamespace(currentTransferType=TransferType.BULK, data=data, bulkPageIdx=0, bulkMorePages=False,
                         acq_timestamps=np.zeros((262, n)), reclens=np.full((262, n), L), acq_adc_gain_db=np.zeros((262, n)),
                         acq_steering_locs=np.zeros((262, n, 3), np.float32), rcvIdx=np.arange(260),
                         setLongtermRefWf=lambda *a: calls.append(("ref", a)),
                         _notifyBackend=lambda m: calls.append(("resume", int(m.u8[0]))))
    rec.dataProc = dp
    rec.onData()
    dp.currentTransferType = TransferType.REALTIME
    dp.headers = (0, 0, 0, 0)
    dp.commandSyncHeader = [SimpleNamespace(host_data_ops=C.LIVE_HOST_OP_IDENTIFY)]
    dp.checkIfServerReplyRequired = lambda: True
    dp.plsN = 6
    rec.onData()
    assert calls[0] == ("ref", (0, 3, 500)) and calls[1][0] == "resume" and rec.live_ref["index"] == 3
    hdrs = []
    for b in range(34):
        h = DATAProcResultHeaderMsg_t()
        h.header_subcase = 1 if b < 33 else 0
        for k in range(10):
            h.f[k] = b * 10 + k
        hdrs.append(h)
    dp.cliProcHeaders = hdrs
    assert rec.onDataProcRes() is True
    t, pls, vals = rec.results[0]
    assert vals.shape == (34, 10) and vals[5, 8] == 58 and np.isnan(vals[33]).all()
    assert A.live_score(vals[None])[0] == sum(b * 10 + 8 for b in range(33))


def test_rim_channel_count_checked_at_parse():
    import argparse
    ap = argparse.ArgumentParser()
    session.add_device_args(ap)
    with pytest.raises(SystemExit, match="rim-cluster"):
        session.devices_from_args(ap.parse_args(["--calibration", "c.json", "--channel-set", "rim", "--channels", "32"]))
    assert session.devices_from_args(ap.parse_args(["--calibration", "c.json", "--channel-set", "rim", "--channels", "64"])).n_channels == 64
