"""live_view.py and view_data.py, hardware-free and headless (Qt offscreen platform; no window
is shown on screen). The real-device path of live_view is exercised with
histotripsy.Transducer replaced by the SyntheticTransducer stand-in, which records supply calls."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"          # before any Qt import
os.environ.setdefault("HISTO_SKIP_DONE_DIALOG", "1")

import json
import signal

import h5py
import numpy as np
import pytest

from common import array_io as A, config as C, geometry as G, runfile, session
from common import live_view_io as LV
from common.synthetic import SyntheticModel

import live_view
import view_data

PRF = 25.0


@pytest.fixture(scope="module")
def lv_model(element_table):
    ch = A.load_channel_map(max_channels=live_view.SYN_N_CHANNELS)
    return SyntheticModel(ch.xyz_m, ch.sync_lag, element_table["xyz_m"], ~element_table["bad_tx"], n_scatterers=4000,
                          seed=3, scale_event=A.interrogation_event())


@pytest.fixture
def no_hardware(monkeypatch):
    """Any attempt to build the real Transducer fails the test."""
    import histotripsy

    def refuse(*a, **k):
        raise AssertionError("hardware path reached")
    monkeypatch.setattr(histotripsy, "Transducer", refuse, raising=False)
    monkeypatch.setattr(A.TransducerSource, "connect", refuse)


def _run(argv, hook=None, ask=lambda p: "", **kw):
    args = live_view.build_parser().parse_args(argv)
    live_view.check_args(args)
    return live_view.run(args, ask=ask, on_pump=hook, **kw)


# ---- live view: synthetic ---------------------------------------------------------------------
def test_live_view_synthetic_score(no_hardware, lv_model):
    seen = {}

    def hook(pl, src):
        n = pl.proc.n
        if n == 1:
            pl.handle_key("c")
        if 15 <= n <= 20:
            seen.setdefault("home", []).append(pl.proc.last_stats)
        if n == 20:
            pl.handle_key("up")
            pl.handle_key("up")                     # synthetic phantom 1 mm along z
        if n >= 22:
            seen.setdefault("moved", []).append(pl.proc.last_stats)
    r = _run(["--pulses", "26", "--n-cal", "10"], hook, synthetic_kw={"pace": False, "model": lv_model})
    assert r["reason"] == "loop end" and r["pulses"] == 26
    home, moved = seen["home"], seen["moved"]
    energy = float(np.sum(r["plotter"].proc.ref.astype(float) ** 2))
    assert max(s.score for s in home) < 0.01 * energy            # unchanged phantom: noise only
    assert min(s.score for s in moved) > 100 * max(s.score for s in home)
    assert all(s.in_ref is False for s in moved) and home[0].threshold is not None
    assert all(s.peak > 0 and s.clipped == 0 and 130 < s.echo_us < 230 for s in home)
    t = r["src"].t
    acq = [d for m, d in t.programs["live_view"] if m == "beginDataAcq"]
    assert acq and all(d["transfer_data"] == "now" for d in acq)
    assert t.supply_log == [] and t.deleted


def test_live_view_reference_key_and_quit(no_hardware, lv_model):
    def hook(pl, src):
        if pl.proc.n == 3:
            pl.handle_key("r")
        if pl.proc.n == 6:
            pl.handle_key("q")
    r = _run(["--event", "rim3", "--pulses", "50"], hook, synthetic_kw={"pace": False, "model": lv_model})
    assert r["reason"] == "key" and r["pulses"] == 6
    st = r["stats"]
    assert np.isfinite(st.score) and st.threshold is None and st.in_ref is None
    assert r["src"].t.event.name == "rim3"


def test_live_view_window_close_stops(no_hardware, lv_model):
    def hook(pl, src):
        if pl.proc.n == 2:
            pl.win.close()
    r = _run(["--pulses", "50"], hook, synthetic_kw={"pace": False, "model": lv_model})
    assert r["reason"] == "window closed"


def test_live_view_event_selection_and_refusals():
    ev = live_view.select_event("interrogation", 10.0, rx_start_us=150, rx_dur_us=120, gain_db=12)
    assert ev.rx_start_s == pytest.approx(150e-6) and ev.n_samples == 600 and ev.gain_db == 12 and ev.trigger
    assert live_view.select_event("2", 10.0).name == "rim2" and live_view.select_event("full", 10.0).name == "full"
    with pytest.raises(SystemExit):
        live_view.select_event("rim9", 10.0)
    for bad in (["--power-supply", "--ps-voltage", "1", "--ps-current", "1"], ["--array", "--power-supply"],
                ["--rate", "100"], ["--gain-db", "40"]):
        with pytest.raises(SystemExit):
            live_view.main(bad)
    A.allow_high_ct(False)
    with pytest.raises(ValueError, match="allow-high-ct"):
        live_view.select_event("interrogation", 10.0, ct_us=2.5).validate()
    assert live_view.main(["--ct-us", "3.0", "--allow-high-ct"]) == 1        # refused before any source exists
    A.allow_high_ct(False)
    assert list(live_view.parse_elements("0-3,10")) == [0, 1, 2, 3, 10]


# ---- live view: the real-device code path with a stand-in Transducer ------------------------------
class Boom(RuntimeError):
    pass


@pytest.fixture
def fake_transducer(monkeypatch, lv_model):
    """histotripsy.Transducer -> SyntheticTransducer (records supply calls); one-run-per-process reset."""
    import histotripsy
    made = []

    def factory(user_class):
        t = LV.SyntheticTransducer(user_class, A.load_channel_map(elements=user_class.elements), model=lv_model,
                                   pace=False)
        made.append(t)
        return t
    monkeypatch.setattr(histotripsy, "Transducer", factory, raising=False)
    monkeypatch.setattr(session, "_REAL_RUN_CLAIMED", None)
    return made


HV = ["--array", "--power-supply", "--ps-voltage", "1", "--ps-current", "0.1",
      "--elements", ",".join(str(e) for e in A.load_channel_map(max_channels=live_view.SYN_N_CHANNELS).element)]


@pytest.mark.parametrize("how", ["end", "key", "exception", "ctrl_c", "not_enabled"])
def test_live_view_supply_off_on_every_exit(fake_transducer, how):
    prompts = []
    handler_before = signal.getsignal(signal.SIGINT)

    def ask(p):
        prompts.append(p)
        return "nope" if how == "not_enabled" else C.ENABLE_WORD

    def hook(pl, src):
        assert src.t.supply_log[-1] == "on"                      # on only while the loop runs
        if pl.proc.n == 3:
            if how == "key":
                pl.handle_key("esc")
            elif how == "exception":
                raise Boom("injected")
            elif how == "ctrl_c":
                signal.raise_signal(signal.SIGINT)
    if how == "exception":
        with pytest.raises(Boom):
            _run(HV + ["--pulses", "8"], hook, ask)
    elif how in ("ctrl_c", "not_enabled"):
        assert live_view.main(HV + ["--pulses", "8"], ask=ask, on_pump=hook) == 1
    else:
        _run(HV + ["--pulses", "8"], hook, ask)
    t = fake_transducer[0]
    log = t.supply_log
    assert log[:4] == ["connect", ("V", 1.0), ("A", 0.1), "off"]   # forced off right after connect
    assert log[-1] == "off" and t.deleted                          # off and torn down on every path
    assert len(prompts) == 1 and C.ENABLE_WORD in prompts[0]
    if how == "not_enabled":
        assert "on" not in log and t.n_pulses == 0
    else:
        on = log.index("on")
        assert "off" in log[on:]
        assert t.n_pulses == (8 if how == "end" else 3)
        if how != "end":
            assert ("endCurrentExecution",) in t.calls          # the running loop was ended before terminateProgram
    assert signal.getsignal(signal.SIGINT) is handler_before                # SigintGuard restored


def test_live_view_cold_array_never_contacts_supply(fake_transducer):
    _run(HV[:1] + HV[-2:] + ["--pulses", "4"])
    t = fake_transducer[0]
    assert t.supply_log == [] and t.n_pulses == 4 and t.deleted


# ---- run files for the viewer ----------------------------------------------------------------------
def _make_run(d, mode, channels_small, element_table, fake_cal, name):
    cal = d / "calibration.json"
    if not cal.exists():
        cal.write_text(json.dumps(fake_cal))
    ev = A.interrogation_event()
    model = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"],
                           ~element_table["bad_tx"], n_scatterers=4000, seed=5, scale_event=ev)
    tr = G.excursion((0, 0, 1), dist_m=0.002, speed_m_s=0.01, hold_s=0.5, repeats=1)
    phases = [session.PhaseSpec("reference", "reference", tr, [ev], PRF, mode=mode),
              session.PhaseSpec("test", "test", tr, [ev], PRF, reference_phase="reference", mode=mode)]
    out = str(d / name)
    session.run("viewtest", phases, session.Devices(n_channels=16, synthetic_model=model), str(cal), out_path=out)
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory, channels_small, element_table, fake_cal):
    d = tmp_path_factory.mktemp("views")
    raw = _make_run(d, C.MODE_RAW, channels_small, element_table, fake_cal, "viewtest_m1-abc_raw_25hz_101500.h5")
    live = _make_run(d, C.MODE_LIVE, channels_small, element_table, fake_cal, "viewtest_m1-abc_live_25hz_101600.h5")
    return {"dir": d, "raw": raw, "live": live}


@pytest.fixture
def wfs_reads(monkeypatch):
    """Record every read of a waveform dataset: (dataset name, pulses returned)."""
    reads = []
    orig = h5py.Dataset.__getitem__

    def counting(self, sel):
        out = orig(self, sel)
        if "/wfs/" in self.name:
            n = 1 if np.ndim(out) == len(self.shape) - 1 else (len(out) if np.ndim(out) else 0)
            reads.append((self.name, n))
        return out
    monkeypatch.setattr(h5py.Dataset, "__getitem__", counting)
    return reads


def test_summary_raw_and_live(runs, capsys):
    for mode in ("raw", "live"):
        before = {p: os.path.getmtime(p) for p in (runs["raw"], runs["live"])}
        assert view_data.main([runs[mode], "--summary"]) == 0
        out = capsys.readouterr().out
        assert "experiment viewtest" in out and "reference" in out and "test" in out and f" {mode} " in out
        assert "calibration: robot_host fake" in out and "events: interrogation" in out
        if mode == "live":
            assert "live reference: pulse" in out
        assert before == {p: os.path.getmtime(p) for p in (runs["raw"], runs["live"])}   # never modified


def test_lazy_pulse_reads_raw(runs, wfs_reads, monkeypatch):
    m = view_data.RunModel(runs["raw"])
    try:
        view_data.run_summary(runs["raw"])
        assert wfs_reads == []                                           # summary reads no waveform
        n = m.n_pulses("test", "interrogation")
        assert n > 20
        rec = m.pulse("test", "interrogation", 7)
        assert rec.shape == (16, 400) and rec.dtype == np.int16
        assert wfs_reads == [("/phases/test/wfs/interrogation", 1)]
        with runfile.RunFile(runs["raw"]) as rf:
            assert np.array_equal(rec, rf.phase("test").wfs("interrogation", slice(7, 8))[0])
        wfs_reads.clear()
        monkeypatch.setattr(view_data, "SCORE_MAX_BYTES", 16 * 400 * 2 * (n // 4))   # force subsampling
        monkeypatch.setattr(view_data, "VIEW_REF_MAX_PULSES", 8)
        monkeypatch.setattr(view_data, "SCORE_CHUNK", 3)
        tl = m.timeline("test", "interrogation")
        test_reads = [k for nm, k in wfs_reads if nm.startswith("/phases/test/")]
        ref_reads = [k for nm, k in wfs_reads if nm.startswith("/phases/reference/")]
        assert tl["stride"] >= 4 and len(tl["score"]) == len(tl["idx"]) < n / 3
        assert max(test_reads) <= 3 and sum(test_reads) == len(tl["idx"]) < n    # chunked, never the whole dataset
        assert sum(ref_reads) <= 8
        assert np.isfinite(tl["score"]).all() and tl["threshold"] is not None
        assert np.nanmax(tl["trans_mm"]) > 1.0 and np.isfinite(tl["t_s"]).all()  # logged motion on the same axis
        assert m.timeline("test", "interrogation") is tl                     # cached
    finally:
        m.close()


def test_live_run_timeline(runs, wfs_reads):
    m = view_data.RunModel(runs["live"])
    try:
        assert m.wave_events("test") == [] and m.wave_phase("test") == "reference"
        tl = m.timeline("test", "interrogation")
        with runfile.RunFile(runs["live"]) as rf:
            stored = rf.phase("test").live["score"]
        assert np.array_equal(tl["score"], stored) and (tl["idx"] == -1).all()
        assert not [r for r in wfs_reads if r[0].startswith("/phases/test/")]
        wf, d_set, note = m.reference("test", "interrogation")
        assert wf.shape == (16, 400) and "live reference" in note and tl["threshold"] is not None
        assert np.nanmax(tl["score"]) > 10 * np.nanmin(tl["score"])
        rec = m.pulse("reference", "interrogation", 2)
        assert rec.shape == (16, 400)
    finally:
        m.close()


def test_run_window_offscreen(runs, wfs_reads):
    for mode in ("raw", "live"):
        m = view_data.RunModel(runs[mode])
        try:
            w = view_data.build_run_window(m, pulse=3)
            assert w.wphase == ("test" if mode == "raw" else "reference") and w.i == 3
            wfs_reads.clear()
            w.key("right")
            w.key("right", shift=True)
            assert w.i == 14
            assert all(k == 1 for _, k in wfs_reads)                       # one pulse per read while browsing
            w.key("x")
            assert w.diff
            w.key("end")
            assert w.i == m.n_pulses(w.wphase, "interrogation") - 1
            w.key("pgdown")
            assert w.phase == "reference"
            w.key("t")
            w.key("f")
            w.key("r")
            w.key("q")
        finally:
            m.close()


def test_folder_table(runs, capsys):
    rows = view_data.folder_rows(str(runs["dir"]))
    assert [r["name"] for r in rows] == sorted(os.path.basename(runs[k]) for k in ("raw", "live"))
    by = {r["modes"]: r for r in rows}
    assert by["raw"]["paired_with"] == os.path.basename(runs["live"])
    assert by["live"]["paired_with"] == os.path.basename(runs["raw"])
    assert all(r["phases"] == 2 and r["duration_s"] > 1 and not r["aborted"] for r in rows)
    assert view_data.main([str(runs["dir"]), "--summary"]) == 0
    out = capsys.readouterr().out
    assert "paired with" in out and "viewtest" in out
    assert view_data.main([str(runs["dir"]), "--open", "2", "--summary"]) == 0
    assert "phases:" in capsys.readouterr().out


def test_checkout_json(tmp_path, capsys):
    import hw_checkout
    day = tmp_path / "checkout"
    rms = np.r_[np.linspace(50, 5, 30), np.full(20, 4.0)]
    hw_checkout.write_result(str(day), "reverb", {"quiet_after_s": 3e-4, "noise": 4.0, "rms": rms, "bin_s": 1e-5},
                             {"array": "real", "power_supply": True, "ps_voltage": 20, "ps_current": 1})
    hw_checkout.write_result(str(day), "live_check", {"n": 20, "ch_rel_max": 1e-8, "board_rel_max": 1e-8,
                                                      "score_rel_max": 1e-8, "n_invalid": 0, "mapping_ok": True},
                             {"array": "real", "power_supply": False})
    assert view_data.kind_of(str(day)) == "checkout_folder"
    assert view_data.main([str(day), "--summary"]) == 0
    out = capsys.readouterr().out
    assert "reverb" in out and "quiet after 300 us" in out and "slot mapping OK" in out and "[50 values" in out
    paths = view_data.checkout_files_in(str(day))
    curves = view_data.checkout_curves(paths)
    assert len(curves) == 1 and curves[0]["x"][0] == pytest.approx(5.0) and len(curves[0]["y"]) == 50
    w = view_data.build_curve_window(curves)
    assert w is not None
    assert view_data.main([paths[0], "--summary"]) == 0
