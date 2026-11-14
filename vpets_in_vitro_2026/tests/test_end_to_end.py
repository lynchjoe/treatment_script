"""Synthetic excursion run through session -> HDF5 -> read back -> sync -> VPETS score."""

import json

import numpy as np
import pytest

from common import array_io as A, config as C, geometry as G, runfile, session, sync, vpets as V
from common.synthetic import SyntheticModel

PRF = 25.0


@pytest.fixture(scope="module")
def run_path(tmp_path_factory, fake_cal, channels_small, element_table):
    d = tmp_path_factory.mktemp("e2e")
    cal = d / "calibration.json"
    cal.write_text(json.dumps(fake_cal))
    ev = A.interrogation_event()
    model = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"],
                           ~element_table["bad_tx"], n_scatterers=4000, seed=2, scale_event=ev)
    tr = G.excursion((0, 0, 1), dist_m=0.003, speed_m_s=0.01, hold_s=0.8, repeats=1)
    phases = [session.PhaseSpec("reference", "reference", tr, [ev], PRF),
              session.PhaseSpec("test", "test", tr, [ev], PRF, reference_phase="reference")]
    dev = session.Devices(n_channels=16, synthetic_model=model)
    out = str(d / "run.h5")
    path = session.run("e2e", phases, dev, str(cal), out_path=out, params={"note": "test"})
    assert path == out
    return path


def test_file_contents(run_path, channels_small):
    with runfile.RunFile(run_path) as rf:
        assert rf.phase_names == ["reference", "test"]
        assert not rf.attrs["aborted"]
        assert rf.git["sukesChip"]["commit"] and rf.git["armctl"]["commit"]
        assert rf.devices["arm"] == "fake" and rf.params["note"] == "test"
        assert np.array_equal(rf.channels.element, channels_small.element)
        ph = rf.phase("test")
        assert ph.reference_phase == "reference" and ph.events[0] == A.interrogation_event()
        w = ph.wfs("interrogation")
        n = len(w)
        assert w.dtype == np.int16 and w.shape[1:] == (16, 400)
        assert n == rf.params["phases"]["test"]["n_per"] * rf.params["phases"]["test"]["n_seg"]
        assert ph.board_t.shape == (n, 16) and len(ph.event_index) == n
        assert ph.stream_result["reason"] == "done" and ph.stream_result["settled"]
        log = rf.arm_log()
        # rendering holds the GIL in bursts, so the logger can miss a fake packet now and then (reported, not hidden)
        assert log["packet_report"]["ctrl_dropped"] <= 0.01 * log["packet_report"]["n_packets"]
        assert log["p_m"].shape == (len(log["host_t"]), 3)
        assert np.isfinite(log["commanded_tcp"]).all(axis=1).mean() > 0.5  # most packets had a setpoint in effect
        assert "tcp" in ph.table("trajectory")


def test_diagnostic_datasets(run_path):
    """Logger lag per arm-log row and the main-loop stall table are written on every run."""
    with runfile.RunFile(run_path) as rf:
        log = rf.arm_log()
        lag = log["logger_lag_s"]
        assert lag.dtype == np.float32 and lag.shape == log["host_t"].shape
        assert np.all(lag >= 0) and np.median(lag) < 0.008
        g = rf.f["diagnostics/main_loop_stalls"]
        assert g["host_t"].shape == g["dur_s"].shape and g["host_t"].ndim == 1
        assert np.all(g["dur_s"][()] > C.LOOP_STALL_S)
        assert g.attrs["threshold_s"] == C.LOOP_STALL_S and g.attrs["n_iterations"] > 0
        assert g.attrs["n_total"] >= len(g["host_t"])


def test_sync_and_score(run_path):
    with runfile.RunFile(run_path) as rf:
        al = sync.align_phase(rf, "test", start_latency_s=C.SYN_START_LATENCY_S)
        ex = rf.phase("test").table("extra")
        dt = al.pulse_host_t - ex["true_host_fire_t"]
        assert np.abs(dt).max() < 1e-3
        assert np.nanmax(np.linalg.norm(al.p_m - ex["true_p"], axis=1)) < 1e-4
        assert np.isfinite(al.report["controller_to_host"]["skew_ppm"])  # fake clock fidelity is not tested

        ref = V.make_reference(rf.phase("reference").wfs("interrogation"))
        test_w = rf.phase("test").wfs("interrogation")
        sc = V.scores(test_w, [ref])
        truth = V.truth_moved(al.p_m, al.R, 0.25e-3, np.deg2rad(0.5))
        assert 0.2 < truth.mean() < 0.8
        m = V.metrics_at_specificity(sc[:, 0], truth, 0.9)
        print(f"\nmatched specificity 0.9: {m}")
        assert m["sensitivity"] > 0.8
        sw = V.sweep_k(sc, [ref], np.linspace(-1, 3, 9), truth)
        assert np.nanmax(sw["accuracy"]) > 0.85


def test_session_refusals(tmp_path, cal_path):
    ev = A.interrogation_event()
    tr = G.excursion((0, 0, 1), dist_m=0.003, speed_m_s=0.01, hold_s=0.3, repeats=1)
    ph = [session.PhaseSpec("a", "test", tr, [ev], PRF)]
    from common.calibration import CalibrationError
    with pytest.raises(CalibrationError, match="dry_run"):
        session.run("x", ph, session.Devices(arm_host="192.0.2.1"), cal_path, out_path=str(tmp_path / "a.h5"))
    with pytest.raises(CalibrationError, match="no calibration"):
        session.run("x", ph, session.Devices(), str(tmp_path / "none.json"), out_path=str(tmp_path / "b.h5"))
    big = G.excursion((0, 0, 1), dist_m=0.04, repeats=1)
    with pytest.raises(G.EnvelopeError):
        session.run("x", [session.PhaseSpec("a", "test", big, [ev], PRF)], session.Devices(), cal_path,
                    out_path=str(tmp_path / "c.h5"))
    not_home = G.hold(np.array([0, 0, 0.001]), np.eye(3), 0.5)
    with pytest.raises(G.EnvelopeError, match="home"):
        session.run("x", [session.PhaseSpec("a", "test", not_home, [ev], PRF)], session.Devices(), cal_path,
                    out_path=str(tmp_path / "d.h5"))
    import argparse
    ap = argparse.ArgumentParser()
    session.add_device_args(ap)
    with pytest.raises(SystemExit, match="--array"):
        session.devices_from_args(ap.parse_args(["--calibration", "c.json", "--power-supply", "--ps-voltage", "40", "--ps-current", "5"]))
    with pytest.raises(SystemExit, match="no defaults"):
        session.devices_from_args(ap.parse_args(["--calibration", "c.json", "--array", "--power-supply"]))
    with pytest.raises(SystemExit):                      # --calibration has no default
        ap.parse_args(["--array"])
    for p in "abcd":
        assert not (tmp_path / f"{p}.h5").exists()


def test_runfile_never_overwrites(tmp_path, fake_cal, channels_small):
    p = tmp_path / "r.h5"
    p.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        runfile.RunWriter(str(p), experiment="x", params={}, calibration=fake_cal, channels=channels_small, devices={})
    assert p.read_bytes() == b"x"
