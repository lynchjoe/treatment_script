"""exp4 speckle tracking: event rules, conditioning, estimator against the synthetic source, analysis
end to end. Hardware-free.

Records are rendered directly with SyntheticModel on the 56 rim-cluster channels (the layer's
``n_channels`` subset keeps every ~8th element and breaks the 7-element clusters) and a dense
local phantom (the default 5 scatterers / cm^3 leaves < 1 per full-aperture resolution cell).
"""

import json

import numpy as np
import pytest

from common import array_io as A, config as C, events as EV, geometry as G, session, speckle as S
from common import speckle_events as SE
from common.synthetic import SyntheticModel

SPEC_CLUSTERS = {0: {161, 162, 192, 193, 194, 220, 221}, 1: {90, 129, 130, 131, 165, 166, 198},
                 2: {62, 63, 95, 96, 97, 136, 137}, 3: {101, 142, 143, 173, 174, 202, 203},
                 4: {146, 177, 178, 179, 208, 209, 233}, 5: {73, 109, 110, 149, 150, 151, 183},
                 6: {47, 48, 77, 78, 79, 115, 116}, 7: {121, 122, 123, 156, 157, 158, 188}}   # SPEC C.1 table
DENSITY_M3 = 20e6          # scatterers / m^3 (20 per cm^3)
RADIUS_M = 0.025           # m


# ---- fixtures -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def el():
    return A.load_element_table()


@pytest.fixture(scope="module")
def rim_channels():
    cm = A.load_channel_map()
    keep = np.isin(cm.element, sorted(set().union(*SPEC_CLUSTERS.values())))
    return A.ChannelMap(cm.element[keep], cm.xyz_m[keep], cm.board[keep], cm.sync_lag[keep])


@pytest.fixture(scope="module")
def model(rim_channels, el):
    rng = np.random.default_rng(7)
    n = int(DENSITY_M3 * 4 / 3 * np.pi * RADIUS_M ** 3)
    q = rng.uniform(-1, 1, (2 * n, 3)) * RADIUS_M
    q = q[np.linalg.norm(q, axis=1) < RADIUS_M][:n]
    return SyntheticModel(rim_channels.xyz_m, rim_channels.sync_lag, el["xyz_m"], SE.usable_masks()[0],
                          scatterers=(q, rng.normal(0, 1, len(q))), active_radius_m=RADIUS_M - 0.003,
                          scale_event=A.interrogation_event())


def render(model, events, pos_fn, t_iter, fo):
    """Records of each event at its own fire time; pos_fn(t) -> (p (n,3), R (n,3,3))."""
    W = {}
    for i, (nm, e) in enumerate(events.items()):
        p, R = pos_fn(t_iter + fo[nm])
        W[nm] = model.render(e, p, R, rng=np.random.default_rng(100 + i))
    return W


def setup(model, rim_channels, el, prf, pos_fn, n, names=None):
    allev = EV.full_event_list(prf)
    fo = dict(zip([e.name for e in allev], SE.fire_offsets(allev, prf)))
    evs = {e.name: e for e in allev if e.name.startswith("rim") or (names and e.name in names)}
    t_iter = np.arange(n) / prf
    W = render(model, evs, pos_fn, t_iter, fo)
    tx_ok = SE.usable_masks()[0]
    modes, skipped = S.build_modes(evs, el["xyz_m"], tx_ok, rim_channels.element)
    pairs = S.doublet_looks(evs, el["xyz_m"], tx_ok, rim_channels.element)
    looks = [lk for m in modes for lk in m.looks] + [lk for p in pairs for lk in p]
    bank = S.LookBank(lambda nm: W[nm], evs, rim_channels, looks)
    cal = S.calibrate(bank, C.SOUND_SPEED_M_S, ref_frames=np.arange(2))
    tf = {k: t_iter + fo[k] for k in evs}
    return dict(modes={m.name: m for m in modes}, skipped=skipped, bank=bank, cal=cal, tf=tf, pairs=pairs)


def run_mode(ctx, name, v=None):
    m = ctx["modes"][name]
    t = np.mean([ctx["tf"][e] for e in m.events], axis=0)
    return S.track(ctx["bank"], ctx["cal"], m, t, v_doublet=v), t


def still(t):
    return np.zeros((len(t), 3)), np.repeat(np.eye(3)[None], len(t), 0)


# ---- events ---------------------------------------------------------------------------
def test_rim_rule_matches_spec_and_layout():
    assert {k: set(SE.rim_cluster(k)) for k in range(8)} == SPEC_CLUSTERS
    assert all(tuple(A.rim_cluster_elements(k)) == SE.rim_cluster(k) for k in range(8))   # layer "rim" channel set
    good_tx, good_tr = SE.usable_masks()
    for prf in C.RAW_PRFS_HZ:
        n_ev = 13 if SE.wants_repeats(prf) else 9
        ev = SE.build(prf)
        assert len(ev) == n_ev and ev == SE.build(prf)                       # deterministic
        full = EV.event_list(prf, C.MODE_RAW)
        assert [e.name for e in full][:10] == ["interrogation", "rim1", "rim5", "rim3", "rim7", "rim0", "rim4",
                                               "rim2", "rim6", "full"]
        A.iteration_layout(full, prf)                                         # fits in 1/PRF
        for e in ev:
            e.validate()
            assert all(good_tx[list(g.elements)].all() for g in e.tx)
            assert e.n_samples == 400 and e.rx_start_s - e.tx[0].at_s == pytest.approx(120e-6)
            assert not e.trigger and e.tx[0].focus_m is None
        fo = dict(zip([e.name for e in full], SE.fire_offsets(full, prf)))
        if SE.wants_repeats(prf):
            for k in SE.DIAG:
                assert fo[f"rim{k}_rep"] - fo[f"rim{k}"] == pytest.approx(SE.REPEAT_DELAY_S)
        n_per, n_seg = A.segment_plan(full, 10 ** 6, 238, host_limit=False)
        assert n_per / prf > 60                                               # >= 1 min per board segment
    assert SE.wants_repeats(10.0) and not SE.wants_repeats(50.0) and not SE.wants_repeats(100.0)
    assert EV.event_list(100.0, C.MODE_LIVE) == [A.interrogation_event()]
    bytes_50 = sum(2 * e.n_samples * 238 for e in EV.event_list(50.0, C.MODE_RAW))
    assert 1.8e6 < bytes_50 < 2.2e6


def test_spacing_and_bad_element(monkeypatch):
    monkeypatch.setattr(SE, "DELTA_EV_S", 0.5e-3)
    full = EV.event_list(50.0, C.MODE_RAW)
    fo = SE.fire_offsets(full, 50.0)
    assert np.allclose(np.diff(fo), 0.5e-3)
    centre = SE.rim_cluster(3)[0]
    c3 = SE.rim_cluster(3, (17, centre))
    assert centre not in c3 and len(c3) == SE.N_SUB
    assert set(c3) - SPEC_CLUSTERS[3]                                         # next-nearest usable element joined
    assert centre not in SE.build(50.0, (17, centre))[2].tx[0].elements       # rim3 is the third event
    monkeypatch.setattr(SE, "DELTA_EV_S", 0.1e-3)
    with pytest.raises(ValueError):
        SE.build(50.0)


def test_aliasing_margin_50hz(el, model, rim_channels):
    """25 mm/s at 50 Hz: every look's per-interval shift stays below T0/2 (no RF aliasing);
    the RF-only faithful mode tracks without hops."""
    a = {k: S.rx_vector(el["xyz_m"], SE.rim_cluster(k)) for k in range(8)}
    step = 0.025 / 50.0
    worst = {ax: max(abs(2 * a[k] @ u) * step / C.SOUND_SPEED_M_S / S.T0_S for k in range(8))
             for ax, u in (("x", np.eye(3)[0]), ("y", np.eye(3)[1]), ("z", np.eye(3)[2]))}
    print(f"\n50 Hz, 25 mm/s: worst monostatic shift per interval / T0 = {({k: round(v, 3) for k, v in worst.items()})}")
    assert max(worst.values()) < 0.5
    pos = lambda t: (np.c_[0 * t, 0 * t, np.clip(t - 0.04, 0, None) * 0.025], np.repeat(np.eye(3)[None], len(t), 0))
    ctx = setup(model, rim_channels, el, 50.0, pos, 12)
    tr, t = run_mode(ctx, "M1_pernot2004")
    err = tr.D - (pos(t)[0] - pos(t[:1])[0])
    print(f"M1 faithful at 50 Hz: max |err| {np.abs(err).max() * 1e3:.3f} mm over {pos(t)[0][-1, 2] * 1e3:.2f} mm")
    assert np.abs(err).max() < 0.1e-3


def test_readout_cost():
    c = S.readout_cost("x", 8, 2e-3, 1.5e6, 2e-3, 1.8e4, 50.0)
    assert c["max_rate_hz"] == pytest.approx(S.LINK_BYTES_S / 1.5e6) and c["limited_by"] == "link"
    assert c["board_side_max_rate_hz"] > 10 * c["max_rate_hz"]
    ch = A.load_channel_map()
    lk = S.Look(("rim1",), SE.rim_cluster(1), (0, 0, 1), "rim1")
    rf, beams = S.look_readout_bytes([lk], ch, 5e6)
    assert rf == 2 * 7 * int(np.ceil((S.GATE_S + 3 * S.T0_S) * 5e6))
    assert 0 < beams <= 4 * 7 * int(np.ceil((S.GATE_S + 3 * S.T0_S) * 5e6))


# ---- geometry -------------------------------------------------------------------------
def test_conditioning_matches_spec(el):
    a = {k: S.rx_vector(el["xyz_m"], SE.rim_cluster(k)) for k in range(8)}
    mono = {k: 2 * a[k] for k in range(8)}
    c4 = S.conditioning(np.array([mono[k] for k in (1, 3, 5, 7)]))
    assert c4["cond"] == pytest.approx(2.4, abs=0.1)
    assert np.allclose(c4["g"], (1.02, 1.50, 0.63), atol=0.05)                # SPEC B(i) table, monostatic K = 4
    c8 = S.conditioning(np.array(list(mono.values())))
    assert np.allclose(c8["g"], (0.72, 1.06, 0.44), atol=0.05)
    assert S.best_subset(mono, 3) == (2, 5, 7)
    a_full = np.mean(S.unit_dirs(el["xyz_m"][SE.usable_masks()[0]], np.zeros(3)), axis=0)
    bi = S.conditioning(np.array([a_full + a[k] for k in range(8)]))
    assert bi["g"][0] / c8["g"][0] == pytest.approx(2.0, rel=0.05)             # "lateral exactly 2x monostatic"


def test_build_modes_handles_missing_events(el, rim_channels):
    tx_ok = SE.usable_masks()[0]
    evs = {e.name: e for e in EV.full_event_list(100.0)}
    modes, skipped = S.build_modes(evs, el["xyz_m"], tx_ok, rim_channels.element)
    names = {m.name for m in modes}
    assert {"M1_pernot2004", "M2_K8", "M3_K8", "M4_single", "M7_full", "M6_vpets_reuse"} <= names
    assert not any(n.endswith("_dbl") for n in names) and "*_dbl" in skipped
    only = {k: v for k, v in evs.items() if k in ("interrogation", "rim1", "rim5")}
    modes, skipped = S.build_modes(only, el["xyz_m"], tx_ok, rim_channels.element)
    assert {m.name for m in modes} <= {"M6_vpets_reuse"} and "M1*" in skipped
    sub = A.load_channel_map(max_channels=32)                                 # layer subset: clusters broken
    modes, _ = S.build_modes(evs, el["xyz_m"], tx_ok, sub.element)
    assert not any(m.name.startswith(("M1", "M2", "M3")) for m in modes)


# ---- estimator on synthetic records ---------------------------------------------------
def test_translation_precision(model, rim_channels, el):
    """(1) noise-only precision vs the CRLB prediction, and 50 um steps along / across the axis."""
    n = 10
    ctx = setup(model, rim_channels, el, 100.0, still, n)
    out = {}
    for name in ("M2_K4diag", "M2_K8", "M3_K8"):
        tr, _ = run_mode(ctx, name)
        m = ctx["modes"][name]
        Aa = m.rows() / C.SOUND_SPEED_M_S
        rho = np.nanmean(np.where(tr.valid[1:], tr.rho[1:], np.nan), axis=0)
        snr = np.array([ctx["cal"].looks[lk.key].snr for lk in m.looks])
        sig = S.crlb_sigma(rho, snr, S.GATE_S, S.F0_HZ, ctx["cal"].bandwidth)
        pred = np.sqrt(np.diag(np.linalg.inv(Aa.T @ (Aa / sig[:, None] ** 2))))
        meas = tr.D[1:].std(axis=0) + np.abs(tr.D[1:].mean(axis=0))
        out[name] = (pred, meas)
        print(f"\n{name}: CRLB-predicted sd (um) {np.round(pred * 1e6, 3)}, measured |bias|+sd {np.round(meas * 1e6, 3)}")
        assert not tr.failed.any()
        assert np.all(meas < 5e-6) and np.all(meas < 10 * pred)               # few-um noise floor, within 10x CRLB
    for axis in ((0, 0, 1), (1, 0, 0)):
        u = np.array(axis, float)
        ctx = setup(model, rim_channels, el, 100.0,
                    lambda t: (np.round(t * 100)[:, None] * 50e-6 * u, np.repeat(np.eye(3)[None], len(t), 0)), n)
        for name in ("M2_K8", "M3_K8", "M4b_two"):
            tr, t = run_mode(ctx, name)
            truth = np.round(t * 100)[:, None] * 50e-6 * u
            err = tr.D - truth
            print(f"axis {axis} {name}: final error (um) {np.round(err[-1] * 1e6, 2)} over {truth[-1] @ u * 1e3:.2f} mm")
            assert not tr.failed.any()
            assert np.abs(err).max() < 0.05 * 0.45e-3 + 5e-6                   # within 5 % of the 0.45 mm path + 5 um


def test_k_and_mode_behaviour(model, rim_channels, el):
    """(2) noise amplification falls with K; the full-aperture bistatic look over-reads lateral motion."""
    ctx = setup(model, rim_channels, el, 100.0, still, 8)
    sd = {nm: np.linalg.norm(run_mode(ctx, nm)[0].D[1:, :2].std(axis=0)) for nm in ("M2_K3", "M2_K8", "M3_K8")}
    print(f"\nlateral noise sd (um): {({k: round(v * 1e6, 3) for k, v in sd.items()})}")
    assert sd["M2_K8"] < sd["M2_K3"] and sd["M3_K8"] < sd["M2_K3"]
    step = 0.25e-3
    ctx = setup(model, rim_channels, el, 100.0,
                lambda t: (np.c_[np.round(t * 100) * step, 0 * t, 0 * t], np.repeat(np.eye(3)[None], len(t), 0)), 5,
                names=("full",))
    gain = {}
    for nm in ("M2_K8", "M7_full"):
        tr, t = run_mode(ctx, nm)
        gain[nm] = np.polyfit(np.round(t * 100) * step, tr.D[:, 0], 1)[0]
    print(f"x gain (estimate / truth): {({k: round(v, 3) for k, v in gain.items()})}")
    assert abs(gain["M2_K8"] - 1) < 0.1
    assert gain["M7_full"] > 1.1                                             # SPEC B(i): +36-50 % lateral bias


def test_aliasing_10hz_and_doublet(model, rim_channels, el):
    """(3) 25 mm/s axial at 10 Hz: RF-only faithful mode hops; the 10 ms repeats resolve it."""
    v = 0.025
    tr_p = G.excursion((0, 0, 1), dist_m=0.012, speed_m_s=v, accel_m_s2=0.1, hold_s=0.3, repeats=1)
    pos = lambda t: (np.c_[0 * t, 0 * t, np.interp(t, tr_p.t, tr_p.p[:, 2])], np.repeat(np.eye(3)[None], len(t), 0))
    n = int(tr_p.duration_s * 10)
    ctx = setup(model, rim_channels, el, 10.0, pos, n)
    vd = S.doublet_velocity(ctx["bank"], ctx["cal"], ctx["pairs"], ctx["tf"], ctx["tf"])
    res = {}
    for nm in ("M1_pernot2004", "M2_K8", "M2_K8_dbl", "M4b_two_dbl", "M3_K8_dbl"):
        tr, t = run_mode(ctx, nm, vd if nm.endswith("_dbl") else None)
        err = tr.D - pos(t)[0] + pos(t[:1])[0]
        ok = ~tr.failed
        res[nm] = (np.abs(err[ok]).max(), tr.failed.mean(), np.abs(err[-1]).max())
        print(f"{nm:15s} max|err| valid {res[nm][0] * 1e3:.3f} mm, failed {res[nm][1]:.2f}, final {res[nm][2] * 1e3:.3f} mm")
    zmax = np.nanmax(vd[:, 2])
    print(f"doublet peak v_z {zmax * 1e3:.1f} mm/s")
    assert zmax == pytest.approx(v, rel=0.1)
    assert res["M1_pernot2004"][0] > 0.5e-3                                    # aliased (whole-cycle hops)
    for nm in ("M2_K8_dbl", "M4b_two_dbl", "M3_K8_dbl"):
        assert res[nm][2] < 0.2e-3                                            # back home within 0.2 mm
    assert min(res[nm][0] for nm in ("M2_K8_dbl", "M4b_two_dbl", "M3_K8_dbl")) < 0.3e-3


def test_rotation_about_phantom_point(model, rim_channels, el):
    """(4) rotation about the phantom point: track stays near zero; S1 responds through shear only."""
    ang = np.deg2rad(3.0)
    n = 16
    pos = lambda t: (np.zeros((len(t), 3)), G.axis_angle_R(np.tile([1.0, 0, 0], (len(t), 1)),
                                                           np.clip(t * 100 - 1, 0, None) / (n - 2) * ang))
    ctx = setup(model, rim_channels, el, 100.0, pos, n)
    tr, t = run_mode(ctx, "M2_K8")
    looks = ctx["modes"]["M1_pernot2004"].looks
    s240 = S.s1_scores(ctx["bank"], 0, ctx["bank"], ctx["cal"], looks, S.S1_TOL_S)
    s0 = S.s1_scores(ctx["bank"], 0, ctx["bank"], ctx["cal"], looks, 0.0)
    print(f"\nrotation 3 deg: max |D| {np.abs(tr.D).max() * 1e3:.3f} mm; S1 240 ns {s240[1]:.4f} -> {s240[-1]:.4f}; "
          f"S1 zero lag {s0[1]:.4f} -> {s0[-1]:.4f}")
    assert not tr.failed.any()
    assert np.abs(tr.D).max() < 0.05e-3
    assert s240[-1] > 5 * max(s240[1], 1e-4) and s0[-1] >= s240[-1]


# ---- driver and analysis end to end ---------------------------------------------------
@pytest.mark.clock_speedup(2)          # logged-path agreement < 20 um at 25 mm/s: tests/conftest.py docstring
def test_stress_driver_and_paired_analysis(tmp_path, cal_path, el, monkeypatch):
    """Raw + live runs of one commanded path through session.run, the paired analysis, and the
    refusal of a pair whose commanded paths differ."""
    import exp4_speckle_analysis as AN
    import exp4_speckle_stress as X
    with pytest.raises(SystemExit):
        X.main(["--calibration", cal_path, "--axes", "q"])
    monkeypatch.setattr(X, "_REAL_RUNS_IN_PROCESS", 1)
    with pytest.raises(SystemExit, match="one real-device run"):
        X.main(["--calibration", cal_path, "--robot-host", "192.0.2.1"])
    monkeypatch.setattr(X, "_REAL_RUNS_IN_PROCESS", 0)
    ch = A.load_channel_map()
    rng = np.random.default_rng(3)
    q = rng.uniform(-1, 1, (1500, 3)) * 0.015
    q = q[np.linalg.norm(q, axis=1) < 0.015]
    mdl = SyntheticModel(ch.xyz_m, ch.sync_lag, el["xyz_m"], ~el["bad_tx"], scatterers=(q, rng.normal(0, 1, len(q))),
                         active_radius_m=0.014, scale_event=A.interrogation_event())
    monkeypatch.setattr(X, "REF_CYCLES", 1)
    monkeypatch.setattr(X, "HOLD_S", 0.4)
    monkeypatch.setattr(X, "DIST_M", 0.003)
    paths = {}
    for mode in (C.MODE_RAW, C.MODE_LIVE):
        ph = X.phases(("z",), (0.025,), mode)
        X.check_one_segment(ph, 238)
        paths[mode] = str(tmp_path / f"exp4_stress-z-25mms_{mode}_10hz.h5")
        session.run("exp4", ph, session.Devices(synthetic_model=mdl), cal_path, paths[mode])
    monkeypatch.setattr(X, "DIST_M", 0.002)                                 # a different commanded path, same name
    other = str(tmp_path / "other" / "exp4_stress-z-25mms_live_10hz.h5")
    session.run("exp4", X.phases(("z",), (0.025,), C.MODE_LIVE), session.Devices(synthetic_model=mdl), cal_path, other)
    od = tmp_path / "fig"
    assert AN.main([paths["raw"], paths["live"], other, "--out", str(od),
                    "--modes", "M1_pernot2004,M2_K8,M2_K8_dbl,M4b_two"]) == 0
    js = json.loads((od / "exp4_summary.json").read_text())
    raw = js["runs"][paths["raw"]]["phases"][0]
    assert set(raw["tracks"]) == {"M1_pernot2004", "M2_K8", "M2_K8_dbl", "M4b_two"}
    assert {"VPETS_offline", "S1_240ns", "S1_zero_lag", "S2", "Thomas_E9"} <= set(raw["detection"])
    assert raw["tracks"]["M2_K8_dbl"]["n_events"] == 12
    assert js["runs"][paths["live"]]["phases"][0]["detection"]["VPETS_live"]["roc_auc"] > 0.9
    ok = [p for p in js["pairs"] if p["live"] == paths["live"]][0]
    bad = [p for p in js["pairs"] if p["live"] == other][0]
    assert "refused" in bad and "refused" not in ok
    e = ok["phases"]["test_z_25mm_s"]
    assert e["path_agreement"]["rms3d_m"] < 20e-6
    assert {"VPETS_live", "VPETS_offline", "track|D| M2_K8"} <= set(e["cost"])
    assert e["cost"]["VPETS_live"]["bytes_per_estimate"] < 0.02 * e["cost"]["VPETS_offline"]["bytes_per_estimate"]
    assert "classifier_agreement" in e and e["classifier_agreement"]["same_rate"]
    assert ok["unmatched_phases"] == [] and set(e["summary"]) >= {"VPETS_live", "VPETS_offline"}
    for lab in ("VPETS_offline", "S1_240ns", "Thomas_E9", "track|D| M2_K8"):                # non-oracle counterparts
        assert "refthr_spec0.95" in raw["detection"][lab] and "oracle_spec0.95" in raw["detection"][lab]
    assert "refthr_spec0.95" in js["runs"][paths["live"]]["phases"][0]["detection"]["VPETS_live"]
    assert raw["scoring_pose"].startswith("calibration home")
    lc = e["latency_comparison"]["VPETS_offline"]
    assert lc["systematic_s"] > 0 and isinstance(lc["resolved"], bool)
    assert (od / "pair_stress-z-25mms_test_z_25mm_s_detect_vs_disp.png").exists()
