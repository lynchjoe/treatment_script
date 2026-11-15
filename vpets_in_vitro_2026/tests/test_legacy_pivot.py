"""Legacy pivot (formerly exp3, pivot about the focus): trajectories, gate split, receive focusing, pivot fit, and a
synthetic dry run through session -> run file -> legacy_pivot_analysis. Hardware-free."""

import json
import os

import numpy as np
import pytest

import legacy_pivot_analysis as X
import legacy_pivot as E
from common import arm_io, array_io as A, config as C, geometry as G, vpets as V
from common.synthetic import SyntheticModel


def _full_aperture_event() -> A.EventSpec:
    """E9-like event built here so the test does not depend on common/speckle_events.py."""
    el = A.load_element_table()
    ok = tuple(int(i) for i in np.flatnonzero(~el["bad_tx"]))
    return A.EventSpec("full", (A.TxGroup(ok, 0.0, C.INTERROG_CT_S, None),), rx_start_s=150e-6, rx_duration_s=80e-6)


# ---- trajectories ---------------------------------------------------------------------
def test_pivot_keeps_phantom_point(frames, envelope):
    tr = E.build_condition("pivot_x", repeats=1)
    assert np.abs(tr.p).max() < 1e-12
    th = G.R_to_rotvec(tr.R) @ np.array([1.0, 0, 0])
    assert th.max() == pytest.approx(E.RAMP_ANGLE_RAD) and th.min() == pytest.approx(-E.RAMP_ANGLE_RAD)
    G.validate_trajectory(tr, frames, envelope, arm_io.default_limits())
    for c in ("pivot_y", "pivot_z", "stair_x", "match_y", "misset_y"):
        G.validate_trajectory(E.build_condition(c, 1), frames, envelope, arm_io.default_limits())


def test_match_has_rotation_time_course():
    rot = E.build_condition("pivot_x", 1, match_m=(0.02,))
    trn = E.build_condition("match_x", 1, match_m=(0.02,))
    th = G.R_to_rotvec(rot.R) @ np.array([1.0, 0, 0])
    assert len(rot) == len(trn)
    u = np.asarray(trn.meta["direction"])
    assert np.allclose(trn.p @ u, 0.02 * th, atol=1e-12)
    # proximal on-axis material (z < 0) moves along u for positive rotation about x
    q = np.array([0, 0, -0.02])
    k = int(np.argmax(th))
    dq = rot.R[k] @ q - q
    assert np.allclose(dq, trn.p[k], atol=0.02 * (1 - np.cos(th[k])) + 1e-9)   # equal up to the 2nd-order axial term
    assert dq @ u == pytest.approx(0.02 * np.sin(th[k]))
    with pytest.raises(ValueError):
        E.build_condition("match_z", 1)


def test_misset_moves_focus_by_known_amount():
    tr = E.build_condition("misset_x", 1, misset_m=0.003)
    c = np.asarray(tr.meta["center_m"])
    assert np.allclose(tr.p, np.einsum("nij,j->ni", tr.R - np.eye(3), -c), atol=1e-12)
    assert np.linalg.norm(tr.p, axis=1).max() == pytest.approx(0.003 * 2 * np.sin(E.RAMP_ANGLE_RAD / 2), rel=1e-6)
    fit = X.effective_pivot(tr.p, tr.R)
    assert np.allclose(fit["pivot_m"], c, atol=1e-9)


def test_staircase_levels():
    lv = np.deg2rad([0.1, 0.5, 1.0])
    for mode in ("from_home", "cumulative"):
        tr = E.staircase((0, 1, 0), lv, mode=mode, hold_s=0.2)
        a = G.rot_angle(tr.R)
        for v in lv:
            assert np.sum(np.abs(a - v) < 1e-9) >= 20     # held at each level
        assert G.rot_angle(tr.R[-1]) < 1e-9 and np.abs(tr.p).max() < 1e-12


# ---- synthetic model behaviour (not modified, only checked) ---------------------------
def test_synthetic_rotation_leaves_pivot_material_still(model_small):
    R = G.axis_angle_R((1, 0, 0), np.deg2rad(1.0))
    x0, x1 = model_small.positions(np.zeros(3), np.eye(3)), model_small.positions(np.zeros(3), R)
    disp, dist = np.linalg.norm(x1 - x0, axis=1), np.linalg.norm(model_small.q[:, 1:], axis=1)
    assert np.allclose(disp, 2 * np.sin(np.deg2rad(0.5)) * dist, rtol=1e-9)   # |displacement| = 2 sin(a/2) r_perp
    assert disp[dist < 0.002].max() < 4e-5 and disp[dist > 0.04].min() > 6e-4


# ---- gate split and receive focusing ------------------------------------------------------
def test_gates_partition_and_sum_exactly(channels_small, model_small, rng):
    ev = A.interrogation_event()
    tf = X.focal_echo_time_s(ev, A.load_element_table()["xyz_m"])
    names, masks = X.gate_masks(ev, channels_small, tf)
    g = {n: masks[i] for i, n in enumerate(names)}
    assert np.array_equal(g["focal"] + g["pre"] + g["post"], g["full"])
    assert np.array_equal(g["focal_inner"] + g["focal_outer"], g["focal"])
    p = np.zeros((4, 3))
    R = G.axis_angle_R((1, 0, 0), np.deg2rad([0, 0.3, 0.6, 1.0]))
    w = model_small.render(ev, p, R, rng=rng)
    d = X.gated_distances(w, w[0], masks)
    assert np.array_equal(d[:, 0], V.sq_distance(w, w[0]))
    assert np.array_equal(d[:, 1] + d[:, 2] + d[:, 3], d[:, 0])


@pytest.mark.parametrize("which", ["interrogation", "full"])
def test_receive_focus_on_point_scatterer(channels_small, element_table, which):
    ev = A.interrogation_event() if which == "interrogation" else _full_aperture_event()
    tf = X.focal_echo_time_s(ev, element_table["xyz_m"])
    m = SyntheticModel(channels_small.xyz_m, channels_small.sync_lag, element_table["xyz_m"], ~element_table["bad_tx"],
                       scatterers=(np.zeros((1, 3)), np.ones(1)))
    w = m.render(ev, np.zeros((1, 3)), np.eye(3)[None], noise=False, as_float=True)
    ramp, gate = X.beam_setup(ev, channels_small, tf, 50e-6)
    B = np.fft.irfft((np.fft.rfft(w, axis=-1) * ramp).sum(1), n=ev.n_samples)[0]
    t = ev.rx_start_s + np.arange(ev.n_samples) / ev.fs_hz
    assert abs(t[np.argmax(np.abs(B))] - tf) < 1e-6               # gate centre on the focal echo
    assert np.abs(B).max() > 0.85 * np.abs(w[0]).max(axis=1).sum()  # channels add coherently


def _relative_change(ev, channels, element_table, p, R) -> list[dict]:
    """d / 2E per part (legacy_pivot_analysis gate split + beam_focal) of states 1.. against state 0, default phantom, noise-free."""
    m = SyntheticModel(channels.xyz_m, channels.sync_lag, element_table["xyz_m"], ~element_table["bad_tx"],
                       scale_event=ev)
    tf = X.focal_echo_time_s(ev, element_table["xyz_m"])
    names, masks = X.gate_masks(ev, channels, tf, rings=False)
    bs = X.beam_setup(ev, channels, tf)
    w = m.render(ev, p, R, noise=False)
    d = X.gated_distances(w, w[0], masks, bsetup=bs)
    rw = w[0].astype(float)
    E_ = np.r_[np.einsum("cs,gcs->g", rw ** 2, masks), np.sum(X.beam(rw[None], *bs) ** 2)]
    return [dict(zip(names + ["beam_focal"], row / (2 * E_))) for row in d[1:]]


def test_split_on_default_phantom(channels_small, element_table):
    """Default phantom (focal speckle region, config.SYN_FOCAL_*): under a pivot the focal parts of
    the full-aperture event stay stable while pre/post change; under translation all parts change
    alike. The interrogation pulse's focal TIME gate (8 foci, a range shell) is not selective."""
    p = np.array([[0, 0, 0], [0, 0, 0], [0, 0.25e-3, 0]], float)
    R = np.stack([np.eye(3), G.axis_angle_R((1, 0, 0), np.deg2rad(0.5)), np.eye(3)])
    rot, trn = _relative_change(_full_aperture_event(), channels_small, element_table, p, R)
    assert rot["pre"] > 5 * rot["focal"] and rot["post"] > 5 * rot["focal"]
    assert rot["pre"] > 10 * rot["beam_focal"] and rot["post"] > 10 * rot["beam_focal"]
    assert trn["focal"] > 0.5 * trn["pre"] and trn["beam_focal"] > 0.5 * trn["pre"]
    assert trn["beam_focal"] > 5 * rot["beam_focal"]
    irot, _ = _relative_change(A.interrogation_event(), channels_small, element_table, p, R)
    assert irot["focal"] > 0.3 * irot["pre"]


# ---- helpers ------------------------------------------------------------------------------
def test_excursions_and_first_run():
    x = np.r_[np.zeros(5), np.linspace(0, 1, 6)[1:], np.ones(3), np.linspace(1, 0, 6)[:-1], np.zeros(5), [0.5, 0.5]]
    ex = X.excursions(x, 0.01)
    assert len(ex) == 1 and ex[0][0] == 5 and x[ex[0][1]] == 1.0
    mv = np.array([0, 1, 0, 1, 1, 1], bool)
    assert X.first_run(mv, 1) == 1 and X.first_run(mv, 3) == 3 and X.first_run(mv, 4) == -1


def test_units_and_raw_segment_refusal():
    ph = E.build_phases(10.0, ("pivot_x", "match_x"), mode="raw", match_m=(0.01, 0.02))
    assert [p.name for p in ph] == ["pivot_x_ref", "pivot_x_test", "match_x_10mm_ref", "match_x_10mm_test",
                                    "match_x_20mm_ref", "match_x_20mm_test"]
    assert all(p.mode == "raw" for p in ph)
    live = E.build_phases(100.0, ("pivot_x",), mode="live")
    assert [e.name for e in live[0].events] == ["interrogation"]
    for prf in C.RAW_PRFS_HZ:                                    # defaults fit one raw segment at both raw rates
        E.check_plan(E.build_phases(prf, mode="raw"), 238)
    long = E.build_phases(C.RAW_FAST_HZ, ("pivot_x",), test_repeats=10, mode="raw")
    with pytest.raises(SystemExit, match="one segment"):
        E.check_plan(long, 238)


# ---- dry runs end to end (live + raw; one file per unit, paired per unit) -------------------
def test_one_run_per_invocation_with_hardware(cal_path):
    with pytest.raises(SystemExit, match="one run per invocation"):
        E.main(["--calibration", cal_path, "--robot-host", "192.0.2.1", "--mode", "live", "--prf", "100",
                "--conditions", "pivot_x", "misset_x"])
    with pytest.raises(SystemExit, match="one run per invocation"):
        E.main(["--calibration", cal_path, "--array", "--mode", "live", "--conditions", "pivot_x"])  # two rates


@pytest.fixture(scope="module")
def dry_runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("legacy_pivot")
    from common import calibration
    cal = d / "cal.json"
    cal.write_text(json.dumps(calibration.fake_calibration()))
    common_args = ["--calibration", str(cal), "--channels", "16", "--angle-deg", "1", "--speed-deg-s", "4",
                   "--hold-s", "0.3", "--repeats", "1", "--match-mm", "20", "--misset-mm", "3", "--save-dir", str(d)]
    live = E.main(common_args + ["--mode", "live", "--prf", "10", "--conditions", "pivot_x", "misset_x", "match_x"])
    raw = E.main(common_args + ["--mode", "raw", "--prf", "5", "--conditions", "pivot_x"])
    assert len(live) == 3 and len(raw) == 1
    summaries = X.main(live + raw + ["--out", str(d / "fig")])
    by = {(sm["modes"][0], sm["phases"][0]["condition"]): sm for sm in summaries}
    return d, by


def test_live_analysis(dry_runs):
    d, by = dry_runs
    s = by[("live", "pivot_x")]
    assert s["skipped_because_live"] and "cannot reveal" in s["focal_translation_caveat"]
    assert any("not focus-selective" in n for n in s["notes"]) and any("oracle" in n for n in s["notes"])
    assert s["timing_systematic_ms"]["status"].startswith("assumed")
    ph = s["phases"][0]
    assert ph["residual"]["max_um"] < 20                                    # fake arm: noise only
    assert np.allclose(by[("live", "misset_x")]["phases"][0]["residual"]["effective_pivot_mm"], [0, 0, 3], atol=0.2)
    ev = ph["events"]["interrogation"]
    assert ev["names"] == ["full", "ring_inner", "ring_outer"] and ev["n_invalid"] == 0
    assert ev["summary"]["full/rule"]["detected_frac"] == 1.0
    assert 0 < ev["summary"]["full/rule"]["median"] <= np.deg2rad(1.0)
    assert {"full/refspec", "full/oracle_spec"} <= set(ev["summary"]) and "full/spec" not in ev["summary"]
    assert ev["specificity_rule"]["full"] > 0.9 and ev["reference_pose"]["rule"] == C.LIVE_REF_RULE
    cmp = json.load(open(d / "fig" / "legacy_pivot_comparisons.json"))["comparisons"]["live_10hz"]["x"]
    assert np.isfinite(cmp["rule_effective_lever_arm_mm"]) and "oracle_spec_effective_lever_arm_mm" in cmp
    assert "full/rule" in cmp["pivot_vs_misset_first_detect_deg"]
    stem = os.path.splitext(os.path.basename(s["run"]))[0]
    for f in ("legacy_pivot_summary.json", "legacy_pivot_first_detection.csv", f"fig8_{ph['phase']}.png", "p_detect_vs_angle.png"):
        assert os.path.exists(d / "fig" / stem / f), f
    assert not os.path.exists(d / "fig" / stem / "gate_split_pivot_x_test.png")
    assert os.path.exists(d / "fig" / "comparisons_live_10hz" / "match_x.png")


def test_raw_analysis_and_pair(dry_runs):
    d, by = dry_runs
    s = by[("raw", "pivot_x")]
    ev = s["phases"][0]["events"]
    assert ev["interrogation"]["names"][:5] == ["full", "focal", "pre", "post", "beam_focal"]
    assert "full" in ev                                           # E9 from common/speckle_events
    stem = os.path.splitext(os.path.basename(s["run"]))[0]
    assert os.path.exists(d / "fig" / stem / "gate_split_pivot_x_test.png")
    pairs = json.load(open(d / "fig" / "legacy_pivot_pairs.json"))["pairs"]
    assert len(pairs) == 1 and pairs[0]["same_commanded_paths"]   # only pivot_x has both modes
    row = pairs[0]["phases"]["pivot_x_test"]
    assert row["max_dtheta_deg"] < 0.05 and row["max_dp_um"] < 20
    assert row["live_rule_first_detect_deg"] > 0 and row["raw_rule_first_detect_deg"] > 0


def test_non_strict_pair_is_separated(dry_runs):
    _, by = dry_runs
    lv, rw = by[("live", "misset_x")], by[("raw", "pivot_x")]
    pr = X.compare_pair(lv["run"], rw["run"], lv, rw)
    assert not pr["same_commanded_paths"] and pr["label"].startswith("NOT the same commanded path")
    assert not any("first_detect" in k for row in pr["phases"].values() for k in row)
