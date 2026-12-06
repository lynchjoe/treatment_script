"""targets.py end to end: a known fiducial trajectory -> clicks in real GE sidecar geometry ->
pigMotion's own fusion and export (its venv) -> registration -> I1, compared with the truth."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import test_registration as TR          # forward model and pigMotion session builders
import ge_capture as G
import registration as REG
import targets as TG

L = 41                                   # synced frames, first inhalation .. last exhalation
HOME_W_M = np.array([0.3e-3, -0.2e-3, 48.0e-3])

_EXPORT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from pigmotion.session import Session
from pigmotion.fusion import fuse_session
from pigmotion.export import export
s = Session.load(sys.argv[2])
r = fuse_session(s)
export(s, r, sys.argv[3])
print(json.dumps({"L": s.common_length(), "complete": s.complete_videos()}))
"""

needs_pigmotion = pytest.mark.skipif(not TR.HAVE_PIGMOTION, reason="pigMotion venv (its fusion/export) missing")


def truth_disp_m(k):
    """Closed excursion d(k) in W, d(0) = d(L-1) = 0; small laterally so every view keeps the fiducial."""
    s = np.sin(np.pi * np.asarray(k) / (L - 1)) ** 2
    return np.stack([1.5e-3 * s, -2.0e-3 * s * np.cos(np.pi * np.asarray(k) / (L - 1)), 8.0e-3 * s], axis=-1)


def site_export(tmp_path, x_positive="left", flip_y=True, use_end_frames=True, scale=None, name="site1",
                skip_at=None, arm_run=None, dt_s=0.025, click_of=None, clips=None):
    """pigMotion session of the site's clips, fused and exported by pigMotion itself -> csv path.
    ``click_of(k, angle) -> (x, y)`` replaces the clicks of HOME_W_M + truth_disp_m(k); ``clips``:
    video paths already made (another segmentation of the same clips)."""
    d = str(tmp_path / f"ge_{name}")
    os.makedirs(d, exist_ok=True)
    paths = clips or TR.make_clips(d, name, n_frame=L, dt_s=dt_s, skip_at=skip_at, arm_run=arm_run)
    x_sign = -1 if x_positive == "left" else 1
    click_of = click_of or (lambda k, a: TR.clicks_for(HOME_W_M + truth_disp_m(k), a, x_sign, flip_y))
    ck = {a: {k: click_of(k, a) for k in range(L)} for a in TR.ANGLES}
    sd = TR.session_dict(paths, ck, x_positive, flip_y, start=0, end=L - 1, frame_count=L, fps=25.0,
                         smoothing=0.0, scale=scale)
    sd["use_end_frames"] = use_end_frames
    sp = os.path.join(d, f"{name}.session.json")
    with open(sp, "w") as fh:
        json.dump(sd, fh)
    csv = os.path.join(d, f"{name}.csv")
    r = subprocess.run([G.PIGMOTION_PYTHON, "-c", _EXPORT, G.PIGMOTION_REPO, sp, csv],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["complete"] == list(range(len(TR.ANGLES)))
    return csv


def registration_file(tmp_path, T, x_positive="left", flip_y=True):
    reg = REG.register(TR.cloud_sessions(tmp_path, T, x_positive, flip_y))
    return REG.write_registration(reg, str(tmp_path / "reg"))


@needs_pigmotion
def test_targets_match_truth_through_pigmotion(tmp_path):
    T = TR.true_T(1.0)
    csv = site_export(tmp_path)
    tg = TG.build_targets("site1", csv, registration_file(tmp_path, T))
    truth_A = REG.apply_T(T, HOME_W_M + truth_disp_m(np.arange(L)))                    # (L, 3) m
    np.testing.assert_allclose(tg["target_A_m"], truth_A, atol=2e-6)
    np.testing.assert_allclose(tg["home_A_m"], REG.apply_T(T, HOME_W_M), atol=1e-9)
    np.testing.assert_allclose(tg["phase"], np.linspace(0, 1, L))
    assert tg["mm_per_px"] == pytest.approx(0.2)
    assert [w for w in tg["warnings"] if "NOT checked" not in w] == []       # no arm-run file in this test
    path = TG.write_targets(tg, str(tmp_path / "out"))
    assert os.path.basename(path) == "site1_targets.json"
    with pytest.raises(FileExistsError):
        TG.write_targets(tg, str(tmp_path / "out"))
    back = TG.read_targets(path)
    assert TG.target_at(back, 0.0).shape == (3,) and TG.target_at(back, [0.1, 0.7]).shape == (2, 3)
    np.testing.assert_allclose(TG.target_at(back, -0.5), back["home_A_m"], atol=1e-9)
    np.testing.assert_allclose(TG.target_at(back, 1.5), back["target_A_m"][-1], atol=1e-12)
    np.testing.assert_allclose(TG.target_at(back, 0.5), REG.apply_T(T, HOME_W_M + truth_disp_m(20)), atol=2e-6)
    assert back["registration_rms_m"] < 1e-9 and len(back["source"]["clips"]) == len(TR.ANGLES)


@needs_pigmotion
def test_I1_reads_the_same_in_references(tmp_path):
    """The I1 consumer already written (references.read_targets / target_at) agrees with this file."""
    references = pytest.importorskip("references")
    T = TR.true_T(0.0)
    path = TG.write_targets(TG.build_targets("s2", site_export(tmp_path, "right", False),
                                             registration_file(tmp_path, T, "right", False)), str(tmp_path))
    mine, theirs = TG.read_targets(path), references.read_targets(path)
    for ph in (0.0, 0.33, 0.5, 0.9, 1.0):
        np.testing.assert_allclose(references.target_at(theirs, ph), TG.target_at(mine, ph), atol=1e-15)
    np.testing.assert_array_equal(theirs["home_A_m"], mine["home_A_m"])


@needs_pigmotion
def test_refusals_and_scale_check(tmp_path):
    T = TR.true_T(0.0)
    reg = registration_file(tmp_path, T)
    with pytest.raises(ValueError, match="end frames are off"):
        TG.build_targets("a", site_export(tmp_path, use_end_frames=False, name="noend"), reg)
    other = registration_file(tmp_path / "o", T, "right", False)
    with pytest.raises(ValueError, match="relabel"):
        TG.build_targets("a", site_export(tmp_path, name="mism"), other)
    wrong = {"p1": [0.0, 0.0], "p2": [0.0, 100.0], "mm": 25.0, "video_index": 0, "frame": 0}   # 0.25 mm/px, not 0.2
    tg = TG.build_targets("a", site_export(tmp_path, scale=wrong, name="scaled"), reg)
    assert any("pigMotion scale" in w for w in tg["warnings"])
    np.testing.assert_allclose(tg["target_A_m"], REG.apply_T(T, HOME_W_M + truth_disp_m(np.arange(L))), atol=2e-6)


def arm_run_file(path, breath_variation, move_s, angle_deg=None, aborted=False, arm_log=None, cycles=3,
                 settle_t1=None):
    """A minimal run file with one resp phase (common/runfile.py layout: phases/<name> attr
    trajectory_meta), its root ``aborted`` and, when given, the probe angle in its params, an
    ``arm_log`` (host_t (n,), p_m (n, 3)) and the phase's settle end."""
    import h5py
    with h5py.File(path, "x") as fh:
        fh.attrs["aborted"] = aborted
        if angle_deg is not None:
            fh.attrs["params"] = json.dumps({"s2": {"angle_deg": angle_deg}})
        g = fh.create_group("phases/armonly")
        g.attrs["trajectory_meta"] = json.dumps({"kind": "resp", "breath_variation": breath_variation,
                                                 "move_s": move_s, "period_s": 4.0, "dwell_s": 1.6, "cycles": cycles})
        if settle_t1 is not None:
            g.attrs["settle"] = json.dumps({"settle_s": 1.0, "t0": settle_t1 - 1.0, "t1": settle_t1})
        if arm_log is not None:
            fh["arm_log/host_t"], fh["arm_log/p_m"] = arm_log
    return str(path)


def arm_runs(d, stem, breath_variation, move_s, angle_shift=0.0, aborted=False):
    """One run per clip angle, named ``<stem>_<angle>.h5``; ``angle_shift`` records a wrong angle."""
    os.makedirs(d, exist_ok=True)
    for a in TR.ANGLES:
        arm_run_file(os.path.join(d, f"{stem}_{a:g}.h5"), breath_variation, move_s, a + angle_shift, aborted)
    return stem + "_{a:g}.h5"


@needs_pigmotion
def test_dropped_frames_in_breath_refused(tmp_path):
    reg = registration_file(tmp_path, TR.true_T(0.0))
    csv = site_export(tmp_path, skip_at=10, name="drop")
    with pytest.raises(ValueError, match="dropped frame"):
        TG.build_targets("a", csv, reg)
    tg = TG.build_targets("a", csv, reg, allow_dropped=True)
    assert tg["allow_dropped"] and any("dropped" in w for w in tg["warnings"])


@needs_pigmotion
def test_arm_run_breathing_checked(tmp_path):
    reg = registration_file(tmp_path, TR.true_T(0.0))
    name = arm_runs(tmp_path / "ge_var", "run_var", True, 1.0)
    with pytest.raises(ValueError, match="per-breath variation"):
        TG.build_targets("a", site_export(tmp_path, name="var", arm_run=name), reg)
    name = arm_runs(tmp_path / "ge_long", "run_ok", False, 2.4)          # marked span is 1.0 s, path's is 2.4 s
    with pytest.raises(ValueError, match="ONE breath"):
        TG.build_targets("a", site_export(tmp_path, name="long", arm_run=name), reg)
    name = arm_runs(tmp_path / "ge_ang", "run_ang", False, 1.0, angle_shift=30.0)
    with pytest.raises(ValueError, match="was run for"):
        TG.build_targets("a", site_export(tmp_path, name="ang", arm_run=name), reg)
    name = arm_runs(tmp_path / "ge_ab", "run_ab", False, 1.0, aborted=True)
    with pytest.raises(ValueError, match="aborted"):
        TG.build_targets("a", site_export(tmp_path, name="ab", arm_run=name), reg)
    name = arm_runs(tmp_path / "ge_ok", "run_ok", False, 1.0)
    tg = TG.build_targets("a", site_export(tmp_path, name="ok", arm_run=name), reg)
    assert all(c["arm_breathing"]["breath_variation"] is False for c in tg["source"]["clips"])
    assert not any("NOT checked" in w for w in tg["warnings"])
    tg = TG.build_targets("b", site_export(tmp_path, name="noarm"), reg)
    assert any("NOT checked" in w for w in tg["warnings"])


@needs_pigmotion
def test_read_targets_schema_and_no_move_advice(tmp_path):
    reg = registration_file(tmp_path, TR.true_T(0.0))
    tg = TG.build_targets("a", site_export(tmp_path, name="sch"), reg)
    path = TG.write_targets(tg, str(tmp_path / "out"))
    assert TG.read_targets(path)["schema"] == TG.SCHEMA
    with pytest.raises(FileExistsError) as exc:
        TG.write_targets(tg, str(tmp_path / "out"))
    assert "new name" in str(exc.value) and "Rename" not in str(exc.value)
    d = json.load(open(path))
    d["schema"] = "VPETS_motion_comp/targets/0"
    bad = tmp_path / "old_targets.json"
    bad.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="schema"):
        TG.read_targets(str(bad))


@needs_pigmotion
def test_mirrored_I2_refused(tmp_path):
    reg = registration_file(tmp_path, TR.true_T(0.0))
    d = json.load(open(reg))
    d["probe_axis_angle_free_deg"] = 179.0
    bad = tmp_path / "registration_mirrored.json"
    bad.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="mirrored"):
        TG.build_targets("a", site_export(tmp_path), str(bad))


# ---- H6: against the arm (no pigMotion needed except the end-to-end test) ----------------------
RATE_HZ = 125.0


def arm_log_of(excursion_m, move_s, cycles, dwell_s=1.2, lead_s=2.0, t0_s=100.0, noise_m=10e-6, seed=0,
               approach_m=None):
    """Synthetic arm log: lead dwell, then ``cycles`` x (excursion, dwell); excursion_m(phase) -> (n, 3) m.
    ``approach_m``: the log starts away from home and moves there first (before any settle)."""
    def seg(n):
        return np.arange(n) / RATE_HZ
    n_move, n_dwell, n_lead = int(round(move_s * RATE_HZ)), int(round(dwell_s * RATE_HZ)), int(round(lead_s * RATE_HZ))
    parts = [np.zeros((n_lead, 3))]
    starts = []
    for c in range(cycles):
        starts.append(sum(len(x) for x in parts) / RATE_HZ)
        parts += [excursion_m(np.arange(n_move) / n_move), np.zeros((n_dwell, 3))]
    p = np.concatenate(parts)                                                         # (n, 3) m
    if approach_m is not None:
        ramp = np.linspace(1.0, 0.0, int(RATE_HZ))[:, None] * np.asarray(approach_m)[None]
        p = np.concatenate([ramp, p])
        starts = [s + 1.0 for s in starts]
    p = p + np.random.default_rng(seed).normal(0.0, noise_m, p.shape)
    t = t0_s + np.arange(len(p)) / RATE_HZ                                            # (n,) s
    return t, p, t0_s + np.array(starts)


def test_excursions_split_on_the_nominal_breath():
    import breathing as BR
    move_s = BR.imaging_trajectory_no_variation(1).meta["move_s"]
    t, p, starts = arm_log_of(BR.excursion_pose, move_s, cycles=4)
    ex = TG.arm_excursions(t, p, move_s)
    assert ex["d_m"].shape == (4, TG.N_PHASE, 3)
    np.testing.assert_allclose(ex["window_s"][:, 0], starts, atol=0.012)            # departure within ~1.5 samples
    truth = BR.excursion_pose(ex["phase"])                                           # (n_phase, 3) m, on 8 ms samples
    err = np.linalg.norm(ex["d_m"].mean(0) - truth, axis=1)                          # (n_phase,) m
    assert np.sqrt(np.mean(err ** 2)) < 0.06e-3 and err.max() < 0.2e-3
    assert np.all(ex["crossing_s"][:, 0] > ex["window_s"][:, 0])                     # crossings lag departure
    with pytest.raises(ValueError, match="runs past the end|excursion at"):           # log cut mid-breath
        TG.arm_excursions(t[:len(t) - int(2.0 * RATE_HZ)], p[:len(t) - int(2.0 * RATE_HZ)], move_s)
    with pytest.raises(ValueError, match="merged, stopped or partial"):               # a breath half the path's length
        TG.arm_excursions(*arm_log_of(BR.excursion_pose, 0.5 * move_s, 3)[:2], move_s)


def test_fit_recovers_rotation_scale_and_shift():
    import breathing as BR
    R0 = TR.rot("z", 37.0) @ TR.rot("x", 12.0) @ TR.rot("y", -5.0)
    s0, delta0, L = 1.04, 0.03, 41
    psi = np.arange(L) / (L - 1)
    d_W = BR.excursion_pose(psi - delta0) @ R0 / s0                                  # (L, 3) m: R0^T d_A / s0
    d_W[psi - delta0 < 0] = 0.0
    d_W += np.random.default_rng(1).normal(0.0, 20e-6, d_W.shape)
    phase = np.linspace(0, 1, TG.N_PHASE)
    d_A = BR.excursion_pose(phase)                                                   # (n, 3) m
    f = TG.fit_arm(phase, d_A, psi, d_W)
    assert TG.rotation_angle_deg(f["R"], R0) < 0.5
    assert f["scale"] == pytest.approx(s0, rel=0.01)
    assert f["delta"] == pytest.approx(delta0, abs=0.003)
    assert f["rms_m"] < 0.1e-3 and not f["delta_at_edge"]
    assert np.linalg.det(f["R"]) == pytest.approx(1.0)
    g = TG.fit_arm(phase, d_A, psi, d_W, fixed_scale=True)
    assert g["scale"] == 1.0 and g["rms_m"] > f["rms_m"]
    np.testing.assert_allclose(g["R"], f["R"], atol=0.02)
    assert TG.fit_arm(phase, d_A, psi, d_W, delta_max=0.01)["delta_at_edge"]


def test_arm_displacement_averages_runs_and_refuses_mismatch(tmp_path):
    import breathing as BR
    move_s = BR.imaging_trajectory_no_variation(1).meta["move_s"]
    paths = []
    for i in range(2):
        t, p, _ = arm_log_of(BR.excursion_pose, move_s, cycles=3, seed=i, approach_m=[3e-3, 0, 0])
        paths.append(arm_run_file(tmp_path / f"r{i}.h5", False, move_s, 30.0, arm_log=(t, p), cycles=3,
                                  settle_t1=t[0] + 1.5))                     # approach before the settle end
    arm = TG.arm_displacement(paths)
    assert arm["n_excursions"] == 6 and [r["n_excursions"] for r in arm["runs"]] == [3, 3]
    assert np.max(np.linalg.norm(arm["d_A_m"] - BR.excursion_pose(arm["phase"]), axis=1)) < 0.2e-3
    assert all(r["rms_from_mean_m"] < 0.03e-3 for r in arm["runs"])                    # re-timed: noise only
    assert all(np.all(np.abs(r["align_s"]) < 0.02) for r in arm["runs"])
    t, p, _ = arm_log_of(BR.excursion_pose, move_s, cycles=3, approach_m=[3e-3, 0, 0])
    no_settle = arm_run_file(tmp_path / "ns.h5", False, move_s, 30.0, arm_log=(t, p), cycles=3)
    with pytest.raises(ValueError, match="excursion"):                                 # the approach counts as motion
        TG.arm_displacement([no_settle])
    short = arm_run_file(tmp_path / "c.h5", False, move_s, 30.0, arm_log=(t, p), cycles=5, settle_t1=t[0] + 1.5)
    with pytest.raises(ValueError, match="the path has 5 breaths"):
        TG.arm_displacement([short])
    other = arm_run_file(tmp_path / "m.h5", False, 2.0, 30.0, arm_log=(t, p), cycles=3, settle_t1=t[0] + 1.5)
    with pytest.raises(ValueError, match="different excursion lengths"):
        TG.arm_displacement([paths[0], other])
    with pytest.raises(ValueError, match="no arm_log"):
        TG.arm_displacement([arm_run_file(tmp_path / "nolog.h5", False, move_s, 30.0)])
    with pytest.raises(ValueError, match="no S2 arm-run file"):
        TG.arm_displacement([])


def test_rotation_angle():
    assert TG.rotation_angle_deg(TR.rot("z", 10.0), TR.rot("z", 13.5)) == pytest.approx(3.5)
    assert TG.rotation_angle_deg(TR.rot("x", 40.0), TR.rot("x", 40.0)) == pytest.approx(0.0, abs=1e-6)


@needs_pigmotion
def test_arm_check_end_to_end(tmp_path, capsys):
    """pigMotion's export of a known W trajectory + arm runs whose logs carry R_true of it: the fit
    returns R_true, s = 1, delta = 0, and the I2 file of the same rotation agrees with it."""
    T = TR.true_T(1.0)
    R_true, move_s = T[:3, :3], 1.0                                                   # L = 41 frames at 25 ms
    exc = lambda ph: truth_disp_m(np.asarray(ph) * (L - 1)) @ R_true.T
    d = tmp_path / "ge_arm"
    os.makedirs(d)
    for a in TR.ANGLES:
        t, p, _ = arm_log_of(exc, move_s, cycles=3, seed=int(a))
        arm_run_file(os.path.join(d, f"s2_{a:g}.h5"), False, move_s, a, arm_log=(t, p), cycles=3)
    csv = site_export(tmp_path, name="arm", arm_run="s2_{a:g}.h5")
    reg = registration_file(tmp_path, T)
    res = TG.compare_with_arm("site1", csv, registration_path=reg)
    f = res["fit"]
    assert TG.rotation_angle_deg(f["R"], R_true) < 0.3
    assert f["scale"] == pytest.approx(1.0, abs=0.01) and abs(f["delta_phase"]) <= 0.005
    assert f["rms_m"] < 0.1e-3 and res["n_excursions"] == 3 * len(TR.ANGLES)
    assert res["registration"]["angle_to_T_AW_deg"] < 0.3
    assert res["as_used"]["rms_m"] < 0.1e-3 and res["as_used"]["max_m"] < 0.3e-3
    assert not [w for w in res["warnings"] if "NOT checked" not in w]
    assert res["fit_scale_1"]["scale"] == 1.0
    out = str(tmp_path / "out")
    assert TG.main(["arm-check", "--site", "site1", "--csv", csv, "--registration", reg, "--out-dir", out]) == 0
    js = json.load(open(os.path.join(out, "site1_arm_check.json")))
    assert js["schema"] == TG.ARM_CHECK_SCHEMA and os.path.exists(os.path.join(out, "site1_arm_check.png"))
    np.testing.assert_allclose(js["fit"]["R"], f["R"], atol=1e-9)
    with pytest.raises(FileExistsError):
        TG.main(["arm-check", "--site", "site1", "--csv", csv, "--out-dir", out])
    other = registration_file(tmp_path / "o", T, "right", False)
    with pytest.raises(ValueError, match="relabel"):
        TG.compare_with_arm("site1", csv, registration_path=other)
    import matplotlib.pyplot as plt
    fig = TG.arm_check_figure(res)
    assert len(fig.axes) == 4
    plt.close(fig)


def _judged(delta0=0.0, s0=1.0, R_err=np.eye(3)):
    """Nominal breath through a known R0; pigMotion's d_W with a start frame delta0 early and scale
    1/s0; T_AW's rotation R0 @ R_err. Returns (free fit, as-used error, warnings)."""
    import breathing as BR
    R0 = TR.rot("z", 37.0) @ TR.rot("x", 12.0)
    move_s = BR.imaging_trajectory_no_variation(1).meta["move_s"]
    psi = np.arange(81) / 80
    d_W = BR.excursion_pose(psi - delta0) @ R0 / s0                                  # (L, 3) m
    d_W[psi - delta0 < 0] = 0.0
    phase = np.linspace(0, 1, TG.N_PHASE)
    d_A = BR.excursion_pose(phase)                                                   # (n, 3) m
    speed = float(np.max(np.linalg.norm(np.diff(d_A, axis=0), axis=1)) / (np.diff(phase)[0] * move_s))
    f = TG.fit_arm(phase, d_A, psi, d_W)
    R_AW = R0 @ R_err
    au = TG.as_used_error(phase, d_A, psi, d_W, R_AW)
    return f, au, TG.judge(f, move_s, speed, au, TG.rotation_angle_deg(f["R"], R_AW))


def test_judge_clean_path_is_quiet():
    f, au, warn = _judged()
    assert au["rms_m"] < 0.1e-3 and warn == []


def test_early_start_frame_is_caught_although_the_fit_absorbs_it():
    f, au, warn = _judged(delta0=0.05)                                               # 120 ms early on a 2.4 s excursion
    assert f["rms_m"] < 0.1e-3                                                       # the free fit hides it
    assert au["rms_m"] > TG.AS_USED_WARN_M
    assert any(w.startswith("AS USED") for w in warn) and any("phase shift" in w for w in warn)


def test_wrong_scale_is_caught():
    f, au, warn = _judged(s0=1.15)
    assert f["scale"] == pytest.approx(1.15, rel=0.01) and f["rms_m"] < 0.1e-3
    assert any("scale 1.15" in w for w in warn)                                     # warned on its own:
    assert 0.5e-3 < au["rms_m"] < TG.AS_USED_WARN_M                                  # ~0.94 mm RMS, under half a cloud


def test_wrong_T_AW_rotation_is_caught():
    f, au, warn = _judged(R_err=TR.rot("y", 10.0))
    assert f["rms_m"] < 0.1e-3
    assert any("differ by 10.0" in w for w in warn)
    assert au["rms_m"] > TG.AS_USED_WARN_M and any(w.startswith("AS USED") for w in warn)


@needs_pigmotion
@pytest.mark.parametrize("patch, match", [({"scanner": {"stream_size_as_requested": False}}, "default-size stream"),
                                          ({"content": {"constant_fraction": 0.9}}, "blank take")])
def test_untrusted_or_blank_takes_refused(tmp_path, monkeypatch, patch, match):
    """A take on the host's fallback-size stream (FINDINGS 12) or a blank one (FINDINGS 1) never reaches I1."""
    reg = registration_file(tmp_path, TR.true_T(0.0))
    csv = site_export(tmp_path, name="untrusted")
    read = G.read_sidecar

    def patched(path):
        side = read(path)
        for k, v in patch.items():
            side.setdefault(k, {}).update(v)
        return side
    monkeypatch.setattr(G, "read_sidecar", patched)
    with pytest.raises(ValueError, match=match):
        TG.build_targets("a", csv, reg)


def test_check_clips_reads_the_after_transfer_link(tmp_path):
    """A clip captured unlinked on a clock 64 s ahead and linked after transfer: check_clips takes its
    arm run from <stem>.link.json, and the arm checks (here the excursion length) apply to it."""
    import test_ge_capture as TGC
    t = 1.7e9
    TGC.arm_file(tmp_path / "run.h5", 20.0, t, t + 30)                         # move_s 2.4 s
    mp4 = TGC.unlinked_clip(tmp_path / "ge_a", t + 10 + 64.0, n=121)          # 2.4 s of frames
    G.link_after_transfer(mp4, "run.h5", [TGC.clock_file(tmp_path / "c", 64.0, t)])
    clips, warn = TG.check_clips({"videos": [{"path": mp4, "start": 0, "end": 120, "angle_deg": 20.0}]})
    assert clips[0]["arm_run"] == "run.h5" and clips[0]["arm_breathing"]["move_s"] == 2.4
    assert not any("NOT checked" in w for w in warn)
    with pytest.raises(ValueError, match="ONE breath"):
        TG.check_clips({"videos": [{"path": mp4, "start": 0, "end": 20, "angle_deg": 20.0}]})


# ---- a stated-geometry I2 (no clouds) ----------------------------------------------------------
GEO_DEPTH_MM = 60.0                      # mm, inside the test box's 80 mm with the 8 mm depth excursion


@needs_pigmotion
@pytest.mark.parametrize("sigma", [1, -1])
def test_geometric_I2_targets_and_arm_check(tmp_path, sigma):
    """A fiducial at the array origin moving by truth_disp_m(k) in A, clicked on the stated bench
    (test_registration.clicks_from_A), comes out at those A targets through a geometric I2, and the
    arm check against an arm that made exactly that motion shows no as-used error. A session labelled
    with the other flip_y is refused by both, naming what the file assumed."""
    flip_y, move_s = sigma == -1, 1.0
    click = lambda k, a, s=sigma: TR.clicks_from_A(truth_disp_m(k), a, "left", s, GEO_DEPTH_MM)
    d = tmp_path / "ge_geo"
    os.makedirs(d)
    for a in TR.ANGLES:
        t, p, _ = arm_log_of(lambda ph: truth_disp_m(np.asarray(ph) * (L - 1)), move_s, cycles=3, seed=int(a))
        arm_run_file(os.path.join(d, f"s2_{a:g}.h5"), False, move_s, a, arm_log=(t, p), cycles=3)
    csv = site_export(tmp_path, "left", flip_y, name="geo", arm_run="s2_{a:g}.h5", click_of=click)
    reg = REG.write_registration(REG.geometric_registration(GEO_DEPTH_MM, "left", flip_y), str(tmp_path / "reg"))
    tg = TG.build_targets("geo", csv, reg)
    np.testing.assert_allclose(tg["target_A_m"], truth_disp_m(np.arange(L)), atol=2e-6)
    np.testing.assert_allclose(tg["home_A_m"], 0.0, atol=1e-9)
    assert tg["registration_source"] == REG.SOURCE_GEOMETRY and tg["registration_rms_m"] is None
    assert tg["source"]["registration_stated"]["origin_depth_mm"] == GEO_DEPTH_MM
    back = TG.read_targets(TG.write_targets(tg, str(tmp_path / "out")))
    assert back["registration_source"] == REG.SOURCE_GEOMETRY and back["registration_rms_m"] is None
    res = TG.compare_with_arm("geo", csv, registration_path=reg)
    assert res["registration"]["source"] == REG.SOURCE_GEOMETRY and res["registration"]["rms_m"] is None
    assert res["as_used"]["rms_m"] < 0.1e-3 and res["registration"]["angle_to_T_AW_deg"] < 0.3
    two = TG.compare_with_arm("geo", [csv, csv], registration_path=reg)                 # midpoint of one export twice
    assert two["as_used"]["rms_m"] == pytest.approx(res["as_used"]["rms_m"]) and two["midpoint"]["spread_rms_m"] == 0
    assert [e["rms_m"] for e in two["as_used_exports"]] == pytest.approx([res["as_used"]["rms_m"]] * 2)
    assert TG.main(["arm-check", "--site", "geo", "--csv", csv, "--registration", reg,
                    "--out-dir", str(tmp_path / "out")]) == 0
    assert TG.main(["--site", "geo3", "--csv", csv, "--registration", reg, "--out-dir", str(tmp_path / "out")]) == 0
    other = REG.write_registration(REG.geometric_registration(GEO_DEPTH_MM, "left", not flip_y), str(tmp_path / "r2"))
    for call in (lambda: TG.build_targets("geo2", csv, other),
                 lambda: TG.compare_with_arm("geo2", csv, registration_path=other)):
        with pytest.raises(ValueError, match="relabel") as ei:
            call()
        assert f"image left (x_sign -1), flip_y {not flip_y} (stated geometry)" in str(ei.value)


# ---- home at the focus; the midpoint of several segmentations ----------------------------------------
def warped_clicks(a_warp, x_sign=-1, flip_y=True):
    """Clicks of the truth on a warped timing k' = (L-1) (u + a_warp sin(pi u)), u = k / (L-1): the
    endpoints stay put, the marked breath runs early (a_warp > 0) or late (< 0) in between."""
    def click(k, a):
        u = k / (L - 1)
        return TR.clicks_for(HOME_W_M + truth_disp_m((L - 1) * (u + a_warp * np.sin(np.pi * u))), a, x_sign, flip_y)
    return click


@needs_pigmotion
def test_midpoint_of_two_segmentations_and_home_at_focus(tmp_path, capsys):
    """Opposite timing errors average to nearer the truth; the record names both sources with sha256,
    their peaks and the spread; home-at-focus puts home at 0 with target = R_AW d_W; one --csv is the
    single-export file; exports in different W labellings are refused."""
    T = TR.true_T(1.0)
    reg = registration_file(tmp_path, T)
    clips = TR.make_clips(str(tmp_path / "ge_shared"), "shared", n_frame=L, dt_s=0.025)
    early = site_export(tmp_path, name="early", click_of=warped_clicks(0.04), clips=clips)
    late = site_export(tmp_path, name="late", click_of=warped_clicks(-0.04), clips=clips)
    truth_A = REG.apply_T(T, HOME_W_M + truth_disp_m(np.arange(L)))                    # (L, 3) m
    err = lambda tg: float(np.sqrt(np.mean(np.sum((tg["target_A_m"] - truth_A) ** 2, axis=1))))
    one, two = TG.build_targets("e", early, reg), TG.build_targets("l", late, reg)
    mid = TG.build_targets("m", [early, late], reg)
    assert err(mid) < 0.5 * min(err(one), err(two))
    assert "midpoint" not in one and one["home_source"] == "clicks"                     # single export: as before
    rec = mid["midpoint"]
    assert [os.path.basename(e["csv"]) for e in rec["exports"]] == ["early.csv", "late.csv"]
    assert all(len(e["csv_sha256"]) == len(e["json_sha256"]) == 64 for e in rec["exports"])
    assert rec["spread_rms_m"] > 0 and rec["spread_max_m"] >= rec["spread_rms_m"]
    np.testing.assert_allclose(mid["home_A_m"], REG.apply_T(T, HOME_W_M), atol=2e-6)   # mean of the k = 0 homes
    foc = TG.build_targets("f", [early, late], reg, home_at_focus=True)
    assert foc["home_source"] == "array_focus" and np.allclose(foc["home_A_m"], 0.0, atol=1e-12)
    np.testing.assert_allclose(foc["target_A_m"], mid["target_A_m"] - mid["home_A_m"], atol=1e-9)
    np.testing.assert_allclose(foc["target_A_m"][[0, -1]], 0.0, atol=1e-9)
    back = TG.read_targets(TG.write_targets(foc, str(tmp_path / "out")))
    assert back["home_source"] == "array_focus" and back["midpoint"]["exports"][1]["L"] == L
    assert TG.main(["--site", "cli", "--csv", early, "--csv", late, "--registration", reg, "--home-at-focus",
                    "--out-dir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "array_focus" in out and "midpoint of 2 exports" in out
    right = site_export(tmp_path, "right", True, name="right", click_of=warped_clicks(0.0, x_sign=1), clips=clips)
    with pytest.raises(ValueError, match="x_sign, flip_y"):
        TG.build_targets("x", [early, right], reg)
    other = site_export(tmp_path, name="other")                                          # other videos
    with pytest.raises(ValueError, match="different videos"):
        TG.build_targets("x", [early, other], reg)
    with pytest.raises(ValueError, match="one per CSV"):
        TG.build_targets("x", [early, late], reg, json_path=[early.replace(".csv", ".json")])
