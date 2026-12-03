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

pytestmark = pytest.mark.skipif(not TR.HAVE_PIGMOTION, reason="pigMotion venv (its fusion/export) missing")


def truth_disp_m(k):
    """Closed excursion d(k) in W, d(0) = d(L-1) = 0; small laterally so every view keeps the fiducial."""
    s = np.sin(np.pi * np.asarray(k) / (L - 1)) ** 2
    return np.stack([1.5e-3 * s, -2.0e-3 * s * np.cos(np.pi * np.asarray(k) / (L - 1)), 8.0e-3 * s], axis=-1)


def site_export(tmp_path, x_positive="left", flip_y=True, use_end_frames=True, scale=None, name="site1",
                skip_at=None, arm_run=None, dt_s=0.025):
    """pigMotion session of the site's clips, fused and exported by pigMotion itself -> csv path."""
    d = str(tmp_path / f"ge_{name}")
    paths = TR.make_clips(d, name, n_frame=L, dt_s=dt_s, skip_at=skip_at, arm_run=arm_run)
    x_sign = -1 if x_positive == "left" else 1
    ck = {a: {k: TR.clicks_for(HOME_W_M + truth_disp_m(k), a, x_sign, flip_y) for k in range(L)} for a in TR.ANGLES}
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


def arm_run_file(path, breath_variation, move_s, angle_deg=None, aborted=False):
    """A minimal run file with one resp phase (common/runfile.py layout: phases/<name> attr
    trajectory_meta), its root ``aborted`` and, when given, the probe angle in its params."""
    import h5py
    with h5py.File(path, "w") as fh:
        fh.attrs["aborted"] = aborted
        if angle_deg is not None:
            fh.attrs["params"] = json.dumps({"s2": {"angle_deg": angle_deg}})
        g = fh.create_group("phases/armonly")
        g.attrs["trajectory_meta"] = json.dumps({"kind": "resp", "breath_variation": breath_variation,
                                                 "move_s": move_s, "period_s": 4.0, "dwell_s": 1.6, "cycles": 3})
    return str(path)


def arm_runs(d, stem, breath_variation, move_s, angle_shift=0.0, aborted=False):
    """One run per clip angle, named ``<stem>_<angle>.h5``; ``angle_shift`` records a wrong angle."""
    os.makedirs(d, exist_ok=True)
    for a in TR.ANGLES:
        arm_run_file(os.path.join(d, f"{stem}_{a:g}.h5"), breath_variation, move_s, a + angle_shift, aborted)
    return stem + "_{a:g}.h5"


def test_dropped_frames_in_breath_refused(tmp_path):
    reg = registration_file(tmp_path, TR.true_T(0.0))
    csv = site_export(tmp_path, skip_at=10, name="drop")
    with pytest.raises(ValueError, match="dropped frame"):
        TG.build_targets("a", csv, reg)
    tg = TG.build_targets("a", csv, reg, allow_dropped=True)
    assert tg["allow_dropped"] and any("dropped" in w for w in tg["warnings"])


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


def test_mirrored_I2_refused(tmp_path):
    reg = registration_file(tmp_path, TR.true_T(0.0))
    d = json.load(open(reg))
    d["probe_axis_angle_free_deg"] = 179.0
    bad = tmp_path / "registration_mirrored.json"
    bad.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="mirrored"):
        TG.build_targets("a", site_export(tmp_path), str(bad))
