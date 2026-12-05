"""readout.py: Dice on synthetic masks, the rotated-plane reconstruction of a known shape (also through
the GE pixel geometry and T_AW), the section extrusion, and time / dose from synthetic treat.py runs.
Nothing touches a device; the treat runs are dry (fake arm, synthetic array)."""

import json
import os
import shutil

import matplotlib
import numpy as np
import pytest

import breathing as BR
import ge_capture as G
import readout as RO
import targets as TG
import registration as REG
import steering
import treat
from common import runfile


# ---- Dice and the prescribed cube ---------------------------------------------------------------
def test_dice_known_overlap():
    ax = RO.grid_axis(5.0, 0.5)
    a = RO.cube_mask(ax, np.array([2.0, 2.0, 2.0]))
    b = np.roll(a, 4, axis=0)                                    # shifted 2 mm in x: 9 voxels wide, overlap 5
    assert RO.dice(a, a) == 1.0
    assert RO.dice(a, b) == pytest.approx(5 / 9)
    assert RO.dice(a, np.zeros_like(a)) == 0.0
    assert np.isnan(RO.dice(np.zeros_like(a), np.zeros_like(a)))
    with pytest.raises(ValueError):
        RO.dice(a, a[:-1])


def test_prescribed_extent_is_cube_locs_bbox():
    locs = steering.cube_locs() * 1e3
    half = RO.prescribed_extent_mm()
    assert np.allclose(half, (locs.max(0) - locs.min(0)) / 2)
    assert np.allclose(RO.prescribed_extent_mm(np.array([1.0, 0, 0])), half + [1, 0, 0])
    assert np.allclose(RO.PRESCRIBED_PAD_MM, 0)                  # not mutated by the call


def test_polygon_sdf_square():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    d = RO.polygon_sdf(sq, np.array([[1, 1], [3, 1], [1, -0.5]]))
    assert np.allclose(d, [1.0, -1.0, -0.5])


# ---- rotated-plane reconstruction -------------------------------------------------------------------
def sphere_planes(c_W, R, angles, flip_y, n=96):
    """Exact outlines of a W sphere in each plane through W's z axis, as (u, z) polygons."""
    s = -1.0 if flip_y else 1.0
    out = []
    for th in np.radians(angles):
        a = np.array([np.cos(th), s * np.sin(th)])
        nrm = np.array([-a[1], a[0]])
        d = c_W[:2] @ nrm
        if abs(d) >= R:
            out.append({"angle_deg": np.degrees(th), "uz_mm": None})
            continue
        r = np.sqrt(R ** 2 - d ** 2)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        out.append({"angle_deg": np.degrees(th),
                    "uz_mm": np.stack([c_W[:2] @ a + r * np.cos(t), c_W[2] + r * np.sin(t)], axis=1)})
    return out


@pytest.mark.parametrize("flip_y,angles", [(False, np.arange(0, 180, 15.0)),
                                          (True, np.r_[np.arange(7, 172, 15.0), 352.0])])   # 352 = 172 + 180: same plane
def test_rotated_planes_reconstruct_off_axis_sphere(flip_y, angles):
    ax = RO.grid_axis(8.0, 0.25)
    P = RO.grid_points(ax) + np.array([0.0, 0.0, 30.0])          # W, around depth 30 mm
    c, R = np.array([2.0, -1.5, 31.0]), 3.0
    truth = np.linalg.norm(P - c, axis=1) <= R
    got = RO.rotated_plane_mask(sphere_planes(c, R, angles, flip_y), P, flip_y)
    assert RO.dice(got, truth) > 0.9
    wrong = RO.rotated_plane_mask(sphere_planes(c, R, angles, flip_y), P, not flip_y)
    assert RO.dice(wrong, truth) < 0.5                           # the angle sense matters


def test_rotated_planes_refuse_same_plane_twice():
    pl = [{"angle_deg": 10.0, "uz_mm": None}, {"angle_deg": 190.0, "uz_mm": None}]
    with pytest.raises(ValueError, match="mod 180"):
        RO.rotated_plane_mask(pl, np.zeros((1, 3)), False)
    with pytest.raises(ValueError):
        RO.rotated_plane_mask(pl[:1], np.zeros((1, 3)), False)


def test_empty_plane_means_no_lesion_beside_it():
    sq = np.array([[-1, 9], [1, 9], [1, 11], [-1, 11]], float)
    pl = [{"angle_deg": 0.0, "uz_mm": sq}, {"angle_deg": 90.0, "uz_mm": None}]
    P = np.array([[0.5, 0.0, 10.0], [0.0, 0.5, 10.0], [0.35, 0.35, 10.0]])
    assert RO.rotated_plane_mask(pl, P, False).tolist() == [True, False, False]


# ---- B-mode through the GE geometry and T_AW --------------------------------------------------------
GEOM = G.geometry_from_box([-0.02, 0.0, 0.0], [0.04, 0.0, 0.0], [0.0, 0.05, 0.0], 400, 500)   # 0.1 mm/px


def probe_to_px(lat_dep_mm):
    o, d1, d2 = (np.asarray(GEOM[k], float)[:2] for k in ("origin_m", "dir1_m", "dir2_m"))
    W, H = GEOM["image_size_px"]
    M = np.column_stack([d1 / W, d2 / H])
    return np.linalg.solve(M, (np.asarray(lat_dep_mm) * 1e-3 - o).T).T


def test_bmode_mask_recovers_sphere_in_A():
    th = np.radians(20.0)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    tx, ty = np.radians(4.0), np.radians(-3.0)                     # W z tilted off A z: not a z-only rotation
    Rx = np.array([[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]])
    Ry = np.array([[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]])
    R = Rx @ Ry @ Rz
    home_A_m = np.array([0.0005, 0.0, 0.0])
    c_rel = np.array([1.0, -0.5, 0.5])                              # mm, lesion centre relative to home in A
    c_W = np.array([0.33, 1.55, 30.52])                             # mm, 1.6 mm off the probe axis
    T = np.eye(4)                                                   # t keeps c_W fixed: the tilt alone, not a farther
    T[:3, :3], T[:3, 3] = R, home_A_m + c_rel * 1e-3 - R @ c_W * 1e-3   # off-axis lesion (the method limit)
    tg = {"T_AW": T, "home_A_m": home_A_m, "x_sign": -1, "flip_y": True}
    off_mm = 0.7
    assert np.allclose(R.T @ ((home_A_m + c_rel * 1e-3) - T[:3, 3]) * 1e3, c_W)
    takes = []
    for p in sphere_planes(c_W, 3.0, np.arange(0, 180, 30.0), True):
        px = None
        if p["uz_mm"] is not None:
            u, z = p["uz_mm"][:, 0], p["uz_mm"][:, 1]
            px = probe_to_px(np.stack([u / tg["x_sign"] + off_mm, z], axis=1)).tolist()
        takes.append({"angle_deg": p["angle_deg"], "geometry": GEOM, "outline_px": px})
    ax = RO.grid_axis(6.0, 0.25)
    got = RO.bmode_mask({"takes": takes}, tg, off_mm, ax)
    truth = (np.linalg.norm(RO.grid_points(ax) - c_rel, axis=1) <= 3.0).reshape(got.shape)
    assert RO.dice(got, truth) > 0.85
    st = RO.mask_stats(got, ax)
    assert np.allclose(st["centroid_mm"], c_rel, atol=0.2)


def test_bmode_cli_from_outlines_never_overwrites(tmp_path):
    reg = {"schema": REG.SCHEMA, "T_AW": np.eye(4).tolist(), "T_AW_free": np.eye(4).tolist(),
           "T_AW_axis": np.eye(4).tolist(), "W": {"axis_offset_mm_applied": 0.0}}
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    tg = {"schema": TG.SCHEMA, "phase": [0.0, 1.0], "target_A_m": [[0, 0, 0.03]] * 2, "home_A_m": [0, 0, 0.03], "T_AW": np.eye(4).tolist(),
          "x_sign": 1, "flip_y": False, "source": {"registration": str(tmp_path / "reg.json")}}
    (tmp_path / "s1_targets.json").write_text(json.dumps(tg))
    sq = probe_to_px([[-2, 28], [2, 28], [2, 32], [-2, 32]]).tolist()
    ol = {"schema": RO.SCHEMA, "kind": "bmode", "takes": [{"angle_deg": a, "geometry": GEOM, "outline_px": sq}
                                                           for a in (0.0, 60.0, 120.0)]}
    (tmp_path / "ol.json").write_text(json.dumps(ol))
    argv = ["bmode", "--site", "s1", "--targets", str(tmp_path / "s1_targets.json"), "--outlines",
            str(tmp_path / "ol.json"), "--out-dir", str(tmp_path / "out")]
    p = RO.main(argv)
    m = RO.read_mask(p, "s1")
    assert m["mask"].any() and m["method"] == "bmode" and m["source"]["angles_deg"] == [0.0, 60.0, 120.0]
    assert m["source"]["targets_sha256"] == RO._sha256(str(tmp_path / "s1_targets.json"))
    assert m["mask"][len(m["axis_mm"]) // 2, len(m["axis_mm"]) // 2, len(m["axis_mm"]) // 2]   # home inside
    with pytest.raises(FileExistsError):
        RO.main(argv)


# ---- sectioning --------------------------------------------------------------------------------------
def test_section_mask_box_with_moving_fiducial():
    lo, hi = np.array([-2.1, -1.5, -3.1]), np.array([1.9, 2.5, 0.9])     # mm relative to home (cut along +y)
    mpp, sp, k0 = 0.1, 1.0, 5
    secs = []
    for k in range(11):
        c = (k - k0) * sp
        f = np.array([200.0 + k, 150.0 - k])
        inside = lo[1] <= c <= hi[1]
        # image right = +x, image down = -z
        rect = [[f[0] + x / mpp, f[1] - z / mpp] for x, z in ((lo[0], lo[2]), (hi[0], lo[2]), (hi[0], hi[2]), (lo[0], hi[2]))]
        secs.append({"index": k, "fiducial_px": f.tolist(), "outline_px": rect if inside else None})
    ol = {"mm_per_px": mpp, "spacing_mm": sp, "fiducial_section": k0, "cut_axis": "+y", "image_right": "+x",
          "image_down": "-z", "sections": secs}
    ax = RO.grid_axis(6.0, 0.25)
    got = RO.section_mask(ol, ax)
    P = RO.grid_points(ax)
    truth = np.all((P >= lo) & (P <= hi), axis=1).reshape(got.shape)
    assert RO.dice(got, truth) > 0.97
    _, view = RO.section_frame("+y", "+x", "-z")
    assert view == "viewed along +cut"                                    # x cross -z = +y
    with pytest.raises(ValueError):
        RO.section_frame("+y", "+x", "-x")


# ---- treatment time and the summary --------------------------------------------------------------
def _small_treat(mp: pytest.MonkeyPatch) -> None:
    """Short path, six locations, 3 per location (test_treat.py small_run)."""
    mp.setattr(BR, "RESP_EXTENT_M", (0.002, 0.006, 0.002))
    mp.setattr(BR, "RESP_PERIOD_S", 3.0)
    mp.setattr(treat, "CAPTURE_BREATHS", 1)
    mp.setattr(treat, "CAPTURE_PRF_HZ", 50.0)
    mp.setattr(treat, "SETTLE_S", 0.5)
    mp.setitem(treat.PARAM_SETS, "no_cavitate", dict(treat.PARAM_SETS["no_cavitate"], frame_prf_hz=10.0, pulses_per_loc=3))
    cube = steering.cube_locs()[:6]
    mp.setattr(steering, "cube_locs", lambda: cube)


@pytest.fixture(scope="module")
def _two_treat_runs_once(fake_cal, tmp_path_factory) -> dict:
    """The two dry runs of two_treat_runs, made once for the module."""
    d = tmp_path_factory.mktemp("two_treat_runs")
    cal_path = d / "calibration.json"
    cal_path.write_text(json.dumps(fake_cal))
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        _small_treat(mp)
        for arm, site in (("none", "sA"), ("gated", "sB")):
            out[arm] = treat.main(["--calibration", str(cal_path), "--fake-refs", "3", "--arm", arm, "--variant",
                                   "offset", "--params", "no_cavitate", "--channels", "16", "--breaths", "4",
                                   "--site", site, "--out-dir", str(d / "runs")])
    return out


@pytest.fixture
def two_treat_runs(_two_treat_runs_once, monkeypatch) -> dict:
    """Dry treat.py runs of the none and gated arms (short path, six locations, 3 per location), with the
    same short-path patches active in the test. Shared by the module's tests: one that edits a run
    edits its own copy."""
    _small_treat(monkeypatch)
    return dict(_two_treat_runs_once)


@pytest.mark.xdist_group("readout_two_treat_runs")    # one worker builds the shared runs
def test_time_dose_and_summary(two_treat_runs, tmp_path):
    s = RO.treat_run_summary(two_treat_runs["none"], "none", "sA")
    ref = treat.summarize(two_treat_runs["none"])
    assert s["dose_complete"] and s["treatment_time_s"] == ref["treatment_time_s"] > 0
    assert s["n_runs"] == 1 and s["suspect_fires"] == ref["suspect_fires"] and s["fires"] == ref["fires"]
    with pytest.raises(ValueError, match="site"):
        RO.treat_run_summary(two_treat_runs["none"], "none", "sB")
    with pytest.raises(ValueError):                                       # two sites in one chain
        RO.treat_run_summary([two_treat_runs["none"], two_treat_runs["gated"]])
    assert (s["arm"], s["variant"], s["param_set"], s["pulses_per_loc"], s["n_locs"]) == ("none", "offset", "no_cavitate", 3, 6)
    with pytest.raises(ValueError, match="not 'comp'"):
        RO.treat_run_summary(two_treat_runs["none"], "comp")
    ax = RO.grid_axis()
    cube = RO.cube_mask(ax, RO.prescribed_extent_mm())                   # cube_locs is the 6-location stand-in here
    md = tmp_path / "masks"
    md.mkdir()
    RO.write_mask(str(md / "sA_lesion_bmode.npz"), np.roll(cube, 2, axis=2), ax, "sA", "bmode", np.zeros(3), {})
    RO.write_mask(str(md / "sB_lesion_bmode.npz"), cube, ax, "sB", "bmode", np.zeros(3), {})
    with pytest.raises(FileExistsError):
        RO.write_mask(str(md / "sB_lesion_bmode.npz"), cube, ax, "sB", "bmode", np.zeros(3), {})
    entries = [{"arm": "none", "site": "sA", "treat_run": two_treat_runs["none"]},
               {"arm": "gated", "site": "sB", "treat_run": two_treat_runs["gated"]}]
    with pytest.raises(ValueError, match="one arm per site"):
        RO.summarize_arms([entries[0], dict(entries[1], site="sA")], str(md))
    rows, info = RO.summarize_arms(entries, str(md))
    by = {r["arm"]: r for r in rows}
    assert by["gated"]["bmode_dice_prescribed"] == 1.0 and by["gated"]["bmode_dice_gated"] == 1.0
    assert 0 < by["none"]["bmode_dice_prescribed"] < 1 and by["none"]["bmode_dice_gated"] == by["none"]["bmode_dice_prescribed"]
    assert by["none"]["section_volume_mm3"] is None
    assert by["none"]["treatment_time_s"] < by["gated"]["treatment_time_s"]   # none fires every frame
    csv_path = RO.write_csv_x(str(tmp_path / "r.csv"), rows)
    assert open(csv_path).read().count("\n") == 3
    with pytest.raises(FileExistsError):
        RO.write_csv_x(csv_path, rows)
    fig = RO.summary_figure(rows, info)
    assert isinstance(fig, matplotlib.figure.Figure) and len(fig.axes) == 8
    matplotlib.pyplot.close(fig)
    p = RO.main(["summary", "--arm", "none", "sA", two_treat_runs["none"], "--arm", "gated", "sB",
                 two_treat_runs["gated"], "--mask-dir", str(md), "--out-dir", str(tmp_path / "out")])
    assert os.path.exists(p) and os.path.exists(p[:-4] + ".png")
    assert by["none"]["bmode_mask_path"] == str(md / "sA_lesion_bmode.npz")
    assert by["none"]["bmode_mask_sha256"] == RO._sha256(str(md / "sA_lesion_bmode.npz"))
    assert by["none"]["refs_file"] == "(synthetic)" and by["none"]["targets_sha256"] is None   # synthetic references
    assert "bmode_mask_sha256" in open(csv_path).readline()
    with pytest.raises(ValueError, match="site"):
        RO.read_mask(str(md / "sA_lesion_bmode.npz"), "sB")


@pytest.mark.xdist_group("readout_two_treat_runs")    # one worker builds the shared runs
def test_summary_refuses_aborted_run_and_foreign_targets(two_treat_runs, tmp_path, monkeypatch):
    import h5py
    ax = RO.grid_axis()
    md = tmp_path / "masks"
    md.mkdir()
    RO.write_mask(str(md / "sA_lesion_bmode.npz"), RO.cube_mask(ax, RO.prescribed_extent_mm()), ax, "sA", "bmode",
                  np.zeros(3), {"targets_sha256": "a" * 64})
    entries = [{"arm": "none", "site": "sA", "treat_run": two_treat_runs["none"]}]
    monkeypatch.setattr(RO, "refs_targets_sha", lambda refs: "b" * 64)       # the treatment's I3 used other targets
    with pytest.raises(ValueError, match="not the same trajectory file"):
        RO.summarize_arms(entries, str(md))
    monkeypatch.setattr(RO, "refs_targets_sha", lambda refs: "a" * 64)
    assert RO.summarize_arms(entries, str(md))[0][0]["targets_sha256"] == "a" * 64
    own = shutil.copy2(two_treat_runs["none"], tmp_path / os.path.basename(two_treat_runs["none"]))
    with h5py.File(own, "a") as fh:                                         # this test's own copy of the run
        fh.attrs["aborted"] = True
    with pytest.raises(ValueError, match="not closed cleanly"):
        RO.treat_run_summary(str(own), "none", "sA")


def test_refs_targets_sha(tmp_path):
    assert RO.refs_targets_sha({"path": "", "sha256": ""}) is None
    i3 = str(tmp_path / "s_refs.npz")
    np.savez(i3, targets_sha256=np.array("c" * 64))
    assert RO.refs_targets_sha({"path": i3, "sha256": RO._sha256(i3)}) == "c" * 64
    with pytest.raises(ValueError, match="changed"):
        RO.refs_targets_sha({"path": i3, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="does not exist"):
        RO.refs_targets_sha({"path": str(tmp_path / "none.npz"), "sha256": ""})


def test_resumed_chain_time_and_dose(monkeypatch, cal_path, tmp_path):
    """A run stopped by the end of its path, resumed with --resume-from: dose from the last run's seeded
    counts, time summed over the chain; a chain given out of order or without its first run is refused."""
    monkeypatch.setattr(BR, "RESP_EXTENT_M", (0.002, 0.006, 0.002))
    monkeypatch.setattr(BR, "RESP_PERIOD_S", 3.0)
    monkeypatch.setattr(treat, "CAPTURE_BREATHS", 1)
    monkeypatch.setattr(treat, "CAPTURE_PRF_HZ", 50.0)
    monkeypatch.setattr(treat, "SETTLE_S", 0.5)
    monkeypatch.setitem(treat.PARAM_SETS, "no_cavitate",
                        dict(treat.PARAM_SETS["no_cavitate"], frame_prf_hz=10.0, pulses_per_loc=10))
    cube = steering.cube_locs()[:6]
    monkeypatch.setattr(steering, "cube_locs", lambda: cube)
    base = ["--calibration", cal_path, "--fake-refs", "3", "--arm", "none", "--variant", "offset", "--params",
            "no_cavitate", "--channels", "16", "--site", "sA", "--out-dir", str(tmp_path / "runs")]
    first = treat.main(base + ["--breaths", "1"])
    s1 = treat.summarize(first)
    assert not s1["dose_complete"] and s1.get("treatment_time_s") is None
    second = treat.main(base + ["--breaths", "4", "--resume-from", first])
    s2 = treat.summarize(second)
    assert s2["dose_complete"] and s2["seed_fires"] == s1["fires"]
    with pytest.raises(ValueError, match="whole chain"):
        RO.treat_run_summary(second, "none", "sA")
    with pytest.raises(ValueError):
        RO.treat_run_summary([second, first], "none", "sA")
    c = RO.treat_run_summary([first, second], "none", "sA")
    with runfile.RunFile(first) as rf:
        t = rf.phase("treat").frames["host_t"]
    assert c["n_runs"] == 2 and c["dose_complete"] and c["count_min"] == s2["count_min"] >= 10
    assert c["treatment_time_s"] == pytest.approx(float(t[-1] - t[0]) + s2["treatment_time_s"])
    assert c["fires"] == s1["fires"] + s2["fires"] and c["suspect_fires"] == s1["suspect_fires"] + s2["suspect_fires"]
