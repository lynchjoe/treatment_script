"""registration.py on synthetic clouds: clicks generated from a known T_AW through real GE sidecars,
in pigMotion session files that pigMotion itself loads (checked in its venv when present).

The forward model here (``clicks_for``, ``rot``) is written out independently of the module: the
image plane's lateral direction is built from pigMotion's README sentence ("image-right axis along
(cos t, sin t); flip_y -> (cos t, -sin t)"), and the pixel coordinate from the test box's own numbers
(lateral -40 mm at x = 0, 0.2 mm per pixel, depth 0 at y = 0), not from registration.lateral_axes or
ge_capture.pixel_to_probe_mm."""

import json
import os
import subprocess

import numpy as np
import pytest

import ge_capture as G
import registration as REG

HAVE_PIGMOTION = os.path.exists(G.PIGMOTION_PYTHON)
ANGLES = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
IMG_W, IMG_H = 400, 400
BOX = ((-0.04, 0.0, 0.0), (0.08, 0.0, 0.0), (0.0, 0.08, 0.0))            # metres: x from -40 mm, 80 x 80 mm
LEFT_EDGE_MM, PX_MM = -40.0, 0.2                                           # the same box, as the forward model reads it


def rot(axis, deg):
    """Explicit rotation matrices about x, y or z (right-handed)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def true_T(tilt_deg=1.0):
    T = np.eye(4)
    T[:3, :3] = rot("z", 37.0) @ rot("x", tilt_deg)
    T[:3, 3] = [0.4e-3, -0.7e-3, -48e-3]                                   # probe face ~48 mm from the focus
    return T


def make_clips(out_dir, tag, angles=ANGLES, n_frame=2, dt_s=0.025, skip_at=None, arm_run=None):
    """One tiny real take per angle (mp4 + sidecar) whose geometry is a 400 x 400 px, 0.2 mm box.
    ``skip_at``: scanner index jumps by 2 after that frame (one dropped frame)."""
    paths = {}
    idx = np.arange(n_frame) + (0 if skip_at is None else (np.arange(n_frame) > skip_at))
    for a in angles:
        frames = np.tile(np.arange(16, dtype=np.uint8) * 8, (n_frame, 16, 1))   # (n_frame, 16, 16) a ramp: not blank
        clip = G.Clip(frames=frames, host_time_s=np.arange(n_frame) * dt_s,
                      host_perf_s=np.arange(n_frame) * dt_s, scanner_time_s=idx * dt_s,
                      scanner_index=idx, geometry=G.geometry_from_box(*BOX, IMG_W, IMG_H), meta={"source": "test"})
        run = arm_run.format(a=a) if arm_run else None                   # "{a:g}" names one arm run per angle
        paths[a] = G.write_take(clip, out_dir, a, tag, "still" if n_frame <= 2 else "clip", arm_run=run,
                                save_raw=False)["mp4"]
    return paths


def clicks_for(p_W_m, angle, x_sign, flip_y, axis_offset_mm=0.0):
    """Image (x, y) px of a W point seen at ``angle`` (independent forward model, module docstring)."""
    t = np.radians(angle)
    e_right = np.array([np.cos(t), (-np.sin(t) if flip_y else np.sin(t)), 0.0])   # W direction of +lateral u
    u_mm = float(e_right @ p_W_m) * 1e3
    probe_lateral_mm = u_mm / x_sign + axis_offset_mm                              # x_sign = +-1
    return (probe_lateral_mm - LEFT_EDGE_MM) / PX_MM, p_W_m[2] * 1e3 / PX_MM


def session_dict(paths, clicks_by_angle, x_positive, flip_y, start=0, end=0, frame_count=2, fps=40.0,
                 smoothing=1e-3, scale=None):
    """A pigMotion schema-2 session (session.py to_dict layout); clicks_by_angle {angle: {k: (x, y)}}."""
    vids = [{"path": paths[a], "angle_deg": a, "start": start, "end": end, "frame_count": frame_count, "fps": fps,
             "clicks": {str(k): list(xy) for k, xy in clicks_by_angle[a].items()}, "hidden": [], "width": None}
            for a in sorted(paths)]
    return {"version": 2, "videos": vids, "angle_mode": "filename", "spacing_deg": 30.0, "use_end_frames": True,
            "stride": 1, "x_positive": x_positive, "flip_y": flip_y,
            "scale": scale or {"p1": None, "p2": None, "mm": None, "video_index": None, "frame": None},
            "stage": "click", "smoothing": smoothing, "slice_mm": 3.0}


def cloud_sessions(tmp_path, T, x_positive="left", flip_y=True, axis_offset_mm=0.0, noise_mm=0.0, seed=0,
                   gen_flip_y=None, points=None):
    """Write one pigMotion session per cloud; returns the clouds list for registration.register."""
    rng = np.random.default_rng(seed)
    x_sign = -1 if x_positive == "left" else 1
    gen_flip_y = flip_y if gen_flip_y is None else gen_flip_y
    clouds = []
    Tinv = np.linalg.inv(T)
    for lab, p_mm in (points or REG.CLOUD_POINTS_A_MM).items():
        p_A = np.asarray(p_mm, float) * 1e-3
        p_W = Tinv[:3, :3] @ p_A + Tinv[:3, 3]
        d = str(tmp_path / f"clouds_{lab}")
        paths = make_clips(d, lab)
        ck = {}
        for a in ANGLES:
            x, y = clicks_for(p_W, a, x_sign, gen_flip_y, axis_offset_mm)
            ck[a] = {0: (x + rng.normal(0, noise_mm / PX_MM), y + rng.normal(0, noise_mm / PX_MM))}
        sp = os.path.join(d, f"{lab}.session.json")
        with open(sp, "w") as fh:
            json.dump(session_dict(paths, ck, x_positive, flip_y), fh)
        clouds.append({"label": lab, "commanded_A_m": p_A, "pigmotion": sp})
    return clouds


def test_forward_model_agrees_with_sidecar_geometry():
    g = G.geometry_from_box(*BOX, IMG_W, IMG_H)
    np.testing.assert_allclose(G.pixel_to_probe_mm(g, [(0.0, 0.0), (400.0, 400.0)]), [[-40, 0], [40, 80]])


def test_kabsch_and_axis_fit_recover_exact_transforms():
    rng = np.random.default_rng(1)
    P = rng.normal(0, 5e-3, (6, 3))
    T = true_T(0.0)
    Q = P @ T[:3, :3].T + T[:3, 3]
    for fn in (REG.kabsch, REG.fit_about_axis):
        R, t = fn(P, Q)
        np.testing.assert_allclose(REG.homogeneous(R, t), T, atol=1e-12)
    T4 = true_T(4.0)
    R, t = REG.kabsch(P, P @ T4[:3, :3].T + T4[:3, 3])
    np.testing.assert_allclose(REG.homogeneous(R, t), T4, atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


@pytest.mark.parametrize("x_positive,flip_y", [("right", False), ("left", True)])
def test_register_recovers_T_exactly_with_seven_clouds(tmp_path, x_positive, flip_y):
    assert set(REG.CLOUD_POINTS_A_MM) == {"c0", "xp", "xn", "yp", "yn", "zp", "zn"}
    T = true_T(1.0)
    clouds = cloud_sessions(tmp_path, T, x_positive, flip_y)
    reg = REG.register(clouds)
    np.testing.assert_allclose(reg["T_AW"], T, atol=1e-9)
    assert reg["rms_m"] < 1e-9 and not reg["warnings"] and not REG.refusals(reg)
    assert reg["probe_axis_angle_free_deg"] == pytest.approx(1.0, abs=1e-6)
    assert reg["rms_axis_m"] > 1e-6                        # the axis-held fit cannot represent the 1 deg tilt
    assert reg["W"]["axis_offset_mm_fitted"] == pytest.approx(0.0, abs=1e-9)
    path = REG.write_registration(reg, str(tmp_path / "out"))
    path2 = REG.write_registration(reg, str(tmp_path / "out"))
    assert path != path2 and os.path.basename(path).startswith("registration_")
    back = REG.read_registration(path)
    np.testing.assert_allclose(back["T_AW"], T, atol=1e-9)
    assert len(back["clouds"]) == 7 and back["clouds"][0]["n_views"] == len(ANGLES)
    assert "RMS" in REG.report(back)


def test_losing_any_one_cloud_still_registers(tmp_path):
    T = true_T(2.0)
    clouds = cloud_sessions(tmp_path, T)
    for j in range(len(clouds)):
        reg = REG.register(clouds[:j] + clouds[j + 1:])
        np.testing.assert_allclose(reg["T_AW"], T, atol=1e-9)


def test_collinear_clouds_refused(tmp_path):
    pts = {k: REG.CLOUD_POINTS_A_MM[k] for k in ("c0", "xp", "xn")}
    clouds = cloud_sessions(tmp_path, true_T(0.0), points=pts)
    with pytest.raises(ValueError, match="collinear"):
        REG.register(clouds)
    near = {**pts, "yp": (0.0, 0.5, 0.0)}                  # 0.5 mm off the line: spread 0.25 mm < 1 mm
    with pytest.raises(ValueError, match="collinear"):
        REG.register(cloud_sessions(tmp_path / "n", true_T(0.0), points=near))


def test_mirrored_W_refused(tmp_path):
    """Wrong flip_y label: refused by the axis check; with z clouds the residual shows it too."""
    T = true_T(0.0)
    clouds = cloud_sessions(tmp_path, T, "right", flip_y=False, gen_flip_y=True)
    with pytest.raises(ValueError, match="mirrored"):
        REG.register(clouds)
    with pytest.raises(ValueError, match="mirrored"):
        REG.register(clouds, fit="axis")
    flat = [c for c in clouds if c["label"] not in ("zp", "zn")]
    with pytest.raises(ValueError, match="mirrored"):
        REG.register(flat)                                  # coplanar: zero residual, the axis angle still refuses
    # the residual signal the z clouds add, measured on the located points directly
    pms = [REG.read_pigmotion(c["pigmotion"]) for c in clouds]
    P_W = np.stack([REG.locate_w(REG.views_at(pm, 0), 1, False)["p_W_m"] for pm in pms])
    P_A = np.stack([c["commanded_A_m"] for c in clouds])
    R, t = REG.kabsch(P_W, P_A)
    assert np.sqrt(((P_W @ R.T + t - P_A) ** 2).sum(1).mean()) > 1e-3
    R, t = REG.kabsch(P_W[:5], P_A[:5])
    assert np.sqrt(((P_W[:5] @ R.T + t - P_A[:5]) ** 2).sum(1).mean()) < 1e-9


def test_refusals_on_a_written_I2(tmp_path):
    reg = REG.register(cloud_sessions(tmp_path, true_T(0.0)))
    path = REG.write_registration(reg, str(tmp_path / "o"))
    d = json.load(open(path))
    d["probe_axis_angle_free_deg"] = 178.0
    assert any("mirrored" in r for r in REG.refusals(d))


def test_axis_offset_fit_and_apply(tmp_path):
    T = true_T(0.5)
    clouds = cloud_sessions(tmp_path, T, "right", False, axis_offset_mm=0.8)
    reg = REG.register(clouds)
    assert reg["W"]["axis_offset_mm_fitted"] == pytest.approx(0.8, abs=1e-9)
    # same views for every cloud: the offset biases every W point by one vector, which T absorbs ...
    assert reg["rms_m"] < 1e-9
    np.testing.assert_allclose(reg["T_AW"][:3, :3], T[:3, :3], atol=1e-9)
    assert np.linalg.norm(reg["T_AW"][:3, 3] - T[:3, 3]) > 0.3e-3
    # ... and only the per-view lateral residuals show it
    assert all(np.abs(c["view_lateral_residual_mm"]).max() > 0.3 for c in reg["clouds"])
    reg2 = REG.register(clouds, apply_axis_offset=True)
    assert reg2["W"]["axis_offset_mm_applied"] == pytest.approx(0.8)
    np.testing.assert_allclose(reg2["T_AW"], T, atol=1e-9)


def test_noise_gives_sub_mm_rms(tmp_path):
    reg = REG.register(cloud_sessions(tmp_path, true_T(0.0), "left", True, noise_mm=0.1, seed=3))
    assert 1e-5 < reg["rms_m"] < 0.3e-3
    assert reg["probe_axis_angle_free_deg"] < REG.PROBE_AXIS_TOL_DEG


def test_refusals(tmp_path):
    clouds = cloud_sessions(tmp_path, true_T(0.0))
    with pytest.raises(ValueError, match="need >= 3"):
        REG.register(clouds[:2])
    d = json.load(open(clouds[0]["pigmotion"]))
    d["x_positive"] = None
    bad = tmp_path / "unlabelled.json"
    bad.write_text(json.dumps({"session": d}))                 # export-JSON layout
    with pytest.raises(ValueError, match="not labelled"):
        REG.read_pigmotion(str(bad))
    d["x_positive"] = "right"
    d["flip_y"] = not d["flip_y"]
    clash = tmp_path / "clash.json"
    clash.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="disagree"):
        REG.register(clouds[1:] + [{**clouds[0], "pigmotion": str(clash)}])
    one = {**d, "videos": d["videos"][:1]}
    lone = tmp_path / "one_view.json"
    lone.write_text(json.dumps(one))
    with pytest.raises(ValueError, match="view"):
        REG.locate_w(REG.views_at(REG.read_pigmotion(str(lone)), 0), 1, False)


def clouds_json(path, clouds, incomplete=()):
    """fire_clouds.py's record layout: per cloud label, point_A_m (m), completed."""
    rec = {"script": "fire_clouds.py", "params": "cavitate", "complete": not incomplete,
           "clouds": [{"label": c["label"], "point_A_m": np.asarray(c["commanded_A_m"]).tolist(),
                       "completed": c["label"] not in incomplete} for c in clouds]}
    with open(path, "w") as fh:
        json.dump(rec, fh)
    return str(path)


def test_cli_writes_I2(tmp_path):
    clouds = cloud_sessions(tmp_path, true_T(0.0), "right", False)
    cj = clouds_json(tmp_path / "clouds_101010.json", clouds)
    args = [f"--cloud={c['label']}={c['pigmotion']}" for c in clouds] + ["--clouds-json", cj,
                                                                          "--out-dir", str(tmp_path / "o")]
    assert REG.main(args) == 0
    (f,) = os.listdir(tmp_path / "o")
    reg = REG.read_registration(str(tmp_path / "o" / f))
    for c in reg["clouds"]:
        assert set(c) >= {"commanded_A_m", "located_W_m", "residual_m"}
    assert {"T_AW", "rms_m"} <= set(reg)
    assert reg["clouds_json"]["path"] == cj and reg["clouds_json"]["sha256"] == G.sha256_file(cj)
    assert reg["save_dir"]
    for c, cmd in zip(reg["clouds"], clouds):                   # the points fired, not the module table
        np.testing.assert_allclose(c["commanded_A_m"], cmd["commanded_A_m"])


def test_cli_refuses_incomplete_or_missing_cloud(tmp_path):
    clouds = cloud_sessions(tmp_path, true_T(0.0), "right", False)
    args = [f"--cloud={c['label']}={c['pigmotion']}" for c in clouds] + ["--out-dir", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        REG.main(args + ["--clouds-json", clouds_json(tmp_path / "c1.json", clouds, incomplete=("xp",))])
    with pytest.raises(SystemExit):
        REG.main(args + ["--clouds-json", clouds_json(tmp_path / "c2.json", clouds[1:])])
    with pytest.raises(ValueError, match="not completed"):
        REG.read_clouds_record(str(tmp_path / "c1.json"), ["c0", "xp"])
    assert not os.path.exists(tmp_path / "o")


_LOAD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from pigmotion.session import Session
s = Session.load(sys.argv[2])
print(json.dumps({"L": s.common_length(), "complete": s.complete_videos(), "required": s.required_indices(0),
                  "x_sign": s.x_sign, "angles": [v.angle_deg for v in s.videos]}))
"""


@pytest.mark.skipif(not HAVE_PIGMOTION, reason="pigMotion venv missing")
def test_cloud_sessions_are_valid_pigmotion_sessions(tmp_path):
    """END = START gives L = 1, so frame 0 is the only frame pigMotion asks to label."""
    clouds = cloud_sessions(tmp_path, true_T(0.0), "left", True)
    r = subprocess.run([G.PIGMOTION_PYTHON, "-c", _LOAD, G.PIGMOTION_REPO, clouds[0]["pigmotion"]],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["L"] == 1 and out["required"] == [0] and out["complete"] == list(range(len(ANGLES)))
    assert out["x_sign"] == -1 and out["angles"] == list(ANGLES)


# ---- stated geometry (no clouds) ---------------------------------------------------------------
def clicks_from_A(p_A_m, angle, x_positive, sigma, depth_mm):
    """Image (x, y) px of an A point on the stated bench, written from the bench statement alone (no W):
    the probe looks along A +z with its rotation axis on the array z axis, the array origin ``depth_mm``
    below the face; the +x-labelled image side points along (cos t, sigma sin t, 0) in A."""
    t = np.radians(angle)
    e_label = np.array([np.cos(t), sigma * np.sin(t), 0.0])
    e_right = e_label if x_positive == "right" else -e_label
    lateral_mm = float(e_right @ np.asarray(p_A_m, float)) * 1e3
    return (lateral_mm - LEFT_EDGE_MM) / PX_MM, (depth_mm + p_A_m[2] * 1e3) / PX_MM


def stated_cloud_sessions(tmp_path, depth_mm, x_positive, sigma):
    """cloud_sessions, but with clicks from the stated bench (clicks_from_A) instead of a T_AW."""
    clouds = []
    for lab, p_mm in REG.CLOUD_POINTS_A_MM.items():
        p_A = np.asarray(p_mm, float) * 1e-3
        d = str(tmp_path / f"clouds_{lab}")
        paths = make_clips(d, lab)
        ck = {a: {0: clicks_from_A(p_A, a, x_positive, sigma, depth_mm)} for a in ANGLES}
        sp = os.path.join(d, f"{lab}.session.json")
        with open(sp, "w") as fh:
            json.dump(session_dict(paths, ck, x_positive, sigma == -1), fh)
        clouds.append({"label": lab, "commanded_A_m": p_A, "pigmotion": sp})
    return clouds


@pytest.mark.parametrize("x_positive", ["left", "right"])
@pytest.mark.parametrize("flip_y", [False, True])
def test_geometric_T_AW(tmp_path, x_positive, flip_y):
    reg = REG.geometric_registration(77.5, x_positive, flip_y)
    T = np.eye(4)
    T[2, 3] = -77.5e-3
    np.testing.assert_array_equal(reg["T_AW"], T)                       # R = I whichever side is labelled +x
    assert reg["source"] == REG.SOURCE_GEOMETRY and reg["rms_m"] is None and "clouds" not in reg
    assert reg["W"]["x_sign"] == (-1 if x_positive == "left" else 1) and reg["W"]["flip_y"] is flip_y
    assert reg["W"]["axis_offset_mm_applied"] == 0.0 and reg["stated"]["origin_depth_mm"] == 77.5
    assert REG.refusals(reg) == []
    path = REG.write_registration(reg, str(tmp_path))
    path2 = REG.write_registration(reg, str(tmp_path))
    assert path != path2 and os.path.basename(path).startswith("registration_geometry_")
    back = REG.read_registration(path)
    np.testing.assert_array_equal(back["T_AW"], T)
    assert REG.refusals(back) == [] and "T_AW_free" not in back and back["rms_m"] is None
    text = REG.report(back)
    assert "STATED GEOMETRY" in text and "not checked" in text and f"image {x_positive}" in text
    d = json.load(open(path))
    d["T_AW"][1][1] = -1.0                                              # a mirrored hand edit
    assert any("proper rotation" in r for r in REG.refusals(d))
    assert REG.refusals({**d, "source": "guess"}) == ["unknown registration source 'guess'"]


def test_geometric_registration_refusals():
    for args in ((0.0, "left", False), (float("nan"), "left", False), (77.5, "up", False)):
        with pytest.raises(ValueError):
            REG.geometric_registration(*args)


@pytest.mark.parametrize("x_positive,sigma", [("left", 1), ("left", -1), ("right", 1), ("right", -1)])
def test_geometric_T_AW_maps_stated_bench_clicks_to_A(x_positive, sigma):
    """Points located in W from clicks of the stated bench land on their A positions through the
    geometric T_AW when pigMotion's flip_y matches the rotation sense, and are mirrored when not."""
    depth_mm = 60.0
    g = G.geometry_from_box(*BOX, IMG_W, IMG_H)
    pts_A = np.array([[0, 0, 0], [3e-3, -2e-3, 4e-3], [-1e-3, 5e-3, -6e-3]])
    for flip_y in (sigma == -1, sigma != -1):
        reg = REG.geometric_registration(depth_mm, x_positive, flip_y)
        for p_A in pts_A:
            views = []
            for a in ANGLES:
                lat, dep = G.pixel_to_probe_mm(g, clicks_from_A(p_A, a, x_positive, sigma, depth_mm))
                views.append({"angle_deg": a, "lateral_mm": float(lat), "depth_mm": float(dep)})
            p_W = REG.locate_w(views, reg["W"]["x_sign"], flip_y)["p_W_m"]
            got = REG.apply_T(reg["T_AW"], p_W)
            if flip_y == (sigma == -1):
                np.testing.assert_allclose(got, p_A, atol=1e-12)
            else:
                np.testing.assert_allclose(got, p_A * [1, -1, 1], atol=1e-12)


@pytest.mark.parametrize("x_positive,sigma", [("left", 1), ("right", -1)])
def test_clouds_on_the_stated_bench_register_to_the_geometric_T(tmp_path, x_positive, sigma):
    reg = REG.register(stated_cloud_sessions(tmp_path, 60.0, x_positive, sigma))
    geo = REG.geometric_registration(60.0, x_positive, sigma == -1)
    np.testing.assert_allclose(reg["T_AW"], geo["T_AW"], atol=1e-9)
    assert reg["source"] == REG.SOURCE_CLOUDS and (reg["W"]["x_sign"], reg["W"]["flip_y"]) == \
        (geo["W"]["x_sign"], geo["W"]["flip_y"])


def test_cli_writes_geometric_I2(tmp_path, capsys):
    out = str(tmp_path / "o")
    args = ["geometry", "--origin-depth-mm", "77.5", "--x-positive", "left", "--out-dir", out]
    assert REG.main(args + ["--no-flip-y"]) == 0
    assert REG.main(args + ["--flip-y"]) == 0
    files = sorted(os.listdir(out))
    assert len(files) == 2 and all(f.startswith("registration_geometry_") for f in files)
    regs = [REG.read_registration(os.path.join(out, f)) for f in files]
    assert sorted(r["W"]["flip_y"] for r in regs) == [False, True]
    assert all(r["W"]["x_sign"] == -1 and r["T_AW"][2, 3] == pytest.approx(-77.5e-3) and r["save_dir"]
               for r in regs)
    text = capsys.readouterr().out
    assert "STATED GEOMETRY" in text and "+x labelled on the image left" in text
    with pytest.raises(SystemExit):                                     # flip_y must be stated
        REG.main(args)
    with pytest.raises(SystemExit):
        REG.main(["geometry", "--origin-depth-mm", "-1", "--x-positive", "left", "--flip-y", "--out-dir", out])
    assert len(os.listdir(out)) == 2
