"""ge_capture / hw_ge without a scanner: a numpy frame source in-process, PyAppAPI's synthetic movie
in a subprocess (a host-library crash cannot take pytest down), pigMotion's reader in its own venv."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

import ge_capture as G

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
HAVE_PIGMOTION = os.path.exists(G.PIGMOTION_PYTHON)
HAVE_SDK = os.path.isdir(os.path.join(os.path.dirname(G.APPAPI_DIR), "..", "packages", "lib"))
GEOM_BOX = ((-0.02, 0.0, 0.0), (0.04, 0.0, 0.0), (0.0, 0.05, 0.0))      # 40 x 50 mm box, metres


class FakeSource:
    """Numpy frames at ~fps with a scanner clock, index and a moving bright dot."""

    def __init__(self, W=80, H=100, fps=50.0, skip_every=0):
        self.W, self.H, self.fps, self.skip = W, H, fps, skip_every
        self.i, self.t_next = 0, 0.0
        import time
        self._time = time

    def poll(self):
        now = self._time.perf_counter()
        if now < self.t_next:
            return None
        self.t_next = now + 1.0 / self.fps
        self.i += 2 if (self.skip and self.i % self.skip == self.skip - 1) else 1
        f = np.zeros((self.H, self.W), np.uint8)
        f[20 + self.i % 40, 30] = 255
        f[::7, :] += 40
        f[:, :10] = 200                                     # left-right asymmetric: a mirrored mp4 is detectable
        return f, self._time.time(), now, self.i / self.fps, self.i

    def geometry(self):
        return G.geometry_from_box(*GEOM_BOX, self.W, self.H)

    def describe(self):
        return {"source": "fake"}


def test_geometry_and_pixel_mapping():
    g = G.geometry_from_box(*GEOM_BOX, 80, 100)
    assert g["mm_per_px"] == pytest.approx([0.5, 0.5])
    assert g["axis_x_px"] == pytest.approx(40.0) and g["face_y_px"] == pytest.approx(0.0)
    # pixel edges at integers: the image centre column edge is lateral 0, the bottom edge is 50 mm
    np.testing.assert_allclose(G.pixel_to_probe_mm(g, [[40.0, 0.0], [80.0, 100.0], [0.5, 0.5]]),
                               [[0.0, 0.0], [20.0, 50.0], [-19.75, 0.25]], atol=1e-12)
    assert G.pixel_to_probe_mm(g, (40.0, 10.0)).shape == (2,)


def test_angle_labels_and_tags(tmp_path):
    assert G.angle_label(0) == "000" and G.angle_label(30.0) == "030" and G.angle_label(12.5) == "012.5"
    assert G.angle_label(359.9) == "359.9" and G.angle_label(0.1) == "000.1"
    for bad in (-1, 360, float("nan"), 359.96, 12.25):     # 359.96 would print "360.0"; 12.25 "012.2"
        with pytest.raises(ValueError):
            G.angle_label(bad)
    with pytest.raises(ValueError):
        G.free_stem(str(tmp_path), 0, "bad tag")
    with pytest.raises(ValueError):
        G.free_stem(str(tmp_path), 0, "a_b")              # '_' would split the tag ambiguously


def test_record_write_and_never_overwrite(tmp_path):
    src = FakeSource(skip_every=10)
    clip = G.record(src, 0.4)
    assert clip.n_frame > 5 and clip.frames.dtype == np.uint8 and clip.frames.shape[1:] == (100, 80)
    t = G.timing_summary(clip)
    assert t["dropped_frames"] >= 1 and t["fps_nominal"] == pytest.approx(50.0, rel=0.05)
    p1 = G.write_take(clip, str(tmp_path), 20, "site1", "clip", arm_run="armonly_a.h5", duration_s=0.4)
    assert os.path.basename(p1["mp4"]) == "020_site1.mp4" and not p1["retake"]
    before = {k: open(p1[k], "rb").read() for k in ("mp4", "sidecar", "npz")}
    p2 = G.write_take(clip, str(tmp_path), 20, "site1", "clip")
    assert os.path.basename(p2["mp4"]) == "020_site1_r2.mp4" and p2["retake"]
    assert {k: open(p1[k], "rb").read() for k in ("mp4", "sidecar", "npz")} == before
    with pytest.raises(FileExistsError):
        G.write_mp4(clip.frames, 50.0, p1["mp4"])
    side = G.read_sidecar(p1["mp4"])
    assert side["angle_deg"] == 20.0 and side["kind"] == "clip" and side["arm_run"] == "armonly_a.h5"
    assert side["n_frame"] == clip.n_frame and side["geometry"]["mm_per_px_mean"] == pytest.approx(0.5)
    assert len(side["timestamps"]["host_time_s"]) == clip.n_frame
    assert side["files"] == {"mp4": "020_site1.mp4", "npz": "020_site1.npz"}
    raw = np.load(p1["npz"])
    np.testing.assert_array_equal(raw["frames"], clip.frames)
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".")]      # no temp files left behind


def test_odd_size_and_single_frame_still(tmp_path):
    src = FakeSource(W=81, H=99)
    clip = G.record(src, 0.0)                              # zero length still: exactly one frame
    assert clip.n_frame >= 1
    p = G.write_take(clip, str(tmp_path), 90, "c0", "still")
    side = G.read_sidecar(p["mp4"])
    assert side["video_size_px"] == [82, 100] and side["geometry"]["image_size_px"] == [81, 99]
    if HAVE_PIGMOTION:
        r = G.pigmotion_reopen(p["mp4"], p["npz"])
        assert r["frame_count"] == clip.n_frame and r["angle_deg"] == 90.0
        assert (r["width"], r["height"]) == (82, 100)                      # padded right / bottom only
        assert r["mad_first"] < 3.0


@pytest.mark.skipif(not HAVE_PIGMOTION, reason="pigMotion venv (cv2) missing")
def test_pigmotion_reads_clip(tmp_path):
    clip = G.record(FakeSource(), 0.5)
    p = G.write_take(clip, str(tmp_path), 140, "site2", "clip")
    r = G.pigmotion_reopen(p["mp4"], p["npz"])
    assert r["frame_count"] == clip.n_frame == r["raw_frames"] and r["reported_frame_count"] == clip.n_frame
    assert r["angle_deg"] == 140.0 and r["seek_reliable_after"]
    assert r["fps"] == pytest.approx(G.nominal_fps(clip), rel=1e-3)
    assert r["mad_first"] < 3.0 and r["mad_last"] < 3.0


def arm_file(path, angle_deg, t0, t1=None, aborted=False, arm_log=None, cycles=3):
    """A minimal S2 run file: root created_utc / closed_utc / aborted / params angle, one resp phase;
    ``arm_log`` (host_t, p_m) adds /arm_log."""
    import datetime
    import h5py
    iso = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()
    with h5py.File(path, "w") as fh:
        fh.attrs["created_utc"] = iso(t0)
        if t1 is not None:
            fh.attrs["closed_utc"] = iso(t1)
        if aborted is not None:
            fh.attrs["aborted"] = aborted
        if angle_deg is not None:
            fh.attrs["params"] = json.dumps({"s2": {"site": "s1", "angle_deg": angle_deg}})
        fh.create_group("phases/test").attrs["trajectory_meta"] = json.dumps(
            {"kind": "resp", "breath_variation": False, "move_s": 2.4, "period_s": 4.0, "dwell_s": 1.6,
             "cycles": cycles})
        if arm_log is not None:
            fh["arm_log/host_t"], fh["arm_log/p_m"] = arm_log
    return str(path)


def one_breath_log(length_s, breath_at_s, move_s=2.4, t_host0=5000.0):
    """An arm log (host_t, p_m) of length_s at 125 Hz on a perf_counter-like clock, at home but for
    one 3 mm sin^2 excursion of move_s starting breath_at_s into the log."""
    t = np.arange(0.0, length_s, 0.008)                                         # (n,) s
    u = np.clip((t - breath_at_s) / move_s, 0.0, 1.0)
    p = np.zeros((len(t), 3))                                                   # (n, 3) m
    p[:, 1] = 3e-3 * np.sin(np.pi * u) ** 2
    return t_host0 + t, p


def test_clip_holds_whole_motion(tmp_path):
    """One-breath run: created t, closed t + 40, arm log the last 39.5 s (anchor slack 0.5 s), breath
    20 .. 22.4 s into the log = t + 20.5 .. t + 22.9."""
    t = 1.7e9
    run = arm_file(tmp_path / "run.h5", 20.0, t, t + 40, arm_log=one_breath_log(39.5, 20.0), cycles=1)
    inside = G.check_arm_times(run, t + np.arange(1.0, 39.0, 0.5), 20.0)["placement"]
    assert inside == {"case": "clip_in_run", "clip_s_from_run_start": [1.0, 38.5]}
    pl = G.check_arm_times(run, t + np.arange(5.0, 50.0, 0.5), 20.0)["placement"]
    assert pl["case"] == "motion_in_clip" and pl["n_excursions"] == 1 and pl["slack_s"] == pytest.approx(0.5, abs=0.01)
    assert pl["motion_s_from_clip_start"] == pytest.approx([15.5, 17.9], abs=0.02)
    for c0, c1 in ((21.5, 60.0), (-10.0, 22.0), (20.2, 60.0)):           # partial; partial; start inside the slack
        with pytest.raises(ValueError, match=r"neither lies inside the run nor holds all of its motion"):
            G.check_arm_times(run, t + np.arange(c0, c1, 0.5), 20.0)
    two = arm_file(tmp_path / "two.h5", 20.0, t, t + 40, arm_log=one_breath_log(39.5, 20.0), cycles=2)
    with pytest.raises(ValueError, match="1 excursions in the arm log, the path has 2"):
        G.check_arm_times(two, t + np.arange(5.0, 50.0, 0.5), 20.0)
    mp4 = unlinked_clip(tmp_path / "ge_a", t + 5.0, n=46, dt_s=1.0)         # t + 5 .. t + 50, same clock
    G.link_after_transfer(mp4, "run.h5", [clock_file(tmp_path / "c", 0.0, t)])
    d = G.read_link(mp4)
    assert d["arm_link"]["placement"]["case"] == "motion_in_clip" and "placement" not in d["arm_breathing"]
    assert d["arm_link"]["placement"]["motion_s_from_clip_start"] == pytest.approx([15.5, 17.9], abs=0.02)


def test_capture_session_scripted(tmp_path):
    import time
    now = time.time()
    arm_file(tmp_path / "run_000.h5", 0.0, now - 5, now + 120)
    arm_file(tmp_path / "run_030.h5", 30.0, now - 5, now + 120)
    answers = iter(["0", "", "", "run_030.h5", "run_000.h5",       # blank refused, wrong angle refused
                    "30", "", "none",                               # typed unlinked
                    "0", "", "run_000.h5", ""])
    done = G.capture_session(FakeSource(), str(tmp_path), "clip", ["s1"], 0.1, ask=lambda _p: next(answers),
                             native=False)
    names = [os.path.basename(d["mp4"]) for d in done]
    assert names == ["000_s1.mp4", "030_s1.mp4", "000_s1_r2.mp4"]
    sides = [G.read_sidecar(d["mp4"]) for d in done]
    assert [x["arm_run"] for x in sides] == ["run_000.h5", None, "run_000.h5"]
    assert [x["arm_link"]["checked"] for x in sides] == [True, False, True]
    assert sides[0]["arm_breathing"]["angle_deg"] == 0.0 and sides[0]["save_dir"]
    assert sides[0]["arm_link"]["placement"]["case"] == "clip_in_run" and "placement" not in sides[0]["arm_breathing"]
    done = G.capture_session(FakeSource(), str(tmp_path), "still", ["c0", "xp"], 0.05,
                             ask=lambda _p, a=iter(["45", "", "", ""]): next(a), native=False)
    assert [os.path.basename(d["mp4"]) for d in done] == ["045_c0.mp4", "045_xp.mp4"]
    assert G.read_sidecar(done[0]["mp4"])["kind"] == "still"


def test_check_arm_link_refusals(tmp_path):
    import time
    clip = G.record(FakeSource(), 0.05)
    t = float(clip.host_time_s[0])
    ok = arm_file(tmp_path / "ok.h5", 20.0, t - 5, t + 60)
    arm = G.check_arm_link(ok, clip, 20.0)
    assert arm["angle_deg"] == 20.0 and arm["placement"]["case"] == "clip_in_run"
    for name, kw, match in (("ab.h5", dict(aborted=True), "aborted"), ("unk.h5", dict(aborted=None), "aborted"),
                            ("ang.h5", dict(angle=30.0), "angle"), ("noang.h5", dict(angle=None), "no probe angle"),
                            ("late.h5", dict(t0=t + 1), "not recorded during"),
                            ("early.h5", dict(t1=t - 1), "not recorded during")):
        a = dict(angle=20.0, t0=t - 5, t1=t + 60, aborted=False)
        a.update(kw)
        p = arm_file(tmp_path / name, a["angle"], a["t0"], a["t1"], a["aborted"])
        with pytest.raises(ValueError, match=match):
            G.check_arm_link(p, clip, 20.0)
    p = arm_file(tmp_path / "mtime.h5", 20.0, t - 5)          # no closed_utc: the window ends at the file's mtime
    time.sleep(0.05)
    later = G.record(FakeSource(), 0.05)                      # recorded after the run's last write
    with pytest.raises(ValueError, match="not recorded during"):
        G.check_arm_link(p, later, 20.0)
    os.utime(p, (time.time() + 60, time.time() + 60))
    assert G.check_arm_link(p, later, 20.0)["window_utc_s"][1] > float(later.host_time_s[-1])


@pytest.mark.parametrize("hard_links", [True, False])
def test_link_into_place(tmp_path, monkeypatch, hard_links):
    """With and without hard links (exFAT: ENOTSUP): lands whole, temp gone, never replaces."""
    import errno
    if not hard_links:
        def no_link(*_a):
            raise OSError(errno.ENOTSUP, "Operation not supported")
        monkeypatch.setattr(os, "link", no_link)
    final = str(tmp_path / "a.json")
    for content in ("1", "2"):
        tmp = G._tmp_name(final, ".json")
        with open(tmp, "x") as fh:
            fh.write(content)
        if content == "1":
            G._link_into_place(tmp, final)
        else:
            with pytest.raises(FileExistsError):
                G._link_into_place(tmp, final)
        assert open(final).read() == "1" and os.listdir(tmp_path) == ["a.json"]


def test_take_never_leaves_mp4_without_sidecar(tmp_path, monkeypatch):
    clip = G.record(FakeSource(), 0.05)
    order = []
    link = G._link_into_place
    monkeypatch.setattr(G, "_link_into_place", lambda tmp, final: (order.append(os.path.basename(final)),
                                                                    link(tmp, final)))
    p = G.write_take(clip, str(tmp_path / "a"), 0, "x", "clip")
    assert order[0].endswith(G.SIDECAR_SUFFIX) and order[-1].endswith(".mp4") and os.path.exists(p["sidecar"])

    def boom(*_a, **_k):
        raise RuntimeError("sidecar failed")
    monkeypatch.setattr(G, "build_sidecar", boom)
    with pytest.raises(RuntimeError):
        G.write_take(clip, str(tmp_path / "b"), 0, "x", "clip")
    left = os.listdir(tmp_path / "b")
    assert left and all(f.startswith(".") and ".tmp" in f for f in left)   # no final name; the data kept in temps


def _run_hw(args, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    return subprocess.run([PY, os.path.join(EXP_DIR, "hw_ge.py"), *args, "--out-dir", str(tmp_path / "hw")],
                          capture_output=True, text=True, timeout=180, env=env)


@pytest.mark.skipif(not HAVE_SDK, reason="AppAPI SDK not extracted")
def test_hw_ge_synthetic_end_to_end(tmp_path):
    r = _run_hw(["--synthetic", "--seconds", "1"], tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    for step in ("connect", "frame rate", "geometry", "record") + (("reopen",) if HAVE_PIGMOTION else ()):
        assert any(line.split()[:1] == ["PASS"] and step in line for line in r.stdout.splitlines()), r.stdout
    side = G.read_sidecar(str(tmp_path / "hw" / "000_hwcheck.mp4"))
    assert side["scanner"]["source"] == "synthetic" and side["scanner"]["auth"] is False
    assert side["scanner"]["processing"] == "cartesian" and side["scanner"]["stream_size_as_requested"] is True
    assert any(line.split()[:2] == ["PASS", "content"] for line in r.stdout.splitlines()), r.stdout
    assert side["geometry"]["axis_x_px"] == pytest.approx(side["geometry"]["image_size_px"][0] / 2, abs=0.5)


@pytest.mark.skipif(not HAVE_SDK, reason="AppAPI SDK not extracted")
def test_auth_refused_on_macos_before_any_connect(tmp_path):
    """macOS: --auth refused before the network. Elsewhere (TLS present) it goes on to the TCP probe
    of a closed local port, which fails before any SDK connect is attempted."""
    r = _run_hw(["--auth", "--host", "127.0.0.1:9"], tmp_path)
    if sys.platform == "darwin":
        assert r.returncode == 1 and "no TLS" in r.stdout, r.stdout + r.stderr
        assert "reach" not in r.stdout                     # refused before touching the network
    else:
        assert r.returncode == 1 and "TLS connect possible: True" in r.stdout, r.stdout + r.stderr
        assert any(line.split()[:2] == ["FAIL", "reach"] for line in r.stdout.splitlines()), r.stdout
        assert not any(line.split()[1:2] == ["connect"] for line in r.stdout.splitlines()), r.stdout


def test_unreachable_host_fails_fast():
    with pytest.raises(G.GEConnectError, match="nothing is listening"):
        G.reachable("127.0.0.1:9", timeout_s=1.0)


class ChangingSource(FakeSource):
    """FakeSource whose field of view changes (same frame size) after the first geometry check."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def check_geometry(self):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("the scanner's field of view changed since connecting")


def test_take_refused_when_box_changes(tmp_path):
    with pytest.raises(RuntimeError, match="field of view changed"):
        G.record(ChangingSource(), 0.05)
    src = ChangingSource()
    answers = iter(["0", "", ""])
    done = G.capture_session(src, str(tmp_path), "still", ["c0"], 0.05, ask=lambda _p: next(answers), native=False)
    assert done == [] and os.listdir(tmp_path) == []


@pytest.mark.skipif(not HAVE_PIGMOTION, reason="pigMotion venv (cv2) missing")
def test_mp4_is_not_mirrored(tmp_path):
    clip = G.record(FakeSource(), 0.1)
    p = G.write_take(clip, str(tmp_path), 0, "lr", "clip")
    r = G.pigmotion_reopen(p["mp4"], p["npz"])
    assert r["mad_first"] < 3.0 and r["mad_first_mirrored"] > 20.0


def test_sidecar_records_arm_breathing(tmp_path):
    import h5py
    run = tmp_path / "armonly_000.h5"
    with h5py.File(run, "w") as fh:
        fh.create_group("phases/armonly").attrs["trajectory_meta"] = json.dumps(
            {"kind": "resp", "breath_variation": False, "move_s": 2.4, "period_s": 4.0, "dwell_s": 1.6, "cycles": 3})
    clip = G.record(FakeSource(), 0.05)
    side = G.read_sidecar(G.write_take(clip, str(tmp_path / "ge_s"), 0, "s", "clip", arm_run="armonly_000.h5")["mp4"])
    assert side["arm_breathing"]["breath_variation"] is False and side["arm_breathing"]["move_s"] == 2.4
    side = G.read_sidecar(G.write_take(clip, str(tmp_path / "ge_s"), 30, "s", "clip", arm_run="missing.h5")["mp4"])
    assert side["arm_breathing"] is None and side["arm_run"] == "missing.h5"


class BlankSource(FakeSource):
    """FakeSource whose frames are all one value (PyAppAPI FINDINGS 1), shaped like a GEStream."""

    connect_s = 0.0
    auth = False

    def poll(self):
        r = super().poll()
        return None if r is None else (np.ones_like(r[0]),) + r[1:]

    def describe(self):
        return {"source": "fake", "movie_kind_name": "cartesian 2D", "stream_size_as_requested": True,
                "probe": None, "view_settings_flip_lr_ud": [False, False]}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def test_pixel_stats_and_content_step():
    import hw_ge
    blank = np.ones((5, 20, 30), np.uint8)
    st = G.pixel_stats(blank)
    assert st["all_constant"] and st["constant_fraction"] == 1.0 and st["middle"] == {
        "index": 2, "min": 1, "max": 1, "mean": 1.0, "std": 0.0}
    status, detail = hw_ge.content(blank)
    assert status == "FAIL" and "FINDINGS 1" in detail and "--processing rendered" in detail
    status, detail = hw_ge.content(blank, "rendered")
    assert status == "FAIL" and "--processing rendered" not in detail and "blank as well" in detail
    clip = G.record(FakeSource(), 0.1)
    assert hw_ge.content(clip.frames)[0] == "PASS" and not G.pixel_stats(clip.frames)["all_constant"]
    mixed = np.concatenate([clip.frames, np.full((1,) + clip.frames.shape[1:], 7, np.uint8)])
    assert hw_ge.content(mixed)[0] == "WARN"


def test_content_fails_on_a_mostly_blank_clip():
    """Over BLANK_FAIL_FRAC constant frames FAILs even when some frames carry an image; a few WARN."""
    import hw_ge
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (10, 8, 8), dtype=np.uint8)                       # (n_frame, H, W)
    mostly = img.copy(); mostly[:9] = 1
    few = img.copy(); few[:2] = 1
    assert hw_ge.content(mostly)[0] == "FAIL" and "BLANK" in hw_ge.content(mostly)[1]
    assert hw_ge.content(few)[0] == "WARN"


def test_hw_ge_reports_blank_clip_as_blank(tmp_path, monkeypatch):
    import hw_ge
    monkeypatch.setattr(G, "secure_streaming_supported", lambda *a: False)
    monkeypatch.setattr(G, "GEStream", lambda *a, **k: BlankSource())
    ck = hw_ge.run("", True, False, str(tmp_path / "hw"), clip_s=0.2)
    rows = {step: (status, detail) for step, status, detail in ck.rows}
    assert ck.failed and rows["content"][0] == "FAIL" and "FINDINGS 1" in rows["content"][1]
    if HAVE_PIGMOTION:
        assert rows["reopen"][0] == "PASS" and "not judged: blank" in rows["reopen"][1]


@pytest.mark.skipif(not HAVE_SDK, reason="AppAPI SDK not extracted")
def test_hw_ge_synthetic_rendered(tmp_path):
    r = _run_hw(["--synthetic", "--seconds", "1", "--processing", "rendered"], tmp_path)
    if "no rendered 2D movie" in r.stdout or "no stream for the rendered" in r.stdout:
        pytest.skip("synthetic rendered stream unavailable on this host")
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(line.split()[:2] == ["PASS", "content"] for line in r.stdout.splitlines()), r.stdout
    side = G.read_sidecar(str(tmp_path / "hw" / "000_hwcheck.mp4"))
    assert side["scanner"]["processing"] == "rendered" and side["scanner"]["stream_size_as_requested"] is True
    assert side["scanner"]["movie_kind_name"] == "rendered"


# ---- after-transfer link -----------------------------------------------------------------------
def test_clock_offset_arithmetic_and_file(tmp_path):
    """A remote clock 64.38 s ahead with a 40 ms round trip read at its middle: the offset is
    recovered with its sign (remote minus local), and the file is new each time."""
    t = [1000.0]

    def tick(remote_ahead_s=0.0):                       # every clock read takes 20 ms
        t[0] += 0.02
        return t[0] + remote_ahead_s
    meas = G.measure_clock_offset(lambda: tick(64.38), n=5, local_now=tick)
    assert meas["offset_s"] == pytest.approx(64.38) and meas["round_trip_s"] == pytest.approx([0.04] * 5)
    behind = G.measure_clock_offset(lambda: tick(-3.0), n=3, local_now=tick)
    assert behind["offset_s"] == pytest.approx(-3.0)
    p = G.write_clock_offset(meas, "h", str(tmp_path))
    assert os.path.basename(p).startswith("clock_offset_") and G.read_clock_offset(p)["offset_s"] == pytest.approx(64.38)
    with pytest.raises(FileExistsError):
        G.write_clock_offset(meas, "h", str(tmp_path))


def clock_file(d, offset_s, local_time_s):
    return G.write_clock_offset({"offset_s": offset_s, "offsets_s": [offset_s], "round_trip_s": [0.01],
                                 "local_time_s": local_time_s}, "h", str(d))


def unlinked_clip(d, t0, angle=20.0, n=20, dt_s=0.02):
    """An unlinked take (sidecar arm_run None) whose host_time_s start at t0, on the capture machine's clock."""
    frames = np.tile(np.arange(16, dtype=np.uint8) * 8, (n, 16, 1))              # (n, 16, 16)
    ts = np.arange(n) * dt_s
    clip = G.Clip(frames=frames, host_time_s=t0 + ts, host_perf_s=ts, scanner_time_s=ts, scanner_index=np.arange(n),
                  geometry=G.geometry_from_box(*GEOM_BOX, 16, 16))
    return G.write_take(clip, str(d), angle, "s1", "clip", None, save_raw=False,
                        arm_link={"checked": False, "how": "operator typed none"})["mp4"]


def test_link_after_transfer(tmp_path):
    t = 1.7e9
    arm_file(tmp_path / "run.h5", 20.0, t, t + 30)
    mp4 = unlinked_clip(tmp_path / "ge_a", t + 10 + 64.0)                      # capture clock 64 s ahead
    zero, ahead = clock_file(tmp_path / "c0", 0.0, t), clock_file(tmp_path / "c1", 64.0, t)
    with pytest.raises(ValueError, match="not recorded during"):
        G.link_after_transfer(mp4, "run.h5", [zero])
    assert not os.path.exists(G.link_path(mp4))
    side_before = open(G.sidecar_path(mp4), "rb").read()
    out = G.link_after_transfer(mp4, "run.h5", [ahead])
    assert out == G.link_path(mp4) and open(G.sidecar_path(mp4), "rb").read() == side_before
    d = G.read_link(mp4)
    assert d["arm_run"] == "run.h5" and d["arm_breathing"]["angle_deg"] == 20.0 and d["arm_link"]["after_transfer"]
    assert d["clock"]["offset_s"] == 64.0 and d["clock"]["files"] == [os.path.basename(ahead)]
    assert G.arm_fields(mp4, G.read_sidecar(mp4)) == ("run.h5", d["arm_breathing"])
    with pytest.raises(FileExistsError):
        G.link_after_transfer(mp4, "run.h5", [ahead])
    assert G.main(["link", mp4, "run.h5", "--clock-offset", ahead]) == 1


def test_link_interpolates_two_offsets(tmp_path):
    """Offsets 60 s at t and 70 s at t + 100 s: a clip at t + 50 s (local) is corrected by ~65 s (its median frame)."""
    t = 1.7e9
    arm_file(tmp_path / "run.h5", 20.0, t + 49.5, t + 51.0)
    mp4 = unlinked_clip(tmp_path / "ge_a", t + 50 + 65.0)
    c = [clock_file(tmp_path / "c0", 60.0, t), clock_file(tmp_path / "c1", 70.0, t + 100)]
    assert G.offset_at(t + 50 + 65.0, [G.read_clock_offset(p) for p in c]) == pytest.approx(65.0)
    G.link_after_transfer(mp4, "run.h5", c)
    d = G.read_link(mp4)
    assert d["clock"]["offset_s"] == pytest.approx(65.0, abs=0.05) and d["clock"]["measured_offsets_s"] == [60.0, 70.0]


def test_linked_sidecar_and_link_file_is_ambiguous(tmp_path):
    t = 1.7e9
    arm_file(tmp_path / "run.h5", 20.0, t, t + 30)
    mp4 = unlinked_clip(tmp_path / "ge_a", t + 10)
    assert G.arm_fields(mp4, G.read_sidecar(mp4)) == (None, None)
    G.link_after_transfer(mp4, "run.h5", [clock_file(tmp_path / "c", 0.0, t)])
    side = {**G.read_sidecar(mp4), "arm_run": "other.h5"}                       # as if linked at capture too
    with pytest.raises(ValueError, match="which arm run"):
        G.arm_fields(mp4, side)


def test_appapi_dir_resolution(tmp_path):
    a, b = str(tmp_path / "research"), str(tmp_path / "pymodules")
    assert G.resolve_appapi_dir({"APPAPI_DIR": "/x"}, (a, b)) == "/x"            # the variable wins, even if missing
    assert G.resolve_appapi_dir({}, (a, b)) == a                                  # none exists: the first, for the message
    os.makedirs(b)
    assert G.resolve_appapi_dir({"APPAPI_DIR": ""}, (a, b)) == b                  # first existing
    os.makedirs(a)
    assert G.resolve_appapi_dir({}, (a, b)) == a


def test_prepare_environment(monkeypatch):
    globs = {G.X11_SOCKET: [G.X11_SOCKET],
             G.XWAYLAND_AUTH_GLOB.format(uid=os.getuid()): ["/run/user/1/.mutter-Xwaylandauth.B",
                                                             "/run/user/1/.mutter-Xwaylandauth.A"]}
    monkeypatch.setattr(G.glob, "glob", lambda pat: list(globs.get(pat, [])))
    monkeypatch.setattr(G.sys, "platform", "linux")
    env = {}
    G.prepare_environment(env)                                                    # ssh: borrow the desktop display
    assert env == {"DISPLAY": ":0", "XAUTHORITY": "/run/user/1/.mutter-Xwaylandauth.A", "QT_QPA_PLATFORM": "xcb"}
    env = {"DISPLAY": ":1", "QT_QPA_PLATFORM": "wayland"}
    G.prepare_environment(env)                                                    # an existing choice is kept
    assert env == {"DISPLAY": ":1", "QT_QPA_PLATFORM": "wayland"}
    env = {"XAUTHORITY": "/mine"}
    G.prepare_environment(env)
    assert env["DISPLAY"] == ":0" and env["XAUTHORITY"] == "/mine"
    globs.clear()
    env = {}
    G.prepare_environment(env)                                                    # no X server: platform only
    assert env == {"QT_QPA_PLATFORM": "xcb"}
    monkeypatch.setattr(G.sys, "platform", "darwin")
    env = {}
    G.prepare_environment(env)
    assert env == {}


def test_auth_resolution():
    assert G.resolve_auth(None, False, True) is True and G.resolve_auth(None, False, False) is False
    assert G.resolve_auth(False, False, True) is False and G.resolve_auth(True, False, False) is True
    assert G.resolve_auth(None, True, True) is False and G.resolve_auth(True, True, True) is False


class _Tty:
    def __init__(self, tty):
        self.tty = tty

    def isatty(self):
        return self.tty


def test_auth_prompts(monkeypatch, capsys):
    def no_prompt(*_a, **_k):
        raise AssertionError("prompted")
    monkeypatch.setattr("builtins.input", no_prompt)
    monkeypatch.setattr("getpass.getpass", no_prompt)
    pw, pn = G.auth_prompts("ADM", environ={"GE_PASSWORD": "envpw", "GE_PIN": "1234"}, stdin=_Tty(True))
    assert pw() == "envpw" and pn() == 1234
    pw, pn = G.auth_prompts("ADM", "argpw", 42, environ={"GE_PASSWORD": "envpw", "GE_PIN": "1"}, stdin=_Tty(True))
    assert pw() == "argpw" and pn() == 42                                         # explicit values win
    pw, pn = G.auth_prompts("ADM", environ={}, stdin=_Tty(False))
    assert pw() == ""                                                             # nobody typing: empty, no prompt
    with pytest.raises(RuntimeError):
        pn()
    out = capsys.readouterr().out
    assert "GE_PASSWORD" in out and "GE_PIN" in out
    monkeypatch.setattr("builtins.input", lambda _p: " 77 ")
    monkeypatch.setattr("getpass.getpass", lambda _p: "typed")
    pw, pn = G.auth_prompts("ADM", environ={}, stdin=_Tty(True))
    assert pw() == "typed" and pn() == 77
    assert "typed" not in capsys.readouterr().out                                 # never echoed


def test_auth_flags(monkeypatch):
    import hw_ge
    seen = []
    monkeypatch.setattr(hw_ge, "run", lambda host, synthetic, auth, *a: seen.append(auth) or hw_ge.Checks())
    for argv, want in (([], None), (["--auth"], True), (["--no-auth"], False)):
        hw_ge.main(["--synthetic", "--out-dir", "unused", *argv])
        assert seen[-1] is want
