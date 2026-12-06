"""lesion_scan.py: the scan path, its envelope refusal and --plan, a fake-arm scan whose sweep is at
constant speed, the ge_capture link rule for a scan run, the per-frame table of a synthetic clip, and
align on two synthetic stacks. Fake arm only; nothing physical."""

import csv
import json
import os

import h5py
import numpy as np
import pytest

import ge_capture as G
import lesion_scan as LS
import targets as TG
from common import runfile

BASE = ["scan", "--site", "s1", "--label", "pre", "--probe-angle", "0"]
SHORT = ["--half-range", "0.003", "--speed", "0.002", "--lead", "0.3", "--tail", "0.3", "--approach-speed", "0.005"]


@pytest.fixture
def short_settle(monkeypatch):
    monkeypatch.setattr(LS, "STILL_SETTLE_S", 0.2)


def test_scan_path_shape():
    """home -> -H, lead, sweep at constant speed, tail, home; meta sweep_s brackets the move -H -> +H."""
    ph, m = LS.build_scan_phase("-x", 0.004, 0.002, 1.0, 0.5, 0.005, 0.02)
    tr = ph.trajectory
    assert m["kind"] == "lesion_scan" and m["axis"] == "-x" and m["axis_unit"] == [-1.0, 0.0, 0.0]
    assert np.all(tr.p[0] == 0) and np.all(tr.p[-1] == 0) and ph.mode == "armonly"
    i0, i1 = (int(round(s * tr.rate_hz)) for s in m["sweep_s"])
    d = tr.p @ np.array(m["axis_unit"])                                         # (n,) m
    assert d[i0] == pytest.approx(-0.004) and d[i1] == pytest.approx(0.004)
    assert np.all(d[i0 - int(0.9 * tr.rate_hz):i0 + 1] == pytest.approx(-0.004))   # the lead hold
    c0, c1 = (int(round(s * tr.rate_hz)) for s in m["sweep_const_s"])
    v = np.diff(d[c0:c1]) * tr.rate_hz
    assert v == pytest.approx(0.002, rel=0.05)
    assert m["sweep_s"][1] - m["sweep_s"][0] == pytest.approx(0.008 / 0.002, abs=0.2)
    for bad in ("w", "xy", "+-y"):
        with pytest.raises(ValueError):
            LS.parse_axis(bad)
    with pytest.raises(ValueError):
        LS.build_scan_phase("y", 0.0)


def test_plan_and_envelope_refusal(cal_path, monkeypatch, capsys):
    """The default +/-30 mm in y exceeds the fake +/-25 mm envelope: --plan names the axis and the excess
    and exits 1; the run is refused before any device; a short scan plans within."""
    def no_devices(args):
        raise AssertionError("devices built for a path outside the envelope")
    monkeypatch.setattr(LS.session, "devices_from_args", no_devices)
    with pytest.raises(SystemExit) as exc:
        LS.main([*BASE, "--calibration", cal_path, "--plan"])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "scan envelope: REFUSED" in out
    assert "reaches 30.0 mm along y" in out and "+/-25.0 mm: 5.0 mm over" in out and "max_excursion_m[1]" in out
    cr = LS.clip_request(LS.build_scan_phase()[1])                              # default constants
    assert f"GE CLIP: ask the capture machine for {cr['clip_s']:.0f} s" in out
    assert cr["clip_s"] >= cr["tail_end_s"] + 2 * LS.CLIP_MARGIN_S and cr["start_window_s"][1] < cr["lead_start_s"]
    with pytest.raises(SystemExit):
        LS.main([*BASE, "--calibration", cal_path])
    assert "5.0 mm over" in capsys.readouterr().err
    assert LS.main([*BASE, "--calibration", cal_path, "--plan", *SHORT]) == []
    out = capsys.readouterr().out
    assert "scan envelope: within" in out and "sweep to +3.0 mm at 2.00 mm/s" in out
    for bad in (["--array"], ["--power-supply"], ["--channels", "8"], ["--site", "a_b"], ["--label", "pre post"]):
        with pytest.raises(SystemExit):
            LS.main([*BASE, "--calibration", cal_path, *SHORT, *bad])
    for drop in ("--probe-angle", "--label"):                                    # both required
        argv = [*BASE, "--calibration", cal_path, *SHORT]
        i = argv.index(drop)
        with pytest.raises(SystemExit):
            LS.main(argv[:i] + argv[i + 2:])


@pytest.fixture
def scan_run(tmp_path, cal_path, short_settle):
    """One short fake-arm scan (+/-3 mm in y at 2 mm/s)."""
    (path,) = LS.main([*BASE, "--calibration", cal_path, *SHORT, "--out-dir", str(tmp_path / "day")])
    return path


def anchor(path):
    with h5py.File(path, "r") as fh:
        return G._utc_s(str(fh.attrs["closed_utc"])) - float(fh["arm_log/host_t"][-1])


def scan_clip(d, path, t_arm0, t_arm1, dt_s=0.05, offset_s=0.0, angle=0.0):
    """An unlinked take whose frames are at arm-log times t_arm0 .. t_arm1, on a capture clock offset_s ahead."""
    ts = np.arange(t_arm0, t_arm1, dt_s)                                         # (n,) s, arm-log clock
    n = len(ts)
    frames = np.tile(np.arange(16, dtype=np.uint8) * 8, (n, 16, 1))              # (n, 16, 16)
    clip = G.Clip(frames=frames, host_time_s=ts + anchor(path) + offset_s, host_perf_s=ts - ts[0],
                  scanner_time_s=ts - ts[0], scanner_index=np.arange(n),
                  geometry=G.geometry_from_box((-0.02, 0.0, 0.0), (0.04, 0.0, 0.0), (0.0, 0.04, 0.0), 16, 16))
    return G.write_take(clip, str(d), angle, "scan", "clip", None, save_raw=False,
                        arm_link={"checked": False, "how": "operator typed none"})["mp4"]


def clock(d, offset_s, t):
    return G.write_clock_offset({"offset_s": offset_s, "offsets_s": [offset_s], "round_trip_s": [0.01],
                                 "local_time_s": t}, "h", str(d))


def test_fake_arm_scan_link_and_table(tmp_path, scan_run, capsys):
    """The run's arm log sweeps -3 -> +3 mm in y at 2 mm/s; ge_capture reads it as a lesion scan; a clip
    holding the whole sweep links (sweep_in_clip), one holding half of it is refused, and the table's
    positions follow the commanded sweep with the sign convention."""
    path = scan_run
    assert os.path.basename(path).startswith("scan_s1_pre_a000_scan-")
    arm = G.arm_run_breathing(path)
    assert arm["kind"] == "lesion_scan" and arm["angle_deg"] == 0.0 and arm["aborted"] is False
    assert arm["sweep"]["axis"] == "+y" and arm["sweep"]["half_range_m"] == 0.003
    with runfile.RunFile(path) as rf:
        pr = rf.params["lesion_scan"]
        assert pr["site"] == "s1" and pr["label"] == "pre" and pr["kind"] == "lesion_scan"
        assert rf.devices["power_supply"] is False
    ph, _ = LS.build_scan_phase(pr["scan_axis"], pr["scan_half_range_m"], pr["scan_speed_m_s"], pr["scan_lead_s"],
                                pr["scan_tail_s"], pr["scan_approach_m_s"], pr["scan_accel_m_s2"])
    assert runfile.motion_id("scan", [ph.trajectory]) == pr["motion_id"]             # params rebuild the path
    lg = TG.read_arm_log(path)
    w0, w1 = G.scan_sweep_window(lg["host_t_s"], lg["p_m"], arm["sweep"])
    assert w1 - w0 == pytest.approx(0.006 / 0.002, abs=0.25)                     # sweep 3 s at 2 mm/s
    d = lg["p_m"][:, 1]
    mid = (lg["host_t_s"] > w0 + 0.5) & (lg["host_t_s"] < w1 - 0.5)
    slope = np.polyfit(lg["host_t_s"][mid], d[mid], 1)[0]
    assert slope == pytest.approx(0.002, rel=0.03)                               # constant speed

    t_off = 30.0                                                                 # capture clock 30 s ahead
    m = 1.5                                                                      # s, clip before the lead / after the tail
    mp4 = scan_clip(tmp_path / "ge_scan", path, w0 - 0.3 - m, w1 + 0.3 + m, offset_s=t_off)
    ck = clock(tmp_path / "c", t_off, anchor(path) + w0)
    G.link_after_transfer(mp4, path, [ck])
    pl = G.read_link(mp4)["arm_link"]["placement"]
    assert pl["case"] in ("sweep_in_clip", "clip_in_run") and "sweep_s_from_clip_start" in pl
    assert pl["sweep_s_from_clip_start"][0] == pytest.approx(0.3 + m, abs=0.05)
    part = scan_clip(tmp_path / "ge_part", path, w0 + 0.5, w1 + 0.3 + m, offset_s=t_off)   # misses the sweep start
    with pytest.raises(ValueError, match="neither lies inside the run nor holds all of its motion"):
        G.link_after_transfer(part, path, [ck])
    with pytest.raises(ValueError, match="run angle"):
        G.check_arm_times(path, np.asarray(G.read_sidecar(mp4)["timestamps"]["host_time_s"]) - t_off, 20.0)

    out_csv, out_json = LS.main(["table", mp4])
    with open(out_csv) as fh:
        rows = list(csv.DictReader(fh))
    s = json.load(open(out_json))
    t = np.array([float(r["arm_time_s"]) for r in rows])
    disp = np.array([float(r["disp_mm"]) for r in rows])
    ins = np.array([r["in_sweep"] == "True" for r in rows])
    assert t == pytest.approx(np.arange(w0 - 0.3 - m, w1 + 0.3 + m, 0.05)[:len(t)], abs=1e-6)   # clock offset undone
    assert ins.sum() == pytest.approx((w1 - w0) / 0.05, abs=2) and not ins[0] and not ins[-1]
    assert disp[ins].min() > -3.1 and disp[ins].max() < 3.1
    assert disp[ins].min() < -2.85 and disp[ins].max() > 2.85                       # the commanded -H .. +H
    lead = (t > w0 - 0.25) & (t < w0 - 0.1)
    tail = (t > w1 + 0.1) & (t < w1 + 0.25)
    assert lead.any() and disp[lead] == pytest.approx(-3.0, abs=0.05)               # the lead still
    assert tail.any() and disp[tail] == pytest.approx(3.0, abs=0.05)                # the tail still
    fin = np.isfinite(disp)
    assert np.array_equal(fin, (t >= lg["host_t_s"][0]) & (t <= lg["host_t_s"][-1]))  # NaN outside the arm log
    assert disp[fin] == pytest.approx(np.interp(t[fin], lg["host_t_s"], d) * 1e3, abs=1e-6)   # the arm log at each frame
    mid_f = ins & (t > w0 + 0.5) & (t < w1 - 0.5)                                 # fake-arm jitter: fit the middle
    assert np.polyfit(t[mid_f], disp[mid_f], 1)[0] == pytest.approx(2.0, rel=0.05)   # mm/s along +y
    assert np.array([float(r["slice_in_phantom_mm"]) for r in rows]) == pytest.approx(-disp, nan_ok=True)
    assert set(rows[0]) >= {"frame", "clip_time_s", "x_mm", "z_mm", "speed_mm_s"}
    sp = np.array([float(r["speed_mm_s"]) for r in rows])[ins]
    assert np.median(sp) == pytest.approx(2.0, rel=0.1)
    assert s["mean_slice_spacing_mm"] == pytest.approx(0.1, rel=0.1) and s["axis"] == "+y"
    assert s["clock"]["capture_minus_mac_s"] == t_off and s["mm_per_px"] == pytest.approx([2.5, 2.5])
    assert s["timing"]["position_uncertainty_mm"] == pytest.approx(s["timing"]["anchor_slack_s"] * 2.0)
    assert "-disp_mm" in s["sign"] and s["image_size_px"] == [16, 16]
    assert "POSITION UNCERTAINTY" in capsys.readouterr().out
    with pytest.raises(SystemExit):                                              # never replaced
        LS.main(["table", mp4])


def scan_file(path, t0, t1, sweep_at_s, H=0.003, v=0.002, log_s=None):
    """A minimal lesion-scan run file: created t0, closed t1, an arm log on a perf_counter-like clock
    ending at close (125 Hz, log_s long), at -H from the start, sweeping to +H at v from sweep_at_s."""
    import datetime
    iso = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()
    log_s = (t1 - t0) - 0.5 if log_s is None else log_s
    t = np.arange(0.0, log_s, 0.008)                                             # (n,) s
    p = np.zeros((len(t), 3))                                                    # (n, 3) m
    p[:, 1] = np.clip(-H + v * (t - sweep_at_s), -H, H)
    with h5py.File(path, "w") as fh:
        fh.attrs["created_utc"], fh.attrs["closed_utc"], fh.attrs["aborted"] = iso(t0), iso(t1), False
        fh.attrs["params"] = json.dumps({"lesion_scan": {"site": "s1", "angle_deg": 0.0}})
        fh.create_group("phases/test").attrs["trajectory_meta"] = json.dumps(
            {"kind": "lesion_scan", "axis": "+y", "axis_unit": [0, 1, 0], "half_range_m": H, "speed_m_s": v,
             "sweep_s": [0.0, 2 * H / v], "lead_s": 2.0, "tail_s": 2.0})
        fh["arm_log/host_t"], fh["arm_log/p_m"] = 7000.0 + t, p
    return str(path)


def test_scan_link_rule(tmp_path):
    """Run t .. t + 40 s, arm log the last 39.5 s, sweep 20 .. 23 s into the log = t + 20.5 .. t + 23.5:
    a clip inside the run links (clip_in_run, with the sweep's place in the clip); a clip longer than the
    run that holds the whole sweep and its 2 s lead and tail stills links (sweep_in_clip); one holding
    part of the sweep, or the sweep without its lead or tail still, is refused."""
    t = 1.7e9
    run = scan_file(tmp_path / "scan.h5", t, t + 40, 20.0)
    pl = G.check_arm_times(run, t + np.arange(1.0, 39.0, 0.1), 0.0)["placement"]
    assert pl["case"] == "clip_in_run" and pl["sweep_s_from_clip_start"] == pytest.approx([19.5, 22.5], abs=0.05)
    pl = G.check_arm_times(run, t + np.arange(10.0, 60.0, 0.1), 0.0)["placement"]
    assert pl["case"] == "sweep_in_clip" and pl["sweep_s_from_clip_start"] == pytest.approx([10.5, 13.5], abs=0.05)
    assert "sweep at 10.5 .. 13.5 s" in G.describe_placement(pl)
    for c0, c1 in ((22.0, 60.0), (-10.0, 22.0), (19.0, 60.0), (-10.0, 24.5)):    # half the sweep; no lead; no tail
        with pytest.raises(ValueError, match="its sweep .* neither lies inside the run nor holds all of its motion"):
            G.check_arm_times(run, t + np.arange(c0, c1, 0.1), 0.0)
    with pytest.raises(ValueError, match="run angle"):
        G.check_arm_times(run, t + np.arange(1.0, 39.0, 0.1), 20.0)
    mp4 = scan_clip_at(tmp_path / "ge_a", t + 10.0 + 64.0, 50.0)                 # capture clock 64 s ahead
    G.link_after_transfer(mp4, "scan.h5", [clock(tmp_path / "c", 64.0, t)])
    assert G.read_link(mp4)["arm_link"]["placement"]["case"] == "sweep_in_clip"
    assert G.read_link(mp4)["arm_breathing"]["kind"] == "lesion_scan"


def scan_clip_at(d, t0, length_s, dt_s=0.1):
    n = int(length_s / dt_s)
    ts = np.arange(n) * dt_s
    clip = G.Clip(frames=np.zeros((n, 16, 16), np.uint8) + 8, host_time_s=t0 + ts, host_perf_s=ts, scanner_time_s=ts,
                  scanner_index=np.arange(n),
                  geometry=G.geometry_from_box((-0.02, 0.0, 0.0), (0.04, 0.0, 0.0), (0.0, 0.04, 0.0), 16, 16))
    return G.write_take(clip, str(d), 0.0, "scan", "clip", None, save_raw=False,
                        arm_link={"checked": False, "how": "operator typed none"})["mp4"]


def test_scan_run_is_not_an_s2_run(tmp_path, scan_run):
    """targets refuses a clip linked to a lesion-scan run as an S2 motion clip."""
    lg = TG.read_arm_log(scan_run)
    arm = G.arm_run_breathing(scan_run)
    w0, w1 = G.scan_sweep_window(lg["host_t_s"], lg["p_m"], arm["sweep"])
    mp4 = scan_clip(tmp_path / "ge_x", scan_run, w0 - 2.0, w1 + 2.0)
    G.link_after_transfer(mp4, scan_run, [clock(tmp_path / "c", 0.0, anchor(scan_run) + w0)])
    with pytest.raises(ValueError, match="lesion_scan run, not an S2"):
        TG.check_clips({"videos": [{"path": mp4, "start": 0, "end": 10, "angle_deg": 0.0}]})


def synth_scan(d, stem, field, pos_true_mm, table_mm, lesion=None, n_still=5):
    """Files align reads for one clip: ``<stem>.npz`` frames sampled from ``field`` at the true slice
    positions (plus ``lesion`` (rows, cols, half length mm, add) inside |y| < half length), and a scan
    table giving ``table_mm`` as slice_in_phantom_mm, with n_still lead and tail frames out of the sweep."""
    ys, vol = field                                                              # (k,) mm, (k, H, W)
    k = np.interp(pos_true_mm, ys, np.arange(len(ys), dtype=float))              # (n,) fractional knot index
    i0 = np.clip(np.floor(k).astype(int), 0, len(ys) - 2)
    w = (k - i0)[:, None, None]
    f = (1 - w) * vol[i0] + w * vol[i0 + 1]                                      # (n, H, W), linear in y
    if lesion is not None:
        rows, cols, half, add = lesion
        f[np.abs(pos_true_mm) < half, rows, cols] += add
    f = np.concatenate([np.repeat(f[:1], n_still, 0), f, np.repeat(f[-1:], n_still, 0)])
    tab = np.concatenate([np.full(n_still, table_mm[0]), table_mm, np.full(n_still, table_mm[-1])])
    ins = np.r_[np.zeros(n_still, bool), np.ones(len(table_mm), bool), np.zeros(n_still, bool)]
    stem = os.path.join(str(d), stem)
    np.savez_compressed(stem + ".npz", frames=np.clip(np.rint(f), 0, 255).astype(np.uint8))
    with open(stem + LS.TABLE_SUFFIX, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "disp_mm", "slice_in_phantom_mm", "in_sweep"])
        wr.writerows([i, -y, y, bool(b)] for i, (y, b) in enumerate(zip(tab, ins)))
    with open(stem + LS.TABLE_JSON_SUFFIX, "w") as fh:
        json.dump({"axis": "+y", "mm_per_px": [0.2, 0.2], "timing": {"position_uncertainty_mm": 1.0}}, fh)
    return stem + ".mp4"


def test_align_recovers_shift_and_lesion(tmp_path, capsys):
    """Post's table is 0.7 mm behind its true slice positions; post carries a +80 block at |y| < 1 mm in
    rows 4..10, columns 4..12. Correlating over columns 16..32 recovers the shift; the difference stack is
    ~80 in the block inside the lesion and ~0 everywhere else."""
    rng = np.random.default_rng(5)
    ys = np.arange(-8.0, 8.01, 0.5)                                              # (k,) mm, field knots
    field = (ys, rng.uniform(60, 180, (len(ys), 24, 32)))                         # speckle-like, smooth over 0.5 mm
    s_true = 0.7                                                                 # mm, post true = table + s_true
    p_pre = np.linspace(-5, 5, 151) + rng.normal(0, 0.005, 151)                   # (n,) mm, ~0.067 mm spacing
    q = np.linspace(-4.6, 5.4, 151)                                              # (n,) mm, post true positions
    lesion = (slice(4, 10), slice(4, 12), 1.0, 80.0)
    pre = synth_scan(tmp_path, "000_pre", field, p_pre, np.sort(p_pre))
    post = synth_scan(tmp_path, "000_post", field, q, q - s_true, lesion)
    npz, png = LS.main(["align", pre, post, "--roi", "16", "0", "32", "24"])
    out = capsys.readouterr().out
    assert "post shifted +0.7" in out and os.path.exists(png)
    z = np.load(npz)
    assert float(z["shift_mm"]) == pytest.approx(s_true, abs=0.06)
    assert float(z["ncc_opt"]) > float(z["ncc_zero"]) + 0.1
    g, diff = z["grid_mm"], z["diff"].astype(float)                              # (m,), (m, H, W)
    assert np.allclose(np.diff(g), 0.1) and g[0] >= -4.6 and g[-1] <= 5.0                      # pre and shifted post overlap
    assert z["pre"].dtype == np.uint8 and diff.shape == z["pre"].shape and z["diff"].dtype == np.int16
    inside = np.abs(g) < 0.8
    block = np.zeros(diff.shape[1:], bool)
    block[4:10, 4:12] = True
    assert diff[inside][:, block].mean() == pytest.approx(80.0, abs=5.0)
    assert np.abs(diff[:, ~block]).mean() < 3.0                                   # no lesion outside the block
    assert np.abs(diff[np.abs(g) > 1.3][:, block]).mean() < 3.0                    # nor outside |y| < 1 mm
    with pytest.raises(SystemExit):                                              # never replaced
        LS.main(["align", pre, post])
    with pytest.raises(FileNotFoundError, match="lesion_scan.py table"):
        os.remove(str(tmp_path / "000_post.scan.csv"))
        LS.load_stack(post)
