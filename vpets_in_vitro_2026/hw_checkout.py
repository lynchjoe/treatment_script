"""Graduated hardware checkout, one subsystem at a time, before anything runs together.

Every step is separately invocable (``--steps name[,name]``), prints what it will do, what to
watch for and what number it reports, waits for a typed answer (``go`` runs, ``s`` skips,
anything else stops), and writes ``checkout/<ddMonyy>/<step>_<HHMMSS>.json``. ``--list`` prints the
table. Groups (on hardware, run one group per invocation; a dry run may mix them):

  ARM ONLY   (``--robot-host H --hardware --calibration F``; no array code connects):
    arm_packets   5 s idle: RTDE packet loss, host receipt jitter
    arm_axes      guided 3 mm moves along +A z / +A x: operator confirms directions
    arm_rotation  0.5 / 1 / 2 deg pivots about the phantom point: tracking lag, TCP swing
    arm_speed     10 mm excursions at 5..25 mm/s: tracking lag and error
    arm_long      30 s elliptical loop (> 15 s stream): packet loss, settle
  ARRAY ONLY (``--array``; no robot; supply only with ``--power-supply --ps-voltage V --ps-current A``):
    array_cold    cold loop: board period, cross-board spread, ADC noise RMS
    trigger       TTL per interrogation pulse at 10 Hz for 10 s: scope it
    transfer      raw after_loop of the full raw event list: transfer time, MB/s
    live_check    live reference + live pulses returning norms AND waveforms: board vs host norms
    array_hv      (supply) interrogation echo: focal-echo RMS over noise
    reverb        (supply) long receive after a rim-cluster transmit: quiet time
  COMBINED   (arm + array; run each ALONE, it opens its own session):
    latency       short known motion recorded raw: executeCommand -> first fire latency from the data
    pivot_offset  1 deg pivots with a full-aperture focused acquisition: focal-region motion (offset check)

Dry run (fake arm, synthetic array): ``--dry-run --yes`` (scripted "go").
"""

import argparse
import datetime
import json
import os
import sys
import time
from typing import Callable

import numpy as np

from common import arm_io, calibration, checks, config as C
from common.geometry import (EnvelopeError, FenceViolation, Trajectory, hold, move_linear, rotate,
                             tilted_ellipse, validate_trajectory)

ROT_STEPS_DEG     = (0.5, 1.0, 2.0)                       # deg, rotation amplitudes, in this order
ROT_AXES          = {"x": (1, 0, 0), "y": (0, 1, 0), "z (acoustic)": (0, 0, 1)}
ROT_SPEED_DEG_S   = 1.0                                   # deg/s
ROT_ACCEL_DEG_S2  = 5.0                                   # deg/s^2
SPEED_STEPS_MM_S  = (5.0, 10.0, 15.0, 20.0, 25.0)         # mm/s, excursion speeds, in this order
SPEED_DIST_MM     = 10.0                                  # mm along the acoustic axis
SPEED_ACCEL       = 0.1                                   # m/s^2
LONG_S            = 30.0                                  # s, > 15 s
LONG_SCALE        = 0.5                                   # of the default ellipse amplitudes
IDLE_S            = 5.0                                   # s of idle packet logging
HOLD_CHECK_S      = 1.0                                   # s holds inside each step
ARRAY_ITERS       = 50                                    # iterations of array_cold / array_hv
ARRAY_PRF_HZ      = 10.0                                  # Hz
TRIGGER_S         = 10.0                                  # s of TTL pulses
TRANSFER_PRF_HZ   = C.RAW_FAST_HZ                         # Hz
TRANSFER_S        = 20.0                                  # s of raw acquisition
REVERB_CLUSTER    = 1                                     # rim cluster index (array_io.rim_cluster_elements)
REVERB_CT_S       = 0.4e-6                                # s
REVERB_RX_S       = 2.0e-3                                # s, receive from the fire
REVERB_PULSES     = 5
REVERB_BIN_S      = 10e-6                                 # s, RMS bins
REVERB_FACTOR     = 2.0                                   # "quiet" = RMS below this x the noise floor
LIVE_CHECK_REF    = 30                                    # reference pulses of the live check
LIVE_CHECK_N      = 20                                    # live pulses with waveforms
LIVE_CHECK_PRF_HZ = 10.0                                  # Hz
LATENCY_DIST_M    = 0.004                                 # m, excursion along A z
LATENCY_SPEED     = 0.01                                  # m/s
LATENCY_PRF_HZ    = 50.0                                  # Hz
LATENCY_REPEATS   = 3                                     # excursions (each gives two onsets)
LATENCY_MIN_RATIO = 3.0                                   # score p95/p5 below this = noise: no latency reported
LATENCY_MIN_CORR  = 0.5                                   # peak correlation below this: no latency reported
PIVOT_DEG         = 1.0                                   # deg, pivot_offset amplitude
PIVOT_CT_S        = 0.12e-6                               # s, full-aperture charge time (liver minimum)
PIVOT_PRF_HZ      = 25.0                                  # Hz
CHECKOUT_DIR      = os.path.join(C.EXP_DIR, "checkout")

ARM_STEPS      = ("arm_packets", "arm_axes", "arm_rotation", "arm_speed", "arm_long")
ARRAY_STEPS    = ("array_cold", "trigger", "transfer", "live_check", "array_hv", "reverb")
HV_STEPS       = ("array_hv", "reverb")
COMBINED_STEPS = ("latency", "pivot_offset")
STEPS = ARM_STEPS + ARRAY_STEPS + COMBINED_STEPS
SETS = {  # what each step's number is for
    "arm_packets": "nothing (logger sanity)", "arm_axes": "calibration axes (re-teach on mismatch)",
    "arm_rotation": "config.TRACKING_LAG_S", "arm_speed": "envelope max_tracking_error_m / max_speed_m_s",
    "arm_long": "nothing (long-stream sanity)", "array_cold": "nothing (board/stamp sanity)",
    "trigger": "nothing (TTL wiring)", "transfer": "config.BULK_RATE_BYTES_S", "live_check": "RXRegIdx slot mapping",
    "array_hv": "interrogation ct / gain (config.INTERROG_CT_S, INTERROG_GAIN_DB)",
    "reverb": "speckle_events.DELTA_EV_S", "latency": "config.START_LATENCY_S",
    "pivot_offset": "calibration tcp_to_phantom_point (re-measure if flagged)"}


class StepAborted(RuntimeError):
    """The operator stopped the checkout."""


def ask_step(ask: Callable[[str], str], text: str) -> str:
    """Describe a step and require 'go' (run) or 's' (skip); anything else stops the checkout.

    :returns: "go" or "skip"
    :rtype: str
    """
    try:
        ans = ask(f"\n{text}\n  Type '{C.GO_WORD}' to run, 's' to skip, anything else stops: ").strip()
    except EOFError:
        ans = ""
    if ans == C.GO_WORD:
        return "go"
    if ans == "s":
        return "skip"
    raise StepAborted(f"stopped at: {text.splitlines()[0]}")


def _json_default(o: object) -> object:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def write_result(out_dir: str, step: str, result: dict, devices: dict, aborted: bool = False) -> str:
    """One JSON per step run: <out_dir>/<day>/<step>_<HHMMSS>.json.

    :returns: path
    :rtype: str
    """
    d = os.path.join(out_dir, datetime.datetime.now().strftime("%d%b%y"))
    os.makedirs(d, exist_ok=True)
    stem = os.path.join(d, f"{step}_{datetime.datetime.now().strftime('%H%M%S')}")
    path, k = stem + ".json", 1
    while os.path.exists(path):
        path, k = f"{stem}_{k}.json", k + 1
    with open(path, "w") as f:
        json.dump({"step": step, "time": datetime.datetime.now().isoformat(), "devices": devices,
                   "aborted": aborted, "sets": SETS.get(step, ""), "result": result}, f, indent=2, default=_json_default)
    print(f"  -> {path}")
    return path


def _guard_step(args, step: str, devices: dict, fn) -> None:
    """Run a step; record aborted=True on ANY failure (fence, Ctrl-C, stop) and re-raise."""
    try:
        res = fn()
    except BaseException as exc:
        write_result(args.out_dir, step, {"error": f"{type(exc).__name__}: {exc}"}, devices, aborted=True)
        raise
    if res is not None:
        write_result(args.out_dir, step, res, devices)


# ---- arm only ---------------------------------------------------------------------------------
def stream(tr: Trajectory, ctx: dict) -> dict:
    """Validate, stream on a worker, return result + tracking report over this stream's packets."""
    cur = np.asarray(ctx["plog"].latest()[3:9], float)
    validate_trajectory(tr, ctx["frames"], ctx["env"], ctx["limits"], current_tcp=cur)
    n0 = ctx["plog"].n_rows()
    w = arm_io.ArmWorker(tcp_poses=ctx["frames"].tcp_from_array(tr.p, tr.R), arm=ctx["arm"], fence=ctx["fence"],
                         plog=ctx["plog"], setpoints=ctx["setpoints"], limits=ctx["limits"]).start()
    try:
        while w.alive():
            time.sleep(0.05)
    except KeyboardInterrupt:
        w.stop_event.set()
        w.thread.join(3.0)
        raise
    res = w.join(1.0)
    log = ctx["plog"].log()
    sub = arm_io.PoseLog(*(getattr(log, k)[n0:] for k in ("host_t", "ctrl_t", "seq", "actual", "commanded", "qd")))
    rep = {"stream": res.__dict__, **arm_io.tracking_report(sub, ctx["frames"])}
    print(f"  sent {res.n_sent}/{res.n_total}, settled {res.settled}, lag {rep.get('best_lag_s', np.nan) * 1e3:.0f} ms, "
          f"max err {rep.get('max_err_zero_lag_m', np.nan) * 1e3:.2f} mm, "
          f"max rot {np.rad2deg(rep.get('max_rot_rad', np.nan)):.3f} deg")
    return rep


def run_arm_steps(args, steps: list, cal: dict, ask, devices: dict) -> None:
    """Every requested arm step on one arm connection; nothing of the array is imported or touched."""
    from common import session
    from common.geometry import RuntimeFence
    frames, env = calibration.frames(cal), calibration.envelope(cal)
    limits = arm_io.default_limits()
    with arm_io.open_arm(args.robot_host) as arm:
        print("preflight:", arm_io.preflight(arm))
        sp = arm_io.SetpointBox()
        plog = arm_io.PoseLogger(arm, sp).start()
        ctx = dict(arm=arm, plog=plog, setpoints=sp, frames=frames, env=env, limits=limits,
                   fence=RuntimeFence(frames, env))
        try:
            if "arm_packets" in steps:
                _guard_step(args, "arm_packets", devices, lambda: step_arm_packets(ctx, ask))
            moving = [s for s in steps if s != "arm_packets"]
            if moving:
                session._go_home({k: ctx[k] for k in ("arm", "fence", "plog", "setpoints", "limits")}, frames, env,
                                 limits, True, ask)
            for step in moving:
                _guard_step(args, step, devices, lambda s=step: ARM_FUNCS[s](ctx, ask))
        finally:
            plog.stop()


def step_arm_packets(ctx: dict, ask) -> dict | None:
    if ask_step(ask, f"ARM_PACKETS: log RTDE packets for {IDLE_S:.0f} s, no motion.\n"
                     "  Reports: dropped packets, host receipt jitter (ms).") != "go":
        return None
    plog = ctx["plog"]
    n0 = plog.n_rows()
    time.sleep(IDLE_S)
    log = plog.log()
    rep = arm_io.packet_report(arm_io.PoseLog(*(getattr(log, k)[n0:] for k in
                                                ("host_t", "ctrl_t", "seq", "actual", "commanded", "qd"))))
    print("  packets:", rep)
    return rep


def step_arm_axes(ctx: dict, ask) -> dict | None:
    from common import session
    if ask_step(ask, "ARM_AXES: 3 mm guided moves along +A z then +A x; you type which way the phantom moved.\n"
                     "  Watch: z must move AWAY from the array face; x the same way as your lateral teaching jog.") != "go":
        return None
    return checks.guided_axis_check(ctx["arm"], ctx["frames"], ctx["env"], ctx["plog"], ctx["setpoints"], ask,
                                    session.require_word)


def step_arm_rotation(ctx: dict, ask) -> dict | None:
    out = {}
    L = float(np.linalg.norm(ctx["frames"].T_TP[:3, 3]))
    for deg in ROT_STEPS_DEG:
        for ax_name, ax in ROT_AXES.items():
            a = np.deg2rad(deg)
            if ask_step(ask, f"ARM_ROTATION {deg} deg about A {ax_name} through the phantom point and back at "
                             f"{ROT_SPEED_DEG_S} deg/s.\n  Watch: the phantom point must stay put; the TCP swings up to "
                             f"{L * a * 1e3:.1f} mm. Reports: tracking lag (ms).") != "go":
                continue
            z = np.zeros(3)
            w, al = np.deg2rad(ROT_SPEED_DEG_S), np.deg2rad(ROT_ACCEL_DEG_S2)
            r1 = rotate(z, np.eye(3), ax, a, z, w, al)
            tr = hold(z, np.eye(3), HOLD_CHECK_S).then(r1).then(hold(*r1.end(), HOLD_CHECK_S))
            r2 = rotate(*r1.end(), ax, -a, z, w, al)
            r2.R[-1] = np.eye(3)
            tr = tr.then(r2).then(hold(z, np.eye(3), HOLD_CHECK_S))
            out[f"{deg}deg_{ax_name.split()[0]}"] = stream(tr, ctx)
    return out


def step_arm_speed(ctx: dict, ask) -> dict | None:
    out = {}
    for v in SPEED_STEPS_MM_S:
        if ask_step(ask, f"ARM_SPEED {v} mm/s: {SPEED_DIST_MM} mm along +A z (away from the array) and back.\n"
                         "  Reports: tracking lag (ms) and max tracking error (mm).") != "go":
            continue
        z, I = np.zeros(3), np.eye(3)
        d = np.array([0, 0, SPEED_DIST_MM * 1e-3])
        tr = hold(z, I, HOLD_CHECK_S).then(move_linear(z, I, d, v * 1e-3, SPEED_ACCEL))
        tr = tr.then(hold(d, I, HOLD_CHECK_S)).then(move_linear(d, I, z, v * 1e-3, SPEED_ACCEL)).then(hold(z, I, HOLD_CHECK_S))
        out[f"{v:g}mm_s"] = stream(tr, ctx)
    return out


def step_arm_long(ctx: dict, ask) -> dict | None:
    if ask_step(ask, f"ARM_LONG: {LONG_S:.0f} s elliptical loop at {LONG_SCALE:g}x the default amplitudes.\n"
                     "  Reports: packet loss over a > 15 s stream, settle.") != "go":
        return None
    n = int(np.ceil(LONG_S / C.ELLIPSE_PERIOD_S))
    tr = tilted_ellipse((0, 0, 1), (1, 0, 0), C.ELLIPSE_A_M * LONG_SCALE, C.ELLIPSE_B_M * LONG_SCALE, n_cycles=n)
    n0 = ctx["plog"].n_rows()
    rep = stream(tr, ctx)
    log = ctx["plog"].log()
    rep["packets"] = arm_io.packet_report(arm_io.PoseLog(*(getattr(log, k)[n0:] for k in
                                                           ("host_t", "ctrl_t", "seq", "actual", "commanded", "qd"))))
    return rep


ARM_FUNCS = {"arm_axes": step_arm_axes, "arm_rotation": step_arm_rotation, "arm_speed": step_arm_speed,
             "arm_long": step_arm_long}


# ---- array only -------------------------------------------------------------------------------
def run_array_steps(args, steps: list, cal: dict | None, ask, devices: dict) -> None:
    """Every requested array step on ONE array session (one Transducer per process); no robot."""
    from common import array_io, session
    array_io.allow_high_ct(args.allow_high_ct)
    channels = array_io.load_channel_map(max_channels=16 if args.dry_run else None, tx_dead=calibration.tx_dead(cal))
    if args.array:
        session.claim_real_device_run("hw_checkout array steps")
        os.environ.setdefault("HISTO_SKIP_DONE_DIALOG", "1")
        src = array_io.TransducerSource(channels, use_power_supply=args.power_supply,
                                        ps_voltage=args.ps_voltage, ps_current=args.ps_current)
    else:
        src = array_io.SyntheticSource(channels, realtime=False)
    hv_ok = {"confirmed": False}

    def hv(fn):
        """Run fn with the HV output on (typed ENABLE once per invocation), off right after."""
        if not args.power_supply:
            return fn()
        if not hv_ok["confirmed"]:
            session.require_word(ask, f"HV output ON at {args.ps_voltage} V / {args.ps_current} A during the "
                                      "acquisitions of this invocation.", C.ENABLE_WORD)
            hv_ok["confirmed"] = True
        src.hv_on()
        try:
            return fn()
        finally:
            src.hv_off()

    try:
        print("  connect:", src.connect())
        supply = "supply ON during acquisition" if args.power_supply else "cold, supply never contacted"
        for step in steps:
            _guard_step(args, step, devices, lambda s=step: ARRAY_FUNCS[s](src, channels, ask, hv, supply))
    finally:
        src.hv_off()
        src.close()


def _loop(src, name: str, events, prf: float, n: int, hv, kind: str = "raw"):
    src.prepare(name, events, prf, n, kind=kind)
    return hv(lambda: src.run_segment(name, lambda: None))


def step_array_cold(src, channels, ask, hv, supply) -> dict | None:
    from common import array_io, sync
    if ask_step(ask, f"ARRAY_COLD ({supply}): {ARRAY_ITERS} interrogation pulses at {ARRAY_PRF_HZ:g} Hz.\n"
                     "  Reports: board period (ms), cross-board stamp spread (ms), record RMS (counts).") != "go":
        return None
    ev = array_io.interrogation_event(trigger=False)
    seg = _loop(src, "cold_loop", [ev], ARRAY_PRF_HZ, ARRAY_ITERS, hv)
    bc = sync.fit_board_clocks(seg.board_t, channels.board)
    per = np.diff(bc["ref_t"])
    rep = {"pulses": seg.n_pulses, "period_ms_p50": float(np.median(per) * 1e3), "commanded_ms": 1e3 / ARRAY_PRF_HZ,
           "spread_ms_max": float(bc["spread_s"].max() * 1e3),
           "execute_ms": (seg.host_t_after - seg.host_t_before) * 1e3, "done_s": seg.host_t_done - seg.host_t_after,
           "rms_counts": float(np.sqrt(np.mean(seg.wfs[ev.name].astype(np.float64) ** 2))), "complete": seg.complete}
    print("  ", rep)
    return rep


def step_trigger(src, channels, ask, hv, supply) -> dict | None:
    from common import array_io
    n = int(TRIGGER_S * ARRAY_PRF_HZ)
    if ask_step(ask, f"TRIGGER ({supply}): {n} interrogation pulses at {ARRAY_PRF_HZ:g} Hz, TTL on trig {C.TRIG_NUM} "
                     f"{C.TRIG_AT_S * 1e6:g} us after each fire, {C.TRIG_DURATION_S * 1e6:g} us high.\n"
                     "  Watch the scope: one edge per pulse, 100 ms apart. Reports: pulses sent, edges you counted.") != "go":
        return None
    seg = _loop(src, "trig_loop", [array_io.interrogation_event(trigger=True)], ARRAY_PRF_HZ, n, hv)
    try:
        seen = ask("  How many TTL edges did the scope count (number, or Enter if not counted)? ").strip()
    except EOFError:
        seen = ""
    return {"pulses": seg.n_pulses, "edges_counted": seen or None}


def step_transfer(src, channels, ask, hv, supply) -> dict | None:
    from common import array_io, events
    evs = events.event_list(TRANSFER_PRF_HZ, C.MODE_RAW)
    n = min(int(TRANSFER_S * TRANSFER_PRF_HZ), array_io.board_max_iterations(evs))
    if ask_step(ask, f"TRANSFER ({supply}): {n} iterations of the raw event list ({len(evs)} events) at "
                     f"{TRANSFER_PRF_HZ:g} Hz, buffered and fetched.\n"
                     "  Reports: seconds from loop end to last page, MB/s over the wire.") != "go":
        return None
    seg = _loop(src, "xfer_loop", evs, TRANSFER_PRF_HZ, n, hv)
    loop_end = seg.host_t_after + n / TRANSFER_PRF_HZ
    wire = n * C.N_ELEMENTS * sum(e.record_bytes() for e in evs)
    xfer = max(seg.host_t_done - loop_end, 1e-9)
    rep = {"iterations": n, "wire_bytes": wire, "transfer_s": xfer, "MB_per_s": wire / xfer / 1e6,
           "pages": len(seg.page_n), "complete": seg.complete}
    print("  ", rep)
    return rep


def step_live_check(src, channels, ask, hv, supply) -> dict | None:
    from common import array_io, vpets
    if ask_step(ask, f"LIVE_CHECK ({supply}): {LIVE_CHECK_REF} reference pulses (fetched, medoid loaded on the "
                     f"boards), then {LIVE_CHECK_N} live pulses returning norms AND waveforms.\n"
                     "  Reports: max relative difference board vs host norms per channel / board (must be ~1e-7).") != "go":
        return None
    ev = array_io.interrogation_event(trigger=False)

    def choose(w: np.ndarray, bt: np.ndarray) -> dict:
        r = vpets.make_reference(w)
        return {"index": r.index, "rule": r.rule, "set_idx": r.set_idx, "d_set": r.d_set, "wf": r.wf,
                "n_set": len(w), "subsampled": len(r.set_idx) < len(w), "n_candidates": 0}
    src.ref_chooser = choose
    seg_r = _loop(src, "lc_ref", [ev], LIVE_CHECK_PRF_HZ, LIVE_CHECK_REF, hv, kind="live_ref")
    seg = _loop(src, "lc_test", [ev], LIVE_CHECK_PRF_HZ, LIVE_CHECK_N, hv, kind="live_check")
    rep = live_check_report(seg.live, seg_r.live["reference"]["wf"], channels)
    rep["mapping_ok"] = bool(rep["ch_rel_max"] < 1e-5)
    print("  ", rep)
    return rep


def live_check_report(live: dict, ref_wf: np.ndarray, channels) -> dict:
    """Board norms vs the same norms computed on the host from the returned waveforms.

    :returns: n, ch_rel_max, board_rel_max, score_rel_max, n_invalid
    :rtype: dict
    """
    from common import array_io, vpets
    w = live["check_wfs"]
    host = array_io.board_norms(w, ref_wf, channels)
    ch_b, ch_h = live["ch_vals"].astype(float), array_io.live_ch_vals(host, channels).astype(float)
    rel = lambda a, b: float(np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), 1.0))) if a.size else np.nan
    b_b = live["board_vals"][:, :, array_io.BOARD_SUM_SLOT].astype(float)
    b_h = host[:, :, array_io.BOARD_SUM_SLOT].astype(float)
    return {"n": int(len(w)), "ch_rel_max": rel(ch_b, ch_h), "board_rel_max": rel(b_b, b_h),
            "score_rel_max": rel(np.asarray(live["score"], float), vpets.sq_distance(w, ref_wf)),
            "n_invalid": vpets.n_invalid(live["score"])}


def step_array_hv(src, channels, ask, hv, supply) -> dict | None:
    from common import array_io
    if ask_step(ask, f"ARRAY_HV ({supply}): {ARRAY_ITERS} interrogation pulses at {ARRAY_PRF_HZ:g} Hz, "
                     f"ct {C.INTERROG_CT_S * 1e6:g} us, gain {C.INTERROG_GAIN_DB:g} dB.\n"
                     "  Reports: RMS near the focal echo over the late-window RMS (dB), clipped samples.") != "go":
        return None
    ev = array_io.interrogation_event(trigger=False)
    seg = _loop(src, "hv_loop", [ev], ARRAY_PRF_HZ, ARRAY_ITERS, hv)
    w = seg.wfs[ev.name].astype(np.float64)
    t = ev.rx_start_s + np.arange(ev.n_samples) / ev.fs_hz
    foc = np.abs(t - 2 * C.ARRAY_RADIUS_M / C.SOUND_SPEED_M_S) < 5e-6
    noise = np.sqrt(np.mean(w[..., t > t[-1] - 10e-6] ** 2))
    sig = np.sqrt(np.mean(w[..., foc] ** 2))
    rep = {"focal_rms": float(sig), "late_rms": float(noise),
           "focal_over_late_db": float(20 * np.log10(sig / max(noise, 1e-9))),
           "clipped_samples": int(np.sum(np.abs(w) >= C.ADC_FULL_SCALE))}
    print("  ", rep)
    return rep


def reverb_profile(wfs: np.ndarray, fs_hz: float, bin_s: float = REVERB_BIN_S, factor: float = REVERB_FACTOR) -> dict:
    """RMS over channels and pulses in time bins; quiet time = end of the last bin above
    ``factor`` x the noise floor (median of the last 20 % of bins).

    :returns: t_s, rms, noise, quiet_after_s (NaN if never quiet)
    :rtype: dict
    """
    w = np.asarray(wfs).astype(np.int64)
    nb = max(1, int(round(bin_s * fs_hz)))
    nbin = w.shape[-1] // nb
    e = (w[..., :nbin * nb] ** 2).reshape(*w.shape[:-1], nbin, nb).mean(axis=(0, 1, 3))
    rms = np.sqrt(e)
    noise = float(np.median(rms[int(0.8 * nbin):]))
    loud = rms > factor * noise
    last_loud = int(np.flatnonzero(loud)[-1]) if loud.any() else -1
    quiet = (last_loud + 1) * bin_s if last_loud + 1 < nbin else np.nan
    return {"t_s": (np.arange(nbin) + 0.5) * bin_s, "rms": rms, "noise": noise, "quiet_after_s": quiet}


def step_reverb(src, channels, ask, hv, supply) -> dict | None:
    from common import array_io
    els = array_io.rim_cluster_elements(REVERB_CLUSTER, channels.tx_dead)
    if ask_step(ask, f"REVERB ({supply}): {REVERB_PULSES} transmits of rim cluster {REVERB_CLUSTER} at ct "
                     f"{REVERB_CT_S * 1e6:g} us, receive {REVERB_RX_S * 1e3:g} ms.\n"
                     "  Reports: time after the fire at which the echoes fall below 2x noise (us).") != "go":
        return None
    ev = array_io.EventSpec("reverb", (array_io.TxGroup(tuple(int(e) for e in els), 0.0, REVERB_CT_S),),
                            rx_start_s=0.0, rx_duration_s=REVERB_RX_S, fs_hz=C.RX_FS_HZ, gain_db=C.INTERROG_GAIN_DB)
    seg = _loop(src, "reverb_loop", [ev], ARRAY_PRF_HZ, REVERB_PULSES, hv)
    prof = reverb_profile(seg.wfs["reverb"], ev.fs_hz)
    print(f"  noise {prof['noise']:.1f} counts; quiet after {prof['quiet_after_s'] * 1e6:.0f} us")
    return {"quiet_after_s": prof["quiet_after_s"], "noise": prof["noise"], "rms": prof["rms"], "bin_s": REVERB_BIN_S}


ARRAY_FUNCS = {"array_cold": step_array_cold, "trigger": step_trigger, "transfer": step_transfer,
               "live_check": step_live_check, "array_hv": step_array_hv, "reverb": step_reverb}


# ---- combined (session.run) -------------------------------------------------------------
def _devices(args, **kw):
    from common import session
    return session.Devices(arm_host=args.robot_host, real_array=bool(args.array), use_power_supply=args.power_supply,
                           ps_voltage=args.ps_voltage, ps_current=args.ps_current,
                           n_channels=None if args.array else 16, allow_old_calibration=args.allow_old_calibration,
                           allow_high_ct=args.allow_high_ct, **kw)


def step_latency(args, ask, devices: dict) -> dict | None:
    """Short known motion recorded raw, then the start latency from the data (sync.estimate_time_offset)."""
    from common import events as EV, geometry as G, runfile, session, sync, vpets
    if ask_step(ask, f"LATENCY: {LATENCY_REPEATS} x {LATENCY_DIST_M * 1e3:g} mm excursions along +A z at "
                     f"{LATENCY_SPEED * 1e3:g} mm/s, interrogation recorded raw at {LATENCY_PRF_HZ:g} Hz"
                     f"{' with the supply' if args.power_supply else ' (cold: it will refuse to report)'}.\n"
                     "  Reports: executeCommand -> first fire latency (ms) +/- jackknife std.") != "go":
        return None
    tr = G.excursion((0, 0, 1), dist_m=LATENCY_DIST_M, speed_m_s=LATENCY_SPEED, hold_s=0.6, repeats=LATENCY_REPEATS)
    ev = EV.event_list(LATENCY_PRF_HZ, C.MODE_RAW, speckle=False)
    phases = [session.PhaseSpec("reference", "reference", tr, ev, LATENCY_PRF_HZ),
              session.PhaseSpec("latency", "test", tr, ev, LATENCY_PRF_HZ, reference_phase="reference")]
    path = session.run("hw_checkout_latency", phases, _devices(args, start_latency_s=0.0), args.calibration,
                       out_path=runfile.new_run_path("hw_checkout_latency"), confirm=ask)
    with runfile.RunFile(path) as rf:
        al = sync.align_phase(rf, "latency")
        ref = vpets.make_reference(rf.phase("reference").wfs("interrogation"))
        score = vpets.sq_distance(rf.phase("latency").wfs("interrogation"), ref.wf)
        log = rf.arm_log()
        est = sync.estimate_time_offset(al.pulse_host_t, score, al.arm_host_t, log["p_m"], G.rotvec_to_R(log["rotvec"]))
    ratio = float(np.percentile(score, 95) / max(np.percentile(score, 5), 1e-30))
    ok = ratio >= LATENCY_MIN_RATIO and est["peak_corr"] >= LATENCY_MIN_CORR
    rep = {"run_file": path, "score_p95_over_p5": ratio, "peak_corr": est["peak_corr"],
           "start_latency_s": est["offset_s"] if ok else None, "std_s": est["std_s"] if ok else None, "reported": ok}
    if ok:
        print(f"  start latency {est['offset_s'] * 1e3:.1f} +/- {est['std_s'] * 1e3:.1f} ms -> config.START_LATENCY_S")
    else:
        print(f"  NOT REPORTED: the score does not follow the motion (p95/p5 {ratio:.2f}, corr {est['peak_corr']:.2f}); "
              "noise only? (cold array, or no echo)")
    return rep


def full_aperture_event(tx_dead: tuple, ct_s: float = PIVOT_CT_S):
    """Every transmit-usable element, zero delays (geometric focus), receive 150-230 us."""
    from common import array_io
    el = array_io.load_element_table()
    ok = ~el["bad_tx"]
    ok[list(tx_dead)] = False
    return array_io.EventSpec("full", (array_io.TxGroup(tuple(int(i) for i in np.flatnonzero(ok)), 0.0, ct_s),),
                              rx_start_s=150e-6, rx_duration_s=80e-6, fs_hz=C.RX_FS_HZ, gain_db=C.INTERROG_GAIN_DB)


def step_pivot_offset(args, ask, devices: dict) -> dict | None:
    """UNTESTED ON HARDWARE (smoke-tested on the synthetic source only)."""
    from common import geometry as G, runfile, session, sync
    if ask_step(ask, f"PIVOT_OFFSET: +/-{PIVOT_DEG:g} deg pivots about A x then A y through the phantom point, "
                     f"full-aperture focused pulses at {PIVOT_PRF_HZ:g} Hz recorded raw"
                     f"{' with the supply' if args.power_supply else ' (cold: noise only)'}.\n"
                     "  Reports: focal-region axial shift (mm) and focal-signal correlation; a wrong tool offset "
                     "moves the focal region (~2 L sin(theta/2)).") != "go":
        return None
    cal = calibration.load(args.calibration, allow_dry_run=args.dry_run)
    ev = full_aperture_event(calibration.tx_dead(cal))
    tr = G.pivot(angle_rad=np.deg2rad(PIVOT_DEG), w_max=np.deg2rad(1.0), hold_s=1.0)
    path = session.run("hw_checkout_pivot", [session.PhaseSpec("pivot", "test", tr, [ev], PIVOT_PRF_HZ)],
                       _devices(args), args.calibration, out_path=runfile.new_run_path("hw_checkout_pivot"),
                       confirm=ask)
    with runfile.RunFile(path) as rf:
        al = sync.align_phase(rf, "pivot")
        w = rf.phase("pivot").wfs("full")
        sig = checks.focal_signal(w, rf.channels.rx_offset_s(), ev.fs_hz, ev.rx_start_s)
        ang = G.rot_angle(al.R)
        home = np.flatnonzero(np.isfinite(ang) & (ang < np.deg2rad(0.05)))
        fm = checks.focal_motion(sig, home if len(home) else np.arange(3))
    L = float(np.linalg.norm(calibration.frames(cal).T_TP[:3, 3]))
    rep = {"run_file": path, "max_axial_mm": fm["max_axial_m"] * 1e3, "min_corr": fm["min_corr"], "flag": fm["flag"],
           "tool_offset_mm": L * 1e3, "untested_on_hardware": True}
    print(f"  focal region axial shift max {fm['max_axial_m'] * 1e3:.3f} mm, min correlation {fm['min_corr']:.3f}"
          f" -> {'CHECK THE TOOL OFFSET' if fm['flag'] else 'consistent with the offset'}")
    return rep


COMBINED_FUNCS = {"latency": step_latency, "pivot_offset": step_pivot_offset}


def scripted(prompt: str) -> str:
    """--yes answers (dry run only)."""
    print(prompt)
    for word in (C.GO_WORD, C.CONFIRM_WORD, C.ENABLE_WORD):
        if f"'{word}'" in prompt:
            return word
    if "away / toward" in prompt:
        return "away"
    if "same / opposite" in prompt:
        return "same"
    return ""


def main(argv=None) -> int:
    """:param argv: arguments (default sys.argv[1:])
    :type argv: list or None
    :returns: exit code (1 if anything was stopped or failed)
    :rtype: int
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="", help="comma-separated step names (see --list)")
    ap.add_argument("--list", action="store_true", help="print the steps and exit")
    ap.add_argument("--calibration", default=None, help="calibration.json (arm and combined steps; no default)")
    ap.add_argument("--robot-host", default=None)
    ap.add_argument("--hardware", action="store_true", help="required with --robot-host")
    ap.add_argument("--array", action="store_true", help="the real array (array and combined steps)")
    ap.add_argument("--power-supply", action="store_true", help="HV during acquisitions (needs --array, V, A)")
    ap.add_argument("--ps-voltage", type=float, default=None, help="V (no default)")
    ap.add_argument("--ps-current", type=float, default=None, help="A (no default)")
    ap.add_argument("--allow-old-calibration", action="store_true")
    ap.add_argument("--allow-high-ct", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="fake arm + synthetic array")
    ap.add_argument("--yes", action="store_true", help="scripted answers (dry run only)")
    ap.add_argument("--out-dir", default=CHECKOUT_DIR, help="JSON results go to <out-dir>/<day>/")
    args = ap.parse_args(argv)
    if args.list or not args.steps:
        print(__doc__)
        return 0
    steps = [s for s in args.steps.split(",") if s]
    if set(steps) - set(STEPS):
        raise SystemExit(f"unknown steps {sorted(set(steps) - set(STEPS))}; see --list")
    arm_s = [s for s in steps if s in ARM_STEPS]
    arr_s = [s for s in steps if s in ARRAY_STEPS]
    com_s = [s for s in steps if s in COMBINED_STEPS]
    if args.yes and not args.dry_run:
        raise SystemExit("--yes is only allowed with --dry-run")
    if args.dry_run and (args.robot_host or args.array or args.power_supply):
        raise SystemExit("--dry-run uses fakes only")
    if args.robot_host and not args.hardware:
        raise SystemExit("the real arm also needs --hardware")
    if (arm_s or com_s) and not (args.dry_run or args.robot_host):
        raise SystemExit("arm and combined steps need --robot-host --hardware (or --dry-run)")
    if (arr_s or com_s) and not (args.dry_run or args.array):
        raise SystemExit("array and combined steps need --array (or --dry-run)")
    if (arm_s or com_s) and not args.calibration:
        raise SystemExit("arm and combined steps need --calibration (no default)")
    if args.power_supply and (not args.array or args.ps_voltage is None or args.ps_current is None):
        raise SystemExit("--power-supply needs --array, --ps-voltage and --ps-current (no defaults)")
    if set(steps) & set(HV_STEPS) and not (args.power_supply or args.dry_run):
        print("NOTE: array_hv / reverb without --power-supply record ADC noise only")
    if not args.dry_run and sum(bool(x) for x in (arm_s, arr_s, com_s)) > 1:
        raise SystemExit("on hardware run one group per invocation: arm steps, array steps, or one combined step")
    if not args.dry_run and len(com_s) > 1:
        raise SystemExit("run each combined step alone")
    ask = scripted if args.yes else input
    devices = {"arm": args.robot_host or ("fake" if args.dry_run else None),
               "array": "real" if args.array else ("synthetic" if args.dry_run else None),
               "power_supply": args.power_supply, "ps_voltage": args.ps_voltage, "ps_current": args.ps_current}
    cal = None
    if args.calibration:
        cal = calibration.load(args.calibration, allow_dry_run=args.dry_run)
        if args.robot_host and arm_s:            # combined steps confirm inside session.run
            if cal["robot_host"] != args.robot_host:
                raise SystemExit(f"calibration is for {cal['robot_host']}")
            calibration.check_fresh(cal, allow_old=args.allow_old_calibration)
        moving = [s for s in arm_s if s not in ("arm_packets", "arm_axes")]
        if moving and not cal.get("axes_confirmed"):
            raise SystemExit(f"steps {moving} move the arm: the calibration's axes are not confirmed "
                             "(run session_calibration.py, or --steps arm_axes and re-calibrate)")
        if args.robot_host and arm_s:
            calibration.confirm_for_invocation(cal, ask)
    try:
        if arm_s:
            run_arm_steps(args, arm_s, cal, ask, devices)
        if arr_s:
            run_array_steps(args, arr_s, cal, ask, devices)
        for step in com_s:
            _guard_step(args, step, devices, lambda s=step: COMBINED_FUNCS[s](args, ask, devices))
    except (StepAborted, KeyboardInterrupt) as exc:
        print(f"STOPPED: {exc}")
        return 1
    except (EnvelopeError, FenceViolation, arm_io.PreflightError, checks.CheckFailed) as exc:
        print(f"REFUSED / STOPPED: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
