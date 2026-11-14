"""Live look at what the array receives, for setting up: receive window, gain, clipping,
phantom position, and the VPETS gating signal.

Usage::

    PY=~/.venvs/vpets_in_vitro/bin/python
    $PY live_view.py                                   # synthetic source, no hardware (demo / test)
    $PY live_view.py --array                           # real array, COLD: noise and transmit transients
    $PY live_view.py --array --event rim3 --rate 5     # one rim cluster (or 3), full, interrogation
    $PY live_view.py --array --rx-start-us 150 --rx-dur-us 120 --gain-db 12 --elements 0-63
    $PY live_view.py --array --power-supply --ps-voltage V --ps-current A     # HV: type ENABLE

Keys (plot window focused): r reference = current pulse; c calibrate (medoid of the next
--n-cal pulses + upper-cluster threshold, as the experiments); x clear; q / Esc quit.
Synthetic only: arrows move the synthetic phantom (left/right = x, up/down = z, 0.5 mm), h home.

One of the folder's own pulse definitions (common/events.py, common/speckle_events.py) is
fired repeatedly with ``transfer_data="now"``; every pulse is shown in sukesChip's
BasicPlotter (element x time) under a strip of its distance to the captured reference
(vpets.sq_distance, int64), with the threshold line and an IN / NOT IN REFERENCE indicator
once a calibration is done, and the numbers that matter during setup: peak |sample|,
clipped samples (config.ADC_FULL_SCALE), time of the largest echo. Defaults come from
common/config.py at run time (settings overrides included).

Safety (DESIGN.md section 11, as hw_checkout.py): without ``--array`` nothing of the
Transducer is imported. ``--array`` alone is cold (the supply is never contacted). The supply
needs ``--array --power-supply --ps-voltage --ps-current`` and the typed ENABLE word; its output
is forced off right after connect, turned on just before the loop starts and off on every
exit path (window closed, q/Esc, loop end, Ctrl-C, exception). Charge time >= 2 us needs
``--allow-high-ct``; >= 3 us is always refused. Ctrl-C: the first press is deferred out of the
Qt pump and ends the run through ``finally`` (supply off, execution ended, terminateProgram);
a second press falls through to the Transducer's own handler. No robot code is imported.

UNVERIFIED on hardware: BasicPlotter with realtime data on this Mac at these rates
(the realtime ceiling for a 400-sample record is estimated at ~30 Hz, unmeasured), the stop
sequence (endCurrentExecution..., pump to completion, terminateProgram), and the loop length
LOOP_MAX_ITERS.
"""

import argparse
import dataclasses
import os
import sys
import time
from typing import Callable

import numpy as np

from common import array_io, config as C, events, session
from common import live_view_io as LV

RATE_HZ          = 10.0          # Hz, default pulse rate
RATE_MAX_HZ      = 30.0          # Hz, refused above: realtime ceiling estimated for this Mac (unmeasured)
LOOP_MAX_ITERS   = 60_000        # pulses before the loop ends by itself (< 2^16; counter width unverified)
LOOP_NAME        = "live_view"
N_CAL            = 30            # pulses in a calibration capture
THRESHOLD_K      = 1.0           # upper-cluster multiplier (RGH k = 1, the in vivo gate; exp1 also marks 3)
GAIN_RANGE_DB    = (-5.0, 31.875)  # dB, accepted ADC gains (common/settings.py range)
PUMP_MS          = 20            # ms per pumpEvents call
SYN_N_CHANNELS   = 64            # synthetic default channel count (render ~40 ms/pulse at 64 ch)
SYN_STEP_M       = 0.5e-3        # m, synthetic phantom step per arrow key
HELP = ("keys: r reference = this pulse | c calibrate (medoid + threshold) | x clear | q/Esc quit"
        " | synthetic: arrows move phantom, h home")


def parse_elements(text: str) -> np.ndarray:
    """:param text: "0-63,100,120-127"
    :type text: str
    :returns: element numbers (devIdx)
    :rtype: ndarray
    """
    out = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return np.array(out, int)


def select_event(name: str, rate_hz: float, ct_us: float | None = None, rx_start_us: float | None = None,
                 rx_dur_us: float | None = None, gain_db: float | None = None) -> array_io.EventSpec:
    """One of the experiments' events, optionally with a changed receive window, gain or ct.

    :param name: "interrogation", "full", "rim<k>" or "<k>"
    :type name: str
    :param rate_hz: rate (the speckle list depends on it)
    :type rate_hz: float
    :param ct_us: charge time override, us (every group)
    :type ct_us: float or None
    :param rx_start_us: receive start override, us from the event's time zero
    :type rx_start_us: float or None
    :param rx_dur_us: receive length override, us
    :type rx_dur_us: float or None
    :param gain_db: ADC gain override, dB
    :type gain_db: float or None
    :returns: event (not yet validated)
    :rtype: array_io.EventSpec
    """
    if name == "interrogation":
        ev = events.event_list(rate_hz, C.MODE_LIVE)[0]
    else:
        name = f"rim{name}" if name.isdigit() else name
        evs = {e.name: e for e in events.event_list(rate_hz, C.MODE_RAW, speckle=True)[1:]
               if not e.name.endswith("_rep")}
        if name not in evs:
            raise SystemExit(f"--event {name!r}: choose interrogation, {', '.join(evs)} (or a rim index)")
        ev = evs[name]
    kw = {}
    if ct_us is not None:
        kw["tx"] = tuple(dataclasses.replace(g, ct_s=ct_us * 1e-6) for g in ev.tx)
    if rx_start_us is not None:
        kw["rx_start_s"] = rx_start_us * 1e-6
    if rx_dur_us is not None:
        kw["rx_duration_s"] = rx_dur_us * 1e-6
    if gain_db is not None:
        kw["gain_db"] = float(gain_db)
    return dataclasses.replace(ev, **kw)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", default="interrogation", help="interrogation, full, rim0..rim7 (or 0..7)")
    ap.add_argument("--rate", type=float, default=RATE_HZ, help=f"Hz (<= {RATE_MAX_HZ:g})")
    ap.add_argument("--rx-start-us", type=float, default=None,
                    help=f"us from the event's time zero (default: the event's; interrogation {C.RX_START_S * 1e6:g})")
    ap.add_argument("--rx-dur-us", type=float, default=None,
                    help=f"us (default: the event's; interrogation {C.RX_DURATION_S * 1e6:g})")
    ap.add_argument("--gain-db", type=float, default=None,
                    help=f"dB (default: the event's; interrogation {C.INTERROG_GAIN_DB:g})")
    ap.add_argument("--ct-us", type=float, default=None, help="charge time override, us, every group")
    ap.add_argument("--elements", default=None, help="channels shown and scored, e.g. 0-63,100 (default: all usable; "
                                                       f"synthetic: {SYN_N_CHANNELS} evenly spaced)")
    ap.add_argument("--n-cal", type=int, default=N_CAL, help="pulses in a calibration capture (key c)")
    ap.add_argument("--k", type=float, default=THRESHOLD_K, help="threshold multiplier of the upper-cluster rule")
    ap.add_argument("--pulses", type=int, default=None, help=f"stop after this many pulses (default {LOOP_MAX_ITERS})")
    ap.add_argument("--array", action="store_true", help="the real array (cold unless --power-supply)")
    ap.add_argument("--power-supply", action="store_true", help="HV during the loop (needs --array, V, A, typed ENABLE)")
    ap.add_argument("--ps-voltage", type=float, default=None, help="V (no default)")
    ap.add_argument("--ps-current", type=float, default=None, help="A (no default)")
    ap.add_argument("--allow-high-ct", action="store_true", help="permit 2 us <= ct < 3 us")
    ap.add_argument("--seed", type=int, default=0, help="synthetic seed")
    return ap


def check_args(args: argparse.Namespace) -> None:
    """Refuse inconsistent flags before anything connects (hw_checkout.py main)."""
    if args.power_supply and (not args.array or args.ps_voltage is None or args.ps_current is None):
        raise SystemExit("--power-supply needs --array, --ps-voltage and --ps-current (no defaults)")
    if not 0 < args.rate <= RATE_MAX_HZ:
        raise SystemExit(f"--rate must be in (0, {RATE_MAX_HZ:g}] Hz")
    if args.gain_db is not None and not GAIN_RANGE_DB[0] <= args.gain_db <= GAIN_RANGE_DB[1]:
        raise SystemExit(f"--gain-db outside {GAIN_RANGE_DB}")
    if args.pulses is not None and not 0 < args.pulses <= LOOP_MAX_ITERS:
        raise SystemExit(f"--pulses must be in 1..{LOOP_MAX_ITERS}")
    if args.n_cal < 3:
        raise SystemExit("--n-cal must be >= 3")


def run(args: argparse.Namespace, ask: Callable[[str], str] = input, on_pump: Callable | None = None,
        synthetic_kw: dict | None = None) -> dict:
    """Connect, upload, (ENABLE), loop until stopped, clean up on every path.

    :param args: parsed and checked arguments
    :type args: argparse.Namespace
    :param ask: prompt function (the ENABLE word)
    :type ask: callable
    :param on_pump: called as on_pump(plotter, src) after every pump (tests)
    :type on_pump: callable or None
    :param synthetic_kw: SyntheticTransducer keyword arguments (tests: pace=False, model=...)
    :type synthetic_kw: dict or None
    :returns: {"pulses", "stats", "plotter", "src", "reason"}
    :rtype: dict
    """
    array_io.allow_high_ct(args.allow_high_ct)
    ev = select_event(args.event, args.rate, args.ct_us, args.rx_start_us, args.rx_dur_us, args.gain_db)
    ev.validate()
    array_io.iteration_layout([ev], args.rate)
    if args.elements:
        channels = array_io.load_channel_map(elements=parse_elements(args.elements))
    else:
        channels = array_io.load_channel_map(max_channels=None if args.array else SYN_N_CHANNELS)
    n_iter = args.pulses or LOOP_MAX_ITERS
    mode = ("HV ON" if args.power_supply else "COLD") if args.array else "SYNTHETIC"
    print(f"live view [{mode}]: event {ev.name}, ct {max(g.ct_s for g in ev.tx) * 1e6:g} us, rx "
          f"{ev.rx_start_s * 1e6:g} + {ev.rx_duration_s * 1e6:g} us ({ev.n_samples} samples at {ev.fs_hz / 1e6:g} MHz), "
          f"gain {ev.gain_db:g} dB, {args.rate:g} Hz, {len(channels)} channels\n{HELP}")
    if args.array:
        session.claim_real_device_run("live_view")
        os.environ.setdefault("HISTO_SKIP_DONE_DIALOG", "1")          # SC utils/plotting/base.py:696
    proc = LV.LiveProcessor(ev, k=args.k, n_cal=args.n_cal)
    plotter = LV.make_live_plotter_class()(proc, channels.element, title=f"VPETS live view [{mode}] {ev.name} -- {HELP}",
                                           help_text=HELP)
    src = LV.LiveSource(channels, plotter, synthetic=not args.array,
                        synthetic_kw=dict({"seed": args.seed}, **(synthetic_kw or {})),
                        use_power_supply=args.power_supply, ps_voltage=args.ps_voltage, ps_current=args.ps_current)
    if src.synthetic:
        def move(d):
            def f():
                p, R = src.t.pose
                src.t.pose = (p + np.asarray(d, float) * SYN_STEP_M, R)
                print(f"[live] synthetic phantom at {np.round(src.t.pose[0] * 1e3, 2)} mm")
            return f
        plotter.extra_keys.update({"left": move((-1, 0, 0)), "right": move((1, 0, 0)), "up": move((0, 0, 1)),
                                   "down": move((0, 0, -1)), "h": lambda: setattr(src.t, "pose", (np.zeros(3), np.eye(3)))})
    guard = session.SigintGuard(on_hard_exit=src.hv_off)
    reason, executing = "error", False
    try:
        print("  connect:", src.connect())
        guard.install()                     # after connect: the Transducer's own handler becomes the second-press fallback
        src.prepare_live(LOOP_NAME, ev, args.rate, n_iter)
        if args.power_supply:
            session.require_word(ask, f"HV output ON at {args.ps_voltage} V / {args.ps_current} A while the live view runs.",
                                 C.ENABLE_WORD)
        t = src.t
        src.hv_on()
        executing = True
        t.executeCommand(LOOP_NAME, return_now=1)
        while True:
            with guard.deferring():
                t.pumpEvents(PUMP_MS)
            guard.check()
            if on_pump is not None:
                on_pump(plotter, src)
            if plotter.stop_requested:
                reason = "key"
                break
            if plotter.win is None or not plotter.win.isVisible():
                reason = "window closed"
                break
            if t.completed:
                reason = "loop end"
                break
            if getattr(t, "deleted", False):
                raise RuntimeError("Transducer tore itself down (see its report)")
            time.sleep(0.001)
    except KeyboardInterrupt:
        reason = "interrupted"
        raise
    finally:
        src.hv_off()
        try:
            if executing and not getattr(src.t, "deleted", False) and not src.t.completed:
                src.abort()
        finally:
            src.hv_off()
            src.close()
            guard.restore()
            print(f"live view stopped ({reason}) after {proc.n} pulses; supply output "
                  f"{'off' if args.power_supply else 'never enabled'}")
    return {"pulses": proc.n, "stats": proc.last_stats, "plotter": plotter, "src": src, "reason": reason}


def main(argv: list | None = None, ask: Callable[[str], str] = input, **kw) -> int:
    """:param argv: arguments (default sys.argv[1:])
    :type argv: list or None
    :param ask: prompt function
    :type ask: callable
    :returns: exit code (1 if stopped by Ctrl-C or a refused prompt)
    :rtype: int
    """
    args = build_parser().parse_args(argv)
    check_args(args)
    try:
        run(args, ask, **kw)
    except KeyboardInterrupt as exc:
        print(f"STOPPED: {exc}")
        return 1
    except ValueError as exc:
        print(f"REFUSED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
