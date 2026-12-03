"""Bench check of the GE alone (DESIGN.md 6): no array, no arm, no supply.

Steps, each printed PASS / FAIL / WARN / SKIP, stopping at the first FAIL that leaves nothing to test:

1. environment   PyAppAPI imports and its host libraries load; whether this HostLoader can make an
                 authenticated (TLS) connect (False on every macOS build, DESIGN.md 8); ffmpeg and
                 pigMotion's python (cv2) are present.
2. reach         TCP connect to host:port (fails in seconds, unlike the SDK's connect).
3. connect       ``auth=False`` first (``--auth`` for TLS); time to connect and first frame.
4. frame rate    FPS_CHECK_S of polling: scanner frame interval, host receipt jitter, dropped frames
                 (scanner index gaps), host - scanner clock spread.
5. geometry      bounding box, mm per pixel, pixel squareness, probe metadata, the operator's flip.
6. record        a CLIP_S clip written as ``000_hwcheck`` (mp4 + sidecar + npz [+ .appapi]).
7. fps match     the mp4's frame rate (median scanner interval) against the rate frames actually
                 arrived here (median host interval): pigMotion takes frame index as uniform time at
                 the mp4 rate, so a mismatch means scanner timestamps and delivery disagree. WARN above
                 FPS_MATCH_WARN, FAIL above FPS_MATCH_FAIL (relative).
8. reopen        the mp4 opened by pigMotion's own VideoSource and filename parser, in pigMotion's
                 venv: frame count equals frames recorded, size, fps, a seek, the angle, and the
                 decoded first / last frames against the raw ones (and not against the raw frame
                 mirrored left-right).

The test clip goes to ``checkout/<ddMonyy>/hw_ge_<HHMMSS>/`` in this directory by default (as
vpets_in_vitro_2026's hw_checkout.py), never into save_data/: it is a bench check, not a record.

Latency (scanner sees -> host receives) is not measurable here; step 4's numbers bound the jitter
only. See labModules ultrasound README "Latency" for the stage-based measurement if clips are ever
aligned to the arm log by time.

Run::

    python hw_ge.py --host 192.168.1.201:6542          # the scanner, unencrypted
    python hw_ge.py --synthetic                        # rehearsal on PyAppAPI's synthetic movie
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time

import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import ge_capture as G  # noqa: E402

FPS_CHECK_S         = 3.0                                 # s of polling for the frame-rate step
CLIP_S              = 5.0                                 # s, recorded test clip
MAD_MAX             = 3.0                                 # grey levels, decoded vs raw frame mean abs difference
FPS_MIN_HZ          = 15.0                                # Hz, below this the clip is too coarse for a 4 s breath
FPS_MATCH_WARN      = 0.05                                # relative mp4 fps vs arrival rate, warned above
FPS_MATCH_FAIL      = 0.20                                # relative mp4 fps vs arrival rate, failed above
CHECKOUT_DIR        = os.path.join(EXP_DIR, "checkout")   # bench-check output, one folder per day


class Checks:
    """Ordered PASS / FAIL / WARN / SKIP lines, printed as they come."""

    def __init__(self) -> None:
        """Empty result list.

        :rtype: None
        """
        self.rows: list[tuple[str, str, str]] = []

    def add(self, step: str, status: str, detail: str = "") -> None:
        """Record and print one result.

        :param step: step name
        :type step: str
        :param status: PASS, FAIL, WARN or SKIP
        :type status: str
        :param detail: one line of numbers
        :type detail: str
        :rtype: None
        """
        self.rows.append((step, status, detail))
        print(f"  {status:<4}  {step:<12} {detail}", flush=True)

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for _, s, _ in self.rows)


def run(host: str, synthetic: bool, auth: bool, out_dir: str, user: str = "", clip_s: float = CLIP_S) -> Checks:
    """Every step in order (module docstring).

    :param host: scanner host:port
    :type host: str
    :param synthetic: PyAppAPI synthetic movie instead of the scanner
    :type synthetic: bool
    :param auth: authenticated connect
    :type auth: bool
    :param out_dir: where the test clip is written
    :type out_dir: str
    :param user: user for auth
    :type user: str
    :param clip_s: test clip length
    :type clip_s: float, s
    :returns: the results
    :rtype: Checks
    """
    ck = Checks()
    try:
        tls = G.secure_streaming_supported()
        ck.add("environment", "PASS", f"PyAppAPI from {G.APPAPI_DIR}; TLS connect possible: {tls}")
        if auth and not tls:
            ck.add("environment", "FAIL", "--auth asked for, but this HostLoader has no TLS loader (macOS): "
                                          "rerun without --auth, or capture from Linux/Windows")
            return ck
    except Exception as exc:                                                       # noqa: BLE001
        ck.add("environment", "FAIL", f"PyAppAPI: {exc}")
        return ck
    ck.add("environment", "PASS" if os.path.exists(G.FFMPEG) else "FAIL", f"ffmpeg {G.FFMPEG}")
    pig_ok = os.path.exists(G.PIGMOTION_PYTHON)
    ck.add("environment", "PASS" if pig_ok else "WARN", f"pigMotion python {G.PIGMOTION_PYTHON}")
    if synthetic:
        ck.add("reach", "SKIP", "synthetic")
    else:
        try:
            G.reachable(host)
            ck.add("reach", "PASS", f"{host} accepts TCP")
        except G.GEConnectError as exc:
            ck.add("reach", "FAIL", str(exc))
            return ck
    t0 = time.perf_counter()
    try:
        src = G.GEStream(host, auth=auth, synthetic=synthetic, user=user)
    except Exception as exc:                                                       # noqa: BLE001
        ck.add("connect", "FAIL", f"auth={auth}: {exc}")
        return ck
    with src:
        cs = "n/a" if synthetic else f"{src.connect_s:.1f} s"
        ck.add("connect", "PASS", f"auth={auth}, connect {cs}, first frame after "
                                  f"{time.perf_counter() - t0:.1f} s total; movie {src.describe()['movie_kind_name']}")
        clip = G.record(src, FPS_CHECK_S)
        t = G.timing_summary(clip)
        ok = t["fps_nominal"] >= FPS_MIN_HZ and t["dropped_frames"] == 0
        ck.add("frame rate", "PASS" if ok else "WARN",
               f"{t['fps_nominal']:.1f} fps (scanner dt {t['scanner_dt_median_s'] * 1e3:.1f} +- "
               f"{t['scanner_dt_std_s'] * 1e3:.1f} ms), host dt {t['host_dt_median_s'] * 1e3:.1f} +- "
               f"{t['host_dt_std_s'] * 1e3:.1f} ms (max {t['host_dt_max_s'] * 1e3:.0f}), dropped {t['dropped_frames']}, "
               f"host-scanner spread {t['host_minus_scanner_spread_s'] * 1e3:.1f} ms; latency not measured")
        g = src.geometry()
        d = src.describe()
        sq = g["pixel_anisotropy"] <= G.ANISOTROPY_WARN
        ck.add("geometry", "PASS" if sq else "WARN",
               f"{g['image_size_px'][0]}x{g['image_size_px'][1]} px, {g['mm_per_px'][0]:.4f} x {g['mm_per_px'][1]:.4f} "
               f"mm/px (col x row), lateral 0 at x = {g['axis_x_px']:.1f} px, face at y = {g['face_y_px']:.1f} px; "
               f"probe {d['probe'].get('probe_name') if d['probe'] else None}, "
               f"display flip lr/ud {d['view_settings_flip_lr_ud']} (not in cartesian pixels)")
        try:
            clip = G.record(src, clip_s, native=True)
            paths = G.write_take(clip, out_dir, 0.0, "hwcheck", "clip", note="hw_ge.py bench check", duration_s=clip_s)
            ck.add("record", "PASS", f"{clip.n_frame} frames -> {paths['mp4']}"
                                     + (" (+ native .appapi)" if "appapi" in paths else ""))
        except Exception as exc:                                                   # noqa: BLE001
            ck.add("record", "FAIL", str(exc))
            return ck
    t = G.timing_summary(clip)
    fps_mp4, fps_arrival = G.nominal_fps(clip), 1.0 / t["host_dt_median_s"]
    rel = abs(fps_mp4 / fps_arrival - 1.0)
    ck.add("fps match", "PASS" if rel <= FPS_MATCH_WARN else ("WARN" if rel <= FPS_MATCH_FAIL else "FAIL"),
           f"mp4 {fps_mp4:.2f} fps vs arrival {fps_arrival:.2f} fps ({rel:.1%}; warn > {FPS_MATCH_WARN:.0%}, "
           f"fail > {FPS_MATCH_FAIL:.0%})")
    if not pig_ok:
        ck.add("reopen", "SKIP", "pigMotion python missing")
        return ck
    try:
        r = G.pigmotion_reopen(paths["mp4"], paths.get("npz"))
        ok = (r["frame_count"] == clip.n_frame and [r["width"], r["height"]] == clip.geometry["image_size_px"]
              and r["seek_reliable_after"] and r["angle_deg"] == 0.0 and r.get("mad_first", 0) <= MAD_MAX
              and r.get("mad_last", 0) <= MAD_MAX and r.get("mad_first", 0) < r.get("mad_first_mirrored", 1.0))
        ck.add("reopen", "PASS" if ok else "FAIL",
               f"pigMotion: {r['frame_count']} frames (recorded {clip.n_frame}), {r['width']}x{r['height']}, "
               f"{r['fps']:.2f} fps, seek ok {r['seek_reliable_after']}, angle {r['angle_deg']:g}, decoded vs raw "
               f"{r.get('mad_first', float('nan')):.2f} / {r.get('mad_last', float('nan')):.2f} grey levels "
               f"(mirrored {r.get('mad_first_mirrored', float('nan')):.2f})")
    except Exception as exc:                                                       # noqa: BLE001
        ck.add("reopen", "FAIL", str(exc))
    return ck


def main(argv: list[str] | None = None) -> int:
    """Command line (module docstring).

    :param argv: arguments (None: sys.argv)
    :type argv: list[str] or None
    :returns: 0 if no step failed, else 1
    :rtype: int
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=G.GE_HOST, help="scanner host:port")
    ap.add_argument("--synthetic", action="store_true", help="PyAppAPI synthetic movie, no scanner")
    ap.add_argument("--auth", action="store_true", help="authenticated connect (impossible on macOS)")
    ap.add_argument("--user", default="", help="user for --auth")
    ap.add_argument("--seconds", type=float, default=CLIP_S, help="test clip length")
    ap.add_argument("--out-dir", default=None, help="default checkout/<day>/hw_ge_<HHMMSS>/ (never save_data)")
    a = ap.parse_args(argv)
    now = datetime.datetime.now()
    out = a.out_dir or os.path.join(CHECKOUT_DIR, now.strftime("%d%b%y"), "hw_ge_" + now.strftime("%H%M%S"))
    print(f"hw_ge: {'synthetic' if a.synthetic else a.host}, auth={a.auth}, clip to {out}")
    ck = run(a.host, a.synthetic, a.auth, out, a.user, a.seconds)
    print("hw_ge:", "FAIL" if ck.failed else "PASS")
    return 1 if ck.failed else 0


if __name__ == "__main__":
    sys.exit(main())
