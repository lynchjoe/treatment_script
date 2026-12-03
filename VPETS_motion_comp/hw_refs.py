"""Hardware test: K references onto the boards and K distances back (DESIGN.md 6, I5 board side).

No arm, phantom still; the supply stays off unless --power-supply is given (treatment_script
CLAUDE.md 2.1: ask first, every run). Cold, the boards receive noise, which exercises every
path checked here except a meaningful distance:

1. Capture N_CAPTURE interrogation pulses (after_loop) and load K slots from them with
   ``feedback.loadReferenceWaveform`` (mref.build_capture_program): slots 0..K-2 are distinct
   pulses spread over the capture, slot K-1 is the SAME pulse as slot 0.
2. Run N_CHECK interrogation pulses with ch op 3 + board op 8, returning per pulse the raw
   waveforms and every board's f[] (mref.build_check_program).
3. Check, per pulse and expected board:
   - ``finite``: f[0..K-1] all finite (K slots live: ref_wf_count = K reached the boards);
   - ``duplicate``: f[K-1] == f[0] exactly (slot K-1 holds slot 0's pulse; the same arithmetic on
     the same data), so a slot loaded from the wrong pulse or not at all shows;
   - ``recompute``: f[k] against the host's emulation (mref.board_multi_norms) of the returned
     waveforms and the K loaded pulses, on boards whose every channel is stored; relative error
     beyond RECOMPUTE_RTOL means the board summed other channels, other samples, or another slot;
   - f[K..9] are reported, not judged (what op 8 leaves there is not documented).

Writes ``hw_refs_<HHMMSS>.json`` (summary) and ``.npz`` (board_vals, check_wfs, loaded wf, indices),
both created exclusively.

    ~/.venvs/vpets_in_vitro/bin/python hw_refs.py --k 4 --channels 16          # synthetic dry run
    ~/.venvs/vpets_in_vitro/bin/python hw_refs.py --k 4 --array                # boards, cold
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import numpy as np

from common import array_io, config as C, mref, runfile, session
from common import vpets as V

N_CAPTURE       = 200                       # pulses captured before the load
N_CHECK         = 100                       # check pulses
PRF_HZ          = 50.0                      # Hz, capture and check rate
RECOMPUTE_RTOL  = 1e-5                      # float32 sums in another order: ~1e-7 relative per add, PLACEHOLDER


def choose_slots(K: int, n: int) -> np.ndarray:
    """Slots 0..K-2 spread over the capture, slot K-1 = slot 0's pulse.

    :param K: slots, >= 2
    :type K: int
    :param n: captured pulses
    :type n: int
    :returns: captured-pulse index per slot, (K,)
    :rtype: ndarray
    """
    if not 2 <= K <= C.MREF_MAX_REFS:
        raise ValueError(f"K must be in 2..{C.MREF_MAX_REFS} (one slot is the duplicate)")
    if n < K - 1:
        raise ValueError(f"{n} captured pulses for {K - 1} distinct slots")
    idx = np.linspace(0, n - 1, K - 1).round().astype(np.int64)
    return np.concatenate([idx, idx[:1]])


def full_boards(channels: array_io.ChannelMap) -> np.ndarray:
    """:param channels: stored channels
    :type channels: ChannelMap
    :returns: boards every channel of which is stored (host recompute is exact only there)
    :rtype: ndarray
    """
    full = array_io.load_channel_map(tx_dead=channels.tx_dead)
    b_all, n_all = np.unique(full.board, return_counts=True)
    b, n = np.unique(channels.board, return_counts=True)
    have = dict(zip(b.tolist(), n.tolist()))
    return np.array([bb for bb, nn in zip(b_all.tolist(), n_all.tolist()) if have.get(bb, 0) == nn], int)


def evaluate(board_vals: np.ndarray, check_wfs: np.ndarray, loaded: np.ndarray, channels: array_io.ChannelMap,
             K: int, recompute_boards: np.ndarray | None = None) -> dict:
    """The three checks of the module docstring.

    :param board_vals: (n, n_boards, 10) float32
    :type board_vals: ndarray
    :param check_wfs: (n, n_ch, ns) int16, the same pulses
    :type check_wfs: ndarray
    :param loaded: (K, n_ch, ns) int16, the captured pulses loaded into the slots
    :type loaded: ndarray
    :param channels: stored channels
    :type channels: ChannelMap
    :param K: slots
    :type K: int
    :param recompute_boards: boards to recompute (None: full_boards; the synthetic boards sum only
        the stored channels, so there every stored board qualifies)
    :type recompute_boards: ndarray or None
    :returns: JSON-able results; "pass" True when every check passed
    :rtype: dict
    """
    bv = np.asarray(board_vals, np.float32)
    exp = np.unique(channels.board)
    fk = bv[:, exp, :K]                                                                  # (n, n_exp, K)
    finite = np.isfinite(fk).all(axis=(1, 2))                                            # (n,)
    dup = np.abs(fk[..., K - 1].astype(np.float64) - fk[..., 0])                         # (n, n_exp)
    out = {"n_pulses": int(len(bv)), "K": int(K), "expected_boards": exp.tolist(),
           "finite_fraction": float(finite.mean()) if len(bv) else 0.0,
           "duplicate_max_abs": float(np.nanmax(dup)) if dup.size else None,
           "tail_f_max_abs": float(np.nanmax(np.abs(bv[:, exp, K:]))) if K < bv.shape[2] and len(bv) else None}
    fb = np.intersect1d(full_boards(channels) if recompute_boards is None else recompute_boards, exp)
    if len(check_wfs) == len(bv) and fb.size:
        host = mref.board_multi_norms(check_wfs, loaded, channels, n_boards=bv.shape[1])  # (n, n_boards, 10)
        a, h = bv[:, fb, :K].astype(np.float64), host[:, fb, :K].astype(np.float64)
        rel = np.abs(a - h) / np.maximum(np.abs(h), 1.0)                                  # (n, n_fb, K)
        out.update(recompute_boards=fb.tolist(), recompute_rel_max=float(np.nanmax(rel)),
                   recompute_bad_boards=fb[np.nanmax(rel, axis=(0, 2)) > RECOMPUTE_RTOL].tolist())
        d_host = np.stack([V.sq_distance(check_wfs, loaded[k]) for k in range(K)], 1)     # (n, K) counts^2
        d_brd = mref.mref_distances(bv, K, exp)
        out["distance_rel_max_all_channels"] = float(np.nanmax(np.abs(d_brd - d_host) / np.maximum(d_host, 1.0)))
    else:
        out.update(recompute_boards=[], recompute_rel_max=None, recompute_bad_boards=[])
    out["pass"] = bool(out["finite_fraction"] == 1.0 and out["duplicate_max_abs"] == 0.0
                       and out["recompute_rel_max"] is not None and not out["recompute_bad_boards"])
    return out


def _paths(out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, "hw_refs_" + datetime.datetime.now().strftime("%H%M%S"))
    k = 0
    while os.path.exists(stem + (f"_{k}" if k else "") + ".json") or os.path.exists(stem + (f"_{k}" if k else "") + ".npz"):
        k += 1
    s = stem + (f"_{k}" if k else "")
    return s + ".json", s + ".npz"


def main(argv: list[str] | None = None, ask=input) -> str:
    """Run the check; returns the json path.

    :param argv: command line
    :type argv: list of str or None
    :param ask: input-like function (ENABLE prompt)
    :type ask: callable
    :returns: summary path
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=int, default=4, help="slots incl. the duplicate (2..10)")
    ap.add_argument("--n-capture", type=int, default=N_CAPTURE)
    ap.add_argument("--n-check", type=int, default=N_CHECK)
    ap.add_argument("--prf", type=float, default=PRF_HZ)
    ap.add_argument("--array", action="store_true", help="the real array (else synthetic)")
    ap.add_argument("--power-supply", action="store_true", help="HV supply on during the two segments")
    ap.add_argument("--ps-voltage", type=float, default=None)
    ap.add_argument("--ps-current", type=float, default=None)
    ap.add_argument("--channels", type=int, default=None, help="synthetic: stored channels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    if a.power_supply and not (a.array and a.ps_voltage is not None and a.ps_current is not None):
        ap.error("--power-supply needs --array, --ps-voltage and --ps-current")
    K = a.k
    supply_off_confirmed = False
    choose_slots(K, a.n_capture)
    ev = array_io.interrogation_event()
    if a.array:
        if not a.power_supply:
            session.confirm_supply_off(ask)
            supply_off_confirmed = True
        session.claim_real_device_run("hw_refs")
        channels = array_io.load_channel_map()
        src = array_io.TransducerSource(channels, a.power_supply, a.ps_voltage, a.ps_current)
    else:
        channels = array_io.load_channel_map(max_channels=a.channels)
        src = array_io.SyntheticSource(channels, pose_at=lambda t: (np.zeros((len(t), 3)),
                                                                     np.repeat(np.eye(3)[None], len(t), 0)),
                                       seed=a.seed)
    err = session.out_dir_error(a.out_dir)
    if err:
        ap.error(err)
    js, npz = _paths(a.out_dir or runfile.day_dir(C.SAVE_DIR))
    print(f"[out] {os.path.dirname(os.path.abspath(js))}", flush=True)
    loaded: dict = {}

    def chooser(wfs: np.ndarray, board_t: np.ndarray) -> dict:
        idx = choose_slots(K, len(wfs))
        loaded["wf"] = np.array(wfs[idx], np.int16)
        return {"indices": idx, "n_captured": int(len(wfs))}

    guard = None
    summary: dict = {"script": "hw_refs.py", "array": bool(a.array), "power_supply": bool(a.power_supply),
                     "ps_voltage": a.ps_voltage, "ps_current": a.ps_current,
                     "supply_off_confirmed": supply_off_confirmed, "K": K, "n_capture": a.n_capture,
                     "n_check": a.n_check, "prf_hz": a.prf, "aborted": None,
                     "out_dir": os.path.dirname(os.path.abspath(js))}
    try:
        summary["connect"] = src.connect()
        guard = session.SigintGuard(on_hard_exit=src.hv_off).install()          # after: Transducer() replaces SIGINT
        src.ref_chooser = chooser
        src.prepare("hwref_cap", [ev], a.prf, a.n_capture, kind="mref_ref")
        if a.power_supply:
            session.require_word(ask, "Supply output on for the capture and the check segments.", C.ENABLE_WORD)
        poll = guard.check
        src.hv_on()
        try:
            cap = src.run_segment("hwref_cap", poll)
        finally:
            src.hv_off()
        src.prepare("hwref_check", [ev], a.prf, a.n_check, kind="mref_check")
        src.hv_on()
        try:
            chk = src.run_segment("hwref_check", poll)
        finally:
            src.hv_off()
        info = cap.live["mref_reference"]
        bv, wfs = chk.live["board_vals"], chk.live.get("check_wfs", np.zeros((0,)))
        summary["indices"] = np.asarray(info["indices"]).tolist()
        summary["checks"] = evaluate(bv, wfs, loaded["wf"], channels, K,
                                     None if src.real else np.unique(channels.board))
        host_t = chk.live["host_t"]
        summary["check_rate_hz"] = float((len(host_t) - 1) / (host_t[-1] - host_t[0])) if len(host_t) > 1 else None
        runfile.write_linked(npz, lambda f: np.savez(
            f, board_vals=bv, check_wfs=wfs, loaded_wf=loaded["wf"], indices=np.asarray(info["indices"]),
            host_t=host_t, element=channels.element), binary=True)
        summary["npz"] = npz
    except BaseException as exc:
        summary["aborted"] = repr(exc)
        raise
    finally:
        src.hv_off()
        try:
            runfile.write_linked(js, lambda f: json.dump(summary, f, indent=1, default=str))
        finally:
            if guard is not None:
                guard.restore()
            src.close()
    print(json.dumps(summary.get("checks", summary), indent=1, default=str))
    print(f"[hw_refs] {js}")
    return js


if __name__ == "__main__":
    main(sys.argv[1:])
