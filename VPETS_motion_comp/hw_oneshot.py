"""Checkout: do the BOARDS clear FIRE after a ``clear_user_flag_after`` sync? (cold; gates cavitation)

mref.one_shot_supported() checks only the host's sukesChip. An older client takes the same build
message and ignores the field (it rides BEGINSyncCmdMsg_t.u32[0], SC client
control_struct_generators.h:840), and sukesChip has no client version query or user-flag
read-back. This probe reads the flag back through the program itself: each data-processing
result header carries the host_data_ops tag of the sync that produced it (SC client
program_execution_handler.h:2172, :2204), per board, so a branch taken on a flag is visible.

One iteration (N_ITER of them), FIRE = demo flag C.MREF_FIRE_FLAG, the flag the treatment uses::

    sync "arm"     receive only, tag ARM          host's resume sets FIRE = 1
    if FIRE        sync, receive, tag CTRL_SET    host's resume sets FIRE = 1 again
    else           sync, receive, tag CTRL_UNSET  (the set never landed: inconclusive)
    sync "clear"   no receive, clear_user_flag_after = FIRE
    if FIRE        sync, receive, tag SET         old client: the clear was ignored
    else           sync, receive, tag CLEARED     the boards cleared FIRE
                   host's resume sets FIRE = 0

Between the clearing sync and the second ``if`` no host message is due (the clearing sync
receives nothing, so nothing holds for a resume), so the only writer of FIRE there is the
clear itself. Confirmed only if, on every expected board and every iteration, the control read
FIRE set and the probe read it cleared. Any board reading SET is "not_supported"; a control
reading UNSET, a missing board, or a short result count is "inconclusive".

Never transmits: no fireAt anywhere in the program (build_probe_program asserts it), no supply
connection (there is no --power-supply), and the operator types that the supply output is off.

What it cannot rule out: a client redeployed after the probe (hence the same-day, same-boards,
same-host-sukesChip check in probe_status); which array answered (ICH and liver share board IPs,
treatment_script CLAUDE.md 2.3); a late replay making a supporting client read SET (a false
"not_supported", the safe side).

Writes ``hw_oneshot_<HHMMSS>.json`` (created exclusively, temp then link), also when the process
exits from inside the Transducer (runfile.ExitRecord; ``aborted`` set, no ``confirmed``). treat.py
refuses a cavitating run on the array unless probe_status finds a confirmed record.

    ~/.venvs/vpets_in_vitro/bin/python hw_oneshot.py --out-dir /abs/dir                    # emulated boards
    ~/.venvs/vpets_in_vitro/bin/python hw_oneshot.py --array --out-dir /abs/checkout/03Dec26  # boards, cold
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import sys
import time
from typing import Callable

import numpy as np

from common import array_io, config as C, mref, runfile, session

N_ITER          = 20                                  # iterations; every one must read CLEARED
RUN_TIMEOUT_S   = 60.0                                # s, executeCommand -> completed, else abort
PROBE_GUARD_S   = 1e-3                                # s, added to the receive end for each sync slot
RECORD_GLOB     = "hw_oneshot_*.json"

TAGS = {"arm": C.PROBE_HOST_OP_ARM, "ctrl_set": C.PROBE_HOST_OP_CTRL_SET, "ctrl_unset": C.PROBE_HOST_OP_CTRL_UNSET,
        "set": C.PROBE_HOST_OP_SET, "cleared": C.PROBE_HOST_OP_CLEARED}


def probe_slot_s(ev: array_io.EventSpec) -> float:
    """:param ev: the interrogation event (its receive window is reused, its transmit is not)
    :type ev: array_io.EventSpec
    :returns: each sync's duration, s
    :rtype: float
    """
    return ev.rx_start_s + ev.rx_duration_s + PROBE_GUARD_S


def build_probe_program(t, name: str, n_iter: int = N_ITER, ev: array_io.EventSpec | None = None) -> None:
    """The probe loop (module docstring). Receive-only acquisitions with the treatment frame's
    data ops; no transmit command is emitted.

    :param t: connected Transducer (or fire_clouds.DryTransducer)
    :type t: histotripsy Transducer
    :param name: loop name
    :type name: str
    :param n_iter: iterations
    :type n_iter: int
    :param ev: receive window source (None: array_io.interrogation_event())
    :type ev: array_io.EventSpec or None
    :rtype: None
    """
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    ev = ev or array_io.interrogation_event()
    fire_raw = USER_FLAG_DEMO_BASE + C.MREF_FIRE_FLAG
    slot = probe_slot_s(ev)

    def acq(blk, sname: str, tag: int) -> None:
        with blk.beginSyncCmd(name=f"{name}__{sname}", allow_bg_rcv_ops=0) as s:
            s.at_usec(ev.rx_start_s * 1e6)
            s.beginDataAcq(duration=ev.rx_duration_s, sampling_freq=ev.fs_hz, gain=ev.gain_db, transfer_data="now",
                           ch_data_ops=list(C.MREF_CH_OPS), board_data_ops=list(C.MREF_BOARD_OPS),
                           return_data_type="ch_vals,board_val", host_data_ops=int(tag))
            s.at_sec(slot)

    with t.startLoop(name=name, endVal=int(n_iter)) as lp:
        acq(lp, "arm", TAGS["arm"])
        with lp.beginIf(name=f"{name}_if_ctrl", conds=t.condUserFlagIsSet(flag_num=fire_raw)) as br:
            acq(br, "ctrl_set", TAGS["ctrl_set"])
        with lp.beginElse(name=f"{name}_else_ctrl") as br:
            acq(br, "ctrl_unset", TAGS["ctrl_unset"])
        with lp.beginSyncCmd(name=f"{name}__clear", allow_bg_rcv_ops=0, clear_user_flag_after=fire_raw) as s:
            s.at_sec(slot)
        with lp.beginIf(name=f"{name}_if_probe", conds=t.condUserFlagIsSet(flag_num=fire_raw)) as br:
            acq(br, "set", TAGS["set"])
        with lp.beginElse(name=f"{name}_else_probe") as br:
            acq(br, "cleared", TAGS["cleared"])
    calls = getattr(t, "calls", None)
    if calls is not None:
        assert not any(c[1] == "fireAt" for c in calls), "the one-shot probe must not transmit"


class ProbeController:
    """Host side: stamps FIRE on each result's resume and keeps every board's tag.

    :param expected_boards: boards that must answer every result
    :type expected_boards: ndarray
    """

    def __init__(self, expected_boards: np.ndarray) -> None:
        self.expected = np.asarray(expected_boards, int)
        self.ops: list[np.ndarray] = []
        self.host_t: list[float] = []

    def on_result(self, host_t: float, pls_n: int, board_vals: np.ndarray, ops: np.ndarray) -> mref.Stamp:
        """:param host_t: arrival, perf_counter s
        :type host_t: float
        :param pls_n: host pulse counter
        :type pls_n: int
        :param board_vals: per-board f[] (unused)
        :type board_vals: ndarray
        :param ops: per-board header host_data_ops, (n_boards,), -1 = no header
        :type ops: ndarray
        :returns: FIRE = 1 after an arm or control result, 0 after a probe result
        :rtype: mref.Stamp
        """
        ops = np.asarray(ops, np.int64)
        self.ops.append(ops)
        self.host_t.append(float(host_t))
        seen = set(ops[ops >= 0].tolist())
        probe = seen & {TAGS["set"], TAGS["cleared"]}
        return mref.Stamp(C.MREF_FIRE_FLAG, 0 if probe else 1)

    def on_frame(self, host_t: float, pls_n: int, board_vals: np.ndarray) -> mref.Stamp:
        raise RuntimeError("the probe needs each board's host_data_ops (Recorder on_result)")


def classify(ops: list[np.ndarray], expected_boards: np.ndarray, n_iter: int) -> dict:
    """Verdict from every result's per-board tags (module docstring).

    :param ops: per result, (n_boards,) host_data_ops, -1 = no header
    :type ops: list of ndarray
    :param expected_boards: boards that must answer
    :type expected_boards: ndarray
    :param n_iter: iterations run
    :type n_iter: int
    :returns: {"verdict": "confirmed" | "not_supported" | "inconclusive", "confirmed", "reasons",
        "counts" {tag name: results}, "boards_set" (boards that read SET)}
    :rtype: dict
    """
    ex = np.asarray(expected_boards, int)
    names = {v: k for k, v in TAGS.items()}
    A = np.stack(ops)[:, ex] if ops else np.zeros((0, len(ex)), np.int64)              # (n_results, n_expected)
    reasons = []
    if len(A) != 3 * int(n_iter):
        reasons.append(f"{len(A)} results, expected {3 * int(n_iter)}")
    if (A < 0).any():
        reasons.append(f"boards {sorted(set(ex[(A < 0).any(axis=0)].tolist()))} missed a result")
    unknown = sorted(set(A[A >= 0].tolist()) - set(TAGS.values()))
    if unknown:
        reasons.append(f"unexpected tags {unknown}")
    if (A == TAGS["ctrl_unset"]).any():
        reasons.append("a control read FIRE clear: the resume never set it")
    boards_set = sorted(set(ex[(A == TAGS["set"]).any(axis=0)].tolist()))
    counts = {names[v]: int((A == v).any(axis=1).sum()) for v in TAGS.values()}
    if boards_set:
        verdict = "not_supported"
    elif reasons or counts["cleared"] != int(n_iter) or counts["ctrl_set"] != int(n_iter):
        verdict = "inconclusive"
    else:
        verdict = "confirmed"
    return {"verdict": verdict, "confirmed": verdict == "confirmed", "reasons": reasons, "counts": counts,
            "boards_set": boards_set}


def emulate(ctrl: ProbeController, n_boards: int, n_iter: int, clears: bool | list = True,
            sets_on_resume: bool = True) -> None:
    """Board-side emulation of the probe program for dry runs and tests: FIRE level per board,
    the resume's stamp applied to every board, the clear honoured where ``clears``.

    :param ctrl: host controller
    :type ctrl: ProbeController
    :param n_boards: boards
    :type n_boards: int
    :param n_iter: iterations
    :type n_iter: int
    :param clears: the client honours clear_user_flag_after (one bool, or one per board)
    :type clears: bool or list of bool
    :param sets_on_resume: the resume's user flag reaches the boards
    :type sets_on_resume: bool
    :rtype: None
    """
    clr = np.broadcast_to(np.asarray(clears, bool), (n_boards,))
    fire = np.zeros(n_boards, bool)

    def result(tag_per_board: np.ndarray) -> None:
        st = ctrl.on_result(time.perf_counter(), 0, np.zeros((n_boards, array_io.N_DPROC_F), np.float32),
                            tag_per_board)
        if sets_on_resume:
            fire[:] = bool(st.value)

    for _ in range(int(n_iter)):
        result(np.full(n_boards, TAGS["arm"]))
        result(np.where(fire, TAGS["ctrl_set"], TAGS["ctrl_unset"]))
        fire[clr] = False
        result(np.where(fire, TAGS["set"], TAGS["cleared"]))


def run_array(src, name: str, ctrl: ProbeController, n_iter: int, poll: Callable[[], None]) -> None:
    """Build, start and pump the probe on the real (cold) array.

    :param src: connected array_io.TransducerSource without the supply
    :type src: array_io.TransducerSource
    :param name: loop name
    :type name: str
    :param ctrl: host controller (handed to the recorder)
    :type ctrl: ProbeController
    :param n_iter: iterations
    :type n_iter: int
    :param poll: called every pump (raise to abort)
    :type poll: callable
    :rtype: None
    """
    if getattr(src, "use_ps", False):
        raise RuntimeError("the one-shot probe never uses the supply")
    t = src.t
    build_probe_program(t, name, n_iter)
    src.rec.reset([], controller=ctrl)
    t.setUserFlag(C.MREF_FIRE_FLAG, 0, is_demo_flag=True)
    t0 = time.perf_counter()
    try:
        t.executeCommand(name, return_now=1)
        while True:
            poll()
            t.pumpEvents(0)
            if t.completed:
                break
            if getattr(t, "deleted", False):
                raise RuntimeError("Transducer tore itself down (see its report)")
            if time.perf_counter() - t0 > RUN_TIMEOUT_S:
                raise TimeoutError(f"{name}: not complete after {RUN_TIMEOUT_S:.0f} s")
            time.sleep(0.0005)
    except BaseException:
        src.abort()
        raise
    if src.rec.controller_errors:
        raise RuntimeError(f"probe controller errors: {src.rec.controller_errors}")


def _today() -> str:
    return datetime.date.today().isoformat()


def probe_status(search_dirs: list[str], boards: np.ndarray, path: str | None = None) -> dict:
    """The newest probe record that can vouch for this run's boards: real array, today (local
    date), the same board list and the same imported sukesChip commit.

    :param search_dirs: folders searched for RECORD_GLOB (ignored when ``path`` is given)
    :type search_dirs: list of str
    :param boards: this run's boards (config.BOARDS)
    :type boards: ndarray
    :param path: a record to use instead of searching
    :type path: str or None
    :returns: {"confirmed": bool, "path": str or None, "reason": str}
    :rtype: dict
    """
    paths = [path] if path else sorted((p for d in search_dirs for p in glob.glob(os.path.join(d, RECORD_GLOB))),
                                       key=os.path.getmtime, reverse=True)
    if not paths:
        return {"confirmed": False, "path": None, "reason": f"no {RECORD_GLOB} in {search_dirs}"}
    p = paths[0]
    with open(p) as f:
        rec = json.load(f)
    want = runfile.histotripsy_git()
    checks = [(rec.get("array") is True, "the probe ran on emulated boards"),
              (rec.get("date") == _today(), f"the probe is from {rec.get('date')}, not today"),
              (list(rec.get("boards", [])) == [int(b) for b in np.asarray(boards).ravel()], "other boards"),
              ((rec.get("sukesChip") or {}).get("commit") == want.get("commit"), "another host sukesChip commit"),
              (rec.get("confirmed") is True, f"verdict {rec.get('verdict')!r}")]
    bad = [msg for ok, msg in checks if not ok]
    return {"confirmed": not bad, "path": os.path.abspath(p), "reason": "; ".join(bad) or "confirmed"}


def _out_path(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, "hw_oneshot_" + datetime.datetime.now().strftime("%H%M%S"))
    p, k = stem + ".json", 1
    while os.path.exists(p):
        p, k = f"{stem}_{k}.json", k + 1
    return p


def main(argv: list[str] | None = None, ask: Callable[[str], str] = input, src=None) -> str:
    """Run the probe; returns the record path.

    :param argv: command line
    :type argv: list of str or None
    :param ask: input-like function (the supply-off prompt)
    :type ask: callable
    :param src: a connected-on-demand source to use instead of building one (tests)
    :type src: object or None
    :returns: record path
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--array", action="store_true", help="the real boards (cold; there is no --power-supply)")
    ap.add_argument("--emulate", choices=("clears", "ignores-clear"), default="clears",
                    help="without --array: how the emulated client behaves")
    ap.add_argument("--n-iter", type=int, default=N_ITER)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    err = session.out_dir_error(a.out_dir)
    if err:
        ap.error(err)
    if a.n_iter < 1:
        ap.error("--n-iter must be >= 1")
    out = _out_path(a.out_dir or runfile.day_dir(C.SAVE_DIR))
    print(f"[out] {os.path.dirname(out)}", flush=True)
    boards = np.asarray(C.BOARDS).ravel()
    rec: dict = {"script": "hw_oneshot.py", "array": bool(a.array), "date": _today(),
                 "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 "boards": [int(b) for b in boards], "n_iter": int(a.n_iter), "flag": C.MREF_FIRE_FLAG,
                 "tags": TAGS, "sukesChip": runfile.histotripsy_git(), "host_one_shot": mref.one_shot_supported(),
                 "out_dir": os.path.dirname(out), "supply_off_confirmed": False, "aborted": None}
    record = runfile.ExitRecord(out, rec)
    guard = None
    try:
        if a.array:
            if not rec["host_one_shot"]:
                raise RuntimeError("the imported sukesChip cannot build clear_user_flag_after; nothing to probe")
            session.confirm_supply_off(ask)
            rec["supply_off_confirmed"] = True
            if src is None:
                session.claim_real_device_run("hw_oneshot")
                src = array_io.TransducerSource(array_io.load_channel_map(), False, None, None)
            rec["connect"] = src.connect()
            guard = session.SigintGuard().install()                                  # after: Transducer() replaces SIGINT
            ctrl = ProbeController(np.unique(src.channels.board))                    # boards that store channels
            run_array(src, "oneshot_probe", ctrl, a.n_iter, guard.check)
        else:
            ctrl = ProbeController(np.unique(array_io.load_channel_map().board))
            emulate(ctrl, len(boards), a.n_iter, clears=a.emulate == "clears")
            rec["emulated"] = a.emulate
        rec.update(classify(ctrl.ops, ctrl.expected, a.n_iter))
        rec["ops"] = [o.tolist() for o in ctrl.ops]
    except BaseException as exc:
        rec["aborted"] = repr(exc)
        rec["confirmed"], rec["verdict"] = False, "aborted"
        raise
    finally:
        try:
            record.write()
        finally:
            if guard is not None:
                guard.restore()
            if src is not None:
                src.close()
    print(f"[hw_oneshot] {rec['verdict']}: {rec.get('reasons') or rec.get('counts')} -> {out}", flush=True)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
