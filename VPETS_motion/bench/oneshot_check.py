"""COLD bench check: do the boards clear FIRE after a sync built with ``clear_user_flag_after``?

The treatment's fire sync clears FIRE on each board right after the pulse (funcs/treat.py
docstring), so a frame released without a new FIRE idles instead of firing an uncounted pulse. The host's
sukesChip can build the field; an older board client takes the same message and ignores it, and
nothing reads a user flag back. This program reads it through branches: every result header carries
the host_data_ops tag of the sync that produced it, per board::

    sync "arm"     receive only, tag ARM          host's resume sets FIRE = 1
    if FIRE        receive, tag CTRL_SET          host's resume sets FIRE = 1 again
    else           receive, tag CTRL_UNSET        (the set never landed: inconclusive)
    sync "clear"   nothing, clear_user_flag_after = FIRE
    if FIRE        receive, tag SET               the client ignored the clear
    else           receive, tag CLEARED           the boards cleared FIRE
                   host's resume sets FIRE = 0

Confirmed only if every expected board read CTRL_SET and CLEARED in every iteration. No fireAt
anywhere: nothing transmits. Writes ``oneshot_<HHMMSS>.json`` (exclusive) in the day's folder; a
HOT treatment requires today's confirmed record for the same boards and sukesChip commit
(funcs/session.py oneshot_confirmed_today).

    ~/.venvs/vpets_in_vitro/bin/python bench/oneshot_check.py
"""

import datetime
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_motion as R
from funcs import runfile
from funcs.session import setup
from funcs.treat import FIRE_FLAG, Stamp

N_ITER      = 20                                  # iterations; every one must read CLEARED
GUARD_S     = 1e-3                                # s, after the receive window, per sync
TAGS        = {"arm": 7, "ctrl_set": 8, "ctrl_unset": 9, "set": 10, "cleared": 11}   # host_data_ops tags


class ProbeController:
    """FIRE = 1 after an arm or control result, 0 after a probe result; every board's tag kept."""

    def __init__(self) -> None:
        self.ops: list = []

    def on_frame(self, host_t, pls_n, board_vals, stamps, ops) -> Stamp:
        ops = np.asarray(ops, np.int64)
        self.ops.append(ops)
        probe = set(ops[ops >= 0].tolist()) & {TAGS["set"], TAGS["cleared"]}
        return Stamp(FIRE_FLAG, 0 if probe else 1)

    def stop_stamp(self) -> Stamp:
        return Stamp(FIRE_FLAG, 0)


def build_probe(t, name: str, ev) -> None:
    """The probe loop above: receive-only syncs with the treatment frame's data ops, no transmit."""
    from histotripsy.utils.clientObjects.constants import USER_FLAG_DEMO_BASE
    fire_raw = USER_FLAG_DEMO_BASE + FIRE_FLAG
    slot_s = (ev.rx_start_us + ev.rx_duration_us) * 1e-6 + GUARD_S

    def acq(blk, sname: str, tag: int) -> None:
        with blk.beginSyncCmd(name=f"{name}__{sname}", allow_bg_rcv_ops=0) as s:
            s.at_usec(ev.rx_start_us)
            s.beginDataAcq(duration=ev.rx_duration_us * 1e-6, sampling_freq=ev.fs_hz, gain=ev.gain_db, transfer_data="now",
                           ch_data_ops=[3], board_data_ops=[8], return_data_type="ch_vals,board_val", host_data_ops=tag)
            s.at_sec(slot_s)

    with t.startLoop(name=name, endVal=N_ITER) as lp:
        acq(lp, "arm", TAGS["arm"])
        with lp.beginIf(name=f"{name}_if_ctrl", conds=t.condUserFlagIsSet(flag_num=fire_raw)) as br:
            acq(br, "ctrl_set", TAGS["ctrl_set"])
        with lp.beginElse(name=f"{name}_else_ctrl") as br:
            acq(br, "ctrl_unset", TAGS["ctrl_unset"])
        with lp.beginSyncCmd(name=f"{name}__clear", allow_bg_rcv_ops=0, clear_user_flag_after=fire_raw) as s:
            s.at_sec(slot_s)
        with lp.beginIf(name=f"{name}_if_probe", conds=t.condUserFlagIsSet(flag_num=fire_raw)) as br:
            acq(br, "set", TAGS["set"])
        with lp.beginElse(name=f"{name}_else_probe") as br:
            acq(br, "cleared", TAGS["cleared"])


def classify(ops: list, expected: np.ndarray) -> dict:
    """:param ops: per result, per board tag (-1 = no header)
    :type ops: list of ndarray
    :param expected: boards that must answer
    :type expected: ndarray
    :returns: verdict ("confirmed", "not_supported", "inconclusive"), confirmed, reasons, counts
    :rtype: dict
    """
    A = np.stack(ops)[:, expected] if ops else np.zeros((0, len(expected)), np.int64)     # (n_results, n_boards)
    reasons = []
    if len(A) != 3 * N_ITER:
        reasons.append(f"{len(A)} results, expected {3 * N_ITER}")
    if (A < 0).any():
        reasons.append(f"boards {sorted(set(expected[(A < 0).any(axis=0)].tolist()))} missed a result")
    counts = {k: int((A == v).any(axis=1).sum()) for k, v in TAGS.items()}
    if (A == TAGS["set"]).any():
        verdict = "not_supported"
    elif reasons or counts["cleared"] != N_ITER or counts["ctrl_set"] != N_ITER:
        verdict = "inconclusive"
    else:
        verdict = "confirmed"
    return {"verdict": verdict, "confirmed": verdict == "confirmed", "reasons": reasons, "counts": counts}


if __name__ == "__main__":
    s = setup(mode="COLD", site=R.SITE, save_root=R.SAVE_ROOT, calibration_path=None, robot_host=None, use_array=True,
              ps_voltage_v=R.PS_VOLTAGE_V, ps_current_a=R.PS_CURRENT_A, supply_v_max_v=R.SUPPLY_V_MAX_V,
              supply_a_max_a=R.SUPPLY_A_MAX_A, allow_high_ct=False, boards=R.BOARDS, adc_gain_db=R.ADC_GAIN_DB,
              var_atten_rest_lvl=R.VAR_ATTEN_REST_LVL)
    expected = np.array(sorted(set(int(b) for b in s.channels["board"])))
    rec = {"date": datetime.date.today().isoformat(), "boards": expected.tolist(), "n_iter": N_ITER, "tags": TAGS,
           "sukesChip_commit": runfile.git_info(runfile._repo_of("histotripsy"))["commit"], "confirmed": False,
           "verdict": "did not finish"}
    path = runfile.new_path(s.save_dir, "oneshot", ".json")

    def finish(aborted: bool, reason: str) -> None:
        """Write the record once; also run by Session.close at any exit (a Qt-slot sys.exit included)."""
        s.finish_run = None
        if aborted:
            rec.update(aborted=reason, confirmed=False, verdict="aborted")
        runfile.save_json(rec, path)
        print(f"[oneshot] {rec['verdict']}: {rec.get('reasons') or rec.get('counts')} -> {path}", flush=True)

    s.finish_run = finish
    try:
        name = s.name("oneshot")
        build_probe(s.t, name, R.PLAN.interrogation)
        ctrl = ProbeController()
        s.rec.reset(controller=ctrl)
        s.t.setUserFlag(FIRE_FLAG, 0, is_demo_flag=True)
        s.run_command(name, timeout_s=60.0)
        rec.update(classify(ctrl.ops, expected), ops=[o.tolist() for o in ctrl.ops],
                   controller_errors=s.rec.controller_errors)
        finish(False, "")
    except BaseException as exc:
        if s.finish_run is not None:
            finish(True, f"{type(exc).__name__}: {exc}")
        s.close(repr(exc))
        raise
    s.close()
