"""COLD bench rehearsal: the treatment command tree firing every frame while the host steps the
steering partition on a timer, and each board's steering readback saying which table row it fired.

It is funcs/treat.py ``build_treatment`` unchanged (interrogation with board stamps, the hold for the
host's resume, ``if FIRE and RUN`` fire with the one-shot clear, else idle), plus a 2-sample
receive on one element per board inside the fire sync. That record's preamble carries the table row
the board steered from (loop counter + partition offset, client program_execution_handler.h:1144),
and comes back after the loop. Every frame fires, so a board's j-th record is fired frame j; the
report says, per board, how many records fired row ``partition x N + location`` as the host
stamped it, and per frame whether a majority of boards did. Boards with dead receivers return no
row (liver boards 7 and 17 on 2026-12-05): listed, not counted against the majority.

No arm, no references (the distances are logged, not used). Partition k = the cube shifted by
k x STEP_MM; the charge-time check runs as for a treatment. The supply is never connected (COLD).
Writes ``partition_rehearsal_<HHMMSS>.json`` (exclusive) in the day's folder.

    ~/.venvs/vpets_in_vitro/bin/python bench/partition_rehearsal.py
"""

import dataclasses
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_motion as R
from funcs import runfile
from funcs import steering as ST
from funcs import treat as T
from funcs.session import setup

N_PARTITIONS        = 8                           # partitions stepped through
STEP_MM             = (0.125, 0.125, 0.0)         # mm, partition k = cube + k x this
FRAMES_PER_PART     = 50                          # frames each partition stays active (0.5 s at 100 Hz)
N_CYCLES            = 3                           # cycles through the partitions
P_REHEARSAL_MPA     = R.P_TREAT_MPA               # MPa, as the treatment (cold: nothing transmits)


class TimerController:
    """FIRE = 1 at partition (f // FRAMES_PER_PART) mod K for n_frames frames, then RUN = 0. Stamps
    checked as in the treatment; a mismatch is recorded, not a stop (the rehearsal wants the count)."""

    def __init__(self, n_locs: int, n_frames: int, expected: np.ndarray) -> None:
        self.n_locs, self.n_frames, self.expected = n_locs, n_frames, expected
        self.rows: list = []
        self.faults: list = []
        self.stopped = False

    def stop_stamp(self) -> T.Stamp:
        return T.STOP

    def on_frame(self, host_t, pls_n, board_vals, stamps, ops) -> T.Stamp:
        f = len(self.rows)
        idx, cnt = np.asarray(stamps[0]), np.asarray(stamps[1])
        e = self.expected[cnt[self.expected] >= 0]
        ok = bool(e.size) and bool(np.all(idx[e] == f % self.n_locs) and np.all(cnt[e] == f + 1))
        if not ok:
            self.faults.append(f"frame {f}: stamps {idx[e].tolist()[:4]} / {cnt[e].tolist()[:4]}")
        fire = f < self.n_frames
        part = (f // FRAMES_PER_PART) % N_PARTITIONS if fire else -1
        self.rows.append((host_t, f, f % self.n_locs, part, fire, ok))
        if fire:
            return T.Stamp(T.FIRE_FLAG, 1, part)
        if not self.stopped:
            self.stopped = True
            return T.STOP
        return T.Stamp(T.FIRE_FLAG, 0)


def readback_report(pages: list, elements: np.ndarray, boards: np.ndarray, rows: list, n_locs: int) -> dict:
    """Each board's records against the rows the host stamped, in firing order.

    :param pages: Recorder bulk pages (steering_idx, reclen per record and element)
    :type pages: list of dict
    :param elements: readback elements, one per board
    :type elements: ndarray
    :param boards: their boards
    :type boards: ndarray
    :param rows: controller rows (host_t, frame, loc, partition, fire, stamp_ok)
    :type rows: list
    :param n_locs: N
    :type n_locs: int
    :returns: per board {records, matched, first_mismatch}, frames with a majority, boards with no row
    :rtype: dict
    """
    want = np.array([r[3] * n_locs + r[2] for r in rows if r[4]], np.int64)                # (n_fired,) table rows
    if not pages:
        return {"verdict": "no readback page", "fired": int(len(want))}
    sidx = np.concatenate([p["steering_idx"] for p in pages])                              # (n_rec, n_el)
    rl = np.concatenate([p["reclen"] for p in pages])
    per, votes = {}, np.zeros(len(want), int)
    for j, b in enumerate(boards):
        got = sidx[rl[:, j] > 0, j]
        n = min(len(got), len(want))
        hit = got[:n] == want[:n]
        votes[:n] += hit
        per[int(b)] = {"records": int(len(got)), "matched": int(hit.sum()),
                       "first_mismatch": int(np.flatnonzero(~hit)[0]) if (~hit).any() else None}
    live = [b for b, v in per.items() if v["records"] > 0]
    maj = int((votes > len(live) / 2).sum())
    return {"verdict": f"{maj} of {len(want)} fired frames: majority of {len(live)} boards at the stamped row; "
                       f"boards with no records {sorted(set(per) - set(live))}",
            "fired": int(len(want)), "majority_frames": maj, "boards": per}


if __name__ == "__main__":
    s = setup(mode="COLD", site=R.SITE, save_root=R.SAVE_ROOT, calibration_path=None, robot_host=None, use_array=True,
              ps_voltage_v=R.PS_VOLTAGE_V, ps_current_a=R.PS_CURRENT_A, supply_v_max_v=R.SUPPLY_V_MAX_V,
              supply_a_max_a=R.SUPPLY_A_MAX_A, allow_high_ct=R.ALLOW_HIGH_CT, boards=R.BOARDS,
              adc_gain_db=R.ADC_GAIN_DB, var_atten_rest_lvl=R.VAR_ATTEN_REST_LVL)
    ch = s.channels
    boards = np.unique(ch["board"])
    elements = np.array([ch["element"][np.flatnonzero(ch["board"] == b)[0]] for b in boards])
    rec = {"partitions": N_PARTITIONS, "step_mm": STEP_MM, "frames_per_partition": FRAMES_PER_PART,
           "cycles": N_CYCLES, "pressure_mpa": P_REHEARSAL_MPA, "verdict": "did not finish"}
    path = runfile.new_path(s.save_dir, "partition_rehearsal", ".json")

    def finish(aborted: bool, reason: str) -> None:
        """Write the record once; also run by Session.close at any exit."""
        s.finish_run = None
        if aborted:
            rec.update(aborted=reason, verdict="aborted")
        runfile.save_json(rec, path)
        print(f"[rehearsal] {rec['verdict']} -> {path}", flush=True)

    s.finish_run = finish
    try:
        cube = ST.cube_locs(R.CUBE_MM, R.CLOUD_MM, R.OVERLAP, R.CUBE_SEED)
        targets = np.arange(N_PARTITIONS)[:, None] * np.asarray(STEP_MM)[None] * 1e-3      # (K, 3) m
        lay = ST.partition_layout(targets, cube, R.MAX_STEER_MM)
        plan = dataclasses.replace(R.PLAN, pressure_mpa=P_REHEARSAL_MPA)
        rec["treat_ct"] = T.check_charge_times(s, lay, plan)
        fb = T.frame_budget(plan)
        n_frames = N_PARTITIONS * FRAMES_PER_PART * N_CYCLES
        ST.upload(s.t, lay)
        name = s.name("rehearsal")
        T.build_treatment(s.t, name, plan.interrogation, lay.n_locs, fb, P_REHEARSAL_MPA,
                          max_passes=n_frames // lay.n_locs + 2, readback_elements=tuple(int(e) for e in elements))
        ctrl = TimerController(lay.n_locs, n_frames, boards)
        s.rec.reset(elements=elements, controller=ctrl)
        s.t.setUserFlag(T.FIRE_FLAG, 0, is_demo_flag=True)
        s.supply_on("the partition rehearsal")                                            # COLD: says so, does nothing
        s.run_command(name, done=lambda: bool(s.rec.pages) and not s.rec.pages[-1]["more"], timeout_s=120.0)
        ht = np.array([r[0] for r in ctrl.rows])
        rec.update(readback_report(s.rec.pages, elements, boards, ctrl.rows, lay.n_locs), frames=len(ctrl.rows),
                   stamp_faults=ctrl.faults[:20], n_stamp_faults=len(ctrl.faults),
                   frame_period_ms_median=float(np.median(np.diff(ht)) * 1e3) if len(ht) > 1 else None,
                   frame_gap_ms_max=float(np.diff(ht).max() * 1e3) if len(ht) > 1 else None,
                   controller_errors=s.rec.controller_errors)
        finish(False, "")
    except BaseException as exc:
        if s.finish_run is not None:
            finish(True, f"{type(exc).__name__}: {exc}")
        s.close(repr(exc))
        raise
    s.close()
