"""Hardware test: the closed loop without a dose (DESIGN.md 6; treat.py's frame loop, comp arm).

One run file, two session phases on the fake or real arm:

1. ``capture``: treat.py's capture and substitution, unchanged (breathing path, K slots loaded).
2. ``loop``: the comp arm's frame loop while the arm walks a STAIRCASE: home, then the nominal
   breath's pose at each reference's excursion phase (breathing.excursion_pose of I3 ``phase``)
   with a hold of HOLD_S, back home between steps. PULSES_PER_LOC is set past reach, so the
   dose never completes and the loop runs for the whole path.

Afterwards each frame is matched to the arm's logged state at its arrival (arm_log p_m
interpolated at host_t): a frame within HOLD_TOL_M of hold k's pose while the arm holds there
is "at k". Reported per k: frames, fraction selected == k, fraction fired, fraction whose stamp
carried slot k's steering (partition k, or offset k), and the decision latency; overall: frame
rate, largest gap between results, controller errors. That is what says whether the boards'
distances separate the references on this bench, and how fast the loop turns around.

Parameter set ``no_cavitate`` only. Cold (no --power-supply) the boards see noise: the plumbing
(loads, stamps, flags, partition switches, frame rate) is exercised and the selection is not
meaningful; it needs no chosen parameters (CLAUDE.md 2.2: the array cannot transmit). With the
supply (treatment_script CLAUDE.md 2.1: ask first, every run) the selection is, and NOCAV_CHOSEN
must be True.

Required checkout step, not automated: confirm the BOARDS run a client with the one-shot FIRE
(``beginSyncCmd(clear_user_flag_after=)``). mref.one_shot_supported() checks only the host's
sukesChip; an older client takes the same build message and ignores the field (it travels in
BEGINSyncCmdMsg_t.u32[0], SC client/control_struct_generators.h:840), and sukesChip has no client
version query or user-flag read-back (setUserFlag / unsetUserFlag only). Until the deployed
client is checked against the partition branch, ``analyse`` reports one_shot.boards_confirmed =
None, and a cavitating treat.py run rests on the host check alone.

    ~/.venvs/vpets_in_vitro/bin/python hw_loop.py --calibration /tmp/cal_dry.json --fake-refs 4 --variant partition
    ~/.venvs/vpets_in_vitro/bin/python hw_loop.py --calibration cal.json --refs I3.npz --variant offset \\
        --robot-host <ur> --array
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import breathing as BR
import steering
import treat
from common import array_io, config as C, geometry as G, mref, runfile, session

EXPERIMENT      = "hw_loop"
PARAMS          = "no_cavitate"
HOLD_S          = 3.0                       # s, hold at each reference's pose and at home
STEP_SPEED_M_S  = 0.01                      # m/s, arm moves between holds
STEP_ACCEL_M_S2 = 0.05                      # m/s^2
HOLD_TOL_M      = 0.3e-3                    # m, a frame is "at k" within this of hold k's pose
PULSES_PER_LOC  = 10 ** 9                   # never reached: the dose does not end this run


def staircase_path(poses_m: np.ndarray, hold_s: float = HOLD_S, speed_m_s: float = STEP_SPEED_M_S,
                   accel_m_s2: float = STEP_ACCEL_M_S2) -> G.Trajectory:
    """Home, then for each pose: move there, hold, move home, hold. Starts and ends at rest at home.

    :param poses_m: phantom displacements to visit, (k, 3) m
    :type poses_m: ndarray
    :param hold_s: hold time, s
    :type hold_s: float
    :param speed_m_s: move speed, m/s
    :type speed_m_s: float
    :param accel_m_s2: move acceleration, m/s^2
    :type accel_m_s2: float
    :returns: path; meta["holds"] = [{"slot", "p_m", "t0_s", "t1_s"}] (slot -1 = home)
    :rtype: G.Trajectory
    """
    I, home = np.eye(3), np.zeros(3)
    tr = G.hold(home, I, hold_s)
    holds = [{"slot": 0, "p_m": home.tolist(), "t0_s": 0.0, "t1_s": tr.duration_s}]
    for k, p in enumerate(np.asarray(poses_m, float), start=1):
        tr = tr.then(G.move_linear(home, I, p, speed_m_s, accel_m_s2))
        t0 = tr.duration_s
        tr = tr.then(G.hold(p, I, hold_s))
        holds.append({"slot": k, "p_m": p.tolist(), "t0_s": t0, "t1_s": tr.duration_s})
        tr = tr.then(G.move_linear(p, I, home, speed_m_s, accel_m_s2))
        t0 = tr.duration_s
        tr = tr.then(G.hold(home, I, hold_s))
        holds.append({"slot": 0, "p_m": home.tolist(), "t0_s": t0, "t1_s": tr.duration_s})
    tr.meta = {"kind": "hw_loop_staircase", "holds": holds, "hold_s": hold_s, "speed_m_s": speed_m_s,
               "accel_m_s2": accel_m_s2, "duration_s": tr.duration_s}
    return tr


def param_gate(use_power_supply: bool) -> None:
    """The PLACEHOLDER gate: only a run that can transmit needs NOCAV_CHOSEN (CLAUDE.md 2.2).

    :param use_power_supply: the HV supply is requested
    :type use_power_supply: bool
    :raises ValueError: supply requested with the set still PLACEHOLDER
    """
    if use_power_supply and not treat.PARAM_SETS[PARAMS]["chosen"]:
        raise ValueError(f"parameter set {PARAMS!r} is still PLACEHOLDER (treat.py); --array without "
                         "--power-supply runs cold and does not need it (treatment_script CLAUDE.md 2.2)")


def build_phases(refs: dict, variant: str, expected_boards: np.ndarray) -> tuple[list, dict, treat.Controller]:
    """Capture (treat.py's) and the staircase loop phase.

    :param refs: I3 dict
    :type refs: dict
    :param variant: "partition" or "offset"
    :type variant: str
    :param expected_boards: boards that must answer
    :type expected_boards: ndarray
    :returns: (phases, params, controller)
    :rtype: tuple
    """
    ps = dict(treat.PARAM_SETS[PARAMS], pulses_per_loc=PULSES_PER_LOC)
    phases, params, _ = treat.build_phases(refs, "comp", variant, ps, expected_boards, breaths=1)
    lay = steering.layout(variant, refs["target_A_m"], refs["target_A_m"][0])
    ctrl = treat.Controller("comp", lay, refs["threshold"], PULSES_PER_LOC, expected_boards)
    poses = BR.excursion_pose(np.asarray(refs["phase"], float)[1:])                     # (K-1, 3) m
    path = staircase_path(poses)
    fb = treat.frame_budget(ps)
    prog = mref.TreatProgram(array_io.interrogation_event(), lay.n_locs, fb["frame_period_s"], fb["treat_slot_s"],
                             ps["treat_ct_s"], tuple(ps["treat_elements"]), variant == "offset", ctrl,
                             upload=lambda t: steering.upload(t, lay) if t is not None else None,
                             poll=treat.make_poll(ctrl, path, stop_arm_at_dose=False),
                             meta={"arm": "comp", "variant": variant, "hw_loop": True},
                             locs_per_partition=lay.n_locs if variant == "partition" else None,
                             one_shot=mref.one_shot_supported())
    loop = session.PhaseSpec("loop", "test", path, [array_io.interrogation_event()], ps["frame_prf_hz"],
                             reference_phase="capture", mode=C.MODE_MREF, settle_s=treat.SETTLE_S, program=prog)
    params.update(hw_loop={"holds": path.meta["holds"], "hold_tol_m": HOLD_TOL_M, "pulses_per_loc": PULSES_PER_LOC})
    return [phases[0], loop], params, ctrl


def analyse(path: str) -> dict:
    """Per-hold selection, stamps and timing from a hw_loop run file (module docstring).

    :param path: run file
    :type path: str
    :returns: JSON-able report
    :rtype: dict
    """
    with runfile.RunFile(path) as rf:
        params = json.loads(rf.attrs["params"])[treat.EXPERIMENT]
        fr = rf.phase("loop").frames if "loop" in rf.phase_names else {}
        arm = rf.arm_log()
    holds = params["hw_loop"]["holds"]
    n = len(fr.get("frame", []))
    out: dict = {"path": path, "frames": n, "variant": params["variant"],
                 "one_shot": {"host_built": bool(params.get("flags", {}).get("one_shot_fire", False)),
                              "boards_confirmed": None, "note": "no cold read-back; check the deployed client "
                                                                "(module docstring)"}}
    if not n or not arm:
        return out
    ht = fr["host_t"]
    p = np.stack([np.interp(ht, arm["host_t"], arm["p_m"][:, i]) for i in range(3)], 1)   # (n, 3) m
    targets = {h["slot"]: np.asarray(h["p_m"]) for h in holds}
    at = np.full(n, -1)
    for k, q in targets.items():
        at[np.linalg.norm(p - q, axis=1) < HOLD_TOL_M] = k
    off = np.asarray(params["steering"]["offsets_mm"] or [], float)
    rows = {}
    for k in sorted(targets):
        m = at == k
        if not m.any():
            rows[k] = {"frames": 0}
            continue
        if params["variant"] == "partition":
            steer_ok = fr["partition"][m] == k
        else:
            steer_ok = np.all(np.abs(fr["offset_mm"][m] - off[k]) < 1e-9, axis=1)
        rows[k] = {"frames": int(m.sum()), "selected_eq_k": float((fr["selected"][m] == k).mean()),
                   "selected_none": float((fr["selected"][m] < 0).mean()), "fired": float(fr["fire"][m].mean()),
                   "steer_eq_k": float(steer_ok.mean()),
                   "dist_median": np.median(fr["dist"][m], axis=0).tolist()}
    gaps = np.diff(ht)
    out.update(per_hold=rows, frames_in_motion=int((at < 0).sum()),
               frame_rate_hz=float((n - 1) / (ht[-1] - ht[0])) if n > 1 else None,
               gap_max_s=float(gaps.max()) if gaps.size else None,
               gap_p99_s=float(np.percentile(gaps, 99)) if gaps.size else None,
               decide_latency_max_s=float(np.max(fr["decide_t"] - ht)), invalid=int((~fr["valid"]).sum()))
    return out


def main(argv: list[str] | None = None) -> str:
    """Run the hardware loop test.

    :param argv: command line
    :type argv: list of str or None
    :returns: run-file path
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    session.add_device_args(ap)
    ap.add_argument("--refs", default=None, help="I3 references file")
    ap.add_argument("--fake-refs", type=int, default=None, metavar="K", help="dry run only")
    ap.add_argument("--variant", choices=steering.VARIANTS, required=True)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    if (a.refs is None) == (a.fake_refs is None):
        ap.error("give exactly one of --refs and --fake-refs")
    if a.fake_refs is not None and (a.array or a.power_supply):
        ap.error("--fake-refs is for the synthetic array only")
    devices = session.devices_from_args(a)
    try:
        param_gate(devices.use_power_supply)
    except ValueError as exc:
        ap.error(str(exc))
    if devices.real_array and not mref.one_shot_supported():
        print("WARNING: no one-shot FIRE in the imported sukesChip; a timeout replay can fire one uncounted "
              "no_cavitate pulse at the previous frame's steering (common/mref.py)", flush=True)
    if devices.arm_host is None:
        devices.fake_arm = {"noise_m": treat.DRY_ARM_NOISE_M}
    refs = treat.load_refs(a.refs) if a.refs else None
    if refs is not None and not devices.real_array and a.channels is None:
        el = np.asarray(refs.get("element", []), int)
        if el.size and np.all(el >= 0):
            devices.elements = el
    channels = treat.run_channels(devices, a.calibration)
    if refs is None:
        from common.synthetic import SyntheticModel
        if devices.synthetic_model is None:
            el_t = array_io.load_element_table()
            ok = ~el_t["bad_tx"]
            ok[list(channels.tx_dead)] = False
            devices.synthetic_model = SyntheticModel(channels.xyz_m, channels.sync_lag, el_t["xyz_m"], ok,
                                                     seed=devices.seed, scale_event=array_io.interrogation_event())
        refs = treat.fake_references(devices.synthetic_model, channels, a.fake_refs, seed=devices.seed)
    phases, params, ctrl = build_phases(refs, a.variant, np.unique(channels.board))
    if a.out:
        out = a.out
    else:
        out = runfile.new_run_path(EXPERIMENT, a.variant, directory=a.out_dir)        # --out-dir as given, no day folder
    params["out_dir"] = os.path.dirname(os.path.abspath(out))
    print(f"[out] {params['out_dir']}", flush=True)
    path = session.run(EXPERIMENT, phases, devices, a.calibration, out, params={treat.EXPERIMENT: params})
    print(json.dumps(analyse(path), indent=1, default=str), flush=True)
    return path


if __name__ == "__main__":
    main(sys.argv[1:])
