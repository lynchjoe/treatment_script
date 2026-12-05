"""S1: fire short cavitation clouds at the registration points, one at a time (DESIGN.md S1).

The points are registration.CLOUD_POINTS_A_MM, imported, never copied: the commanded points that
go into the I2 file and the points fired here are one table. Phantom at home, arm still (this
script does not touch the arm). Per point: the operator types GO, the supply output goes on, one
cloud (CLOUD_N_PULSES pulses at the point, explicit location and charge time) fires, the output
goes off, and the operator images it (``ge_capture.py stills``) before the next GO. The output is
never on between clouds or during a prompt.

Writes ``clouds_<HHMMSS>.json`` (never overwritten; ``_<k>`` added on a clash) in the day's
save_data directory: per point the label, the commanded point in A (m), the fire start / end
(UTC and perf_counter) and whether it completed, plus the parameter set, the supply settings and
the elements. Written after every cloud, so an abort keeps the clouds already fired.

Two parameter sets (D3), both PLACEHOLDER: ``cavitate`` (the S1 clouds) and ``no_cavitate`` (the
same sequence below threshold, for a cold or low-voltage check of the sequence). A set whose
``chosen`` is False is refused on the real array.

Dry run (no device; a recording stand-in for the Transducer)::

    ~/.venvs/vpets_in_vitro/bin/python fire_clouds.py --params no_cavitate --yes

Hardware (treatment_script CLAUDE.md 2.1: Joseph's permission first, every run, for any supply
call): ``--array`` alone connects cold and builds the programs; ``--power-supply --ps-voltage V
--ps-current A`` adds the supply, and ENABLE is typed once before the first cloud.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from typing import Callable

import numpy as np

import registration
import steering
from common import array_io, config as C, runfile, session

# ---- cloud parameters, set "cavitate" (PLACEHOLDER, every value) ------------------------------------
CAV_CHOSEN          = False                                   # True once Joseph has set this block
CAV_CLOUD_CT_S      = 1.0e-6                                  # s, charge time
CAV_CLOUD_PRF_HZ    = 100.0                                   # Hz
CAV_CLOUD_N_PULSES  = 50                                      # pulses per cloud
CAV_CLOUD_ELEMENTS  = tuple(range(C.N_ELEMENTS))              # every element

# ---- set "no_cavitate": the same sequence below cavitation threshold (PLACEHOLDER) ------------------
NOCAV_CHOSEN        = False                                   # True once Joseph has set this block
NOCAV_CLOUD_CT_S    = 0.2e-6                                  # s
NOCAV_CLOUD_PRF_HZ  = CAV_CLOUD_PRF_HZ                        # Hz
NOCAV_CLOUD_N_PULSES = CAV_CLOUD_N_PULSES
NOCAV_CLOUD_ELEMENTS = CAV_CLOUD_ELEMENTS

RUN_TIMEOUT_MARGIN_S = 10.0                                   # s, beyond n / PRF before a cloud is abandoned

PARAM_SETS = {
    "cavitate": {"chosen": CAV_CHOSEN, "ct_s": CAV_CLOUD_CT_S, "prf_hz": CAV_CLOUD_PRF_HZ,
                 "n_pulses": CAV_CLOUD_N_PULSES, "elements": CAV_CLOUD_ELEMENTS},
    "no_cavitate": {"chosen": NOCAV_CHOSEN, "ct_s": NOCAV_CLOUD_CT_S, "prf_hz": NOCAV_CLOUD_PRF_HZ,
                    "n_pulses": NOCAV_CLOUD_N_PULSES, "elements": NOCAV_CLOUD_ELEMENTS},
}


class DryTransducer:
    """Stand-in for a connected Transducer in dry runs and tests: records every program call as
    (depth, method, args, kwargs) in ``calls``; blocks are context managers; ``executeCommand``
    completes after the loop's n / PRF on the clock. Talks to nothing.

    :param n_elements: nEls
    :type n_elements: int
    """

    def __init__(self, n_elements: int = C.N_ELEMENTS) -> None:
        self.nEls = int(n_elements)
        self.nSteeringPartitions = 1          # as the partition branch's connected Transducer
        self.is_dry = True                    # mref.build_treat_program: no sukesChip feature checks
        self.calls: list = []
        self.executed: list = []
        self.completed = True
        self.deleted = False
        self._depth = 0
        self._dur: dict = {}
        self._t_done = 0.0
        self._loop: list = []

    def __getattr__(self, name: str) -> Callable:
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self._record(name, a, k)

    def _record(self, name: str, a: tuple, k: dict):
        self.calls.append((self._depth, name, a, k))
        if name in ("startLoop", "beginWhileLoop"):
            self._loop.append((k.get("name"), k.get("endVal")))
        if name == "set_prf" and self._loop:
            nm, n = self._loop[0]
            self._dur[nm] = (n or 1) / float(a[0] if a else k["prf"])
        if name.startswith(("start", "begin")):
            return _Block(self)
        if name.startswith("cond"):
            return (name, a, tuple(sorted(k.items())))
        return None

    def executeCommand(self, name: str, return_now: int = 0) -> None:
        self.calls.append((self._depth, "executeCommand", (name,), {"return_now": return_now}))
        self.executed.append(name)
        self.completed = False
        self._t_done = time.perf_counter() + self._dur.get(name, 0.0)
        self._loop = []

    def pumpEvents(self, timeout: float = 0) -> None:
        if not self.completed and time.perf_counter() >= self._t_done:
            self.completed = True

    def endCurrentExecutionAndGenerateCommandCompletionEvent(self) -> None:
        self.calls.append((self._depth, "endCurrentExecution", (), {}))
        self.completed = True


class _Block:
    def __init__(self, t: DryTransducer) -> None:
        self.t = t

    def __enter__(self) -> "_Block":
        self.t._depth += 1
        return self

    def __exit__(self, *exc) -> None:
        self.t._depth -= 1
        if self.t._depth == 0:
            self.t._loop = []

    def __getattr__(self, name: str) -> Callable:
        return getattr(self.t, name)


class DrySource:
    """The array_io source interface fire_clouds uses (connect, hv_on, hv_off, abort, close, t),
    over a DryTransducer; hv_log records when the output would be on."""

    real = False

    def __init__(self) -> None:
        self.t = DryTransducer()
        self.hv_log: list = []
        self.hv_live = False

    def connect(self) -> dict:
        return {"dry": True, "nEls": self.t.nEls}

    def hv_on(self) -> None:
        self.hv_log.append(("on", time.perf_counter()))
        self.hv_live = True

    def hv_off(self) -> None:
        self.hv_log.append(("off", time.perf_counter()))
        self.hv_live = False

    def abort(self) -> None:
        self.t.endCurrentExecutionAndGenerateCommandCompletionEvent()

    def close(self, kill: bool = False) -> None:
        pass


def cloud_points(labels: list[str] | None = None) -> dict:
    """The points to fire, from registration.CLOUD_POINTS_A_MM in its order.

    :param labels: subset (None: all)
    :type labels: list of str or None
    :returns: label -> (3,) m
    :rtype: dict
    :raises ValueError: an unknown label, or a point farther than steering.MAX_STEER_M from the focus
    """
    table = registration.CLOUD_POINTS_A_MM
    labels = list(table) if not labels else list(labels)
    bad = [l for l in labels if l not in table]
    if bad:
        raise ValueError(f"unknown cloud label(s) {bad}; registration.CLOUD_POINTS_A_MM has {list(table)}")
    out = {l: np.asarray(table[l], float) * 1e-3 for l in labels}
    far = {l: round(float(np.linalg.norm(p)) * 1e3, 1) for l, p in out.items() if np.linalg.norm(p) > steering.MAX_STEER_M}
    if far:
        raise ValueError(f"cloud point(s) {far} mm from the focus > steering.MAX_STEER_M "
                         f"{steering.MAX_STEER_M * 1e3:g} mm")
    return out


def validate_params(ps: dict, n_elements: int = C.N_ELEMENTS) -> None:
    """Refuse a charge time, rate or element list the house limits refuse.

    :param ps: PARAM_SETS entry
    :type ps: dict
    :param n_elements: valid indices 0..n_elements-1
    :type n_elements: int
    :raises ValueError: on any problem
    """
    if not 0 < ps["ct_s"] < C.CT_REFUSE_S:
        raise ValueError(f"cloud ct {ps['ct_s']} s outside (0, {C.CT_REFUSE_S})")
    if ps["ct_s"] >= C.CT_PERMISSION_S and not array_io._HIGH_CT_ALLOWED:
        raise ValueError(f"cloud ct {ps['ct_s']} s >= {C.CT_PERMISSION_S} s needs --allow-high-ct")
    if not 0 < ps["prf_hz"] <= C.MAX_PRF_HZ:
        raise ValueError(f"cloud PRF {ps['prf_hz']} Hz outside (0, {C.MAX_PRF_HZ:g}]")
    if int(ps["n_pulses"]) < 1:
        raise ValueError("a cloud needs at least one pulse")
    el = np.asarray(ps["elements"], int)
    if el.size == 0 or el.min() < 0 or el.max() >= n_elements or len(set(el.tolist())) != el.size:
        raise ValueError("cloud elements must be unique indices in 0..n_elements-1")


def build_cloud_program(t, name: str, point_m: np.ndarray, ps: dict) -> None:
    """One cloud: a loop of n_pulses pulses at an explicit location (mm) with an explicit charge
    time; no acquisition.

    :param t: connected Transducer (or DryTransducer)
    :type t: histotripsy Transducer
    :param name: loop name
    :type name: str
    :param point_m: commanded point in A, (3,) m
    :type point_m: ndarray
    :param ps: PARAM_SETS entry
    :type ps: dict
    :rtype: None
    """
    with t.startLoop(name=name, endVal=int(ps["n_pulses"])) as lp:
        with lp.beginSyncCmd(name=f"{name}__fire") as s:
            s.at_usec(0)
            s.fireAt(loc=tuple(float(v) * 1e3 for v in point_m), ct=float(ps["ct_s"]),
                     elements=np.asarray(ps["elements"], dtype=int))
            s.set_prf(float(ps["prf_hz"]))


def run_cloud(src, name: str, ps: dict, guard: session.SigintGuard | None = None) -> tuple[float, float]:
    """Execute one prepared cloud with the output on only for its duration.

    :param src: source (TransducerSource or DrySource)
    :type src: object
    :param name: loop name
    :type name: str
    :param ps: PARAM_SETS entry
    :type ps: dict
    :param guard: Ctrl-C guard (checked every pump)
    :type guard: session.SigintGuard or None
    :returns: (start, end), perf_counter s
    :rtype: tuple
    """
    t = src.t
    timeout = ps["n_pulses"] / ps["prf_hz"] + RUN_TIMEOUT_MARGIN_S
    try:
        src.hv_on()
        t0 = time.perf_counter()
        t.executeCommand(name, return_now=1)
        while True:
            if guard is not None:
                guard.check()
            t.pumpEvents(0)
            if t.completed:
                break
            if getattr(t, "deleted", False):
                raise RuntimeError("Transducer tore itself down (see its report)")
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError(f"{name}: not complete after {timeout:.0f} s")
            time.sleep(0.0005)
        return t0, time.perf_counter()
    except BaseException:
        src.abort()
        raise
    finally:
        src.hv_off()


def _out_path(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    stem = "clouds_" + datetime.datetime.now().strftime("%H%M%S")
    path, k = os.path.join(out_dir, stem + ".json"), 1
    while os.path.exists(path):
        path, k = os.path.join(out_dir, f"{stem}_{k}.json"), k + 1
    return path


def _write(path: str, rec: dict, first: bool) -> None:
    """First write: temp then runfile.link_into_place (never replaces another file); later writes: temp then
    os.replace onto this run's own file. The final name is only ever a complete JSON."""
    if first:
        runfile.write_linked(path, lambda f: json.dump(rec, f, indent=1))
        return
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "x") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv: list[str] | None = None, ask: Callable[[str], str] = input, src=None) -> str:
    """Fire the clouds.

    :param argv: command line (default sys.argv[1:])
    :type argv: list of str or None
    :param ask: input-like function for the prompts
    :type ask: callable
    :param src: a source to use instead of building one (tests)
    :type src: object or None
    :returns: path of the clouds json
    :rtype: str
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--params", choices=tuple(PARAM_SETS), required=True)
    ap.add_argument("--points", nargs="+", default=None, help="labels from registration.CLOUD_POINTS_A_MM (default all)")
    ap.add_argument("--array", action="store_true", help="the real array (else dry)")
    ap.add_argument("--power-supply", action="store_true", help="enable the HV supply (needs --array, V, A)")
    ap.add_argument("--ps-voltage", type=float, default=None, help="V (no default)")
    ap.add_argument("--ps-current", type=float, default=None, help="A (no default)")
    ap.add_argument("--allow-high-ct", action="store_true", help="permit 2 us <= ct < 3 us")
    ap.add_argument("--out-dir", default=None, help="default save_data/<day>/")
    ap.add_argument("--yes", action="store_true", help="dry run only: skip the per-cloud GO prompts")
    args = ap.parse_args(argv)
    if args.power_supply and not args.array:
        ap.error("--power-supply needs --array")
    if args.power_supply and (args.ps_voltage is None or args.ps_current is None):
        ap.error("--power-supply needs explicit --ps-voltage and --ps-current")
    if args.yes and args.array:
        ap.error("--yes is for dry runs only")
    ps = PARAM_SETS[args.params]
    if args.array and not ps["chosen"]:
        ap.error(f"parameter set {args.params!r} is still PLACEHOLDER (chosen = False at the top of fire_clouds.py)")
    array_io.allow_high_ct(args.allow_high_ct)
    points = cloud_points(args.points)
    supply_off_confirmed = False
    if src is None:
        if args.array:
            if not args.power_supply:
                session.confirm_supply_off(ask)
                supply_off_confirmed = True
            session.claim_real_device_run("fire_clouds")
            src = array_io.TransducerSource(array_io.load_channel_map(), args.power_supply,
                                            args.ps_voltage, args.ps_current)
        else:
            src = DrySource()
    validate_params(ps)
    err = session.out_dir_error(args.out_dir)
    if err:
        ap.error(err)
    out = _out_path(args.out_dir or runfile.day_dir(C.SAVE_DIR))
    print(f"[out] {os.path.dirname(os.path.abspath(out))}", flush=True)
    rec = {"script": "fire_clouds.py", "params": args.params,
           "param_set": {k: (list(map(int, v)) if k == "elements" else v) for k, v in ps.items()},
           "device": {"array": bool(args.array), "power_supply": bool(args.power_supply),
                      "supply_off_confirmed": supply_off_confirmed,
                      "ps_voltage": args.ps_voltage, "ps_current": args.ps_current},
           "points_source": "registration.CLOUD_POINTS_A_MM", "out_dir": os.path.dirname(os.path.abspath(out)), "clouds": [], "complete": False, "aborted": None}
    first = True
    guard = None
    try:
        rec["connect"] = src.connect()
        guard = session.SigintGuard(on_hard_exit=src.hv_off).install()          # after: Transducer() replaces SIGINT
        for label, p in points.items():
            build_cloud_program(src.t, f"cloud_{label}", p, ps)
        if args.power_supply:
            session.require_word(ask, f"Supply output will go on for each of {len(points)} clouds "
                                      f"({ps['n_pulses']} pulses at {ps['prf_hz']:g} Hz, ct {ps['ct_s'] * 1e6:g} us).",
                                 C.ENABLE_WORD)
        for label, p in points.items():
            if not args.yes:
                session.require_word(ask, f"Cloud {label} at {np.round(p * 1e3, 2).tolist()} mm in A: phantom at "
                                          f"home, imaging ready?")
            utc0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
            entry = {"label": label, "point_A_m": p.tolist(), "utc_start": utc0, "completed": False}
            rec["clouds"].append(entry)
            t0, t1 = run_cloud(src, f"cloud_{label}", ps, guard)
            entry.update(perf_start=t0, perf_end=t1, completed=True,
                         utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat())
            _write(out, rec, first)
            first = False
            print(f"[cloud] {label}: {ps['n_pulses']} pulses in {t1 - t0:.2f} s -> image it now", flush=True)
        rec["complete"] = True
    except BaseException as exc:
        rec["aborted"] = repr(exc)
        raise
    finally:
        src.hv_off()
        try:
            _write(out, rec, first)
        finally:
            if guard is not None:
                guard.restore()
            src.close()
        print(f"[clouds] {out}", flush=True)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
