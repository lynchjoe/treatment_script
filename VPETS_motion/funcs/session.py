"""setup() and the Session every step runs through: the arm, the array, the supply guard, the typed
operator words, the host callback class, and one ``close()`` for every way a session can end.

What setup() does, in order (nothing is contacted before the checks it can make without hardware):

1. Checks the mode and the supply numbers (COLD or HOT; V and A under their ceilings).
2. Arm (when a robot host is given): loads today's calibration for this robot with confirmed axes,
   prints it, the operator types ``confirm``; connects (armctl presses Play), preflight (slider
   100 %, safety NORMAL, program playing), starts the pose logger.
3. Array (when ``use_array``): ``Transducer(recorder)``, ``connectToFpgas`` (a line is printed if it
   has not returned after CONNECT_WARN_S: the known stall; Ctrl-C and relaunch), clears start-up
   errors, zeroes the client's mute-rule flags, checks the element coordinates against
   liverArrayConfig.csv (the ICH and liver arrays share board IPs; a wrong array fails here).
4. Supply, by mode:
   - COLD: the operator types ``COLD`` to a prompt saying the front-panel output is off and that
     ``setPowerSupplyVoltage(V)`` will only tell the boards V. With no supply connected that call
     skips the supply (``self.hvps`` is None) and only sends the boards the voltage, which they
     need before any ``fireAt(pressure=)`` can be BUILT (sukesChip server/arrayServer.py:2676-2727:
     the ``hvps.setV`` at :2711 is skipped, the boards message and ``voltageSet = 1`` at :2726-2727
     are not). ``connectToPowerSupply`` and ``enablePowerSupplyOutput`` are then replaced on this
     Transducer by functions that raise.
   - HOT: the operator types ``SUPPLY`` to a prompt listing the four calls, then
     ``connectToPowerSupply``, ``disablePowerSupplyOutput`` (connect does not reset the output, so a
     supply left on by an earlier session is turned off before any setpoint), V, A. The output is
     enabled only by ``Session.supply_on`` (typed ``ENABLE``) and turned off by ``supply_off``.

``close()`` (idempotent, never raises) makes the hardware safe first and fast (``make_safe``: supply
output off, the controller told to stop, the running execution ended with a short pump, the arm
stream ended and the pendant program stopped through the Dashboard, no settle wait), then finishes
the open run file (frames, summary, the arm log already in memory, marked aborted with the
reason), then ``terminateProgram``. It is called at the end of run_motion.py's ``__main__`` and
registered with ``atexit``, which also covers sukesChip's ``sys.exit`` inside a Qt slot and its
forced exit (it runs the atexit hooks under a 5 s watchdog before ``os._exit``: the arm is safe
before anything slow starts).

Ctrl-C (``SigintGuard``, installed after the Transducer's own handler): the first press raises
KeyboardInterrupt, deferred to the next pump while Qt is being pumped, so the script unwinds
normally; the second calls ``make_safe`` and then sukesChip's handler (array torn down, exit).
"""

import atexit
import contextlib
import csv
import datetime
import glob
import importlib.util
import json
import os
import signal
import threading
import time

import numpy as np

from funcs import arm as A
from funcs import runfile

# ---- typed operator words ----------------------------------------------------------------------------
GO_WORD         = "go"                            # any arm motion, any treatment
CONFIRM_WORD    = "confirm"                       # the calibration, once per session
COLD_WORD       = "COLD"                          # COLD session: output off, boards told V (no supply connection)
SUPPLY_WORD     = "SUPPLY"                        # HOT session: connect the supply, output off, set V and A
ENABLE_WORD     = "ENABLE"                        # HOT: output on, once per capture and once per treatment

# ---- array -------------------------------------------------------------------------------------------
CONNECT_WARN_S  = 45.0                            # s, connectToFpgas still running: the known stall
N_DPROC_F       = 10                              # floats in a board's data-proc result header f[]
HOST_OP_LOAD    = 4                               # host_data_ops tag: the pulse whose callback loads the K slots
HOST_OP_FRAME   = 5                               # host_data_ops tag: a treatment-frame interrogation
MUTE_FLAGS_RAW  = (200, 201, 202)                 # demo flags 0-2: the client's mute rule reads them on every
                                                  #   pulse (client program_execution_handler.h:1263-1340); zeroed at connect
USER_FLAG_DEMO_BASE_RAW = 200                     # sukesChip constants.py USER_FLAG_DEMO_BASE
CT_REFUSE_US    = 3.0                             # us, a charge time >= this is always refused
CT_PERMISSION_US = 2.0                            # us, >= this needs ALLOW_HIGH_CT = True in run_motion.py
ONESHOT_GLOB    = "oneshot_*.json"                # bench/oneshot_check.py records


class NotConfirmed(KeyboardInterrupt):
    """The operator did not type the required word. A KeyboardInterrupt, so ``except Exception``
    does not swallow it and nothing carries on."""


def ask_word(prompt: str, word: str) -> None:
    """Ask and require the exact typed ``word``; anything else, Enter or EOF stops.

    :param prompt: what is about to happen
    :type prompt: str
    :param word: the required answer
    :type word: str
    :raises NotConfirmed: not typed
    """
    try:
        ans = input(f"{prompt}\n  Type '{word}' to proceed (anything else stops): ")
    except EOFError:
        ans = ""
    if ans.strip() != word:
        raise NotConfirmed(f"not confirmed: {prompt}")


# ---- channels ----------------------------------------------------------------------------------------
def liver_config_csv() -> str:
    """:returns: liverArrayConfig.csv of the sukesChip checkout this interpreter imports
    :rtype: str
    """
    spec = importlib.util.find_spec("histotripsy")
    pkg = os.path.realpath(list(spec.submodule_search_locations)[0])
    return os.path.join(pkg, "config_file_gen", "array_conf_files", "liverArrayConfig.csv")


def load_channels(csv_path: str | None = None) -> dict:
    """The stored receive channels: every positioned element not marked BadRxDev.

    :param csv_path: array config CSV (None: liver_config_csv())
    :type csv_path: str or None
    :returns: element (n_ch,) devIdx, xyz_m (n_ch, 3), board (n_ch,)
    :rtype: dict
    """
    with open(csv_path or liver_config_csv(), newline="") as f:
        rows = list(csv.reader(f))
    i = next(k for k, r in enumerate(rows) if r and r[0] == "devIdx")
    hdr = rows[i]
    data = np.array([[float(x) if x.strip() else np.nan for x in r[:len(hdr)]] for r in rows[i + 1:] if r and r[0].strip()])
    d = dict(zip(hdr, data.T))
    el = (d["RXDev"] == 1) & (d["TXDev"] == 1) & np.isfinite(d["X"])
    o = np.argsort(d["devIdx"][el])
    idx = d["devIdx"][el][o].astype(int)                                                    # (n_el,)
    good = (d["BadRxDev"][el][o] != 1)
    return {"element": idx[good], "xyz_m": np.column_stack([d[k][el][o][good] for k in ("X", "Y", "Z")]),
            "board": d["boardN"][el][o][good].astype(int)}


# ---- host callback class -----------------------------------------------------------------------------
def _recorder_class():
    """The Transducer's user class, built on first use so importing this file does not import Qt."""
    from histotripsy import NoPlotter
    from histotripsy.utils.clientObjects.enums import USER_PROC_MSG_CASE
    from histotripsy.utils.clientObjects.structures import FMSG_t
    from histotripsy.utils.domain.models import TransferType

    class Recorder(NoPlotter):
        """Receives the three things this experiment gets from the boards.

        - Bulk (after_loop) pages: kept for the chosen elements (``pages``), waveforms, board time
          stamps, steering row per record. ``onBulkSave`` is a no-op, so no outdata file is written.
        - The load pulse (realtime, tag HOST_OP_LOAD, the boards wait for the host): copies captured
          pulse ``load[k]`` into reference slot k on every board (``feedback.loadReferenceWaveform``,
          its own message, sukesChip utils/plotting/feedback.py:275), then sends the resume by hand:
          after that message the backend drops the realtime resume and executeCommand would hang
          (as the pig gating host code did, resp_gating_host.py:152-167).
        - Frame results (``onDataProcRes``): each board's f[] and stamps go to ``controller``, whose
          Stamp rides that pulse's resume. A controller exception never fires: the stamp is STOP.
        """
        maxPlotHz = 0                                                   # every realtime delivery reaches onData

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.reset()

        def reset(self, elements=(), controller=None, load=None, n_samples: int = 0) -> None:
            self.elements = np.asarray(elements, int)
            self.controller, self.load, self.n_samples = controller, load, int(n_samples)
            self.pages: list = []
            self.n_bulk = 0
            self.loaded = False
            self.controller_errors: list = []

        def onBulkSave(self) -> None:
            pass

        def onData(self) -> None:
            dp = self.dataProc
            if dp.currentTransferType == TransferType.REALTIME:
                op = dp.commandSyncHeader[0].host_data_ops if dp.headers is not None else -1
                if self.load is not None and not self.loaded and op == HOST_OP_LOAD and dp.checkIfServerReplyRequired():
                    for slot, pulse in enumerate(self.load):
                        dp.feedback.loadReferenceWaveform(slot=slot, pulse=int(pulse), reclen=self.n_samples,
                                                          count=len(self.load))
                    msg = FMSG_t()
                    msg.u8[0] = USER_PROC_MSG_CASE.CASE_DATA_PROC_RESULTS_TRANSFER_COMPLETE_WAIT_FOR_FULL_WFS
                    dp._notifyBackend(msg)
                    self.loaded = True
                return
            if dp.currentTransferType != TransferType.BULK:
                return
            n, el = dp.data.shape[1], self.elements
            self.pages.append({"more": bool(dp.bulkMorePages), "n": n,
                               "wfs": np.ascontiguousarray(np.swapaxes(dp.data[el], 0, 1)),            # (n, n_ch, reclen)
                               "board_t": np.array(np.asarray(dp.acq_timestamps)[el, :n].T, float),     # (n, n_ch) s
                               "reclen": np.asarray(dp.reclens)[el, :n].T.copy(),                      # (n, n_ch)
                               "steering_idx": np.asarray(dp.acq_steering_idx, np.int64)[el, :n].T.copy()})
            self.n_bulk += n

        def onDataProcRes(self) -> bool:
            now = time.perf_counter()
            dp = self.dataProc
            nb = len(dp.cliProcHeaders)
            vals = np.full((nb, N_DPROC_F), np.nan, np.float32)                                  # (n_boards, 10)
            ops = np.full(nb, -1, np.int64)
            sidx, scnt, sflg = ops.copy(), ops.copy(), ops.copy()
            for b, h in enumerate(dp.cliProcHeaders):
                if h is not None and h.header_subcase != 0:
                    vals[b] = np.frombuffer(bytes(h.f), np.float32, N_DPROC_F)
                    ops[b] = int(h.host_data_ops)
                    sidx[b] = int(getattr(h, "stamp_loop_idx", -1))
                    scnt[b] = int(getattr(h, "stamp_count", -1))
                    sflg[b] = int(getattr(h, "stamp_flags", 0))
            if self.controller is not None:
                try:
                    self.controller.on_frame(now, int(dp.plsN), vals, (sidx, scnt, sflg), ops).apply(self.feedback)
                except Exception as exc:                                # never fire on a failed decision
                    self.controller_errors.append(repr(exc))
                    with contextlib.suppress(Exception):
                        getattr(self.controller, "request_stop", lambda r: None)(f"controller error: {exc!r}")
                    with contextlib.suppress(Exception):
                        self.controller.stop_stamp().apply(self.feedback)   # the last flag written wins: RUN = 0
            return True

    return Recorder


# ---- Ctrl-C ------------------------------------------------------------------------------------------
class SigintGuard:
    """Ctrl-C routing once the Transducer exists (it installs a handler that tears the array down and
    leaves through ``os._exit`` after the atexit hooks, under a 5 s watchdog: sukesChip
    server/arrayServer.py:415, :1403-1497). Copied from VPETS_motion_comp common/session.py.

    First Ctrl-C: KeyboardInterrupt at once, except inside ``deferring()`` (the Qt pump of
    ``run_command``, where a raise could land in a Qt callback and be swallowed): there it sets
    ``pending`` and ``check()`` raises at the next pump. Either way the normal unwind runs: supply
    off, firing stopped, arm stopped, file closed. Second Ctrl-C: ``on_hard_exit`` (supply off, arm
    stream ended and the pendant program stopped, fast), then sukesChip's handler.
    """

    def __init__(self) -> None:
        self.on_hard_exit = None
        self.count = 0
        self.pending = False
        self._depth = 0
        self._prev = None

    def install(self) -> "SigintGuard":
        """Replace the current SIGINT handler (main thread only); the previous one is kept for the hard path."""
        if threading.current_thread() is threading.main_thread():
            self._prev = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle)
        return self

    @contextlib.contextmanager
    def deferring(self):
        """Inside: a first Ctrl-C only sets ``pending``."""
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1

    def check(self) -> None:
        """Raise KeyboardInterrupt if a Ctrl-C is pending."""
        if self.pending:
            self.pending = False
            raise KeyboardInterrupt("Ctrl-C")

    def _handle(self, signum, frame) -> None:
        self.count += 1
        if self.count == 1:
            print("\n[Ctrl-C] stopping: supply off, firing stopped, arm stopped, file closed. "
                  "Ctrl-C again to force.", flush=True)
            if self._depth:
                self.pending = True
                return
            raise KeyboardInterrupt("Ctrl-C")
        if self.on_hard_exit is not None:
            with contextlib.suppress(BaseException):
                self.on_hard_exit()
        if callable(self._prev):
            self._prev(signum, frame)
        else:
            raise KeyboardInterrupt("Ctrl-C (second)")


# ---- the session -------------------------------------------------------------------------------------
class Session:
    """Everything a step needs. Built by setup(); see the module docstring.

    :ivar t: connected Transducer, or None (arm-only session)
    :ivar rec: its Recorder
    :ivar arm: funcs.arm.ArmLink, or None (array-only session)
    :ivar cal: calibration dict, or None
    :ivar channels: stored receive channels (load_channels)
    :ivar save_dir: the day's data folder
    :ivar mode: "COLD" or "HOT"
    :ivar finish_run: callable(aborted, reason) closing the run file currently open, or None
    """

    def __init__(self, mode: str, site: str, save_dir: str, ps_voltage_v: float, ps_current_a: float,
                 allow_high_ct: bool) -> None:
        self.mode, self.site, self.save_dir = mode, site, save_dir
        self.ps_voltage_v, self.ps_current_a, self.allow_high_ct = ps_voltage_v, ps_current_a, allow_high_ct
        self.t = self.rec = self.arm = self.cal = None
        self.cal_path = ""
        self.channels: dict = {}
        self.finish_run = None
        self.command_running = False
        self.output_on = False
        self._n_names = 0
        self._closed = False
        self.guard = SigintGuard()
        self.guard.on_hard_exit = self.make_safe
        atexit.register(self.close, "process exit before the script's own close (Qt-slot exit or Ctrl-C)")

    @property
    def hot(self) -> bool:
        """:returns: HOT session
        :rtype: bool
        """
        return self.mode == "HOT"

    def name(self, base: str) -> str:
        """:param base: command name
        :type base: str
        :returns: a command name unique in this session (``base`` + counter)
        :rtype: str
        """
        self._n_names += 1
        return f"{base}{self._n_names}"

    # -- supply --
    def supply_on(self, what: str) -> None:
        """HOT: typed ENABLE, then the supply output on. COLD: nothing (says so).

        :param what: what the output is for (shown in the prompt)
        :type what: str
        """
        if not self.hot:
            print(f"[COLD] {what}: supply output stays off; nothing transmits", flush=True)
            return
        ask_word(f"HV output ON at {self.ps_voltage_v} V / {self.ps_current_a} A for: {what}.", ENABLE_WORD)
        self.t.enablePowerSupplyOutput()
        self.output_on = True
        print("[supply] output ON", flush=True)

    def supply_off(self) -> None:
        """Supply output off (HOT); never raises."""
        if not self.hot or self.t is None or getattr(self.t, "deleted", False):
            return
        try:
            self.t.disablePowerSupplyOutput()
            if self.output_on:
                print("[supply] output OFF", flush=True)
        except Exception as exc:
            print(f"[supply] could not disable the output ({exc!r}): CHECK THE SUPPLY", flush=True)
        self.output_on = False

    # -- array commands --
    def check_interrupt(self) -> None:
        """Raise KeyboardInterrupt if a first Ctrl-C arrived while it was deferred."""
        self.guard.check()

    def run_command(self, name: str, done=None, poll=None, timeout_s: float = 600.0, on_error=None) -> None:
        """Execute command ``name`` and pump Qt on this (main) thread until it completes and
        ``done()`` is true. A first Ctrl-C is deferred here and raised at the next pump. On any
        exception, in this order: ``on_error()`` (e.g. stop the controller's firing), supply off,
        then the execution ended on every board.

        :param name: built command
        :type name: str
        :param done: extra completion test, e.g. every bulk page in (None: completion only)
        :type done: callable or None
        :param poll: called every pump (raise to abort), e.g. the arm's poll and the frame flush
        :type poll: callable or None
        :param timeout_s: give up after, s
        :type timeout_s: float
        :param on_error: called first on any exception (must not raise)
        :type on_error: callable or None
        """
        t = self.t
        t0 = time.perf_counter()
        self.command_running = True
        try:
            t.executeCommand(name, return_now=1)
            while True:
                self.guard.check()
                if poll is not None:
                    poll()
                with self.guard.deferring():
                    t.pumpEvents(0)
                if t.completed and (done is None or done()):
                    break
                if getattr(t, "deleted", False):
                    raise RuntimeError("the Transducer tore itself down (see its report)")
                if time.perf_counter() - t0 > timeout_s:
                    raise TimeoutError(f"{name}: not complete after {timeout_s:.0f} s")
                time.sleep(0.0005)
        except BaseException:
            if on_error is not None:
                with contextlib.suppress(BaseException):
                    on_error()
            self.supply_off()
            self.abort_command()
            raise
        finally:
            self.command_running = False

    def abort_command(self, wait_s: float = 5.0) -> None:
        """End the running execution on every board and pump until it completes. Never raises.

        :param wait_s: longest pump, s (the exit path uses a short one)
        :type wait_s: float
        """
        t = self.t
        if t is None or getattr(t, "deleted", False):
            return
        with contextlib.suppress(Exception):
            t.endCurrentExecutionAndGenerateCommandCompletionEvent()
        t0 = time.perf_counter()
        while not getattr(t, "completed", True) and time.perf_counter() - t0 < wait_s:
            try:
                t.pumpEvents(0)
            except BaseException:
                break
            time.sleep(0.0005)
        self.command_running = False

    # -- the end --
    def make_safe(self) -> None:
        """The hardware first and fast, for every exit path: supply off, the controller told to stop,
        the running execution ended (short pump), the arm stream ended and the pendant program
        stopped through the Dashboard (no settle wait). Never raises; well inside sukesChip's 5 s
        exit-hook watchdog.
        """
        self.supply_off()
        ctrl = getattr(self.rec, "controller", None)
        if ctrl is not None:
            with contextlib.suppress(Exception):
                ctrl.request_stop("session closing")
        if self.command_running:
            self.abort_command(wait_s=0.5)
        if self.arm is not None:
            self.arm.close()

    def close(self, reason: str | None = None) -> None:
        """End the session safely (module docstring): make_safe() first, then the open run file
        (frames, arm log already in memory, close marked aborted with the reason), then the array.
        Idempotent, never raises.

        :param reason: why, when the session ends abnormally (None: normal end)
        :type reason: str or None
        """
        if self._closed:
            return
        self._closed = True
        self.make_safe()
        if self.finish_run is not None:
            try:
                self.finish_run(True, reason or "session closed with the run still open")
            except BaseException as exc:
                print(f"[close] finishing the run file failed: {exc!r}", flush=True)
        t = self.t
        if t is not None and not getattr(t, "deleted", False):
            with contextlib.suppress(BaseException):
                t.terminateProgram()
        print(f"[session] closed{'' if reason is None else ': ' + reason}", flush=True)


def _connect_array(s: Session, boards: np.ndarray, adc_gain_db: float, var_atten_rest_lvl: int) -> None:
    """Transducer, connect, configure, coordinate check (module docstring step 3)."""
    os.environ.setdefault("HISTO_SKIP_DONE_DIALOG", "1")                # else the script never exits (sukesChip CLAUDE.md 3)
    from histotripsy.server import Transducer
    s.channels = load_channels()
    s.rec = _recorder_class()()
    s.t = t = Transducer(s.rec)
    warn = threading.Timer(CONNECT_WARN_S, lambda: print(
        f"\n[array] connectToFpgas has not returned after {CONNECT_WARN_S:.0f} s: the known stall. "
        "Ctrl-C and relaunch.\n", flush=True))
    warn.daemon = True
    warn.start()
    try:
        t.connectToFpgas(boards=np.asarray(boards))
    finally:
        warn.cancel()
    t.clearStartupErrorMsgs()
    for raw in MUTE_FLAGS_RAW:
        t.setUserFlag(raw - USER_FLAG_DEMO_BASE_RAW, 0, is_demo_flag=True)
    t.setActiveTransducers(np.arange(0, t.nEls, 1).astype(int))
    t.setVarAttenRestLvl(var_atten_rest_lvl)
    t.setAdcReferenceVals(gain=adc_gain_db)
    err = float(np.abs(np.asarray(t.arrayCoords)[s.channels["element"]] - s.channels["xyz_m"]).max())
    if err > 1e-6:
        raise RuntimeError(f"element coordinates differ from liverArrayConfig.csv by {err} m: is the liver array connected?")


def _supply_cold(s: Session) -> None:
    """COLD: typed COLD, boards told V without a supply connection, supply calls disabled."""
    t = s.t
    ask_word(f"COLD session. The supply's front-panel output must be OFF. The supply is NOT connected; "
             f"setPowerSupplyVoltage({s.ps_voltage_v}) will only tell the boards {s.ps_voltage_v} V "
             "(needed to build pressure fires).", COLD_WORD)
    if getattr(t, "hvps", None):
        raise RuntimeError("COLD session but the Transducer has a supply connection")
    t.setPowerSupplyVoltage(s.ps_voltage_v)

    def refuse(*a, **k):
        raise RuntimeError("COLD session: no supply calls")
    t.connectToPowerSupply = refuse
    t.enablePowerSupplyOutput = refuse
    print(f"[COLD] boards told {s.ps_voltage_v} V; supply not connected", flush=True)


def _supply_hot(s: Session) -> None:
    """HOT: typed SUPPLY, connect, output forced off, then V and A."""
    t = s.t
    ask_word(f"HOT session: connectToPowerSupply, disablePowerSupplyOutput, setPowerSupplyVoltage({s.ps_voltage_v}), "
             f"setPowerSupplyCurrent({s.ps_current_a}). The output stays OFF until a typed ENABLE.", SUPPLY_WORD)
    t.connectToPowerSupply()
    t.disablePowerSupplyOutput()                                        # connect does not reset the output
    t.setPowerSupplyVoltage(s.ps_voltage_v)
    t.setPowerSupplyCurrent(s.ps_current_a)
    print(f"[supply] connected, output OFF, {s.ps_voltage_v} V / {s.ps_current_a} A set", flush=True)


def setup(*, mode: str, site: str, save_root: str, calibration_path: str | None, robot_host: str | None,
          use_array: bool, ps_voltage_v: float, ps_current_a: float, supply_v_max_v: float, supply_a_max_a: float,
          allow_high_ct: bool, boards: np.ndarray, adc_gain_db: float, var_atten_rest_lvl: int) -> Session:
    """Connect what this session needs and return the Session (module docstring).

    :param mode: "COLD" or "HOT"
    :type mode: str
    :param site: site name (file names, params)
    :type site: str
    :param save_root: root of the experiment's data; the day's folder is made under it
    :type save_root: str, absolute path
    :param calibration_path: today's calibration for this site (None: no arm)
    :type calibration_path: str or None
    :param robot_host: UR address (None: no arm)
    :type robot_host: str or None
    :param use_array: connect the array
    :type use_array: bool
    :param ps_voltage_v: supply voltage (HOT: set on the supply; both: told to the boards)
    :type ps_voltage_v: float, V
    :param ps_current_a: supply current limit (HOT)
    :type ps_current_a: float, A
    :param supply_v_max_v: ceiling on ps_voltage_v
    :type supply_v_max_v: float, V
    :param supply_a_max_a: ceiling on ps_current_a
    :type supply_a_max_a: float, A
    :param allow_high_ct: permit 2-3 us charge times
    :type allow_high_ct: bool
    :param boards: board numbers to connect
    :type boards: (n_board,) int
    :param adc_gain_db: default receive gain
    :type adc_gain_db: float, dB
    :param var_atten_rest_lvl: variable attenuator rest level
    :type var_atten_rest_lvl: int
    :returns: the session
    :rtype: Session
    """
    if mode not in ("COLD", "HOT"):
        raise ValueError(f"MODE {mode!r}: 'COLD' or 'HOT'")
    if not 0 < ps_voltage_v <= supply_v_max_v or not 0 < ps_current_a <= supply_a_max_a:
        raise ValueError(f"supply {ps_voltage_v} V / {ps_current_a} A outside the ceilings "
                         f"{supply_v_max_v} V / {supply_a_max_a} A")
    if any(c in site for c in "_/ "):
        raise ValueError("SITE must not contain '_', '/' or spaces")
    s = Session(mode, site, runfile.day_dir(save_root), ps_voltage_v, ps_current_a, allow_high_ct)
    print(f"[session] {mode}, site {site}, data -> {s.save_dir}", flush=True)
    try:
        if robot_host is not None:
            s.cal = A.load_calibration(calibration_path, robot_host)
            s.cal_path = os.path.abspath(calibration_path)
            A.confirm_calibration(s.cal)
            s.arm = A.ArmLink(robot_host, s.cal)
            print(f"[arm] connected to {robot_host}: {s.arm.preflight}", flush=True)
        if use_array:
            _connect_array(s, boards, adc_gain_db, var_atten_rest_lvl)
            (_supply_hot if s.hot else _supply_cold)(s)
        s.guard.install()                                               # after Transducer() set its own handler
        if s.arm is not None:
            s.arm.check = s.check_interrupt
    except BaseException as exc:
        s.close(f"setup failed: {type(exc).__name__}: {exc}")
        raise
    return s


def oneshot_confirmed_today(s: Session) -> dict:
    """The newest bench/oneshot_check.py record in today's folder: it must be from the real boards,
    today, these boards, the same imported sukesChip commit, and confirmed.

    :param s: session
    :type s: Session
    :returns: {"confirmed", "path", "reason"}
    :rtype: dict
    """
    paths = sorted(glob.glob(os.path.join(s.save_dir, ONESHOT_GLOB)), key=os.path.getmtime, reverse=True)
    if not paths:
        return {"confirmed": False, "path": None, "reason": f"no {ONESHOT_GLOB} in {s.save_dir}: run bench/oneshot_check.py"}
    with open(paths[0]) as f:
        rec = json.load(f)
    commit = runfile.git_info(runfile._repo_of("histotripsy"))["commit"]
    bad = [msg for ok, msg in ((rec.get("date") == datetime.date.today().isoformat(), "not from today"),
                               (rec.get("boards") == sorted(set(int(b) for b in s.channels["board"])), "other boards"),
                               (rec.get("sukesChip_commit") == commit, "another sukesChip commit"),
                               (rec.get("confirmed") is True, f"verdict {rec.get('verdict')!r}")) if not ok]
    return {"confirmed": not bad, "path": paths[0], "reason": "; ".join(bad) or "confirmed"}
