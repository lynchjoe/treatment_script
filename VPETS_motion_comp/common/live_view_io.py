"""Support for live_view.py: one event fired repeatedly with realtime transfer, the per-pulse
setup numbers, a BasicPlotter subclass that shows them, and a synthetic stand-in for the
Transducer so the identical loop runs with no hardware.

Pieces:

- :class:`LiveProcessor` (numpy only): per pulse the peak |sample|, clipped-sample count,
  time of the largest echo and the VPETS distance (``vpets.sq_distance``, int64) to a
  reference the operator captures; a "calibrate" capture takes the medoid of N pulses and
  sets the threshold by the layer's upper-cluster rule (``vpets.Reference.threshold(k)``),
  as the experiments do.
- :func:`build_realtime_program`: ``array_io.build_program`` with ``transfer_data="now"``
  and one event (it reuses the layer's private ``array_io._emit_event`` so the commands are
  exactly the experiments' commands).
- :func:`make_live_plotter_class`: ``LivePlotter(BasicPlotter)``, defined lazily so importing
  this module never imports histotripsy or Qt. ``maxPlotHz = 0`` so every pulse is scored;
  the image redraw is capped separately (``display_max_hz``).
- :class:`LiveSource`: ``array_io.TransducerSource`` with the plotter as the user class. Its
  connect() is the layer's connect() unchanged (same setup, coordinate check, supply forced
  off) with ``array_io._make_recorder_class`` swapped for the duration of the call, because
  the layer hard-codes its recorder (array_io.py:850-851). hv_on / hv_off / abort / close are
  the layer's. ``synthetic=True`` puts a :class:`SyntheticTransducer` in place of the
  Transducer and never imports it.
- :class:`SyntheticTransducer`: the subset of the Transducer API this path uses. Records come
  from ``synthetic.SyntheticModel`` at a settable phantom pose and reach the plotter through a
  stand-in dataProc carrying the attributes BasicPlotter reads (SC utils/plotting/
  plotters.py:68-113, base.py:218-245). It also records supply calls, which lets tests stand
  it in for ``histotripsy.Transducer`` on the real-device path.
"""

from __future__ import annotations

import collections
import contextlib
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import array_io, config as C, vpets

STRIP_S          = 30.0          # s of score history kept and shown
DISPLAY_MAX_HZ   = 20.0          # Hz, image redraw cap (SC utils/plotting/base.py:22-44: 20 Hz steadiest on macOS)
SYN_START_S      = 0.004         # s, synthetic executeCommand -> first pulse


@dataclass
class PulseStats:
    """Numbers of one pulse.

    :ivar n: pulse count since start
    :ivar peak: max |sample| over the stored channels, counts
    :ivar clipped: samples at or beyond the ADC full scale
    :ivar echo_us: receive time of the largest echo (max of the channel-mean power), us from event time zero
    :ivar score: distance to the reference (NaN: no reference, or a channel missing)
    :ivar threshold: current threshold (None: no calibration)
    :ivar in_ref: score < threshold (None without a threshold; NaN score -> False)
    :ivar missing: stored channels that did not report this pulse
    :ivar cal_left: pulses still to collect for a calibration (0 when none is running)
    """
    n: int
    peak: int
    clipped: int
    echo_us: float
    score: float
    threshold: float | None
    in_ref: bool | None
    missing: int
    cal_left: int

    def line(self, full_scale: int = C.ADC_FULL_SCALE) -> str:
        """:returns: one status line
        :rtype: str
        """
        thr = "-" if self.threshold is None else f"{self.threshold:.4g}"
        miss = f"  MISSING {self.missing} ch" if self.missing else ""
        cal = f"  calibrating ({self.cal_left} left)" if self.cal_left else ""
        return (f"pulse {self.n}  peak {self.peak}/{full_scale}  clipped {self.clipped}  "
                f"largest echo {self.echo_us:.1f} us  score {self.score:.4g}  threshold {thr}{miss}{cal}")


class LiveProcessor:
    """Per-pulse numbers and the operator's reference (no Qt; see the module docstring).

    :param event: the event being fired
    :type event: array_io.EventSpec
    :param k: threshold multiplier of the upper-cluster rule (vpets.upper_cluster_threshold)
    :type k: float
    :param n_cal: pulses collected by a calibration
    :type n_cal: int
    :param full_scale: ADC full scale, counts
    :type full_scale: int
    :param history_s: score history kept, s
    :type history_s: float
    """

    def __init__(self, event: array_io.EventSpec, k: float, n_cal: int, full_scale: int = C.ADC_FULL_SCALE,
                 history_s: float = STRIP_S) -> None:
        self.event, self.k, self.n_cal, self.full_scale = event, float(k), int(n_cal), int(full_scale)
        self.history_s = history_s
        self.t_us = (event.rx_start_s + np.arange(event.n_samples) / event.fs_hz) * 1e6   # (n_samples,)
        self.ref: np.ndarray | None = None
        self.threshold: float | None = None
        self.ref_note = "no reference"
        self.last: np.ndarray | None = None
        self.last_stats: PulseStats | None = None
        self._cal: list | None = None
        self.n = 0
        self.t0: float | None = None
        self.hist_t: collections.deque = collections.deque()
        self.hist_s: collections.deque = collections.deque()
        self.messages: list[str] = []

    def _say(self, msg: str) -> str:
        self.messages.append(msg)
        print(f"[live] {msg}")
        return msg

    def process(self, rec: np.ndarray, host_t: float, missing: int = 0) -> PulseStats:
        """:param rec: one record, (n_ch, n_samples) int16
        :type rec: ndarray
        :param host_t: arrival time, s perf_counter
        :type host_t: float
        :param missing: stored channels that did not report (score is NaN if > 0)
        :type missing: int
        :returns: this pulse's numbers
        :rtype: PulseStats
        """
        rec = np.asarray(rec)
        a = np.abs(rec.astype(np.int32))
        pw = np.mean(rec.astype(np.float64) ** 2, axis=0)
        score = np.nan
        if self.ref is not None and not missing:
            score = float(vpets.sq_distance(rec[None], self.ref)[0])
        in_ref = None if self.threshold is None or self.ref is None else bool(score < self.threshold)
        self.last = np.array(rec, np.int16)
        self.n += 1
        if self._cal is not None and not missing:
            self._cal.append(self.last)
            if len(self._cal) >= self.n_cal:
                self._finish_calibration()
        self.t0 = host_t if self.t0 is None else self.t0
        self.hist_t.append(host_t - self.t0)
        self.hist_s.append(score)
        while self.hist_t and self.hist_t[0] < self.hist_t[-1] - self.history_s:
            self.hist_t.popleft()
            self.hist_s.popleft()
        self.last_stats = PulseStats(self.n, int(a.max()) if a.size else 0, int(np.sum(a >= self.full_scale)),
                                     float(self.t_us[int(np.argmax(pw))]) if pw.size else np.nan, score,
                                     self.threshold, in_ref, int(missing),
                                     0 if self._cal is None else self.n_cal - len(self._cal))
        return self.last_stats

    def capture_reference(self) -> str:
        """Reference = the latest pulse; clears the threshold (one pulse has no set).

        :returns: message
        :rtype: str
        """
        if self.last is None:
            return self._say("no pulse yet")
        self.ref, self.threshold, self._cal = self.last.copy(), None, None
        self.ref_note = f"reference = pulse {self.n} (no threshold: press c to calibrate)"
        return self._say(self.ref_note)

    def start_calibration(self) -> str:
        """Collect the next n_cal pulses; then reference = their medoid, threshold = upper-cluster rule.

        :returns: message
        :rtype: str
        """
        self._cal = []
        return self._say(f"calibrating on the next {self.n_cal} pulses: hold the phantom still")

    def _finish_calibration(self) -> None:
        stack = np.stack(self._cal)                            # (n_cal, n_ch, n_samples)
        self._cal = None
        r = vpets.make_reference(stack)
        self.ref, self.threshold = r.wf.copy(), float(r.threshold(self.k))
        self.ref_note = (f"reference = medoid of {len(stack)} pulses, threshold {self.threshold:.4g} "
                         f"(k = {self.k:g}; set distances {np.min(r.d_set):.4g}..{np.max(r.d_set):.4g})")
        self._say(self.ref_note)

    def clear(self) -> str:
        """:returns: message
        :rtype: str
        """
        self.ref, self.threshold, self._cal = None, None, None
        self.ref_note = "no reference"
        return self._say("reference cleared")


def build_realtime_program(t, name: str, event: array_io.EventSpec, prf_hz: float, n_iter: int) -> None:
    """Upload a loop of ``n_iter`` pulses of one event, each record sent at once
    (``transfer_data="now"``); otherwise array_io.build_program for one event.

    :param t: connected Transducer (or SyntheticTransducer)
    :type t: histotripsy Transducer
    :param name: loop name
    :type name: str
    :param event: the event
    :type event: array_io.EventSpec
    :param prf_hz: rate, Hz
    :type prf_hz: float
    :param n_iter: pulses
    :type n_iter: int
    """
    array_io.iteration_layout([event], prf_hz)
    event.validate(int(t.nEls))
    with t.startLoop(name=name, endVal=int(n_iter)) as lp:
        with lp.beginSyncCmd(name=f"{name}__{event.name}") as s:
            array_io._emit_event(s, event, {"transfer_data": "now"}, lambda s=s: s.set_prf(prf_hz))


# ---- plotter ------------------------------------------------------------------------------
_KEY_NAMES = {"Key_Left": "left", "Key_Right": "right", "Key_Up": "up", "Key_Down": "down", "Key_Escape": "esc"}


def make_live_plotter_class():
    """Defined lazily so importing this module never imports histotripsy (and Qt).

    :returns: LivePlotter class
    :rtype: type
    """
    import pyqtgraph as pg
    from PySide6 import QtCore
    from histotripsy.utils.plotting.plotters import BasicPlotter

    keymap = {getattr(QtCore.Qt.Key, k): v for k, v in _KEY_NAMES.items()}

    class LivePlotter(BasicPlotter):
        """BasicPlotter image plus a score strip, the setup numbers and an in/not-in-reference
        indicator. Keys: r reference, c calibrate, x clear, q/Esc quit, plus ``extra_keys``."""
        maxPlotHz = 0   # every realtime pulse reaches onData (SC utils/plotting/base.py:44), so every pulse is scored

        def __init__(self, proc: LiveProcessor, elements: np.ndarray, title: str = "", help_text: str = "",
                     display_max_hz: float = DISPLAY_MAX_HZ, extra_keys: dict | None = None) -> None:
            super().__init__()
            self.vmin, self.vmax = -C.ADC_FULL_SCALE - 1, C.ADC_FULL_SCALE   # read by _setupWindow at connect
            self.proc = proc
            self.elements = np.asarray(elements, int)
            self.title, self.help_text = title, help_text
            self.display_dt = 1.0 / display_max_hz if display_max_hz else 0.0
            self.extra_keys = dict(extra_keys or {})
            self.stop_requested = False
            self._last_draw = -np.inf

        def _setupWindow(self) -> None:
            super()._setupWindow()
            if self.title:
                self.win.setWindowTitle(self.title)
            self.statsLabel = pg.LabelItem(justify="left")
            self.win.addItem(self.statsLabel, row=2, col=0, colspan=2)
            self.scoreAx = self.win.addPlot(row=3, col=0)
            self.scoreAx.setLabel("bottom", "time (s)")
            self.scoreAx.setLabel("left", "distance to reference (log)")
            self.scoreAx.setLogMode(y=True)
            self.scoreAx.getAxis("left").enableAutoSIPrefix(False)
            self.scoreAx.showGrid(x=True, y=True, alpha=0.3)
            self.scoreCurve = self.scoreAx.plot(pen=pg.mkPen("y", width=1.5), connect="finite")
            self.thrLine = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("r", width=1.5, style=QtCore.Qt.PenStyle.DashLine))
            self.scoreAx.addItem(self.thrLine)
            self.thrLine.hide()
            self.stateLabel = pg.LabelItem(justify="center")
            self.win.addItem(self.stateLabel, row=3, col=1)
            self.helpLabel = pg.LabelItem(self.help_text, justify="left", size="9pt")
            self.win.addItem(self.helpLabel, row=4, col=0, colspan=2)
            lay = self.win.ci.layout
            lay.setRowStretchFactor(1, 3)
            lay.setRowStretchFactor(3, 1)

        def handle_key(self, key: str) -> None:
            """:param key: "r", "c", "x", "q", "esc" or a name in extra_keys ("left", "h", ...)
            :type key: str
            """
            if key in ("q", "esc"):
                self.stop_requested = True
            elif key == "r":
                self.proc.capture_reference()
            elif key == "c":
                self.proc.start_calibration()
            elif key == "x":
                self.proc.clear()
            elif key in self.extra_keys:
                self.extra_keys[key]()

        def keyPressEvent(self, ev) -> None:
            name = keymap.get(ev.key()) or ev.text().lower()
            if name:
                self.handle_key(name)

        def onData(self) -> None:
            dp = self.dataProc
            ns = self.proc.event.n_samples
            rcv = np.asarray(dp.rcvIdx, int)
            missing = int(np.setdiff1d(self.elements, rcv).size)
            data = dp.data
            if data.ndim != 2 or data.shape[-1] < ns:       # not a realtime record of this event
                return
            st = self.proc.process(data[self.elements, :ns], time.perf_counter(), missing)
            now = time.perf_counter()
            if now - self._last_draw < self.display_dt:
                return
            self._last_draw = now
            shown = np.intersect1d(rcv, self.elements)
            if shown.size:
                dp.rcvIdx = shown                           # image rows = the chosen channels; restored below
                try:
                    super().onData()
                finally:
                    dp.rcvIdx = rcv
            self.draw_numbers(st)

        def draw_numbers(self, st: PulseStats) -> None:
            p = self.proc
            self.statsLabel.setText(f"<pre>{st.line(p.full_scale)}\n{p.ref_note}</pre>")
            self.scoreCurve.setData(np.fromiter(p.hist_t, float), np.maximum(np.fromiter(p.hist_s, float), 1.0))
            if p.threshold is not None:
                self.thrLine.setValue(np.log10(max(p.threshold, 1.0)))     # the axis is log10
                self.thrLine.show()
            else:
                self.thrLine.hide()
            if st.in_ref is None:
                txt, col = ("NO THRESHOLD<br/>press c" if p.ref is not None else "NO REFERENCE<br/>press c or r"), "#aaaaaa"
            elif st.in_ref:
                txt, col = "IN<br/>REFERENCE", "#33dd33"
            else:
                txt, col = "NOT IN<br/>REFERENCE", "#ff4444"
            self.stateLabel.setText(f"<span style='font-size:20pt; font-weight:bold; color:{col}'>{txt}</span>")

    return LivePlotter


# ---- sources --------------------------------------------------------------------------------
class LiveSource(array_io.TransducerSource):
    """The layer's TransducerSource with the live plotter as its user class (module docstring).

    :param channels: stored (scored and shown) channels
    :type channels: array_io.ChannelMap
    :param plotter: LivePlotter instance
    :type plotter: LivePlotter
    :param synthetic: use SyntheticTransducer (never imports the Transducer)
    :type synthetic: bool
    :param synthetic_kw: SyntheticTransducer keyword arguments
    :type synthetic_kw: dict or None
    :param kw: TransducerSource keyword arguments (use_power_supply, ps_voltage, ps_current)
    :type kw: dict
    """

    def __init__(self, channels: array_io.ChannelMap, plotter, synthetic: bool, synthetic_kw: dict | None = None,
                 **kw) -> None:
        if synthetic and kw.get("use_power_supply"):
            raise ValueError("the synthetic source has no supply")
        super().__init__(channels, **kw)
        self.plotter, self.synthetic, self.synthetic_kw = plotter, bool(synthetic), dict(synthetic_kw or {})
        self.real = not self.synthetic

    def connect(self) -> dict:
        """:returns: what connect reported
        :rtype: dict
        """
        if self.synthetic:
            self.rec = self.plotter
            self.t = SyntheticTransducer(self.plotter, self.channels, **self.synthetic_kw)
            self.t.connectToFpgas(boards=self.boards)
            return {"synthetic": True, "n_ch": len(self.channels), "nEls": int(self.t.nEls)}
        orig = array_io._make_recorder_class
        array_io._make_recorder_class = lambda: (lambda: self.plotter)
        try:
            return super().connect()
        finally:
            array_io._make_recorder_class = orig

    def prepare_live(self, name: str, event: array_io.EventSpec, prf_hz: float, n_iter: int) -> None:
        """:param name: loop name
        :type name: str
        :param event: the event
        :type event: array_io.EventSpec
        :param prf_hz: rate, Hz
        :type prf_hz: float
        :param n_iter: pulses before the loop ends by itself
        :type n_iter: int
        """
        build_realtime_program(self.t, name, event, prf_hz, n_iter)
        if isinstance(self.t, SyntheticTransducer):         # also when tests stand it in for the Transducer
            self.t.set_event(event)


class _Recorder:
    """Records the command calls of one sync block / loop (SyntheticTransducer program)."""

    def __init__(self, log: list) -> None:
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def startLoop(self, name=None, endVal=None, **kw):
        self.log.append(("startLoop", {"name": name, "endVal": endVal, **kw}))
        return _Recorder(self.log)

    def beginSyncCmd(self, name=None, **kw):
        self.log.append(("beginSyncCmd", {"name": name, **kw}))
        return _Recorder(self.log)

    def __getattr__(self, method: str) -> Callable:
        if method.startswith("_"):
            raise AttributeError(method)
        return lambda *a, **kw: self.log.append((method, {"args": a, **kw}))


class _FakeDataProc:
    """The DataProcQTObj attributes BasicPlotter and LivePlotter read for a realtime record."""

    def __init__(self, n_global: int, elements: np.ndarray) -> None:
        from histotripsy.utils.domain.models import TransferType
        self.currentTransferType = TransferType.REALTIME
        self.data = np.zeros((n_global, 1), np.int16)
        self.rcvIdx = np.asarray(elements, int)
        self.sfs = np.zeros(n_global, np.float32)
        self.t = np.zeros(1)
        self.plsN = 0
        self.arrayPrf = 0.0
        self.steeringLoc = np.zeros(3)
        self.transducer = None


class SyntheticTransducer:
    """Stand-in for histotripsy.Transducer on the live-view path (module docstring).

    :param userClass: the plotter
    :type userClass: LivePlotter
    :param channels: channels rendered (and reported in rcvIdx)
    :type channels: array_io.ChannelMap
    :param model: prebuilt synthetic.SyntheticModel (default: built from the CSV)
    :type model: SyntheticModel or None
    :param seed: noise / model seed
    :type seed: int
    :param pace: pulses at the programmed rate in wall time; False = one pulse per pumpEvents (tests)
    :type pace: bool
    :param n_scatterers: model scatterers (None = config default)
    :type n_scatterers: int or None
    """

    nEls = C.N_ELEMENTS

    def __init__(self, userClass, channels: array_io.ChannelMap, model=None, seed: int = 0, pace: bool = True,
                 n_scatterers: int | None = None) -> None:
        self.userClass, self.channels, self.model, self.seed, self.pace = userClass, channels, model, seed, pace
        self.n_scatterers = n_scatterers
        self.arrayCoords = array_io.load_element_table()["xyz_m"]
        self.programs: dict = {}
        self.calls: list = []
        self.supply_log: list = []
        self.completed, self.deleted = True, False
        self.pose = (np.zeros(3), np.eye(3))
        self.event: array_io.EventSpec | None = None
        self.rng = np.random.default_rng(seed)
        self.n_pulses = 0
        self._run: dict | None = None
        self.app = self.win = self.dataProc = None

    # ---- connection and setup ----
    def connectToFpgas(self, boards=None) -> None:
        import pyqtgraph as pg
        from PySide6 import QtWidgets
        self.calls.append(("connectToFpgas", boards))
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.win = pg.GraphicsLayoutWidget()
        self.dataProc = _FakeDataProc(self.nEls, self.channels.element)
        self.userClass._initialize(self.dataProc, self.win)
        self.userClass.onStart()
        self.win.show()
        if self.model is None:
            from .synthetic import SyntheticModel
            el = array_io.load_element_table()
            ok = ~el["bad_tx"]
            ok[list(self.channels.tx_dead)] = False
            kw = {} if self.n_scatterers is None else {"n_scatterers": int(self.n_scatterers)}
            self.model = SyntheticModel(self.channels.xyz_m, self.channels.sync_lag, el["xyz_m"], ok, seed=self.seed,
                                        scale_event=array_io.interrogation_event(), **kw)

    def __getattr__(self, method: str) -> Callable:
        """Setup calls with no synthetic effect (clearStartupErrorMsgs, setActiveTransducers, ...) are recorded."""
        if method.startswith("_") or method in ("userClass",):
            raise AttributeError(method)
        return lambda *a, **kw: self.calls.append((method, a, kw))

    # ---- supply stand-ins: recorded only ----
    def connectToPowerSupply(self) -> None:
        self.supply_log.append("connect")

    def setPowerSupplyVoltage(self, v) -> None:
        self.supply_log.append(("V", v))

    def setPowerSupplyCurrent(self, a) -> None:
        self.supply_log.append(("A", a))

    def enablePowerSupplyOutput(self) -> None:
        self.supply_log.append("on")

    def disablePowerSupplyOutput(self) -> None:
        self.supply_log.append("off")

    # ---- program and execution ----
    def startLoop(self, name=None, endVal=None, **kw) -> _Recorder:
        log: list = []
        self.programs[name] = log
        return _Recorder(log).startLoop(name=name, endVal=endVal, **kw)

    def set_event(self, event: array_io.EventSpec) -> None:
        """:param event: what to render (the recorded commands do not carry the steering)
        :type event: array_io.EventSpec
        """
        self.event = event

    def executeCommand(self, name: str = "", return_now: int = 0, **kw) -> None:
        log = self.programs[name]
        n_iter = next(d["endVal"] for m, d in log if m == "startLoop")
        prf = next(d["args"][0] for m, d in log if m == "set_prf")
        self.calls.append(("executeCommand", name, return_now))
        self._run = {"n_iter": int(n_iter), "T": 1.0 / float(prf), "next": time.perf_counter() + SYN_START_S, "k": 0}
        self.completed = False
        while not return_now and not self.completed:
            self.pumpEvents(5)

    def pumpEvents(self, ms: float = 0) -> None:
        self.app.processEvents()
        r = self._run
        if r is None or self.completed:
            return
        if not self.pace:
            self._pulse()
        else:
            now = time.perf_counter()
            if now >= r["next"]:
                self._pulse()
                r["next"] = max(r["next"] + r["T"], now)    # a slow render delays the next pulse; no burst
            else:
                time.sleep(min(ms * 1e-3, r["next"] - now))
        if r["k"] >= r["n_iter"]:
            self.completed = True

    def _pulse(self) -> None:
        ev, dp = self.event, self.dataProc
        p, R = self.pose
        rec = self.model.render(ev, np.asarray(p, float)[None], np.asarray(R, float)[None], rng=self.rng)[0]
        if dp.data.shape[1] != ev.n_samples:
            dp.data = np.zeros((self.nEls, ev.n_samples), np.int16)
        dp.data[self.channels.element] = rec
        dp.sfs[:] = ev.fs_hz / 1e6
        dp.t = (ev.rx_start_s + np.arange(ev.n_samples) / ev.fs_hz) * 1e6
        dp.plsN += 1
        dp.arrayPrf = 1.0 / self._run["T"]
        self._run["k"] += 1
        self.n_pulses += 1
        self.userClass.onData()

    def endCurrentExecutionAndGenerateCommandCompletionEvent(self) -> None:
        self.calls.append(("endCurrentExecution",))
        self.completed = True

    def terminateProgram(self, kill: bool = False, **kw) -> None:
        self.calls.append(("terminateProgram", kill))
        self.deleted = True
        if self.win is not None:
            with contextlib.suppress(Exception):
                self.win.close()
