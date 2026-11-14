"""Look at data already collected: a run file, a folder of run files, or hw_checkout results.

Usage::

    PY=~/.venvs/vpets_in_vitro/bin/python
    $PY view_data.py save_data/14Nov26/exp1_axial-1a2b3c4d_raw_50hz_101502.h5    # summary + window
    $PY view_data.py save_data/14Nov26/<run>.h5 --summary                        # print only, no window
    $PY view_data.py save_data/14Nov26/<run>.h5 --phase test --event rim3 --pulse 120
    $PY view_data.py save_data/14Nov26                 # table of the runs; type a number to open one
    $PY view_data.py save_data/14Nov26 --open 3        # open run #3 of the table
    $PY view_data.py checkout/14Nov26/reverb_101502.json    # checkout result (+ its curve)
    $PY view_data.py checkout                          # every checkout result under the folder

Run window. Top: phase / event / pulse / element selectors. Left: element x time image of one
pulse (read lazily, one HDF5 chunk = one pulse) and the trace of the chosen element. Right: the
distance score against time with the threshold (upper-cluster rule, k = THRESHOLD_K) and the
logged phantom translation and rotation on a shared time axis (sync.align_phase), the current
pulse marked (click a point to jump to it), and the logged path (x and z, mm).
Live test phases have no waveforms: their timeline is the stored board score and the browser
shows the reference phase. Raw phases are scored here against the reference phase's medoid
(or the live reference the boards held), reading at most SCORE_MAX_BYTES of waveforms in
SCORE_CHUNK-pulse reads (evenly subsampled above that), cached in memory only.

Keys (as rcvproc's wfs_window where they overlap): Left/Right or a/d = previous/next pulse
(Shift: 10), Home/End = first/last, PageUp/PageDown = previous/next phase, e = next event,
x = difference from reference on/off, t = trace on/off, f = fit colour levels, r = reset
views, q/Esc = close.

Files are opened read-only (h5py "r"); nothing is ever written.
"""

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

from common import config as C, runfile, sync, vpets
from common.geometry import rot_angle

SCORE_MAX_BYTES     = 256e6           # B of waveforms read to score one phase/event; above, pulses evenly subsampled
SCORE_CHUNK         = 64              # pulses per HDF5 read when scoring
VIEW_REF_MAX_PULSES = 300             # pulses for the viewer's medoid (the layer uses up to 2000)
THRESHOLD_K         = 1.0             # upper-cluster multiplier for the drawn threshold (RGH k = 1)
BIG_STEP            = 10              # pulses per Shift+arrow
MAX_LIST_SHOWN      = 6               # list values printed in full up to this length


# ---- what the path is ----------------------------------------------------------------------
def run_files_in(folder: str) -> list[str]:
    """:param folder: a day folder or save_data
    :type folder: str
    :returns: .h5 files in it, else in its subfolders, sorted
    :rtype: list of str
    """
    out = sorted(glob.glob(os.path.join(folder, "*.h5")))
    return out or sorted(glob.glob(os.path.join(folder, "*", "*.h5")))


def checkout_files_in(folder: str) -> list[str]:
    """:param folder: checkout or checkout/<day>
    :type folder: str
    :returns: checkout result JSONs, sorted by path
    :rtype: list of str
    """
    out = sorted(glob.glob(os.path.join(folder, "*.json")) + glob.glob(os.path.join(folder, "*", "*.json")))
    return [p for p in out if _is_checkout(p)]


def _is_checkout(path: str) -> bool:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and "step" in d and "result" in d


def kind_of(path: str) -> str:
    """:param path: file or folder
    :type path: str
    :returns: "run", "checkout", "folder" (run files) or "checkout_folder"
    :rtype: str
    """
    if os.path.isdir(path):
        if run_files_in(path):
            return "folder"
        if checkout_files_in(path):
            return "checkout_folder"
        raise SystemExit(f"{path}: no run files (.h5) or checkout results (.json) in it or one level down")
    if not os.path.isfile(path):
        raise SystemExit(f"{path}: not found")
    if path.endswith(".h5"):
        return "run"
    if path.endswith(".json") and _is_checkout(path):
        return "checkout"
    raise SystemExit(f"{path}: not a run file (.h5) or a checkout result (.json)")


# ---- text -----------------------------------------------------------------------------------
def _bytes(n: float) -> str:
    for u in ("B", "kB", "MB", "GB", "TB"):
        if abs(n) < 1000 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1000.0
    return ""


def _val(v) -> str:
    """Compact text for a JSON value."""
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        nums = [x for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(v) > MAX_LIST_SHOWN and len(nums) == len(v):
            a = np.asarray(nums, float)
            return f"[{len(v)} values, {np.nanmin(a):.4g} .. {np.nanmax(a):.4g}]"
        return "[" + ", ".join(_val(x) for x in v[:MAX_LIST_SHOWN]) + (", ..." if len(v) > MAX_LIST_SHOWN else "") + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_val(x)}" for k, x in v.items()) + "}"
    return str(v)


def phase_info(ph: runfile.PhaseView) -> dict:
    """Small facts of a phase, without reading any waveform.

    :param ph: phase
    :type ph: runfile.PhaseView
    :returns: name, role, mode, prf_hz, events, n (pulses per event), duration_s, reference_phase,
        complete, live_reference (short text or "")
    :rtype: dict
    """
    g = ph.g
    if "live" in g and "score" in g["live"]:
        n = int(g["live"]["score"].shape[0])
    else:
        n = max([int(g["wfs"][e].shape[0]) for e in ph.event_names] or [0])
    comp = g["segments"]["complete"][()] if "segments" in g and "complete" in g["segments"] else np.zeros(0, bool)
    lr = ""
    if "live_reference" in g:
        a = g["live_reference"].attrs
        lr = f"live reference: pulse {a.get('index')} of {a.get('n_set')} ({a.get('rule')})"
    return {"name": ph.name, "role": ph.role, "mode": ph.mode, "prf_hz": ph.prf_hz, "events": ph.event_names, "n": n,
            "duration_s": n / ph.prf_hz if ph.prf_hz else np.nan, "reference_phase": ph.reference_phase,
            "complete": bool(np.all(comp)) if comp.size else None, "n_segments": int(comp.size), "live_reference": lr}


def run_summary(path: str) -> str:
    """:param path: run file
    :type path: str
    :returns: printable summary
    :rtype: str
    """
    L = []
    with runfile.RunFile(path) as rf:
        a = rf.attrs
        L.append(f"{os.path.basename(path)}   ({_bytes(os.path.getsize(path))})")
        L.append(f"  experiment {a.get('experiment')}   run {a.get('run_name')}   created {a.get('created_utc')}")
        L.append(f"  script {a.get('script')}")
        if a.get("aborted"):
            L.append(f"  ABORTED: {a.get('abort_reason')}")
        L.append(f"  devices {_val(rf.devices)}")
        L.append(f"  timing (assumed) {_val(rf.timing)}")
        L.append(f"  channels {len(rf.channels)} (elements {int(rf.channels.element.min())}..{int(rf.channels.element.max())}"
                 f", tx_dead {list(rf.channels.tx_dead)})")
        L.append("  phases:")
        for name in rf.phase_names:
            pi = phase_info(rf.phase(name))
            ref = f"  ref={pi['reference_phase']}" if pi["reference_phase"] else ""
            comp = "" if pi["complete"] is None else ("" if pi["complete"] else "  INCOMPLETE")
            L.append(f"    {name:<14} {pi['role']:<10} {pi['mode']:<4} {pi['prf_hz']:>6g} Hz  {pi['n']:>6} pulses/event"
                     f"  {pi['duration_s']:7.1f} s  {pi['n_segments']} seg{ref}{comp}")
            L.append(f"      events: {', '.join(pi['events'])}")
            if pi["live_reference"]:
                L.append(f"      {pi['live_reference']}")
        L.append(f"  params {_val(rf.params)}")
        cal = rf.calibration
        L.append("  calibration: " + ", ".join(f"{k} {_val(cal[k])}" for k in
                                                ("robot_host", "created_utc", "dry_run", "axes_confirmed", "mount")
                                                if k in cal))
        if "envelope" in cal:
            L.append(f"    envelope {_val(cal['envelope'])}")
        log = rf.f.get("arm_log")
        if log is not None and "host_t" in log:
            L.append(f"  arm log: {log['host_t'].shape[0]} packets, report {log.attrs.get('packet_report', '{}')}")
    return "\n".join(L)


def folder_rows(folder: str) -> list[dict]:
    """:param folder: folder of run files
    :type folder: str
    :returns: one dict per run file (name, path, experiment, modes, rates, phases, duration_s, size, aborted,
        paired_with); unreadable files carry "error"
    :rtype: list of dict
    """
    rows = []
    for p in run_files_in(folder):
        try:
            with runfile.RunFile(p) as rf:
                infos = [phase_info(rf.phase(n)) for n in rf.phase_names]
                exp = str(rf.attrs.get("experiment", ""))
                rows.append({"name": os.path.basename(p), "path": p, "experiment": exp,
                             "modes": "/".join(sorted({i["mode"] for i in infos})),
                             "rates": "/".join(f"{r:g}" for r in sorted({i["prf_hz"] for i in infos})),
                             "phases": len(infos), "duration_s": float(sum(i["duration_s"] for i in infos)),
                             "size": os.path.getsize(p), "aborted": bool(rf.attrs.get("aborted")),
                             "pair": runfile.parse_paired_name(p, exp), "paired_with": ""})
        except Exception as exc:                        # a partial or foreign file still gets a row
            rows.append({"name": os.path.basename(p), "path": p, "error": f"{type(exc).__name__}: {exc}"})
    for r in rows:
        pr = r.get("pair") or {}
        if not pr:
            continue
        for o in rows:
            po = o.get("pair") or {}
            if o is not r and po and po["motion_id"] == pr["motion_id"] and po["prf_hz"] == pr["prf_hz"] \
                    and po["mode"] != pr["mode"]:
                try:
                    same = runfile.check_pair(r["path"], o["path"])["same_paths"]
                except Exception:
                    same = False
                r["paired_with"] = o["name"] + ("" if same else " (paths differ)")
    return rows


def folder_table(rows: list[dict]) -> str:
    """:param rows: folder_rows output
    :type rows: list of dict
    :returns: printable table, rows numbered from 1
    :rtype: str
    """
    L = [f"{'#':>3}  {'name':<48} {'experiment':<16} {'mode':<8} {'Hz':<8} {'ph':>2} {'dur s':>7} {'size':>9}  "
         f"{'abrt':<4}  paired with"]
    for i, r in enumerate(rows, 1):
        if "error" in r:
            L.append(f"{i:>3}  {r['name']:<48} UNREADABLE: {r['error']}")
            continue
        L.append(f"{i:>3}  {r['name']:<48} {r['experiment']:<16} {r['modes']:<8} {r['rates']:<8} {r['phases']:>2} "
                 f"{r['duration_s']:7.1f} {_bytes(r['size']):>9}  {'YES' if r['aborted'] else '':<4}  {r['paired_with']}")
    return "\n".join(L)


CHECKOUT_NOTES = {   # step -> one-line reading of its result (hw_checkout.py result keys)
    "array_cold": lambda r: f"period {r.get('period_ms_p50', np.nan):.2f} ms (commanded {r.get('commanded_ms', np.nan):.2f}),"
                            f" noise RMS {r.get('rms_counts', np.nan):.1f} counts, {'complete' if r.get('complete') else 'INCOMPLETE'}",
    "trigger": lambda r: f"{r.get('pulses')} pulses, scope counted {r.get('edges_counted')}",
    "transfer": lambda r: f"{r.get('MB_per_s', np.nan):.1f} MB/s -> config.BULK_RATE_BYTES_S, "
                          f"{'complete' if r.get('complete') else 'INCOMPLETE'}",
    "live_check": lambda r: "slot mapping OK" if r.get("mapping_ok") else f"MAPPING MISMATCH (ch rel {r.get('ch_rel_max')})",
    "array_hv": lambda r: f"focal/late {r.get('focal_over_late_db', np.nan):.1f} dB, clipped {r.get('clipped_samples')}",
    "reverb": lambda r: f"quiet after {r.get('quiet_after_s', np.nan) * 1e6:.0f} us (noise {r.get('noise', np.nan):.1f})",
    "latency": lambda r: (f"start latency {r['start_latency_s'] * 1e3:.1f} +/- {r['std_s'] * 1e3:.1f} ms"
                          if r.get("reported") else "NOT REPORTED (score does not follow the motion)"),
    "pivot_offset": lambda r: "CHECK THE TOOL OFFSET" if r.get("flag") else
                              f"consistent (axial {r.get('max_axial_mm', np.nan):.3f} mm)",
}


def checkout_text(paths: list[str]) -> str:
    """:param paths: checkout result JSONs
    :type paths: list of str
    :returns: printable results
    :rtype: str
    """
    L = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        res = d.get("result") or {}
        L.append(f"{d.get('step')}   {d.get('time')}   {os.path.basename(p)}{'   ABORTED' if d.get('aborted') else ''}")
        dev = d.get("devices") or {}
        L.append(f"  devices: array {dev.get('array')}, arm {dev.get('arm')}, supply {dev.get('power_supply')}"
                 + (f" ({dev.get('ps_voltage')} V / {dev.get('ps_current')} A)" if dev.get("power_supply") else ""))
        if d.get("sets"):
            L.append(f"  sets: {d['sets']}")
        note = CHECKOUT_NOTES.get(d.get("step"))
        if note and "error" not in res:
            try:
                L.append(f"  -> {note(res)}")
            except Exception:
                pass
        for k, v in res.items():
            L.append(f"    {k:<22} {_val(v)}")
        L.append("")
    return "\n".join(L)


def checkout_curves(paths: list[str]) -> list[dict]:
    """Plottable curves in checkout results (reverb RMS against time; any other numeric list against index).

    :param paths: checkout result JSONs
    :type paths: list of str
    :returns: {"title", "x", "y", "xlabel", "ylabel", "hline"} per curve
    :rtype: list of dict
    """
    out = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        res = d.get("result") or {}
        for k, v in res.items():
            if not (isinstance(v, list) and len(v) > MAX_LIST_SHOWN
                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
                continue
            y = np.asarray(v, float)
            if d.get("step") == "reverb" and k == "rms":
                b = float(res.get("bin_s", 1.0))
                out.append({"title": f"reverb {os.path.basename(p)}", "x": (np.arange(len(y)) + 0.5) * b * 1e6, "y": y,
                            "xlabel": "time after fire (us)", "ylabel": "RMS (counts)", "hline": res.get("noise")})
            else:
                out.append({"title": f"{d.get('step')} {k} {os.path.basename(p)}", "x": np.arange(len(y)), "y": y,
                            "xlabel": "index", "ylabel": k, "hline": None})
    return out


# ---- lazy run access ---------------------------------------------------------------------------
class RunModel:
    """Lazy, cached, read-only access to one run file for the window. Waveforms are read one
    pulse (one chunk) at a time, or in SCORE_CHUNK-pulse blocks when scoring.

    :param path: run file
    :type path: str
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.rf = runfile.RunFile(path)
        self.phases = self.rf.phase_names
        self._views: dict = {}
        self._refs: dict = {}
        self._tl: dict = {}
        self._al: dict = {}
        self._path = None

    def close(self) -> None:
        self.rf.close()

    def view(self, phase: str) -> runfile.PhaseView:
        if phase not in self._views:
            self._views[phase] = self.rf.phase(phase)
        return self._views[phase]

    def wave_events(self, phase: str) -> list[str]:
        """:returns: events of ``phase`` with at least one stored waveform
        :rtype: list of str
        """
        g = self.view(phase).g["wfs"]
        return [e for e in self.view(phase).event_names if e in g and g[e].shape[0] > 0]

    def wave_phase(self, phase: str) -> str | None:
        """:returns: the phase whose waveforms are browsed for ``phase`` (itself, or its reference phase
            for a live test phase), None if neither has any
        :rtype: str or None
        """
        if self.wave_events(phase):
            return phase
        ref = self.view(phase).reference_phase
        return ref if ref and ref in self.phases and self.wave_events(ref) else None

    def n_pulses(self, phase: str, event: str) -> int:
        return int(self.view(phase).wfs_dataset(event).shape[0])

    def pulse(self, phase: str, event: str, i: int) -> np.ndarray:
        """:returns: one record, (n_ch, n_samples) int16 (one chunk read)
        :rtype: ndarray
        """
        return np.asarray(self.view(phase).wfs_dataset(event)[int(i)])

    def event_spec(self, phase: str, event: str):
        ph = self.view(phase)
        return ph.events[ph.event_names.index(event)]

    def time_us(self, phase: str, event: str) -> np.ndarray:
        e = self.event_spec(phase, event)
        return (e.rx_start_s + np.arange(e.n_samples) / e.fs_hz) * 1e6

    def reference(self, phase: str, event: str) -> tuple:
        """Reference used for ``phase``: the live reference the boards held (interrogation event of a live
        run), else the medoid of the reference phase's records of ``event`` (of ``phase`` itself when it
        names none), at most VIEW_REF_MAX_PULSES of them.

        :returns: (wf (n_ch, n_samples) or None, d_set or None, note)
        :rtype: tuple
        """
        key = (phase, event)
        if key not in self._refs:
            ph = self.view(phase)
            rname = ph.reference_phase if ph.reference_phase in self.phases else phase
            rp = self.view(rname)
            lr = rp.live_reference
            if lr is not None and "wf" in lr and event == rp.event_names[0]:
                self._refs[key] = (np.asarray(lr["wf"]), np.asarray(lr.get("d_set", []), float),
                                   f"live reference held on the boards (pulse {lr.get('index')} of {rname})")
            elif event in self.wave_events(rname):
                r = vpets.make_reference(rp.wfs_dataset(event), max_n=VIEW_REF_MAX_PULSES)
                self._refs[key] = (r.wf, r.d_set, f"medoid of {len(r.set_idx)} pulses of {rname} (pulse {r.index})")
            else:
                self._refs[key] = (None, None, "no reference")
        return self._refs[key]

    def aligned(self, phase: str):
        """:returns: sync.Aligned of the phase, or None if it cannot be aligned
        :rtype: sync.Aligned or None
        """
        if phase not in self._al:
            try:
                self._al[phase] = sync.align_phase(self.rf, phase)
            except Exception as exc:
                print(f"[view] {phase}: no time alignment ({type(exc).__name__}: {exc}); time = pulse / PRF")
                self._al[phase] = None
        return self._al[phase]

    def timeline(self, phase: str, event: str) -> dict:
        """Score, time and logged motion per (scored) pulse.

        :returns: t_s (n,), score (n,), idx (n,) browser pulse of each point (-1: none), p_mm (n, 3),
            trans_mm (n,), rot_deg (n,), threshold (float or None), stride, note
        :rtype: dict
        """
        key = (phase, event)
        if key in self._tl:
            return self._tl[key]
        ph = self.view(phase)
        al = self.aligned(phase)
        g = ph.g
        if "live" in g and "score" in g["live"]:
            score = g["live"]["score"][()]
            sel = np.arange(len(score))
            idx = np.full(len(score), -1)
            t_host = al.pulse_host_t if al is not None and len(al.pulse_host_t) == len(score) else None
            p, R = (al.p_m, al.R) if t_host is not None else (None, None)
            stride, note = 1, "stored board scores (live test: no waveforms)"
            ref = self.reference(phase, ph.event_names[0])
        else:
            ds = ph.wfs_dataset(event)
            n = int(ds.shape[0])
            per = int(np.prod(ds.shape[1:])) * ds.dtype.itemsize
            stride = max(1, math.ceil(n * per / SCORE_MAX_BYTES))
            sel = np.arange(0, n, stride)
            ref = self.reference(phase, event)
            score = np.full(len(sel), np.nan)
            if ref[0] is not None:
                for j in range(0, len(sel), SCORE_CHUNK):
                    s0 = int(sel[j])
                    s1 = int(sel[min(j + SCORE_CHUNK, len(sel)) - 1]) + 1
                    score[j:j + SCORE_CHUNK] = vpets.sq_distance(ds[s0:s1:stride], ref[0])
            idx = sel
            k = ph.event_names.index(event)
            t_host = p = R = None
            if al is not None:
                th, pk, Rk = al.for_event(k)
                if len(th) >= n:
                    t_host, p, R = th[sel], pk[sel], Rk[sel]
            note = f"scored here against {ref[2]}" + (f", every {stride}th pulse" if stride > 1 else "")
        if t_host is None:
            t_s = sel / ph.prf_hz
        else:
            fin = np.isfinite(t_host)
            t_s = t_host - (t_host[fin][0] if fin.any() else 0.0)
        if p is None:
            p = np.full((len(sel), 3), np.nan)
            R = np.full((len(sel), 3, 3), np.nan)
        thr = None
        if ref[1] is not None and len(ref[1]) > 1:
            thr = float(vpets.upper_cluster_threshold(ref[1], THRESHOLD_K))
        self._tl[key] = {"t_s": np.asarray(t_s, float), "score": np.asarray(score, float), "idx": np.asarray(idx, int),
                         "p_mm": np.asarray(p, float) * 1e3, "trans_mm": np.linalg.norm(p, axis=1) * 1e3,
                         "rot_deg": np.rad2deg(rot_angle(R)), "threshold": thr, "stride": stride, "note": note}
        return self._tl[key]

    def arm_path_mm(self) -> np.ndarray | None:
        """:returns: logged phantom-point positions, (n, 3) mm, or None without an arm log
        :rtype: ndarray or None
        """
        if self._path is None:
            g = self.rf.f.get("arm_log")
            self._path = g["p_m"][()] * 1e3 if g is not None and "p_m" in g else np.zeros((0, 3))
        return self._path if len(self._path) else None


# ---- windows ---------------------------------------------------------------------------------
def _qt():
    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return pg, QtCore, QtWidgets, app


def build_run_window(model: RunModel, phase: str | None = None, event: str | None = None, pulse: int = 0):
    """The run window (not shown; call .show()).

    :param model: open run
    :type model: RunModel
    :param phase: initial phase (default: the first test phase, else the first)
    :type phase: str or None
    :param event: initial event (default: the first with waveforms)
    :type event: str or None
    :param pulse: initial pulse
    :type pulse: int
    :returns: window (QMainWindow) with select_phase/select_event/set_pulse/key methods
    :rtype: QMainWindow
    """
    pg, QtCore, QtWidgets, app = _qt()
    Qt = QtCore.Qt
    full = C.ADC_FULL_SCALE

    class RunWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.m = model
            self.setWindowTitle(f"{os.path.basename(model.path)} -- view_data")
            self.diff, self.show_trace = False, True
            self.phase = self.wphase = self.event = None
            self.i, self.row = 0, 0
            cw = QtWidgets.QWidget()
            self.setCentralWidget(cw)
            v = QtWidgets.QVBoxLayout(cw)
            bar = QtWidgets.QHBoxLayout()
            v.addLayout(bar)
            self.cbPhase, self.cbEvent = QtWidgets.QComboBox(), QtWidgets.QComboBox()
            self.cbPhase.addItems(model.phases)
            self.spPulse, self.spRow = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
            self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
            self.chDiff, self.chTrace = QtWidgets.QCheckBox("difference from reference (x)"), QtWidgets.QCheckBox("trace (t)")
            self.chTrace.setChecked(True)
            self.spRow.setRange(0, len(model.rf.channels) - 1)
            self.lbRow = QtWidgets.QLabel()
            for w in (QtWidgets.QLabel("phase"), self.cbPhase, QtWidgets.QLabel("event"), self.cbEvent,
                      QtWidgets.QLabel("pulse"), self.spPulse, self.slider, QtWidgets.QLabel("channel row"), self.spRow,
                      self.lbRow, self.chDiff, self.chTrace):
                bar.addWidget(w)
            bar.setStretch(bar.indexOf(self.slider), 1)
            for w in (self.cbPhase, self.cbEvent, self.slider, self.chDiff, self.chTrace):
                w.setFocusPolicy(Qt.FocusPolicy.NoFocus)        # keys go to the window (pulse stepping)
            for w in (self.spPulse, self.spRow):
                w.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            self.status = QtWidgets.QLabel()
            self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.addWidget(self.status)
            split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
            v.addWidget(split, 1)
            v.addWidget(QtWidgets.QLabel("keys: Left/Right a/d pulse (Shift x10), Home/End, PgUp/PgDn phase, e event, "
                                         "x difference, t trace, f fit levels, r reset views, q/Esc close; click the "
                                         "timeline to jump"))
            # left: image + LUT, trace
            gl = pg.GraphicsLayoutWidget()
            split.addWidget(gl)
            self.axImg = gl.addPlot(row=0, col=0)
            self.img = pg.ImageItem()
            self.axImg.addItem(self.img)
            self.axImg.getViewBox().invertY(True)
            self.axImg.setLabel("bottom", "time (us)")
            self.axImg.setLabel("left", "channel row (element)")
            self.lut = pg.HistogramLUTItem()
            self.lut.setImageItem(self.img)
            self.lut.gradient.loadPreset("viridis")
            gl.addItem(self.lut, row=0, col=1)
            self.rowLine = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("w", style=Qt.PenStyle.DotLine))
            self.axImg.addItem(self.rowLine)
            self.axTr = gl.addPlot(row=1, col=0)
            self.axTr.setXLink(self.axImg)
            self.axTr.setLabel("bottom", "time (us)")
            self.axTr.setLabel("left", "counts")
            self.trCurve = self.axTr.plot(pen=pg.mkPen("y"))
            gl.ci.layout.setRowStretchFactor(0, 3)
            # right: score, motion, path
            gr = pg.GraphicsLayoutWidget()
            split.addWidget(gr)
            split.setSizes([700, 600])
            self.axSc = gr.addPlot(row=0, col=0)
            self.axSc.setLogMode(y=True)
            self.axSc.setLabel("left", "distance (log)")
            self.axSc.getAxis("left").enableAutoSIPrefix(False)
            self.axSc.showGrid(x=True, y=True, alpha=0.3)
            self.scCurve = self.axSc.plot(pen=pg.mkPen((200, 200, 0), width=1), symbol="o", symbolSize=3,
                                          symbolBrush=(200, 200, 0), symbolPen=None, connect="finite")
            self.thrLine = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("r", style=Qt.PenStyle.DashLine))
            self.axSc.addItem(self.thrLine)
            self.axMo = gr.addPlot(row=1, col=0)
            self.axMo.setXLink(self.axSc)
            self.axMo.addLegend(offset=(5, 5))
            self.axMo.setLabel("bottom", "time (s)")
            self.axMo.setLabel("left", "logged motion")
            self.trCurveMo = self.axMo.plot(pen=pg.mkPen("c"), name="translation (mm)")
            self.rotCurveMo = self.axMo.plot(pen=pg.mkPen("m"), name="rotation (deg)")
            self.marks = [pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("w")) for _ in range(2)]
            self.axSc.addItem(self.marks[0])
            self.axMo.addItem(self.marks[1])
            self.axPath = gr.addPlot(row=2, col=0)
            self.axPath.setLabel("bottom", "x (mm)")
            self.axPath.setLabel("left", "z, acoustic (mm)")
            self.axPath.setAspectLocked(True)
            pth = model.arm_path_mm()
            if pth is not None:
                self.axPath.plot(pth[:, 0], pth[:, 2], pen=pg.mkPen((120, 120, 120)))
            self.pathDot = self.axPath.plot([], [], pen=None, symbol="o", symbolBrush="r", symbolSize=9)
            gr.ci.layout.setRowStretchFactor(0, 2)
            gr.ci.layout.setRowStretchFactor(1, 2)
            gr.ci.layout.setRowStretchFactor(2, 2)
            self.axSc.scene().sigMouseClicked.connect(self._clicked)
            # signals
            self.cbPhase.currentTextChanged.connect(self.select_phase)
            self.cbEvent.currentTextChanged.connect(self.select_event)
            self.spPulse.valueChanged.connect(self.set_pulse)
            self.slider.valueChanged.connect(self.set_pulse)
            self.spRow.valueChanged.connect(self.set_row)
            self.chDiff.toggled.connect(self._set_diff)
            self.chTrace.toggled.connect(self._set_trace)
            self.resize(1500, 900)

        # ---- selection ----
        def select_phase(self, name: str) -> None:
            if not name or name == self.phase:
                return
            self.phase = name
            if self.cbPhase.currentText() != name:
                self.cbPhase.setCurrentText(name)
            self.wphase = model.wave_phase(name)
            evs = model.wave_events(self.wphase) if self.wphase else []
            keep = self.event if self.event in evs else (evs[0] if evs else None)
            self.event = None
            self.cbEvent.blockSignals(True)
            self.cbEvent.clear()
            self.cbEvent.addItems(evs)
            self.cbEvent.blockSignals(False)
            if keep is not None:
                self.select_event(keep, force=True)
            else:
                self._load_timeline()
                self.status.setText(f"{name}: no waveforms here or in its reference phase")

        def select_event(self, name: str, force: bool = False) -> None:
            if not name or (name == self.event and not force):
                return
            self.event = name
            if self.cbEvent.currentText() != name:
                self.cbEvent.blockSignals(True)
                self.cbEvent.setCurrentText(name)
                self.cbEvent.blockSignals(False)
            n = model.n_pulses(self.wphase, name)
            for w in (self.spPulse, self.slider):
                w.blockSignals(True)
                w.setRange(0, max(0, n - 1))
                w.blockSignals(False)
            self._load_timeline()
            self.set_pulse(min(self.i, n - 1), force=True)
            self.fit_levels()
            self.axImg.autoRange()

        def _load_timeline(self) -> None:
            self.status.setText("computing the score timeline ...")
            app.processEvents()
            ev = self.event if self.event in model.view(self.phase).event_names else model.view(self.phase).event_names[0]
            self.tl = tl = model.timeline(self.phase, ev)
            self.scCurve.setData(tl["t_s"], np.maximum(tl["score"], 1.0))
            if tl["threshold"] is not None:
                self.thrLine.setValue(np.log10(max(tl["threshold"], 1.0)))
                self.thrLine.show()
            else:
                self.thrLine.hide()
            self.trCurveMo.setData(tl["t_s"], tl["trans_mm"])
            self.rotCurveMo.setData(tl["t_s"], tl["rot_deg"])
            self.axSc.setTitle(f"{self.phase}: {tl['note']}" + (f"; threshold k={THRESHOLD_K:g}" if tl["threshold"] else ""),
                               size="9pt")
            self.axSc.autoRange()

        def set_pulse(self, i: int, force: bool = False) -> None:
            if self.event is None or self.wphase is None:
                return
            n = model.n_pulses(self.wphase, self.event)
            i = int(np.clip(i, 0, n - 1))
            if i == self.i and not force:
                return
            self.i = i
            for w in (self.spPulse, self.slider):
                w.blockSignals(True)
                w.setValue(i)
                w.blockSignals(False)
            self.redraw()

        def set_row(self, r: int) -> None:
            self.row = int(r)
            self.redraw()

        def _set_diff(self, on: bool) -> None:
            self.diff = bool(on)
            self.redraw()
            self.fit_levels()

        def _set_trace(self, on: bool) -> None:
            self.show_trace = bool(on)
            self.axTr.setVisible(self.show_trace)
            self.redraw()

        # ---- drawing ----
        def record(self) -> np.ndarray:
            rec = model.pulse(self.wphase, self.event, self.i).astype(np.int32)       # (n_ch, n_samples)
            if self.diff:
                ref = model.reference(self.phase, self.event)[0]
                if ref is not None:
                    rec = rec - ref.astype(np.int32)
            return rec

        def redraw(self) -> None:
            if self.event is None or self.wphase is None:
                return
            rec = self.record()
            raw = model.pulse(self.wphase, self.event, self.i)
            t = model.time_us(self.wphase, self.event)
            n_ch = rec.shape[0]
            self.img.setImage(rec.T.astype(np.float32), autoLevels=False)
            dt = t[1] - t[0] if len(t) > 1 else 1.0
            self.img.setRect(QtCore.QRectF(t[0], -0.5, t[-1] - t[0] + dt, n_ch))
            el = model.rf.channels.element
            step = max(1, n_ch // 10)
            self.axImg.getAxis("left").setTicks([[(r, f"{r} ({el[r]})") for r in range(0, n_ch, step)]])
            self.rowLine.setValue(self.row)
            self.lbRow.setText(f"element {el[self.row]}")
            if self.show_trace:
                self.trCurve.setData(t, rec[self.row])
            ref = model.reference(self.phase, self.event)[0]
            sc = float(vpets.sq_distance(raw[None], ref)[0]) if ref is not None and ref.shape == raw.shape else np.nan
            a = np.abs(raw.astype(np.int32))
            pw = np.mean(raw.astype(np.float64) ** 2, axis=0)
            tl = self.tl
            msg = (f"{self.wphase} / {self.event}  pulse {self.i} of {model.n_pulses(self.wphase, self.event)}   "
                   f"score {sc:.4g}   peak {int(a.max())}/{full}   clipped {int(np.sum(a >= full))}   "
                   f"largest echo {t[int(np.argmax(pw))]:.1f} us")
            j = np.flatnonzero(tl["idx"] == self.i) if self.wphase == self.phase else np.zeros(0, int)
            if j.size:
                j = int(j[0])
                for mk in self.marks:
                    mk.setValue(tl["t_s"][j])
                    mk.show()
                msg += f"   t {tl['t_s'][j]:.3f} s   logged |p| {tl['trans_mm'][j]:.3f} mm, rot {tl['rot_deg'][j]:.3f} deg"
                self.pathDot.setData([tl["p_mm"][j, 0]], [tl["p_mm"][j, 2]])
            else:
                for mk in self.marks:
                    mk.hide()
                if self.wphase != self.phase:
                    msg += f"   (waveforms of the reference phase {self.wphase}; {self.phase} has none)"
            if self.diff:
                msg += "   [difference from reference]"
            self.status.setText(msg)

        def fit_levels(self) -> None:
            if self.event is None or self.wphase is None:
                return
            m = float(np.abs(self.record()).max()) or 1.0
            self.lut.setLevels(-m, m)

        def reset_views(self) -> None:
            for ax in (self.axImg, self.axSc, self.axMo, self.axPath):
                ax.autoRange()

        def _clicked(self, ev) -> None:
            vb = self.axSc.getViewBox()
            if not self.axSc.sceneBoundingRect().contains(ev.scenePos()):
                return
            x = vb.mapSceneToView(ev.scenePos()).x()
            tl = self.tl
            if not len(tl["t_s"]):
                return
            j = int(np.nanargmin(np.abs(tl["t_s"] - x)))
            if tl["idx"][j] >= 0 and self.wphase == self.phase:
                self.set_pulse(int(tl["idx"][j]))

        # ---- keys ----
        def key(self, name: str, shift: bool = False) -> None:
            step = BIG_STEP if shift else 1
            if name in ("right", "d"):
                self.set_pulse(self.i + step)
            elif name in ("left", "a"):
                self.set_pulse(self.i - step)
            elif name == "home":
                self.set_pulse(0)
            elif name == "end":
                self.set_pulse(10 ** 12)
            elif name in ("pgdown", "pgup"):
                k = model.phases.index(self.phase) + (1 if name == "pgdown" else -1)
                self.select_phase(model.phases[k % len(model.phases)])
            elif name == "e":
                n = self.cbEvent.count()
                if n:
                    self.select_event(self.cbEvent.itemText((self.cbEvent.currentIndex() + 1) % n))
            elif name == "x":
                self.chDiff.setChecked(not self.diff)
            elif name == "t":
                self.chTrace.setChecked(not self.show_trace)
            elif name == "f":
                self.fit_levels()
            elif name == "r":
                self.reset_views()
            elif name in ("q", "esc"):
                self.close()

        def keyPressEvent(self, ev) -> None:
            names = {Qt.Key.Key_Right: "right", Qt.Key.Key_Left: "left", Qt.Key.Key_Home: "home", Qt.Key.Key_End: "end",
                     Qt.Key.Key_PageDown: "pgdown", Qt.Key.Key_PageUp: "pgup", Qt.Key.Key_Escape: "esc"}
            name = names.get(ev.key()) or ev.text().lower()
            if name:
                self.key(name, bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier))
            else:
                super().keyPressEvent(ev)

    w = RunWindow()
    if phase is None:
        tests = [p for p in model.phases if model.view(p).role == "test"]
        phase = tests[0] if tests else model.phases[0]
    if phase not in model.phases:
        raise SystemExit(f"--phase {phase!r}: choose {model.phases}")
    w.i = int(pulse)
    w.select_phase(phase)
    if event is not None:
        if event not in model.wave_events(w.wphase or phase):
            raise SystemExit(f"--event {event!r}: choose {model.wave_events(w.wphase or phase)}")
        w.select_event(event)
    w.set_pulse(int(pulse), force=True)
    return w


def build_curve_window(curves: list[dict]):
    """:param curves: checkout_curves output
    :type curves: list of dict
    :returns: window (not shown)
    :rtype: pyqtgraph GraphicsLayoutWidget
    """
    pg, QtCore, QtWidgets, app = _qt()
    w = pg.GraphicsLayoutWidget()
    w.setWindowTitle("checkout curves -- view_data")
    for i, c in enumerate(curves):
        ax = w.addPlot(row=i, col=0, title=c["title"])
        ax.plot(c["x"], c["y"], pen=pg.mkPen("y"))
        if c.get("hline") is not None:
            ax.addItem(pg.InfiniteLine(angle=0, pos=float(c["hline"]), pen=pg.mkPen("r", style=QtCore.Qt.PenStyle.DashLine)))
        ax.setLabel("bottom", c["xlabel"])
        ax.setLabel("left", c["ylabel"])
    w.resize(900, 300 * max(1, len(curves)))
    return w


def _exec(w) -> None:
    pg, QtCore, QtWidgets, app = _qt()
    w.show()
    app.exec()


def open_run(path: str, args: argparse.Namespace) -> None:
    print(run_summary(path))
    if args.summary:
        return
    m = RunModel(path)
    try:
        _exec(build_run_window(m, args.phase, args.event, args.pulse))
    finally:
        m.close()


def main(argv: list | None = None, ask=input) -> int:
    """:param argv: arguments (default sys.argv[1:])
    :type argv: list or None
    :param ask: prompt function (folder: which run to open)
    :type ask: callable
    :returns: exit code
    :rtype: int
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="run file (.h5), folder of run files, checkout JSON or checkout folder")
    ap.add_argument("--summary", action="store_true", help="print and exit, no window")
    ap.add_argument("--open", type=int, default=None, help="folder: open run number N of the table")
    ap.add_argument("--phase", default=None, help="initial phase")
    ap.add_argument("--event", default=None, help="initial event")
    ap.add_argument("--pulse", type=int, default=0, help="initial pulse")
    args = ap.parse_args(argv)
    path = os.path.abspath(os.path.expanduser(args.path))
    kind = kind_of(path)
    if kind == "run":
        open_run(path, args)
    elif kind == "folder":
        rows = folder_rows(path)
        print(folder_table(rows))
        n = args.open
        if n is None and not args.summary:
            try:
                ans = ask("open which # (Enter quits)? ").strip()
            except EOFError:
                ans = ""
            n = int(ans) if ans.isdigit() else None
        if n is not None:
            if not 1 <= n <= len(rows):
                raise SystemExit(f"--open {n}: choose 1..{len(rows)}")
            print()
            open_run(rows[n - 1]["path"], args)
    else:
        paths = [path] if kind == "checkout" else checkout_files_in(path)
        print(checkout_text(paths))
        curves = checkout_curves(paths)
        if curves and not args.summary:
            _exec(build_curve_window(curves))
    return 0


if __name__ == "__main__":
    sys.exit(main())
