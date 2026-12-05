"""One HDF5 file per run: writer and reader. Analysis scripts read only these files.

Layout (all times s, lengths m, angles rad; waveforms int16 ADC counts)::

    /                         attrs: schema, created_utc, experiment, run_name, script, aborted
                                     (True from creation until a clean RunWriter.close: a file a
                                     crash left open reads as aborted), abort_reason (NOT_CLOSED_REASON
                                     until close), closed_utc (written by close only), git (JSON:
                                     sukesChip = the checkout histotripsy was imported from, with
                                     branch; armctl/treatment_script commit + dirty), module_sha256
                                     (JSON: VPETS_motion_comp .py imported at creation -> sha256),
                                     versions (JSON), params (JSON), devices (JSON),
                                     array_info (JSON), timing (JSON: start_latency_s and
                                     result_latency_s ASSUMED by this run; sync reads them)
    /calibration              attrs: json (calibration.json text as used)
    /channels/                element (n_ch,) devIdx of each waveform row, xyz_m (n_ch, 3) in A,
                              board (n_ch,), sync_lag (n_ch,) ticks
    /phases/<name>/           attrs: role ("reference" | "test" | "drift" | ...), reference_phase, prf_hz,
                                     events_json, event_names (JSON), program, n_iter_per_segment,
                                     n_segments, stream_result (JSON), trajectory_meta (JSON),
                                     mode ("raw" | "live"), trajectory_sha256 (geometry.trajectory_hash),
                                     move_mode ("servo" | "move_pose"; absent in older files = "servo"),
                                     settle (JSON: {} or {"settle_s", "t0", "t1"}, the still wait at
                                     home before the phase started, host perf_counter; absent in
                                     older files = none)
        wfs/<event>           (n_iter, n_ch, n_samples) int16, chunk = one pulse
        event_index           (n_pulses,) uint8   pulses in firing order (iteration-major)
        iteration             (n_pulses,) int64   iteration within the phase
        segment               (n_pulses,) int32
        board_t               (n_pulses, n_ch) float64  raw per-channel CLOCK_MONOTONIC stamps
        segments/             host_t_before, host_t_after, host_t_done (n_seg,), n_iter, first_pulse,
                              complete (n_seg,)
        pages/                host_t, n, segment (n_pages,)
        marks                 (k, 3) [host perf_counter, plsN, segment] realtime-marker arrivals
        extra/<key>           per-pulse board metadata (reclen, gain_db, steering_m) and, for
                              synthetic runs, true_host_fire_t / true_p / true_R
        trajectory/           p_m (n, 3), rotvec (n, 3), mark (n,), tcp (n, 6); attrs rate_hz
        live/                 LIVE test phases (no wfs): host_t (n,) perf_counter at each result's
                              arrival, pls_n (n,), board_vals (n, n_boards, 10) float32 = each
                              board's f[] (f[reg] per channel, f[8] board sum; NaN = no result),
                              ch_vals (n, n_ch) float32 (stored-channel order), score (n,) float64
                              = sum of board f[8]. Appended while the segment runs (every
                              config.LIVE_FLUSH_S); attrs streamed, n_flushed, host_t_before /
                              host_t_after (the segment's executeCommand bracket), complete (False
                              until the segment returned whole: an aborted phase keeps every
                              result up to the abort and stays complete = False)
        moves/                move_pose phases (exp1 staircases, STAIR_MOVE_MODE "move_pose"), one
                              row per blocking move in plan order: target_tcp (n, 6), target_p_m,
                              target_rotvec (n, 3) commanded targets; level, hold_s, label
                              ("step" | "home"); start_tcp (n, 6) measured pose at issue; t_issue,
                              t_return (move_pose returned = settled), hold_t0 (= t_return), hold_t1
                              (n,) host perf_counter, NaN = not reached. attrs (JSON): speed_m_s,
                              accel_m_s2, settle, initial_hold_s/_t0/_t1, duration_bound_s,
                              bound_note, n_planned, n_returned, reason, t_start, t_done,
                              array_end_t, arm_finished_before_array_end (False = moves continued
                              after the last pulse, warned at run time). An arm-still phase in
                              this mode (reference, drift) has n = 0 rows: no motion command was
                              sent. trajectory/ of a move_pose phase is the servo-equivalent
                              nominal path (same targets), never streamed
        live_reference/       LIVE reference phases: wf (n_ch, n_samples) int16 loaded on the
                              boards; attrs index (pulse in this phase), rule, n_set, subsampled,
                              n_candidates, p_m, rotvec (pose estimate used at acquisition);
                              datasets set_idx, d_set (host int64 distances of the set to wf,
                              reference excluded: the threshold rule's input)
        mref_reference/       MODE_MREF capture phases (common/mref.py): indices (K,) captured pulse
                              loaded into slot k; wf (K, n_ch, n_samples) int16 = those pulses; the
                              chooser's other arrays (e.g. d_sub, p_m, rotvec) and scalars as attrs
        frames/               MODE_MREF treatment phases: one row per frame as the controller logged
                              it (keys are the controller's; treat.py documents them); appended while
                              the segment runs; attrs streamed, n_flushed, complete, controller_errors
        board_fires/          synthetic treatment phases: what the emulated boards fired (frame, loc,
                              partition, offset_mm, host_t), kept apart from the controller's log
        steer_readback/       MODE_MREF treatment phases with the steering readback (common/mref.py):
                              board, pulse, steering_idx, steering_m (n, 3) m, board_t per record
                              (synthetic: also syn_frame, the frame it fired on); attr info (JSON:
                              records, expected, page_timeout, aborted, partial; mref.readback_info)
                              DRIFT phases (role "drift", mode "live", config.ROLE_DRIFT): laid
                              out as a raw phase (wfs/<event>, board_t, ...), no live/; their
                              reference_phase names the live reference phase
    /arm_log/                 host_t, ctrl_t, seq (n,), actual_tcp, commanded_tcp (NaN = none: no servo
                              setpoint in effect, which includes every packet of a move_pose phase), qd (n, 6),
                              p_m (n, 3), rotvec (n, 3) phantom state in A from actual_tcp;
                              logger_lag_s (n,) float32 = logger copy time - host_t (absent in
                              older files); attrs packet_report (JSON)
    /diagnostics/main_loop_stalls/  host_t (k,) perf_counter start and dur_s (k,) of every array
                              run_segment pump-loop iteration > config.LOOP_STALL_S (first
                              LOOP_STALL_MAX kept); attrs threshold_s, n_total, n_iterations,
                              max_s, max_stored. Absent in older files

The reference set of a test phase is the phase named in its ``reference_phase`` attribute.
"""

from __future__ import annotations

import atexit
import datetime
import errno
import importlib.metadata
import json
import os
import platform
import subprocess
import sys

import h5py
import numpy as np

from . import config as C
from .array_io import ChannelMap, EventSpec, SegmentData, events_from_json, events_to_json

SCHEMA = "vpets_in_vitro_2026/run/2"
READABLE_SCHEMAS = ("vpets_in_vitro_2026/run/1", SCHEMA)   # /2 adds modes, live/, live_reference/, timing, hashes
PACKAGES = ("numpy", "scipy", "h5py", "histotripsy", "armctl", "rtde", "PySide6")


def git_info(repo: str) -> dict:
    """Commit and dirty flag of a repository (read-only git calls).

    :param repo: repository path
    :type repo: str
    :returns: {"commit", "dirty", "path"}; commit None if unavailable
    :rtype: dict
    """
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain")
    return {"path": repo, "commit": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


NOT_CLOSED_REASON = "not closed (process ended before RunWriter.close)"   # abort_reason until close()


_NO_HARD_LINKS = (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM)   # os.link on exFAT: macOS ENOTSUP, Linux EPERM


def link_into_place(tmp: str, final: str) -> None:
    """Give the finished file ``tmp`` the name ``final`` without ever replacing an existing file.

    os.link refuses an existing ``final`` atomically and leaves ``tmp`` in place. ExFAT (the external
    T7 data drive) has no hard links; there the fallback checks ``final`` is absent, then renames
    ``tmp`` onto it, so ``tmp`` is gone afterwards. Check-then-rename is not atomic against a second
    writer of the same name; acceptable because each final name has one writer.

    :param tmp: finished temp file on the same filesystem as ``final``
    :type tmp: str
    :param final: final name
    :type final: str
    :rtype: None
    :raises FileExistsError: ``final`` exists (``tmp`` is left in place)
    """
    try:
        os.link(tmp, final)
    except FileExistsError:
        raise
    except OSError as e:
        if e.errno not in _NO_HARD_LINKS:
            raise
        if os.path.lexists(final):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), final) from None
        os.rename(tmp, final)


def write_linked(path: str, write, binary: bool = False) -> str:
    """Write through ``write(fileobj)`` to a hidden temp name beside ``path``, then link_into_place:
    the final name appears only complete, and an existing file is never replaced (FileExistsError).
    The temp name is removed either way.

    :param path: final name
    :type path: str
    :param write: callable taking the open file object
    :type write: callable
    :param binary: open the temp file "xb" (else "x", text)
    :type binary: bool
    :returns: path
    :rtype: str
    :raises FileExistsError: ``path`` exists
    """
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "xb" if binary else "x") as f:
            write(f)
        link_into_place(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


EXIT_ABORT_NOTE = ("process exited before the script's own cleanup ran (e.g. the Transducer's "
                   "sys.exit inside a Qt slot after BACKEND LINK CLOSED); written by an atexit handler")


class ExitRecord:
    """A JSON record (write_linked, so never replacing a file) written exactly once: by
    :meth:`write`, or at interpreter exit if that never ran.

    The Transducer ends a run on a lost backend link from its command-completion QTimer slot
    (SC server/arrayServer.py ``_pump_command_completion`` -> ``terminateProgram`` ->
    ``sys.exit(1)``). A SystemExit raised inside a PySide6 slot exits the process from C++
    (PyErr_Print): atexit handlers run, no ``finally`` in the script's frames does. The atexit
    fallback sets ``rec["aborted"]`` (EXIT_ABORT_NOTE when still None) before writing.

    :param path: final name
    :type path: str
    :param rec: the record, mutated by the caller until written
    :type rec: dict
    """

    def __init__(self, path: str, rec: dict) -> None:
        self.path, self.rec, self.written = path, rec, False
        atexit.register(self._at_exit)

    def write(self) -> str:
        """Write the record now (no-op after the first call) and drop the atexit fallback.

        :returns: path
        :rtype: str
        """
        if not self.written:
            self.written = True
            atexit.unregister(self._at_exit)
            write_linked(self.path, lambda f: json.dump(self.rec, f, indent=1, default=str))
        return self.path

    def _at_exit(self) -> None:
        if not self.written:
            if self.rec.get("aborted") is None:
                self.rec["aborted"] = EXIT_ABORT_NOTE
            self.write()
            print(f"[exit] record written at exit: {self.path}", flush=True)


def module_hashes(root: str = C.EXP_DIR) -> dict:
    """sha256 of every imported module whose file lies under ``root`` (this experiment's code as it
    ran; the treatment_script git commit alone misses uncommitted edits).

    :param root: directory whose modules count
    :type root: str
    :returns: path relative to ``root`` -> sha256 hex
    :rtype: dict
    """
    import hashlib
    root = os.path.realpath(root)
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        f = os.path.realpath(f)
        if os.path.commonpath([f, root]) != root or not os.path.isfile(f):
            continue
        with open(f, "rb") as fh:
            out[os.path.relpath(f, root)] = hashlib.sha256(fh.read()).hexdigest()
    return dict(sorted(out.items()))


def histotripsy_git() -> dict:
    """git state of the checkout ``histotripsy`` was actually imported from (a worktree, e.g. the
    partition branch, is not C.SUKESCHIP_REPO).

    :returns: {"path", "commit", "dirty", "branch", "histotripsy_file"}; commit None if not in git
    :rtype: dict
    """
    try:
        import histotripsy
        hfile = os.path.realpath(histotripsy.__file__)
    except ImportError:
        return {"path": None, "commit": None, "dirty": None, "branch": None, "histotripsy_file": None}
    repo = os.path.dirname(os.path.dirname(hfile))                                       # <repo>/histotripsy/__init__.py
    try:
        top = subprocess.run(["git", "-C", repo, "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             timeout=10, check=True).stdout.strip()
        branch = subprocess.run(["git", "-C", top, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                                text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        top, branch = repo, None
    return {**git_info(top), "branch": branch, "histotripsy_file": hfile}


def versions() -> dict:
    """:returns: Python and package versions
    :rtype: dict
    """
    out = {"python": sys.version, "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def day_dir(base: str = C.SAVE_DIR, when: datetime.datetime | None = None) -> str:
    """``<base>/<ddMonyy>`` (treatment_script CLAUDE.md 3 layout), created if missing.

    :param base: save root
    :type base: str
    :param when: date, default today
    :type when: datetime or None
    :returns: directory
    :rtype: str
    """
    d = os.path.join(base, (when or datetime.datetime.now()).strftime("%d%b%y"))
    os.makedirs(d, exist_ok=True)
    return d


def new_run_path(experiment: str, tag: str = "", base: str = C.SAVE_DIR, directory: str | None = None) -> str:
    """A fresh, non-existing run-file path ``<day_dir(base)>/<experiment>_<tag>_<HHMMSS>.h5``, or
    in ``directory`` as given (an --out-dir: run_motion_comp.py already passes a dated folder).

    :param experiment: experiment name, e.g. "exp1"
    :type experiment: str
    :param tag: free label
    :type tag: str
    :param base: save root (a day folder is added)
    :type base: str
    :param directory: exact folder, created if missing (None: day_dir(base))
    :type directory: str or None
    :returns: path
    :rtype: str
    """
    if directory is not None:
        os.makedirs(directory, exist_ok=True)
    d = day_dir(base) if directory is None else directory
    stem = "_".join(s for s in (experiment, tag, datetime.datetime.now().strftime("%H%M%S")) if s)
    path = os.path.join(d, stem + ".h5")
    k = 1
    while os.path.exists(path):
        path = os.path.join(d, f"{stem}_{k}.h5")
        k += 1
    return path


def paired_tag(motion_id: str, mode: str, prf_hz: float) -> str:
    """File-name tag shared by the LIVE and RAW runs of one trajectory: ``<motion>_<mode>_<prf>hz``.

    :param motion_id: names the commanded path (e.g. "axial_r1"); identical for the pair
    :type motion_id: str
    :param mode: "live" or "raw"
    :type mode: str
    :param prf_hz: rate, Hz
    :type prf_hz: float
    :returns: tag
    :rtype: str
    """
    if mode not in C.MODES:
        raise ValueError(f"mode {mode!r} not in {C.MODES}")
    if "_" in mode or not motion_id or any(ch in motion_id for ch in "/ "):
        raise ValueError(f"bad motion id {motion_id!r}")
    return f"{motion_id}_{mode}_{prf_hz:g}hz"


def paired_run_path(experiment: str, motion_id: str, mode: str, prf_hz: float, base: str = C.SAVE_DIR) -> str:
    """``new_run_path(experiment, paired_tag(...))``: e.g. save_data/13Nov26/exp1_axial_r1_live_100hz_101502.h5.

    :returns: fresh path
    :rtype: str
    """
    return new_run_path(experiment, paired_tag(motion_id, mode, prf_hz), base)


def parse_paired_name(path: str, experiment: str | None = None) -> dict:
    """Inverse of paired_run_path for the parts after the experiment name.

    :param path: run file path
    :type path: str
    :param experiment: experiment prefix to strip first (needed when it contains "_")
    :type experiment: str or None
    :returns: {"motion_id", "mode", "prf_hz"} or {} if the name does not follow the pattern
    :rtype: dict
    """
    import re
    stem = os.path.splitext(os.path.basename(path))[0]
    if experiment and stem.startswith(experiment + "_"):
        stem = "_" + stem[len(experiment) + 1:]
    m = re.search(r"_(?P<motion>[^/]+?)_(?P<mode>live|raw)_(?P<prf>[0-9.]+)hz(?:_\d{6})?(?:_\d+)?$", stem)
    return {"motion_id": m["motion"], "mode": m["mode"],
            "prf_hz": float(m["prf"])} if m else {}


def check_pair(path_a: str, path_b: str) -> dict:
    """Do two run files share the commanded paths phase by phase (trajectory_sha256)?

    ``same_paths`` needs IDENTICAL phase-name lists (same order) and equal, non-empty hashes
    for every phase; a file missing a phase (e.g. an aborted run) does not pair.

    :param path_a: run file
    :type path_a: str
    :param path_b: run file
    :type path_b: str
    :returns: {"same_paths": bool, "phases": {name: (hash_a, hash_b)}, "unmatched": names in only
        one file, "mismatched": names whose hashes differ, "modes": (a, b), "aborted": (a, b)}
    :rtype: dict
    """
    with RunFile(path_a) as a, RunFile(path_b) as b:
        na, nb = a.phase_names, b.phase_names
        names = [n for n in na if n in nb]
        ph = {n: (a.phase(n).trajectory_hash, b.phase(n).trajectory_hash) for n in names}
        modes = ({a.phase(n).mode for n in na}, {b.phase(n).mode for n in nb})
        aborted = (bool(a.attrs.get("aborted")), bool(b.attrs.get("aborted")))
    unmatched = sorted(set(na) ^ set(nb))
    mismatched = [n for n, (x, y) in ph.items() if not x or x != y]
    same = bool(names) and na == nb and not mismatched
    return {"same_paths": same, "phases": ph, "unmatched": unmatched, "mismatched": mismatched,
            "modes": tuple(sorted(m)[0] if len(m) == 1 else sorted(m) for m in modes), "aborted": aborted}


def motion_id(name: str, trajectories) -> str:
    """Motion id unique to the commanded paths: ``<name>-<first 8 hex of the hash of every
    phase's trajectory_hash>``; use it in paired_tag so a constant name cannot pair different motions.

    :param name: human label (no "_", "/", " ")
    :type name: str
    :param trajectories: the phases' trajectories, in phase order
    :type trajectories: list of geometry.Trajectory
    :returns: id
    :rtype: str
    """
    import hashlib
    from .geometry import trajectory_hash
    if any(ch in name for ch in "_/ ") or not name:
        raise ValueError(f"bad motion name {name!r}")
    h = hashlib.sha256("".join(trajectory_hash(t) for t in trajectories).encode()).hexdigest()[:8]
    return f"{name}-{h}"


def _truncate(ds: h5py.Dataset, n: int) -> bool:
    """Shrink axis 0 to ``n`` rows; True if rows were dropped."""
    if ds.shape[0] > n:
        ds.resize(n, axis=0)
        return True
    return False


def _append(ds: h5py.Dataset, data: np.ndarray) -> None:
    n = ds.shape[0]
    ds.resize(n + len(data), axis=0)
    ds[n:] = data


def _ext(grp: h5py.Group, name: str, data: np.ndarray, chunk_rows: int | None = None) -> None:
    """Create-or-append an extendable dataset along axis 0."""
    data = np.asarray(data)
    if name in grp:
        _append(grp[name], data)
        return
    chunks = (chunk_rows or max(1, min(len(data), 1024)),) + data.shape[1:] if len(data) else True
    grp.create_dataset(name, data=data, maxshape=(None,) + data.shape[1:], chunks=chunks)


class RunWriter:
    """Writes one run file incrementally; refuses to replace an existing file.

    :param path: new file path
    :type path: str
    :param experiment: experiment name
    :type experiment: str
    :param params: run parameters (JSON-able)
    :type params: dict
    :param calibration: calibration dict as used
    :type calibration: dict
    :param channels: stored channels
    :type channels: ChannelMap
    :param devices: which devices were real/fake (JSON-able)
    :type devices: dict
    """

    def __init__(self, path: str, *, experiment: str, params: dict, calibration: dict, channels: ChannelMap,
                 devices: dict, script: str | None = None) -> None:
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists; run files are never overwritten")
        self.path = path
        self.f = h5py.File(path, "x")
        a = self.f.attrs
        a["schema"] = SCHEMA
        a["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        a["experiment"] = experiment
        a["run_name"] = os.path.splitext(os.path.basename(path))[0]
        a["script"] = script or os.path.abspath(sys.argv[0])
        a["aborted"] = True                                                              # until a clean close()
        a["abort_reason"] = NOT_CLOSED_REASON
        a["git"] = json.dumps({"sukesChip": histotripsy_git(), "armctl": git_info(C.ARMCTL_REPO),
                               "treatment_script": git_info(os.path.dirname(C.EXP_DIR))})
        a["module_sha256"] = json.dumps(module_hashes())
        a["versions"] = json.dumps(versions())
        a["params"] = json.dumps(params, default=_json_default)
        a["devices"] = json.dumps(devices, default=_json_default)
        a["array_info"] = "{}"
        a["timing"] = json.dumps({"start_latency_s": C.START_LATENCY_S, "result_latency_s": C.RESULT_LATENCY_S})
        self.f.create_group("calibration").attrs["json"] = json.dumps(calibration)
        g = self.f.create_group("channels")
        if channels.reg_idx is not None:
            g["reg_idx"] = np.asarray(channels.reg_idx)
        g.attrs["tx_dead"] = np.asarray(channels.tx_dead, np.int64)
        g["element"], g["xyz_m"], g["board"], g["sync_lag"] = (channels.element, channels.xyz_m, channels.board,
                                                              channels.sync_lag)
        self.n_ch = len(channels)
        self._live_streamed: dict = {}
        self.f.create_group("phases", track_order=True)
        self.f.flush()

    def set_json_attr(self, key: str, value) -> None:
        """:param key: root attribute
        :type key: str
        :param value: JSON-able value
        :type value: object
        """
        self.f.attrs[key] = json.dumps(value, default=_json_default)

    def begin_phase(self, name: str, role: str, events: list[EventSpec], prf_hz: float, program: str,
                    n_iter_per_segment: int, n_segments: int, trajectory=None, tcp: np.ndarray | None = None,
                    reference_phase: str = "", mode: str = C.MODE_RAW, move_mode: str = "servo",
                    settle: dict | None = None) -> None:
        """Create a phase group.

        :param name: phase name
        :type name: str
        :param role: "reference", "test", or anything else
        :type role: str
        :param events: events per iteration
        :type events: list of EventSpec
        :param prf_hz: iteration rate, Hz
        :type prf_hz: float
        :param program: loop name
        :type program: str
        :param n_iter_per_segment: iterations per segment
        :type n_iter_per_segment: int
        :param n_segments: planned segments
        :type n_segments: int
        :param trajectory: commanded phantom trajectory
        :type trajectory: geometry.Trajectory or None
        :param tcp: commanded TCP poses, (n, 6)
        :type tcp: ndarray or None
        :param reference_phase: phase holding this phase's reference set
        :type reference_phase: str
        :param mode: "raw" or "live"
        :type mode: str
        :param move_mode: how the arm moved: "servo" (stream) or "move_pose" (blocking moves)
        :type move_mode: str
        :param settle: the still wait before this phase (session._settle_still), stored as attr "settle"
        :type settle: dict or None, {"settle_s", "t0", "t1"} (s, host perf_counter); None = no wait
        """
        g = self.f["phases"].create_group(name)
        a = g.attrs
        a["role"], a["reference_phase"], a["prf_hz"], a["program"] = role, reference_phase, prf_hz, program
        a["events_json"] = events_to_json(events)
        a["event_names"] = json.dumps([e.name for e in events])
        a["n_iter_per_segment"], a["n_segments"] = n_iter_per_segment, n_segments
        a["stream_result"] = "{}"
        a["trajectory_meta"] = json.dumps(trajectory.meta if trajectory is not None else {}, default=_json_default)
        a["mode"] = mode
        a["move_mode"] = move_mode
        a["settle"] = json.dumps(settle or {}, default=_json_default)
        if trajectory is not None:
            from .geometry import trajectory_hash
            a["trajectory_sha256"] = trajectory_hash(trajectory)
        else:
            a["trajectory_sha256"] = ""
        w = g.create_group("wfs")
        for e in events:
            w.create_dataset(e.name, shape=(0, self.n_ch, e.n_samples), maxshape=(None, self.n_ch, e.n_samples),
                             dtype=np.int16, chunks=(1, self.n_ch, e.n_samples))
        g.create_group("segments")
        g.create_group("pages")
        g.create_group("extra")
        if trajectory is not None:
            t = g.create_group("trajectory")
            t["p_m"], t["rotvec"], t["mark"] = trajectory.p, trajectory.rotvec, trajectory.mark
            t.attrs["rate_hz"] = trajectory.rate_hz
            if tcp is not None:
                t["tcp"] = tcp
        self.f.flush()

    def add_segment(self, phase: str, seg: SegmentData) -> None:
        """Append one segment, waveforms in WRITE_CHUNK_PULSES-pulse writes.

        :param phase: phase name
        :type phase: str
        :param seg: segment
        :type seg: SegmentData
        """
        g = self.f["phases"][phase]
        k = len(g["segments"]["n_iter"]) if "n_iter" in g["segments"] else 0
        it0 = g["iteration"][-1] + 1 if "iteration" in g and len(g["iteration"]) else 0
        if seg.extra.get("streamed"):
            # the sink wrote every pulse received; keep complete iterations only so every table agrees
            first0 = len(g["event_index"]) if "event_index" in g else 0
            K = len(seg.event_names)
            cut = False
            for e in seg.event_names:
                cut |= _truncate(g["wfs"][e], it0 + seg.n_iter)
            for ds in [g["board_t"]] if "board_t" in g else []:
                cut |= _truncate(ds, first0 + seg.n_iter * K)
            for ds in g["extra"].values():
                cut |= _truncate(ds, first0 + seg.n_iter * K)
            if cut:
                seg.complete = False
                g["segments"].attrs[f"seg{k}_partial"] = "truncated to complete iterations"
        first = len(g["event_index"]) if "event_index" in g else 0
        for name, arr in seg.wfs.items():
            ds = g["wfs"][name]
            for s in range(0, len(arr), C.WRITE_CHUNK_PULSES):
                _append(ds, arr[s:s + C.WRITE_CHUNK_PULSES])
        K = len(seg.event_names)
        _ext(g, "event_index", seg.event_index().astype(np.uint8))
        _ext(g, "iteration", (it0 + np.repeat(np.arange(seg.n_iter), K)).astype(np.int64))
        _ext(g, "segment", np.full(seg.n_pulses, k, np.int32))
        if len(seg.board_t) or "board_t" not in g:
            _ext(g, "board_t", np.asarray(seg.board_t, np.float64).reshape(-1, self.n_ch), chunk_rows=256)
        sg = g["segments"]
        for key, val in (("host_t_before", seg.host_t_before), ("host_t_after", seg.host_t_after),
                         ("host_t_done", seg.host_t_done), ("n_iter", seg.n_iter), ("first_pulse", first),
                         ("complete", seg.complete)):
            _ext(sg, key, np.array([val]))
        pg = g["pages"]
        _ext(pg, "host_t", np.asarray(seg.page_host_t, float))
        _ext(pg, "n", np.asarray(seg.page_n, np.int64))
        _ext(pg, "segment", np.full(len(seg.page_n), k, np.int32))
        marks = np.asarray(seg.marks, float).reshape(-1, 2)
        _ext(g, "marks", np.column_stack([marks, np.full(len(marks), k)]))
        for key, val in seg.extra.items():
            val = np.asarray(val)
            if val.ndim >= 1 and len(val) == seg.n_pulses and val.dtype != object:
                _ext(g["extra"], key, val)
            else:
                g["extra"].attrs[f"seg{k}_{key}"] = json.dumps(val.tolist(), default=_json_default)
        if seg.live:
            if "mref_reference" in seg.live:
                self._write_mref_reference(g, seg.live["mref_reference"])
            elif "frames" in seg.live:
                fg = g.require_group("frames")
                n0 = self._live_streamed.pop(phase, {"n": 0})["n"]
                for key, val in seg.live["frames"].items():
                    arr = np.asarray(val)[n0:]
                    if len(arr) or key not in fg:
                        _ext(fg, key, arr, chunk_rows=256)
                sus = np.asarray(seg.live["frames"].get("suspect", ()), bool)
                if n0 and "suspect" in fg and len(fg["suspect"]) == len(sus):
                    fg["suspect"][:n0] = sus[:n0] | fg["suspect"][:n0]          # rows marked after streaming
                fg.attrs["complete"] = bool(seg.complete)
                fg.attrs["controller_errors"] = json.dumps(seg.live.get("controller_errors", []))
                if "board_fires" in seg.live:
                    bf = g.require_group("board_fires")
                    for key, val in seg.live["board_fires"].items():
                        _ext(bf, key, np.asarray(val))
                if "steer_readback" in seg.live:
                    self._write_readback(g, seg.live["steer_readback"], seg.live.get("steer_readback_info"))
            elif "reference" in seg.live:
                self._write_live_reference(g, seg.live["reference"])
            else:
                lg = g.require_group("live")
                n0 = self._live_streamed.pop(phase, {"n": 0})["n"]       # rows the live sink already wrote
                for key in ("host_t", "pls_n", "board_vals", "ch_vals", "score"):
                    if key in seg.live:
                        arr = np.asarray(seg.live[key])[n0:]
                        if len(arr) or key not in lg:
                            _ext(lg, key, arr, chunk_rows=256)
                lg.attrs["complete"] = bool(seg.complete)
        self.f.flush()

    def _write_live_reference(self, g: h5py.Group, info: dict) -> None:
        r = g.require_group("live_reference")
        for key in ("wf", "set_idx", "d_set", "candidates"):
            if key in info and info[key] is not None:
                r[key] = np.asarray(info[key])
        for key in ("index", "rule", "n_set", "subsampled", "n_candidates"):
            if key in info:
                r.attrs[key] = info[key]
        for key in ("p_m", "rotvec"):
            r.attrs[key] = np.asarray(info.get(key, [np.nan] * 3), float)

    def _write_mref_reference(self, g: h5py.Group, info: dict) -> None:
        r = g.require_group("mref_reference")
        for key, val in info.items():
            arr = np.asarray(val) if val is not None else None
            if arr is None:
                continue
            if arr.ndim >= 1 and arr.dtype != object:
                r[key] = arr
            else:
                r.attrs[key] = json.dumps(val, default=_json_default)

    def _write_readback(self, g: h5py.Group, rows: dict, info: dict | None) -> None:
        """Steering readback rows (common/mref.py) under g/steer_readback; info as attr "info" (JSON)."""
        rg = g.require_group("steer_readback")
        for key, val in rows.items():
            _ext(rg, key, np.asarray(val))
        if info is not None:
            rg.attrs["info"] = json.dumps(info)

    def frames_sink(self, phase: str):
        """A callable that appends treatment-frame rows to ``phase``/frames as they arrive, then
        flushes the file (live_sink's contract, for common/mref.py treatment phases).

        ``sink(chunk)``: chunk = {key: (n, ...) array} rows in frame order, continuing the phase,
        plus optionally the scalars "host_t_before", "host_t_after" and "retro_suspect" (row
        indices already written whose "suspect" is set in place: the controller marks the row
        before a detected fault after that row was streamed; treat.Controller), and, after an
        aborted segment, "steer_readback" rows with "steer_readback_info" (_write_readback).

        :param phase: phase name
        :type phase: str
        :returns: sink
        :rtype: callable
        """
        g = self.f["phases"][phase]
        state = self._live_streamed[phase] = {"n": 0}

        def sink(chunk: dict) -> None:
            fg = g.require_group("frames")
            if state["n"] == 0:
                fg.attrs["streamed"], fg.attrs["complete"] = True, False
            n = None
            for key, val in chunk.items():
                if key in ("host_t_before", "host_t_after"):
                    fg.attrs[key] = float(val)
                    continue
                if key == "retro_suspect":
                    for i in np.asarray(val, np.int64):
                        fg["suspect"][int(i)] = True
                    continue
                if key == "steer_readback":
                    self._write_readback(g, val, chunk.get("steer_readback_info"))
                    continue
                if key == "steer_readback_info":
                    continue
                arr = np.asarray(val)
                _ext(fg, key, arr, chunk_rows=256)
                n = len(arr)
            state["n"] += n or 0
            fg.attrs["n_flushed"] = state["n"]
            self.f.flush()
        return sink

    def pulse_sink(self, phase: str, events: list[EventSpec]):
        """A callable that appends streamed raw records to ``phase`` as they arrive.

        ``sink(stack, board_t, extra)``: stack (n, n_ch, L) int16 in firing order (continuing
        the phase's pulse count), board_t (n, n_ch), extra = per-pulse arrays (n, ...). Each
        event's rows are trimmed to its own length. Call add_segment with the streamed
        SegmentData afterwards for the tables and anchors.

        :param phase: phase name
        :type phase: str
        :param events: events per iteration
        :type events: list of EventSpec
        :returns: sink
        :rtype: callable
        """
        g = self.f["phases"][phase]
        K = len(events)
        state = {"n": int(sum(g["wfs"][e.name].shape[0] for e in events))}

        def sink(stack: np.ndarray, board_t: np.ndarray, extra: dict) -> None:
            n0 = state["n"]
            ks = (n0 + np.arange(len(stack))) % K
            for k, e in enumerate(events):
                rows = np.flatnonzero(ks == k)
                if len(rows):
                    _append(g["wfs"][e.name], np.ascontiguousarray(stack[rows, :, :e.n_samples]))
            _ext(g, "board_t", np.asarray(board_t, np.float64), chunk_rows=256)
            for key, val in extra.items():
                _ext(g["extra"], key, np.asarray(val))
            state["n"] = n0 + len(stack)
        return sink

    def live_sink(self, phase: str):
        """A callable that appends live results to ``phase``/live as they arrive, then flushes the
        file, so an aborted segment keeps them. add_segment afterwards writes only the rows the
        sink has not.

        ``sink(chunk)``: chunk = {"host_t", "pls_n", "board_vals", "ch_vals", "score"} (rows in
        arrival order, continuing the segment) and optionally the scalars "host_t_before",
        "host_t_after". Cost per call: one append per key + H5Fflush (~0.5 ms median for 100
        rows x 238 channels on the internal SSD; the T7 is unmeasured).

        :param phase: phase name
        :type phase: str
        :returns: sink
        :rtype: callable
        """
        g = self.f["phases"][phase]
        state = self._live_streamed[phase] = {"n": 0}

        def sink(chunk: dict) -> None:
            lg = g.require_group("live")
            if state["n"] == 0:
                lg.attrs["streamed"], lg.attrs["complete"] = True, False
                for key in ("host_t_before", "host_t_after"):
                    if key in chunk:
                        lg.attrs[key] = float(chunk[key])
            for key in ("host_t", "pls_n", "board_vals", "ch_vals", "score"):
                _ext(lg, key, np.asarray(chunk[key]), chunk_rows=256)
            state["n"] += len(chunk["host_t"])
            lg.attrs["n_flushed"] = state["n"]
            self.f.flush()
        return sink

    def write_moves(self, phase: str, rec: dict, **attrs) -> None:
        """Write a blocking-move phase's commanded targets and host times (layout: module docstring).

        :param phase: phase name
        :type phase: str
        :param rec: arm_io.MoveSequenceWorker.record()
        :type rec: dict
        :param attrs: more JSON-able attributes (array_end_t, arm_finished_before_array_end)
        :type attrs: dict
        """
        g = self.f["phases"][phase]
        if "moves" in g:
            raise RuntimeError(f"phase {phase}: moves already written")
        m = g.create_group("moves")
        for key, val in rec.items():
            if key == "attrs":
                continue
            if key == "label":
                m.create_dataset(key, data=np.asarray([str(v) for v in val], dtype=h5py.string_dtype()))
            else:
                m[key] = np.asarray(val, float)
        for key, val in {**rec.get("attrs", {}), **attrs}.items():
            m.attrs[key] = json.dumps(val, default=_json_default)
        self.f.flush()

    def end_phase(self, phase: str, stream_result: dict | None = None, **attrs) -> None:
        """:param phase: phase name
        :type phase: str
        :param stream_result: arm stream outcome
        :type stream_result: dict or None
        :param attrs: more JSON-able attributes
        :type attrs: dict
        """
        g = self.f["phases"][phase]
        g.attrs["stream_result"] = json.dumps(stream_result or {}, default=_json_default)  # noqa
        for k, v in attrs.items():
            g.attrs[k] = json.dumps(v, default=_json_default)
        self.f.flush()

    def write_arm_log(self, log, frames=None, report: dict | None = None) -> None:
        """:param log: pose log
        :type log: arm_io.PoseLog
        :param frames: frames for the derived phantom state (None skips it)
        :type frames: geometry.Frames or None
        :param report: packet report
        :type report: dict or None
        """
        g = self.f.require_group("arm_log")
        for k in ("host_t", "ctrl_t", "seq", "actual", "commanded", "qd"):
            name = {"actual": "actual_tcp", "commanded": "commanded_tcp"}.get(k, k)
            if name in g:
                del g[name]
            g[name] = getattr(log, k)
        if frames is not None and len(log.host_t):
            from .geometry import R_to_rotvec
            p, R = frames.array_from_tcp(log.actual)
            for name, val in (("p_m", p), ("rotvec", R_to_rotvec(R))):
                if name in g:
                    del g[name]
                g[name] = val
        lag = getattr(log, "logger_lag_s", None)
        if lag is not None:
            if "logger_lag_s" in g:
                del g["logger_lag_s"]
            g["logger_lag_s"] = np.asarray(lag, np.float32)
        g.attrs["packet_report"] = json.dumps(report or {}, default=_json_default)
        self.f.flush()

    def write_loop_stalls(self, table: dict) -> None:
        """Write ``/diagnostics/main_loop_stalls`` (once, at the end of the run).

        :param table: array_io.LoopStallLog.table()
        :type table: dict
        """
        g = self.f.require_group("diagnostics").require_group("main_loop_stalls")
        for key in ("host_t", "dur_s"):
            if key in g:
                del g[key]
            g[key] = np.asarray(table[key], float)
        for key, val in table.get("attrs", {}).items():
            g.attrs[key] = val
        self.f.flush()

    def close(self, aborted: bool = False, reason: str = "") -> None:
        """:param aborted: run did not finish
        :type aborted: bool
        :param reason: why
        :type reason: str
        """
        if self.f:
            self.f.attrs["aborted"] = bool(aborted)
            self.f.attrs["abort_reason"] = reason
            self.f.attrs["closed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.f.close()
            self.f = None


def _json_default(o: object) -> object:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


# ---- reader ---------------------------------------------------------------------------
class PhaseView:
    """Read access to one phase (lazy for waveforms).

    :param g: phase group
    :type g: h5py.Group
    """

    def __init__(self, g: h5py.Group) -> None:
        self.g = g
        self.name = g.name.rsplit("/", 1)[-1]
        a = g.attrs
        self.role = str(a["role"])
        self.reference_phase = str(a["reference_phase"])
        self.prf_hz = float(a["prf_hz"])
        self.events: list[EventSpec] = events_from_json(a["events_json"])
        self.event_names: list[str] = json.loads(a["event_names"])
        self.stream_result = json.loads(a["stream_result"])
        self.trajectory_meta = json.loads(a["trajectory_meta"])
        self.mode = str(a.get("mode", C.MODE_RAW))
        self.move_mode = str(a.get("move_mode", "servo"))
        self.settle = json.loads(a.get("settle", "{}"))
        self.trajectory_hash = str(a.get("trajectory_sha256", ""))

    @property
    def live(self) -> dict:
        """:returns: live-test arrays (host_t, pls_n, board_vals, ch_vals, score); {} if none
        :rtype: dict
        """
        return {k: v[()] for k, v in self.g["live"].items()} if "live" in self.g else {}

    @property
    def moves(self) -> dict:
        """:returns: blocking-move table (target_tcp, target_p_m, level, label, t_issue, t_return, hold_t0,
            hold_t1, ...) plus "attrs" (decoded JSON); {} for a servo phase
        :rtype: dict
        """
        if "moves" not in self.g:
            return {}
        m = self.g["moves"]
        out = {k: v[()] for k, v in m.items()}
        if "label" in out:
            out["label"] = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in out["label"]])
        out["attrs"] = {k: json.loads(v) for k, v in m.attrs.items()}
        return out

    @property
    def frames(self) -> dict:
        """:returns: MODE_MREF treatment frames, {key: array}; {} if none
        :rtype: dict
        """
        return self.table("frames")

    @property
    def live_reference(self) -> dict | None:
        """:returns: the live reference stored in this phase (wf, index, rule, d_set, p_m, ...), or None
        :rtype: dict or None
        """
        if "live_reference" not in self.g:
            return None
        r = self.g["live_reference"]
        out = {k: v[()] for k, v in r.items()}
        out.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.attrs.items()})
        return out

    def wfs(self, event: str, sel=slice(None)) -> np.ndarray:
        """:param event: event name
        :type event: str
        :param sel: selection on the iteration axis
        :type sel: slice or index array
        :returns: records, (n, n_ch, n_samples) int16
        :rtype: ndarray
        """
        ds = self.g["wfs"][event]
        if isinstance(sel, np.ndarray):
            return ds[np.sort(sel)] if sel.dtype != bool else ds[np.flatnonzero(sel)]
        return ds[sel]

    def wfs_dataset(self, event: str) -> h5py.Dataset:
        """:param event: event name
        :type event: str
        :returns: the lazy dataset
        :rtype: h5py.Dataset
        """
        return self.g["wfs"][event]

    def _arr(self, key: str) -> np.ndarray:
        return self.g[key][()] if key in self.g else np.zeros(0)

    @property
    def event_index(self) -> np.ndarray:
        return self._arr("event_index")

    @property
    def iteration(self) -> np.ndarray:
        return self._arr("iteration")

    @property
    def segment(self) -> np.ndarray:
        return self._arr("segment")

    @property
    def board_t(self) -> np.ndarray:
        return self._arr("board_t")

    @property
    def marks(self) -> np.ndarray:
        return self._arr("marks").reshape(-1, 3)

    def pulse_indices(self, event: str) -> np.ndarray:
        """:param event: event name
        :type event: str
        :returns: rows of the phase pulse table belonging to ``event``, in iteration order
        :rtype: ndarray (n_iter,)
        """
        return np.flatnonzero(self.event_index == self.event_names.index(event))

    def table(self, group: str) -> dict:
        """:param group: "segments", "pages", "extra" or "trajectory"
        :type group: str
        :returns: name -> array
        :rtype: dict
        """
        if group not in self.g:
            return {}
        return {k: v[()] for k, v in self.g[group].items()}


class RunFile:
    """Read a run file. Use as a context manager.

    :param path: run file
    :type path: str
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.f = h5py.File(path, "r")
        a = self.f.attrs
        if a.get("schema") not in READABLE_SCHEMAS:
            raise ValueError(f"{path}: schema {a.get('schema')!r}, expected one of {READABLE_SCHEMAS}")
        self.attrs = {k: a[k] for k in a}
        self.params = json.loads(a["params"])
        self.devices = json.loads(a["devices"])
        self.git = json.loads(a["git"])
        self.calibration = json.loads(self.f["calibration"].attrs["json"])
        self.timing = json.loads(a["timing"]) if "timing" in a else {}
        c = self.f["channels"]
        self.channels = ChannelMap(c["element"][()], c["xyz_m"][()], c["board"][()], c["sync_lag"][()],
                                   c["reg_idx"][()] if "reg_idx" in c else None,
                                   tuple(int(i) for i in c.attrs["tx_dead"]) if "tx_dead" in c.attrs
                                   else tuple(self.calibration.get("tx_dead_elements") or C.TX_DEAD_ELEMENTS))

    def __enter__(self) -> "RunFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.f.close()

    @property
    def phase_names(self) -> list[str]:
        """:returns: phases in creation order
        :rtype: list of str
        """
        return list(self.f["phases"])

    def phase(self, name: str) -> PhaseView:
        """:param name: phase name
        :type name: str
        :returns: view
        :rtype: PhaseView
        """
        return PhaseView(self.f["phases"][name])

    def arm_log(self) -> dict:
        """:returns: arm-log arrays by name (empty if none was written)
        :rtype: dict
        """
        if "arm_log" not in self.f:
            return {}
        g = self.f["arm_log"]
        out = {k: v[()] for k, v in g.items()}
        out["packet_report"] = json.loads(g.attrs["packet_report"])
        return out
